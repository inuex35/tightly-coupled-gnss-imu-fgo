"""Shared helpers (geometry/rotations, IMU, RINEX signal autodetect, env parsing)."""

from __future__ import annotations

import math
import os
from typing import List, Tuple

import gtsam
import numpy as np
import cssrlib.rinex as rn
from cssrlib.gnss import Nav, rSigRnx, ecef2pos, sat2prn, uGNSS, uTYP


# ── Env parsing ───────────────────────────────────────────────────────

def env_float(name: str, default) -> float:
    """Float env var with a default."""
    raw = os.environ.get(name, str(default))
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f'{name}={raw!r} is not a float') from None


def env_int(name: str, default) -> int:
    """Int env var with a default."""
    raw = os.environ.get(name, str(default))
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f'{name}={raw!r} is not an int') from None


def env_vector(name: str, default: str) -> np.ndarray:
    """Comma-separated float env var; one value is broadcast to 3 axes."""
    v = np.array([float(x) for x in os.environ.get(name, default).split(",")])
    return np.repeat(v, 3) if v.size == 1 else v


# ── Geometry & coordinate helpers ─────────────────────────────────────

_R_NED2ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]).T
_R_FLU2FRD = np.diag([1.0, -1.0, -1.0])


def enu_frame(rb: np.ndarray) -> Tuple[np.ndarray, gtsam.Pose3]:
    """(R_enu2ecef, ecef_T_nav) for the ENU frame at the base station."""
    lat, lon, _ = ecef2pos(rb)
    sl, cl = np.sin(lat), np.cos(lat)
    sn, cn = np.sin(lon), np.cos(lon)
    Rm = np.array([
        [-sn, -sl * cn, cl * cn],
        [cn, -sl * sn, cl * sn],
        [0, cl, sl],
    ])
    return Rm, gtsam.Pose3(gtsam.Rot3(Rm), gtsam.Point3(*rb))


def euler_to_R_body2enu(roll: float, pitch: float, heading: float) -> np.ndarray:
    """Reference NED/FRD Euler angles -> internal FLU body-to-ENU matrix."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    ch, sh = np.cos(heading), np.sin(heading)
    R_ned2body = np.array([
        [cp * ch, cp * sh, -sp],
        [sr * sp * ch - cr * sh, sr * sp * sh + cr * ch, sr * cp],
        [cr * sp * ch + sr * sh, cr * sp * sh - sr * ch, cr * cp],
    ])
    return _R_NED2ENU @ R_ned2body.T @ _R_FLU2FRD


def load_imu_csv(path: str, as_arrays: bool = False):
    """Load raw IMU CSV measurements in the body FLU frame.

    Returns list of {'tow', 'acc', 'gyro'} dicts by default, or
    (tow, acc [m/s^2], gyro [rad/s]) numpy arrays when as_arrays=True.
    """
    m = np.loadtxt(path, delimiter=",", skiprows=1)
    tow, acc, gyro = m[:, 0], m[:, 2:5], np.deg2rad(m[:, 5:8])
    if as_arrays:
        return tow, acc, gyro
    return [{'tow': float(t), 'acc': a, 'gyro': g} for t, a, g in zip(tow, acc, gyro)]


# ── Ambiguity / DD-signal helpers ─────────────────────────────────────

def get_wavelengths(obs_sd, sat: int, glo_ch: dict | None = None) -> List[float]:
    """Carrier-phase wavelengths [m] for one satellite, indexed by frequency."""
    sys_i, _ = sat2prn(sat)
    if sys_i not in obs_sd.sig:
        return []
    if uTYP.L not in obs_sd.sig[sys_i]:
        return []
    sigs = obs_sd.sig[sys_i][uTYP.L]
    if sys_i == uGNSS.GLO:
        ch_map = glo_ch or {}
        return [s.wavelength(ch_map.get(sat, 0)) for s in sigs]
    return [s.wavelength() for s in sigs]


# ── Pipeline helpers ──────────────────────────────────────────────────

HUBER_K = 1.345  # 95% asymptotic relative efficiency under Gaussian noise
CAUCHY_K = 2.385  # 95% asymptotic relative efficiency under Gaussian noise (Holland & Welsch 1977)


def _robust_noise(sigma: float, k: float, estimator_cls):
    """Build 1-D Gaussian or GTSAM M-estimator robust noise model."""
    base = gtsam.noiseModel.Isotropic.Sigma(1, float(sigma))
    if float(k) <= 0.0:
        return base
    return gtsam.noiseModel.Robust.Create(
        estimator_cls.Create(float(k)), base)


def huber_noise(sigma: float, k: float = HUBER_K):
    """Build 1-D Gaussian or GTSAM Huber robust noise model."""
    return _robust_noise(sigma, k, gtsam.noiseModel.mEstimator.Huber)


def cauchy_noise(sigma: float, k: float = CAUCHY_K):
    """Build 1-D Gaussian or GTSAM Cauchy robust noise model."""
    return _robust_noise(sigma, k, gtsam.noiseModel.mEstimator.Cauchy)


def geman_mcclure_noise(sigma: float, c: float):
    """Build 1-D Gaussian or GTSAM Geman-McClure robust noise model."""
    return _robust_noise(sigma, c, gtsam.noiseModel.mEstimator.GemanMcClure)


def sorted_amb_items(amb_dict):
    """Deterministic ``(sat, freq) -> key`` iteration sorted by sat then freq."""
    return sorted(amb_dict.items(),
                  key=lambda item: (int(item[0][0]), int(item[0][1])))


# ── IMU preintegration helpers ────────────────────────────────────────

# 1. Sensor datasheet specs (Tamagawa TAG300N1 / ADIS16505-2)
_SPEC_ACCEL_NOISE = 2.84e-4      # VRW 0.017 m/s/√hr  -> [m/s²/√Hz]
_SPEC_GYRO_NOISE = 4.01e-5       # ARW 0.138 °/√hr    -> [rad/s/√Hz]
# In-run bias stability (32 µg = 3.14e-4 m/s²) is the Allan deviation minimum
# [m/s²], whereas GTSAM setBiasAccCovariance expects random-walk PSD [m/s²/√s]
# (σ_rw = σ_stab / √τ). With τ = 1000 s (typical tactical MEMS ADEV trough):
_SPEC_ACCEL_BIAS_STAB = 3.14e-4  # In-run bias stability 32 µg [m/s²]
_SPEC_BIAS_CORR_TIME_S = 1000.0  # Allan deviation correlation time τ [s]
_SPEC_ACCEL_BIAS_RW = _SPEC_ACCEL_BIAS_STAB / math.sqrt(_SPEC_BIAS_CORR_TIME_S)
_SPEC_GYRO_BIAS_RW = 9.70e-6     # 2.0 °/hr [rad/s] (kept as [rad/s/√s] for thermal drift)

# 2. Measured vehicle chassis vibration PSD (idling / urban driving)
_VIB_ACCEL_NOISE = 2.83e-3       # [m/s²/√Hz]
_VIB_GYRO_NOISE = 4.01e-3        # [rad/s/√Hz]

# 3. Combined effective white noise PSD: σ_eff = √(σ_spec² + σ_vib²)
IMU_ACCEL_NOISE = math.hypot(_SPEC_ACCEL_NOISE, _VIB_ACCEL_NOISE)
IMU_GYRO_NOISE = math.hypot(_SPEC_GYRO_NOISE, _VIB_GYRO_NOISE)
IMU_ACCEL_BIAS_SIGMA = _SPEC_ACCEL_BIAS_RW
IMU_GYRO_BIAS_SIGMA = _SPEC_GYRO_BIAS_RW


def make_imu_params(
    accel_noise: float | np.ndarray = IMU_ACCEL_NOISE,
    gyro_noise: float | np.ndarray = IMU_GYRO_NOISE,
    accel_bias_sigma: float = IMU_ACCEL_BIAS_SIGMA,
    gyro_bias_sigma: float = IMU_GYRO_BIAS_SIGMA,
    integ_cov: float = 1e-3,
    gravity: float = 9.81,
) -> gtsam.PreintegrationCombinedParams:
    """Build PreintegrationCombinedParams for GTSAM CombinedImuFactor."""
    p = gtsam.PreintegrationCombinedParams.MakeSharedU(gravity)
    p.setBodyPSensor(gtsam.Pose3(gtsam.Rot3(np.eye(3)),
                                 gtsam.Point3(0.0, 0.0, 0.0)))
    p.setAccelerometerCovariance(np.diag(np.broadcast_to(np.asarray(accel_noise, float), 3) ** 2))
    p.setGyroscopeCovariance(np.diag(np.broadcast_to(np.asarray(gyro_noise, float), 3) ** 2))
    p.setIntegrationCovariance(integ_cov * np.eye(3))
    p.setBiasAccCovariance(accel_bias_sigma ** 2 * np.eye(3))
    p.setBiasOmegaCovariance(gyro_bias_sigma ** 2 * np.eye(3))
    return p


def as_imu_arrays(imu_data):
    """Normalize IMU data (dict list or (tow, acc, gyro) tuple) to float64 arrays."""
    if isinstance(imu_data, tuple) and len(imu_data) == 3:
        return tuple(np.asarray(a, dtype=np.float64) for a in imu_data)
    if not imu_data:
        return np.empty(0, dtype=np.float64), np.empty((0, 3)), np.empty((0, 3))
    return (
        np.array([im['tow'] for im in imu_data], dtype=np.float64),
        np.array([im['acc'] for im in imu_data], dtype=np.float64),
        np.array([im['gyro'] for im in imu_data], dtype=np.float64),
    )


def integrate_imu_segment(params, bias, t_imu, acc, gyr, start_idx, end_idx,
                          t_prev=None, t_end=None, dt_default=0.01):
    """Integrate IMU array slice ``[start_idx, end_idx)`` into a PIM."""
    pim = gtsam.PreintegratedCombinedMeasurements(params, bias)
    if t_prev is not None:
        tcur = float(t_prev)
        for i in range(start_idx, end_idx):
            if t_imu[i] > tcur:
                pim.integrateMeasurement(acc[i], gyr[i], float(t_imu[i] - tcur))
            tcur = float(t_imu[i])
        if t_end is not None and t_end > tcur and end_idx > 0:
            pim.integrateMeasurement(acc[end_idx - 1], gyr[end_idx - 1], float(t_end - tcur))
    else:
        for i in range(start_idx, end_idx):
            d = round(float(t_imu[i] - t_imu[i - 1]), 4) if i > 0 else 0.0
            pim.integrateMeasurement(acc[i], gyr[i], d if 0.0 < d <= 10 * dt_default else dt_default)
    n = max(0, end_idx - start_idx)
    return pim, n, (gyr[start_idx:end_idx].mean(axis=0) if n > 0 else np.zeros(3))


def build_imu_preintegration(params, bias, imu_data, imu_idx,
                             target_tow=None, max_samples=100, dt=0.01):
    """Integrate IMU samples up to ``target_tow`` or ``max_samples``."""
    t_imu, acc, gyr = as_imu_arrays(imu_data)
    if target_tow is not None:
        end_idx = int(np.searchsorted(t_imu[imu_idx:], target_tow + 1e-6, side="right")) + imu_idx
    else:
        end_idx = min(len(t_imu), imu_idx + max_samples)
    pim, n, gyro_mean = integrate_imu_segment(
        params, bias, t_imu, acc, gyr, imu_idx, end_idx, dt_default=dt)
    return pim, n, gyro_mean, end_idx


def estimate_stationary_bias(
    imu_data,
    n_max: int,
    n_min: int = 100,
    g_expected: float = 9.81,
):
    """Coarse stationary-IMU bias estimation over the first ``n_max`` samples."""
    if n_max <= n_min:
        return np.zeros(3), np.zeros(3)
    _, acc, gyro = as_imu_arrays(imu_data)
    acc_mean = np.mean(acc[:n_max], axis=0)
    gyro_mean = np.mean(gyro[:n_max], axis=0)
    g_norm = np.linalg.norm(acc_mean)
    if g_norm > 1.0:
        bias_acc = acc_mean - g_expected * acc_mean / g_norm
    else:
        bias_acc = np.zeros(3)
    return bias_acc, gyro_mean


# ── RINEX signal auto-detection ───────────────────────────────────────

_BAND_PRIORITY = (1, 2, 5, 7, 6, 8, 3, 4, 9)


SYSTEMS = (uGNSS.GPS, uGNSS.GAL, uGNSS.QZS, uGNSS.BDS, uGNSS.GLO)


def open_rinex(rover_obs, base_obs, nav_file, sigs_rover=None, sigs_base=None):
    """Open paired receivers with a shared signal plan and GLONASS channels."""
    nav_nf = 3
    dec, decb = rn.rnxdec(), rn.rnxdec()
    nav = Nav(nf=nav_nf)
    dec.decode_nav(nav_file, nav)
    dec.decode_obsh(rover_obs)
    decb.decode_obsh(base_obs)
    nav.glo_ch.update(dec.glo_ch)
    if sigs_rover is not None and sigs_base is not None:
        sigs = [rSigRnx(s) for s in sigs_rover]
        sigsb = [rSigRnx(s) for s in sigs_base]
    else:
        sigs, sigsb = auto_detect_signals_with_doppler(
            dec.sig_map, decb.sig_map, max_freq=nav_nf, systems=list(SYSTEMS))
    dec.setSignals(sigs)
    decb.setSignals(sigsb)
    return dec, decb, nav


def _group_by_band(sigs, typ):
    """Group rSigRnx values from a sig_map system by their frequency band."""
    out = {}
    for s in sigs.values():
        if s.typ != typ:
            continue
        band = int(s.sig) // 100
        out.setdefault(band, s)
    return out


def auto_detect_signals(
    sig_map_rov,
    sig_map_base,
    max_freq=2,
    required=(uTYP.C, uTYP.L, uTYP.S),
    systems=None,
    strict_freq=True,
):
    """Build rover/base signal lists with matching (sys, typ, band) coverage."""
    rov_systems = set(sig_map_rov.keys())
    base_systems = set(sig_map_base.keys())
    if systems is None:
        systems = rov_systems & base_systems
    else:
        systems = set(systems) & rov_systems & base_systems

    sigs, sigsb = [], []
    for sys in sorted(systems):
        rov_by_typ = {t: _group_by_band(sig_map_rov[sys], t) for t in required}
        base_by_typ = {t: _group_by_band(sig_map_base[sys], t) for t in required}
        common_bands = set(rov_by_typ[required[0]].keys())
        for t in required[1:]:
            common_bands &= rov_by_typ[t].keys()
        for t in required:
            common_bands &= base_by_typ[t].keys()
        if not common_bands:
            continue
        if strict_freq and len(common_bands) < max_freq:
            continue
        ordered = [b for b in _BAND_PRIORITY if b in common_bands]
        ordered += sorted(b for b in common_bands if b not in ordered)
        for band in ordered[:max_freq]:
            for t in required:
                sigs.append(rov_by_typ[t][band])
                sigsb.append(base_by_typ[t][band])
    return sigs, sigsb


def auto_detect_signals_with_doppler(sig_map_rov, sig_map_base, max_freq=3, systems=None):
    """auto_detect_signals(C,L,S) plus rover Doppler on the picked bands."""
    sigs, sigsb = auto_detect_signals(
        sig_map_rov, sig_map_base, max_freq=max_freq,
        required=(uTYP.C, uTYP.L, uTYP.S), systems=systems, strict_freq=False)
    picks_by_sys = {}
    for s in sigs:
        if s.typ != uTYP.L:
            continue
        band = int(s.sig) // 100
        bands = picks_by_sys.setdefault(s.sys, [])
        if band not in bands:
            bands.append(band)
    for sys_id, bands in picks_by_sys.items():
        rov_d = {int(s.sig) // 100: s for s in sig_map_rov.get(sys_id, {}).values()
                 if s.typ == uTYP.D}
        for band in bands:
            if band in rov_d:
                sigs.append(rov_d[band])
    return sigs, sigsb

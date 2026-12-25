"""Shared helpers (geometry/rotations, IMU, RINEX signal autodetect)."""

from __future__ import annotations

import math
from typing import List, Tuple

import gtsam
import numpy as np
import cssrlib.rinex as rn
from cssrlib.gnss import Nav, rSigRnx, ecef2pos, sat2prn, uGNSS, uTYP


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


def load_imu_arrays(path: str):
    """Read IMU time, FLU acceleration [m/s²] and angular rate [rad/s]."""
    m = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return m[:, 0].copy(), m[:, 2:5].copy(), np.deg2rad(m[:, 5:8])


def load_imu_csv(path: str, as_arrays: bool = False):
    """Return IMU sample dictionaries by default, or three arrays with as_arrays=True."""
    tow, acc, gyro = load_imu_arrays(path)
    if as_arrays:
        return tow, acc, gyro
    return [{'tow': float(t), 'acc': a, 'gyro': g} for t, a, g in zip(tow, acc, gyro)]


# ── Ambiguity / DD-signal helpers ─────────────────────────────────────

def get_wavelengths(obs_sd, sat: int, glo_ch: dict | None = None) -> List[float]:
    """Carrier-phase wavelengths [m] for one satellite, indexed by frequency."""
    sys_i, _ = sat2prn(sat)
    sigs = obs_sd.sig.get(sys_i, {}).get(uTYP.L, ())
    if sys_i == uGNSS.GLO:
        ch_map = glo_ch or {}
        return [s.wavelength(ch_map.get(sat, 0)) for s in sigs]
    return [s.wavelength() for s in sigs]


def matching_signal_column(signal, signals):
    """Find the corresponding RINEX column, preferring the same tracking code.

    Each observation type has its own compact column list. Match the signal
    identifier first, then the carrier band (within the same constellation).
    """
    for i, other in enumerate(signals):
        if other.sys == signal.sys and other.sig == signal.sig:
            return i
    for i, other in enumerate(signals):
        if other.sys == signal.sys and int(other.sig) // 100 == int(signal.sig) // 100:
            return i
    return None


# ── Pipeline helpers ──────────────────────────────────────────────────

HUBER_K = 1.345  # 95% asymptotic relative efficiency under Gaussian noise
CAUCHY_K = 2.385  # 95% asymptotic relative efficiency under Gaussian noise (Holland & Welsch 1977)


def huber_noise(sigma: float, k: float = HUBER_K):
    """Build 1-D Gaussian or GTSAM Huber robust noise model."""
    base = gtsam.noiseModel.Isotropic.Sigma(1, float(sigma))
    if k <= 0:
        return base
    return gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(k), base)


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
    p.setBodyPSensor(gtsam.Pose3())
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
    return tuple(np.array([im[key] for im in imu_data], dtype=float)
                 for key in ('tow', 'acc', 'gyro'))


def imu_cut(t_imu, tow):
    """Exclusive end index for samples through each GNSS epoch, allowing 1 µs."""
    return np.searchsorted(t_imu, tow + 1e-6, side="right")


def integrate_imu_segment(params, bias, imu, start_idx, end_idx,
                          t_prev=None, t_end=None, dt_default=0.01):
    """Integrate IMU array slice ``[start_idx, end_idx)`` into a PIM."""
    t_imu, acc, gyr = imu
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


def estimate_stationary_bias(acc, gyro):
    """Estimate bias from the stationary samples before the first GNSS epoch."""
    if len(acc) <= 100:
        return np.zeros(3), np.zeros(3)
    acc_mean = acc.mean(axis=0)
    g_norm = np.linalg.norm(acc_mean)
    bias_acc = acc_mean - 9.81 * acc_mean / g_norm if g_norm > 1.0 else np.zeros(3)
    return bias_acc, gyro.mean(axis=0)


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
            dec.sig_map, decb.sig_map, max_freq=nav_nf, systems=SYSTEMS)
    dec.setSignals(sigs)
    decb.setSignals(sigsb)
    return dec, decb, nav


def _signals_by_band(signals):
    """Keep the first code, phase and SNR signal and the last Doppler per band."""
    bands = {}
    for sig in signals.values():
        group = bands.setdefault(int(sig.sig) // 100, {})
        if sig.typ == uTYP.D or sig.typ not in group:
            group[sig.typ] = sig
    return bands


def auto_detect_signals_with_doppler(sig_map_rov, sig_map_base, max_freq=3, systems=None):
    """Select complete rover/base bands and append rover Doppler in phase order."""
    required = (uTYP.C, uTYP.L, uTYP.S)
    rover, base, doppler = [], [], []
    common = sig_map_rov.keys() & sig_map_base.keys()
    if systems is not None:
        common.intersection_update(systems)
    for sys in sorted(common):
        rov, ref = _signals_by_band(sig_map_rov[sys]), _signals_by_band(sig_map_base[sys])
        bands = [b for b in rov.keys() & ref.keys()
                 if all(t in rov[b] and t in ref[b] for t in required)]
        ordered = [b for b in _BAND_PRIORITY if b in bands]
        ordered.extend(sorted(set(bands).difference(_BAND_PRIORITY)))
        for band in ordered[:max_freq]:
            rover.extend(rov[band][t] for t in required)
            base.extend(ref[band][t] for t in required)
            if uTYP.D in rov[band]:
                doppler.append(rov[band][uTYP.D])
    return rover + doppler, base

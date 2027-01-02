"""GTSAM factor builders (DDPR, DDCP, SD Doppler, NHC)."""

from dataclasses import dataclass, field

import gtsam
import numpy as np
from cssrlib.ephemeris import satposs
from cssrlib.gnss import SAT_SYS_ARR, geodist, sat2prn, uGNSS, uTYP

from .utils import CAUCHY_K, SYSTEMS, get_wavelengths, matching_signal_column

# GTSAM exposes measurement models under gnss and factors at the top level.
# Keep the binding paths here for both solvers and ambiguity resolution.
LeverArm = gtsam.gnss.LeverArm
AmbiguityGraph = gtsam.AmbiguityGraph
AmbiguityEdge = gtsam.AmbiguityEdge
GnssPartialAmbiguityParams = gtsam.GnssPartialAmbiguityParams
MLAMBDA = gtsam.LatticeReduction.MLAMBDA

AMB_GAUGE_SIGMA = 30.0  # loose SD ambiguity prior [cycles]
IFB_PRIOR_SIGMA = {"c": 2.0, "g": 0.5}  # GLONASS code and phase [m/channel]
_IFB_WALK_SIGMA = {"c": 1e-3, "g": 1e-4}


# ── DD pseudorange / carrier-phase factors ────────────────────────────

_CLIGHT = 299792458.0
_SCLKSTAB = 5e-12  # standard receiver clock stability [s/s] (RTKLIB default)
_SNR_REF_DBHZ = 45.0  # nominal open-sky zenith C/N0 reference [dB-Hz]
_SNR_MIN_DBHZ = 20.0


def _snr_var_scale(snr_dbhz):
    """Variance scale 10^((_SNR_REF_DBHZ - snr)/10), clipped at _SNR_MIN_DBHZ."""
    if snr_dbhz <= 0 or not np.isfinite(snr_dbhz):
        return 1.0
    delta = max(_SNR_REF_DBHZ - max(float(snr_dbhz), _SNR_MIN_DBHZ), 0.0)
    return 10.0 ** (delta / 10.0)


def sd_observations(obs, obsb, iu, ir, wavelengths, nf):
    """Yield rover-minus-base code and optional phase in meters, plus both SNRs."""
    for f in range(min(nf, obs.P.shape[1], obsb.P.shape[1])):
        pr, pb = obs.P[iu, f], obsb.P[ir, f]
        if not pr or not pb:
            continue
        snr = (obs.S[iu, f] if hasattr(obs, "S") else 0.,
               obsb.S[ir, f] if hasattr(obsb, "S") else 0.)
        lam = wavelengths[f] if f < len(wavelengths) else 0.
        phase = None
        if lam > 0 and obs.L[iu, f] and obsb.L[ir, f]:
            phase = obs.L[iu, f] * lam - obsb.L[ir, f] * lam
        yield f, pr - pb, phase, lam, snr


def sd_snr_weight(snrs) -> float:
    """Dimensionless SD SNR noise scale sqrt(sum_i 2 * _snr_var_scale(snr_i))."""
    return float(np.sqrt(sum(2.0 * _snr_var_scale(s) for s in snrs)))


def sd_obs_sigma(tc, is_pseudorange, snr_r, snr_b, dt_s):
    """Single-difference observation σ [m] for the rover/base pair."""
    cfg = tc.cfg
    fact = cfg.err_eratio_pr if is_pseudorange else 1.0
    a = fact * cfg.err_a
    d = _CLIGHT * _SCLKSTAB * dt_s
    var_sd = 2.0 * (a * a) * (_snr_var_scale(snr_r) + _snr_var_scale(snr_b)) + d * d
    return float(np.sqrt(var_sd))


def _is_bds_geo(prn_sat: int) -> bool:
    """True for BeiDou GEO slots (C1-C5, C59-C63) — excluded from differencing."""
    prn = sat2prn(prn_sat)[1]
    return prn <= 5 or 59 <= prn <= 63


@dataclass
class _DdGraphCtx:
    """Shared graph, state, and ambiguity bookkeeping for one DD epoch."""

    tc: object
    graph: object
    values: object
    existing_estimate: object
    new_amb: dict = field(default_factory=dict)
    seeded_sat_freqs: set = field(default_factory=set)
    cp_factors: list = field(default_factory=list)
    ifb_keys: dict = field(default_factory=dict)

    def _link(self, prev, key, sigma):
        """Propagate an ambiguity or IFB with a zero-mean random walk."""
        self.values.insert(key, self.existing_estimate.atDouble(prev))
        self.graph.add(gtsam.BetweenFactorDouble(prev, key, 0., self.tc._noise1(sigma)))

    def ambiguity_key(self, sat, freq, wavelength, phase_sd, code_sd):
        """Advance a live arc or seed a new one with the clock-free phase/code difference."""
        slot = (sat, freq)
        if slot in self.new_amb:
            return self.new_amb[slot]
        state = self.tc._sat_states.get(sat, freq)
        prev, est = state.amb_key, self.existing_estimate
        if prev is not None:
            state.amb_gen += 1
        key = self.tc.N(sat, freq, state.amb_gen)
        if prev is not None and est is not None and est.exists(prev):
            self._link(prev, key, self.tc.cfg.amb_rw_sigma)
        elif not self.values.exists(key) and (est is None or not est.exists(key)):
            seed = (phase_sd - code_sd) / wavelength
            self.values.insert(key, seed)
            self.graph.addPriorDouble(key, seed, self.tc._noise1(AMB_GAUGE_SIGMA))
            self.seeded_sat_freqs.add(slot)
        self.new_amb[slot] = key
        return key

    def correction(self, symbol, freq, channel):
        return add_correction(self.graph, self.values, self.ifb_key(symbol, freq), channel)

    def ifb_key(self, symbol, freq):
        """Advance each GLONASS bias at most once per epoch."""
        slot = (symbol, int(freq))
        if slot in self.ifb_keys:
            return self.ifb_keys[slot]
        states = self.tc._sat_states.ifb
        prev, generation = states.get(slot, (None, -1))
        generation += 1
        key = gtsam.symbol(symbol, (int(freq) << 20) | generation)
        est = self.existing_estimate
        if prev is not None and est is not None and est.exists(prev):
            self._link(prev, key, _IFB_WALK_SIGMA[symbol])
        else:
            self.values.insert(key, 0.0)
            self.graph.addPriorDouble(key, 0.0, self.tc._noise1(IFB_PRIOR_SIGMA[symbol]))
        states[slot] = key, generation
        self.ifb_keys[slot] = key
        return key


def _dd_factories(glo, arm):
    """Select code and phase factors for point or lever-arm measurements."""
    if glo:
        if arm is None:
            return gtsam.SatelliteDifferencePseudorangeFactor, gtsam.SatelliteDifferenceCarrierPhaseFactor
        return gtsam.SatelliteDifferencePseudorangeFactorArm, gtsam.SatelliteDifferenceCarrierPhaseFactorArm
    if arm is None:
        return gtsam.DoubleDifferencePseudorangeFactor, gtsam.DoubleDifferenceCarrierPhaseFactor
    return gtsam.DoubleDifferencePseudorangeFactorArm, gtsam.DoubleDifferenceCarrierPhaseFactorArm


def dd_band(key, arm, glo, robust, codes, phases, *, ecef_T_nav=None):
    """Create a separate reference-difference factor for each usable observation type."""
    args = (key,) if arm is None else (key, arm)
    if ecef_T_nav is not None:
        args += (ecef_T_nav,)
    code, phase = _dd_factories(glo, arm)
    if len(codes) >= 2:
        yield False, code(*args, robust), codes
    if len(phases) >= 2:
        yield True, phase(*args, robust), phases


def relative_residuals(differences):
    """Recover satellite order from GTSAM's reference-minus-target errors."""
    return np.r_[0., -np.asarray(differences).ravel()]


def correction_key(slope, channel):
    """Keep the slope's c/g symbol and reserve its low 34 bits for band and generation."""
    return slope + ((int(channel) + 12) << 34)


def add_correction(graph, values, slope, channel):
    """Share one correction per FDMA channel. The factor subtracts it, so c + k*b = 0."""
    key = correction_key(slope, channel)
    if not values.exists(key):
        values.insert(key, float(-channel * values.atDouble(slope)))
        origin = gtsam.Values()
        origin.insert(key, 0.)
        origin.insert(slope, 0.)
        noise = gtsam.noiseModel.Isotropic.Sigma(1, 1e-4)  # metres
        relation = gtsam.JacobianFactor(
            key, np.ones((1, 1)), slope, np.array([[float(channel)]]), np.zeros(1), noise)
        graph.add(gtsam.LinearContainerFactor(relation, origin))
    return key


def add_code(factor, base, sat_base, sat_rover, measured, sigma, correction=None):
    if correction is None:
        factor.add(gtsam.gnss.DifferencedPseudorange(base, sat_base, sat_rover), measured, sigma)
    else:
        # Restore the known base range (including Earth rotation) to the receiver SD.
        factor.add(correction, gtsam.gnss.Pseudorange(sat_rover), measured + geodist(sat_base, base)[0], sigma)


def add_phase(factor, key, wavelength, base, sat_base, sat_rover, measured, sigma, correction=None):
    if correction is None:
        model = gtsam.gnss.DifferencedCarrierPhase(wavelength, base, sat_base, sat_rover)
        factor.add(key, model, measured, sigma)
    else:
        model = gtsam.gnss.CarrierPhase(wavelength, sat_rover)
        factor.add(correction, key, model, measured + geodist(sat_base, base)[0], sigma)


def _scalar_cauchy():
    return gtsam.noiseModel.mEstimator.Cauchy.Create(
        CAUCHY_K, gtsam.noiseModel.mEstimator.Base.ReweightScheme.Scalar)


def build_dd_factors(tc, graph, values, obs, obsb, dd, key_pose, existing_estimate=None):
    """Eliminate one clock per constellation, frequency and observation type."""
    if dd is None or obsb is None:
        return 0, {}, []
    ctx = _DdGraphCtx(tc, graph, values, existing_estimate)
    arm = LeverArm(tc.lever_arm)
    robust = _scalar_cauchy()
    glo_ch = tc.nav.glo_ch or {}
    dt_s = float(tc._epoch_dt)
    groups = {}
    for i, satellite in enumerate(dd.sat):
        s = int(satellite)
        system = SAT_SYS_ARR[s]
        if system not in obs.sig or dd.ir[i] is None or (system == uGNSS.BDS and _is_bds_geo(s)):
            continue
        rover, base = dd.iu[i], dd.ir[i]
        wavelengths = get_wavelengths(obs, s, glo_ch=glo_ch)
        points = (tc.base_pt, dd.rsb[base, :3], dd.rs[rover, :3])
        for f, code, phase, lam, snr in sd_observations(obs, obsb, rover, base, wavelengths, tc.nav.nf):
            if dd.edt[i, f] or dd.edtb[i, f] or code == 0:
                continue
            codes, phases = groups.setdefault((system, f), ([], []))
            row = (s, points, code, snr, phase, lam)
            codes.append(row)
            if phase is not None and obs.L[rover, f] != obsb.L[base, f]:
                phases.append(row)

    n_dd = 0
    for (system, f), (codes, phases) in sorted(groups.items()):
        glo = system == uGNSS.GLO
        for is_phase, factor, rows in dd_band(
                key_pose, arm, glo, robust, codes, phases, ecef_T_nav=tc.ecef_T_nav):
            metadata = []
            for s, points, code, snr, phase, lam in rows:
                sigma = sd_obs_sigma(tc, not is_phase, *snr, dt_s)
                if is_phase:
                    key = ctx.ambiguity_key(s, f, lam, phase, code)
                    bias = ctx.correction("g", f, glo_ch.get(s, 0)) if glo else None
                    add_phase(factor, key, lam, *points, phase, sigma, bias)
                    metadata.append((s, sigma))
                else:
                    bias = ctx.correction("c", f, glo_ch.get(s, 0)) if glo else None
                    add_code(factor, *points, code, sigma, bias)
            graph.add(factor)
            n_dd += len(rows) - 1
            if is_phase and not glo and len(rows) >= 3:
                ctx.cp_factors.append((factor, f, lam, metadata))
    for (s, f), k in ctx.new_amb.items():
        tc._sat_states.get(s, f).amb_key = k
    active = {sf: key for sf, key in ctx.new_amb.items() if sf not in ctx.seeded_sat_freqs}
    return n_dd, active, ctx.cp_factors


# ── Single-differenced Doppler factors ────────────────────────────────

def doppler_signal(obs, i, sat, glo_ch, nf):
    """Return Hz, wavelength and SNR for the first usable Doppler band."""
    if i >= obs.D.shape[0]:
        return None
    system, _ = sat2prn(sat)
    signals = obs.sig.get(system, {})
    snr_signals = signals.get(uTYP.S, ())
    snr_row = obs.S[i] if hasattr(obs, "S") and i < len(obs.S) else ()
    for hz, signal in zip(obs.D[i, :nf], signals.get(uTYP.D, ())):
        if hz == 0.0:
            continue
        wavelength = (signal.wavelength((glo_ch or {}).get(sat, 0))
                      if system == uGNSS.GLO else signal.wavelength())
        if wavelength is not None and wavelength > 0:
            col = matching_signal_column(signal, snr_signals)
            snr = float(snr_row[col]) if col is not None and col < len(snr_row) else 0.0
            return float(hz), float(wavelength), snr
    return None


def doppler_factor(velocity_key, rows, receiver, sigma0, robust=None, *,
                   pose_key=None, arm=None, ecef_T_nav=None):
    """Eliminate receiver drift after converting each satellite's Doppler shift to m/s."""
    args = (robust,) if ecef_T_nav is None else (ecef_T_nav, robust)
    if arm is None:
        factor = gtsam.SingleDifferenceDopplerFactor(velocity_key, *args)
    else:
        factor = gtsam.SingleDifferenceDopplerFactorArm(pose_key, velocity_key, arm, *args)
    for position, velocity, hz, wavelength, snr in rows:
        model = gtsam.gnss.RangeRate(position, velocity, receiver, 0.0)
        factor.add(model, -hz * wavelength, sigma0 * np.sqrt(_snr_var_scale(snr)))
    return factor


def unbiased_gyro(tc, gyro_mean):
    if gyro_mean is None:
        return np.zeros(3)
    bias_gyro = tc.tc_bias.gyroscope() if tc.tc_bias is not None else np.zeros(3)
    return np.asarray(gyro_mean, dtype=float) - bias_gyro


def rover_doppler_rows(tc, obs, dd, receiver):
    """Use rover Doppler even if there are no common rover/base satellites."""
    if not len(obs.sat):
        return []
    if dd is None:
        rs, vs, _, svh, _ = satposs(obs, tc.nav)
        common = set()
    else:
        rs, vs, svh = dd.rs, dd.vs, dd.svh
        common = set(dd.iu)
    rows = []
    for i, sat in enumerate(obs.sat):
        signal = doppler_signal(obs, i, int(sat), tc.nav.glo_ch, tc.nav.nf)
        if signal is None:
            continue
        if i not in common:
            # Common rows have already passed receiver QC. Check independent
            # rover-only rows with the same satellite health, elevation and C/N0 policy.
            if sat2prn(int(sat))[0] not in SYSTEMS or svh[i] != 0 or not np.any(rs[i, :3]):
                continue
            los = rs[i, :3] - receiver
            el = np.arcsin(np.clip(los @ tc.R_enu2ecef[:, 2] / np.linalg.norm(los), -1., 1.))
            if el < tc.nav.elmin or (0 < signal[2] < tc.cfg.cnr_min_dbhz):
                continue
        rows.append((rs[i, :3], vs[i, :3], *signal))
    return rows


def add_sd_doppler_factors(tc, graph, key_idx, obs, dd, pred_ecef, omega, info):
    """Eliminate the common receiver drift from valid rover Doppler."""
    rows = rover_doppler_rows(tc, obs, dd, pred_ecef)
    if len(rows) < 2:
        return

    arm = LeverArm(tc.lever_arm, omega)
    graph.add(doppler_factor(tc.Vel(key_idx), rows, pred_ecef, tc.cfg.dop_sigma0,
                             _scalar_cauchy(), pose_key=tc.Pose(key_idx), arm=arm,
                             ecef_T_nav=tc.ecef_T_nav))
    info['doppler_sd_n'] = len(rows)


# ── Non-Holonomic Constraint (NHC) ────────────────────────────────────

def add_mount_prior(graph, values, key, cfg, angle_sigma):
    """Anchor the vehicle frame at the rear axle, allowing pitch and yaw calibration."""
    lever = np.array(cfg.nhc_lever.split(','), dtype=float)
    if lever.shape != (3,) or not np.isfinite(lever).all():
        raise ValueError("NHC_LEVER requires three finite FLU coordinates in meters")
    frame = gtsam.Pose3(gtsam.Rot3(), lever)
    values.insert(key, frame)
    # Pose3 tangent order is rotation then translation. NHC alone cannot resolve roll.
    sigmas = np.array([1e-4, angle_sigma, angle_sigma, 1e-4, 1e-4, 1e-4])
    graph.addPriorPose3(key, frame, gtsam.noiseModel.Diagonal.Sigmas(sigmas))


def mount_std_deg(frame, covariance):
    """Map local rotation covariance to pitch/yaw standard deviations."""
    H = np.empty((3, 3), order='F')
    frame.rotation().rpy(H)
    cov = H[1:] @ covariance[:3, :3] @ H[1:].T
    return np.rad2deg(np.sqrt(np.maximum(np.diag(cov), 0.)))


def nhc_factory(cfg):
    """Build native rear-axle constraints, or disable both axes."""
    sigmas = np.array([cfg.nhc_sigma_lat, cfg.nhc_sigma_vert], dtype=float)
    if np.any(sigmas <= 0):
        return None
    # Older bindings silently interpret the same key as a Point3.
    if not hasattr(gtsam.NhcFactor, 'body_P_vehicle'):
        raise RuntimeError("NHC requires GTSAM with Pose3 vehicle-frame keys")
    noise = gtsam.noiseModel.Diagonal.Sigmas(sigmas)
    return lambda pose, vel, mount, omega: gtsam.NhcFactor(pose, vel, omega, mount, noise)

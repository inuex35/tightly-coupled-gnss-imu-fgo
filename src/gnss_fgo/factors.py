"""GTSAM factor builders (DDPR, DDCP, SD Doppler, NHC)."""

from dataclasses import dataclass, field
from typing import NamedTuple

import gtsam
import numpy as np
from cssrlib.gnss import SAT_SYS_ARR, geodist, sat2prn, uGNSS

from gtsam import (
    ClockElimination,
    DoubleDifferenceCarrierPhaseFactorArm,
    DoubleDifferencePseudorangeFactorArm,
    SingleDifferenceDopplerFactorArm,
    gnss,
)

from .utils import CAUCHY_K, get_wavelengths

# ── Ambiguity seeding ─────────────────────────────────────────────────

_SIGMA_AMB0_GAUGE = 30.0  # loose gauge prior [cyc] so initial code multipath cannot pull N


def init_dd_ambiguity_priors(tc, graph, values, new_amb,
                             existing_estimate, freq, lam, pair_sat_info,
                             seeded_keys=None):
    """Reuse existing smoother arc keys untouched; seed new arcs once clock-free."""
    for item in pair_sat_info:
        sat_id, key_n, cp_rover, cp_base, pr_rover, pr_base = item[:6]
        sat_lam = item[6] if len(item) > 6 else lam
        key_id = (sat_id, freq)
        if key_id in new_amb or values.exists(key_n):
            continue
        if existing_estimate is not None and existing_estimate.exists(key_n):
            new_amb[key_id] = key_n
            continue
        n0_seed = ((cp_rover - cp_base) - (pr_rover - pr_base)) / sat_lam
        values.insert(key_n, n0_seed)
        graph.addPriorDouble(key_n, n0_seed, tc._noise1(_SIGMA_AMB0_GAUGE))
        if seeded_keys is not None:
            seeded_keys.add(key_id)
        new_amb[key_id] = key_n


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


class ReceiverRows(NamedTuple):
    """One satellite's row indices in the rover and base observations."""
    rover: int
    base: int

    def code(self, obs, obsb, f):
        return obs.P[self.rover, f], obsb.P[self.base, f]

    def snr(self, obs, obsb, f):
        return (obs.S[self.rover, f] if hasattr(obs, "S") else 0.0,
                obsb.S[self.base, f] if hasattr(obsb, "S") else 0.0)

    def phase_m(self, obs, obsb, f, wavelength):
        return obs.L[self.rover, f] * wavelength, obsb.L[self.base, f] * wavelength


def sd_snr_weight(snrs) -> float:
    """Dimensionless SD SNR noise scale sqrt(sum_i 2 * _snr_var_scale(snr_i))."""
    return float(np.sqrt(sum(2.0 * _snr_var_scale(s) for s in snrs)))


def sd_obs_sigma(tc, is_pseudorange, snr_r, snr_b, dt_s):
    """Single-difference observation σ [m] such that σ_sd(ref)² + σ_sd(tgt)² == dd_obs_sigma²."""
    cfg = tc.cfg
    fact = cfg.err_eratio_pr if is_pseudorange else 1.0
    a = fact * cfg.err_a
    d = _CLIGHT * _SCLKSTAB * dt_s
    var_sd = 2.0 * (a * a) * (_snr_var_scale(snr_r) + _snr_var_scale(snr_b)) + d * d
    return float(np.sqrt(var_sd))


def dd_obs_sigma(tc, is_pseudorange, snrs, dt_s):
    """SNR-weighted DD observation σ [m] matching zenith varerr at _SNR_REF_DBHZ."""
    cfg = tc.cfg
    fact = cfg.err_eratio_pr if is_pseudorange else 1.0
    a = fact * cfg.err_a
    d = _CLIGHT * _SCLKSTAB * dt_s
    var_dd = sum(2.0 * (a * a) * _snr_var_scale(s) for s in snrs) + 2.0 * (d * d)
    return float(np.sqrt(var_dd))


def _is_bds_geo(prn_sat: int) -> bool:
    """True for BeiDou GEO slots (C1-C5, C59-C63) — excluded from projection."""
    prn = sat2prn(prn_sat)[1]
    return prn <= 5 or 59 <= prn <= 63


def _resolve_arc_amb_key(ctx, sat_id, freq):
    """Advance a live arc or reserve a fresh key after marginalization."""
    sf = (int(sat_id), int(freq))
    if sf in ctx.new_amb:
        return ctx.new_amb[sf]
    tc, est = ctx.tc, ctx.existing_estimate
    st = tc._sat_states.get(sat_id, freq)
    prev = st.amb_key
    if prev is not None:
        st.amb_gen += 1
    key = tc.N(sat_id, freq, st.amb_gen)
    if prev is not None and est is not None and est.exists(prev):
        ctx.values.insert(key, est.atDouble(prev))
        ctx.graph.add(gtsam.BetweenFactorDouble(prev, key, 0.0, tc._noise1(tc.cfg.amb_rw_sigma)))
        ctx.new_amb[sf] = key
    else:
        st.amb_key = None
    return key


@dataclass
class _DdGraphCtx:
    """Shared graph, state, and ambiguity bookkeeping for one DD epoch."""

    tc: object
    graph: object
    values: object
    existing_estimate: object
    new_amb: dict = field(default_factory=dict)
    visible_sat_freqs: set = field(default_factory=set)
    seeded_sat_freqs: set = field(default_factory=set)
    cp_factors: list = field(default_factory=list)
    ifb_keys: dict = field(default_factory=dict)

    def ifb_key(self, symbol, freq):
        """Advance each GLONASS bias at most once per epoch."""
        slot = (symbol, int(freq))
        if slot in self.ifb_keys:
            return self.ifb_keys[slot]
        prior, walk = {"c": (2.0, 1e-3), "g": (0.5, 1e-4)}[symbol]
        states = self.tc._sat_states.ifb
        prev, generation = states.get(slot, (None, -1))
        generation += 1
        key = gtsam.symbol(symbol, (int(freq) << 20) | generation)
        est = self.existing_estimate
        if prev is not None and est is not None and est.exists(prev):
            self.values.insert(key, est.atDouble(prev))
            self.graph.add(gtsam.BetweenFactorDouble(prev, key, 0.0, self.tc._noise1(walk)))
        else:
            self.values.insert(key, 0.0)
            self.graph.addPriorDouble(key, 0.0, self.tc._noise1(prior))
        states[slot] = key, generation
        self.ifb_keys[slot] = key
        return key


def projected_factories(glo, arm):
    """Select code and phase factors for point or lever-arm measurements."""
    if glo:
        if arm is None:
            return gtsam.SatelliteDifferencePseudorangeFactor, gtsam.SatelliteDifferenceCarrierPhaseFactor
        return gtsam.SatelliteDifferencePseudorangeFactorArm, gtsam.SatelliteDifferenceCarrierPhaseFactorArm
    if arm is None:
        return gtsam.DoubleDifferencePseudorangeFactor, gtsam.DoubleDifferenceCarrierPhaseFactor
    return DoubleDifferencePseudorangeFactorArm, DoubleDifferenceCarrierPhaseFactorArm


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
        factor.add(gnss.DifferencedPseudorange(base, sat_base, sat_rover), measured, sigma)
    else:
        # Restore the known base range (including Earth rotation) to the receiver SD.
        factor.add(correction, gnss.Pseudorange(sat_rover), measured + geodist(sat_base, base)[0], sigma)


def add_phase(factor, key, wavelength, base, sat_base, sat_rover, measured, sigma, correction=None):
    if correction is None:
        model = gnss.DifferencedCarrierPhase(wavelength, base, sat_base, sat_rover)
        factor.add(key, model, measured, sigma)
    else:
        model = gnss.CarrierPhase(wavelength, sat_rover)
        factor.add(correction, key, model, measured + geodist(sat_base, base)[0], sigma)


def _scalar_cauchy():
    return gtsam.noiseModel.mEstimator.Cauchy.Create(
        CAUCHY_K, gtsam.noiseModel.mEstimator.Base.ReweightScheme.Scalar)


def build_dd_factors(tc, graph, values, obs, obsb, obs_sd,
                     rs, rsb, sat, el, iu, ir_map,
                     key_pose, lever, existing_estimate=None):
    """Project out one clock per constellation, frequency and observation type."""
    tc._last_cp_factors = []
    if not len(sat) or obsb is None or obs_sd is None:
        return 0, set(), set()
    ctx = _DdGraphCtx(tc, graph, values, existing_estimate)
    arm = gnss.LeverArm(lever, tc.ecef_T_nav)
    args = (key_pose, arm, ClockElimination.Projection, _scalar_cauchy())
    glo_ch = tc.nav.glo_ch or {}
    dt_s = float(tc._epoch_dt)
    groups = {}
    for i, satellite in enumerate(sat):
        s = int(satellite)
        system = SAT_SYS_ARR[s]
        if system not in obs_sd.sig or s not in ir_map or (system == uGNSS.BDS and _is_bds_geo(s)):
            continue
        rows = ReceiverRows(iu[i], ir_map[s])
        wavelengths = get_wavelengths(obs_sd, s, glo_ch=glo_ch)
        points = (tc.base_pt, rsb[rows.base, :3], rs[rows.rover, :3])
        for f in range(tc.nav.nf):
            if obs_sd.P[i, f] == 0:
                continue
            code = rows.code(obs, obsb, f)
            if 0 in code:
                continue
            snr = rows.snr(obs, obsb, f)
            codes, phases = groups.setdefault((system, f), ([], []))
            codes.append((s, points, code, snr))
            if obs_sd.L[i, f] == 0 or f >= len(wavelengths) or wavelengths[f] <= 0:
                continue
            lam = wavelengths[f]
            phase = rows.phase_m(obs, obsb, f, lam)
            if 0 not in phase:
                phases.append((s, points, code, snr, phase, lam))

    n_dd = 0
    for (system, f), (codes, phases) in sorted(groups.items()):
        if len(codes) < 2:
            continue
        is_glo = system == uGNSS.GLO
        code_factor, phase_factor = projected_factories(is_glo, arm)
        pf = code_factor(*args)
        for s, points, code, snr in codes:
            bias = add_correction(graph, values, ctx.ifb_key("c", f), glo_ch.get(s, 0)) if is_glo else None
            add_code(pf, *points, code[0] - code[1], sd_obs_sigma(tc, True, *snr, dt_s), bias)
        graph.add(pf)
        n_dd += len(codes) - 1

        if len(phases) < 2:
            continue
        cf = phase_factor(*args)
        metadata = []
        for s, points, code, snr, phase, lam in phases:
            ctx.visible_sat_freqs.add((s, f))
            key = _resolve_arc_amb_key(ctx, s, f)
            init_dd_ambiguity_priors(tc, graph, values, ctx.new_amb, existing_estimate,
                                     f, lam, [(s, key, *phase, *code)], ctx.seeded_sat_freqs)
            sigma = sd_obs_sigma(tc, False, *snr, dt_s)
            bias = add_correction(graph, values, ctx.ifb_key("g", f), glo_ch.get(s, 0)) if is_glo else None
            add_phase(cf, key, lam, *points, phase[0] - phase[1], sigma, bias)
            metadata.append((s, sigma))
        graph.add(cf)
        n_dd += len(phases) - 1
        if not is_glo and len(phases) >= 3:
            ctx.cp_factors.append((cf, f, lam, metadata))
    for (s, f), k in ctx.new_amb.items():
        tc._sat_states.get(s, f).amb_key = k
    tc._last_cp_factors = ctx.cp_factors
    return n_dd, ctx.visible_sat_freqs, ctx.seeded_sat_freqs


# ── Single-differenced Doppler factors ────────────────────────────────

class DopplerObservation(NamedTuple):
    sat: int
    position: np.ndarray
    velocity: np.ndarray
    hz: float
    wavelength: float
    snr: float


def doppler_observation(obs, signals, rs, vs, i, sat, glo_ch, nf):
    """Pick the first usable frequency per satellite for geometry-based Doppler."""
    if i >= obs.D.shape[0]:
        return None
    wavelengths = None
    for f, hz in enumerate(obs.D[i, :nf]):
        if hz == 0.0:
            continue
        if wavelengths is None:
            wavelengths = get_wavelengths(signals, sat, glo_ch=glo_ch)
        if f < len(wavelengths) and wavelengths[f] > 0:
            snr = float(obs.S[i, f]) if hasattr(obs, "S") else 0.0
            return DopplerObservation(sat, rs[i, :3], vs[i, :3], float(hz),
                                      float(wavelengths[f]), snr)
    return None


def _doppler_rows(tc, obs, obs_sd, rs, vs, sat, el, iu):
    if obs_sd is None:
        return []
    rows = []
    for s, i in zip(sat, iu):
        row = doppler_observation(obs, obs_sd, rs, vs, i, int(s), tc.nav.glo_ch, tc.nav.nf)
        if row is not None:
            rows.append(row)
    return rows


def sd_doppler_sat_sigma(sigma0: float, snr_dbhz: float) -> float:
    """Per-satellite SNR-weighted SD Doppler σ [m/s]."""
    return sigma0 * float(np.sqrt(_snr_var_scale(snr_dbhz)))


def fill_sd_doppler(factor, rows, receiver, sigma0):
    """Add reference-minus-target range rates for one epoch and return the reference."""
    sigmas = [sd_doppler_sat_sigma(sigma0, row.snr) for row in rows]
    i_ref = int(np.argmin(sigmas))
    ref = rows[i_ref]
    ref_rate = gnss.RangeRate(ref.position, ref.velocity, receiver, 0.0)
    for i, row in enumerate(rows):
        if i == i_ref:
            continue
        rate = gnss.RangeRate(row.position, row.velocity, receiver, 0.0)
        measured = row.hz * row.wavelength - ref.hz * ref.wavelength
        factor.add(gnss.InterSatRangeRate(ref_rate, rate), measured,
                   float(np.hypot(sigmas[i_ref], sigmas[i])))
    return ref.sat


def _unbiased_gyro(tc, gyro_mean):
    if gyro_mean is None:
        return np.zeros(3)
    bias_gyro = tc.tc_bias.gyroscope() if tc.tc_bias is not None else np.zeros(3)
    return np.asarray(gyro_mean, dtype=float) - bias_gyro


def add_sd_doppler_factors(tc, graph, key_idx, obs, obs_sd, rs, vs, sat, el,
                           iu, pred_ecef, gyro_mean, info):
    """Add clock-free SD Doppler factors against the highest-SNR reference sat."""
    if key_idx is None:
        return
    sigma = float(tc.cfg.dop_sigma0)

    rows = _doppler_rows(tc, obs, obs_sd, rs, vs, sat, el, iu)
    if len(rows) < 2:
        return

    omega = _unbiased_gyro(tc, gyro_mean)

    key_idx = int(key_idx)
    lever = np.asarray(tc.lever_arm_tc, dtype=float)
    rr = np.asarray(pred_ecef, dtype=float)
    arm = gnss.LeverArm(lever, omega, tc.ecef_T_nav)
    robust = _scalar_cauchy()
    sd_dop = SingleDifferenceDopplerFactorArm(tc.Pose(key_idx), tc.Vel(key_idx), arm, robust)
    ref = fill_sd_doppler(sd_dop, rows, rr, sigma)
    graph.add(sd_dop)
    info['doppler_sd_n'] = len(rows) - 1
    info['doppler_sd_ref'] = ref


# ── Non-Holonomic Constraint (NHC) ────────────────────────────────────

def add_nhc_factor(tc, graph, key_idx, gyro_mean=None):
    """Non-Holonomic Constraint at rear-axle pivot in the FLU body frame."""
    sig_lat = float(tc.cfg.nhc_sigma_lat)
    sig_vert = float(tc.cfg.nhc_sigma_vert)
    if sig_lat <= 0 or sig_vert <= 0:
        return False
    lever = getattr(tc, '_nhc_lever', None)
    if lever is None:
        lever = np.array([float(x) for x in tc.cfg.nhc_lever.split(',')], dtype=float)
    omega = _unbiased_gyro(tc, gyro_mean)
    noise = gtsam.noiseModel.Diagonal.Sigmas(
        np.array([sig_lat, sig_vert]))
    graph.add(gtsam.NhcFactorCalib(
        tc.Pose(key_idx), tc.Vel(key_idx), tc.Mount(key_idx), omega,
        np.asarray(lever, dtype=float), noise))
    return True

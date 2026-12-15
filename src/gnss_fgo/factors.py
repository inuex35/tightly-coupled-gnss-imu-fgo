"""GTSAM factor builders (DDPR, DDCP, SD Doppler, NHC)."""

from dataclasses import dataclass, field

import gtsam
import numpy as np
from cssrlib.gnss import SAT_SYS_ARR, sat2prn, uGNSS

from ._extra_factors import (
    DoubleDifferenceCarrierPhaseIfbFactorArm,
    DoubleDifferencePseudorangeIfbFactorArm,
)
from gtsam import (
    DopplerMeasurement,
    SingleDifferenceDopplerFactorArm,
    SingleDifferenceDopplerMeasurement,
)
from .utils import CAUCHY_K, cauchy_noise, get_wavelengths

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


def dd_snr_weight(snrs) -> float:
    """Dimensionless DD SNR noise scale sqrt(sum_i 2 * _snr_var_scale(snr_i))."""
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


def ref_sat_var_proxy(el_rad: float, snr_dbhz: float = 0.0) -> float:
    """Variance proxy σ² ∝ _snr_var_scale(snr) / sin²(el) for DD ref-sat selection."""
    sin_el = max(float(np.sin(el_rad)), 0.1)
    return _snr_var_scale(snr_dbhz) / (sin_el * sin_el)


def max_snr_per_sat(obs, iu, nf: int) -> np.ndarray:
    """Per-satellite max C/N0 [dB-Hz] across up to ``nf`` bands (0.0 if absent)."""
    ns = len(iu)
    out = np.zeros(ns)
    if not hasattr(obs, "S") or ns == 0:
        return out
    n_cols = min(int(nf), obs.S.shape[1])
    for i, row_u in enumerate(iu):
        vals = [obs.S[row_u, f] for f in range(n_cols) if obs.S[row_u, f] > 0]
        if vals:
            out[i] = max(vals)
    return out


def pick_ref_sat(candidates, sat_of, el_of, snr_of=None, sys_id=None,
                 exclude_bds_geo=True):
    """Pick candidate with minimum ref_sat_var_proxy, excluding BDS GEO when possible."""
    if exclude_bds_geo and sys_id == uGNSS.BDS:
        pool = [c for c in candidates if not _is_bds_geo(int(sat_of(c)))] or list(candidates)
    else:
        pool = list(candidates)
    return min(pool, key=lambda c: ref_sat_var_proxy(
        el_of(c), 0.0 if snr_of is None else snr_of(c)))


def _pick_ref_sat_idx(tc, sys_id, idx_sys, sat, el, snr=None):
    """Select the non-BDS-GEO reference satellite with minimum estimated variance."""
    prev_ref = tc._sat_states.ref_sats.get(sys_id)
    sats_in_sys = [sat[i] for i in idx_sys]
    if (prev_ref is not None and prev_ref in sats_in_sys
            and not (sys_id == uGNSS.BDS and _is_bds_geo(prev_ref))):
        return idx_sys[sats_in_sys.index(prev_ref)], prev_ref
    ref_idx = pick_ref_sat(
        idx_sys, sat_of=lambda i: sat[i], el_of=lambda i: el[i],
        snr_of=None if snr is None else (lambda i: snr[i]), sys_id=sys_id)
    return int(ref_idx), sat[ref_idx]


def _is_bds_geo(prn_sat: int) -> bool:
    """True for BeiDou GEO slots (C1-C5, C59-C63) — excluded as DD ref."""
    prn = sat2prn(prn_sat)[1]
    return prn <= 5 or 59 <= prn <= 63


def _resolve_arc_amb_key(tc, graph, values, new_amb, existing_estimate, sat_id, freq):
    """Return the active ambiguity symbol for (sat_id, freq).

    Chains a random-walk ``BetweenFactorDouble`` step while the previous arc
    symbol stays in the smoother, or allocates a fresh symbol if it was
    marginalized out.
    """
    sf = (int(sat_id), int(freq))
    if sf in new_amb:
        return new_amb[sf]
    st = tc._sat_states.get(sat_id, freq)
    if (st.amb_key is not None
            and existing_estimate is not None
            and existing_estimate.exists(st.amb_key)):
        k_old = st.amb_key
        st.amb_gen += 1
        k_new = tc.N(sat_id, freq, st.amb_gen)
        values.insert(k_new, existing_estimate.atDouble(k_old))
        graph.add(gtsam.BetweenFactorDouble(
            k_old, k_new, 0.0, tc._noise1(float(tc.cfg.amb_rw_sigma))))
        new_amb[sf] = k_new
        return k_new
    if st.amb_key is not None:
        st.amb_key = None
        st.amb_gen += 1
    return tc.N(sat_id, freq, st.amb_gen)


@dataclass
class _DdGraphCtx:
    """Shared graph, state, and ambiguity bookkeeping for one DD epoch."""

    tc: object
    graph: object
    values: object
    key_pose: int
    lever: object
    existing_estimate: object
    new_amb: dict
    visible_sat_freqs: set
    seeded_sat_freqs: set
    cp_factors: list = field(default_factory=list)
    glo_ifb_keys: dict = field(default_factory=dict)
    glo_code_ifb_keys: dict = field(default_factory=dict)


def _resolve_ifb_key(ctx: _DdGraphCtx, freq: int, cache: dict, state_attr: str,
                     sym_char: str, prior_sigma: float, rw_sigma: float):
    """Resolve or advance per-frequency IFB key for FixedLagSmoother."""
    f = int(freq)
    if f in cache:
        return cache[f]
    ifb_map = getattr(ctx.tc._sat_states, state_attr, None)
    if ifb_map is None:
        ifb_map = {}
        setattr(ctx.tc._sat_states, state_attr, ifb_map)
    prev_key, gen = ifb_map.get(f, (None, 0))
    if (prev_key is not None and ctx.existing_estimate is not None
            and ctx.existing_estimate.exists(prev_key)):
        gen += 1
        key_ifb = gtsam.symbol(sym_char, (f << 20) | gen)
        ctx.values.insert(key_ifb, ctx.existing_estimate.atDouble(prev_key))
        ctx.graph.add(gtsam.BetweenFactorDouble(
            prev_key, key_ifb, 0.0, gtsam.noiseModel.Isotropic.Sigma(1, rw_sigma)))
    else:
        if prev_key is not None:
            gen += 1
        key_ifb = gtsam.symbol(sym_char, (f << 20) | gen)
        ctx.values.insert(key_ifb, 0.0)
        ctx.graph.addPriorDouble(
            key_ifb, 0.0, gtsam.noiseModel.Isotropic.Sigma(1, prior_sigma))
    ifb_map[f] = (key_ifb, gen)
    cache[f] = key_ifb
    return key_ifb


def _resolve_glo_ifb_key(ctx: _DdGraphCtx, freq: int):
    return _resolve_ifb_key(ctx, freq, ctx.glo_ifb_keys, "glo_ifb", "g", 0.5, 1e-4)


def _resolve_glo_code_ifb_key(ctx: _DdGraphCtx, freq: int):
    return _resolve_ifb_key(ctx, freq, ctx.glo_code_ifb_keys, "glo_code_ifb", "c", 2.0, 1e-3)


def _build_glo_cp_pair(ctx: _DdGraphCtx, ref_sat, j_sat, f, lam_ref, lam_j,
                       delta_ch, sat_pts, pr_obs, cp_obs, sigma):
    """Add ambiguity/IFB priors and one GlonassDoubleDifferenceCarrierPhaseIfbFactorArm."""
    cp_ref_r, cp_ref_b, cp_j_r, cp_j_b = cp_obs
    ctx.visible_sat_freqs.add((int(ref_sat), int(f)))
    ctx.visible_sat_freqs.add((int(j_sat), int(f)))

    key_n_ref = _resolve_arc_amb_key(
        ctx.tc, ctx.graph, ctx.values, ctx.new_amb, ctx.existing_estimate, ref_sat, f)
    key_n_j = _resolve_arc_amb_key(
        ctx.tc, ctx.graph, ctx.values, ctx.new_amb, ctx.existing_estimate, j_sat, f)
    pr_ref_r, pr_ref_b, pr_j_r, pr_j_b = pr_obs
    init_dd_ambiguity_priors(
        ctx.tc, ctx.graph, ctx.values, ctx.new_amb,
        ctx.existing_estimate, f, lam_ref,
        ((ref_sat, key_n_ref, cp_ref_r, cp_ref_b, pr_ref_r, pr_ref_b, lam_ref),
         (j_sat, key_n_j, cp_j_r, cp_j_b, pr_j_r, pr_j_b, lam_j)),
        seeded_keys=ctx.seeded_sat_freqs)
    key_ifb = _resolve_glo_ifb_key(ctx, f)

    ref_pt, j_pt, ref_base_pt, j_base_pt = sat_pts
    factor = DoubleDifferenceCarrierPhaseIfbFactorArm(
        ctx.key_pose, key_n_ref, key_n_j, key_ifb,
        cp_ref_r, cp_ref_b, cp_j_r, cp_j_b,
        ref_pt, j_pt, ref_base_pt, j_base_pt, ctx.tc.base_pt,
        lam_ref, lam_j, float(delta_ch),
        ctx.lever, ctx.tc.ecef_T_nav, cauchy_noise(sigma))
    ctx.graph.add(factor)
    ctx.cp_factors.append((int(ref_sat), int(j_sat), int(f), 0.0, float(sigma), factor))
    return 1


def _build_cp_pair(ctx: _DdGraphCtx, ref_sat, j_sat, f, lam,
                   sat_pts, pr_obs, cp_obs, sigma):
    """Add ambiguity priors and one DoubleDifferenceCarrierPhaseFactorArm."""
    cp_ref_r, cp_ref_b, cp_j_r, cp_j_b = cp_obs
    ctx.visible_sat_freqs.add((int(ref_sat), int(f)))
    ctx.visible_sat_freqs.add((int(j_sat), int(f)))

    key_n_ref = _resolve_arc_amb_key(
        ctx.tc, ctx.graph, ctx.values, ctx.new_amb, ctx.existing_estimate, ref_sat, f)
    key_n_j = _resolve_arc_amb_key(
        ctx.tc, ctx.graph, ctx.values, ctx.new_amb, ctx.existing_estimate, j_sat, f)
    pr_ref_r, pr_ref_b, pr_j_r, pr_j_b = pr_obs
    init_dd_ambiguity_priors(
        ctx.tc, ctx.graph, ctx.values, ctx.new_amb,
        ctx.existing_estimate, f, lam,
        ((ref_sat, key_n_ref, cp_ref_r, cp_ref_b, pr_ref_r, pr_ref_b),
         (j_sat, key_n_j, cp_j_r, cp_j_b, pr_j_r, pr_j_b)),
        seeded_keys=ctx.seeded_sat_freqs)

    ref_pt, j_pt, ref_base_pt, j_base_pt = sat_pts
    factor = gtsam.DoubleDifferenceCarrierPhaseFactorArm(
        ctx.key_pose, key_n_ref, key_n_j,
        cp_ref_r, cp_ref_b, cp_j_r, cp_j_b,
        ref_pt, j_pt, ref_base_pt, j_base_pt, ctx.tc.base_pt, lam,
        ctx.lever, ctx.tc.ecef_T_nav, cauchy_noise(sigma))
    ctx.graph.add(factor)
    ctx.cp_factors.append((int(ref_sat), int(j_sat), int(f), float(lam), float(sigma), factor))
    return 1


def build_dd_factors(tc, graph, values, obs, obsb, obs_sd,
                     rs, rsb, sat, el, iu, ir_map,
                     key_pose, lever, existing_estimate=None, snr=None):
    """Build pure C++ DDPR + DDCP factors; return (n_dd, visible_sat_freqs, seeded_sat_freqs)."""
    ns = len(sat)
    tc._last_cp_factors = []
    if ns == 0 or obsb is None or obs_sd is None:
        return 0, set(), set()
    nf = tc.nav.nf
    dt_s = float(tc._epoch_dt)
    snr_per_sat = max_snr_per_sat(obs, iu, nf) if snr is None else snr
    ctx = _DdGraphCtx(
        tc=tc, graph=graph, values=values, key_pose=key_pose, lever=lever,
        existing_estimate=existing_estimate, new_amb={},
        visible_sat_freqs=set(), seeded_sat_freqs=set(),
    )
    n_dd = 0
    sat_sys_for_obs = SAT_SYS_ARR[np.asarray(sat[:ns], dtype=np.int32)]

    pr_robust = gtsam.noiseModel.mEstimator.Cauchy.Create(CAUCHY_K)
    for sys_id in sorted(obs_sd.sig.keys(), key=int):
        idx_sys = np.where(sat_sys_for_obs == int(sys_id))[0].tolist()
        if len(idx_sys) < 2:
            continue
        ref_idx, ref_sat = _pick_ref_sat_idx(tc, sys_id, idx_sys, sat, el, snr_per_sat)
        tc._sat_states.ref_sats[sys_id] = ref_sat
        if ref_sat not in ir_map:
            continue
        lams = get_wavelengths(obs_sd, ref_sat, glo_ch=tc.nav.glo_ch)
        ref_pt = gtsam.Point3(*rs[iu[ref_idx], :3])
        ref_base_pt = gtsam.Point3(*rsb[ir_map[ref_sat], :3])
        pr_batches = {}  # f -> (ref_meas, [tgt_meas, ...])
        for j_idx in idx_sys:
            if j_idx == ref_idx:
                continue
            j_sat = sat[j_idx]
            if j_sat not in ir_map or (SAT_SYS_ARR[j_sat] == uGNSS.BDS and _is_bds_geo(j_sat)):
                continue
            j_pt = gtsam.Point3(*rs[iu[j_idx], :3])
            j_base_pt = gtsam.Point3(*rsb[ir_map[j_sat], :3])
            sat_pts = (ref_pt, j_pt, ref_base_pt, j_base_pt)
            for f in range(nf):
                if obs_sd.P[ref_idx, f] == 0 or obs_sd.P[j_idx, f] == 0:
                    continue
                pr_obs = (
                    obs.P[iu[ref_idx], f],
                    obsb.P[ir_map[ref_sat], f],
                    obs.P[iu[j_idx], f],
                    obsb.P[ir_map[j_sat], f],
                )
                if 0 in pr_obs:
                    continue
                has_s_r = hasattr(obs, "S")
                has_s_b = hasattr(obsb, "S")
                snrs = (
                    obs.S[iu[ref_idx], f] if has_s_r else 0.0,
                    obsb.S[ir_map[ref_sat], f] if has_s_b else 0.0,
                    obs.S[iu[j_idx], f] if has_s_r else 0.0,
                    obsb.S[ir_map[j_sat], f] if has_s_b else 0.0,
                )
                sigma_cp = dd_obs_sigma(tc, False, snrs, dt_s)
                if sys_id == uGNSS.GLO:
                    sigma_pr = dd_obs_sigma(tc, True, snrs, dt_s)
                    glo_ch = tc.nav.glo_ch or {}
                    delta_ch = glo_ch.get(int(ref_sat), 0) - glo_ch.get(int(j_sat), 0)
                    key_cifb = _resolve_glo_code_ifb_key(ctx, f)
                    graph.add(DoubleDifferencePseudorangeIfbFactorArm(
                        key_pose, key_cifb, *pr_obs, *sat_pts, tc.base_pt,
                        float(delta_ch), lever, tc.ecef_T_nav, cauchy_noise(sigma_pr)))
                else:
                    if f not in pr_batches:
                        sig_ref = sd_obs_sigma(tc, True, snrs[0], snrs[1], dt_s)
                        ref_meas = gtsam.SingleDifferencePseudorangeMeasurement(
                            pr_obs[0], pr_obs[1], ref_pt, ref_base_pt, sig_ref)
                        pr_batches[f] = (ref_meas, [])
                    sig_tgt = sd_obs_sigma(tc, True, snrs[2], snrs[3], dt_s)
                    pr_batches[f][1].append(
                        gtsam.SingleDifferencePseudorangeMeasurement(
                            pr_obs[2], pr_obs[3], j_pt, j_base_pt, sig_tgt))
                n_dd += 1
                if obs_sd.L[ref_idx, f] == 0 or obs_sd.L[j_idx, f] == 0:
                    continue
                if sys_id == uGNSS.GLO:
                    lams_j = get_wavelengths(obs_sd, j_sat, glo_ch=tc.nav.glo_ch)
                    lam_ref = lams[f] if f < len(lams) else 0.0
                    lam_j = lams_j[f] if f < len(lams_j) else 0.0
                    if lam_ref <= 0 or lam_j <= 0:
                        continue
                    cp_obs = (
                        obs.L[iu[ref_idx], f] * lam_ref,
                        obsb.L[ir_map[ref_sat], f] * lam_ref,
                        obs.L[iu[j_idx], f] * lam_j,
                        obsb.L[ir_map[j_sat], f] * lam_j,
                    )
                    if 0 in cp_obs:
                        continue
                    glo_ch = tc.nav.glo_ch or {}
                    delta_ch = glo_ch.get(int(ref_sat), 0) - glo_ch.get(int(j_sat), 0)
                    n_dd += _build_glo_cp_pair(
                        ctx, ref_sat, j_sat, f, lam_ref, lam_j, delta_ch,
                        sat_pts, pr_obs, cp_obs, sigma_cp)
                    continue
                if f >= len(lams) or lams[f] <= 0:
                    continue
                lam = lams[f]
                cp_obs = (
                    obs.L[iu[ref_idx], f] * lam,
                    obsb.L[ir_map[ref_sat], f] * lam,
                    obs.L[iu[j_idx], f] * lam,
                    obsb.L[ir_map[j_sat], f] * lam,
                )
                if 0 in cp_obs:
                    continue
                n_dd += _build_cp_pair(
                    ctx, ref_sat, j_sat, f, lam, sat_pts, pr_obs, cp_obs, sigma_cp)
        for ref_meas, tgt_list in pr_batches.values():
            graph.add(gtsam.DoubleDifferencePseudorangeFactorArm(
                key_pose, tc.base_pt, lever, tc.ecef_T_nav,
                ref_meas, tgt_list, pr_robust))
    for (s, f), k in ctx.new_amb.items():
        tc._sat_states.get(s, f).amb_key = k
    tc._last_cp_factors = ctx.cp_factors
    return n_dd, ctx.visible_sat_freqs, ctx.seeded_sat_freqs


# ── Single-differenced Doppler factors ────────────────────────────────

def _doppler_rows(tc, obs, obs_sd, rs, vs, sat, el, iu):
    """Collect (sat, sat_pos, sat_vel, doppler_hz, wavelength_m, snr_dbhz)."""
    if obs_sd is None or len(iu) == 0:
        return []
    rows = []
    has_s = hasattr(obs, "S")
    for si, i_obs in enumerate(iu):
        s = int(sat[si])
        if i_obs >= obs.D.shape[0]:
            continue
        lams = None
        # Use the first valid frequency per satellite (SD Doppler is geometry-based).
        for f in range(min(tc.nav.nf, obs.D.shape[1])):
            d_obs = obs.D[i_obs, f]
            if d_obs == 0.0:
                continue
            if lams is None:
                lams = get_wavelengths(obs_sd, s, glo_ch=tc.nav.glo_ch)
            if f < len(lams) and lams[f] > 0:
                snr = float(obs.S[i_obs, f]) if has_s else 0.0
                rows.append((s, rs[i_obs, :3], vs[i_obs, :3],
                             float(d_obs), float(lams[f]), snr))
                break
    return rows


def sd_doppler_sat_sigma(sigma0: float, snr_dbhz: float) -> float:
    """Per-satellite SNR-weighted SD Doppler σ [m/s]."""
    return sigma0 * float(np.sqrt(_snr_var_scale(snr_dbhz)))


def add_sd_doppler_factors(tc, graph, key_idx, obs, obs_sd, rs, vs, sat, el,
                           iu, pred_ecef, gyro_mean, info):
    """Add clock-free SD Doppler factors against the highest-SNR reference sat."""
    if key_idx is None:
        return
    sigma = float(tc.cfg.dop_sigma0)

    rows = _doppler_rows(tc, obs, obs_sd, rs, vs, sat, el, iu)
    if len(rows) < 2:
        return

    sigmas = [sd_doppler_sat_sigma(sigma, r[5]) for r in rows]
    i_ref = int(np.argmin(sigmas))
    ref, sigma_ref = rows[i_ref], sigmas[i_ref]

    omega = np.zeros(3)
    if gyro_mean is not None:
        bias_gyro = (tc.tc_bias.gyroscope() if tc.tc_bias is not None
                     else np.zeros(3))
        omega = np.asarray(gyro_mean, dtype=float) - bias_gyro

    key_idx = int(key_idx)
    lever = np.asarray(tc.lever_arm_tc, dtype=float)
    rr = np.asarray(pred_ecef, dtype=float)
    ref_meas = DopplerMeasurement(
        ref[3], ref[4],
        np.asarray(ref[1], dtype=float), np.asarray(ref[2], dtype=float),
        rr, 0.0, float(sigma_ref))
    meas = [
        SingleDifferenceDopplerMeasurement(
            DopplerMeasurement(
                row[3], row[4],
                np.asarray(row[1], dtype=float), np.asarray(row[2], dtype=float),
                rr, 0.0, float(sig)),
            ref_meas)
        for row, sig in zip(rows, sigmas)
        if row is not ref
    ]
    robust = gtsam.noiseModel.mEstimator.Cauchy.Create(CAUCHY_K)
    graph.add(SingleDifferenceDopplerFactorArm(
        tc.Pose(key_idx), tc.Vel(key_idx),
        lever, tc.ecef_T_nav, omega, meas, robust))
    info['doppler_sd_n'] = len(meas)
    info['doppler_sd_ref'] = int(ref[0])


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
    if gyro_mean is not None:
        bias_gyro = (tc.tc_bias.gyroscope() if tc.tc_bias is not None
                     else np.zeros(3))
        omega = np.asarray(gyro_mean - bias_gyro, dtype=float)
    else:
        omega = np.zeros(3)
    noise = gtsam.noiseModel.Diagonal.Sigmas(
        np.array([sig_lat, sig_vert]))
    graph.add(gtsam.NhcFactorCalib(
        tc.Pose(key_idx), tc.Vel(key_idx), tc.Mount(key_idx), omega,
        np.asarray(lever, dtype=float), noise))
    return True

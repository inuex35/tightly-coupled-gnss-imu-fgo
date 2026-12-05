"""GTSAM factor builders (DDPR, DDCP, SD Doppler, NHC)."""

from dataclasses import dataclass, field
import math

import gtsam
import numpy as np
from cssrlib.gnss import SAT_SYS_ARR, sat2prn, uGNSS

from .utils import cauchy_noise, get_wavelengths

# ── Ambiguity seeding ─────────────────────────────────────────────────

_SIGMA_AMB0_GAUGE = 30.0  # loose gauge prior [cyc] so initial code multipath cannot pull N
_SIGMA_IFB_PRIOR = 5.0    # loose prior [m/ch] on GLONASS FDMA code IFB slope


def _ifb_key(freq: int) -> int:
    return gtsam.symbol('i', int(freq))


def _ensure_ifb_key(tc, graph, values, existing_estimate, freq: int, seeded_ifb: set):
    """Insert GLONASS IFB slope key once per frequency with a loose prior."""
    k_ifb = _ifb_key(freq)
    if freq in seeded_ifb or values.exists(k_ifb):
        return k_ifb
    seeded_ifb.add(freq)
    if existing_estimate is not None and existing_estimate.exists(k_ifb):
        return k_ifb
    values.insert(k_ifb, 0.0)
    graph.addPriorDouble(k_ifb, 0.0, tc._noise1(_SIGMA_IFB_PRIOR))
    return k_ifb


def init_dd_ambiguity_priors(tc, graph, values, new_amb,
                             existing_estimate, freq, lam, pair_sat_info,
                             seeded_keys=None):
    """Reuse existing smoother arc keys untouched; seed new arcs once clock-free."""
    for sat_id, key_n, cp_rover, cp_base, pr_rover, pr_base in pair_sat_info:
        key_id = (sat_id, freq)
        if key_id in new_amb or values.exists(key_n):
            continue
        if existing_estimate is not None and existing_estimate.exists(key_n):
            new_amb[key_id] = key_n
            continue
        lam_s = lam[sat_id] if isinstance(lam, dict) else lam
        n0_seed = ((cp_rover - cp_base) - (pr_rover - pr_base)) / lam_s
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
    if snr_dbhz <= 0 or not math.isfinite(snr_dbhz):
        return 1.0
    delta = _SNR_REF_DBHZ - (snr_dbhz if snr_dbhz > _SNR_MIN_DBHZ else _SNR_MIN_DBHZ)
    return 10.0 ** (delta * 0.1) if delta > 0.0 else 1.0


def dd_snr_weight(snrs) -> float:
    """Dimensionless DD SNR noise scale sqrt(sum_i 2 * _snr_var_scale(snr_i))."""
    total = 0.0
    for s in snrs:
        total += 2.0 * _snr_var_scale(s)
    return math.sqrt(total)


def dd_obs_sigma(tc, is_pseudorange, snrs, dt_s):
    """SNR-weighted DD observation σ [m] matching zenith varerr at _SNR_REF_DBHZ."""
    cfg = tc.cfg
    a = (cfg.err_eratio_pr if is_pseudorange else 1.0) * cfg.err_a
    a2 = 2.0 * a * a
    d = _CLIGHT * _SCLKSTAB * dt_s
    var_dd = 2.0 * d * d
    for s in snrs:
        var_dd += a2 * _snr_var_scale(s)
    return math.sqrt(var_dd)


def _pick_ref_sat_idx(tc, sys_id, idx_sys, sat, el):
    """Select the highest-elevation non-BDS-GEO reference satellite."""
    prev_ref = tc._sat_states.ref_sats.get(sys_id)
    sats_in_sys = [sat[i] for i in idx_sys]
    prev_is_geo = (sys_id == uGNSS.BDS and prev_ref is not None
                   and _is_bds_geo(prev_ref))
    if prev_ref is not None and prev_ref in sats_in_sys and not prev_is_geo:
        return idx_sys[sats_in_sys.index(prev_ref)], prev_ref

    pool = [i for i in idx_sys
            if not (sys_id == uGNSS.BDS and _is_bds_geo(sat[i]))]
    if not pool:
        pool = idx_sys
    pool_arr = np.array(pool)
    ref_idx = int(pool_arr[np.argmax(el[pool_arr])])
    return ref_idx, sat[ref_idx]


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


def _build_cp_pair(ctx: _DdGraphCtx, ref_sat, j_sat, f, lam,
                   sat_pts, pr_obs, cp_obs, sigma):
    """Add ambiguity priors and one DoubleDifferenceCarrierPhaseFactorArm."""
    cp_ref_r, cp_ref_b, cp_j_r, cp_j_b = cp_obs
    ctx.visible_sat_freqs.add((int(ref_sat), int(f)))
    ctx.visible_sat_freqs.add((int(j_sat), int(f)))

    if isinstance(lam, tuple):
        lam_ref, lam_j = lam
        lam_arg = {ref_sat: lam_ref, j_sat: lam_j}
    else:
        lam_ref = lam_j = lam
        lam_arg = lam

    key_n_ref = _resolve_arc_amb_key(
        ctx.tc, ctx.graph, ctx.values, ctx.new_amb, ctx.existing_estimate, ref_sat, f)
    key_n_j = _resolve_arc_amb_key(
        ctx.tc, ctx.graph, ctx.values, ctx.new_amb, ctx.existing_estimate, j_sat, f)
    pr_ref_r, pr_ref_b, pr_j_r, pr_j_b = pr_obs
    init_dd_ambiguity_priors(
        ctx.tc, ctx.graph, ctx.values, ctx.new_amb,
        ctx.existing_estimate, f, lam_arg,
        ((ref_sat, key_n_ref, cp_ref_r, cp_ref_b, pr_ref_r, pr_ref_b),
         (j_sat, key_n_j, cp_j_r, cp_j_b, pr_j_r, pr_j_b)),
        seeded_keys=ctx.seeded_sat_freqs)

    ref_pt, j_pt, ref_base_pt, j_base_pt = sat_pts
    if lam_ref != lam_j:
        factor = gtsam.DoubleDifferenceCarrierPhaseFactorArm(
            ctx.key_pose, key_n_ref, key_n_j,
            cp_ref_r, cp_ref_b, cp_j_r, cp_j_b,
            ref_pt, j_pt, ref_base_pt, j_base_pt, ctx.tc.base_pt,
            lam_ref, lam_j, ctx.lever, ctx.tc.ecef_T_nav, cauchy_noise(sigma))
    else:
        factor = gtsam.DoubleDifferenceCarrierPhaseFactorArm(
            ctx.key_pose, key_n_ref, key_n_j,
            cp_ref_r, cp_ref_b, cp_j_r, cp_j_b,
            ref_pt, j_pt, ref_base_pt, j_base_pt, ctx.tc.base_pt, lam_ref,
            ctx.lever, ctx.tc.ecef_T_nav, cauchy_noise(sigma))
    ctx.graph.add(factor)
    ctx.cp_factors.append((int(ref_sat), int(j_sat), int(f), factor))
    return 1


def build_dd_factors(tc, graph, values, obs, obsb, obs_sd,
                     rs, rsb, sat, el, iu, ir_map,
                     key_pose, lever, existing_estimate=None):
    """Build pure C++ DDPR + DDCP factors; return (n_dd, visible_sat_freqs, seeded_sat_freqs)."""
    ns = len(sat)
    if ns == 0 or obsb is None or obs_sd is None:
        return 0, set(), set()
    nf = tc.nav.nf
    dt_s = float(tc._epoch_dt)
    ctx = _DdGraphCtx(
        tc=tc, graph=graph, values=values, key_pose=key_pose, lever=lever,
        existing_estimate=existing_estimate, new_amb={},
        visible_sat_freqs=set(), seeded_sat_freqs=set(),
    )
    n_dd = 0
    seeded_ifb = set()
    sat_sys_for_obs = SAT_SYS_ARR[np.asarray(sat[:ns], dtype=np.int32)]

    for sys_id in sorted(obs_sd.sig.keys(), key=int):
        idx_sys = np.where(sat_sys_for_obs == int(sys_id))[0].tolist()
        if len(idx_sys) < 2:
            continue
        ref_idx, ref_sat = _pick_ref_sat_idx(tc, sys_id, idx_sys, sat, el)
        tc._sat_states.ref_sats[sys_id] = ref_sat
        if ref_sat not in ir_map:
            continue
        lams = get_wavelengths(obs_sd, ref_sat, glo_ch=tc.nav.glo_ch)
        ref_pt = gtsam.Point3(*rs[iu[ref_idx], :3])
        ref_base_pt = gtsam.Point3(*rsb[ir_map[ref_sat], :3])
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
                sigma_pr = dd_obs_sigma(tc, True, snrs, dt_s)
                sigma_cp = dd_obs_sigma(tc, False, snrs, dt_s)
                if sys_id == uGNSS.GLO:
                    glo_ch = tc.nav.glo_ch or {}
                    delta_ch = float(glo_ch.get(int(ref_sat), 0) - glo_ch.get(int(j_sat), 0))
                else:
                    delta_ch = 0.0
                if delta_ch != 0.0:
                    k_ifb = _ensure_ifb_key(
                        tc, graph, values, existing_estimate, f, seeded_ifb)
                    graph.add(gtsam.DoubleDifferencePseudorangeFactorArm(
                        key_pose, k_ifb, *pr_obs, delta_ch, *sat_pts, tc.base_pt,
                        lever, tc.ecef_T_nav, cauchy_noise(sigma_pr)))
                else:
                    graph.add(gtsam.DoubleDifferencePseudorangeFactorArm(
                        key_pose, *pr_obs, *sat_pts, tc.base_pt, lever,
                        tc.ecef_T_nav, cauchy_noise(sigma_pr)))
                n_dd += 1
                lams_j = (get_wavelengths(obs_sd, j_sat, glo_ch=tc.nav.glo_ch)
                          if sys_id == uGNSS.GLO else lams)
                if (f >= len(lams) or f >= len(lams_j)
                        or lams[f] <= 0 or lams_j[f] <= 0
                        or obs_sd.L[ref_idx, f] == 0 or obs_sd.L[j_idx, f] == 0):
                    continue
                lam_ref, lam_j = lams[f], lams_j[f]
                cp_obs = (
                    obs.L[iu[ref_idx], f] * lam_ref,
                    obsb.L[ir_map[ref_sat], f] * lam_ref,
                    obs.L[iu[j_idx], f] * lam_j,
                    obsb.L[ir_map[j_sat], f] * lam_j,
                )
                if 0 in cp_obs:
                    continue
                lam_arg = (lam_ref, lam_j) if lam_ref != lam_j else lam_ref
                n_dd += _build_cp_pair(
                    ctx, ref_sat, j_sat, f, lam_arg, sat_pts, pr_obs, cp_obs, sigma_cp)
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
    n = 0
    for row, sig in zip(rows, sigmas):
        if row is ref:
            continue
        graph.add(gtsam.SingleDifferenceDopplerFactorArm(
            tc.Pose(key_idx), tc.Vel(key_idx),
            row[3], ref[3],
            row[4], ref[4],
            np.asarray(row[1], dtype=float), np.asarray(row[2], dtype=float),
            np.asarray(ref[1], dtype=float), np.asarray(ref[2], dtype=float),
            rr, lever, tc.ecef_T_nav, omega,
            cauchy_noise(np.hypot(sig, sigma_ref)), 0.0, 0.0))
        n += 1
    info['doppler_sd_n'] = n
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

"""GLONASS FDMA helpers: channel math, optional IFB CustomFactor, float DDCP."""

import gtsam
import numpy as np

from .utils import cauchy_noise, get_wavelengths

_SIGMA_IFB_PRIOR = 5.0  # loose prior [m/ch] on GLONASS FDMA code IFB slope
_SIGMA_IFB_RW = 1e-3    # random walk [m/ch/epoch] to decouple old epochs in iSAM2


def glo_channel(glo_ch: dict | None, sat: int) -> int:
    """Return FDMA frequency channel k for a GLONASS satellite (0 if unknown)."""
    return int((glo_ch or {}).get(int(sat), 0))


def glo_delta_channel(glo_ch: dict | None, ref_sat: int, tgt_sat: int) -> float:
    """FDMA channel difference (k_ref - k_tgt) for double-difference pairs."""
    return float(glo_channel(glo_ch, ref_sat) - glo_channel(glo_ch, tgt_sat))


def is_same_channel_pair(glo_ch: dict | None, ref_sat: int, tgt_sat: int) -> bool:
    """True when ref and target GLONASS satellites share the same FDMA channel."""
    return glo_channel(glo_ch, ref_sat) == glo_channel(glo_ch, tgt_sat)


def ifb_key(freq: int, gen: int = 0) -> int:
    """GTSAM key for the per-frequency GLONASS code IFB slope [m/ch]."""
    return gtsam.symbol('i', int(freq) + int(gen) * 8)


def ensure_ifb_key(tc, graph, values, existing_estimate, freq: int,
                   seeded_ifb: dict) -> int:
    """Return per-epoch GLONASS IFB key, chaining a random-walk factor in iSAM2."""
    f = int(freq)
    if f in seeded_ifb:
        return seeded_ifb[f]
    state = tc.__dict__.setdefault('_ifb_state', {})
    k_old, gen = state.get(f, (None, -1))
    gen += 1
    k_new = ifb_key(f, gen)
    if (k_old is not None and existing_estimate is not None
            and existing_estimate.exists(k_old)):
        values.insert(k_new, existing_estimate.atDouble(k_old))
        graph.add(gtsam.BetweenFactorDouble(
            k_old, k_new, 0.0, tc._noise1(_SIGMA_IFB_RW)))
    else:
        values.insert(k_new, 0.0)
        graph.addPriorDouble(k_new, 0.0, tc._noise1(_SIGMA_IFB_PRIOR))
    state[f] = (k_new, gen)
    seeded_ifb[f] = k_new
    return k_new


def make_ddpr_ifb_factor(key_pose, key_ifb, pr_obs, delta_ch: float, sat_pts,
                         base_pt, lever, ecef_T_nav, noise_model):
    """CustomFactor wrapping DoubleDifferencePseudorangeFactorArm with linear IFB."""
    unit = gtsam.noiseModel.Unit.Create(1)
    base_factor = gtsam.DoubleDifferencePseudorangeFactorArm(
        key_pose, *pr_obs, *sat_pts, base_pt, lever, ecef_T_nav, unit)

    def _error(this, values, jacobians=None):
        v_pose = gtsam.Values()
        v_pose.insert(key_pose, values.atPose3(key_pose))
        err = float(base_factor.unwhitenedError(v_pose)[0])
        bias = float(values.atDouble(key_ifb))
        if jacobians is not None:
            j_pose = base_factor.linearize(v_pose).jacobian()[0]
            jacobians[0] = np.asarray(j_pose, dtype=float)
            jacobians[1] = np.array([[float(delta_ch)]], dtype=float)
        return np.array([err + float(delta_ch) * bias], dtype=float)

    return gtsam.CustomFactor(noise_model, [key_pose, key_ifb], _error)


def add_glo_dd_factors(ctx, tc, obs, obsb, obs_sd, iu, ir_map,
                       ref_idx, ref_sat, j_idx, j_sat, f, lams_ref,
                       sat_pts, pr_obs, sigma_pr, sigma_cp, seeded_ifb) -> int:
    """Add GLONASS DDPR (IFB CustomFactor when dCh!=0) and meter-unit float DDCP."""
    n_added = 0
    delta_ch = glo_delta_channel(tc.nav.glo_ch, ref_sat, j_sat)
    if delta_ch != 0.0:
        k_ifb = ensure_ifb_key(
            tc, ctx.graph, ctx.values, ctx.existing_estimate, f, seeded_ifb)
        ctx.graph.add(make_ddpr_ifb_factor(
            ctx.key_pose, k_ifb, pr_obs, delta_ch, sat_pts,
            tc.base_pt, ctx.lever, tc.ecef_T_nav, cauchy_noise(sigma_pr)))
    else:
        ctx.graph.add(gtsam.DoubleDifferencePseudorangeFactorArm(
            ctx.key_pose, *pr_obs, *sat_pts, tc.base_pt, ctx.lever,
            tc.ecef_T_nav, cauchy_noise(sigma_pr)))
    n_added += 1

    lams_j = get_wavelengths(obs_sd, j_sat, glo_ch=tc.nav.glo_ch)
    if (f >= len(lams_ref) or f >= len(lams_j)
            or lams_ref[f] <= 0 or lams_j[f] <= 0
            or obs_sd.L[ref_idx, f] == 0 or obs_sd.L[j_idx, f] == 0):
        return n_added
    lam_ref, lam_j = lams_ref[f], lams_j[f]
    cp_obs = (
        obs.L[iu[ref_idx], f] * lam_ref,
        obsb.L[ir_map[ref_sat], f] * lam_ref,
        obs.L[iu[j_idx], f] * lam_j,
        obsb.L[ir_map[j_sat], f] * lam_j,
    )
    if 0 in cp_obs:
        return n_added

    # Meter-unit float ambiguity M_s = lam_s * N_s lets single-wavelength
    # DoubleDifferenceCarrierPhaseFactorArm(lam=1.0) model FDMA exactly,
    # with prior/RW sigmas scaled by (lam_ref, lam_j) to match cycle units.
    from .factors import _build_cp_pair
    n_added += _build_cp_pair(
        ctx, ref_sat, j_sat, f, 1.0, sat_pts, pr_obs, cp_obs, sigma_cp,
        amb_scale=(lam_ref, lam_j))
    return n_added

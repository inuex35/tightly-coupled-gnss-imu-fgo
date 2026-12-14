"""Integer ambiguity resolution via GTSAM AmbiguityGraph Z-space PAR."""

import logging

import gtsam
import numpy as np
from cssrlib.gnss import sat2prn, uGNSS

from .factors import ref_sat_var_proxy
from .utils import huber_noise, sorted_amb_items

_LATTICE_NO_REDUCTION = getattr(gtsam.LatticeReduction, "None")

_log = logging.getLogger(__name__)

_MIN_FIX = 12
_MIN_SATS = 5
_PAR_P0 = 0.995
_FFRT_P0 = 0.001        # Teunissen FFRT target failure rate (0.1%)
_FFRT_MIN_RATIO = 1.5   # Teunissen FFRT lower clamp
_FFRT_MAX_RATIO = 3.0   # Teunissen FFRT upper clamp (P_f = 0.1%)
_SIGMA_HOLD_CYC = 0.01  # DD integer-hold factor sigma [cycles] (~2 mm)

_FFRT_POLY_COEFFS = (
    (-1.94058448e-01, -7.79023476e+00, 1.24231120e+02,
     -4.03126050e+02, 3.50413202e+02),
    (6.42237302e-01, -8.39813962e+00, 2.92107285e+01,
     -2.37577308e+01, -1.14307128e+00),
    (-2.22600390e-02, 3.23169103e-01, -1.39837429e+00,
     2.19282996e+00, -5.34583971e-02),
)


def ffrt_ratio_threshold(nb: int, p0: float = _FFRT_P0,
                         thresar_min: float = _FFRT_MIN_RATIO,
                         thresar_max: float = _FFRT_MAX_RATIO) -> float:
    """Dimension-adaptive FFRT ratio threshold for ``nb`` DD candidates."""
    coeff = np.polyval(np.asarray(_FFRT_POLY_COEFFS).T, p0)
    th = np.polyval(coeff, 1.0 / (min(int(nb), 50) + 1))
    return float(np.clip(th, thresar_min, thresar_max))


def double_difference(keys, elevations, snr=None, el_mask=0.0):
    """Pick a reference per (constellation, frequency) and pair the rest.

    Variance proxy: σ² ∝ snr_var_scale(snr) / sin²(el).
    With snr=0 the SNR term clips to unity, reducing to elevation-only selection.
    """
    snr_map = snr or {}
    by_group = {}
    for sat, freq in keys:
        if elevations.get(int(sat), -np.inf) < el_mask:
            continue
        sys_i, _ = sat2prn(int(sat))
        by_group.setdefault((sys_i, int(freq)), []).append((int(sat), int(freq)))
    pairs = []
    for group in sorted(by_group):
        members = sorted(by_group[group])
        if len(members) < 2:
            continue
        ref = min(members, key=lambda k: ref_sat_var_proxy(
            elevations.get(k[0], 0.0), snr_map.get(k[0], 0.0)))
        for key in members:
            if key != ref:
                pairs.append((ref, key))
    return pairs


def _hold_fixed_dd(tc, amb_dict, pairs, dd_fixed):
    """Feed full-AR DD integer constraints (N_ref - N_tgt = dd_fixed) back into the smoother."""
    if dd_fixed is None:
        return
    key_of = dict(sorted_amb_items(amb_dict))
    est = tc.isam2.calculateEstimate()
    if hasattr(tc, "_pending_hold_factors"):
        for (ref, tgt), b_val in zip(pairs, dd_fixed):
            kr, kt = key_of.get(ref), key_of.get(tgt)
            if kr is not None and kt is not None and est.exists(kr) and est.exists(kt):
                tc._pending_hold_factors.append((kt, kr, float(round(b_val))))
        return
    hold_graph = gtsam.NonlinearFactorGraph()
    noise = huber_noise(_SIGMA_HOLD_CYC)
    for (ref, tgt), b_val in zip(pairs, dd_fixed):
        kr, kt = key_of.get(ref), key_of.get(tgt)
        if kr is not None and kt is not None and est.exists(kr) and est.exists(kt):
            hold_graph.add(gtsam.BetweenFactorDouble(
                kt, kr, float(round(b_val)), noise))
    if hold_graph.size() > 0:
        tc.isam2.update(hold_graph, gtsam.Values(),
                        gtsam.FixedLagSmootherKeyTimestampMap())


def _build_ambiguity_graph(tc, sat_list, amb_dict, el=None, snr=None,
                           visible_sat_freqs=None, seeded_sat_freqs=None):
    """Build gtsam.AmbiguityGraph (one parallel-edge band per ref) and DD pairs."""
    smoother = tc.isam2
    if smoother is None:
        return None
    isam2 = smoother.getISAM2()
    if isam2 is None:
        return None
    est = smoother.calculateEstimate()

    key_of = dict(sorted_amb_items(amb_dict))
    present = {int(s) for s in sat_list}
    seeded = seeded_sat_freqs or set()
    cp_visible = visible_sat_freqs or set()
    keys = [
        (int(s), int(f)) for (s, f), k in key_of.items()
        if int(s) in present and est.exists(k)
        and sat2prn(int(s))[0] != uGNSS.GLO
        and (s, f) not in seeded
        and (not cp_visible or (int(s), int(f)) in cp_visible)
    ]
    if len(keys) < 2:
        return None

    if el is not None and len(el) == len(sat_list):
        el_by_sat = {int(s): float(e) for s, e in zip(sat_list, el)}
        elev = {int(s): el_by_sat[int(s)] for s, _ in keys}
    else:
        elev = {int(s): float(tc.nav.el[int(s) - 1]) for s, _ in keys}

    if isinstance(snr, dict):
        snr_dict = {int(s): float(snr.get(int(s), 0.0)) for s, _ in keys}
    elif snr is not None and len(snr) == len(sat_list):
        snr_by_sat = {int(s): float(v) for s, v in zip(sat_list, snr)}
        snr_dict = {int(s): snr_by_sat[int(s)] for s, _ in keys}
    else:
        snr_dict = {}

    pairs = double_difference(keys, elev, snr_dict, el_mask=float(tc.nav.elmaskar))
    edges, seen_ref, band_of = [], set(), {}
    for ref, tgt in pairs:
        if ref not in seen_ref:
            seen_ref.add(ref)
            band_of[ref] = len(band_of)
            edges.append(gtsam.AmbiguityEdge(0, 0, band_of[ref], key_of[ref]))
        edges.append(gtsam.AmbiguityEdge(0, 0, band_of[ref], key_of[tgt]))
    return isam2, est, gtsam.AmbiguityGraph(edges), pairs


def _resolve(tc, sat_list, amb_dict, key_pose, el=None, snr=None,
             visible_sat_freqs=None, seeded_sat_freqs=None, allow_partial=False):
    """Run GTSAM Z-space PAR on ISAM2 with Pose3 target. Returns (n_fixed, fixed_pos)."""
    if key_pose is None:
        return 0, None
    built = _build_ambiguity_graph(
        tc, sat_list, amb_dict, el=el, snr=snr,
        visible_sat_freqs=visible_sat_freqs,
        seeded_sat_freqs=seeded_sat_freqs)
    if built is None:
        return 0, None
    isam2, est, amb_graph, pairs = built
    if not est.exists(key_pose):
        return 0, None
    full_sats = {s for ref, tgt in pairs for s in (ref[0], tgt[0])}
    if len(pairs) < _MIN_FIX or len(full_sats) < _MIN_SATS:
        return 0, None

    params = gtsam.GnssPartialAmbiguityParams(
        _PAR_P0 if allow_partial else 0.0,
        _FFRT_MAX_RATIO,
        _MIN_FIX if allow_partial else len(pairs),
        gtsam.LatticeReduction.MLAMBDA,
    )
    params.ratioThresholdFn = lambda nb, _ps: ffrt_ratio_threshold(
        nb, p0=_FFRT_P0,
        thresar_min=_FFRT_MIN_RATIO, thresar_max=_FFRT_MAX_RATIO)

    try:
        res = amb_graph.resolvePartial(isam2, est, [key_pose], params)
    except (RuntimeError, IndexError, ValueError):
        return 0, None
    if not res.fixed:
        return 0, None

    pose_fixed = res.targetValues.atPose3(key_pose)
    enu_fixed = np.asarray(pose_fixed.translation(), dtype=float)
    ecef_fixed = tc.R_enu2ecef @ enu_fixed + tc.base_ecef
    fixed_pos = (
        tc._antenna_ecef(pose_fixed, ecef_fixed)
        if hasattr(tc, "_antenna_ecef")
        else ecef_fixed
    )

    if tc.nav.armode >= 2 and res.numFixed == res.numTotal:
        # Cycle rows are N_tgt - N_ref; negate for BetweenFactorDouble(kt, kr, N_ref - N_tgt).
        u_fixed = np.rint(np.linalg.solve(res.zTransform, res.fixedZ))
        _hold_fixed_dd(tc, amb_dict, pairs, -u_fixed)
    return int(res.numFixed), fixed_pos


def run_ar(tc, sat, el, amb_dict, key_pose=None, snr=None,
           visible_sat_freqs=None, seeded_sat_freqs=None):
    """Run GTSAM Z-space PAR (full fix with partial-AR fallback). Returns (n_fixed, fixed_pos)."""
    if tc.nav.armode == 0:
        return 0, None

    sat_list = [int(x) for x in sat]
    try:
        n_fixed, fixed_pos = _resolve(
            tc, sat_list, amb_dict, key_pose, el=el, snr=snr,
            visible_sat_freqs=visible_sat_freqs,
            seeded_sat_freqs=seeded_sat_freqs, allow_partial=True)
    except Exception as ex:
        _log.warning("run_ar failed: %s", ex)
        return 0, None

    if n_fixed <= 0 or fixed_pos is None:
        return 0, None

    tc.nav.smode = 4
    return n_fixed, fixed_pos

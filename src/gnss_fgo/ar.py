"""Integer ambiguity resolution via GTSAM AmbiguityGraph Z-space PAR."""

import logging
import os

import gtsam
import numpy as np
from cssrlib.gnss import sat2prn, uGNSS

from .manifold_ar import ManifoldAmbiguityConditioner
from .utils import huber_noise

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


def _ambiguity_bands(keys, elevations, el_mask):
    """One parallel-edge group per constellation and frequency, no pivot selection."""
    bands = {}
    for sat, freq in sorted(keys):
        system = sat2prn(int(sat))[0]
        if system != uGNSS.GLO and elevations.get(sat, -np.inf) >= el_mask:
            bands.setdefault((system, freq), []).append((sat, freq))
    return [members for members in bands.values() if len(members) >= 2]


def ambiguity_graph(bands):
    """Represent each receiver-differenced ambiguity by one parallel edge."""
    return gtsam.AmbiguityGraph([gtsam.AmbiguityEdge(0, 0, band, key)
                                 for band, keys in enumerate(bands) for key in keys])


def cycle_indices(basis):
    """Return the negative and positive edge columns for each two-edge cycle."""
    neg, pos = basis.argmin(axis=1), basis.argmax(axis=1)
    rows = np.arange(len(basis))
    if (np.count_nonzero(basis) != 2 * len(basis) or
            np.any(basis[rows, neg] != -1) or np.any(basis[rows, pos] != 1)):
        raise ValueError("Expected two-edge ambiguity cycles")
    return neg, pos


def _hold_constraints(cond, integers):
    """BetweenFactorDouble(a, b, n) enforces b - a = n."""
    keys = cond.edge_keys
    neg, pos = cycle_indices(cond.cycle_basis)
    return [(keys[i], keys[j], float(n)) for i, j, n in zip(neg, pos, integers, strict=True)]


def _sat_map(sat_list, values, fallback_fn):
    if isinstance(values, dict):
        return {int(k): float(v) for k, v in values.items()}
    if values is not None and len(values) == len(sat_list):
        return {int(s): float(v) for s, v in zip(sat_list, values)}
    return {int(s): float(fallback_fn(int(s))) for s in sat_list}


def _build_ambiguity_graph(tc, sat_list, amb_dict, el, visible_sat_freqs, seeded_sat_freqs):
    smoother = tc.isam2
    if smoother is None:
        return None
    est = smoother.calculateEstimate()
    present = set(sat_list)
    elev = _sat_map(sat_list, el, lambda s: tc.nav.el[s - 1])
    keys = [sf for sf, key in amb_dict.items()
            if sf[0] in present and est.exists(key)
            and (visible_sat_freqs is None or sf in visible_sat_freqs)
            and (not seeded_sat_freqs or sf not in seeded_sat_freqs)]
    bands = _ambiguity_bands(keys, elev, float(tc.nav.elmaskar))
    if len({s for group in bands for s, _ in group}) < _MIN_SATS:
        return None
    graph = ambiguity_graph([[amb_dict[sf] for sf in group] for group in bands])
    return smoother.getISAM2(), est, graph


def _resolve(tc, sat_list, amb_dict, key_pose, el=None,
             visible_sat_freqs=None, seeded_sat_freqs=None, allow_partial=False):
    """Run GTSAM Z-space PAR on ISAM2 with Pose3 target. Returns (n_fixed, fixed_pos)."""
    if key_pose is None:
        return 0, None
    built = _build_ambiguity_graph(
        tc, sat_list, amb_dict, el=el,
        visible_sat_freqs=visible_sat_freqs, seeded_sat_freqs=seeded_sat_freqs)
    if built is None:
        return 0, None
    isam2, est, amb_graph = built
    cond = ManifoldAmbiguityConditioner(amb_graph)
    n_cycles = len(cond.cycle_basis)
    if not est.exists(key_pose) or n_cycles < _MIN_FIX:
        return 0, None

    params = gtsam.GnssPartialAmbiguityParams(
        _PAR_P0 if allow_partial else 0.0, _FFRT_MAX_RATIO,
        _MIN_FIX if allow_partial else n_cycles, gtsam.LatticeReduction.MLAMBDA)
    params.ratioThresholdFn = lambda nb, _ps: ffrt_ratio_threshold(
        nb, p0=_FFRT_P0, thresar_min=_FFRT_MIN_RATIO, thresar_max=_FFRT_MAX_RATIO)

    try:
        res = cond.resolve_partial(isam2, est, [key_pose], params)
    except (RuntimeError, IndexError, ValueError):
        return 0, None
    def pose_to_ant_ecef(pose):
        ecef = tc.R_enu2ecef @ np.asarray(pose.translation(), dtype=float) + tc.base_ecef
        return tc._antenna_ecef(pose, ecef) if hasattr(tc, "_antenna_ecef") else ecef

    if not res.fixed:
        if os.environ.get("USE_BIE", "1") != "0":
            k_best = int(os.environ.get("BIE_K", "10"))
            try:
                hyb = cond.resolve_hybrid(
                    isam2, est, [key_pose], k_best, gtsam.LatticeReduction.MLAMBDA)
                return 0, pose_to_ant_ecef(hyb.bie_values.atPose3(key_pose))
            except (RuntimeError, IndexError, ValueError):
                pass
        return 0, None

    fixed_pos = pose_to_ant_ecef(res.target_values.atPose3(key_pose))

    if tc.nav.armode >= 2 and res.num_fixed == res.num_total:
        integers = np.rint(np.linalg.solve(res.z_transform, res.fixed_z))
        holds = _hold_constraints(cond, integers)
        if hasattr(tc, "_pending_hold_factors"):
            tc._pending_hold_factors.extend(holds)
        else:
            graph = gtsam.NonlinearFactorGraph()
            noise = huber_noise(_SIGMA_HOLD_CYC)
            for a, b, n in holds:
                graph.add(gtsam.BetweenFactorDouble(a, b, n, noise))
            tc.isam2.update(graph, gtsam.Values(), gtsam.FixedLagSmootherKeyTimestampMap())
    return int(res.num_fixed), fixed_pos


def run_ar(tc, sat, el, amb_dict, key_pose=None,
           visible_sat_freqs=None, seeded_sat_freqs=None):
    """Run GTSAM Z-space PAR (full fix with partial-AR fallback). Returns (n_fixed, fixed_pos)."""
    if tc.nav.armode == 0:
        return 0, None
    try:
        n_fixed, fixed_pos = _resolve(
            tc, [int(x) for x in sat], amb_dict, key_pose, el=el,
            visible_sat_freqs=visible_sat_freqs,
            seeded_sat_freqs=seeded_sat_freqs, allow_partial=True)
    except Exception as ex:
        _log.warning("run_ar failed: %s", ex)
        return 0, None
    if n_fixed <= 0:
        return 0, fixed_pos
    if fixed_pos is None:
        return 0, None
    tc.nav.smode = 4
    return n_fixed, fixed_pos

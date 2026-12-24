"""Integer ambiguity resolution via GTSAM AmbiguityGraph Z-space PAR."""

import logging
import os

import gtsam
import numpy as np
from cssrlib.gnss import sat2prn, uGNSS

from .manifold_ar import ManifoldAmbiguityConditioner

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


def _resolve(tc, sat, el, active, key_pose):
    """Resolve only continuing, unflagged arcs in the current smoother estimate."""
    est = tc._last_estimate
    if not active or not est.exists(key_pose):
        return 0, None
    if isinstance(el, dict):
        elevations = el
    elif el is not None and len(el) == len(sat):
        elevations = dict(zip(sat, el))
    else:
        elevations = {s: tc.nav.el[s - 1] for s in sat}
    keys = [sf for sf, key in active.items() if est.exists(key)]
    bands = _ambiguity_bands(keys, elevations, float(tc.nav.elmaskar))
    if len({s for group in bands for s, _ in group}) < _MIN_SATS:
        return 0, None
    amb_graph = ambiguity_graph([[active[sf] for sf in group] for group in bands])
    isam2 = tc.isam2.getISAM2()
    cond = ManifoldAmbiguityConditioner(amb_graph)
    if len(cond.cycle_basis) < _MIN_FIX:
        return 0, None

    params = gtsam.GnssPartialAmbiguityParams(
        _PAR_P0, _FFRT_MAX_RATIO, _MIN_FIX, gtsam.LatticeReduction.MLAMBDA)
    params.ratioThresholdFn = lambda nb, _ps: ffrt_ratio_threshold(nb)

    try:
        res = cond.resolve_partial(isam2, est, [key_pose], params)
    except (RuntimeError, IndexError, ValueError):
        return 0, None

    if not res.fixed:
        if os.environ.get("USE_BIE", "1") != "0":
            k_best = int(os.environ.get("BIE_K", "10"))
            try:
                hyb = cond.resolve_hybrid(
                    isam2, est, [key_pose], k_best, gtsam.LatticeReduction.MLAMBDA)
                return 0, tc._antenna_ecef(hyb.bie_values.atPose3(key_pose))
            except (RuntimeError, IndexError, ValueError):
                pass
        return 0, None

    fixed_pos = tc._antenna_ecef(res.target_values.atPose3(key_pose))

    if tc.nav.armode >= 2 and res.num_fixed == res.num_total:
        integers = np.rint(np.linalg.solve(res.z_transform, res.fixed_z))
        tc._pending_hold_factors.extend(_hold_constraints(cond, integers))
    return int(res.num_fixed), fixed_pos


def run_ar(tc, sat, el, active, key_pose):
    """Run Z-space PAR and mark a successful integer fix."""
    if tc.nav.armode == 0:
        return 0, None
    try:
        n_fixed, fixed_pos = _resolve(tc, sat, el, active, key_pose)
    except Exception as ex:
        _log.warning("run_ar failed: %s", ex)
        return 0, None
    if n_fixed <= 0:
        return 0, fixed_pos
    if fixed_pos is None:
        return 0, None
    tc.nav.smode = 4
    return n_fixed, fixed_pos

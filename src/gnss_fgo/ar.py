"""Integer ambiguity resolution (GTSAM Lattice / AmbiguityGraph Z-space PAR)."""

from dataclasses import dataclass, field
import logging

import gtsam
import numpy as np
from cssrlib.gnss import sat2prn, uGNSS

from .utils import huber_noise, sorted_amb_items
from .factors import ref_sat_var_proxy

_LATTICE_NO_REDUCTION = getattr(gtsam.LatticeReduction, "None")

_log = logging.getLogger(__name__)

_FFRT_P0 = 0.001        # Teunissen FFRT target failure rate (0.1%)
_FFRT_MIN_RATIO = 1.5  # Teunissen FFRT lower clamp
_FFRT_MAX_RATIO = 3.0  # Teunissen FFRT upper clamp (P_f = 0.1%)
_SIGMA_HOLD_CYC = 0.01  # DD integer-hold factor sigma [cycles] (~2 mm)


# ── LAMBDA resolver ───────────────────────────────────────────────────

@dataclass
class ResolverResult:
    """Outcome of one resolution attempt."""

    nb: int = 0
    fixed: dict = field(default_factory=dict)
    dd_fixed: np.ndarray | None = None
    s0: float = 0.0
    s1: float = 0.0
    pairs: list = field(default_factory=list)
    thres_used: float = 0.0
    dropped: int = 0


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


class AmbiguityResolver:
    """LAMBDA over a float ambiguity vector and its covariance."""

    min_fix = 12
    min_sats = 5
    par_p0 = 0.995

    def __init__(self, thresar=3.0,
                 el_mask=0.0, thresar_min=0.0, thresar_max=0.0):
        self.thresar = float(thresar)
        self.el_mask = float(el_mask)
        self.thresar_min = float(thresar_min)
        self.thresar_max = float(thresar_max)

    def ratio_threshold(self, nb):
        """Ratio-test threshold for ``nb`` DD candidates.

        Uses ``thresar`` as a fixed threshold when ``thresar_min == thresar_max``;
        otherwise treats ``thresar`` as the FFRT failure-rate parameter ``p0`` in
        the fitted rational polynomial clamped to ``[thresar_min, thresar_max]``.
        """
        if self.thresar_min == self.thresar_max:
            return self.thresar
        return ffrt_ratio_threshold(
            nb, p0=self.thresar,
            thresar_min=self.thresar_min, thresar_max=self.thresar_max)

    def double_difference(self, keys, elevations, snr=None):
        """Pick a reference per (constellation, frequency) and pair the rest.

        Variance proxy: σ² ∝ snr_var_scale(snr) / sin²(el).
        With snr=0 the SNR term clips to unity, reducing to elevation-only selection.
        """
        snr_map = snr or {}
        by_group = {}
        for sat, freq in keys:
            if elevations.get(int(sat), -np.inf) < self.el_mask:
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

    def resolve(self, float_values, covariance, keys, elevations,
                allow_partial=False, snr=None):
        """Fix the ambiguities."""
        keys = list(keys)
        snr_dict = snr or {}
        pairs = self.double_difference(keys, elevations, snr_dict)
        full_sats = {s for ref, tgt in pairs for s in (ref[0], tgt[0])}
        if len(pairs) < self.min_fix or len(full_sats) < self.min_sats:
            return ResolverResult(pairs=pairs)

        index = {k: i for i, k in enumerate(keys)}
        D = np.zeros((len(pairs), len(keys)))
        for row, (ref, tgt) in enumerate(pairs):
            D[row, index[ref]] = 1.0
            D[row, index[tgt]] = -1.0

        x = np.array([float_values[k] for k in keys], dtype=float)
        y = D @ x
        Q = D @ np.asarray(covariance, dtype=float) @ D.T

        lat = gtsam.Lattice.FromCovariance(Q, gtsam.LatticeReduction.MLAMBDA)
        kres = lat.kClosestIntegers(y, 2)
        d2 = np.asarray(kres.squaredDistances, dtype=float)
        sqnorm_best = float(d2[0]) if len(d2) > 0 else 0.0
        sqnorm_second = float(d2[1]) if len(d2) > 1 else 0.0
        if sqnorm_best <= 1e-12 * max(sqnorm_second, 1.0):
            sqnorm_best = 0.0
        thres = self.ratio_threshold(len(pairs))
        result = ResolverResult(
            s0=sqnorm_best, s1=sqnorm_second, pairs=pairs, thres_used=thres)
        if sqnorm_best > 0.0 and sqnorm_second / sqnorm_best < thres:
            par = self._partial(lat, y, pairs) if allow_partial else None
            if par is None:
                return result
            (dd_fixed_vec, nb, sqnorm_best, sqnorm_second, thres, k) = par
            result.s0, result.s1 = sqnorm_best, sqnorm_second
            result.thres_used = thres
            result.dropped = k
            result.nb = nb
            result.dd_fixed = dd_fixed_vec
            result.fixed = self._restore_sd(pairs, float_values, dd_fixed_vec)
            return result

        result.nb = len(pairs)
        result.dd_fixed = np.rint(kres.coordinates[0]).astype(float)
        result.fixed = self._restore_sd(pairs, float_values, result.dd_fixed)
        return result

    @staticmethod
    def _restore_sd(pairs, float_values, bvec):
        fixed = {}
        for row, (ref, tgt) in enumerate(pairs):
            fixed.setdefault(ref, float_values[ref])
            fixed[tgt] = fixed[ref] - float(bvec[row])
        return fixed

    def _partial(self, lat, y, pairs):
        """Partial AR in Lattice Z-space: drop weakest reduced components until sr >= par_p0."""
        n = len(y)
        if n <= self.min_fix:
            return None
        G3 = np.asarray(lat.lowerTriangular(), dtype=float)
        H3 = np.asarray(lat.inverseLowerTriangular(), dtype=float)
        iZt = np.rint(lat.unimodularTransform()).T
        z = np.linalg.solve(iZt, y)
        # Drop lowest-precision decorrelated components until bootstrapped SR >= par_p0
        kmax = n - self.min_fix
        k = 1
        while k < kmax and lat.bootstrappedSuccessRate(k) < self.par_p0:
            k += 1
        if lat.bootstrappedSuccessRate(k) < self.par_p0:
            return None
        Qz = H3.T @ H3
        # Search for largest subset passing the ratio test, then conditionally update dropped ones
        for k in range(k, kmax + 1):
            int_rows = np.all(iZt[:, :k] == 0.0, axis=1)
            fixed_sats = {
                s for row, (ref, tgt) in enumerate(pairs)
                if int_rows[row] for s in (ref[0], tgt[0])
            }
            if len(fixed_sats) < self.min_sats:
                return None
            sub_lat = gtsam.Lattice(G3[k:, k:], _LATTICE_NO_REDUCTION)
            kres = sub_lat.kClosestIntegers(z[k:], 2)
            sq = np.asarray(kres.squaredDistances, dtype=float)
            sqnorm_best, sqnorm_second = float(sq[0]), float(sq[1])
            nb = n - k
            thres = self.ratio_threshold(nb)
            if sqnorm_best > 0.0 and sqnorm_second / sqnorm_best >= thres:
                zpar = np.rint(kres.coordinates[0]).astype(float)
                QP = np.linalg.solve(Qz[k:, k:].T, Qz[:k, k:].T).T
                zc = z[:k] - QP @ (z[k:] - zpar)
                dd_fixed_vec = iZt @ np.concatenate((zc, zpar))
                return dd_fixed_vec, nb, sqnorm_best, sqnorm_second, thres, k
        return None


# ── Sequential AR entry point (GTSAM AmbiguityGraph Z-space PAR) ──────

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
    """Build gtsam.AmbiguityGraph (one parallel-edge band per (sys, freq)) and DD pairs."""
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
    keys = []
    for (s, f), k in key_of.items():
        sf = (int(s), int(f))
        if (int(s) in present and est.exists(k)
                and sat2prn(int(s))[0] != uGNSS.GLO
                and (s, f) not in seeded
                and (not cp_visible or sf in cp_visible)):
            keys.append(sf)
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
        snr_by_sat = {int(s): float(s_val) for s, s_val in zip(sat_list, snr)}
        snr_dict = {int(s): snr_by_sat[int(s)] for s, _ in keys}
    else:
        snr_dict = {}

    el_mask = float(tc.nav.elmaskar)
    by_group = {}
    for sat, freq in keys:
        if elev.get(int(sat), -np.inf) < el_mask:
            continue
        sys_i, _ = sat2prn(int(sat))
        by_group.setdefault((sys_i, int(freq)), []).append((int(sat), int(freq)))

    edges = []
    pairs = []
    for band_idx, group in enumerate(sorted(by_group)):
        members = sorted(by_group[group])
        if len(members) < 2:
            continue
        ref = min(members, key=lambda k: ref_sat_var_proxy(
            elev.get(k[0], 0.0), snr_dict.get(k[0], 0.0)))
        edges.append(gtsam.AmbiguityEdge(0, 0, band_idx, key_of[ref]))
        for tgt in members:
            if tgt != ref:
                edges.append(gtsam.AmbiguityEdge(0, 0, band_idx, key_of[tgt]))
                pairs.append((ref, tgt))

    return isam2, est, gtsam.AmbiguityGraph(edges), pairs


def _resolve(tc, sat_list, amb_dict, key_pose, el=None, snr=None,
             visible_sat_freqs=None, seeded_sat_freqs=None, allow_partial=False):
    """Run GTSAM Z-space PAR directly on ISAM2 with Pose3 target. Returns (n_fixed, fixed_pos)."""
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
    min_fix = AmbiguityResolver.min_fix
    if len(pairs) < min_fix or len(full_sats) < AmbiguityResolver.min_sats:
        return 0, None

    params = gtsam.GnssPartialAmbiguityParams(
        AmbiguityResolver.par_p0 if allow_partial else 0.0,
        _FFRT_MAX_RATIO,
        min_fix if allow_partial else len(pairs),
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
    """Run LAMBDA AR (full fix, then partial-AR fallback). Returns (n_fixed, fixed_pos)."""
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

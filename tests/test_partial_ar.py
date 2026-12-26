"""Partial AR: a full-set decline with a clean core still fixes via GTSAM AmbiguityGraph."""
from types import SimpleNamespace

import gtsam
import numpy as np

from gnss_fgo import ar
from gnss_fgo.ar import ffrt_ratio_threshold


def _build_tc_isam(n_clean=6, n_noisy=3, seed=3, armode=2):
    rng = np.random.default_rng(seed)
    n = n_clean + n_noisy
    keys = [(s + 1, 0) for s in range(n + 1)]
    truth = rng.integers(-20, 20, size=n + 1).astype(float)
    var = np.full(n + 1, 1e-4)
    if n_noisy:
        var[-n_noisy:] = 4.0
    key_pose = gtsam.symbol("x", 0)
    key_map = {k: gtsam.symbol("n", i) for i, k in enumerate(keys)}

    fg = gtsam.NonlinearFactorGraph()
    init = gtsam.Values()
    init.insert(key_pose, gtsam.Pose3())
    fg.addPriorPose3(key_pose, gtsam.Pose3(), gtsam.noiseModel.Isotropic.Sigma(6, 0.1))
    for i, (k, sym) in enumerate(key_map.items()):
        val = float(truth[i] + rng.normal(0, np.sqrt(var[i]) * 0.3))
        init.insert(sym, val)
        fg.addPriorDouble(sym, val, gtsam.noiseModel.Isotropic.Sigma(1, float(np.sqrt(var[i]))))

    isam_params = gtsam.ISAM2Params()
    isam_params.setFactorization("QR")
    isam2 = gtsam.ISAM2(isam_params)
    isam2.update(fg, init)

    tc = SimpleNamespace(
        isam2=SimpleNamespace(getISAM2=lambda: isam2),
        _pending_hold_factors=[],
        _last_estimate=isam2.calculateEstimate(),
        _antenna_ecef=lambda pose: pose.translation(),
        nav=SimpleNamespace(armode=armode, elmaskar=0.0, x=np.zeros(3)),
    )
    el = [np.radians(60.0)] * len(keys)
    return tc, keys, key_map, key_pose, el


def test_partial_fix_accepts_the_clean_core_and_does_not_hold(monkeypatch):
    tc, keys, key_map, key_pose, el = _build_tc_isam(n_clean=6, n_noisy=3, seed=3)
    monkeypatch.setattr(ar, "_MIN_FIX", 4)
    n_fixed, fixed_pos = ar._resolve(
        tc, [s for s, _ in keys], el, key_map, key_pose)
    assert 4 <= n_fixed < len(keys) - 1
    assert fixed_pos is not None
    assert not tc._pending_hold_factors


def test_full_fix_holds_dd_constraints(monkeypatch):
    tc, keys, key_map, key_pose, el = _build_tc_isam(n_clean=8, n_noisy=0, seed=3)
    monkeypatch.setattr(ar, "_MIN_FIX", 4)
    n_fixed, fixed_pos = ar._resolve(
        tc, [s for s, _ in keys], el, key_map, key_pose)
    assert n_fixed == len(keys) - 1
    assert fixed_pos is not None
    assert len(tc._pending_hold_factors) == n_fixed


def test_batch_matches_sequential_full_partial_and_rejected_candidates():
    from gnss_fgo.batch_ar import _solve_partial_one

    for clean, noisy in [(16, 0), (16, 3), (11, 3)]:
        tc, _, key_map, _, _ = _build_tc_isam(clean, noisy)
        keys = list(key_map.values())
        graph = ar.ambiguity_graph([keys])
        solver = tc.isam2.getISAM2()
        est = tc._last_estimate
        result = graph.resolvePartial(solver, est, [keys[0]], ar.partial_params())
        basis = graph.cycleBasis()
        cov = solver.jointMarginalCovariance(keys).fullMatrix()
        cycles = basis @ [est.atDouble(k) for k in keys]
        keep, integers, ratio = _solve_partial_one(cycles, basis @ cov @ basis.T)
        assert result.fixed == (clean >= 12)
        if not result.fixed:
            assert keep is None
            continue
        assert len(keep) == result.numFixed == clean
        np.testing.assert_array_equal(result.zTransform[:, keep] @ integers, result.fixedZ)
        np.testing.assert_allclose(ratio, result.ratio())


def test_batch_rejects_uncertain_integers_even_at_high_ratio():
    from gnss_fgo.batch_ar import _solve_partial_one

    # A nearly integral float estimate alone cannot establish a reliable fix.
    keep, _, _ = _solve_partial_one(np.full(12, 1e-6), np.eye(12))
    assert keep is None


def test_batch_partial_drops_highest_variance_pair():
    from gnss_fgo.batch_ar import _solve_partial_one

    a = np.random.default_rng(11).integers(-10, 10, size=14).astype(float)
    a[12:] += 0.49  # last 2 pairs weakly constrained and biased
    Q = np.eye(14) * 1e-4
    Q[12, 12] = 0.05
    Q[13, 13] = 0.08

    keep, _, ratio = _solve_partial_one(a, Q)
    assert list(keep) == list(range(12)) and ratio > 3.0


def test_ffrt_threshold_uses_p0():
    for nb in (12, 16):
        assert ffrt_ratio_threshold(nb, p0=0.001) < ffrt_ratio_threshold(nb, p0=3.0)

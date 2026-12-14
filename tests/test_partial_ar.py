"""Partial AR: a full-set decline with a clean core still fixes."""
import numpy as np

from gnss_fgo.ar import AmbiguityResolver, ffrt_ratio_threshold


def _problem(n_clean=6, n_noisy=3, seed=3):
    rng = np.random.default_rng(seed)
    n = n_clean + n_noisy
    keys = [(s + 1, 0) for s in range(n + 1)]  # ref + n targets
    truth = rng.integers(-20, 20, size=n + 1).astype(float)
    var = np.full(n + 1, 1e-4)
    if n_noisy:
        var[-n_noisy:] = 4.0  # cycles^2: hopeless components
    cov = np.diag(var)
    vals = {k: truth[i] + rng.normal(0, np.sqrt(var[i]) * 0.3)
            for i, k in enumerate(keys)}
    el = {s + 1: np.radians(60.0) for s in range(n + 1)}
    return keys, vals, cov, el, truth


def test_partial_fix_accepts_the_clean_core():
    keys, vals, cov, el, truth = _problem()
    r = AmbiguityResolver(thresar=0.001, thresar_min=1.5, thresar_max=3.0)
    r.min_fix = 4  # synthetic problem is small
    res = r.resolve(vals, cov, keys, el, allow_partial=True)
    assert res.nb > 0
    assert res.dropped > 0
    # the clean targets come back at the true integer offsets
    ref = keys[0]
    for i, k in enumerate(keys[1:7], start=1):
        dd = res.fixed[ref] - res.fixed[k]
        assert abs(dd - (truth[0] - truth[i])) < 0.35


def test_full_fix_reports_dropped_zero():
    keys, vals, cov, el, _ = _problem(n_clean=8, n_noisy=0)
    r = AmbiguityResolver(thresar=3.0)
    r.min_fix = 4  # synthetic problem is small
    res = r.resolve(vals, cov, keys, el)
    assert res.nb == len(res.pairs) and res.dropped == 0


def test_partial_ar_does_not_hold():
    from types import SimpleNamespace
    import gtsam
    from gnss_fgo import ar

    keys, vals, cov, el, _ = _problem(n_clean=6, n_noisy=3, seed=3)
    key_pose = gtsam.symbol("x", 0)
    key_map = {k: gtsam.symbol("n", i) for i, k in enumerate(keys)}

    fg = gtsam.NonlinearFactorGraph()
    init = gtsam.Values()
    init.insert(key_pose, gtsam.Pose3())
    fg.addPriorPose3(key_pose, gtsam.Pose3(), gtsam.noiseModel.Isotropic.Sigma(6, 0.1))
    for i, (k, sym) in enumerate(key_map.items()):
        init.insert(sym, float(vals[k]))
        fg.addPriorDouble(sym, float(vals[k]), gtsam.noiseModel.Isotropic.Sigma(1, float(np.sqrt(cov[i, i]))))

    isam_params = gtsam.ISAM2Params()
    isam_params.setFactorization("QR")
    isam2 = gtsam.ISAM2(isam_params)
    isam2.update(fg, init)

    pushed = []

    class SmootherProxy:
        getISAM2 = lambda self: isam2
        calculateEstimate = lambda self: isam2.calculateEstimate()
        update = lambda self, graph, *_: pushed.append(graph)

    tc = SimpleNamespace(
        isam2=SmootherProxy(),
        nav=SimpleNamespace(armode=2, elmaskar=0.0, x=np.zeros(3)),
        R_enu2ecef=np.eye(3),
        base_ecef=np.zeros(3),
    )
    orig = ar.AmbiguityResolver.min_fix
    ar.AmbiguityResolver.min_fix = 4
    try:
        n_fixed, fixed_pos = ar._resolve(
            tc, [s for s, _ in keys], key_map, key_pose,
            el=[el[s] for s, _ in keys], allow_partial=True)
        assert n_fixed > 0 and n_fixed < len(keys) - 1
        assert fixed_pos is not None
        assert not pushed
    finally:
        ar.AmbiguityResolver.min_fix = orig


def test_batch_partial_drops_highest_variance_pair():
    from gnss_fgo.batch_ar import _solve_partial_one

    a = np.random.default_rng(11).integers(-10, 10, size=6).astype(float)
    a[4:] += 0.49  # last 2 pairs weakly constrained and biased
    Q = np.eye(6) * 1e-4
    Q[4, 4] = 0.05
    Q[5, 5] = 0.08

    keep, _, ratio = _solve_partial_one(a, Q, min_pairs=4)
    assert list(keep) == [0, 1, 2, 3] and ratio > 3.0


def test_ffrt_threshold_uses_p0():
    r = AmbiguityResolver(thresar=0.001, thresar_min=1.5, thresar_max=3.0)
    for nb in (6, 12, 16, 30):
        assert r.ratio_threshold(nb) == ffrt_ratio_threshold(nb, p0=0.001)
    for nb in (12, 16):
        assert r.ratio_threshold(nb) < ffrt_ratio_threshold(nb, p0=3.0)

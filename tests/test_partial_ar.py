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


def test_partial_drops_highest_residual_satellite_first():
    keys, vals, cov, el, truth = _problem(n_clean=6, n_noisy=2, seed=5)
    cov[7, 7] = cov[8, 8] = 1e-4
    vals[keys[7]] = truth[7] + 0.49  # sat 8: half-cycle bias -> fails full AR
    vals[keys[8]] = truth[8]         # sat 9: clean, lower residual
    residuals = {s + 1: 0.01 for s in range(9)}
    residuals[8] = 0.50

    r = AmbiguityResolver(thresar=3.0, thresar_min=1.5, thresar_max=3.0)
    r.min_fix = 4
    res = r.resolve(vals, cov, keys, el, allow_partial=True, residuals=residuals)
    assert res.nb == 7
    assert res.dropped == 1
    for ref, tgt in res.pairs:
        dd = res.fixed[ref] - res.fixed[tgt]
        if tgt[0] != 8:
            assert abs(dd - round(dd)) < 1e-6
        else:
            assert abs(dd - round(dd)) > 1e-2


def test_partial_ar_does_not_hold(monkeypatch):
    from types import SimpleNamespace
    import gtsam
    from gnss_fgo import ar

    keys, vals, cov, el, truth = _problem(n_clean=6, n_noisy=1, seed=7)
    vals[keys[7]] = truth[7] + 0.49
    cov[7, 7] = 1e-4
    residuals = {s + 1: 0.01 for s in range(8)}
    residuals[8] = 0.40

    key_map = {k: gtsam.symbol("n", i) for i, k in enumerate(keys)}
    est = gtsam.Values()
    for k, sym in key_map.items():
        est.insert(sym, float(vals[k]))

    pushed = []

    class DummyIsam2:
        calculateEstimate = lambda self: est
        update = lambda self, graph, *_: pushed.append(graph)

    tc = SimpleNamespace(
        isam2=DummyIsam2(),
        nav=SimpleNamespace(armode=2, elmaskar=0.0, x=np.zeros(3)),
        R_enu2ecef=np.eye(3),
    )
    prob = ar.ArProblem(keys=keys, values=vals, cov=cov,
                        cross=np.zeros((3, len(keys))),
                        elevations=el, residuals=residuals)
    monkeypatch.setattr(ar, "build_problem", lambda *a, **kw: prob)
    orig = ar.AmbiguityResolver.min_fix
    ar.AmbiguityResolver.min_fix = 4
    try:
        n_fixed, _ = ar._resolve(tc, [s for s, _ in keys], key_map, 0, allow_partial=True)
        assert n_fixed == 6 and not pushed
    finally:
        ar.AmbiguityResolver.min_fix = orig


def test_batch_partial_drops_highest_residual_satellite():
    from gnss_fgo.batch_ar import _solve_partial_one

    a = np.random.default_rng(11).integers(-10, 10, size=6).astype(float)
    a[4:] += 0.49  # sat 50 corrupted on 2 freqs
    Q = np.eye(6) * 1e-4
    Q[0, 0] = 0.05  # sat 10 has larger variance, small residual
    res = np.array([0.01, 0.01, 0.01, 0.01, 0.40, 0.35])
    sats = np.array([10, 20, 30, 40, 50, 50])

    keep, _, ratio = _solve_partial_one(a, Q, min_pairs=4, res=res, sats=sats)
    assert list(keep) == [0, 1, 2, 3] and ratio > 3.0


def test_ffrt_threshold_uses_p0():
    r = AmbiguityResolver(thresar=0.001, thresar_min=1.5, thresar_max=3.0)
    for nb in (6, 12, 16, 30):
        assert r.ratio_threshold(nb) == ffrt_ratio_threshold(nb, p0=0.001)
    for nb in (12, 16):
        assert r.ratio_threshold(nb) < ffrt_ratio_threshold(nb, p0=3.0)

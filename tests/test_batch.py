"""gnss_fgo.batch: union-find relations, chain selected inversion, LAMBDA."""
import numpy as np
import scipy.sparse as sp

from gnss_fgo import batch_ar as ils
from gnss_fgo.batch_ar import ArcUnion, selected_inverse


def test_arc_union_transitive_and_conflict():
    uf = ArcUnion()
    assert uf.add(0, 1, 5) == "new"        # N1 - N0 = 5
    assert uf.add(1, 2, -3) == "new"       # N2 - N1 = -3
    assert uf.add(0, 2, 2) == "same"       # implied: N2 - N0 = 2
    assert uf.add(2, 0, -2) == "same"
    assert uf.add(0, 2, 3) == "conflict"
    assert uf.resolved(0, 2) and not uf.resolved(0, 7)
    r0, o0 = uf.find(0)
    r2, o2 = uf.find(2)
    assert r0 == r2 and o2 - o0 == 2


def _chain_problem(rng, n_ep=12, sdim=2, arcs=((0, 5), (2, 9), (4, 11), (0, 11), (7, 10))):
    """Random SPD information over epoch states (sdim each, linked k-1 -> k)
    and arcs alive over [first, last]; every factor touches variables that
    coexist at one epoch, as in the batch graphs."""
    na = len(arcs)
    n = na + sdim * n_ep
    xcol = lambda k: na + sdim * k  # noqa: E731
    H = np.zeros((n, n))

    def add(cols):
        J = rng.normal(size=(len(cols) + 1, len(cols)))
        H[np.ix_(cols, cols)] += J.T @ J

    for k in range(n_ep):
        alive = [a for a, (f, l) in enumerate(arcs) if f <= k <= l]
        xs = list(range(xcol(k), xcol(k) + sdim))
        add(xs + alive)
        if k > 0:
            add(list(range(xcol(k - 1), xcol(k - 1) + sdim)) + xs)
    for a in range(na):
        H[a, a] += 1e-2                       # weak gauge prior
    ent = np.zeros(n, np.int64)
    eli = np.zeros(n, np.int64)
    for a, (f, l) in enumerate(arcs):
        ent[a], eli[a] = f, l
    for k in range(n_ep):
        ent[xcol(k):xcol(k) + sdim] = max(k - 1, 0)
        eli[xcol(k):xcol(k) + sdim] = k
    epoch_cols = {k: [a for a, (f, l) in enumerate(arcs) if f <= k <= l] for k in range(n_ep)}
    return H, ent, eli, n_ep, epoch_cols


def test_selected_inverse_matches_dense_inverse():
    H, ent, eli, n_ep, epoch_cols = _chain_problem(np.random.default_rng(0))
    Q = selected_inverse(sp.coo_matrix(H), ent, eli, n_ep, epoch_cols)
    S = np.linalg.inv(H)
    for k, cols in epoch_cols.items():
        np.testing.assert_allclose(Q[k], S[np.ix_(cols, cols)], rtol=1e-8, atol=1e-10)


def _lambda_case():
    # Classic 3-D example (Teunissen); integer LS solution is (5, 3, 4).
    Q = np.array([[6.2900, 5.9780, 0.5440], [5.9780, 6.2920, 2.3400], [0.5440, 2.3400, 6.2880]])
    return np.array([5.45, 3.10, 2.97]), Q


def test_lambda_known_answer(monkeypatch):
    from gnss_fgo import ar
    monkeypatch.setattr(ar, "_MIN_FIX", 3)
    monkeypatch.setattr(ar, "_PAR_P0", 0.)
    a, Q = _lambda_case()
    keep, best, ratio = ils._solve_partial_one(a, Q, ratio_min=1.)
    assert list(keep) == [0, 1, 2]
    assert list(best) == [5, 3, 4] and ratio >= 1.


def test_lambda_parallel_matches_serial():
    rng = np.random.default_rng(1)
    probs = []
    for i in range(300):  # above the pool threshold
        n = 12 + i % 15
        A = rng.normal(size=(n, n))
        Q = A @ A.T * 1e-5 + np.eye(n) * 1e-4
        probs.append((i, None, rng.integers(-20, 21, n) + rng.normal(size=n) * 0.02, Q))
    serial = ils._solve_epochs(probs, 1, None)
    parallel = ils._solve_epochs(probs, 2, None)
    assert any(keep is not None for keep, _, _ in serial)
    for x, y in zip(serial, parallel, strict=True):
        for left, right in zip(x, y, strict=True):
            np.testing.assert_equal(left, right)


def test_validate_fix_counts_unique_sats():
    from gnss_fgo.batch_ar import validate_fix
    from gnss_fgo.batch_preparation import ARC, N_COLS, SAT

    rows = np.zeros((4, N_COLS))
    rows[:, ARC] = [10, 11, 12, 13]
    rows[:, SAT] = [1, 2, 3, 4]
    accepted = [(10, 11 + i, 0) for i in range(3)]
    cp_res = np.zeros(4)

    # 3 pairs sharing sat 1 -> 4 unique satellites {1, 2, 3, 4}
    fix4, _, _ = validate_fix(rows, accepted, cp_res, 1, fix_min_pairs=3, fix_min_sats=4)
    assert bool(fix4[0]) is True

    fix5, _, _ = validate_fix(rows, accepted, cp_res, 1, fix_min_pairs=3, fix_min_sats=5)
    assert bool(fix5[0]) is False


def test_batch_config_shares_tc_env(monkeypatch):
    from gnss_fgo.config import BatchConfig

    monkeypatch.setenv("ACC_NOISE", "2.89e-3")
    cfg = BatchConfig()
    assert np.isclose(cfg.tc.acc_noise, 2.89e-3)
    assert np.isclose(cfg.sig_cp, cfg.tc.err_a)
    assert np.isclose(cfg.sig_pr, cfg.tc.err_a * cfg.tc.err_eratio_pr)


def test_seed_ambiguities_from_float_measurement_rows():
    import gtsam
    from gnss_fgo import batch_graph as bg, batch_preparation as bp

    rows = np.zeros((2, bp.N_COLS))
    rows[:, bp.LAM] = 0.25
    rows[:, bp.ARC] = [7, 8]
    rows[:, bp.PHASE] = [11, 15]
    rows[:, bp.CODE] = [10, 13]
    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    bg.add_ambiguities(graph, values, rows, 30.)
    assert graph.size() == 2
    assert values.atDouble(bg.N(7)) == 4
    assert values.atDouble(bg.N(8)) == 8


def test_batch_cycles_separate_bands_and_skip_code_only_and_glonass():
    from cssrlib.gnss import uGNSS
    from gnss_fgo import batch_preparation as bp

    rows = np.zeros((8, bp.N_COLS))
    rows[:, bp.SAT] = np.arange(8)
    rows[:, bp.SYSTEM] = [uGNSS.GPS] * 6 + [uGNSS.GLO] * 2
    rows[:, bp.FREQ] = [0, 0, 0, 0, 1, 1, 0, 0]
    rows[:, bp.ARC] = [8, 2, 5, -1, 9, 3, 4, 7]
    pairs, arcs = ils.group_epochs(rows)[0]
    assert list(arcs) == [2, 3, 5, 8, 9]
    assert len(pairs) == 3
    rows[:, bp.SAT] %= 4
    skipped, same_arcs = ils.group_epochs(rows)[0]
    assert not len(skipped)
    np.testing.assert_array_equal(arcs, same_arcs)
    assert all(set(pair) <= {8, 2, 5} or set(pair) == {9, 3} for pair in pairs)


def test_fix_uses_resolved_component_spread():
    from gnss_fgo import batch_preparation as bp

    rows = np.zeros((6, bp.N_COLS))
    rows[:, bp.ARC] = np.arange(6)
    rows[:, bp.SAT] = np.arange(6)
    accepted = [(0, i, 0) for i in range(1, 5)]
    errors = np.array([0., .03, -.03, 0., 0., 100.])
    fix, rejected, worst = ils.validate_fix(rows, accepted, errors, 1)
    assert not fix[0] and rejected[0] and np.isclose(worst[0], .06)
    fix, _, _ = ils.validate_fix(rows, accepted, errors / 2, 1)
    assert fix[0]


def test_batch_fix_propagates_only_on_continuing_arcs():
    import gtsam
    from gnss_fgo import batch_preparation as bp

    # Only the first epoch has enough cycles to propose integer constraints.
    rows = np.zeros((23, bp.N_COLS))
    rows[:, bp.EPOCH] = np.repeat([0, 1, 2], [13, 5, 5])
    rows[:, bp.SAT] = np.r_[1:14, 1:6, 1:6]
    rows[:, bp.ARC] = rows[:, bp.SAT] - 1
    rows[-1, bp.ARC] = 13  # A slip starts a new arc on the same satellite.
    values = gtsam.Values()
    for i in range(14):
        values.insert(ils.N(i), float(i))
    accepted, _, passed, _ = ils.resolve(
        ils.group_epochs(rows), values, {0: np.eye(13) * 1e-4}, workers=1)
    assert passed == {0}
    fix, _, _ = ils.validate_fix(rows, accepted, np.zeros(len(rows)), 3)
    np.testing.assert_array_equal(fix, [True, True, False])


def test_cache_version_and_empty_ar(tmp_path):
    import pytest
    from gnss_fgo import batch_preparation as bp

    path = tmp_path / "cache.npz"
    np.savez(path, rows=np.empty((0, 28)))
    with pytest.raises(ValueError, match="Rebuild"):
        bp.load(path)
    np.savez(path, cache_version=2, rows=np.empty((0, bp.N_COLS)))
    with pytest.raises(ValueError, match="Rebuild"):
        bp.load(path)
    data = dict(rows=np.empty((0, bp.N_COLS)), dop=np.empty((0, bp.N_DOP_COLS)),
                tow=np.arange(2), rb=np.ones(3), pos0=np.zeros(3))
    bp.save(path, data)
    loaded = bp.load(path)
    for key, value in data.items():
        np.testing.assert_array_equal(loaded[key], value)
    assert ils.resolve(ils.group_epochs(loaded["rows"]), None, {})[-1]["ratio_pass"] == 0

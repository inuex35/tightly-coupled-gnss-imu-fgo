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


def test_lambda_known_answer():
    a, Q = _lambda_case()
    best, _, s, info = ils.lambda_batch([a], [Q], workers=1)
    assert list(best[0]) == [5, 3, 4]
    assert s[0, 1] >= s[0, 0] and info[0] == 0


def test_lambda_parallel_matches_serial():
    rng = np.random.default_rng(1)
    ahats, Qs = [], []
    for i in range(300):   # above the pool threshold
        n = 3 + i % 15
        A = rng.normal(size=(n, n))
        Qs.append(A @ A.T * 0.05 + np.eye(n) * 0.01)
        ahats.append(rng.normal(size=n) * 20)
    b1, _, s1, i1 = ils.lambda_batch(ahats, Qs, workers=1)
    b2, _, s2, i2 = ils.lambda_batch(ahats, Qs, workers=2)
    assert np.all(i1 == 0) and np.all(i2 == 0)
    for x, y in zip(b1, b2):
        assert list(x) == list(y)
    np.testing.assert_allclose(s1, s2)


def test_validate_fix_counts_unique_sats():
    from gnss_fgo.batch_ar import validate_fix
    from gnss_fgo.batch_preparation import (
        ARC_REF, ARC_TGT, EPOCH, N_DD_COLS, SATNO_REF, SATNO_TGT,
    )

    rows = np.zeros((3, N_DD_COLS))
    for i, st in enumerate([2, 3, 4]):
        rows[i, EPOCH] = 0
        rows[i, ARC_REF], rows[i, ARC_TGT] = 10, 11 + i
        rows[i, SATNO_REF], rows[i, SATNO_TGT] = 1, st
    accepted = [(10, 11 + i, 0) for i in range(3)]
    cp_res = np.zeros(3)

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

    rows = np.zeros((2, bp.N_DD_COLS))
    rows[:, [bp.LAM, bp.ARC_REF, bp.ARC_TGT]] = [0.25, 7, 8]
    rows[:, [bp.CP_RR, bp.CP_RT, bp.PR_RR, bp.PR_RT]] = [11, 15, 10, 13]
    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    bg.add_ambiguities(graph, values, rows, 30.)
    assert graph.size() == 2
    assert values.atDouble(bg.N(7)) == 4
    assert values.atDouble(bg.N(8)) == 8

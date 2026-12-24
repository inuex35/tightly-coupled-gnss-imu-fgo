"""Reference-free grouping and GTSAM AmbiguityGraph AR tests."""
import numpy as np
import gtsam

from gnss_fgo.ar import _ambiguity_bands, _hold_constraints
from gnss_fgo.manifold_ar import ManifoldAmbiguityConditioner

KEYS = [(1, 0), (2, 0), (3, 0), (4, 0)]     # four GPS sats, one band
EL = {1: 1.2, 2: 0.9, 3: 0.7, 4: 0.5}
TRUTH = {(1, 0): 100.0, (2, 0): -250.0, (3, 0): 731.0, (4, 0): 12.0}


def test_clean_fix_recovers_integers():
    rng = np.random.default_rng(7)
    key_pose = gtsam.symbol("x", 0)
    key_map = {k: gtsam.symbol("n", i) for i, k in enumerate(KEYS)}

    fg = gtsam.NonlinearFactorGraph()
    init = gtsam.Values()
    init.insert(key_pose, gtsam.Pose3())
    fg.addPriorPose3(key_pose, gtsam.Pose3(), gtsam.noiseModel.Isotropic.Sigma(6, 0.1))
    for k, sym in key_map.items():
        val = TRUTH[k] + float(rng.normal(0, 0.01))
        init.insert(sym, val)
        fg.addPriorDouble(sym, val, gtsam.noiseModel.Isotropic.Sigma(1, 0.01))

    edges = [gtsam.AmbiguityEdge(0, 0, 0, key_map[k]) for k in KEYS]
    amb_graph = gtsam.AmbiguityGraph(edges)
    res = ManifoldAmbiguityConditioner(amb_graph).resolve(
        fg, init, [key_pose], True, gtsam.LatticeReduction.MLAMBDA)
    expected = amb_graph.cycleBasis() @ np.array([TRUTH[k] for k in KEYS])
    np.testing.assert_allclose(res.integer_cycles, expected)


def test_noisy_float_is_not_blindly_fixed():
    rng = np.random.default_rng(3)
    key_pose = gtsam.symbol("x", 0)
    key_map = {k: gtsam.symbol("n", i) for i, k in enumerate(KEYS)}

    fg = gtsam.NonlinearFactorGraph()
    init = gtsam.Values()
    init.insert(key_pose, gtsam.Pose3())
    fg.addPriorPose3(key_pose, gtsam.Pose3(), gtsam.noiseModel.Isotropic.Sigma(6, 0.1))
    for k, sym in key_map.items():
        val = TRUTH[k] + float(rng.normal(0, 0.45))
        init.insert(sym, val)
        fg.addPriorDouble(sym, val, gtsam.noiseModel.Isotropic.Sigma(1, 0.45))

    edges = [gtsam.AmbiguityEdge(0, 0, 0, key_map[k]) for k in KEYS]
    amb_graph = gtsam.AmbiguityGraph(edges)
    params = gtsam.GnssPartialAmbiguityParams(0.995, 3.0, 3, gtsam.LatticeReduction.MLAMBDA)
    res = ManifoldAmbiguityConditioner(amb_graph).resolve_partial(fg, init, [key_pose], params)
    assert not res.fixed


def test_ambiguity_bands_preserve_all_eligible_satellites():
    assert _ambiguity_bands(KEYS[::-1], EL, 0) == [KEYS]
    assert _ambiguity_bands(KEYS, EL, 0.6) == [KEYS[:3]]


def test_bands_exclude_glonass_and_singletons():
    from cssrlib.gnss import prn2sat, uGNSS
    glo = [(prn2sat(uGNSS.GLO, p), 0) for p in (1, 2)]
    keys = KEYS + [(1, 1)] + glo
    assert _ambiguity_bands(keys, {s: 1. for s, _ in keys}, 0.) == [KEYS]


def test_hold_uses_actual_cycle_sign_and_edge_order():
    from types import SimpleNamespace
    cond = SimpleNamespace(edge_keys=[31, 8, 16], cycle_basis=np.array([[1, 0, -1], [-1, 1, 0]]))
    assert _hold_constraints(cond, [7, -5]) == [(16, 31, 7.), (31, 8, -5.)]


def test_multiple_bands_have_independent_integer_cycles():
    keys = [31, 8, 16, 24, 9]
    edges = [gtsam.AmbiguityEdge(0, 0, i % 2, k) for i, k in enumerate(keys)]
    cond = ManifoldAmbiguityConditioner(gtsam.AmbiguityGraph(edges))
    values = np.array([10, 30, 20, -10, 42])
    holds = _hold_constraints(cond, cond.cycle_basis @ values)
    assert len(holds) == 3
    for a, b, n in holds:
        assert keys.index(a) % 2 == keys.index(b) % 2
        assert values[keys.index(b)] - values[keys.index(a)] == n

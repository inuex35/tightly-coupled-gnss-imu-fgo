"""Double-difference pairing and GTSAM AmbiguityGraph AR tests."""
import numpy as np
import gtsam

from gnss_fgo.ar import double_difference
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
    for row, tgt in enumerate(KEYS[1:]):
        expected = round(TRUTH[tgt] - TRUTH[KEYS[0]])
        assert abs(res.integer_cycles[row] - expected) < 1e-9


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


def test_reference_is_shared_within_group():
    pairs = double_difference(KEYS, EL)
    assert len({ref for ref, _ in pairs}) == 1 and len(pairs) == 3


def test_elevation_mask_drops_low_sats():
    pairs = double_difference(KEYS, EL, el_mask=0.6)
    assert 4 not in {s for pair in pairs for (s, _) in pair}


def test_double_difference_picks_highest_elevation_when_no_snr():
    el = {1: 0.5, 2: 0.7, 3: 0.9, 4: 1.2}
    pairs = double_difference(KEYS, el)
    refs = {ref for ref, _ in pairs}
    assert refs == {(4, 0)}


def test_double_difference_prefers_higher_snr_over_slightly_higher_el():
    el = {1: 1.0, 2: 0.9, 3: 0.5, 4: 0.4}
    snr = {1: 25.0, 2: 45.0, 3: 30.0, 4: 30.0}
    pairs = double_difference(KEYS, el, snr=snr)
    refs = {ref for ref, _ in pairs}
    assert refs == {(2, 0)}


def test_ref_sat_var_proxy_monotonic_in_el_and_snr():
    from gnss_fgo.factors import ref_sat_var_proxy
    assert ref_sat_var_proxy(1.2, 40.0) < ref_sat_var_proxy(0.6, 40.0)
    assert ref_sat_var_proxy(0.8, 45.0) < ref_sat_var_proxy(0.8, 30.0)

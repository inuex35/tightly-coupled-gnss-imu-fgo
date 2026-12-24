"""Reference-free grouping and GTSAM AmbiguityGraph AR tests."""
import numpy as np
import gtsam

from gnss_fgo.ar import _ambiguity_bands, _hold_constraints

KEYS = [(1, 0), (2, 0), (3, 0), (4, 0)]     # four GPS sats, one band
EL = {1: 1.2, 2: 0.9, 3: 0.7, 4: 0.5}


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
    cond = SimpleNamespace(edges=lambda: [SimpleNamespace(key=k) for k in (31, 8, 16)],
                           cycleBasis=lambda: np.array([[1, 0, -1], [-1, 1, 0]]))
    assert _hold_constraints(cond, [7, -5]) == [(16, 31, 7.), (31, 8, -5.)]


def test_multiple_bands_have_independent_integer_cycles():
    keys = [31, 8, 16, 24, 9]
    edges = [gtsam.AmbiguityEdge(0, 0, i % 2, k) for i, k in enumerate(keys)]
    cond = gtsam.AmbiguityGraph(edges)
    values = np.array([10, 30, 20, -10, 42])
    holds = _hold_constraints(cond, cond.cycleBasis() @ values)
    assert len(holds) == 3
    for a, b, n in holds:
        assert keys.index(a) % 2 == keys.index(b) % 2
        assert values[keys.index(b)] - values[keys.index(a)] == n

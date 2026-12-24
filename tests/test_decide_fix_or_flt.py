"""Pure Stage-D FIX/FLT decision tests (no heuristic post-gates)."""
import types
import numpy as np

from gnss_fgo.runner import _decide_fix_or_flt


def _tc(smode):
    return types.SimpleNamespace(nav=types.SimpleNamespace(smode=smode))


def test_float_mode_passes_through():
    info = {}
    sol, tag, nb = _decide_fix_or_flt(_tc(smode=5), np.zeros(3), 0, None, info)
    assert (tag, nb) == ('FLT', 0)


def test_clean_fix_accepted():
    tc, info = _tc(smode=5), {}
    sol, tag, nb = _decide_fix_or_flt(
        tc, np.zeros(3), 12, np.array([0.01, 0.0, 0.0]), info)
    assert (tag, nb, tc.nav.smode) == ('FIX', 12, 4)
    assert 'lambda_correction' in info


def test_bie_updates_position_and_clears_previous_fix():
    tc, info = _tc(smode=4), {}
    bie = np.array([0.01, 0.0, 0.0])
    sol, tag, nb = _decide_fix_or_flt(tc, np.zeros(3), 0, bie, info)
    np.testing.assert_array_equal(sol, bie)
    assert (tag, nb, tc.nav.smode) == ('FLT', 0, 5)
    assert 'lambda_correction' not in info

"""Clock-free persistent-arc ambiguity seeding tests."""
from types import SimpleNamespace

import gtsam
import pytest

from gnss_fgo.factors import _DdGraphCtx
from gnss_fgo.runner import ImuGnssTc
from gnss_fgo.slip import SatStateMap


def _context(existing=None):
    tc = SimpleNamespace(_sat_states=SatStateMap(), N=ImuGnssTc.N, _noise1=ImuGnssTc._noise1)
    return _DdGraphCtx(tc, gtsam.NonlinearFactorGraph(), gtsam.Values(), existing)


def test_seed_is_clock_free():
    for clock in (0., 150., -3000., 45678.9):
        ctx = _context()
        key = ctx.ambiguity_key(7, 0, 0.1903, 600. + clock, 595. + clock)
        assert ctx.values.atDouble(key) == pytest.approx(5 / 0.1903, abs=1e-9)
        assert ctx.seeded_sat_freqs == {(7, 0)}
        assert ctx.graph.size() == 1


def test_existing_smoother_key_is_reused_without_reprior():
    existing = gtsam.Values()
    key = ImuGnssTc.N(7, 0)
    existing.insert(key, 55.25)
    ctx = _context(existing)
    assert ctx.ambiguity_key(7, 0, 0.1903, 600., 595.) == key
    assert ctx.graph.size() == 0
    assert not ctx.values.exists(key)
    assert ctx.new_amb == {(7, 0): key}
    assert not ctx.seeded_sat_freqs

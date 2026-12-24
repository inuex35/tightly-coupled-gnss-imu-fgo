"""Regression tests: varerr scale and N-symbol decode."""
import math
import types

import gtsam
import pytest

from gnss_fgo.factors import sd_obs_sigma
from gnss_fgo.runner import ImuGnssTc


def test_varerr_zenith_values():
    tc = types.SimpleNamespace(cfg=types.SimpleNamespace(err_eratio_pr=100., err_a=0.001))
    code = sd_obs_sigma(tc, True, 45., 45., 0.2)
    phase = sd_obs_sigma(tc, False, 45., 45., 0.2)
    low = sd_obs_sigma(tc, True, 35., 45., 0.2)
    assert math.hypot(code, code) == pytest.approx(0.2828, abs=2e-3)
    assert math.hypot(phase, phase) == pytest.approx(0.002860, abs=2e-5)
    assert math.hypot(code, low) / math.hypot(code, code) == pytest.approx(math.sqrt(13 / 4), rel=1e-3)


def test_n_symbol_roundtrip():
    for s, f, gen in [(1, 0, 0), (63, 2, 7), (255, 9, 1_500_007)]:
        key = ImuGnssTc.N(s, f, gen)
        sym = gtsam.Symbol(key)
        assert sym.chr() == ord('n')
        idx = sym.index() % 100000
        assert (idx // 10, idx % 10) == (s, f)

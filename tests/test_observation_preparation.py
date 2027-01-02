"""The sequential entry point forwards the common frontend result directly."""
from types import SimpleNamespace

import numpy as np
import pytest

from gnss_fgo import runner


@pytest.mark.parametrize("has_base", [True, False])
def test_process_uses_common_observations(monkeypatch, has_base):
    obs = SimpleNamespace(t=42)
    obsb = object() if has_base else None
    raw = object() if has_base else None

    def prepare(rover, base, pos_pred):
        assert rover is obs and base is obsb
        np.testing.assert_array_equal(pos_pred, [1, 2, 3])
        return raw

    tc = SimpleNamespace(
        engine=SimpleNamespace(prepare_common_observations=prepare),
        nav=SimpleNamespace(x=np.array([1., 2., 3., 4.]), t=None),
        _update_epoch_dt=lambda _: None, isam2=None, epoch=0, smoother_node_idx=0)

    def run(tc_arg, rover, base, dd, info):
        assert tc_arg is tc and rover is obs and base is obsb and dd is raw
        assert tc.nav.t == obs.t
        return "result"

    monkeypatch.setattr(runner, "run_tc_epoch", run)
    assert runner.ImuGnssTc.process(tc, obs, obsb) == "result"
    assert tc.epoch == 1

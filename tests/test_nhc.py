"""Check the rear-axle constraint on a straight trajectory with nonzero yaw rate."""
import gtsam
import numpy as np
import pytest

from gnss_fgo.batch_graph import MOUNT, build_tc_backbone
from gnss_fgo.batch_preparation import N_COLS
from gnss_fgo.config import BatchConfig, TcConfig


def backbone(**settings):
    tow = np.arange(5.)
    rb = np.array([6378137., 0., 0.])
    antenna = rb + tow[:, None] * [0., 4., 0.]
    meas = dict(tow=tow, rb=rb, rows=np.empty((0, N_COLS)))
    imu = tow, np.zeros((5, 3)), np.tile([0., 0., 0.5], (5, 1))
    cfg = BatchConfig(tc=TcConfig(**settings), lever=np.zeros(3))
    graph, values, _, _ = build_tc_backbone(meas, imu, antenna, cfg)
    nhc = [graph.at(i) for i in range(graph.size()) if isinstance(graph.at(i), gtsam.NhcFactor)]
    return nhc, values


@pytest.mark.parametrize('axis', ['nhc_sigma_lat', 'nhc_sigma_vert'])
def test_zero_sigma_disables_nhc(axis):
    factors, _ = backbone(**{axis: 0.})
    assert not factors


def test_batch_uses_rear_axle_lever():
    factors, values = backbone(nhc_lever='-2,0,0', nhc_sigma_lat=0.5)
    assert len(factors) == 5
    assert all(MOUNT in factor.keys() for factor in factors)
    # A 2 m offset at 0.5 rad/s gives 1 m/s of lateral velocity.
    assert factors[2].error(values) == pytest.approx(0.5 * (1. / 0.5) ** 2)

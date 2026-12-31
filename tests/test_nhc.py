"""Check the rear-axle constraint on a straight trajectory with nonzero yaw rate."""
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
    nhc = [f for f in (graph.at(i) for i in range(graph.size()))
           if len(f.keys()) == 3 and MOUNT in f.keys()]
    return nhc, values


@pytest.mark.parametrize('axis', ['nhc_sigma_lat', 'nhc_sigma_vert'])
def test_zero_sigma_disables_nhc(axis):
    factors, _ = backbone(**{axis: 0.})
    assert not factors


def test_batch_uses_rear_axle_lever():
    factors, values = backbone(nhc_lever='-2,0,0', nhc_sigma_lat=0.5)
    assert len(factors) == 5
    assert values.atPoint2(MOUNT).shape == (2,)
    # A 2 m offset at 0.5 rad/s gives 1 m/s of lateral velocity.
    assert factors[2].error(values) == pytest.approx(0.5 * (1. / 0.5) ** 2)


def test_mount_linearization_uses_pitch_then_yaw():
    factors, values = backbone(nhc_lever='-2,0,0')
    factor = factors[2]
    angles = np.array([0.2, -0.3])
    values.update(MOUNT, angles)
    A, b = factor.linearize(values).jacobian()
    assert A.shape == (2, 6 + 3 + 2)
    np.testing.assert_allclose(-b, factor.whitenedError(values))
    for col, step in zip(A[:, -2:].T, np.eye(2) * 1e-6):
        values.update(MOUNT, angles + step)
        plus = factor.whitenedError(values)
        values.update(MOUNT, angles - step)
        minus = factor.whitenedError(values)
        np.testing.assert_allclose(col, (plus - minus) / 2e-6, atol=1e-7)

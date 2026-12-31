"""Check the rear-axle constraint on a straight trajectory with nonzero yaw rate."""
import gtsam
import numpy as np
import pytest

from gnss_fgo.batch_graph import MOUNT, build_tc_backbone
from gnss_fgo.batch_preparation import N_COLS
from gnss_fgo.config import BatchConfig, TcConfig
from gnss_fgo.factors import mount_std_deg


def backbone(**settings):
    tow = np.arange(5.)
    rb = np.array([6378137., 0., 0.])
    antenna = rb + tow[:, None] * [0., 4., 0.]
    meas = dict(tow=tow, rb=rb, rows=np.empty((0, N_COLS)))
    imu = tow, np.zeros((5, 3)), np.tile([0., 0., 0.5], (5, 1))
    cfg = BatchConfig(tc=TcConfig(**settings), lever=np.zeros(3))
    graph, values, _, _ = build_tc_backbone(meas, imu, antenna, cfg)
    nhc = [f for f in (graph.at(i) for i in range(graph.size()))
           if isinstance(f, gtsam.NhcFactor)]
    return nhc, values


@pytest.mark.parametrize('axis', ['nhc_sigma_lat', 'nhc_sigma_vert'])
def test_zero_sigma_disables_nhc(axis):
    factors, _ = backbone(**{axis: 0.})
    assert not factors


def test_batch_uses_rear_axle_lever():
    factors, values = backbone(nhc_lever='-2,0,0', nhc_sigma_lat=0.5)
    assert len(factors) == 5
    assert all(f.keys()[-1] == MOUNT for f in factors)
    np.testing.assert_allclose(values.atPose3(MOUNT).translation(), [-2., 0., 0.])
    # A 2 m offset at 0.5 rad/s gives 1 m/s of lateral velocity.
    assert factors[2].error(values) == pytest.approx(0.5 * (1. / 0.5) ** 2)


def test_mount_stds_follow_pitch_and_yaw():
    frame = gtsam.Pose3(gtsam.Rot3.Pitch(0.3), np.zeros(3))
    cov = np.diag(np.square([0.001, 0.02, 0.03, 1., 2., 3.]))
    expected = np.rad2deg([0.02, 0.03 / np.cos(0.3)])
    np.testing.assert_allclose(mount_std_deg(frame, cov), expected)

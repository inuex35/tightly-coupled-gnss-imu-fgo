"""Regression test for world-frame Pose(0) tilt/yaw prior and marginal yaw std."""

import gtsam
import numpy as np

from gnss_fgo.runner import _pose0_world_prior_noise
from gnss_fgo.utils import euler_to_R_body2enu, make_imu_params


def test_pose0_world_prior_prevents_tilt_to_yaw_leakage():
    """Tilted Pose(0) must keep world-Z yaw std ~180 deg across stationary IMU steps."""
    P0, V0, B0 = gtsam.symbol('P', 0), gtsam.symbol('v', 0), gtsam.symbol('b', 0)
    P1, V1, B1 = gtsam.symbol('P', 1), gtsam.symbol('v', 1), gtsam.symbol('b', 1)

    R0 = gtsam.Rot3(euler_to_R_body2enu(np.deg2rad(-1.2), np.deg2rad(2.2), 0.0))
    pose0 = gtsam.Pose3(R0, gtsam.Point3(0.0, 0.0, 0.0))
    bias0 = gtsam.imuBias.ConstantBias(np.zeros(3), np.zeros(3))

    pim = gtsam.PreintegratedCombinedMeasurements(make_imu_params(), bias0)
    acc_b = R0.matrix().T @ np.array([0.0, 0.0, 9.81])
    for _ in range(20):
        pim.integrateMeasurement(acc_b, np.zeros(3), 0.01)

    params = gtsam.ISAM2Params()
    params.setFactorization("QR")
    params.setRelinearizeThreshold(0.01)
    params.relinearizeSkip = 1
    fls = gtsam.IncrementalFixedLagSmoother(1.0, params)

    rot_sigma = np.deg2rad(2.0)
    g0 = gtsam.NonlinearFactorGraph()
    v0 = gtsam.Values()
    ts0 = gtsam.FixedLagSmootherKeyTimestampMap()
    g0.addPriorPose3(P0, pose0, _pose0_world_prior_noise(pose0, rot_sigma, pos_sigma=1.0))
    g0.addPriorVector(V0, np.zeros(3), gtsam.noiseModel.Isotropic.Sigma(3, 0.02))
    g0.addPriorConstantBias(
        B0, bias0, gtsam.noiseModel.Diagonal.Sigmas(np.array([0.34, 0.34, 0.34, 0.01, 0.01, 0.01])))
    v0.insert(P0, pose0)
    v0.insert(V0, np.zeros(3))
    v0.insert(B0, bias0)
    ts0[P0] = ts0[V0] = ts0[B0] = 0.2
    fls.update(g0, v0, ts0)

    g1 = gtsam.NonlinearFactorGraph()
    v1 = gtsam.Values()
    ts1 = gtsam.FixedLagSmootherKeyTimestampMap()
    g1.add(gtsam.CombinedImuFactor(P0, V0, P1, V1, B0, B1, pim))
    g1.addPriorVector(V1, np.zeros(3), gtsam.noiseModel.Isotropic.Sigma(3, 0.02))
    v1.insert(P1, pose0)
    v1.insert(V1, np.zeros(3))
    v1.insert(B1, bias0)
    for k in (P0, V0, B0, P1, V1, B1):
        ts1[k] = 0.4
    fls.update(g1, v1, ts1)

    est = fls.calculateEstimate()
    for key in (P0, P1):
        R_b2w = est.atPose3(key).rotation().matrix()
        cov_w = R_b2w @ fls.marginalCovariance(key)[:3, :3] @ R_b2w.T
        std_w_deg = np.rad2deg(np.sqrt(np.maximum(np.diag(cov_w), 0.0)))
        assert std_w_deg[0] <= 2.05
        assert std_w_deg[1] <= 2.05
        assert std_w_deg[2] >= 179.5

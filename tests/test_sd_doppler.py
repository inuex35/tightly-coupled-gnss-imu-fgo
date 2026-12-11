"""Unit tests for upstream gtsam SingleDifferenceDopplerFactor / Arm."""

import gtsam
import numpy as np
from gtsam import (
    SingleDifferenceDopplerFactor,
    SingleDifferenceDopplerFactorArm,
)

from factor_check import check_factor_jacobians

SAT_POS_TARGET = np.array([15524471.18, -6304441.44, 20851474.88])
SAT_POS_REF = np.array([-5824269.46, -22935011.27, -12195522.22])
SAT_VEL_TARGET = np.array([-1200.0, 2400.0, 800.0])
SAT_VEL_REF = np.array([-1300.0, 2500.0, 900.0])
RECEIVER_POS = np.array([-3961900.0, 3349000.0, 3698215.0])
LAMBDA_L1 = 0.190293672798365
LAMBDA_L5 = 299792458.0 / 1176450000.0
SIGMA = 0.05


def test_error_at_rest():
    model = gtsam.noiseModel.Isotropic.Sigma(1, SIGMA)
    factor = SingleDifferenceDopplerFactor(
        0, -1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, model, 1.2e-9, 0.8e-9,
    )
    values = gtsam.Values()
    values.insert(0, np.zeros(3))
    expected = 0.5 * (factor.offset() / SIGMA) ** 2
    assert np.isclose(factor.error(values), expected, atol=1e-9)


def test_two_wavelength_offset_matches_formula():
    dop_t, dop_r = -1500.0, -1100.0
    clk_t, clk_r = 1.2e-9, 0.8e-9
    f_l1 = SingleDifferenceDopplerFactor(
        0, dop_t, dop_r, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, gtsam.noiseModel.Isotropic.Sigma(1, SIGMA), clk_t, clk_r,
    )
    f_mix = SingleDifferenceDopplerFactor(
        0, dop_t, dop_r, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, gtsam.noiseModel.Isotropic.Sigma(1, SIGMA), clk_t, clk_r,
    )
    # Changing wavelengthTarget from LAMBDA_L1 to LAMBDA_L5 changes
    # measRangeRateDiff = -lam_t*dop_t + lam_r*dop_r by -(LAMBDA_L5 - LAMBDA_L1)*dop_t,
    # so offset increases by (LAMBDA_L5 - LAMBDA_L1)*dop_t.
    expected_delta = (LAMBDA_L5 - LAMBDA_L1) * dop_t
    assert np.isclose(f_mix.offset() - f_l1.offset(), expected_delta, atol=1e-9)


def test_sd_doppler_jacobians():
    model = gtsam.noiseModel.Isotropic.Sigma(1, SIGMA)
    factor = SingleDifferenceDopplerFactor(
        0, -1500.0, -1400.0, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, model, 1.2e-9, 0.8e-9,
    )
    values = gtsam.Values()
    values.insert(0, np.array([12.3, -4.5, 0.8]))
    check_factor_jacobians(factor, values, atol=1e-6)


def test_arm_reduces_without_rotation():
    model = gtsam.noiseModel.Isotropic.Sigma(1, SIGMA)
    plain = SingleDifferenceDopplerFactor(
        0, -1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, model, 1.2e-9, 0.8e-9,
    )
    arm = SingleDifferenceDopplerFactorArm(
        1, 0, -1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, np.array([0.5, 0.1, -0.3]), np.zeros(3),
        model, 1.2e-9, 0.8e-9,
    )
    vp = gtsam.Values()
    vp.insert(0, np.array([1.2, -0.5, 0.3]))
    va = gtsam.Values()
    va.insert(1, gtsam.Pose3())
    va.insert(0, np.array([1.2, -0.5, 0.3]))
    assert np.isclose(plain.error(vp), arm.error(va), atol=1e-9)


def test_arm_ecef_and_nav_jacobians():
    model = gtsam.noiseModel.Isotropic.Sigma(1, SIGMA)
    lever = np.array([0.5, 0.1, -0.3])
    omega = np.array([0.2, -0.15, 0.4])

    arm_ecef = SingleDifferenceDopplerFactorArm(
        1, 0, -1500.0, -1400.0, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, lever, omega, model, 1.2e-9, 0.8e-9,
    )
    v = gtsam.Values()
    v.insert(1, gtsam.Pose3(gtsam.Rot3.Ypr(0.3, -0.2, 0.5), gtsam.Point3(1, 2, 3)))
    v.insert(0, np.array([5.0, -2.0, 0.5]))
    check_factor_jacobians(arm_ecef, v, atol=1e-5)

    ecef_T_nav = gtsam.Pose3(
        gtsam.Rot3.Ypr(0.4, -0.3, 0.7), gtsam.Point3(*RECEIVER_POS)
    )
    arm_nav = SingleDifferenceDopplerFactorArm(
        1, 0, -1500.0, -1400.0, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, lever, ecef_T_nav, omega, model, 1.2e-9, 0.8e-9,
    )
    check_factor_jacobians(arm_nav, v, atol=1e-5)


def test_graph_optimization():
    # Verify LM graph optimization works with upstream GTSAM factors.
    model = gtsam.noiseModel.Unit.Create(1)
    graph = gtsam.NonlinearFactorGraph()
    sats = [
        (SAT_POS_TARGET, SAT_VEL_TARGET, -1500.0, LAMBDA_L1),
        (SAT_POS_REF, SAT_VEL_REF, -1400.0, LAMBDA_L5),
        (np.array([20000000.0, 10000000.0, 14000000.0]), np.array([1500.0, -900.0, 1100.0]), -900.0, LAMBDA_L1),
        (np.array([-12000000.0, 18000000.0, 15000000.0]), np.array([-800.0, -1400.0, 1200.0]), -600.0, LAMBDA_L5),
    ]
    ref_p, ref_v, ref_d, ref_lam = sats[0]
    for tgt_p, tgt_v, tgt_d, tgt_lam in sats[1:]:
        graph.add(SingleDifferenceDopplerFactor(
            0, tgt_d, ref_d, tgt_lam, ref_lam,
            tgt_p, tgt_v, ref_p, ref_v, RECEIVER_POS, model, 0.0, 0.0,
        ))
    init = gtsam.Values()
    init.insert(0, np.zeros(3))
    result = gtsam.LevenbergMarquardtOptimizer(graph, init).optimize()
    assert graph.error(result) < graph.error(init)

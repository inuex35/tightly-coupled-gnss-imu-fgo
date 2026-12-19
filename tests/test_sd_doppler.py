"""Unit tests for upstream gtsam PR #3030 SingleDifferenceDopplerFactor / Arm."""

import gtsam
import numpy as np
from gtsam import SingleDifferenceDopplerFactor, SingleDifferenceDopplerFactorArm, gnss
InterSatRangeRate = gnss.InterSatRangeRate
LeverArm = gnss.LeverArm
ObservationInterSatRangeRate = gnss.ObservationInterSatRangeRate
RangeRate = gnss.RangeRate

from factor_check import check_factor_jacobians

SAT_POS_TARGET = np.array([15524471.18, -6304441.44, 20851474.88])
SAT_POS_REF = np.array([-5824269.46, -22935011.27, -12195522.22])
SAT_VEL_TARGET = np.array([-1200.0, 2400.0, 800.0])
SAT_VEL_REF = np.array([-1300.0, 2500.0, 900.0])
RECEIVER_POS = np.array([-3961900.0, 3349000.0, 3698215.0])
LAMBDA_L1 = 0.190293672798365
LAMBDA_L5 = 299792458.0 / 1176450000.0
SIGMA = 0.05


def _sd_obs(dop_t, dop_r, lam_t, lam_r, p_t, v_t, p_r, v_r, clk_t=0.0, clk_r=0.0, sigma=SIGMA):
    ref_rate = RangeRate(p_r, v_r, clk_r, RECEIVER_POS)
    tgt_rate = RangeRate(p_t, v_t, clk_t, RECEIVER_POS)
    return ObservationInterSatRangeRate(
        InterSatRangeRate(ref_rate, tgt_rate),
        (-lam_r * dop_r) - (-lam_t * dop_t),
        sigma,
    )


def test_error_at_rest():
    model = gtsam.noiseModel.Isotropic.Sigma(1, SIGMA)
    factor = SingleDifferenceDopplerFactor(
        0, -1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, 1.2e-9, 0.8e-9, model,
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
        RECEIVER_POS, clk_t, clk_r, gtsam.noiseModel.Isotropic.Sigma(1, SIGMA),
    )
    f_mix = SingleDifferenceDopplerFactor(
        0, dop_t, dop_r, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, clk_t, clk_r, gtsam.noiseModel.Isotropic.Sigma(1, SIGMA),
    )
    expected_delta = (LAMBDA_L5 - LAMBDA_L1) * dop_t
    assert np.isclose(f_mix.offset() - f_l1.offset(), expected_delta, atol=1e-9)


def test_sd_doppler_jacobians():
    model = gtsam.noiseModel.Isotropic.Sigma(1, SIGMA)
    factor = SingleDifferenceDopplerFactor(
        0, -1500.0, -1400.0, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, 1.2e-9, 0.8e-9, model,
    )
    values = gtsam.Values()
    values.insert(0, np.array([12.3, -4.5, 0.8]))
    check_factor_jacobians(factor, values, atol=1e-6)


def test_arm_reduces_without_rotation():
    model = gtsam.noiseModel.Isotropic.Sigma(1, SIGMA)
    plain = SingleDifferenceDopplerFactor(
        0, -1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, 1.2e-9, 0.8e-9, model,
    )
    arm = SingleDifferenceDopplerFactorArm(
        1, 0, -1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        RECEIVER_POS, LeverArm(np.array([0.5, 0.1, -0.3]), np.zeros(3)),
        1.2e-9, 0.8e-9, model,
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
        RECEIVER_POS, LeverArm(lever, omega), 1.2e-9, 0.8e-9, model,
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
        RECEIVER_POS, LeverArm(lever, omega, ecef_T_nav), 1.2e-9, 0.8e-9, model,
    )
    check_factor_jacobians(arm_nav, v, atol=1e-5)


def test_batched_arm_matches_scalar_with_cauchy():
    lever = np.array([0.5, 0.1, -0.3])
    omega = np.array([0.2, -0.15, 0.4])
    ecef_T_nav = gtsam.Pose3(
        gtsam.Rot3.Ypr(0.4, -0.3, 0.7), gtsam.Point3(*RECEIVER_POS)
    )
    cauchy = gtsam.noiseModel.mEstimator.Cauchy.Create(2.385)
    targets = [
        (SAT_POS_TARGET, SAT_VEL_TARGET, -1500.0, LAMBDA_L1, 0.03),
        (
            np.array([20000000.0, 10000000.0, 14000000.0]),
            np.array([1500.0, -900.0, 1100.0]),
            -900.0, LAMBDA_L5, 0.06,
        ),
    ]
    meas = [
        _sd_obs(d, -1400.0, lam, LAMBDA_L1, p, v, SAT_POS_REF, SAT_VEL_REF,
                sigma=float(np.hypot(s, 0.04)))
        for p, v, d, lam, s in targets
    ]
    arm = LeverArm(lever, omega, ecef_T_nav)
    batched = SingleDifferenceDopplerFactorArm(1, 0, arm, meas, cauchy)

    indiv = gtsam.NonlinearFactorGraph()
    for p, v, d, lam, s in targets:
        model = gtsam.noiseModel.Robust.Create(
            cauchy, gtsam.noiseModel.Isotropic.Sigma(1, float(np.hypot(s, 0.04)))
        )
        indiv.add(SingleDifferenceDopplerFactorArm(
            1, 0, d, -1400.0, lam, LAMBDA_L1,
            p, v, SAT_POS_REF, SAT_VEL_REF,
            RECEIVER_POS, arm, 0.0, 0.0, model,
        ))

    vals = gtsam.Values()
    vals.insert(1, gtsam.Pose3(gtsam.Rot3.Ypr(0.3, -0.2, 0.5), gtsam.Point3(1, 2, 3)))
    vals.insert(0, np.array([5.0, -2.0, 0.5]))
    assert np.isclose(batched.error(vals), indiv.error(vals), atol=1e-9)
    assert batched.unwhitenedError(vals).shape == (len(targets),)


def test_batch_graph_residuals_with_batched_sd_doppler():
    from gtsam.symbol_shorthand import V, X
    from gnss_fgo.batch_graph import residuals

    lever = np.array([0.5, 0.1, -0.3])
    omega = np.array([0.2, -0.15, 0.4])
    ecef_T_nav = gtsam.Pose3(
        gtsam.Rot3.Ypr(0.4, -0.3, 0.7), gtsam.Point3(*RECEIVER_POS)
    )
    meas = [
        _sd_obs(-1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
                SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF, sigma=0.05),
        _sd_obs(-900.0, -1400.0, LAMBDA_L5, LAMBDA_L1,
                np.array([20000000.0, 10000000.0, 14000000.0]),
                np.array([1500.0, -900.0, 1100.0]),
                SAT_POS_REF, SAT_VEL_REF, sigma=0.07),
    ]
    graph = gtsam.NonlinearFactorGraph()
    graph.add(SingleDifferenceDopplerFactorArm(
        X(0), V(0), LeverArm(lever, omega, ecef_T_nav), meas,
        gtsam.noiseModel.mEstimator.GemanMcClure.Create(4.5),
    ))
    vals = gtsam.Values()
    vals.insert(X(0), gtsam.Pose3(gtsam.Rot3.Ypr(0.3, -0.2, 0.5), gtsam.Point3(1, 2, 3)))
    vals.insert(V(0), np.array([5.0, -2.0, 0.5]))
    idx = {
        "pr": np.empty(0, dtype=np.int64),
        "cp": np.empty(0, dtype=np.int64),
        "dop": np.array([0], dtype=np.int64),
        "dop_k": np.array([0], dtype=np.int64),
    }
    pr_r, cp_r, dop_r = residuals(graph, vals, idx)
    assert pr_r.size == 0 and cp_r.size == 0
    assert dop_r.shape == (2,)
    assert np.all(np.isfinite(dop_r))

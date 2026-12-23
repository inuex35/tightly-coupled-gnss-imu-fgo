"""Unit tests for upstream GTSAM SingleDifferenceDopplerFactor / Arm."""

import gtsam
import numpy as np
from gtsam import SingleDifferenceDopplerFactor, SingleDifferenceDopplerFactorArm, gnss
InterSatRangeRate = gnss.InterSatRangeRate
LeverArm = gnss.LeverArm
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
    ref_rate = RangeRate(p_r, v_r, RECEIVER_POS, clk_r)
    tgt_rate = RangeRate(p_t, v_t, RECEIVER_POS, clk_t)
    return (
        InterSatRangeRate(ref_rate, tgt_rate),
        (-lam_r * dop_r) - (-lam_t * dop_t),
        sigma,
    )


def _make_sd(vel_key, dop_t, dop_r, lam_t, lam_r, p_t, v_t, p_r, v_r,
             clk_t=0.0, clk_r=0.0, sigma=SIGMA, robust=None):
    fac = SingleDifferenceDopplerFactor(vel_key, robust)
    fac.add(*_sd_obs(dop_t, dop_r, lam_t, lam_r, p_t, v_t, p_r, v_r, clk_t, clk_r, sigma))
    return fac


def _make_sd_arm(pose_key, vel_key, arm, dop_t, dop_r, lam_t, lam_r, p_t, v_t, p_r, v_r,
                 clk_t=0.0, clk_r=0.0, sigma=SIGMA, robust=None):
    fac = SingleDifferenceDopplerFactorArm(pose_key, vel_key, arm, robust)
    fac.add(*_sd_obs(dop_t, dop_r, lam_t, lam_r, p_t, v_t, p_r, v_r, clk_t, clk_r, sigma))
    return fac


def test_error_at_rest():
    factor = _make_sd(
        0, -1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        1.2e-9, 0.8e-9, SIGMA,
    )
    values = gtsam.Values()
    values.insert(0, np.zeros(3))
    r0 = float(factor.unwhitenedError(values)[0])
    assert np.isclose(factor.error(values), 0.5 * (r0 / SIGMA) ** 2, atol=1e-9)


def test_two_wavelength_offset_matches_formula():
    dop_t, dop_r = -1500.0, -1100.0
    clk_t, clk_r = 1.2e-9, 0.8e-9
    values = gtsam.Values()
    values.insert(0, np.zeros(3))
    f_l1 = _make_sd(
        0, dop_t, dop_r, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        clk_t, clk_r, SIGMA,
    )
    f_mix = _make_sd(
        0, dop_t, dop_r, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        clk_t, clk_r, SIGMA,
    )
    # unwhitenedError = predicted - (meas_ref - meas_tgt), with meas_tgt = -lam_t * dop_t
    expected_delta = -(LAMBDA_L5 - LAMBDA_L1) * dop_t
    assert np.isclose(
        float(f_mix.unwhitenedError(values)[0] - f_l1.unwhitenedError(values)[0]),
        expected_delta, atol=1e-9)


def test_sd_doppler_jacobians():
    factor = _make_sd(
        0, -1500.0, -1400.0, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        1.2e-9, 0.8e-9, SIGMA,
    )
    values = gtsam.Values()
    values.insert(0, np.array([12.3, -4.5, 0.8]))
    check_factor_jacobians(factor, values, atol=1e-6)


def test_arm_reduces_without_rotation():
    plain = _make_sd(
        0, -1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        1.2e-9, 0.8e-9, SIGMA,
    )
    arm = _make_sd_arm(
        1, 0, LeverArm(np.array([0.5, 0.1, -0.3]), np.zeros(3)),
        -1500.0, -1400.0, LAMBDA_L1, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        1.2e-9, 0.8e-9, SIGMA,
    )
    vp = gtsam.Values()
    vp.insert(0, np.array([1.2, -0.5, 0.3]))
    va = gtsam.Values()
    va.insert(1, gtsam.Pose3())
    va.insert(0, np.array([1.2, -0.5, 0.3]))
    assert np.isclose(plain.error(vp), arm.error(va), atol=1e-9)


def test_arm_ecef_and_nav_jacobians():
    lever = np.array([0.5, 0.1, -0.3])
    omega = np.array([0.2, -0.15, 0.4])
    arm_ecef = _make_sd_arm(
        1, 0, LeverArm(lever, omega),
        -1500.0, -1400.0, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        1.2e-9, 0.8e-9, SIGMA,
    )
    v = gtsam.Values()
    v.insert(1, gtsam.Pose3(gtsam.Rot3.Ypr(0.3, -0.2, 0.5), gtsam.Point3(1, 2, 3)))
    v.insert(0, np.array([5.0, -2.0, 0.5]))
    check_factor_jacobians(arm_ecef, v, atol=1e-5)

    ecef_T_nav = gtsam.Pose3(
        gtsam.Rot3.Ypr(0.4, -0.3, 0.7), gtsam.Point3(*RECEIVER_POS)
    )
    arm_nav = _make_sd_arm(
        1, 0, LeverArm(lever, omega, ecef_T_nav),
        -1500.0, -1400.0, LAMBDA_L5, LAMBDA_L1,
        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
        1.2e-9, 0.8e-9, SIGMA,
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
    batched = SingleDifferenceDopplerFactorArm(1, 0, arm, cauchy)
    for model, measured, sigma in meas:
        batched.add(model, measured, sigma)

    indiv = gtsam.NonlinearFactorGraph()
    for p, v, d, lam, s in targets:
        indiv.add(_make_sd_arm(
            1, 0, arm, d, -1400.0, lam, LAMBDA_L1,
            p, v, SAT_POS_REF, SAT_VEL_REF,
            0.0, 0.0, float(np.hypot(s, 0.04)), cauchy,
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
    fac = SingleDifferenceDopplerFactorArm(
        X(0), V(0), LeverArm(lever, omega, ecef_T_nav),
        gtsam.noiseModel.mEstimator.GemanMcClure.Create(4.5),
    )
    for model, measured, sigma in meas:
        fac.add(model, measured, sigma)
    graph.add(fac)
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


def test_shared_doppler_uses_strongest_reference_and_each_wavelength():
    from gnss_fgo.factors import DopplerObservation, fill_sd_doppler

    rows = [
        DopplerObservation(7, SAT_POS_TARGET, SAT_VEL_TARGET, -350., LAMBDA_L5, 35.),
        DopplerObservation(2, SAT_POS_REF, SAT_VEL_REF, 500., LAMBDA_L1, 45.),
    ]
    factor = SingleDifferenceDopplerFactor(0, None)
    assert fill_sd_doppler(factor, rows, RECEIVER_POS, SIGMA) == 2
    expected = _make_sd(0, -350., 500., LAMBDA_L5, LAMBDA_L1,
                        SAT_POS_TARGET, SAT_VEL_TARGET, SAT_POS_REF, SAT_VEL_REF,
                        sigma=SIGMA * np.sqrt(11.))
    values = gtsam.Values()
    values.insert(0, np.array([2., 3., 4.]))
    np.testing.assert_allclose(factor.error(values), expected.error(values), rtol=1e-12)

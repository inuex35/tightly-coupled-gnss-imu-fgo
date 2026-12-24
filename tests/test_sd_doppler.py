"""Unit tests for upstream GTSAM SingleDifferenceDopplerFactor / Arm."""

import gtsam
import numpy as np
from gtsam import ClockElimination, SingleDifferenceDopplerFactor, SingleDifferenceDopplerFactorArm, gnss
from gnss_fgo.factors import DopplerObservation, fill_sd_doppler
from factor_check import check_factor_jacobians

LeverArm = gnss.LeverArm

SAT_POS_TARGET = np.array([15524471.18, -6304441.44, 20851474.88])
SAT_POS_REF = np.array([-5824269.46, -22935011.27, -12195522.22])
SAT_VEL_TARGET = np.array([-1200.0, 2400.0, 800.0])
SAT_VEL_REF = np.array([-1300.0, 2500.0, 900.0])
RECEIVER_POS = np.array([-3961900.0, 3349000.0, 3698215.0])
LAMBDA_L1 = 0.190293672798365
LAMBDA_L5 = 299792458.0 / 1176450000.0
SIGMA = 0.05


LEVER = np.array([0.5, 0.1, -0.3])
OMEGA = np.array([0.2, -0.15, 0.4])
ECEF_T_NAV = gtsam.Pose3(gtsam.Rot3.Ypr(0.4, -0.3, 0.7), RECEIVER_POS)


ROWS = [
    DopplerObservation(7, SAT_POS_TARGET, SAT_VEL_TARGET, -350., LAMBDA_L5, 35.),
    DopplerObservation(2, SAT_POS_REF, SAT_VEL_REF, 500., LAMBDA_L1, 45.),
    DopplerObservation(3, np.array([2e7, 1e7, 1.4e7]), np.array([1500., -900., 1100.]),
                       -900., LAMBDA_L1, 42.),
]


def _factor(arm=None, rows=ROWS, mode=ClockElimination.Projection, robust=None):
    factor = (SingleDifferenceDopplerFactor(0, mode, robust) if arm is None else
              SingleDifferenceDopplerFactorArm(1, 0, arm, mode, robust))
    fill_sd_doppler(factor, rows, RECEIVER_POS, SIGMA)
    return factor


def _values(velocity, pose_key=1, vel_key=0):
    values = gtsam.Values()
    values.insert(pose_key, gtsam.Pose3(gtsam.Rot3.Ypr(0.3, -0.2, 0.5), gtsam.Point3(1, 2, 3)))
    values.insert(vel_key, np.array(velocity))
    return values


def test_projected_range_rates_use_each_wavelength_and_snr():
    values = _values([2., 3., 4.])
    expected = SingleDifferenceDopplerFactor(0, ClockElimination.DoubleDifference, None)
    expected.add(gnss.RangeRate(SAT_POS_REF, SAT_VEL_REF, RECEIVER_POS, 0.), -500 * LAMBDA_L1, SIGMA)
    expected.add(gnss.RangeRate(SAT_POS_TARGET, SAT_VEL_TARGET, RECEIVER_POS, 0.),
                 350 * LAMBDA_L5, SIGMA * np.sqrt(10))
    np.testing.assert_allclose(_factor(rows=ROWS[:2]).error(values), expected.error(values))


def test_common_drift_cancels():
    values = _values([2., 3., 4.])
    shifted = [row._replace(hz=row.hz + 50 / row.wavelength) for row in ROWS]
    np.testing.assert_allclose(_factor(rows=shifted).unwhitenedError(values),
                               _factor().unwhitenedError(values), atol=1e-10)


def test_sd_doppler_jacobians():
    check_factor_jacobians(_factor(), _values([12.3, -4.5, 0.8]), atol=1e-6)


def test_arm_reduces_without_rotation():
    values = _values([1.2, -0.5, 0.3])
    arm = LeverArm(LEVER, np.zeros(3))
    assert np.isclose(_factor().error(values), _factor(arm).error(values), atol=1e-9)


def test_arm_ecef_and_nav_jacobians():
    values = _values([5., -2., 0.5])
    for arm in (LeverArm(LEVER, OMEGA), LeverArm(LEVER, OMEGA, ECEF_T_NAV)):
        check_factor_jacobians(_factor(arm), values, atol=1e-5)


def test_projection_matches_correlated_differences_with_cauchy():
    values = _values([5., -2., 0.5])
    arm = LeverArm(LEVER, OMEGA, ECEF_T_NAV)
    robust = gtsam.noiseModel.mEstimator.Cauchy.Create(2.385)
    projected = _factor(arm, robust=robust)
    differenced = _factor(arm, mode=ClockElimination.DoubleDifference, robust=robust)
    np.testing.assert_allclose(projected.error(values), differenced.error(values))


def test_batch_graph_residuals_with_batched_sd_doppler():
    from gtsam.symbol_shorthand import V, X
    from gnss_fgo.batch_graph import residuals

    graph = gtsam.NonlinearFactorGraph()
    fac = SingleDifferenceDopplerFactorArm(
        X(0), V(0), LeverArm(LEVER, OMEGA, ECEF_T_NAV),
        ClockElimination.Projection, gtsam.noiseModel.mEstimator.GemanMcClure.Create(4.5))
    fill_sd_doppler(fac, ROWS, RECEIVER_POS, SIGMA)
    graph.add(fac)
    vals = _values([5., -2., 0.5], X(0), V(0))
    pr, cp, dop = residuals(graph, vals, {"pr": [], "cp": [], "dop": [0]})
    assert pr.size == cp.size == 0
    assert dop.shape == (len(ROWS),)
    np.testing.assert_allclose(dop, fac.unwhitenedError(vals))

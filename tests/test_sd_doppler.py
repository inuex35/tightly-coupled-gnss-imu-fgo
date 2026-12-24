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


LEVER = np.array([0.5, 0.1, -0.3])
OMEGA = np.array([0.2, -0.15, 0.4])
ECEF_T_NAV = gtsam.Pose3(gtsam.Rot3.Ypr(0.4, -0.3, 0.7), RECEIVER_POS)


def _obs(lam=LAMBDA_L1, dop=-1500., ref_dop=-1400., sigma=SIGMA,
         pos=SAT_POS_TARGET, vel=SAT_VEL_TARGET, clocks=(1.2e-9, 0.8e-9)):
    ref = RangeRate(SAT_POS_REF, SAT_VEL_REF, RECEIVER_POS, clocks[1])
    target = RangeRate(pos, vel, RECEIVER_POS, clocks[0])
    return InterSatRangeRate(ref, target), lam * dop - LAMBDA_L1 * ref_dop, sigma


def _factor(obs, arm=None):
    factor = (SingleDifferenceDopplerFactor(0, None) if arm is None else
              SingleDifferenceDopplerFactorArm(1, 0, arm, None))
    factor.add(*obs)
    return factor


def _values(velocity, pose_key=1, vel_key=0):
    values = gtsam.Values()
    values.insert(pose_key, gtsam.Pose3(gtsam.Rot3.Ypr(0.3, -0.2, 0.5), gtsam.Point3(1, 2, 3)))
    values.insert(vel_key, np.array(velocity))
    return values


def test_error_at_rest():
    factor = _factor(_obs())
    values = _values(np.zeros(3))
    r0 = factor.unwhitenedError(values)[0]
    assert np.isclose(factor.error(values), 0.5 * (r0 / SIGMA) ** 2, atol=1e-9)


def test_two_wavelength_offset_matches_formula():
    values = _values(np.zeros(3))
    dop = -1500.
    l1, mixed = [_factor(_obs(lam, dop, -1100.)).unwhitenedError(values)[0]
                 for lam in (LAMBDA_L1, LAMBDA_L5)]
    assert np.isclose(mixed - l1, -(LAMBDA_L5 - LAMBDA_L1) * dop, atol=1e-9)


def test_sd_doppler_jacobians():
    check_factor_jacobians(_factor(_obs(LAMBDA_L5)), _values([12.3, -4.5, 0.8]), atol=1e-6)


def test_arm_reduces_without_rotation():
    values = _values([1.2, -0.5, 0.3])
    arm = LeverArm(LEVER, np.zeros(3))
    assert np.isclose(_factor(_obs()).error(values), _factor(_obs(), arm).error(values), atol=1e-9)


def test_arm_ecef_and_nav_jacobians():
    values = _values([5., -2., 0.5])
    for arm in (LeverArm(LEVER, OMEGA), LeverArm(LEVER, OMEGA, ECEF_T_NAV)):
        check_factor_jacobians(_factor(_obs(LAMBDA_L5), arm), values, atol=1e-5)


def _observations():
    return [
        _obs(clocks=(0., 0.)),
        _obs(LAMBDA_L5, -900., sigma=np.hypot(0.06, 0.04), clocks=(0., 0.),
             pos=np.array([2e7, 1e7, 1.4e7]), vel=np.array([1500., -900., 1100.])),
    ]


def test_batched_arm_matches_scalar_with_cauchy():
    arm = LeverArm(LEVER, OMEGA, ECEF_T_NAV)
    cauchy = gtsam.noiseModel.mEstimator.Cauchy.Create(2.385)
    batched = SingleDifferenceDopplerFactorArm(1, 0, arm, cauchy)
    indiv = gtsam.NonlinearFactorGraph()
    for obs in _observations():
        batched.add(*obs)
        single = SingleDifferenceDopplerFactorArm(1, 0, arm, cauchy)
        single.add(*obs)
        indiv.add(single)
    vals = _values([5., -2., 0.5])
    assert np.isclose(batched.error(vals), indiv.error(vals), atol=1e-9)
    assert batched.unwhitenedError(vals).shape == (2,)


def test_batch_graph_residuals_with_batched_sd_doppler():
    from gtsam.symbol_shorthand import V, X
    from gnss_fgo.batch_graph import residuals

    graph = gtsam.NonlinearFactorGraph()
    fac = SingleDifferenceDopplerFactorArm(
        X(0), V(0), LeverArm(LEVER, OMEGA, ECEF_T_NAV),
        gtsam.noiseModel.mEstimator.GemanMcClure.Create(4.5))
    for obs in _observations():
        fac.add(*obs)
    graph.add(fac)
    vals = _values([5., -2., 0.5], X(0), V(0))
    pr, cp, dop = residuals(graph, vals, {"pr": [], "cp": [], "dop": [0], "dop_k": [0]})
    assert pr.size == cp.size == 0
    assert dop.shape == (2,)
    np.testing.assert_allclose(dop, fac.unwhitenedError(vals))


def test_shared_doppler_uses_strongest_reference_and_each_wavelength():
    from gnss_fgo.factors import DopplerObservation, fill_sd_doppler

    rows = [
        DopplerObservation(7, SAT_POS_TARGET, SAT_VEL_TARGET, -350., LAMBDA_L5, 35.),
        DopplerObservation(2, SAT_POS_REF, SAT_VEL_REF, 500., LAMBDA_L1, 45.),
    ]
    factor = SingleDifferenceDopplerFactor(0, None)
    assert fill_sd_doppler(factor, rows, RECEIVER_POS, SIGMA) == 2
    expected = _factor(_obs(LAMBDA_L5, -350., 500., SIGMA * np.sqrt(11.), clocks=(0., 0.)))
    values = gtsam.Values()
    values.insert(0, np.array([2., 3., 4.]))
    np.testing.assert_allclose(factor.error(values), expected.error(values), rtol=1e-12)

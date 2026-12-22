"""Verify DD-free ReceiverDifference* factors (GTSAM PR #3034 + FDMA IFB)."""

import gtsam
from gtsam import ClockElimination, Point3, Pose3, Rot3, gnss, symbol
DifferencedCarrierPhase = gnss.DifferencedCarrierPhase
DifferencedPseudorange = gnss.DifferencedPseudorange
LeverArm = gnss.LeverArm
C_LIGHT = 299792458.0
import numpy as np
import pytest

from gnss_fgo._extra_factors import (
    DoubleDifferenceCarrierPhaseIfbFactor,
    DoubleDifferenceCarrierPhaseIfbFactorArm,
    DoubleDifferencePseudorangeIfbFactor,
    DoubleDifferencePseudorangeIfbFactorArm,
    IfbRowCp,
    IfbRowPr,
    ReceiverDifferenceCarrierPhaseIfbFactor,
    ReceiverDifferenceCarrierPhaseIfbFactorArm,
    ReceiverDifferencePseudorangeIfbFactor,
    ReceiverDifferencePseudorangeIfbFactorArm,
)


def _setup_scene():
    base = Point3(0.0, 0.0, 0.0)
    sats = [
        Point3(2.0e7, 0.0, 1.5e7),
        Point3(-1.5e7, 1.2e7, 1.6e7),
        Point3(0.5e7, -1.8e7, 1.4e7),
        Point3(1.1e7, 1.4e7, 1.3e7),
        Point3(-0.8e7, -0.9e7, 1.9e7),
        Point3(-1.2e7, 0.4e7, 1.2e7),
    ]
    pose = Pose3(Rot3.RzRyRx(0.05, -0.03, 0.2), Point3(12.3, -4.5, 2.1))
    arm_pt = Point3(0.4, -0.2, 1.1)
    arm = LeverArm(arm_pt, Pose3())
    ant = pose.transformFrom(arm_pt)
    return base, sats, pose, arm, ant


def _get_val(values, key, is_pose, x_key):
    if key == x_key:
        return values.atPose3(key) if is_pose else values.atPoint3(key)
    return values.atDouble(key)


def _fd_jacobian(factor, values, key, is_pose, x_key, eps=1e-6):
    err0 = factor.unwhitenedError(values)
    val = _get_val(values, key, is_pose, x_key)
    dim = 6 if key == x_key and is_pose else (3 if key == x_key else 1)
    J = np.zeros((err0.shape[0], dim))
    for j in range(dim):
        d = np.zeros(dim)
        d[j] = eps
        vp, vm = gtsam.Values(values), gtsam.Values(values)
        if key == x_key and is_pose:
            vp.update(key, val.retract(d))
            vm.update(key, val.retract(-d))
        elif key == x_key:
            vp.update(key, Point3(*(val + d)))
            vm.update(key, Point3(*(val - d)))
        else:
            vp.update(key, float(val + eps))
            vm.update(key, float(val - eps))
        J[:, j] = (factor.unwhitenedError(vp) - factor.unwhitenedError(vm)) / (2.0 * eps)
    return J


@pytest.mark.parametrize("use_arm", [False, True])
def test_rd_ifb_jacobians(use_arm):
    base, sats, pose, arm, ant = _setup_scene()
    X, C, B = symbol("X", 0), symbol("C", 0), symbol("B", 0)
    N = [symbol("N", i) for i in range(4)]
    values = gtsam.Values()
    values.insert(X, pose if use_arm else ant)
    values.insert(C, 1.2e-7)
    values.insert(B, 0.35)
    for i in range(4):
        values.insert(N[i], 3.0 * i - 2.0)

    if use_arm:
        pf = ReceiverDifferencePseudorangeIfbFactorArm(X, C, B, arm)
        cf = ReceiverDifferenceCarrierPhaseIfbFactorArm(X, C, B, arm)
    else:
        pf = ReceiverDifferencePseudorangeIfbFactor(X, C, B)
        cf = ReceiverDifferenceCarrierPhaseIfbFactor(X, C, B)

    for i in range(4):
        dch = float(i - 2)
        lam = 0.187 + 0.0005 * i
        dr = float(np.linalg.norm(sats[i] - ant) - np.linalg.norm(sats[i] - base))
        pr_m = dr + C_LIGHT * 1.0e-7 + 0.3 * dch
        cp_m = dr + lam * values.atDouble(N[i]) + C_LIGHT * 1.0e-7 + 0.3 * dch
        pf.add(IfbRowPr(base, sats[i], sats[i], pr_m, dch, 1.2 + 0.2 * i))
        cf.add(N[i], IfbRowCp(lam, base, sats[i], sats[i], cp_m, dch, 0.015 + 0.002 * i))

    for factor in (pf, cf):
        lin = factor.linearize(values)
        err0 = factor.unwhitenedError(values)
        # Reconstruct unwhitened analytic Jacobians from factor.linearize
        sigmas = np.array([1.2 + 0.2 * i for i in range(4)]) if factor is pf else np.array([0.015 + 0.002 * i for i in range(4)])
        keys = list(factor.keys())
        A, _ = lin.jacobian()
        col = 0
        for k in keys:
            w = 6 if k == X and use_arm else (3 if k == X else 1)
            J_ana = A[:, col:col + w] * sigmas[:, None]
            eps = 1e-9 if k == C else (1e-3 if k == X else 1e-5)
            J_fd = _fd_jacobian(factor, values, k, use_arm, X, eps=eps)
            np.testing.assert_allclose(J_ana, J_fd, rtol=1e-5, atol=1e-5)
            col += w
        assert np.all(np.isfinite(err0))


@pytest.mark.skipif(
    not hasattr(gtsam, "ReceiverDifferencePseudorangeFactor"),
    reason="Requires GTSAM PR #3034 ReceiverDifference* factors",
)
@pytest.mark.parametrize("use_arm", [False, True])
def test_dd_free_optimization_matches_dd(use_arm):
    """Joint GPS + GLONASS FDMA optimization using only ReceiverDifference* matches DD."""
    base, sats, true_pose, arm, true_ant = _setup_scene()
    true_clk = 2.5e-7  # seconds
    true_ifb = 0.42  # meters per channel
    true_cifb = -1.15
    X, C, B_c, B_g = symbol("X", 0), symbol("C", 0), symbol("c", 0), symbol("g", 0)
    N = [symbol("N", i) for i in range(len(sats))]
    true_amb = [10.0, -5.0, 22.0, 3.0, -14.0, 7.0]
    dchs = [0.0, 0.0, 0.0, -3.0, 1.0, 4.0]
    lams = [0.19029, 0.19029, 0.19029, 0.1870, 0.1875, 0.1880]
    sig_pr, sig_cp = 1.5, 0.01

    g_dd, g_rd = gtsam.NonlinearFactorGraph(), gtsam.NonlinearFactorGraph()
    init = gtsam.Values()
    guess_pose = Pose3(Rot3.RzRyRx(0.0, 0.0, 0.0), Point3(0.0, 0.0, 0.0))
    init.insert(X, guess_pose if use_arm else Point3(0.0, 0.0, 0.0))
    init.insert(B_c, 0.0)
    init.insert(B_g, 0.0)
    for i, a in enumerate(true_amb):
        init.insert(N[i], a + 0.3)

    init_rd = gtsam.Values(init)
    init_rd.insert(C, 0.0)

    # Weak attitude prior when using Pose3/Arm (single static epoch).
    if use_arm:
        rot_prior = gtsam.PriorFactorPose3(
            X, true_pose, gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-3, 1e-3, 1e-3, 100.0, 100.0, 100.0]))
        )
        g_dd.add(rot_prior)
        g_rd.add(rot_prior)
    for i, a in enumerate(true_amb):
        prior_n = gtsam.PriorFactorDouble(N[i], a, gtsam.noiseModel.Isotropic.Sigma(1, 0.5))
        g_dd.add(prior_n)
        g_rd.add(prior_n)

    # GPS group (sat 0, 1): GTSAM PR #3034 ReceiverDifference* vs DoubleDifference*
    if use_arm:
        dd_pr = gtsam.DoubleDifferencePseudorangeFactorArm(X, arm, ClockElimination.DoubleDifference)
        rd_pr = gtsam.ReceiverDifferencePseudorangeFactorArm(X, C, arm)
        dd_cp = gtsam.DoubleDifferenceCarrierPhaseFactorArm(X, arm, ClockElimination.DoubleDifference)
        rd_cp = gtsam.ReceiverDifferenceCarrierPhaseFactorArm(X, C, arm)
        dd_gpr = DoubleDifferencePseudorangeIfbFactorArm(X, B_c, arm, ClockElimination.DoubleDifference)
        rd_gpr = ReceiverDifferencePseudorangeIfbFactorArm(X, C, B_c, arm)
        dd_gcp = DoubleDifferenceCarrierPhaseIfbFactorArm(X, B_g, arm, ClockElimination.DoubleDifference)
        rd_gcp = ReceiverDifferenceCarrierPhaseIfbFactorArm(X, C, B_g, arm)
    else:
        dd_pr = gtsam.DoubleDifferencePseudorangeFactor(X, ClockElimination.DoubleDifference)
        rd_pr = gtsam.ReceiverDifferencePseudorangeFactor(X, C)
        dd_cp = gtsam.DoubleDifferenceCarrierPhaseFactor(X, ClockElimination.DoubleDifference)
        rd_cp = gtsam.ReceiverDifferenceCarrierPhaseFactor(X, C)
        dd_gpr = DoubleDifferencePseudorangeIfbFactor(X, B_c, ClockElimination.DoubleDifference)
        rd_gpr = ReceiverDifferencePseudorangeIfbFactor(X, C, B_c)
        dd_gcp = DoubleDifferenceCarrierPhaseIfbFactor(X, B_g, ClockElimination.DoubleDifference)
        rd_gcp = ReceiverDifferenceCarrierPhaseIfbFactor(X, C, B_g)

    for i in (0, 1, 2):
        mpr = DifferencedPseudorange(base, sats[i], sats[i])
        mcp = DifferencedCarrierPhase(lams[i], base, sats[i], sats[i])
        dr = float(np.linalg.norm(sats[i] - true_ant) - np.linalg.norm(sats[i] - base))
        zpr = dr + C_LIGHT * true_clk
        zcp = dr + lams[i] * true_amb[i] + C_LIGHT * true_clk
        dd_pr.add(mpr, zpr, sig_pr)
        rd_pr.add(mpr, zpr, sig_pr)
        dd_cp.add(N[i], mcp, zcp, sig_cp)
        rd_cp.add(N[i], mcp, zcp, sig_cp)

    for i in (3, 4, 5):
        dr = float(np.linalg.norm(sats[i] - true_ant) - np.linalg.norm(sats[i] - base))
        zpr = dr + C_LIGHT * true_clk + dchs[i] * true_cifb
        zcp = dr + lams[i] * true_amb[i] + C_LIGHT * true_clk + dchs[i] * true_ifb
        rpr = IfbRowPr(base, sats[i], sats[i], zpr, dchs[i], sig_pr)
        rcp = IfbRowCp(lams[i], base, sats[i], sats[i], zcp, dchs[i], sig_cp)
        dd_gpr.add(rpr)
        rd_gpr.add(rpr)
        dd_gcp.add(N[i], rcp)
        rd_gcp.add(N[i], rcp)

    for f in (dd_pr, dd_cp, dd_gpr, dd_gcp):
        g_dd.add(f)
    for f in (rd_pr, rd_cp, rd_gpr, rd_gcp):
        g_rd.add(f)

    params = gtsam.LevenbergMarquardtParams()
    params.setRelativeErrorTol(1e-12)
    params.setAbsoluteErrorTol(1e-12)
    params.setErrorTol(1e-12)
    params.setMaxIterations(50)
    res_dd = gtsam.LevenbergMarquardtOptimizer(g_dd, init, params).optimize()
    res_rd = gtsam.LevenbergMarquardtOptimizer(g_rd, init_rd, params).optimize()

    if use_arm:
        np.testing.assert_allclose(res_rd.atPose3(X).translation(), res_dd.atPose3(X).translation(), atol=1e-3)
        np.testing.assert_allclose(res_rd.atPose3(X).translation(), true_pose.translation(), atol=1e-3)
    else:
        np.testing.assert_allclose(res_rd.atPoint3(X), res_dd.atPoint3(X), atol=1e-3)
        np.testing.assert_allclose(res_rd.atPoint3(X), true_ant, atol=1e-3)

    np.testing.assert_allclose(res_rd.atDouble(C), true_clk, atol=1e-10)
    np.testing.assert_allclose(res_rd.atDouble(B_c), res_dd.atDouble(B_c), atol=1e-3)
    np.testing.assert_allclose(res_rd.atDouble(B_g), res_dd.atDouble(B_g), atol=1e-3)
    np.testing.assert_allclose(res_rd.atDouble(B_c), true_cifb, atol=1e-3)
    np.testing.assert_allclose(res_rd.atDouble(B_g), true_ifb, atol=1e-3)

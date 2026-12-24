"""Tests for ManifoldAmbiguityConditioner (batch & iSAM2 tangent-space consistency)."""
import gtsam
import numpy as np

from gnss_fgo.manifold_ar import ManifoldAmbiguityConditioner


def _build_pose3_ddcp_problem():
    pose_true = gtsam.Pose3(
        gtsam.Rot3.Ypr(0.8, -0.15, 0.25), gtsam.Point3(12.0, -5.0, 3.0))
    pose_prior = pose_true.retract(
        np.array([0.002, -0.002, 0.003, 0.04, -0.03, 0.02]))
    kx = gtsam.symbol("x", 0)
    k0, k1 = gtsam.symbol("n", 0), gtsam.symbol("n", 1)

    edges = [gtsam.AmbiguityEdge(0, 0, 0, k0), gtsam.AmbiguityEdge(0, 0, 0, k1)]
    amb_graph = gtsam.AmbiguityGraph(edges)

    fg = amb_graph.cutSpaceFactors(1.0)
    fg.addPriorPose3(kx, pose_prior, gtsam.noiseModel.Isotropic.Sigma(6, 0.05))
    dd = gtsam.DoubleDifferenceCarrierPhaseFactorArm(
        kx, gtsam.gnss.LeverArm(gtsam.Point3(0.0, 0.0, 0.0)))
    sig_sd = 0.005 / np.sqrt(2.0)
    origin = gtsam.Point3(0.0, 0.0, 0.0)
    dd.add(k0, gtsam.gnss.DifferencedCarrierPhase(
        0.19, origin, gtsam.Point3(0.0, 0.0, 2.0e7), gtsam.Point3(0.0, 0.0, 2.0e7)),
        0.19 * 100.0, sig_sd)
    dd.add(k1, gtsam.gnss.DifferencedCarrierPhase(
        0.19, origin, gtsam.Point3(1.5e7, 0.0, 1.5e7), gtsam.Point3(1.5e7, 0.0, 1.5e7)),
        0.19 * 103.0, sig_sd)
    fg.add(dd)
    init = gtsam.Values()
    init.insert(kx, pose_prior)
    init.insert(k0, 0.0)
    init.insert(k1, 3.05)
    float_est = gtsam.GaussNewtonOptimizer(fg, init).optimize()
    return fg, float_est, amb_graph, kx, pose_true


def test_batch_pose3_map_par_hybrid():
    fg, float_est, amb_graph, kx, pose_true = _build_pose3_ddcp_problem()
    cond = ManifoldAmbiguityConditioner(amb_graph, fg, float_est, [kx])

    res_map = cond.resolve()
    assert np.allclose(res_map.integerCycles, np.rint(res_map.integerCycles))
    pos_map = np.asarray(cond.retract(res_map.targetState).atPose3(kx).translation(), dtype=float)
    pos_true = np.asarray(pose_true.translation(), dtype=float)
    assert np.linalg.norm(pos_map - pos_true) < 0.05

    params = gtsam.GnssPartialAmbiguityParams(
        0.0, 0.0, 1, gtsam.LatticeReduction.MLAMBDA)
    res_par = cond.resolve_partial(params)
    assert res_par.fixed
    pos_par = np.asarray(cond.retract(res_par.targetState).atPose3(kx).translation(), dtype=float)
    assert np.linalg.norm(pos_par - pos_map) < 1e-9

    res_hyb = cond.resolve_hybrid(5)
    # Independently check the mixture mean against the integer candidates.
    weights = np.exp(-0.5 * (res_hyb.squaredDistances - min(res_hyb.squaredDistances)))
    weights /= weights.sum()
    keys = [edge.key for edge in amb_graph.edges()]
    joint = gtsam.Marginals(fg, float_est).jointMarginalCovariance([kx, *keys])
    cov = joint.fullMatrix()
    C = amb_graph.cycleBasis()
    gain = cov[:6, 6:] @ C.T @ np.linalg.inv(C @ cov[6:, 6:] @ C.T)
    cycles = C @ [float_est.atDouble(k) for k in keys]
    expected = gain @ (weights @ res_hyb.integerCandidates - cycles)
    np.testing.assert_allclose(res_hyb.bieState(), expected, atol=1e-10)
    pos_hyb = np.asarray(cond.retract(res_hyb.bieState()).atPose3(kx).translation(), dtype=float)
    assert np.linalg.norm(pos_hyb - pos_true) < 0.05


def test_batch_mixed_pose3_and_vector3():
    fg, float_est, amb_graph, kx, _ = _build_pose3_ddcp_problem()
    kv = gtsam.symbol("v", 0)
    vel_true = np.array([1.5, -0.5, 0.2])
    fg.addPriorVector(kv, vel_true, gtsam.noiseModel.Isotropic.Sigma(3, 0.1))
    float_est.insert(kv, vel_true)
    mixed_float = gtsam.GaussNewtonOptimizer(fg, float_est).optimize()

    cond = ManifoldAmbiguityConditioner(amb_graph, fg, mixed_float, [kx, kv])
    res_map = cond.resolve()
    assert np.allclose(cond.retract(res_map.targetState).atVector(kv), vel_true, atol=1e-6)

    res_hyb = cond.resolve_hybrid(5)
    assert np.allclose(cond.retract(res_hyb.bieState()).atVector(kv), vel_true, atol=1e-6)


def test_isam2_large_unrelinearized_delta_uses_linearization_tangent_space():
    """Verify MAP/PAR/Hybrid retract once from linearization point with delta + delta_cond.

    Reproduces the curved-manifold tangent-space mismatch (Rot3 / Pose3 with a
    large un-relinearized yaw delta = 0.6 rad and a roll conditional update)
    and verifies that all three paths agree with the single retraction from
    ``isam.getLinearizationPoint()``.
    """
    kx = gtsam.symbol("x", 0)
    k0, k1 = gtsam.symbol("n", 0), gtsam.symbol("n", 1)
    edges = [gtsam.AmbiguityEdge(0, 0, 0, k0), gtsam.AmbiguityEdge(0, 0, 0, k1)]
    amb_graph = gtsam.AmbiguityGraph(edges)

    # Strong lever arm along +z with satellite LOS along +y couples roll (wx)
    # directly to the DD carrier-phase cycle (n1 - n0).
    fg = amb_graph.cutSpaceFactors(1.0)
    pose_target = gtsam.Pose3(gtsam.Rot3.Rz(0.6), gtsam.Point3(0.0, 0.0, 0.0))
    fg.addPriorPose3(
        kx, pose_target,
        gtsam.noiseModel.Diagonal.Sigmas(np.array([0.5, 0.01, 0.01, 1e-4, 1e-4, 1e-4])))
    dd = gtsam.DoubleDifferenceCarrierPhaseFactorArm(
        kx, gtsam.gnss.LeverArm(gtsam.Point3(0.0, 0.0, 0.3)))
    sig_sd = 0.002 / np.sqrt(2.0)
    origin = gtsam.Point3(0.0, 0.0, 0.0)
    dd.add(k0, gtsam.gnss.DifferencedCarrierPhase(
        0.19, origin, gtsam.Point3(0.0, 0.0, 2.0e7), gtsam.Point3(0.0, 0.0, 2.0e7)),
        0.0, sig_sd)
    dd.add(k1, gtsam.gnss.DifferencedCarrierPhase(
        0.19, origin, gtsam.Point3(0.0, 2.0e7, 0.0), gtsam.Point3(0.0, 2.0e7, 0.0)),
        0.19 * 1.0, sig_sd)
    fg.add(dd)
    fg.addPriorDouble(k1, 0.6, gtsam.noiseModel.Isotropic.Sigma(1, 0.5))

    init = gtsam.Values()
    init.insert(kx, gtsam.Pose3())  # linearization point at identity
    init.insert(k0, 0.0)
    init.insert(k1, 0.6)

    isam_params = gtsam.ISAM2Params()
    isam_params.relinearizeSkip = 100
    isam_params.setFactorization("QR")
    isam = gtsam.ISAM2(isam_params)
    isam.update(fg, init)

    lin = isam.getLinearizationPoint()
    delta = isam.getDelta()
    est = isam.calculateEstimate()
    # Confirm we have a large un-relinearized yaw delta (~0.6 rad).
    assert abs(delta.at(kx)[2] - 0.6) < 0.05

    cond = ManifoldAmbiguityConditioner(amb_graph, isam, est, [kx])
    res_map = cond.resolve()
    params = gtsam.GnssPartialAmbiguityParams(
        0.0, 0.0, 1, gtsam.LatticeReduction.MLAMBDA)
    res_par = cond.resolve_partial(params)
    res_hyb = cond.resolve_hybrid(5)

    assert res_par.fixed
    # Significant roll correction in tangent space.
    assert abs(res_map.targetState[0]) > 0.03

    # Expected: single retraction from linearization point by (delta + delta_cond).
    expected_pose = lin.atPose3(kx).retract(delta.at(kx) + res_map.targetState)
    naive_pose = est.atPose3(kx).retract(res_map.targetState)

    def _rot_err_deg(p1: gtsam.Pose3, p2: gtsam.Pose3) -> float:
        return float(np.degrees(np.linalg.norm(
            gtsam.Rot3.Logmap(p1.rotation().between(p2.rotation())))))

    assert _rot_err_deg(cond.retract(res_map.targetState).atPose3(kx), expected_pose) < 1e-10
    assert _rot_err_deg(cond.retract(res_par.targetState).atPose3(kx), expected_pose) < 1e-10

    expected_bie = lin.atPose3(kx).retract(delta.at(kx) + res_hyb.bieState())
    assert _rot_err_deg(cond.retract(res_hyb.bieState()).atPose3(kx), expected_bie) < 1e-10

    # Confirm the naive double-retraction actually exhibits a measurable error (> 0.5 deg).
    assert _rot_err_deg(naive_pose, expected_pose) > 0.5

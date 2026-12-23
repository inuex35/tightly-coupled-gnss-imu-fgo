"""GLONASS support: FDMA DDPR, 2-wavelength DDCP + linear IFB, per-satellite SD Doppler."""
import types

import gtsam
import numpy as np
from cssrlib.gnss import prn2sat, rSigRnx, uGNSS, uTYP

from factor_check import check_factor_jacobians
from gnss_fgo import batch_preparation as bp, factors
from gnss_fgo.slip import SatStateMap

DifferencedCarrierPhase = gtsam.gnss.DifferencedCarrierPhase
DifferencedPseudorange = gtsam.gnss.DifferencedPseudorange
LinearBias = gtsam.gnss.LinearBias

BASE = np.array([-3961905.0, 3348994.0, 3698212.0])
SAT_REF_R = np.array([-15200000.0, 12000000.0, 18300000.0])
SAT_TGT_R = np.array([4200000.0, 21000000.0, 15500000.0])
SAT_REF_B = np.array([-15199970.0, 12000030.0, 18300030.0])
SAT_TGT_B = np.array([4199975.0, 20999975.0, 15499975.0])
LAM_REF = 299792458.0 / (1602.0e6 + 1 * 0.5625e6)
LAM_TGT = 299792458.0 / (1602.0e6 - 4 * 0.5625e6)


def test_glonass_ddpr_ddcp_ifb_and_doppler():
    sats = np.array([prn2sat(uGNSS.GLO, p) for p in (5, 6, 7)], dtype=np.int32)
    glo_ch = {int(sats[0]): 1, int(sats[1]): -4, int(sats[2]): 1}
    sig = [rSigRnx('RL1C')]
    n = len(sats)
    tc = types.SimpleNamespace(
        nav=types.SimpleNamespace(nf=1, glo_ch=glo_ch, el=np.full(250, 0.8)),
        cfg=types.SimpleNamespace(err_a=0.001, err_eratio_pr=100.0, amb_rw_sigma=0.001, dop_sigma0=0.03),
        _epoch_dt=0.2, _sat_states=SatStateMap(),
        base_pt=gtsam.Point3(0.0, 0.0, 0.0), ecef_T_nav=gtsam.Pose3(),
        N=lambda s, f, gen=0: gtsam.symbol('N', ((int(s) << 12) | (int(f) << 8) | int(gen))),
        _noise1=lambda s: gtsam.noiseModel.Isotropic.Sigma(1, s),
    )
    obs = types.SimpleNamespace(
        sat=sats, P=np.full((n, 1), 2e7), L=np.full((n, 1), 1e8),
        D=np.full((n, 1), 1200.0), S=np.full((n, 1), 45.0), sig={uGNSS.GLO: {uTYP.L: sig}},
    )
    obsb = types.SimpleNamespace(P=np.full((n, 1), 2e7), L=np.full((n, 1), 1e8), S=np.full((n, 1), 45.0))
    obs_sd = types.SimpleNamespace(P=np.ones((n, 1)), L=np.ones((n, 1)), sig={uGNSS.GLO: {uTYP.L: sig}})
    rs, vs = np.tile([2e7, 0.0, 0.0], (n, 1)), np.tile([0.0, 3e3, 0.0], (n, 1))
    iu, ir_map = list(range(n)), {int(s): i for i, s in enumerate(sats)}

    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    n_dd, vis, _ = factors.build_dd_factors(
        tc, graph, values, obs, obsb, obs_sd,
        rs, rs, sats, np.array([1.0, 0.7, 0.5]), iu, ir_map,
        gtsam.symbol('x', 0), gtsam.Point3(0.0, 0.0, 0.0))
    assert n_dd == 4
    assert vis == {(int(s), 0) for s in sats}
    assert values.exists(gtsam.symbol('g', 0))
    assert values.exists(gtsam.symbol('c', 0))

    # Missing phase on the highest satellite must not suppress the other pair.
    obs_sd.L[0, 0] = 0.
    n_dd, vis, _ = factors.build_dd_factors(
        tc, gtsam.NonlinearFactorGraph(), gtsam.Values(), obs, obsb, obs_sd,
        rs, rs, sats, np.array([1.0, 0.7, 0.5]), iu, ir_map,
        gtsam.symbol('x', 1), np.zeros(3))
    assert n_dd == 3
    assert vis == {(int(s), 0) for s in sats[1:]}

    seq_dop = factors._doppler_rows(tc, obs, obs_sd, rs, vs, sats, np.ones(n), iu)
    batch_dop = []
    bp._doppler_rows(batch_dop, 0, obs, rs, vs, np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.0, glo_ch=glo_ch)
    assert len(seq_dop) == len(batch_dop) == 3
    assert seq_dop[0][4] != seq_dop[1][4] and batch_dop[0][bp.D_LAM] != batch_dop[1][bp.D_LAM]


def test_glonass_ddcp_factor_jacobians():
    base_pt = gtsam.Point3(*BASE)
    lever = gtsam.Point3(0.31, 0.0, 0.55)
    ecef_T_nav = gtsam.Pose3(gtsam.Rot3.Ypr(0.3, -0.2, 0.5), base_pt)
    arm_ecef = gtsam.gnss.LeverArm(lever)
    arm_nav = gtsam.gnss.LeverArm(lever, ecef_T_nav)
    sat_ref_r, sat_tgt_r = gtsam.Point3(*SAT_REF_R), gtsam.Point3(*SAT_TGT_R)
    sat_ref_b, sat_tgt_b = gtsam.Point3(*SAT_REF_B), gtsam.Point3(*SAT_TGT_B)
    sat3_r = gtsam.Point3(-8000000.0, 20000000.0, 14000000.0)
    sat3_b = gtsam.Point3(-8000020.0, 20000020.0, 14000020.0)
    lam3 = 299792458.0 / (1602.0e6 + 3 * 0.5625e6)

    v_pt_ifb = gtsam.Values()
    v_pt_ifb.insert(1, np.array(BASE + np.array([310.0, -220.0, 4.0])))
    v_pt_ifb.insert(2, 100.0)
    v_pt_ifb.insert(3, 88.0)
    v_pt_ifb.insert(4, 0.025)
    v_pt_ifb.insert(5, 92.0)

    v_pose_ifb = gtsam.Values()
    v_pose_ifb.insert(1, gtsam.Pose3(gtsam.Rot3.RzRyRx(0.05, -0.12, 2.2),
                                     gtsam.Point3(310.0, -220.0, 4.0)))
    v_pose_ifb.insert(2, 100.0)
    v_pose_ifb.insert(3, 88.0)
    v_pose_ifb.insert(4, 0.025)
    v_pose_ifb.insert(5, 92.0)

    cp_rows = [
        (2, DifferencedCarrierPhase(LAM_REF, base_pt, sat_ref_b, sat_ref_r), -100.1, 0.007, 1.0),
        (3, DifferencedCarrierPhase(LAM_TGT, base_pt, sat_tgt_b, sat_tgt_r), 49.9, 0.009, -4.0),
        (5, DifferencedCarrierPhase(lam3, base_pt, sat3_b, sat3_r), 12.3, 0.008, 3.0),
    ]
    pr_rows = [
        (DifferencedPseudorange(base_pt, sat_ref_b, sat_ref_r), -100.1, 0.7, 1.0),
        (DifferencedPseudorange(base_pt, sat_tgt_b, sat_tgt_r), 49.9, 0.9, -4.0),
        (DifferencedPseudorange(base_pt, sat3_b, sat3_r), 12.3, 0.8, 3.0),
    ]

    for mode in (gtsam.ClockElimination.DoubleDifference, gtsam.ClockElimination.Projection):
        f_cp = gtsam.DoubleDifferenceCarrierPhaseFactor(1, mode)
        for ak, model, meas, sig, ch in cp_rows:
            f_cp.add(ak, model, meas, sig, LinearBias(4, ch))
        check_factor_jacobians(f_cp, v_pt_ifb, atol=1e-3)

        for arm in (arm_ecef, arm_nav):
            f_cp_arm = gtsam.DoubleDifferenceCarrierPhaseFactorArm(1, arm, mode)
            for ak, model, meas, sig, ch in cp_rows:
                f_cp_arm.add(ak, model, meas, sig, LinearBias(4, ch))
            check_factor_jacobians(f_cp_arm, v_pose_ifb, atol=1e-3)

        f_pr = gtsam.DoubleDifferencePseudorangeFactor(1, mode)
        for model, meas, sig, ch in pr_rows:
            f_pr.add(model, meas, sig, LinearBias(4, ch))
        v_pr = gtsam.Values()
        v_pr.insert(1, v_pt_ifb.atPoint3(1))
        v_pr.insert(4, 0.35)
        check_factor_jacobians(f_pr, v_pr, atol=2e-4)

        for arm in (arm_ecef, arm_nav):
            f_pr_arm = gtsam.DoubleDifferencePseudorangeFactorArm(1, arm, mode)
            for model, meas, sig, ch in pr_rows:
                f_pr_arm.add(model, meas, sig, LinearBias(4, ch))
            v_pr_pose = gtsam.Values()
            v_pr_pose.insert(1, v_pose_ifb.atPose3(1))
            v_pr_pose.insert(4, 0.35)
            check_factor_jacobians(f_pr_arm, v_pr_pose, atol=2e-4)


def test_batch_projection_matches_two_satellite_dd():
    from gnss_fgo import batch_graph as bg
    from gnss_fgo.config import BatchConfig, TcConfig

    cfg = BatchConfig(tc=TcConfig())
    rows = np.array([
        [0, uGNSS.GLO, 0, 5, 2, LAM_REF, 2, 1, 6, 9, *SAT_REF_R, *SAT_REF_B],
        [0, uGNSS.GLO, 0, 6, 3, LAM_TGT, 2, -4, 5, 17, *SAT_TGT_R, *SAT_TGT_B],
    ])
    graph = gtsam.NonlinearFactorGraph()
    bg._append_projected_factors(graph, rows, BASE, cfg, None)
    values = gtsam.Values()
    key = bg.X(0)
    values.insert(key, BASE + np.array([310., -220., 4.]))
    values.insert(bg.GLO_CODE_IFB(0), 0.35)
    values.insert(bg.GLO_IFB(0), 0.025)
    mode = gtsam.ClockElimination.DoubleDifference
    code = gtsam.DoubleDifferencePseudorangeFactor(key, mode)
    phase = gtsam.DoubleDifferenceCarrierPhaseFactor(key, mode)
    for arc, channel, lam, sb, sr, pr, cp in [
        (2, 1, LAM_REF, SAT_REF_B, SAT_REF_R, 6., 9.),
        (3, -4, LAM_TGT, SAT_TGT_B, SAT_TGT_R, 5., 17.),
    ]:
        values.insert(bg.GLO_N(arc), 100. - arc)
        code.add(DifferencedPseudorange(BASE, sb, sr), pr, cfg.sig_pr * 2,
                 LinearBias(bg.GLO_CODE_IFB(0), channel))
        phase.add(bg.GLO_N(arc), DifferencedCarrierPhase(lam, BASE, sb, sr),
                  cp, cfg.sig_cp * 2, LinearBias(bg.GLO_IFB(0), channel))
    for i, expected in enumerate((code, phase)):
        np.testing.assert_allclose(graph.at(i).error(values), expected.error(values), rtol=1e-10)


def test_pair_preserves_receiver_order_and_fdma_wavelengths():
    rover = types.SimpleNamespace(P=np.array([[10.], [20.]]), L=np.array([[1.], [2.]]),
                                  S=np.array([[35.], [45.]]))
    base = types.SimpleNamespace(P=np.array([[30.], [40.]]), L=np.array([[3.], [4.]]))
    a, b = factors.ReceiverRows(1, 0), factors.ReceiverRows(0, 1)
    assert a.code(rover, base, 0) + b.code(rover, base, 0) == (20., 30., 10., 40.)
    assert a.snr(rover, base, 0) + b.snr(rover, base, 0) == (45., 0., 35., 0.)
    assert a.phase_m(rover, base, 0, LAM_REF) + b.phase_m(rover, base, 0, LAM_TGT) == (
        2 * LAM_REF, 3 * LAM_REF, LAM_TGT, 4 * LAM_TGT)

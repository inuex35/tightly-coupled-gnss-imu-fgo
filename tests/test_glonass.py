"""GLONASS support: FDMA DDPR, 2-wavelength DDCP + linear IFB, per-satellite SD Doppler."""
import types

import gtsam
import numpy as np
from cssrlib.gnss import prn2sat, rSigRnx, uGNSS, uTYP

from factor_check import check_factor_jacobians
from gnss_fgo import batch_preparation as bp, factors
from gnss_fgo._extra_factors import (
    DoubleDifferenceCarrierPhaseFactor,
    DoubleDifferenceCarrierPhaseFactorArm,
    DoubleDifferenceCarrierPhaseIfbFactor,
    DoubleDifferenceCarrierPhaseIfbFactorArm,
    DoubleDifferencePseudorangeIfbFactor,
    DoubleDifferencePseudorangeIfbFactorArm,
)
from gnss_fgo.slip import SatStateMap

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

    seq_dop = factors._doppler_rows(tc, obs, obs_sd, rs, vs, sats, np.ones(n), iu)
    batch_dop = []
    bp._doppler_rows(batch_dop, 0, obs, rs, vs, np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.0, glo_ch=glo_ch)
    assert len(seq_dop) == len(batch_dop) == 3
    assert seq_dop[0][4] != seq_dop[1][4] and batch_dop[0][bp.D_LAM] != batch_dop[1][bp.D_LAM]


def test_glonass_ddcp_factor_jacobians():
    noise = gtsam.noiseModel.Isotropic.Sigma(1, 0.01)
    base_pt = gtsam.Point3(*BASE)
    lever = gtsam.Point3(0.31, 0.0, 0.55)
    ecef_T_nav = gtsam.Pose3(gtsam.Rot3.Ypr(0.3, -0.2, 0.5), base_pt)
    cp_obs = (21000000.1, 21000100.2, 22000000.3, 22000050.4)
    sat_pts = (SAT_REF_R, SAT_TGT_R, SAT_REF_B, SAT_TGT_B)

    v_pt = gtsam.Values()
    v_pt.insert(1, np.array(BASE + np.array([310.0, -220.0, 4.0])))
    v_pt.insert(2, 100.0)
    v_pt.insert(3, 88.0)

    f_plain = DoubleDifferenceCarrierPhaseFactor(
        1, 2, 3, *cp_obs, *sat_pts, base_pt, LAM_REF, LAM_TGT, noise)
    check_factor_jacobians(f_plain, v_pt, atol=2e-4)

    v_pt_ifb = gtsam.Values(v_pt)
    v_pt_ifb.insert(4, 0.025)
    f_plain_ifb = DoubleDifferenceCarrierPhaseIfbFactor(
        1, 2, 3, 4, *cp_obs, *sat_pts, base_pt, LAM_REF, LAM_TGT, 5.0, noise)
    check_factor_jacobians(f_plain_ifb, v_pt_ifb, atol=2e-4)

    v_pose = gtsam.Values()
    v_pose.insert(1, gtsam.Pose3(gtsam.Rot3.RzRyRx(0.05, -0.12, 2.2),
                                 gtsam.Point3(310.0, -220.0, 4.0)))
    v_pose.insert(2, 100.0)
    v_pose.insert(3, 88.0)

    f_arm_ecef = DoubleDifferenceCarrierPhaseFactorArm(
        1, 2, 3, *cp_obs, *sat_pts, base_pt, LAM_REF, LAM_TGT, lever, noise)
    check_factor_jacobians(f_arm_ecef, v_pose, atol=2e-4)

    f_arm_nav = DoubleDifferenceCarrierPhaseFactorArm(
        1, 2, 3, *cp_obs, *sat_pts, base_pt, LAM_REF, LAM_TGT, lever, ecef_T_nav, noise)
    check_factor_jacobians(f_arm_nav, v_pose, atol=2e-4)

    v_pose_ifb = gtsam.Values(v_pose)
    v_pose_ifb.insert(4, 0.025)

    f_arm_ifb_ecef = DoubleDifferenceCarrierPhaseIfbFactorArm(
        1, 2, 3, 4, *cp_obs, *sat_pts, base_pt, LAM_REF, LAM_TGT, 5.0, lever, noise)
    check_factor_jacobians(f_arm_ifb_ecef, v_pose_ifb, atol=2e-4)

    f_arm_ifb_nav = DoubleDifferenceCarrierPhaseIfbFactorArm(
        1, 2, 3, 4, *cp_obs, *sat_pts, base_pt, LAM_REF, LAM_TGT, 5.0, lever, ecef_T_nav, noise)
    check_factor_jacobians(f_arm_ifb_nav, v_pose_ifb, atol=2e-4)

    v_pr_pt = gtsam.Values()
    v_pr_pt.insert(1, np.array(BASE + np.array([310.0, -220.0, 4.0])))
    v_pr_pt.insert(4, 0.35)
    f_pr_ifb = DoubleDifferencePseudorangeIfbFactor(
        1, 4, *cp_obs, *sat_pts, base_pt, 5.0, noise)
    check_factor_jacobians(f_pr_ifb, v_pr_pt, atol=2e-4)

    v_pr_pose = gtsam.Values()
    v_pr_pose.insert(1, gtsam.Pose3(gtsam.Rot3.RzRyRx(0.05, -0.12, 2.2),
                                    gtsam.Point3(310.0, -220.0, 4.0)))
    v_pr_pose.insert(4, 0.35)
    f_pr_ifb_ecef = DoubleDifferencePseudorangeIfbFactorArm(
        1, 4, *cp_obs, *sat_pts, base_pt, 5.0, lever, noise)
    check_factor_jacobians(f_pr_ifb_ecef, v_pr_pose, atol=2e-4)

    f_pr_ifb_nav = DoubleDifferencePseudorangeIfbFactorArm(
        1, 4, *cp_obs, *sat_pts, base_pt, 5.0, lever, ecef_T_nav, noise)
    check_factor_jacobians(f_pr_ifb_nav, v_pr_pose, atol=2e-4)

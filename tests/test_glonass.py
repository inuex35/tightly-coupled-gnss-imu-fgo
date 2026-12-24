"""GLONASS support: FDMA DDPR, 2-wavelength DDCP + linear IFB, per-satellite SD Doppler."""
import types

import gtsam
import numpy as np
from cssrlib.gnss import geodist, prn2sat, rSigRnx, uGNSS, uTYP

from factor_check import check_factor_jacobians
from gnss_fgo import batch_preparation as bp, factors
from gnss_fgo.batch_graph import _iter_sd_doppler_epochs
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
    n_dd, active, _ = factors.build_dd_factors(
        tc, graph, values, obs, obsb, obs_sd,
        rs, rs, sats, iu, ir_map,
        gtsam.symbol('x', 0), gtsam.Point3(0.0, 0.0, 0.0))
    assert n_dd == 4
    assert not active
    assert all(values.exists(tc.N(s, 0)) for s in sats)
    assert values.exists(gtsam.symbol('g', 0))
    assert values.exists(gtsam.symbol('c', 0))

    # Missing phase on the highest satellite must not suppress the other pair.
    obs_sd.L[0, 0] = 0.
    n_dd, active, _ = factors.build_dd_factors(
        tc, gtsam.NonlinearFactorGraph(), gtsam.Values(), obs, obsb, obs_sd,
        rs, rs, sats, iu, ir_map,
        gtsam.symbol('x', 1), np.zeros(3), existing_estimate=values)
    assert n_dd == 3
    assert set(active) == {(int(s), 0) for s in sats[1:]}

    tc.Pose, tc.Vel, tc.lever_arm = gtsam.symbol_shorthand.X, gtsam.symbol_shorthand.V, np.zeros(3)
    graph = gtsam.NonlinearFactorGraph()
    factors.add_sd_doppler_factors(tc, graph, 0, obs, obs_sd, rs, vs, sats, iu, np.zeros(3), None, {})
    batch_dop = []
    bp._doppler_rows(batch_dop, 0, obs, rs, vs, np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.0, glo_ch=glo_ch)
    batch = gtsam.SingleDifferenceDopplerFactor(0, gtsam.ClockElimination.Projection)
    _, rows = next(_iter_sd_doppler_epochs(np.asarray(batch_dop), 1))
    factors.fill_sd_doppler(batch, rows, np.zeros(3), tc.cfg.dop_sigma0)
    for fac in (graph.at(0), batch):
        epoch = fac.epoch()
        assert epoch.size() == n
        np.testing.assert_allclose([epoch.measured(i) for i in range(n)],
                                   -1200.0 * np.array([LAM_REF, LAM_TGT, LAM_REF]))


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

    rows = [
        (2, LAM_REF, sat_ref_b, sat_ref_r, -100.1, 1),
        (3, LAM_TGT, sat_tgt_b, sat_tgt_r, 49.9, -4),
        (5, lam3, sat3_b, sat3_r, 12.3, 3),
    ]
    offset = np.array([310., -220., 4.])
    pose = gtsam.Pose3(gtsam.Rot3.RzRyRx(0.05, -0.12, 2.2), offset)
    for arm, position in [(None, BASE + offset), (arm_ecef, ecef_T_nav.compose(pose)), (arm_nav, pose)]:
        args = (1,) if arm is None else (1, arm)
        for mode in (gtsam.ClockElimination.DoubleDifference, gtsam.ClockElimination.Projection):
            code, phase = (factory(*args, mode) for factory in factors.projected_factories(True, arm))
            values = gtsam.Values()
            values.insert(1, position)
            for arc, lam, sb, sr, meas, channel in rows:
                key = factors.correction_key(4, channel)
                values.insert(key, -channel * 0.025)
                values.insert(arc, 100. - arc)
                factors.add_code(code, base_pt, sb, sr, meas, 0.7, key)
                factors.add_phase(phase, arc, lam, base_pt, sb, sr, meas, 0.007, key)
            check_factor_jacobians(code, values, atol=2e-4)
            check_factor_jacobians(phase, values, atol=1e-3)


def test_channel_correction_is_shared_and_tracks_slope():
    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    slope = gtsam.symbol("g", 1 << 20)
    values.insert(slope, 0.025)
    for channel in (-7, 0, 6, -7):
        key = factors.add_correction(graph, values, slope, channel)
        assert values.atDouble(key) == -channel * 0.025
    assert graph.size() == 3
    assert graph.error(values) < 1e-20
    values.update(slope, 0.026)
    np.testing.assert_allclose(graph.error(values), 0.5 * (7**2 + 6**2) * 10**2)


def test_batch_projection_matches_two_satellite_dd():
    from gnss_fgo import batch_graph as bg
    from gnss_fgo.config import BatchConfig, TcConfig

    cfg = BatchConfig(tc=TcConfig())
    rows = np.array([
        [0, uGNSS.GLO, 0, 5, 2, LAM_REF, 2, 1, 6, 9, *SAT_REF_R, *SAT_REF_B],
        [0, uGNSS.GLO, 0, 6, 3, LAM_TGT, 2, -4, 5, 17, *SAT_TGT_R, *SAT_TGT_B],
    ])
    graph = gtsam.NonlinearFactorGraph()
    blocks = []
    bg._append_projected_factors(graph, rows, BASE, cfg, None, cp_blocks=blocks)
    values = gtsam.Values()
    key = bg.X(0)
    values.insert(key, BASE + np.array([310., -220., 4.]))
    values.insert(bg.GLO_CODE_IFB(0), 0.35)
    values.insert(bg.GLO_IFB(0), 0.025)
    # Evaluate the two-satellite DD directly, including the distinct FDMA wavelengths.
    residuals = []
    for arc, channel, lam, sb, sr, pr, cp in [
        (2, 1, LAM_REF, SAT_REF_B, SAT_REF_R, 6., 9.),
        (3, -4, LAM_TGT, SAT_TGT_B, SAT_TGT_R, 5., 17.),
    ]:
        values.insert(bg.GLO_N(arc), 100. - arc)
        values.insert(factors.correction_key(bg.GLO_CODE_IFB(0), channel), -channel * 0.35)
        values.insert(factors.correction_key(bg.GLO_IFB(0), channel), -channel * 0.025)
        geometry = geodist(sr, values.atPoint3(key))[0] - geodist(sb, BASE)[0]
        residuals.append([geometry + channel * 0.35 - pr,
                          geometry + channel * 0.025 + lam * (100. - arc) - cp])
    dd = np.subtract(*residuals)
    phase = bg.phase_residuals(graph, values, blocks)
    assert phase.shape == (2,)
    np.testing.assert_allclose(abs(phase[0] - phase[1]), abs(dd[1]), rtol=1e-9)
    for i, sigma in enumerate((cfg.sig_pr, cfg.sig_cp)):
        variance = 2 * (2 * sigma) ** 2
        np.testing.assert_allclose(graph.at(i).error(values), 0.5 * dd[i] ** 2 / variance, rtol=1e-9)


def test_pair_preserves_receiver_order_and_fdma_wavelengths():
    rover = types.SimpleNamespace(P=np.array([[10.], [20.]]), L=np.array([[1.], [2.]]),
                                  S=np.array([[35.], [45.]]))
    base = types.SimpleNamespace(P=np.array([[30.], [40.]]), L=np.array([[3.], [4.]]))
    a, b = factors.ReceiverRows(1, 0), factors.ReceiverRows(0, 1)
    assert a.code(rover, base, 0) + b.code(rover, base, 0) == (20., 30., 10., 40.)
    assert a.snr(rover, base, 0) + b.snr(rover, base, 0) == (45., 0., 35., 0.)
    assert a.phase_m(rover, base, 0, LAM_REF) + b.phase_m(rover, base, 0, LAM_TGT) == (
        2 * LAM_REF, 3 * LAM_REF, LAM_TGT, 4 * LAM_TGT)

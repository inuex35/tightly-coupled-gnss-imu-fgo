"""GLONASS support: per-satellite FDMA wavelengths, DDPR, SD Doppler, no DDCP/AR."""
import types

import gtsam
import numpy as np
from cssrlib.gnss import prn2sat, rSigRnx, uGNSS, uTYP

from gnss_fgo import batch_preparation as bp
from gnss_fgo import factors
from gnss_fgo.slip import SatStateMap
from gnss_fgo.utils import get_wavelengths


def _make_tc(glo_ch):
    nav = types.SimpleNamespace(nf=1, glo_ch=glo_ch, el=np.full(250, np.deg2rad(45.0)))
    cfg = types.SimpleNamespace(err_a=0.001, err_eratio_pr=100.0, amb_rw_sigma=0.001, dop_sigma0=0.03)
    return types.SimpleNamespace(
        nav=nav,
        cfg=cfg,
        _epoch_dt=0.2,
        _sat_states=SatStateMap(),
        base_pt=gtsam.Point3(0.0, 0.0, 0.0),
        ecef_T_nav=gtsam.Pose3(),
        N=lambda s, f, g=0: gtsam.symbol('n', g * 1_000_000 + int(s) * 10 + int(f)),
        _noise1=lambda sig: gtsam.noiseModel.Isotropic.Sigma(1, sig),
    )


def _make_obs_pair(sats):
    sig_l1 = rSigRnx('RL1C')
    n = len(sats)
    obs = types.SimpleNamespace(
        P=np.full((n, 1), 2.0e7),
        L=np.full((n, 1), 1.0e8),
        D=np.full((n, 1), 1200.0),
        S=np.full((n, 1), 45.0),
        sig={uGNSS.GLO: {uTYP.L: [sig_l1]}},
    )
    obsb = types.SimpleNamespace(
        P=np.full((n, 1), 2.0e7),
        L=np.full((n, 1), 1.0e8),
        S=np.full((n, 1), 45.0),
    )
    obs_sd = types.SimpleNamespace(
        P=np.ones((n, 1)),
        L=np.ones((n, 1)),
        sig={uGNSS.GLO: {uTYP.L: [sig_l1]}},
    )
    rs = np.array([[2.0e7, 0.0, 0.0] for _ in sats])
    rsb = rs.copy()
    vs = np.array([[0.0, 3000.0, 0.0] for _ in sats])
    el = np.array([np.deg2rad(60.0), np.deg2rad(40.0), np.deg2rad(30.0)][:n])
    iu = list(range(n))
    ir_map = {s: i for i, s in enumerate(sats)}
    return obs, obsb, obs_sd, rs, rsb, vs, el, iu, ir_map


def test_glonass_wavelengths_differ_by_channel():
    s1 = prn2sat(uGNSS.GLO, 5)
    s2 = prn2sat(uGNSS.GLO, 6)
    obs_sd = types.SimpleNamespace(sig={uGNSS.GLO: {uTYP.L: [rSigRnx('RL1C')]}})
    l1 = get_wavelengths(obs_sd, s1, glo_ch={s1: 1, s2: -4})[0]
    l2 = get_wavelengths(obs_sd, s2, glo_ch={s1: 1, s2: -4})[0]
    assert l1 != l2
    assert np.isclose(l1, 299792458.0 / (1602.0e6 + 1 * 0.5625e6))
    assert np.isclose(l2, 299792458.0 / (1602.0e6 - 4 * 0.5625e6))


def test_glonass_dd_factors_adds_pr_only_and_skips_cp():
    s_ref = prn2sat(uGNSS.GLO, 5)
    s_diff = prn2sat(uGNSS.GLO, 6)
    s_same = prn2sat(uGNSS.GLO, 7)
    sats = np.array([s_ref, s_diff, s_same], dtype=np.int32)
    glo_ch = {s_ref: 1, s_diff: -4, s_same: 1}

    tc = _make_tc(glo_ch)
    obs, obsb, obs_sd, rs, rsb, _, el, iu, ir_map = _make_obs_pair(sats)
    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    key_pose = gtsam.symbol('x', 0)
    lever = gtsam.Point3(0.0, 0.0, 0.0)

    n_dd, vis, _ = factors.build_dd_factors(
        tc, graph, values, obs, obsb, obs_sd,
        rs, rsb, sats, el, iu, ir_map, key_pose, lever)

    assert n_dd == 2
    assert vis == set()


def test_glonass_doppler_rows_use_per_sat_wavelength():
    s1 = prn2sat(uGNSS.GLO, 5)
    s2 = prn2sat(uGNSS.GLO, 6)
    sats = np.array([s1, s2], dtype=np.int32)
    glo_ch = {s1: 1, s2: -4}
    tc = _make_tc(glo_ch)
    obs, _, obs_sd, rs, _, vs, el, iu, _ = _make_obs_pair(sats)

    seq_rows = factors._doppler_rows(tc, obs, obs_sd, rs, vs, sats, el, iu)
    assert len(seq_rows) == 2
    assert seq_rows[0][4] != seq_rows[1][4]

    obs.sat = sats
    batch_rows = []
    bp._doppler_rows(
        batch_rows, 0, obs, rs, vs, np.zeros(3), np.array([1.0, 0.0, 0.0]),
        elmin=0.0, glo_ch=glo_ch)
    assert len(batch_rows) == 2
    assert batch_rows[0][bp.D_LAM] != batch_rows[1][bp.D_LAM]


def test_batch_save_load_pr_rows(tmp_path):
    p = tmp_path / "meas.npz"
    pr = np.ones((2, bp.N_DD_COLS))
    data = dict(
        rows=np.zeros((0, bp.N_DD_COLS)),
        pr_rows=pr,
        dop=np.zeros((0, bp.N_DOP_COLS)),
        tow=np.array([0.0]),
        rb=np.zeros(3),
        pos0=np.zeros(3),
    )
    bp.save(str(p), data)
    loaded = bp.load(str(p))
    np.testing.assert_array_equal(loaded["pr_rows"], pr)

    p_old = tmp_path / "legacy.npz"
    del data["pr_rows"]
    bp.save(str(p_old), data)
    loaded_old = bp.load(str(p_old))
    assert loaded_old["pr_rows"].shape == (0, bp.N_DD_COLS)

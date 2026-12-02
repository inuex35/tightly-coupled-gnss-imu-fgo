"""GLONASS support: FDMA DDPR, per-satellite SD Doppler, no DDCP/AR."""
import types

import gtsam
import numpy as np
from cssrlib.gnss import prn2sat, rSigRnx, uGNSS, uTYP

from gnss_fgo import batch_preparation as bp, factors
from gnss_fgo.slip import SatStateMap


def test_glonass_ddpr_and_doppler_without_ddcp():
    sats = np.array([prn2sat(uGNSS.GLO, p) for p in (5, 6, 7)], dtype=np.int32)
    glo_ch = {int(sats[0]): 1, int(sats[1]): -4, int(sats[2]): 1}
    sig = [rSigRnx('RL1C')]
    n = len(sats)
    tc = types.SimpleNamespace(
        nav=types.SimpleNamespace(nf=1, glo_ch=glo_ch, el=np.full(250, 0.8)),
        cfg=types.SimpleNamespace(err_a=0.001, err_eratio_pr=100.0, amb_rw_sigma=0.001, dop_sigma0=0.03),
        _epoch_dt=0.2, _sat_states=SatStateMap(),
        base_pt=gtsam.Point3(0.0, 0.0, 0.0), ecef_T_nav=gtsam.Pose3(),
    )
    obs = types.SimpleNamespace(
        sat=sats, P=np.full((n, 1), 2e7), L=np.full((n, 1), 1e8),
        D=np.full((n, 1), 1200.0), S=np.full((n, 1), 45.0), sig={uGNSS.GLO: {uTYP.L: sig}},
    )
    obsb = types.SimpleNamespace(P=np.full((n, 1), 2e7), L=np.full((n, 1), 1e8), S=np.full((n, 1), 45.0))
    obs_sd = types.SimpleNamespace(P=np.ones((n, 1)), L=np.ones((n, 1)), sig={uGNSS.GLO: {uTYP.L: sig}})
    rs, vs = np.tile([2e7, 0.0, 0.0], (n, 1)), np.tile([0.0, 3e3, 0.0], (n, 1))
    iu, ir_map = list(range(n)), {int(s): i for i, s in enumerate(sats)}

    n_dd, vis, _ = factors.build_dd_factors(
        tc, gtsam.NonlinearFactorGraph(), gtsam.Values(), obs, obsb, obs_sd,
        rs, rs, sats, np.array([1.0, 0.7, 0.5]), iu, ir_map, gtsam.symbol('x', 0), gtsam.Point3(0.0, 0.0, 0.0))
    assert n_dd == 2 and vis == set()

    seq_dop = factors._doppler_rows(tc, obs, obs_sd, rs, vs, sats, np.ones(n), iu)
    batch_dop = []
    bp._doppler_rows(batch_dop, 0, obs, rs, vs, np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.0, glo_ch=glo_ch)
    assert len(seq_dop) == len(batch_dop) == 3
    assert seq_dop[0][4] != seq_dop[1][4] and batch_dop[0][bp.D_LAM] != batch_dop[1][bp.D_LAM]


def test_batch_load_pr_rows_fallback(tmp_path):
    p = tmp_path / "legacy.npz"
    bp.save(str(p), dict(rows=np.zeros((0, bp.N_DD_COLS)), dop=np.zeros((0, bp.N_DOP_COLS)),
                         tow=np.array([0.0]), rb=np.zeros(3), pos0=np.zeros(3)))
    assert bp.load(str(p))["pr_rows"].shape == (0, bp.N_DD_COLS)

"""C++20 acceleration adapters backed by ``gnss_fgo._cpp_frontend`` (cssrlib C++20)."""

from __future__ import annotations

import numpy as np

from cssrlib.domain.structs import Obs
from cssrlib.domain.timescale import gtime_t
from cssrlib.engine.rtk import DDMeasurements

from . import _cpp_frontend as _cpp


def _wrap_lambda_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except _cpp.LambdaError as exc:
        raise np.linalg.LinAlgError(str(exc)) from exc


def ldldecom(Q):
    return _wrap_lambda_call(_cpp.ldldecom, np.asarray(Q, dtype=np.float64))


def reduction(L, d):
    return _cpp.reduction(np.asarray(L, dtype=np.float64),
                          np.asarray(d, dtype=np.float64))


def sr_boost(d):
    return float(_cpp.sr_boost(np.asarray(d, dtype=np.float64)))


def estimILS(L, d, ahat, ncands=2):
    return _cpp.estimILS(np.asarray(L, dtype=np.float64),
                         np.asarray(d, dtype=np.float64),
                         np.asarray(ahat, dtype=np.float64), int(ncands))


def mlambda(ahat, Qahat, ncands=2, parmode=1, P0=0.995):
    return _wrap_lambda_call(
        _cpp.mlambda,
        np.asarray(ahat, dtype=np.float64),
        np.asarray(Qahat, dtype=np.float64),
        int(ncands), int(parmode), float(P0),
    )


class CppRtkAdapter:
    """C++20 accelerator for ``rtkpos.prepare_double_difference_measurements``."""

    def __init__(self, nav, pos0, rb):
        self.nav = nav
        self._fe = _cpp.CppRtkFrontend(
            int(nav.nf),
            np.asarray(pos0, dtype=np.float64),
            np.asarray(rb, dtype=np.float64),
        )
        self._fe.load_nav_from_py(nav)
        self._sync_cfg()

    def _sync_cfg(self):
        nav = self.nav
        self._fe.sync_config(
            float(nav.elmin),
            float(nav.cnr_min),
            float(nav.cnr_min_gpy),
            float(nav.thresslip),
            float(nav.maxtdiff),
            bool(nav.sat_band_plan),
            np.asarray(nav.rb, dtype=np.float64),
            [int(s) for s in nav.excl_sat],
        )

    def prepare_double_difference_measurements(
        self, obs, obsb, pos_pred=None, **_ignored
    ):
        if len(obs.sat) == 0 or obsb is None or len(obsb.sat) == 0:
            return None
        self._sync_cfg()
        pp = (np.asarray(self.nav.x[0:3], dtype=np.float64)
              if pos_pred is None else np.asarray(pos_pred, dtype=np.float64))
        res = self._fe.prepare_dd(obs, obsb, pp)
        if res is None:
            return None

        self.nav.rcv.slip[:, :] = res["slip"]
        self.nav.glo_ch.update(res["glo_ch"])

        obs_sd = Obs()
        obs_sd.t = obs.t
        obs_sd.sig = obs.sig
        obs_sd.sat = np.asarray(res["sat"], dtype=np.int32)
        obs_sd.L = res["obs_sd_L"]
        obs_sd.P = res["obs_sd_P"]
        obs_sd.S = res["obs_sd_S"]
        obs_sd.D = res["obs_sd_D"]
        obs_sd.lli = res["obs_sd_lli"]

        return DDMeasurements({
            "rs": res["rs"],
            "vs": res["vs"],
            "dts": res["dts"],
            "svh": res["svh"],
            "rsb": res["rsb"],
            "vsb": res["vsb"],
            "dtsb": res["dtsb"],
            "svhb": res["svhb"],
            "iu": np.asarray(res["iu"], dtype=np.int64),
            "ir": np.asarray(res["ir"], dtype=np.int64),
            "sat": np.asarray(res["sat"], dtype=np.int32),
            "el": res["el"],
            "obs_sd": obs_sd,
            "pos_pred": pp,
        })

    def satposs(self, obs):
        return self._fe.satposs(obs)


def wrap_rnxdec_with_cpp(dec, obsfile):
    """Attach the C++20 ``decode_obs`` implementation to ``rnxdec``."""
    cdec = _cpp.CppRnxDec()
    if cdec.decode_obsh(str(obsfile)) != 0:
        raise RuntimeError(f"CppRnxDec failed to open {obsfile}")
    codes = []
    for by_typ in dec.sig_tab.values():
        for sigs in by_typ.values():
            for s in sigs:
                codes.append(repr(s))
    cdec.set_signals_from_codes(codes)
    sig_tab = dec.sig_tab

    def _fast_decode_obs():
        d = cdec.decode_obs()
        obs = Obs()
        if d is None:
            return obs
        obs.t = gtime_t(int(d["time"]), float(d["sec"]))
        obs.sat = np.asarray(d["sat"], dtype=np.int32)
        obs.P = d["P"]
        obs.L = d["L"]
        obs.D = d["D"]
        obs.S = d["S"]
        obs.lli = d["lli"]
        obs.sig = sig_tab
        return obs

    dec._cpp_dec = cdec
    dec.decode_obs = _fast_decode_obs
    return dec

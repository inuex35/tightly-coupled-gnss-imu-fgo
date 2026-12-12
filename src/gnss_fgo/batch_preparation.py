"""Batch RINEX front end and NPZ serialization."""

import time

import cssrlib.gnss as gn
import cssrlib.rinex as rn
import numpy as np
from cssrlib.ephemeris import satposs
from cssrlib.gnss import rSigRnx, sat2prn, uGNSS, uTYP
from cssrlib.rtk import rtkpos
from ._cpp_accel import CppRtkAdapter, HAS_CPP, wrap_rnxdec_with_cpp

from .config import _TC_DEFAULTS
from .factors import _is_bds_geo, dd_snr_weight, ref_sat_var_proxy
from .slip import detect_dop_slip, detect_gf_slip
from .utils import GLO_PR_EFACT, auto_detect_signals, get_wavelengths


# ── Row layout for batch measurement arrays ───────────────────────────

EPOCH, FREQ, LAM, WEIGHT, ARC_REF, ARC_TGT = 0, 1, 2, 3, 4, 5
PR_RR, PR_BR, PR_RT, PR_BT = 6, 7, 8, 9          # pseudoranges [m]: rover/base x ref/tgt
CP_RR, CP_BR, CP_RT, CP_BT = 10, 11, 12, 13      # carriers [m]
SAT_RR, SAT_RT, SAT_BR, SAT_BT = (slice(14, 17), slice(17, 20),   # sat ECEF at rover
                                  slice(20, 23), slice(23, 26))   # / base signal time
SATNO_REF = 26
SATNO_TGT = 27
N_DD_COLS = 28

GLO_EPOCH, GLO_FREQ, GLO_LAM_REF, GLO_LAM_TGT, GLO_DCH, GLO_WEIGHT = 0, 1, 2, 3, 4, 5
GLO_ARC_REF, GLO_ARC_TGT = 6, 7
GLO_PR_RR, GLO_PR_BR, GLO_PR_RT, GLO_PR_BT = 8, 9, 10, 11
GLO_CP_RR, GLO_CP_BR, GLO_CP_RT, GLO_CP_BT = 12, 13, 14, 15
GLO_SAT_RR, GLO_SAT_RT, GLO_SAT_BR, GLO_SAT_BT = (
    slice(16, 19), slice(19, 22), slice(22, 25), slice(25, 28)
)
GLO_SATNO_REF, GLO_SATNO_TGT = 28, 29
N_GLO_DD_COLS = 30

D_EPOCH, D_SAT, D_HZ, D_LAM, D_EL = 0, 1, 2, 3, 4
D_SATPOS, D_SATVEL = slice(5, 8), slice(8, 11)
D_SNR = 11
N_DOP_COLS = 12

SYSTEMS = (uGNSS.GPS, uGNSS.GAL, uGNSS.QZS, uGNSS.BDS, uGNSS.GLO)


def _up(pos_ecef):
    llh = gn.ecef2pos(np.asarray(pos_ecef, float))
    return np.array([np.cos(llh[0]) * np.cos(llh[1]),
                     np.cos(llh[0]) * np.sin(llh[1]), np.sin(llh[0])])


def _doppler_rows(out, k, obs, rs, vs, pos0, up, elmin, glo_ch=None):
    for i, s in enumerate(obs.sat):
        s = int(s)
        sys_ = sat2prn(s)[0]
        if sys_ not in SYSTEMS or not np.any(rs[i, :3]):
            continue
        los = rs[i, :3] - pos0
        el = np.arcsin(los @ up / np.linalg.norm(los))
        if el < elmin:
            continue
        has_s = hasattr(obs, "S")
        ch = (glo_ch or {}).get(s, 0) if sys_ == uGNSS.GLO else 0
        for f in range(obs.D.shape[1]):
            if obs.D[i, f] != 0.0:
                lam = obs.sig[sys_][uTYP.L][f].wavelength(ch)
                if lam <= 0.0:
                    continue
                snr = float(obs.S[i, f]) if has_s else 0.0
                out.append((k, s, obs.D[i, f], lam, el, *rs[i, :3], *vs[i, :3], snr))
                break


def prepare(rover_obs, base_obs, nav_file, base_ecef=None, max_epochs=None,
            elmin_deg=15.0, gf_jump=_TC_DEFAULTS.thres_slip,
            sigs_rover=None, sigs_base=None, log=print):
    """Decode the RINEX files and build the batch measurement arrays."""
    nav_nf = 3
    dec, decb = rn.rnxdec(), rn.rnxdec()
    nav = gn.Nav(nf=nav_nf)
    dec.decode_nav(nav_file, nav)
    dec.decode_obsh(rover_obs)
    decb.decode_obsh(base_obs)
    nav.glo_ch.update(dec.glo_ch)
    if sigs_rover is not None and sigs_base is not None:
        dec.setSignals([rSigRnx(s) for s in sigs_rover])
        decb.setSignals([rSigRnx(s) for s in sigs_base])
    else:
        sigs, sigsb = auto_detect_signals(
            dec.sig_map, decb.sig_map, max_freq=nav_nf,
            required=(uTYP.C, uTYP.L, uTYP.S),
            systems=list(SYSTEMS), strict_freq=False)
        rov_picks_by_sys = {}
        for s in sigs:
            if s.typ != uTYP.L:
                continue
            band = int(s.sig) // 100
            bands = rov_picks_by_sys.setdefault(s.sys, [])
            if band not in bands:
                bands.append(band)
        for sys_id, bands in rov_picks_by_sys.items():
            rov_typ_d = {int(s.sig) // 100: s
                         for s in dec.sig_map.get(sys_id, {}).values()
                         if s.typ == uTYP.D}
            for band in bands:
                if band in rov_typ_d:
                    sigs.append(rov_typ_d[band])
        dec.setSignals(sigs)
        decb.setSignals(sigsb)
    wrap_rnxdec_with_cpp(dec, rover_obs)
    wrap_rnxdec_with_cpp(decb, base_obs)
    rb = np.asarray(base_ecef if base_ecef is not None else decb.pos, float)
    nav.rb = list(rb)
    nav.elmin = np.deg2rad(elmin_deg)
    nav.sat_band_plan = True
    rtk = CppRtkAdapter(nav, dec.pos, rb) if HAS_CPP else rtkpos(nav, dec.pos)
    pos0 = np.array(dec.pos, float)
    nav.x[0:3] = pos0
    up = _up(pos0)

    rows, pr_rows, glo_cp_rows, dop, tow = [], [], [], [], []
    arc_of, last_used, last_gf, last_dop = {}, {}, {}, {}
    last_tb, n_arc = None, 0
    t0 = time.perf_counter()
    for ne, (obs, obsb, _) in enumerate(rn.sync_obs_hold(dec, decb, maxage=nav.maxtdiff, dt_fill=0.2)):
        if max_epochs and ne >= max_epochs:
            break
        k = len(tow)
        tow.append(gn.time2gpst(obs.t)[1])
        dd = None
        if obsb is not None:
            dd = rtk.prepare_double_difference_measurements(obs, obsb, pos_pred=dec.pos)
        if dd is not None:
            rs, vs = dd.rs, dd.vs
        elif len(obs.sat):
            if HAS_CPP and isinstance(rtk, CppRtkAdapter):
                rs, vs, _, _, _ = rtk.satposs(obs)
            else:
                rs, vs, _, _, _ = satposs(obs, nav)
        else:
            continue
        _doppler_rows(dop, k, obs, rs, vs, pos0, up, nav.elmin, glo_ch=nav.glo_ch)
        if dd is None:
            continue
        tb = gn.time2gpst(obsb.t)[1]
        fresh_base, last_tb = tb != last_tb, tb

        slip_gf = set()
        slip_dop = set()
        tow_k = tow[-1]
        for kk, s in enumerate(dd.sat):
            s, iu = int(s), dd.iu[kk]
            sys_ = sat2prn(s)[0]
            if sys_ not in SYSTEMS:
                continue
            lams_s = get_wavelengths(obs, s, glo_ch=nav.glo_ch)
            if detect_gf_slip(obs, iu, s, lams_s, nav.nf, last_gf, gf_jump, epoch_idx=k):
                slip_gf.add(s)
            for f in detect_dop_slip(obs, iu, s, nav.nf, tow_k, last_dop):
                slip_dop.add((s, f))

        def arc(s, f, iu, ir):
            nonlocal n_arc
            key = (s, f)
            slip = (last_used.get(key) != k - 1 or (obs.lli[iu, f] & 1)
                    or (fresh_base and (obsb.lli[ir, f] & 1))
                    or s in slip_gf or key in slip_dop)
            if key not in arc_of or slip:
                arc_of[key], n_arc = n_arc, n_arc + 1
            return arc_of[key]

        by_sys = {}
        for kk, s in enumerate(dd.sat):
            sys_ = sat2prn(int(s))[0]
            if sys_ in SYSTEMS and dd.el[kk] >= nav.elmin:
                by_sys.setdefault(sys_, []).append(kk)
        used_now = []
        n_f = min(nav.nf, obs.P.shape[1], obsb.P.shape[1])
        for sys_, ks in by_sys.items():
            for f in range(n_f):
                if sys_ == uGNSS.GLO:
                    ok = [kk for kk in ks
                          if 0.0 not in (obs.P[dd.iu[kk], f], obsb.P[dd.ir[kk], f])]
                else:
                    ok = [kk for kk in ks
                          if 0.0 not in (obs.P[dd.iu[kk], f], obsb.P[dd.ir[kk], f],
                                         obs.L[dd.iu[kk], f], obsb.L[dd.ir[kk], f])]
                if len(ok) < 2:
                    continue
                pool = [kk for kk in ok if not (sys_ == uGNSS.BDS and _is_bds_geo(int(dd.sat[kk])))] or ok
                # Variance-based ref sat selection: σ² ∝ snr_var_scale(snr) / sin²(el)
                has_s_r = hasattr(obs, "S")
                has_s_b = hasattr(obsb, "S")
                def ref_var(kk):
                    s_r = obs.S[dd.iu[kk], f] if has_s_r else 0.0
                    s_b = obsb.S[dd.ir[kk], f] if has_s_b else 0.0
                    s_eff = min(s_r, s_b) if s_r > 0 and s_b > 0 else max(s_r, s_b)
                    return ref_sat_var_proxy(dd.el[kk], s_eff)
                ridx = min(pool, key=ref_var)
                sr, iur, irr = int(dd.sat[ridx]), dd.iu[ridx], dd.ir[ridx]
                lam_r = get_wavelengths(obs, sr, glo_ch=nav.glo_ch)[f]
                has_cp_r = (0.0 not in (obs.L[iur, f], obsb.L[irr, f])) and lam_r > 0.0
                a_ref = arc(sr, f, iur, irr) if has_cp_r else -1
                if has_cp_r:
                    used_now.append((sr, f))
                for kk in ok:
                    if kk == ridx:
                        continue
                    st, iut, irt = int(dd.sat[kk]), dd.iu[kk], dd.ir[kk]
                    has_sr, has_sb = hasattr(obs, "S"), hasattr(obsb, "S")
                    snrs = (
                        obs.S[iur, f] if has_sr else 0.0,
                        obsb.S[irr, f] if has_sb else 0.0,
                        obs.S[iut, f] if has_sr else 0.0,
                        obsb.S[irt, f] if has_sb else 0.0,
                    )
                    w = dd_snr_weight(snrs)
                    if sys_ == uGNSS.GLO:
                        w *= GLO_PR_EFACT
                    lam_t = get_wavelengths(obs, st, glo_ch=nav.glo_ch)[f] if sys_ == uGNSS.GLO else lam_r
                    has_cp_t = (0.0 not in (obs.L[iut, f], obsb.L[irt, f])) and lam_t > 0.0
                    if sys_ == uGNSS.GLO and has_cp_r and has_cp_t:
                        a_tgt = arc(st, f, iut, irt)
                        used_now.append((st, f))
                        glo_ch_map = nav.glo_ch or {}
                        dch = float(glo_ch_map.get(sr, 0) - glo_ch_map.get(st, 0))
                        glo_cp_rows.append((
                            k, f, lam_r, lam_t, dch, w, a_ref, a_tgt,
                            obs.P[iur, f], obsb.P[irr, f], obs.P[iut, f], obsb.P[irt, f],
                            obs.L[iur, f] * lam_r, obsb.L[irr, f] * lam_r,
                            obs.L[iut, f] * lam_t, obsb.L[irt, f] * lam_t,
                            *dd.rs[iur, :3], *dd.rs[iut, :3],
                            *dd.rsb[irr, :3], *dd.rsb[irt, :3], sr, st))
                    elif sys_ != uGNSS.GLO and lam_r > 0.0 and has_cp_r and has_cp_t:
                        a_tgt = arc(st, f, iut, irt)
                        used_now.append((st, f))
                        rows.append((
                            k, f, lam_r, w, a_ref, a_tgt,
                            obs.P[iur, f], obsb.P[irr, f], obs.P[iut, f], obsb.P[irt, f],
                            obs.L[iur, f] * lam_r, obsb.L[irr, f] * lam_r,
                            obs.L[iut, f] * lam_r, obsb.L[irt, f] * lam_r,
                            *dd.rs[iur, :3], *dd.rs[iut, :3],
                            *dd.rsb[irr, :3], *dd.rsb[irt, :3], sr, st))
                    else:
                        pr_rows.append((
                            k, f, 0.0, w, -1, -1,
                            obs.P[iur, f], obsb.P[irr, f], obs.P[iut, f], obsb.P[irt, f],
                            0.0, 0.0, 0.0, 0.0,
                            *dd.rs[iur, :3], *dd.rs[iut, :3],
                            *dd.rsb[irr, :3], *dd.rsb[irt, :3], sr, st))
        for key in used_now:
            last_used[key] = k
    out = dict(rows=np.array(rows, dtype=float).reshape(-1, N_DD_COLS),
               pr_rows=np.array(pr_rows, dtype=float).reshape(-1, N_DD_COLS),
               glo_cp_rows=np.array(glo_cp_rows, dtype=float).reshape(-1, N_GLO_DD_COLS),
               dop=np.array(dop, dtype=float).reshape(-1, N_DOP_COLS),
               tow=np.array(tow), rb=rb, pos0=pos0)
    log(f"front end: {len(tow)} epochs, {len(rows)} DD rows, {len(glo_cp_rows)} GLO CP rows, "
        f"{len(pr_rows)} PR-only rows, {len(dop)} Doppler rows, {n_arc} arcs ({time.perf_counter() - t0:.1f}s)")
    return out


def save(path, data):
    np.savez_compressed(path, **data)


def load(path):
    z = np.load(path)
    out = {key: z[key] for key in ("rows", "pr_rows", "dop", "tow", "rb", "pos0")}
    out["glo_cp_rows"] = (
        z["glo_cp_rows"] if "glo_cp_rows" in z
        else np.zeros((0, N_GLO_DD_COLS), dtype=float)
    )
    return out

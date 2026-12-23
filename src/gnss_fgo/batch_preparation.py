"""Batch RINEX front end and NPZ serialization."""

import time

import cssrlib.gnss as gn
import cssrlib.rinex as rn
import numpy as np
from cssrlib.ephemeris import satposs
from cssrlib.gnss import sat2prn, uGNSS
from cssrlib.rtk import rtkpos

from .config import _TC_DEFAULTS
from .factors import ReceiverRows, _is_bds_geo, sd_snr_weight, doppler_observation
from .slip import detect_dop_slip, detect_gf_slip
from .utils import SYSTEMS, get_wavelengths, open_rinex


# ── Row layout for batch measurement arrays ───────────────────────────

# A row holds one rover-minus-base observation. ARC < 0 denotes code only.
EPOCH, SYSTEM, FREQ, SAT, ARC, LAM, WEIGHT, CHANNEL, CODE, PHASE = range(10)
SAT_ROVER, SAT_BASE = slice(10, 13), slice(13, 16)
N_COLS = 16
CACHE_VERSION = 2

D_EPOCH, D_SAT, D_HZ, D_LAM, D_EL = 0, 1, 2, 3, 4
D_SATPOS, D_SATVEL = slice(5, 8), slice(8, 11)
D_SNR = 11
N_DOP_COLS = 12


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
        row = doppler_observation(obs, obs, rs, vs, i, s, glo_ch, obs.D.shape[1])
        if row is not None:
            out.append((k, s, row.hz, row.wavelength, el, *row.position, *row.velocity, row.snr))


def prepare(rover_obs, base_obs, nav_file, base_ecef=None, max_epochs=None,
            elmin_deg=15.0, gf_jump=_TC_DEFAULTS.thres_slip,
            sigs_rover=None, sigs_base=None, log=print):
    """Decode the RINEX files and build the batch measurement arrays."""
    dec, decb, nav = open_rinex(rover_obs, base_obs, nav_file, sigs_rover, sigs_base)
    rb = np.asarray(base_ecef if base_ecef is not None else decb.pos, float)
    nav.rb = list(rb)
    nav.elmin = np.deg2rad(elmin_deg)
    nav.sat_band_plan = True
    rtk = rtkpos(nav, dec.pos)
    pos0 = np.array(dec.pos, float)
    nav.x[0:3] = pos0
    up = _up(pos0)

    rows, dop, tow = [], [], []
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

        groups = {}
        for i, satellite in enumerate(dd.sat):
            s = int(satellite)
            system = sat2prn(s)[0]
            if system not in SYSTEMS or dd.el[i] < nav.elmin or (system == uGNSS.BDS and _is_bds_geo(s)):
                continue
            pair = ReceiverRows(dd.iu[i], dd.ir[i])
            wavelengths = get_wavelengths(obs, s, glo_ch=nav.glo_ch)
            channel = (nav.glo_ch or {}).get(s, 0) if system == uGNSS.GLO else 0
            for f in range(min(nav.nf, obs.P.shape[1], obsb.P.shape[1])):
                pr, pb = pair.code(obs, obsb, f)
                if not pr or not pb:
                    continue
                lam = wavelengths[f] if f < len(wavelengths) else 0.
                cr, cb = pair.phase_m(obs, obsb, f, lam) if lam > 0 else (0., 0.)
                weight = sd_snr_weight(pair.snr(obs, obsb, f))
                groups.setdefault((system, f), []).append(
                    (s, pair, lam, weight, channel, pr - pb, cr - cb if cr and cb else None))

        for (system, f), group in sorted(groups.items()):
            if len(group) < 2:
                continue
            use_phase = sum(item[-1] is not None for item in group) >= 2
            for s, pair, lam, weight, ch, code, phase in group:
                a = -1
                if use_phase and phase is not None:
                    a = arc(s, f, *pair)
                    last_used[s, f] = k
                rows.append((k, system, f, s, a, lam, weight, ch, code, phase or 0.,
                             *dd.rs[pair.rover, :3], *dd.rsb[pair.base, :3]))
    out = dict(rows=np.array(rows, dtype=float).reshape(-1, N_COLS),
               dop=np.array(dop, dtype=float).reshape(-1, N_DOP_COLS),
               tow=np.array(tow), rb=rb, pos0=pos0)
    log(f"front end: {len(tow)} epochs, {len(rows)} satellite rows, "
        f"{len(dop)} Doppler rows, {n_arc} arcs ({time.perf_counter() - t0:.1f}s)")
    return out


def save(path, data):
    np.savez_compressed(path, cache_version=CACHE_VERSION, **data)


def load(path):
    with np.load(path) as z:
        if z.get("cache_version") != CACHE_VERSION:
            raise ValueError("Incompatible batch cache. Rebuild from RINEX with prepare() and a new CACHE path.")
        return {key: z[key] for key in ("rows", "dop", "tow", "rb", "pos0")}


def observation_groups(rows):
    """Contiguous slices sharing an epoch, constellation and frequency."""
    if rows.ndim != 2 or rows.shape[1] != N_COLS:
        raise ValueError("Expected satellite rows from prepare(), rebuild legacy DD caches")
    if np.any(np.diff(rows[:, EPOCH]) < 0):
        raise ValueError("Satellite rows must be sorted by epoch")
    boundaries = np.flatnonzero(np.any(rows[1:, :3] != rows[:-1, :3], axis=1)) + 1
    for group in np.split(rows, boundaries):
        if len(group):
            yield group

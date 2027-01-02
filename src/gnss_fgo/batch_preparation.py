"""Batch RINEX front end and NPZ serialization."""

import time
from itertools import islice

import cssrlib.gnss as gn
import cssrlib.rinex as rn
import numpy as np
from cssrlib.ephemeris import satposs
from cssrlib.gnss import sat2prn, uGNSS
from cssrlib.rtk import rtkpos

from .config import TcConfig
from .factors import sd_observations, _is_bds_geo, sd_snr_weight, doppler_signal
from .slip import SatStateMap, slipped_frequencies
from .utils import SYSTEMS, enu_frame, get_wavelengths, open_rinex


# ── Row layout for batch measurement arrays ───────────────────────────

# A row holds one rover-minus-base observation. ARC < 0 denotes code only.
EPOCH, SYSTEM, FREQ, SAT, ARC, LAM, WEIGHT, CHANNEL, CODE, PHASE = range(10)
SAT_ROVER, SAT_BASE = slice(10, 13), slice(13, 16)
N_COLS = 16
CACHE_VERSION = 3

D_EPOCH, D_SAT, D_HZ, D_LAM, D_EL = 0, 1, 2, 3, 4
D_SATPOS, D_SATVEL = slice(5, 8), slice(8, 11)
D_SNR = 11
N_DOP_COLS = 12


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
        signal = doppler_signal(obs, i, s, glo_ch, obs.D.shape[1])
        if signal is not None:
            hz, wavelength, snr = signal
            out.append((k, s, hz, wavelength, el, *rs[i, :3], *vs[i, :3], snr))


def prepare(rover_obs, base_obs, nav_file, base_ecef=None, max_epochs=None,
            elmin_deg=TcConfig.elmin_deg, gf_jump=TcConfig.thres_slip,
            sigs_rover=None, sigs_base=None, log=print, dt_fill=0.2,
            cnr_min_dbhz=TcConfig.cnr_min_dbhz):
    """Decode the RINEX files and build the batch measurement arrays."""
    dec, decb, nav = open_rinex(rover_obs, base_obs, nav_file, sigs_rover, sigs_base)
    rb = np.asarray(base_ecef if base_ecef is not None else decb.pos, float)
    nav.rb = list(rb)
    nav.elmin = np.deg2rad(elmin_deg)
    nav.cnr_min = cnr_min_dbhz
    nav.sat_band_plan = True
    rtk = rtkpos(nav, dec.pos)
    pos0 = np.array(dec.pos, float)
    nav.x[0:3] = pos0
    up = enu_frame(pos0)[0][:, 2]

    rows, dop, tow = [], [], []
    history = SatStateMap()
    arcs = {}
    last_tb, n_arc = None, 0
    t0 = time.perf_counter()
    epochs = rn.sync_obs_hold(dec, decb, maxage=nav.maxtdiff, dt_fill=dt_fill)
    for k, (obs, obsb, _) in enumerate(islice(epochs, max_epochs or None)):
        tow.append(gn.time2gpst(obs.t)[1])
        dd = rtk.prepare_common_observations(obs, obsb, pos_pred=dec.pos)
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

        groups = {}
        for i, satellite in enumerate(dd.sat):
            s = int(satellite)
            system = sat2prn(s)[0]
            if system not in SYSTEMS:
                continue
            iu, ir = dd.iu[i], dd.ir[i]
            wavelengths = get_wavelengths(obs, s, glo_ch=nav.glo_ch)
            slips = slipped_frequencies(obs, iu, s, wavelengths, nav.nf, tow[-1], history, gf_jump, k)
            if dd.el[i] < nav.elmin or (system == uGNSS.BDS and _is_bds_geo(s)):
                continue
            channel = (nav.glo_ch or {}).get(s, 0) if system == uGNSS.GLO else 0
            for f, code, phase, lam, snr in sd_observations(obs, obsb, iu, ir, wavelengths, nav.nf):
                slip = f in slips or (fresh_base and (obsb.lli[ir, f] & 1))
                groups.setdefault((system, f), []).append(
                    (s, iu, ir, lam, sd_snr_weight(snr), channel, code, slip, phase))

        for (system, f), group in sorted(groups.items()):
            if len(group) < 2:
                continue
            use_phase = sum(item[-1] is not None for item in group) >= 2
            for s, iu, ir, lam, weight, ch, code, slip, phase in group:
                a = -1
                if use_phase and phase is not None:
                    last, a = arcs.get((s, f), (None, None))
                    if slip or last != k - 1:
                        a, n_arc = n_arc, n_arc + 1
                    arcs[s, f] = k, a
                rows.append((k, system, f, s, a, lam, weight, ch, code, phase or 0.,
                             *dd.rs[iu, :3], *dd.rsb[ir, :3]))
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

"""Satellite arc bookkeeping and cycle-slip detection."""

from dataclasses import dataclass, field
from typing import Optional

from cssrlib.gnss import time2gpst

from .utils import get_wavelengths

_DOP_SLIP_THRES_CYC = 1.0  # Doppler-phase cycle-slip threshold [cycles]
_DOP_SLIP_MAX_DT_S = 1.0   # max epoch gap [s] for Doppler-integrated phase
_POSTFIT_Z = 3.29          # two-sided N(0,1) quantile at alpha = 0.001 (same P_f as FFRT)


@dataclass
class SatState:
    """Bookkeeping for a single (sat, freq) continuous carrier-phase arc."""

    outage_count: int = 0            # epochs since last seen
    amb_key: Optional[int] = None    # persistent GTSAM symbol for this arc's N
    amb_gen: int = 0                 # monotonic arc generation (++ on slip / reset)


@dataclass
class SatStateMap:
    """Per-(sat, freq) ``SatState`` map, slip detectors' history, and DD ref sats."""

    track: dict = field(default_factory=dict)            # {(sat,f): SatState}
    prev_gf_m: dict = field(default_factory=dict)        # {(sat,fa,fb): gf [m]}
    prev_dop_phi: dict = field(default_factory=dict)     # {(sat,f): (L, D, tow)}
    postfit_jump: dict = field(default_factory=dict)     # {(sat,f): integer jump [cyc]}
    ref_sats: dict = field(default_factory=dict)         # {sys_id: sat}
    maxout: int = 5
    ifb: dict = field(default_factory=dict)  # (symbol, frequency) -> (key, generation)

    def get(self, sat: int, freq: int) -> SatState:
        key = (int(sat), int(freq))
        st = self.track.get(key)
        if st is None:
            st = SatState()
            self.track[key] = st
        return st

    def keys(self):
        return self.track.keys()

    def amb_keys_dict(self) -> dict:
        return {k: st.amb_key for k, st in self.track.items()
                if st.amb_key is not None}


def detect_gf_slip(obs, row, s, lams, nf, prev_gf, thres, epoch_idx=None) -> bool:
    """Multi-frequency geometry-free (La - Lb) jump detector."""
    n_f = min(nf, len(lams), obs.L.shape[1])
    slipped = False
    for fa in range(n_f):
        La = float(obs.L[row, fa])
        if La == 0.0 or lams[fa] <= 0.0:
            continue
        for fb in range(fa + 1, n_f):
            Lb = float(obs.L[row, fb])
            if Lb == 0.0 or lams[fb] <= 0.0:
                continue
            gf = La * lams[fa] - Lb * lams[fb]
            key = (int(s), fa, fb)
            prev = prev_gf.get(key)
            if epoch_idx is None:
                if prev is not None and prev != 0.0 and abs(gf - prev) > thres:
                    slipped = True
                prev_gf[key] = gf
            else:
                if prev is not None and prev[0] == epoch_idx - 1 and abs(gf - prev[1]) > thres:
                    slipped = True
                prev_gf[key] = (epoch_idx, gf)
    return slipped


def detect_dop_slip(obs, row, s, nf, tow, prev_dop) -> set:
    """Per-frequency Doppler-aided cycle-slip detector: |dPhi + D_mean*dt|."""
    slipped = set()
    if tow is None or not hasattr(obs, "D"):
        return slipped
    n_f = min(nf, obs.L.shape[1], obs.D.shape[1])
    for f in range(n_f):
        L_val = float(obs.L[row, f])
        D_val = float(obs.D[row, f])
        if L_val == 0.0 or D_val == 0.0:
            continue
        key = (int(s), f)
        if key in prev_dop:
            pL, pD, ptow = prev_dop[key]
            dt = tow - ptow
            if 0.0 < dt <= _DOP_SLIP_MAX_DT_S:
                if abs((L_val - pL) + 0.5 * (D_val + pD) * dt) > _DOP_SLIP_THRES_CYC:
                    slipped.add(f)
        prev_dop[key] = (L_val, D_val, tow)
    return slipped


def integer_jump(res_m, lam, sigma_m, z=_POSTFIT_Z):
    """Nonzero integer k if DDCP residual equals k*lam within z*sigma, else 0."""
    k = int(round(res_m / lam))
    if k != 0 and abs(res_m - k * lam) <= z * sigma_m:
        return k
    return 0


def detect_postfit_slips(tc, est, cp_factors):
    """Post-fit DDCP integer-jump check; returns (flagged, reset) (sat, freq) sets.

    A slip of k cycles leaves a DDCP residual of exactly k*lam (within noise);
    multipath or position error does not. If every pair of a (ref, freq) group
    jumps, the reference arc is blamed. A jump is reset only when the same k
    is seen on two consecutive epochs (a single epoch is left to the M-estimator).
    """
    jumps, groups, err_cache, max_row = {}, {}, {}, {}
    for entry in cp_factors:
        fid = id(entry[5])
        row_idx = entry[6] if len(entry) > 6 else 0
        if row_idx > max_row.get(fid, -1):
            max_row[fid] = row_idx
    for entry in cp_factors:
        ref_sat, j_sat, f, lam, sigma, factor = entry[:6]
        row_idx = entry[6] if len(entry) > 6 else 0
        if lam <= 0.0:
            continue
        fid = id(factor)
        if fid not in err_cache:
            try:
                err_cache[fid] = factor.unwhitenedError(est)
            except RuntimeError:
                err_cache[fid] = None
        err = err_cache[fid]
        if err is None:
            continue
        # ClockElimination::Projection returns n whitened rows (ref at 0, targets at row_idx+1);
        # reconstruct the exact DD residual in meters: sigma_ref*e[0] - sigma_tgt*e[row_idx+1].
        if len(entry) >= 9 and len(err) == max_row[fid] + 2:
            if row_idx + 1 >= len(err):
                continue
            sig_ref, sig_tgt = entry[7], entry[8]
            res = float(err[0] * sig_ref - err[row_idx + 1] * sig_tgt)
        else:
            if row_idx >= len(err):
                continue
            res = float(err[row_idx])
        groups.setdefault((ref_sat, f), []).append(
            (j_sat, integer_jump(res, lam, sigma)))
    for (ref_sat, f), items in groups.items():
        if len(items) >= 2 and all(k != 0 for _, k in items):
            ks = {k for _, k in items}
            jumps[(ref_sat, f)] = -ks.pop() if len(ks) == 1 else 0
            continue
        jumps[(ref_sat, f)] = 0
        for j_sat, k in items:
            jumps[(j_sat, f)] = k

    prev = tc._sat_states.postfit_jump
    flagged, reset = set(), set()
    for sf, k in jumps.items():
        if k == 0:
            prev.pop(sf, None)
            continue
        flagged.add(sf)
        if prev.get(sf) == k:
            reset.add(sf)
            prev.pop(sf, None)
        else:
            prev[sf] = k
    for sf in reset:
        st = tc._sat_states.get(*sf)
        st.amb_key = None
        st.amb_gen += 1
    return flagged, reset


def detect_slips_and_reset_ambiguities(tc, obs, obs_sd, sat, iu):
    """LLI + multi-freq GF + Doppler-phase slip detection plus outage expiry."""
    nf = tc.nav.nf
    ns = len(sat)
    reset_keys = set()
    current_sats = set()
    tow = time2gpst(obs.t)[1] if getattr(obs, "t", None) is not None else None

    for i in range(ns):
        s = sat[i]
        lams = get_wavelengths(obs_sd, s, glo_ch=tc.nav.glo_ch)
        for f in range(nf):
            current_sats.add((s, f))
            sat_state = tc._sat_states.get(s, f)
            sat_state.outage_count = 0
            if hasattr(obs, 'lli') and f < obs.lli.shape[1] and (int(obs.lli[iu[i], f]) & 1) != 0:
                reset_keys.add((s, f))
        if (nf >= 2 and len(lams) >= 2 and
                detect_gf_slip(obs, iu[i], s, lams, nf,
                               tc._sat_states.prev_gf_m, tc.cfg.thres_slip)):
            reset_keys.update((s, f) for f in range(nf))
        for f in detect_dop_slip(obs, iu[i], s, nf, tow, tc._sat_states.prev_dop_phi):
            reset_keys.add((s, f))

    maxout = tc._sat_states.maxout
    for key in list(tc._sat_states.keys()):
        if key not in current_sats:
            st = tc._sat_states.get(*key)
            st.outage_count += 1
            if st.outage_count > maxout:
                reset_keys.add(key)

    n_reset = 0
    for key in reset_keys:
        sat_st = tc._sat_states.get(*key)
        if sat_st.amb_key is not None:
            sat_st.amb_key = None
            n_reset += 1
        sat_st.amb_gen += 1
    return n_reset, reset_keys

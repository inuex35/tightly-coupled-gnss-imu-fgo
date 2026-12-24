"""Batch ambiguity resolution: selected inversion (Takahashi), ArcUnion, and LAMBDA."""

from concurrent.futures import ProcessPoolExecutor
import os

import gtsam
import numpy as np
import scipy.sparse as sp
from gtsam.symbol_shorthand import B, N, V, X
from scipy.linalg import cho_factor, cho_solve

from cssrlib.gnss import uGNSS

from .ar import ambiguity_graph, cycle_indices, ffrt_ratio_threshold
from .batch_preparation import ARC, EPOCH, SAT, SYSTEM, observation_groups

_MIN_PARALLEL = 256     # below this, pool start-up costs more than it saves


def _solve_one(a, Q):
    try:
        lat = gtsam.Lattice.FromCovariance(
            np.asarray(Q, float), gtsam.LatticeReduction.MLAMBDA)
        kres = lat.kClosestIntegers(np.asarray(a, float), 2)
    except (np.linalg.LinAlgError, ValueError, RuntimeError):
        n = len(a)
        return np.zeros(n, int), np.zeros(n, int), np.zeros(2), -1
    coords = np.rint(kres.coordinates).astype(int)
    s = np.asarray(kres.squaredDistances, float)
    return coords[0], coords[1], s[:2], 0


def _solve_chunk(chunk):
    return [_solve_one(a, Q) for a, Q in chunk]


def _parallel_map(chunk_fn, items, workers=0):
    """Run ``chunk_fn(chunk)`` serially or across worker processes."""
    workers = workers or os.cpu_count() or 1
    if workers <= 1 or len(items) < _MIN_PARALLEL:
        return chunk_fn(items)
    size = max(1, -(-len(items) // (4 * workers)))
    chunks = [items[i:i + size] for i in range(0, len(items), size)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return [r for part in ex.map(chunk_fn, chunks) for r in part]


def lambda_batch(ahats, Qs, workers=0):
    """Integer LS for each (ahat, Q).

    Returns (best, second, s, info): best/second integer vectors per problem,
    s (nprob, 2) squared residuals (ratio = s[:, 1] / s[:, 0]), info 0 = ok.
    workers: processes to use; 0 = os.cpu_count(), 1 = serial.
    """
    out = _parallel_map(_solve_chunk, list(zip(ahats, Qs)), workers)
    best = [o[0] for o in out]
    second = [o[1] for o in out]
    s = np.array([o[2] for o in out], dtype=float).reshape(-1, 2)
    info = np.array([o[3] for o in out], dtype=np.int32)
    return best, second, s, info


# ── Selected inversion (Takahashi) along the time chain ───────────────

def information_matrix(graph, values, dims):
    """H = A^T A of graph.linearize(values) and {key: first column}."""
    col, c = {}, 0
    for key in sorted(graph.keys()):
        col[key] = c
        c += dims[chr(gtsam.Symbol(key).chr())]
    ijs = graph.linearize(values).sparseJacobian_()
    i, j, s = ijs[0].astype(np.int64) - 1, ijs[1].astype(np.int64) - 1, ijs[2]
    keep = j < c
    A = sp.csr_matrix((s[keep], (i[keep], j[keep])), shape=(int(i.max()) + 1, c))
    return (A.T @ A).tocoo(), col


def selected_inverse(H, ent, eli, n_ep, epoch_cols):
    """Joint covariance of epoch_cols[k] (column ids, in order) for each k."""
    t = np.maximum(ent[H.row], ent[H.col])
    order = np.argsort(t, kind="stable")
    rows, cols, vals, t = H.row[order], H.col[order], H.data[order], t[order]
    bounds = np.searchsorted(t, np.arange(n_ep + 1))
    by_ent = np.argsort(ent, kind="stable")
    enter_at = np.split(by_ent, np.searchsorted(ent[by_ent], np.arange(1, n_ep)))

    front, pos, F = [], {}, np.zeros((0, 0))
    steps = []
    for k in range(n_ep):
        new = enter_at[k]
        if len(new):
            m0 = len(front)
            front.extend(new.tolist())
            for q, c in enumerate(new.tolist()):
                pos[c] = m0 + q
            G = np.zeros((len(front), len(front)))
            G[:m0, :m0] = F
            F = G
        lo, hi = bounds[k], bounds[k + 1]
        if hi > lo:
            pi = np.fromiter((pos[c] for c in rows[lo:hi]), np.int64, hi - lo)
            pj = np.fromiter((pos[c] for c in cols[lo:hi]), np.int64, hi - lo)
            np.add.at(F, (pi, pj), vals[lo:hi])
        e_mask = np.array([eli[c] == k for c in front])
        ei, ri = np.nonzero(e_mask)[0], np.nonzero(~e_mask)[0]
        Acho = cho_factor(F[np.ix_(ei, ei)], lower=True)
        B = F[np.ix_(ri, ei)]
        E_cols, R_cols = [front[q] for q in ei], [front[q] for q in ri]
        steps.append((E_cols, R_cols, Acho, B))
        F = F[np.ix_(ri, ri)] - B @ cho_solve(Acho, B.T)
        front = list(R_cols)
        pos = {c: q for q, c in enumerate(front)}

    out, sig_cols, Sig = {}, [], np.zeros((0, 0))
    for k in range(n_ep - 1, -1, -1):
        E_cols, R_cols, Acho, B = steps[k]
        if R_cols:
            spos = {c: q for q, c in enumerate(sig_cols)}
            idx = np.array([spos[c] for c in R_cols])
            S_RR = Sig[np.ix_(idx, idx)]
            W = cho_solve(Acho, B.T)
            S_ER = -W @ S_RR
            S_EE = cho_solve(Acho, np.eye(len(E_cols))) - S_ER @ W.T
            Sig = np.block([[S_EE, S_ER], [S_ER.T, S_RR]])
        else:
            Sig = cho_solve(Acho, np.eye(len(E_cols)))
        sig_cols = E_cols + R_cols
        if k in epoch_cols:
            spos = {c: q for q, c in enumerate(sig_cols)}
            idx = np.array([spos[c] for c in epoch_cols[k]])
            out[k] = Sig[np.ix_(idx, idx)]
    return out


def chain_columns(col, dims, n_ep, arc_first, arc_last, glo_span=None):
    """ent / eli per column for keys x/v/b(k), n(a), l(a), and global symbols."""
    n = max(c0 + dims[chr(gtsam.Symbol(key).chr())] for key, c0 in col.items())
    ent = np.zeros(n, dtype=np.int64)
    eli = np.zeros(n, dtype=np.int64)
    glo_span = glo_span or {}
    for key, c0 in col.items():
        sym = gtsam.Symbol(key)
        ch, idx = chr(sym.chr()), sym.index()
        d = dims[ch]
        if ch == "n":
            ent[c0], eli[c0] = arc_first.get(idx, 0), arc_last.get(idx, 0)
        elif ch == "l":
            ent[c0], eli[c0] = glo_span.get(c0, (0, n_ep - 1))
        elif ch in "xvb":
            ent[c0:c0 + d], eli[c0:c0 + d] = max(idx - 1, 0), idx
        else:
            ent[c0:c0 + d], eli[c0:c0 + d] = 0, n_ep - 1
    return ent, eli


# ── ArcUnion & per-epoch LAMBDA ───────────────────────────────────────

class ArcUnion:
    """Union-find over SD arcs keeping integer offsets: N[a] - N[root] = off[a]."""

    def __init__(self, relations=()):
        self.parent, self.off = {}, {}
        for r, t, n in relations:
            self.add(int(r), int(t), int(n))

    def find(self, a):
        if a not in self.parent:
            self.parent[a], self.off[a] = a, 0
            return a, 0
        if self.parent[a] == a:
            return a, 0
        root, o = self.find(self.parent[a])
        self.parent[a], self.off[a] = root, self.off[a] + o
        return root, self.off[a]

    def add(self, r, t, n):
        """Relation N[t] - N[r] = n. Returns 'new', 'same' or 'conflict'."""
        rr, orr = self.find(r)
        rt, ort = self.find(t)
        if rr == rt:
            return "same" if ort - orr == n else "conflict"
        self.parent[rt], self.off[rt] = rr, orr + n - ort
        return "new"

    def resolved(self, r, t):
        return self.find(int(r))[0] == self.find(int(t))[0]


def group_epochs(rows):
    """Build independent integer differences from the same cycle basis as sequential AR."""
    epochs = {}
    for band in observation_groups(rows):
        if band[0, SYSTEM] == uGNSS.GLO:
            continue
        arcs = band[band[:, ARC] >= 0, ARC].astype(int)
        if len(arcs) >= 2:
            epochs.setdefault(int(band[0, EPOCH]), []).append([N(int(a)) for a in arcs])
    out = {}
    for k, bands in epochs.items():
        graph = ambiguity_graph(bands)
        arcs = np.array([gtsam.Symbol(edge.key).index() for edge in graph.edges()], dtype=int)
        neg, pos = cycle_indices(graph.cycleBasis())
        out[k] = (np.column_stack((arcs[neg], arcs[pos])), np.sort(arcs))
    return out


def _glo_arc_spans(H, col, dims):
    """Derive exact (first_epoch, last_epoch) for each GLONASS 'l' column from H."""
    n = max(c0 + dims[chr(gtsam.Symbol(key).chr())] for key, c0 in col.items())
    col_ep = np.full(n, -1, dtype=np.int64)
    glo_cols = set()
    for key, c0 in col.items():
        sym = gtsam.Symbol(key)
        ch, idx = chr(sym.chr()), sym.index()
        if ch == "x":
            col_ep[c0:c0 + dims["x"]] = idx
        elif ch == "l":
            glo_cols.add(c0)
    if not glo_cols:
        return {}
    first = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    last = np.full(n, -1, dtype=np.int64)
    ep_r = col_ep[H.row]
    ep_c = col_ep[H.col]
    # H is symmetric: collect X(k) epoch for every (l, X(k)) nonzero
    m1 = ep_c >= 0
    if np.any(m1):
        np.minimum.at(first, H.row[m1], ep_c[m1])
        np.maximum.at(last, H.row[m1], ep_c[m1])
    m2 = ep_r >= 0
    if np.any(m2):
        np.minimum.at(first, H.col[m2], ep_r[m2])
        np.maximum.at(last, H.col[m2], ep_r[m2])
    return {c: (int(first[c]), int(last[c])) if last[c] >= 0 else (0, 0)
            for c in glo_cols}


def _tc_chain_setup(graph, values, groups, n_ep, dims):
    H, col = information_matrix(graph, values, dims)
    first, last = {}, {}
    for k, (_, arcs) in groups.items():
        for a in arcs:
            first.setdefault(int(a), k)
            last[int(a)] = k
    glo_span = _glo_arc_spans(H, col, dims)
    ent, eli = chain_columns(col, dims, n_ep, first, last, glo_span=glo_span)
    return H, col, ent, eli


def arc_covariances(graph, values, groups, n_ep, dims):
    """{k: joint covariance of groups[k] arcs} via selected inversion."""
    H, col, ent, eli = _tc_chain_setup(graph, values, groups, n_ep, dims)
    epoch_cols = {k: [col[N(int(a))] for a in arcs] for k, (_, arcs) in groups.items()}
    return selected_inverse(H, ent, eli, n_ep, epoch_cols)


def state_stds(graph, values, groups, n_ep, dims, mount_key):
    """Per-epoch marginal STDs for pose, velocity, IMU biases, and mount."""
    H, col, ent, eli = _tc_chain_setup(graph, values, groups, n_ep, dims)
    m_cols = [col[mount_key] + i for i in range(2)]
    epoch_cols = {
        k: ([col[X(k)] + i for i in range(6)]
            + [col[V(k)] + i for i in range(3)]
            + [col[B(k)] + i for i in range(6)]
            + m_cols)
        for k in range(n_ep)
    }
    covs = selected_inverse(H, ent, eli, n_ep, epoch_cols)
    stds = np.array([np.sqrt(np.maximum(np.diag(covs[k]), 0.0)) for k in range(n_ep)])
    return {
        "pose_rot_std_deg": np.rad2deg(stds[:, 0:3]),
        "pose_pos_std": stds[:, 3:6],
        "vel_std": stds[:, 6:9],
        "bias_acc_std": stds[:, 9:12],
        "bias_gyro_std": stds[:, 12:15],
        "mount_std_deg": np.rad2deg(stds[:, 15:17]),
    }


def dd_problems(groups, values, cov):
    """[(k, pairs, ahat, Qa)]: DD float ambiguities and covariance per epoch."""
    if not groups:
        return []
    narc = max(int(arcs[-1]) for _, arcs in groups.values()) + 1
    sd_all = np.array([values.atDouble(N(a)) if values.exists(N(a)) else np.nan
                       for a in range(narc)])
    probs = []
    for k, (pairs, arcs) in groups.items():
        if len(pairs) < 4:
            continue
        ir = np.searchsorted(arcs, pairs[:, 0])
        it = np.searchsorted(arcs, pairs[:, 1])
        Q = cov[k]
        sd = sd_all[arcs]
        Qa = Q[np.ix_(it, it)] - Q[np.ix_(it, ir)] - Q[np.ix_(ir, it)] + Q[np.ix_(ir, ir)]
        probs.append((k, pairs, sd[it] - sd[ir], Qa))
    return probs


def _solve_partial_one(a, Q, min_pairs=4, skip_full=False, par_p0=0.995, max_trials=8):
    """Full LAMBDA, falling back to Z-space Partial AR (bootstrapped SR + FFRT)."""
    n = len(a)
    if n < min_pairs:
        return None, None, 0.0
    if not skip_full:
        best, _, s, info = _solve_one(a, Q)
        if info == 0:
            ratio = float(s[1] / max(s[0], 1e-12))
            if ratio >= ffrt_ratio_threshold(n):
                return np.arange(n), best, ratio
    if n <= min_pairs:
        return None, None, 0.0
    try:
        lat = gtsam.Lattice.FromCovariance(
            np.asarray(Q, float), gtsam.LatticeReduction.MLAMBDA)
        iZt = np.rint(lat.unimodularTransform()).T
        z = np.linalg.solve(iZt, np.asarray(a, float))
    except (np.linalg.LinAlgError, ValueError, RuntimeError):
        return None, None, 0.0
    kmax = n - min_pairs
    k = 1
    while k < kmax and lat.bootstrappedSuccessRate(k) < par_p0:
        k += 1
    if lat.bootstrappedSuccessRate(k) < par_p0:
        return None, None, 0.0
    for _ in range(max_trials):
        if k > kmax:
            return None, None, 0.0
        keep = np.flatnonzero(np.all(iZt[:, :k] == 0.0, axis=1))
        if len(keep) < min_pairs:
            return None, None, 0.0
        try:
            kres = lat.reducedSuffix(k).kClosestIntegers(z[k:], 2)
        except (np.linalg.LinAlgError, ValueError, RuntimeError):
            return None, None, 0.0
        sq = np.asarray(kres.squaredDistances, dtype=float)
        s0, s1 = float(sq[0]), float(sq[1])
        ratio = float(s1 / max(s0, 1e-12))
        if ratio >= ffrt_ratio_threshold(n - k):
            zpar = np.rint(kres.coordinates[0]).astype(float)
            best_keep = np.rint(iZt[keep, k:] @ zpar).astype(int)
            return keep, best_keep, ratio
        k += max(1, (kmax - k) // 4)
    return None, None, 0.0


def _solve_partial_chunk(chunk):
    return [_solve_partial_one(*item) for item in chunk]


def resolve(groups, values, cov, ratio_min=None, workers=0, min_pairs=4):
    """Returns (accepted relations [(r, t, n)], sources [(epoch, ratio)], passed, stats)."""
    probs = dd_problems(groups, values, cov)
    stats = {"problems": len(probs), "ratio_pass": 0, "new": 0, "same": 0, "conflict": 0}
    if not probs:
        return [], [], set(), stats
    best, _, s, info = lambda_batch([p[2] for p in probs], [p[3] for p in probs], workers)
    ratio = np.where(info == 0, s[:, 1] / np.maximum(s[:, 0], 1e-12), 0.0)

    cand = []
    retry = []
    for i, p in enumerate(probs):
        nb = len(p[1])
        thresh = ratio_min if ratio_min is not None else ffrt_ratio_threshold(nb)
        if ratio[i] >= thresh:
            cand.append((float(ratio[i]), p[0], p[1], best[i]))
        elif nb > min_pairs:
            retry.append((i, p[2], p[3]))

    if retry:
        tasks = [(a, Q, min_pairs, True) for _, a, Q in retry]
        par_out = _parallel_map(_solve_partial_chunk, tasks, workers)
        for (i, _, _), (keep, p_best, p_rat) in zip(retry, par_out):
            if keep is not None:
                p = probs[i]
                cand.append((p_rat, p[0], p[1][keep], p_best))

    cand.sort(key=lambda c: -c[0])
    uf, accepted, sources, passed = ArcUnion(), [], [], set()
    for rat, k, pairs, ints in cand:
        trial = ArcUnion()
        trial.parent = uf.parent.copy()
        trial.off = uf.off.copy()
        res = [trial.add(int(r), int(t), int(n)) for (r, t), n in zip(pairs, ints)]
        if "conflict" in res:
            stats["conflict"] += res.count("conflict")
            continue
        uf = trial
        for (r, t), n, st in zip(pairs, ints, res):
            stats[st] += 1
            if st == "new":
                accepted.append((int(r), int(t), int(n)))
                sources.append((k, float(rat)))
        passed.add(k)
    stats["ratio_pass"] = len(cand)
    return accepted, sources, passed, stats


_FIX_RES = 0.05       # [m] max per-epoch CP residual for FIX validation
_FIX_MIN_PAIRS = 4
_FIX_MIN_SATS = 4


def validate_fix(rows, accepted, cp_res, n_ep,
                 fix_res=_FIX_RES, fix_min_pairs=_FIX_MIN_PAIRS, fix_min_sats=_FIX_MIN_SATS):
    """Count independent resolved differences and bound their residual spread in meters."""
    uf = ArcUnion(accepted)
    n_res = np.zeros(n_ep, dtype=int)
    worst = np.zeros(n_ep)
    sat_sets = [set() for _ in range(n_ep)]
    phase = rows[rows[:, ARC] >= 0]
    if len(cp_res) != len(phase):
        raise ValueError("Projected residual count differs from carrier observation count")
    offset = 0
    for band in observation_groups(phase):
        residuals = cp_res[offset:offset + len(band)]
        offset += len(band)
        if band[0, SYSTEM] == uGNSS.GLO:
            continue
        k = int(band[0, EPOCH])
        components = {}
        for i, arc in enumerate(band[:, ARC]):
            components.setdefault(uf.find(int(arc))[0], []).append(i)
        for members in components.values():
            if len(members) < 2:
                continue
            n_res[k] += len(members) - 1
            sat_sets[k].update(band[members, SAT].astype(int))
            errors = residuals[members]
            spread = np.ptp(errors) if np.isfinite(errors).all() else np.inf
            worst[k] = max(worst[k], spread)
    sats = np.fromiter(map(len, sat_sets), dtype=int, count=n_ep)
    enough = (n_res >= fix_min_pairs) & (sats >= fix_min_sats)
    return enough & (worst <= fix_res), enough & (worst > fix_res), worst

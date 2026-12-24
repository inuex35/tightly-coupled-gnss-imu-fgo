"""Batch ambiguity resolution: selected inversion (Takahashi), ArcUnion, and LAMBDA."""

from concurrent.futures import ProcessPoolExecutor
import os

import gtsam
import numpy as np
import scipy.sparse as sp
from gtsam.symbol_shorthand import B, N, V, X
from scipy.linalg import cho_factor, cho_solve

from cssrlib.gnss import uGNSS

from .ar import ambiguity_graph, cycle_indices, enough_satellites, partial_params
from .batch_preparation import ARC, EPOCH, SAT, SYSTEM, observation_groups

_MIN_PARALLEL = 256     # below this, pool start-up costs more than it saves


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
    epochs, satellites = {}, {}
    for band in observation_groups(rows):
        if band[0, SYSTEM] == uGNSS.GLO:
            continue
        phase = band[band[:, ARC] >= 0]
        arcs = phase[:, ARC].astype(int)
        if len(arcs) >= 2:
            k = int(band[0, EPOCH])
            satellites.setdefault(k, set()).update(phase[:, SAT])
            epochs.setdefault(k, []).append([N(int(a)) for a in arcs])
    out = {}
    for k, bands in epochs.items():
        graph = ambiguity_graph(bands)
        arcs = np.array([gtsam.Symbol(edge.key).index() for edge in graph.edges()], dtype=int)
        neg, pos = cycle_indices(graph.cycleBasis())
        # Keep the arc lifetimes for selected inversion even if AR is ineligible.
        pairs = np.column_stack((arcs[neg], arcs[pos]))
        out[k] = (pairs if enough_satellites(satellites[k]) else pairs[:0], np.sort(arcs))
    return out


def _tc_chain_setup(graph, values, groups, n_ep, dims):
    """Find the first and last epoch of each column in the TC time chain."""
    H, col = information_matrix(graph, values, dims)
    n = H.shape[0]
    ent = np.zeros(n, dtype=np.int64)
    eli = np.full(n, n_ep - 1, dtype=np.int64)  # global parameters
    pose_epoch = np.full(n, -1, dtype=np.int64)
    glo = np.zeros(n, dtype=bool)
    for key, start in col.items():
        sym = gtsam.Symbol(key)
        kind, k = chr(sym.chr()), sym.index()
        if kind in "xvb":
            block = slice(start, start + dims[kind])
            ent[block], eli[block] = max(k - 1, 0), k
            if kind == "x":
                pose_epoch[block] = k
        elif kind == "l":
            glo[start] = True
        elif kind == "n":
            ent[start], eli[start] = n_ep, 0

    for k, (_, arcs) in groups.items():
        for arc in arcs:
            i = col[N(int(arc))]
            ent[i], eli[i] = min(ent[i], k), max(eli[i], k)

    if glo.any():
        # H = A.T @ A is symmetric. Only inspect GLONASS rows against pose columns.
        mask = glo[H.row] & (pose_epoch[H.col] >= 0)
        rows, epochs = H.row[mask], pose_epoch[H.col[mask]]
        ent[glo], eli[glo] = n_ep, 0
        np.minimum.at(ent, rows, epochs)
        np.maximum.at(eli, rows, epochs)
    ent[ent == n_ep] = 0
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
    min_fixed = partial_params().minFixed
    probs = []
    for k, (pairs, arcs) in groups.items():
        if len(pairs) < min_fixed:
            continue
        ir = np.searchsorted(arcs, pairs[:, 0])
        it = np.searchsorted(arcs, pairs[:, 1])
        Q = cov[k]
        sd = sd_all[arcs]
        Qa = Q[np.ix_(it, it)] - Q[np.ix_(it, ir)] - Q[np.ix_(ir, it)] + Q[np.ix_(ir, ir)]
        probs.append((k, pairs, sd[it] - sd[ir], Qa))
    return probs


def _solve_partial_one(a, Q, ratio_min=None):
    """Mirror AmbiguityGraph.resolvePartial on the selected cycle covariance."""
    params = partial_params(ratio_min)
    threshold_fn = params.ratioThresholdFn
    try:
        lat = gtsam.Lattice.FromCovariance(Q, params.reduction)
        # u = W.T z. GTSAM rounds the integer inverse before transforming u.
        z_to_cycles = np.rint(lat.unimodularTransform()).T
        z = np.rint(np.linalg.inv(z_to_cycles)) @ a
        for k in range(len(a) - params.minFixed + 1):
            ps = lat.bootstrappedSuccessRate(k)
            if ps < params.minSuccessRate:
                continue
            threshold = threshold_fn(len(a) - k, ps) if threshold_fn else params.ratioThreshold
            result = lat.reducedSuffix(k).kClosestIntegers(z[k:], 2)
            first, second = result.squaredDistances[:2]
            if not (second > first and second >= threshold * first):
                continue
            # Only original differences independent of every unfixed Z can
            # become between-arc constraints in the whole-run graph.
            keep = np.flatnonzero(np.all(z_to_cycles[:, :k] == 0, axis=1))
            integers = np.rint(z_to_cycles[keep, k:] @ result.coordinates[0]).astype(int)
            return keep, integers, float(second / first) if first else np.inf
    except (np.linalg.LinAlgError, ValueError, RuntimeError):
        pass
    return None, None, 0.0


def _solve_epochs(probs, workers, ratio_min):
    """Keep epoch order in both the serial and process-pool paths."""
    workers = workers or os.cpu_count() or 1
    tasks = [(a, Q, ratio_min) for _, _, a, Q in probs]
    if workers <= 1 or len(tasks) < _MIN_PARALLEL:
        return [_solve_partial_one(*task) for task in tasks]
    size = -(-len(tasks) // (4 * workers))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_solve_partial_one, *zip(*tasks), chunksize=size))


def resolve(groups, values, cov, ratio_min=None, workers=0):
    """Returns (accepted relations [(r, t, n)], sources [(epoch, ratio)], passed, stats)."""
    probs = dd_problems(groups, values, cov)
    stats = {"problems": len(probs), "ratio_pass": 0, "new": 0, "same": 0, "conflict": 0}
    solutions = _solve_epochs(probs, workers, ratio_min)
    full, partial = [], []
    for (k, pairs, _, _), (keep, best, ratio) in zip(probs, solutions, strict=True):
        if keep is not None and len(keep) >= _FIX_MIN_PAIRS:
            bucket = full if len(keep) == len(pairs) else partial
            bucket.append((ratio, k, pairs[keep], best))
    # Stable sort preserves full fixes ahead of partial fixes at equal ratios.
    cand = sorted(full + partial, key=lambda c: -c[0])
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
                 fix_res=_FIX_RES, fix_min_pairs=_FIX_MIN_PAIRS, fix_min_sats=_FIX_MIN_SATS,
                 *, local_pass=None):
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
    # Other epochs can constrain this solution, but cannot grant a local FIX.
    if local_pass is not None:
        enough &= local_pass
    return enough & (worst <= fix_res), enough & (worst > fix_res), worst

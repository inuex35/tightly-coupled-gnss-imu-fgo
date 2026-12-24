"""Whole-run batch pipeline: GNSS-only batch -> TC float -> AR -> TC fix."""

import time

import numpy as np

from . import batch_ar as _ar
from . import batch_graph as _graph
from .batch_preparation import N_COLS, load, prepare, save
from .config import BatchConfig
from .utils import load_imu_csv as _load_imu_csv


def load_imu_csv(path: str):
    """PPC-Dataset imu.csv -> (tow, acc [m/s^2], gyro [rad/s]); raw axes (FLU)."""
    return _load_imu_csv(path, as_arrays=True)


def run_batch(meas, imu, cfg=None, log=print, compute_stds=False):
    """Run the batch pipeline on front-end arrays (prepare).

    meas: dict(rows, dop, tow, rb, pos0); imu: (tow, acc [m/s^2], gyro [rad/s])
    in body FLU. Returns a dict with antenna ECEF trajectories (gnss_fix,
    tc_float, tc_fix), per-epoch FIX flags (fix, fix_rejected), the accepted
    integer relations and stats.
    """
    cfg = cfg or BatchConfig()
    rows, tow, rb, pos0 = meas["rows"], meas["tow"], meas["rb"], meas["pos0"]
    if rows.ndim != 2 or rows.shape[1] != N_COLS:
        raise ValueError("Expected satellite rows from prepare(), rebuild legacy DD caches")
    n_ep = len(tow)

    def solve(graph, init):
        return _graph.solve(graph, init, cfg.solver, cfg.max_iters)

    out = {"tow": tow, "stats": {}}
    t_all = time.perf_counter()

    # --- GNSS-only batch (PR + CP + SD Doppler + WNOA): initial float trajectory.
    t0 = time.perf_counter()
    g_graph, g_init = _graph.build_gnss_graph(
        rows, meas["dop"], tow, rb, pos0, cfg)
    g_flt, _, g_info = solve(g_graph, g_init)
    out["gnss_fix"] = _graph.gnss_positions(g_flt, n_ep)
    log(f"GNSS-only batch (float): {time.perf_counter() - t0:.1f}s {g_info}")

    # --- tightly coupled float: GNC-GM over shared inlier backbone.
    graph, flt, ecef_T_nav, idx = _graph.solve_tc_gnc_gm(
        meas, imu, out["gnss_fix"], cfg, log=log)
    out["tc_float"] = _graph.antenna_ecef(flt, ecef_T_nav, n_ep, cfg.lever)

    # --- ambiguity resolution on carrier rows.
    t0 = time.perf_counter()
    groups = _ar.group_epochs(rows)
    cov = _ar.arc_covariances(graph, flt, groups, n_ep, _graph.TC_DIMS)
    acc, sources, passed, st = _ar.resolve(
        groups, flt, cov, cfg.ratio, cfg.lambda_workers)
    ratio_label = f"ratio >= {cfg.ratio}" if cfg.ratio is not None else "FFRT"
    log(f"AR: {st['ratio_pass']}/{n_ep} epochs pass {ratio_label}, "
        f"{len(acc)} integer relations, {st['conflict']} conflicts "
        f"({time.perf_counter() - t0:.1f}s)")

    # --- tightly coupled fixed solve and per-epoch FIX validation.
    fgraph = _graph.add_fix(graph, acc)
    fix, dt, info = solve(fgraph, flt)
    log(f"TC fix: {dt:.2f}s {info}")
    _, cp_res, _ = _graph.residuals(fgraph, fix, idx)
    ratio_pass = np.isin(np.arange(n_ep), list(passed))
    fix_ok, fix_rej, _ = _ar.validate_fix(rows, acc, cp_res, n_ep, local_pass=ratio_pass)
    out.update(tc_fix=_graph.antenna_ecef(fix, ecef_T_nav, n_ep, cfg.lever),
               fix=fix_ok, fix_rejected=fix_rej, accepted=np.array(acc, np.int64).reshape(-1, 3),
               sources=np.array(sources, float).reshape(-1, 2), cp_res=cp_res,
               ratio_pass=ratio_pass)
    if compute_stds:
        out.update(_ar.state_stds(fgraph, fix, groups, n_ep, _graph.TC_DIMS, _graph.MOUNT))
    out["mount_deg"] = np.degrees(fix.atPoint2(_graph.MOUNT))
    out["stats"] = dict(st, fix_rate=float(fix_ok.mean()), seconds=time.perf_counter() - t_all)
    log(f"FIX {100 * fix_ok.mean():.1f}% (rejected by residual {100 * fix_rej.mean():.1f}%), "
        f"total {out['stats']['seconds']:.1f}s")
    return out


__all__ = ["BatchConfig", "load", "load_imu_csv", "prepare", "run_batch", "save"]

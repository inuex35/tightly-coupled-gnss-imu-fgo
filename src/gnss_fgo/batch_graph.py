"""Batch graph construction and whole-run LM solver."""

from itertools import chain
import time

import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, N, V, X


from gtsam import (
    ClockElimination,
    DoubleDifferenceCarrierPhaseFactor,
    DoubleDifferenceCarrierPhaseFactorArm,
    DoubleDifferencePseudorangeFactor,
    DoubleDifferencePseudorangeFactorArm,
    SingleDifferenceDopplerFactor,
    SingleDifferenceDopplerFactorArm,
    gnss,
)
DifferencedCarrierPhase = gnss.DifferencedCarrierPhase
DifferencedPseudorange = gnss.DifferencedPseudorange
InterSatRangeRate = gnss.InterSatRangeRate
LeverArm = gnss.LeverArm
LinearBias = gnss.LinearBias
RangeRate = gnss.RangeRate
from .batch_preparation import (
    ARC_REF, ARC_TGT, CP_BR, CP_BT, CP_RR, CP_RT, D_EPOCH, D_HZ, D_LAM,
    D_SATPOS, D_SATVEL, D_SNR, EPOCH, GLO_ARC_REF, GLO_ARC_TGT, GLO_CP_BR,
    GLO_CP_BT, GLO_CP_RR, GLO_CP_RT, GLO_DCH, GLO_EPOCH, GLO_FREQ,
    GLO_LAM_REF, GLO_LAM_TGT, GLO_PR_BR, GLO_PR_BT, GLO_PR_RR, GLO_PR_RT,
    GLO_SAT_BR, GLO_SAT_BT, GLO_SAT_RR, GLO_SAT_RT, GLO_WEIGHT, LAM,
    PR_BR, PR_BT, PR_RR, PR_RT, SAT_BR, SAT_BT, SAT_RR, SAT_RT, WEIGHT,
)
from .factors import sd_doppler_sat_sigma
from .utils import (
    HUBER_K, enu_frame, geman_mcclure_noise, huber_noise,
    integrate_imu_segment, make_imu_params,
)

# Fixed batch graph / GNC-GM algorithm constants (not user tunables)
_SIG_AMB = 30.0          # [cyc] SD ambiguity gauge prior
_SIG_FIX = 1e-3          # [cyc] integer DD constraint
_HUBER_DOP = 1.0         # GNSS-only SD Doppler Huber threshold
_GNC_C = 4.5             # Geman-McClure scale at mu = 1
_GNC_MU_MAX = 64.0
_GNC_MU_STEP = 4.0
_GNC_INNER_ITERS = 10


def sat_points(r, cols=(SAT_RR, SAT_RT, SAT_BR, SAT_BT)):
    """(ref@rover, tgt@rover, ref@base, tgt@base) satellite positions."""
    return tuple(gtsam.Point3(*r[c]) for c in cols)


def _iter_sd_doppler_epochs(dop, n_ep, dop_sigma0, pos_fn):
    """Yield (k, [(InterSatRangeRate, measured, sigma), ...]) per epoch."""
    starts = np.searchsorted(dop[:, D_EPOCH].astype(int), np.arange(n_ep + 1))
    for k in range(n_ep):
        d = dop[starts[k]:starts[k + 1]]
        if len(d) < 2:
            continue
        sigmas = [sd_doppler_sat_sigma(dop_sigma0, t[D_SNR]) for t in d]
        ir = int(np.argmin(sigmas))
        ref, s_ref = d[ir], sigmas[ir]
        rr = pos_fn(k)
        ref_rate = RangeRate(
            gtsam.Point3(*ref[D_SATPOS]), gtsam.Point3(*ref[D_SATVEL]), rr, 0.0)
        ref_rr = -float(ref[D_HZ]) * float(ref[D_LAM])
        meas = [
            (InterSatRangeRate(
                ref_rate,
                RangeRate(gtsam.Point3(*t[D_SATPOS]),
                          gtsam.Point3(*t[D_SATVEL]), rr, 0.0)),
             ref_rr - (-float(t[D_HZ]) * float(t[D_LAM])),
             float(np.hypot(s_ref, s_t)))
            for j, (t, s_t) in enumerate(zip(d, sigmas))
            if j != ir
        ]
        yield k, meas

GNSS_DIMS = {"x": 3, "v": 3, "n": 1, "l": 1, "g": 1, "c": 1}


def GLO_N(a):
    """Symbol for float-only GLONASS carrier-phase arc ambiguity."""
    return gtsam.symbol("l", int(a))


def GLO_IFB(f):
    """Symbol for per-frequency GLONASS linear phase IFB [m/channel]."""
    return gtsam.symbol("g", int(f))


def GLO_CODE_IFB(f):
    """Symbol for per-frequency GLONASS linear code IFB [m/channel]."""
    return gtsam.symbol("c", int(f))


_GLO_SAT_COLS = (GLO_SAT_RR, GLO_SAT_RT, GLO_SAT_BR, GLO_SAT_BT)


def _seed_amb(graph, init, seen, key, cpr, cpb, prr, prb, lam, prior):
    if key in seen:
        return
    seen.add(key)
    sd = float(((cpr - cpb) - (prr - prb)) / lam)
    init.insert(key, sd)
    graph.add(gtsam.PriorFactorDouble(key, sd, prior))


def add_glo_ambiguities(graph, init, glo_cp_rows, sig_amb):
    """Seed GLONASS float ambiguities L(a) and per-frequency IFBs G(f), C(f)."""
    seen_amb, seen_ifb = set(), set()
    prior_amb = gtsam.noiseModel.Isotropic.Sigma(1, sig_amb)
    prior_ifb = gtsam.noiseModel.Isotropic.Sigma(1, 0.5)
    prior_cifb = gtsam.noiseModel.Isotropic.Sigma(1, 2.0)
    for r in glo_cp_rows:
        f = int(r[GLO_FREQ])
        if f not in seen_ifb:
            seen_ifb.add(f)
            for sym, prior in ((GLO_IFB(f), prior_ifb), (GLO_CODE_IFB(f), prior_cifb)):
                init.insert(sym, 0.0)
                graph.add(gtsam.PriorFactorDouble(sym, 0.0, prior))
        _seed_amb(graph, init, seen_amb, GLO_N(r[GLO_ARC_REF]), r[GLO_CP_RR],
                  r[GLO_CP_BR], r[GLO_PR_RR], r[GLO_PR_BR], r[GLO_LAM_REF], prior_amb)
        _seed_amb(graph, init, seen_amb, GLO_N(r[GLO_ARC_TGT]), r[GLO_CP_RT],
                  r[GLO_CP_BT], r[GLO_PR_RT], r[GLO_PR_BT], r[GLO_LAM_TGT], prior_amb)


def add_ambiguities(graph, init, rows, sig_amb):
    """N(a) per arc, seeded with SD carrier-minus-code, plus a weak prior."""
    seen = set()
    prior = gtsam.noiseModel.Isotropic.Sigma(1, sig_amb)
    for r in rows:
        lam = r[LAM]
        _seed_amb(graph, init, seen, N(r[ARC_REF]), r[CP_RR], r[CP_BR],
                  r[PR_RR], r[PR_BR], lam, prior)
        _seed_amb(graph, init, seen, N(r[ARC_TGT]), r[CP_RT], r[CP_BT],
                  r[PR_RT], r[PR_BT], lam, prior)
    return seen


def _extract_robust(noise_model):
    """Return mEstimator from a Robust noise model, or None for plain Gaussian."""
    return noise_model.robust() if hasattr(noise_model, "robust") else None


def _append_dd_factors(graph, rows, glo_cp_rows, base, cfg, noise_fn,
                       lever=None, ecef_T_nav=None, idx=None):
    """Append DDPR/DDCP/GLONASS-IFB factors (point or lever-arm Pose3 variants)."""
    arm = lever is not None
    arm_obj = LeverArm(lever, ecef_T_nav) if arm else None
    for r in rows:
        k, lam, w = int(r[EPOCH]), float(r[LAM]), float(r[WEIGHT])
        sr, st, sbr, sbt = sat_points(r)
        if idx is not None:
            idx["pr"].append(graph.size())
        sig_pr = float(cfg.sig_pr * w) / np.sqrt(2.0)
        pr_rob = _extract_robust(noise_fn(cfg.sig_pr * w))
        if arm:
            pf = gtsam.DoubleDifferencePseudorangeFactorArm(
                X(k), arm_obj, ClockElimination.DoubleDifference, pr_rob)
        else:
            pf = gtsam.DoubleDifferencePseudorangeFactor(
                X(k), ClockElimination.DoubleDifference, pr_rob)
        pf.add(DifferencedPseudorange(base, sbr, sr), float(r[PR_RR] - r[PR_BR]), sig_pr)
        pf.add(DifferencedPseudorange(base, sbt, st), float(r[PR_RT] - r[PR_BT]), sig_pr)
        graph.add(pf)
        if r[ARC_REF] >= 0:
            if idx is not None:
                idx["cp"].append(graph.size())
            sig_cp = float(cfg.sig_cp * w) / np.sqrt(2.0)
            cp_rob = _extract_robust(noise_fn(cfg.sig_cp * w))
            if arm:
                cf = gtsam.DoubleDifferenceCarrierPhaseFactorArm(
                    X(k), arm_obj, ClockElimination.DoubleDifference, cp_rob)
            else:
                cf = gtsam.DoubleDifferenceCarrierPhaseFactor(
                    X(k), ClockElimination.DoubleDifference, cp_rob)
            cf.add(N(int(r[ARC_REF])), DifferencedCarrierPhase(lam, base, sbr, sr),
                   float(r[CP_RR] - r[CP_BR]), sig_cp)
            cf.add(N(int(r[ARC_TGT])), DifferencedCarrierPhase(lam, base, sbt, st),
                   float(r[CP_RT] - r[CP_BT]), sig_cp)
            graph.add(cf)
    if glo_cp_rows is not None and len(glo_cp_rows):
        for r in glo_cp_rows:
            k, f, w = int(r[GLO_EPOCH]), int(r[GLO_FREQ]), float(r[GLO_WEIGHT])
            sr, st, sbr, sbt = sat_points(r, _GLO_SAT_COLS)
            if idx is not None:
                idx["pr"].append(graph.size())
            sig_pr = float(cfg.sig_pr * w) / np.sqrt(2.0)
            pr_rob = _extract_robust(noise_fn(cfg.sig_pr * w))
            if arm:
                pf = DoubleDifferencePseudorangeFactorArm(
                    X(k), arm_obj, ClockElimination.DoubleDifference, pr_rob)
            else:
                pf = DoubleDifferencePseudorangeFactor(
                    X(k), ClockElimination.DoubleDifference, pr_rob)
            pf.add(DifferencedPseudorange(base, sbr, sr),
                   float(r[GLO_PR_RR] - r[GLO_PR_BR]), sig_pr,
                   LinearBias(GLO_CODE_IFB(f), float(r[GLO_DCH])))
            pf.add(DifferencedPseudorange(base, sbt, st),
                   float(r[GLO_PR_RT] - r[GLO_PR_BT]), sig_pr)
            graph.add(pf)
            if idx is not None:
                idx["glo_cp"].append(graph.size())
            sig_cp = float(cfg.sig_cp * w) / np.sqrt(2.0)
            cp_rob = _extract_robust(noise_fn(cfg.sig_cp * w))
            if arm:
                cf = DoubleDifferenceCarrierPhaseFactorArm(
                    X(k), arm_obj, ClockElimination.DoubleDifference, cp_rob)
            else:
                cf = DoubleDifferenceCarrierPhaseFactor(
                    X(k), ClockElimination.DoubleDifference, cp_rob)
            cf.add(GLO_N(int(r[GLO_ARC_REF])),
                   DifferencedCarrierPhase(r[GLO_LAM_REF], base, sbr, sr),
                   float(r[GLO_CP_RR] - r[GLO_CP_BR]), sig_cp,
                   LinearBias(GLO_IFB(f), float(r[GLO_DCH])))
            cf.add(GLO_N(int(r[GLO_ARC_TGT])),
                   DifferencedCarrierPhase(r[GLO_LAM_TGT], base, sbt, st),
                   float(r[GLO_CP_RT] - r[GLO_CP_BT]), sig_cp)
            graph.add(cf)


def build_gnss_graph(rows, dop, tow, rb, pos0, cfg, pr_rows=None, glo_cp_rows=None):
    """PR + CP + SD-Doppler + WNOA GNSS-only graph for initial trajectory."""
    n_ep = len(tow)
    graph, init = gtsam.NonlinearFactorGraph(), gtsam.Values()
    pos0_pt, base = gtsam.Point3(*pos0), gtsam.Point3(*rb)
    q_psd = np.full(3, 10.0)
    for k in range(n_ep):
        init.insert(X(k), pos0_pt)
        init.insert(V(k), np.zeros(3))
        if k > 0:
            graph.add(gtsam.WnoaMotionFactorPoint3(
                gtsam.StateData(X(k - 1), V(k - 1), float(tow[k - 1])),
                gtsam.StateData(X(k), V(k), float(tow[k])), q_psd))
    graph.add(gtsam.PriorFactorPoint3(
        X(0), pos0_pt, gtsam.noiseModel.Isotropic.Sigma(3, 100.0)))
    graph.add(gtsam.PriorFactorVector(
        V(0), np.zeros(3), gtsam.noiseModel.Isotropic.Sigma(3, 50.0)))
    add_ambiguities(graph, init, rows, _SIG_AMB)
    if glo_cp_rows is not None and len(glo_cp_rows):
        add_glo_ambiguities(graph, init, glo_cp_rows, _SIG_AMB)
    _append_dd_factors(
        graph, chain(rows, pr_rows if pr_rows is not None else ()),
        glo_cp_rows, base, cfg, lambda s: huber_noise(s, HUBER_K))
    dop_robust = gtsam.noiseModel.mEstimator.Huber.Create(_HUBER_DOP)
    for k, meas_k in _iter_sd_doppler_epochs(
            dop, n_ep, cfg.tc.dop_sigma0, lambda _: pos0_pt):
        fac = SingleDifferenceDopplerFactor(V(k), dop_robust)
        for model, measured, sigma in meas_k:
            fac.add(model, measured, sigma)
        graph.add(fac)
    return graph, init


def add_fix(graph, accepted, sig_fix=_SIG_FIX):
    """Copy of graph + one BetweenFactorDouble N(t) - N(r) = n per relation."""
    fgraph = gtsam.NonlinearFactorGraph(graph)
    noise = gtsam.noiseModel.Isotropic.Sigma(1, sig_fix)
    for r, t, n in accepted:
        fgraph.add(gtsam.BetweenFactorDouble(N(r), N(t), float(n), noise))
    return fgraph


def gnss_positions(values, n_ep):
    return np.array([values.atPoint3(X(k)) for k in range(n_ep)])


# ── Tightly-coupled batch graph ───────────────────────────────────────

TC_DIMS = {"x": 6, "v": 3, "b": 6, "n": 1, "m": 2, "l": 1, "g": 1, "c": 1}
MOUNT = gtsam.symbol("m", 0)


def imu_params(cfg):
    return make_imu_params(
        accel_noise=cfg.tc.acc_noise,
        gyro_noise=cfg.tc.gyro_noise,
        accel_bias_sigma=cfg.tc.acc_bias_rw,
        gyro_bias_sigma=cfg.tc.gyro_bias_rw,
    )


def initial_trajectory(ant_ecef, tow, R_enu2ecef, rb, lever):
    """Body poses / ENU velocities / speed from GNSS antenna positions."""
    ant = (ant_ecef - rb) @ R_enu2ecef
    vel = np.gradient(ant, tow, axis=0)
    kern = np.ones(5) / 5
    vel = np.column_stack([np.convolve(vel[:, i], kern, mode="same") for i in range(3)])
    speed = np.hypot(vel[:, 0], vel[:, 1])
    moving = speed > 1.0
    if not np.any(moving):
        raise ValueError(
            "Cannot initialize heading: no smoothed horizontal GNSS speed "
            "exceeds 1 m/s. Include a segment with sufficient motion."
        )
    yaw = np.full(len(tow), np.nan)
    yaw[moving] = np.arctan2(vel[moving, 1], vel[moving, 0])
    idx = np.where(moving, np.arange(len(tow)), -1)
    np.maximum.accumulate(idx, out=idx)
    idx[idx < 0] = np.argmax(moving)
    poses = []
    for k in range(len(tow)):
        Rk = gtsam.Rot3.Ypr(yaw[idx[k]], 0.0, 0.0)
        poses.append(gtsam.Pose3(Rk, gtsam.Point3(*(ant[k] - Rk.matrix() @ lever))))
    return poses, vel, speed


def build_tc_backbone(meas, imu, ant_ecef, cfg):
    """Build inlier TC backbone (IMU, NHC, Priors, ambiguity seeds) once."""
    rows, tow, rb = meas["rows"], meas["tow"], meas["rb"]
    R_enu2ecef, ecef_T_nav = enu_frame(rb)
    poses, vel, speed = initial_trajectory(ant_ecef, tow, R_enu2ecef, rb, cfg.lever)
    t_imu, acc, gyr = imu
    still = t_imu < tow[np.argmax(speed > 0.3)] - 1.0
    bg0 = gyr[still].mean(axis=0) if still.sum() > 100 else np.zeros(3)
    bias0 = gtsam.imuBias.ConstantBias(np.zeros(3), bg0)
    params = imu_params(cfg)
    n_ep = len(tow)
    graph, init = gtsam.NonlinearFactorGraph(), gtsam.Values()
    nhc_noise = gtsam.noiseModel.Diagonal.Sigmas(
        np.array([cfg.tc.nhc_sigma_lat, cfg.tc.nhc_sigma_vert]))

    cut = np.searchsorted(t_imu, tow + 1e-6, side="right")
    omega = np.zeros((n_ep, 3))
    for k in range(n_ep):
        init.insert(X(k), poses[k])
        init.insert(V(k), vel[k])
        init.insert(B(k), bias0)
        lo = cut[k - 1] if k > 0 else max(cut[0] - 20, 0)
        if cut[k] > lo:
            omega[k] = gyr[lo:cut[k]].mean(axis=0) - bg0
        if k == 0:
            continue
        pim, _, _ = integrate_imu_segment(
            params, bias0, t_imu, acc, gyr, cut[k - 1], cut[k],
            t_prev=tow[k - 1], t_end=tow[k])
        graph.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim))

    init.insert(MOUNT, np.zeros(2))
    graph.add(gtsam.PriorFactorPoint2(
        MOUNT, np.zeros(2), gtsam.noiseModel.Isotropic.Sigma(2, 0.1)))
    for k in range(n_ep):
        graph.add(gtsam.NhcFactorCalib(X(k), V(k), MOUNT, omega[k], np.zeros(3),
                                 nhc_noise))

    graph.add(gtsam.PriorFactorPose3(X(0), poses[0], gtsam.noiseModel.Diagonal.Sigmas(
        np.array([0.05, 0.05, 0.5, 1.0, 1.0, 1.0]))))
    graph.add(gtsam.PriorFactorVector(V(0), vel[0], gtsam.noiseModel.Isotropic.Sigma(3, 0.5)))
    graph.add(gtsam.PriorFactorConstantBias(B(0), bias0, gtsam.noiseModel.Diagonal.Sigmas(
        np.array([0.05] * 3 + [0.005] * 3))))

    add_ambiguities(graph, init, rows, _SIG_AMB)
    glo_cp_rows = meas.get("glo_cp_rows", ())
    if len(glo_cp_rows):
        add_glo_ambiguities(graph, init, glo_cp_rows, _SIG_AMB)
    return graph, init, ecef_T_nav, omega


def attach_tc_gnss(base_graph, meas, ant_ecef, ecef_T_nav, omega, cfg, gnss_noise, dop_robust=None):
    """Clone TC backbone and append GNSS PR/CP/GLO/Doppler factors."""
    rows, dop, tow, rb = meas["rows"], meas["dop"], meas["tow"], meas["rb"]
    n_ep = len(tow)
    lever, base = gtsam.Point3(*cfg.lever), gtsam.Point3(*rb)
    graph = gtsam.NonlinearFactorGraph(base_graph)

    idx = {"pr": [], "cp": [], "glo_cp": [], "dop": [], "dop_k": []}
    _append_dd_factors(
        graph, chain(rows, meas.get("pr_rows", ())), meas.get("glo_cp_rows", ()),
        base, cfg, gnss_noise, lever=lever, ecef_T_nav=ecef_T_nav, idx=idx)

    for k, meas_k in _iter_sd_doppler_epochs(
            dop, n_ep, cfg.tc.dop_sigma0, lambda k: gtsam.Point3(*ant_ecef[k])):
        idx["dop"].append(graph.size())
        idx["dop_k"].append(k)
        fac = SingleDifferenceDopplerFactorArm(
            X(k), V(k), LeverArm(lever, gtsam.Point3(*omega[k]), ecef_T_nav),
            dop_robust)
        for model, measured, sigma in meas_k:
            fac.add(model, measured, sigma)
        graph.add(fac)
    idx = {key: np.array(val, dtype=np.int64) for key, val in idx.items()}
    return graph, idx


def gnc_mu_schedule(mu_max, mu_step):
    """Geometric decreasing GNC-GM mu schedule ending at 1.0."""
    mu_max = max(float(mu_max), 1.0)
    mu_step = max(float(mu_step), 1.1)
    sched = []
    mu = mu_max
    while mu > 1.0 + 1e-9:
        sched.append(mu)
        mu /= mu_step
    sched.append(1.0)
    return sched


def solve_tc_gnc_gm(meas, imu, ant_ecef, cfg, log=print):
    """Graduated Non-Convexity (GNC-GM) over GNSS factors with fixed inlier backbone."""
    t0 = time.perf_counter()
    base_graph, cur, ecef_T_nav, omega = build_tc_backbone(meas, imu, ant_ecef, cfg)
    n_ep = len(meas["tow"])
    cur_ant = ant_ecef
    sched = gnc_mu_schedule(_GNC_MU_MAX, _GNC_MU_STEP)
    graph, idx = None, None
    for step_i, mu in enumerate(sched):
        c_eff = _GNC_C * float(np.sqrt(mu))
        noise_fn = lambda s, c=c_eff: geman_mcclure_noise(s, c)
        dop_robust = gtsam.noiseModel.mEstimator.GemanMcClure.Create(c_eff)
        graph, idx = attach_tc_gnss(
            base_graph, meas, cur_ant, ecef_T_nav, omega, cfg, noise_fn, dop_robust)
        if step_i == 0:
            log(f"TC graph: {n_ep} keyframes, {graph.size()} factors, {cur.size()} variables "
                f"({time.perf_counter() - t0:.1f}s)")
        is_last = (step_i == len(sched) - 1)
        iters = cfg.max_iters if is_last else _GNC_INNER_ITERS
        cur, dt, info = solve(graph, cur, cfg.solver, iters)
        log(f"TC float (GNC-GM mu={mu:g}, c={c_eff:.2f}): {dt:.2f}s {info}")
        cur_ant = antenna_ecef(cur, ecef_T_nav, n_ep, cfg.lever)
    return graph, cur, ecef_T_nav, idx


def antenna_ecef(values, ecef_T_nav, n_ep, lever):
    lever = gtsam.Point3(*lever)
    return np.array([ecef_T_nav.transformFrom(values.atPose3(X(k)).transformFrom(lever))
                     for k in range(n_ep)])


def residuals(graph, values, idx):
    """Unwhitened residuals [m, m, m/s] of the DD PR / DD CP / SD Doppler factors."""
    def res(ids):
        out = np.full(len(ids), np.nan)
        for j, i in enumerate(ids):
            f = graph.at(int(i))
            if f is None:
                continue
            out[j] = f.unwhitenedError(values)[0]
        return out
    dop_parts = []
    for i in idx["dop"]:
        f = graph.at(int(i))
        if f is None:
            continue
        dop_parts.append(np.asarray(f.unwhitenedError(values), dtype=float))
    dop_res = np.concatenate(dop_parts) if dop_parts else np.empty(0, dtype=float)
    return res(idx["pr"]), res(idx["cp"]), dop_res


# ── Whole-run LM solver ───────────────────────────────────────────────

def cuda_available():
    return hasattr(gtsam, "cuda")


def _lm_params(p, max_iters):
    p.setMaxIterations(max_iters)
    p.setRelativeErrorTol(1e-5)
    p.setAbsoluteErrorTol(1e-5)
    return p


def solve(graph, init, backend="auto", max_iters=200):
    """Optimize; returns (values, seconds, info string)."""
    if backend == "auto":
        backend = "cuda" if cuda_available() else "cpu"
    t = time.perf_counter()
    if backend == "cuda":
        cu = gtsam.cuda
        p = _lm_params(cu.SparseLevenbergMarquardtParams(), max_iters)
        lin = cu.LinearSolverOptions()
        lin.backend = cu.LinearSolverType.Cudss
        p.linear = lin
        p.fallbackOnUnsupported = False
        opt = cu.SparseLevenbergMarquardtOptimizer(graph, init, p)
        v = gtsam.Values(opt.optimize())
        r = opt.result()
        info = (f"cuda iters={r.iterations} "
                f"term={str(r.termination).split('.')[-1]}")
    else:
        p = _lm_params(gtsam.LevenbergMarquardtParams(), max_iters)
        p.setOrderingType("METIS")
        p.setDiagonalDamping(True)
        try:
            opt = gtsam.LevenbergMarquardtOptimizer(graph, init, p)
            v = gtsam.Values(opt.optimize())
        except (IndexError, RuntimeError):
            p.setOrderingType("COLAMD")
            opt = gtsam.LevenbergMarquardtOptimizer(graph, init, p)
            v = gtsam.Values(opt.optimize())
        info = f"cpu iters={opt.iterations()}"
    return v, time.perf_counter() - t, info

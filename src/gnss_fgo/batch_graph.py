"""Batch graph construction and whole-run LM solver."""

import time

import gtsam
import numpy as np
from cssrlib.gnss import uGNSS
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

from .batch_preparation import (
    ARC, CHANNEL, CODE, D_EPOCH, D_HZ, D_LAM, D_SAT, D_SATPOS, D_SATVEL,
    D_SNR, EPOCH, FREQ, LAM, PHASE, SAT_BASE, SAT_ROVER, SYSTEM, WEIGHT, observation_groups,
)
from .factors import DopplerObservation, add_code, add_phase, fill_sd_doppler
from .utils import (
    HUBER_K, enu_frame,
    integrate_imu_segment, make_imu_params,
)

# Fixed batch graph / GNC-GM algorithm constants (not user tunables)
_SCALAR = gtsam.noiseModel.mEstimator.Base.ReweightScheme.Scalar
_SIG_AMB = 30.0          # [cyc] SD ambiguity gauge prior
_SIG_FIX = 1e-3          # [cyc] integer DD constraint
_HUBER_DOP = 1.0         # GNSS-only SD Doppler Huber threshold
_GNC_C = 4.5             # Geman-McClure scale at mu = 1
_GNC_MU_MAX = 64.0
_GNC_MU_STEP = 4.0
_GNC_INNER_ITERS = 10


def _iter_sd_doppler_epochs(dop, n_ep):
    """Decode cached observations for epochs with at least one satellite pair."""
    starts = np.searchsorted(dop[:, D_EPOCH].astype(int), np.arange(n_ep + 1))
    for k, (start, stop) in enumerate(zip(starts, starts[1:])):
        if stop - start >= 2:
            yield k, [DopplerObservation(int(r[D_SAT]), r[D_SATPOS], r[D_SATVEL],
                                         float(r[D_HZ]), float(r[D_LAM]), float(r[D_SNR]))
                      for r in dop[start:stop]]


def GLO_N(a):
    """Symbol for float-only GLONASS carrier-phase arc ambiguity."""
    return gtsam.symbol("l", int(a))


def GLO_IFB(f):
    """Symbol for per-frequency GLONASS linear phase IFB [m/channel]."""
    return gtsam.symbol("g", int(f))


def GLO_CODE_IFB(f):
    """Symbol for per-frequency GLONASS linear code IFB [m/channel]."""
    return gtsam.symbol("c", int(f))


def add_ambiguities(graph, init, rows, sig_amb):
    """Seed each arc once and add per-frequency GLONASS IFB priors."""
    def prior(key, value, sigma):
        if not init.exists(key):
            init.insert(key, float(value))
            graph.addPriorDouble(key, float(value), gtsam.noiseModel.Isotropic.Sigma(1, sigma))

    for r in rows:
        glo = r[SYSTEM] == uGNSS.GLO
        if glo:
            prior(GLO_CODE_IFB(r[FREQ]), 0., 2.)
        if r[ARC] >= 0:
            if glo:
                prior(GLO_IFB(r[FREQ]), 0., 0.5)
            key = (GLO_N if glo else N)(int(r[ARC]))
            prior(key, (r[PHASE] - r[CODE]) / r[LAM], sig_amb)


def _append_projected_factors(graph, rows, base, cfg, robust, arm=None, idx=None):
    """Eliminate a shared clock independently for code and phase in each band."""
    factories = ((DoubleDifferencePseudorangeFactor, DoubleDifferenceCarrierPhaseFactor)
                 if arm is None else
                 (DoubleDifferencePseudorangeFactorArm, DoubleDifferenceCarrierPhaseFactorArm))
    for group in observation_groups(rows):
        k, system, freq = map(int, group[0, :3])
        glo = system == uGNSS.GLO
        keys = (X(k),) if arm is None else (X(k), arm)
        args = (*keys, ClockElimination.Projection, robust)
        for phase, factory in enumerate(factories):
            obs = group[group[:, ARC] >= 0] if phase else group
            if len(obs) < 2:
                continue
            factor = factory(*args)
            sigmas = obs[:, WEIGHT] * (cfg.sig_cp if phase else cfg.sig_pr)
            for r, sigma in zip(obs, sigmas):
                points = (base, r[SAT_BASE], r[SAT_ROVER])
                bias = None
                if glo:
                    bias = (GLO_IFB(freq) if phase else GLO_CODE_IFB(freq), float(r[CHANNEL]))
                if phase:
                    key = (GLO_N if glo else N)(int(r[ARC]))
                    add_phase(factor, key, r[LAM], *points, r[PHASE], sigma, bias)
                else:
                    add_code(factor, *points, r[CODE], sigma, bias)
            if idx is not None:
                idx["cp" if phase else "pr"].append((graph.size(), sigmas))
            graph.add(factor)


def build_gnss_graph(rows, dop, tow, rb, pos0, cfg):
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
    robust = gtsam.noiseModel.mEstimator.Huber.Create(HUBER_K, _SCALAR)
    _append_projected_factors(graph, rows, base, cfg, robust)
    dop_robust = gtsam.noiseModel.mEstimator.Huber.Create(_HUBER_DOP)
    for k, observations in _iter_sd_doppler_epochs(dop, n_ep):
        fac = SingleDifferenceDopplerFactor(V(k), dop_robust)
        fill_sd_doppler(fac, observations, pos0_pt, cfg.tc.dop_sigma0)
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
    return graph, init, ecef_T_nav, omega


def attach_tc_gnss(base_graph, meas, ant_ecef, ecef_T_nav, omega, cfg, robust):
    """Clone TC backbone and append GNSS PR/CP/GLO/Doppler factors."""
    rows, dop, tow, rb = meas["rows"], meas["dop"], meas["tow"], meas["rb"]
    n_ep = len(tow)
    lever, base = gtsam.Point3(*cfg.lever), gtsam.Point3(*rb)
    graph = gtsam.NonlinearFactorGraph(base_graph)

    idx = {"pr": [], "cp": [], "dop": []}
    _append_projected_factors(graph, rows, base, cfg, robust, gnss.LeverArm(lever, ecef_T_nav), idx)

    for k, observations in _iter_sd_doppler_epochs(dop, n_ep):
        idx["dop"].append(graph.size())
        fac = SingleDifferenceDopplerFactorArm(
            X(k), V(k), gnss.LeverArm(lever, gtsam.Point3(*omega[k]), ecef_T_nav),
            robust)
        fill_sd_doppler(fac, observations, ant_ecef[k], cfg.tc.dop_sigma0)
        graph.add(fac)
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
        robust = gtsam.noiseModel.mEstimator.GemanMcClure.Create(c_eff, _SCALAR)
        graph, idx = attach_tc_gnss(
            base_graph, meas, cur_ant, ecef_T_nav, omega, cfg, robust)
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
    """Undo the projection whitening to return one residual per satellite in meters."""
    def res(blocks):
        parts = [graph.at(i).unwhitenedError(values) * sigma for i, sigma in blocks]
        return np.concatenate(parts) if parts else np.empty(0)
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

"""ImuGnssTc — single-phase IMU/GNSS tightly-coupled FGO runner & epoch flow."""

import logging
from types import SimpleNamespace

import gtsam
import numpy as np
from cssrlib.gnss import time2gpst, timediff
from cssrlib.rtk import rtkpos

from . import ar as _tc_ar
from . import factors as _tc_factors
from . import slip as _tc_slip
from .config import TcConfig
from .slip import SatStateMap
from .utils import (
    as_imu_arrays,
    enu_frame,
    estimate_stationary_bias,
    euler_to_R_body2enu,
    huber_noise,
    imu_cut,
    integrate_imu_segment,
)


# ── FixedLagSmoother helpers ──────────────────────────────────────────

def update_smoother(tc, graph, values, key_idx):
    """Update FLS while keeping the previous pose/vel/bias/mount alive."""
    tc.tc_time += tc._epoch_dt
    ts = gtsam.FixedLagSmootherKeyTimestampMap()
    for key in values.keys():
        ts[key] = tc.tc_time
    if key_idx > 0:
        for symbol in (tc.Pose, tc.Vel, tc.Bias, tc.Mount):
            ts[symbol(key_idx - 1)] = tc.tc_time
    tc.isam2.update(graph, values, ts)


_log = logging.getLogger(__name__)


def _diag_std(cov):
    return np.sqrt(np.maximum(np.diag(cov), 0.0))


def _record_marginal_stds(tc, pose, key_idx, info):
    """Record marginal STDs for diagnostics / SAVE_NPZ; log & record on failure."""
    pitch, yaw = tc._last_estimate.atPoint2(tc.Mount(key_idx))
    info['mount_rpy_deg'] = np.rad2deg([0.0, pitch, yaw])
    marginal = tc.isam2.marginalCovariance
    try:
        pcov_mat = marginal(tc.Pose(key_idx))
        R_b2w = pose.rotation().matrix()
        info['pose_rot_std_deg'] = np.rad2deg(_diag_std(R_b2w @ pcov_mat[:3, :3] @ R_b2w.T))
        info['pose_pos_std'] = _diag_std(pcov_mat[3:, 3:])
        info['vel_std'] = _diag_std(marginal(tc.Vel(key_idx)))
        bstd = _diag_std(marginal(tc.Bias(key_idx)))
        info['bias_acc_std'] = bstd[:3]
        info['bias_gyro_std'] = bstd[3:]
        info['mount_std_deg'] = np.rad2deg(_diag_std(marginal(tc.Mount(key_idx))))
    except RuntimeError as ex:
        info['cov_error'] = str(ex)
        _log.warning("marginalCovariance failed at epoch %d: %s", key_idx, ex)


def _solve_isam2(tc, graph, values, key_idx, info):
    """Return the updated pose or record the smoother error."""
    try:
        update_smoother(tc, graph, values, key_idx)
        new_est = tc.isam2.calculateEstimate()
    except (RuntimeError, IndexError, ValueError) as ex:
        info['error'] = str(ex)
        return None

    pose_tc = new_est.atPose3(tc.Pose(key_idx))
    tc._last_estimate = new_est
    tc.tc_bias = new_est.atConstantBias(tc.Bias(key_idx))
    info['pose_rpy_deg'] = np.rad2deg(pose_tc.rotation().rpy())
    info['pose_enu'] = np.array(pose_tc.translation())
    info['vel_enu'] = np.asarray(new_est.atVector(tc.Vel(key_idx)), dtype=float)
    _record_marginal_stds(tc, pose_tc, key_idx, info)
    return pose_tc


# ── Epoch pipeline ────────────────────────────────────────────────────

def _decide_fix_or_flt(tc, float_antenna_ecef, n_fixed, fixed_pos, info):
    """A BIE estimate can update position without fixing any integers."""
    tc.nav.smode = 4 if n_fixed else 5
    position = float_antenna_ecef if fixed_pos is None else fixed_pos[:3]
    if n_fixed:
        info['lambda_correction'] = float(np.linalg.norm(position - float_antenna_ecef))
    return position, 'FIX' if n_fixed else 'FLT', n_fixed


def _init_pose_and_bias_epoch0(tc, obs):
    """Estimate stationary IMU bias & tilt from pre-GNSS samples and build pose0."""
    _, tow_obs = time2gpst(obs.t)
    t_imu, acc, gyro = tc.imu_data
    tc.imu_idx = int(imu_cut(t_imu, tow_obs))
    n_bias = min(3000, tc.imu_idx)
    bias_acc, bias_gyro = estimate_stationary_bias(acc[:n_bias], gyro[:n_bias])
    n_static = max(1, min(500, tc.imu_idx))
    ax, ay, az = acc[:n_static].mean(axis=0) - bias_acc
    pitch_rad = float(np.arctan2(ax, np.sqrt(ay ** 2 + az ** 2)))
    roll_rad = float(np.arctan2(ay, az))
    rot0 = gtsam.Rot3(euler_to_R_body2enu(roll_rad, pitch_rad, 0.0))

    enu0 = tc.R_enu2ecef.T @ (tc.nav.x[:3] - tc.base_ecef)
    body_enu0 = enu0 - rot0.matrix() @ tc.lever_arm
    pose0 = gtsam.Pose3(rot0, gtsam.Point3(*body_enu0))
    return pose0, gtsam.imuBias.ConstantBias(bias_acc, bias_gyro)


def _pose0_world_prior_noise(pose0, rot_sigma, yaw_sigma=np.pi, pos_sigma=1e4):
    """Build Pose(0) noise model with tilt/yaw sigmas defined in the world ENU frame."""
    R0 = pose0.rotation().matrix()
    cov_rot_body = R0.T @ np.diag([rot_sigma ** 2, rot_sigma ** 2, yaw_sigma ** 2]) @ R0
    cov_pose0 = np.eye(6) * pos_sigma ** 2
    cov_pose0[:3, :3] = 0.5 * (cov_rot_body + cov_rot_body.T)
    return gtsam.noiseModel.Gaussian.Covariance(cov_pose0)


def _setup_epoch0(tc, obs, graph, values):
    """Initialize FixedLagSmoother and add epoch-0 priors for Pose(0), Vel(0), Bias(0)."""
    pose0, tc.tc_bias = _init_pose_and_bias_epoch0(tc, obs)
    tc.imu_params = tc.cfg.imu_params()
    params = gtsam.ISAM2Params()
    params.setFactorization(tc.cfg.factorization)
    params.setRelinearizeThreshold(0.01)
    params.relinearizeSkip = 1
    tc.isam2 = gtsam.IncrementalFixedLagSmoother(tc.cfg.fls_lag, params)
    tc.tc_time = 0.0
    vel0, mount0 = np.zeros(3), np.zeros(2)
    values.insert(tc.Pose(0), pose0)
    values.insert(tc.Vel(0), vel0)
    values.insert(tc.Bias(0), tc.tc_bias)
    values.insert(tc.Mount(0), mount0)
    rot_sigma = np.deg2rad(2.0)
    graph.addPriorPose3(tc.Pose(0), pose0, _pose0_world_prior_noise(pose0, rot_sigma))
    graph.addPriorVector(tc.Vel(0), vel0, gtsam.noiseModel.Isotropic.Sigma(3, 1.0))
    # Combine accelerometer repeatability (2 mg) with gravity projected by tilt uncertainty.
    ba0_sigma = float(np.hypot(0.02, 9.81 * np.sin(rot_sigma)))
    graph.addPriorConstantBias(
        tc.Bias(0), tc.tc_bias, gtsam.noiseModel.Diagonal.Sigmas(np.repeat([ba0_sigma, 0.01], 3)))
    graph.add(gtsam.PriorFactorPoint2(
        tc.Mount(0), mount0, gtsam.noiseModel.Isotropic.Sigma(2, 0.03)))
    return pose0


def run_tc_epoch(tc, obs, obsb, dd, info):
    """Single-phase IMU/GNSS TC epoch flow."""
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    if tc.isam2 is None:
        if len(dd.sat) < 4:
            return np.array(tc.nav.x[0:3]), 'FLT', 0, info
        key_idx = info['tc_epoch'] = 0
        tc.smoother_node_idx = key_idx
        pred_pose = _setup_epoch0(tc, obs, graph, values)
        gyro_mean, estimate = None, None
    else:
        # 1. IMU preintegration & state prediction
        prev = tc.smoother_node_idx
        key_idx = tc.smoother_node_idx = prev + 1
        info['tc_epoch'] = key_idx
        _, tow_obs = time2gpst(obs.t)
        start = tc.imu_idx
        tc.imu_idx = max(start, int(imu_cut(tc.imu_data[0], tow_obs)))
        pim, n_imu, gyro_mean = integrate_imu_segment(
            tc.imu_params, tc.tc_bias, tc.imu_data, start, tc.imu_idx)
        info['n_imu'] = n_imu
        if n_imu == 0:
            return np.array(tc.nav.x[0:3]), 'FLT', 0, info

        estimate = tc.isam2.calculateEstimate()
        if not estimate.exists(tc.Pose(prev)):
            info['prev_pose_missing'] = prev
            return np.array(tc.nav.x[0:3]), 'FLT', 0, info
        if tc._pending_hold_factors:
            hold_noise = huber_noise(_tc_ar._SIGMA_HOLD_CYC)
            for key_a, key_b, b_val in tc._pending_hold_factors:
                if estimate.exists(key_a) and estimate.exists(key_b):
                    graph.add(gtsam.BetweenFactorDouble(key_a, key_b, b_val, hold_noise))
            tc._pending_hold_factors.clear()

        nav_prev = gtsam.NavState(estimate.atPose3(tc.Pose(prev)), estimate.atVector(tc.Vel(prev)))
        bias_prev = estimate.atConstantBias(tc.Bias(prev))
        pred_nav = pim.predict(nav_prev, bias_prev)
        pred_pose = pred_nav.pose()
        values.insert(tc.Pose(key_idx), pred_pose)
        values.insert(tc.Vel(key_idx), pred_nav.velocity())
        values.insert(tc.Bias(key_idx), bias_prev)
        graph.add(gtsam.CombinedImuFactor(
            tc.Pose(prev), tc.Vel(prev), tc.Pose(key_idx), tc.Vel(key_idx),
            tc.Bias(prev), tc.Bias(key_idx), pim))
        values.insert(tc.Mount(key_idx), estimate.atPoint2(tc.Mount(prev)))
        rw = float(tc.cfg.nhc_calib_rw)
        graph.add(gtsam.BetweenFactorPoint2(
            tc.Mount(prev), tc.Mount(key_idx), np.zeros(2),
            gtsam.noiseModel.Isotropic.Sigma(2, rw)))

    # 2. Cycle-slip detection & predicted antenna ECEF
    info['nsat'] = len(dd.sat)
    info['n_slip'] = _tc_slip.detect_slips_and_reset_ambiguities(tc, obs, dd.obs_sd, dd.sat, dd.iu)
    pred_ecef = tc._antenna_ecef(pred_pose)

    # 3. Measurement factors (DDPR, DDCP, SD Doppler, NHC)
    n_dd, active, cp_factors = _tc_factors.build_dd_factors(
        tc, graph, values, obs, obsb, dd, tc.Pose(key_idx), estimate)
    info['n_dd'] = n_dd
    omega = _tc_factors.unbiased_gyro(tc, gyro_mean)
    _tc_factors.add_sd_doppler_factors(tc, graph, key_idx, obs, dd, pred_ecef, omega, info)
    if tc.nhc is not None:
        graph.add(tc.nhc(tc.Pose(key_idx), tc.Vel(key_idx), tc.Mount(key_idx), omega))
        info['nhc'] = True

    # 4. Fixed-lag smoother update
    pose_tc = _solve_isam2(tc, graph, values, key_idx, info)
    if pose_tc is None:
        return np.array(tc.nav.x[:3]), 'FLT', 0, info

    # 5. Post-fit DDCP integer-jump slip check, then continuous LAMBDA AR
    flagged, reset = _tc_slip.detect_postfit_slips(tc, tc._last_estimate, cp_factors)
    info['n_postfit_slip'] = len(reset)
    float_antenna_ecef = tc._antenna_ecef(pose_tc)
    tc.nav.x[0:3] = float_antenna_ecef
    for sf in flagged:
        active.pop(sf, None)
    n_fixed, fixed_pos = _tc_ar.run_ar(tc, dd.sat, dd.el, active, tc.Pose(key_idx))

    sol, tag, n_fixed = _decide_fix_or_flt(
        tc, float_antenna_ecef, n_fixed, fixed_pos, info)
    info['bias_acc'] = tc.tc_bias.accelerometer()
    info['bias_gyro'] = tc.tc_bias.gyroscope()
    return sol, tag, n_fixed, info


class ImuGnssTc:
    """Single-phase IMU/GNSS tightly-coupled factor-graph processor."""

    Pose = staticmethod(lambda i: gtsam.symbol('P', i))
    Vel = staticmethod(lambda i: gtsam.symbol('v', i))
    Bias = staticmethod(lambda i: gtsam.symbol('b', i))
    Mount = staticmethod(lambda i=0: gtsam.symbol('m', i))
    N = staticmethod(lambda s, f, gen=0: gtsam.symbol(
        'n', int(gen) * 1000000 + int(s) * 10 + int(f)))

    @staticmethod
    def _noise1(sigma):
        return gtsam.noiseModel.Isotropic.Sigma(1, float(sigma))

    def __init__(self, nav, pos0, base_ecef, imu_data,
                 lever_arm=np.zeros(3), logfile=None, cfg=None):
        self.engine = rtkpos(nav, pos0, logfile)
        self.nav = self.engine.nav

        self.base_ecef = np.array(base_ecef)
        self.imu_data = as_imu_arrays(imu_data)
        self.lever_arm = np.array(lever_arm, dtype=float)

        self.R_enu2ecef, self.ecef_T_nav = enu_frame(self.base_ecef)
        self.base_pt = gtsam.Point3(*self.base_ecef)

        self.cfg = cfg if cfg is not None else TcConfig.from_env()
        self.nav.armode = int(self.cfg.armode)
        self.nav.elmin = np.deg2rad(float(self.cfg.elmin_deg))
        self.nav.cnr_min = float(self.cfg.cnr_min_dbhz)
        self.nav.sat_band_plan = True

        self.epoch = 0
        self.imu_idx = 0
        self.smoother_node_idx = 0

        self._sat_states = SatStateMap()
        self._pending_hold_factors = []

        self.isam2 = None
        self.imu_params = None
        self.tc_bias = None
        self.nhc = _tc_factors.nhc_factory(self.cfg)
        self._last_obs_t = None
        self._epoch_dt = 0.2

    def _update_epoch_dt(self, obs):
        if self._last_obs_t is not None:
            try:
                dt = float(timediff(obs.t, self._last_obs_t))
                if dt > 0:
                    self._epoch_dt = dt
            except (TypeError, ValueError):
                pass
        self._last_obs_t = obs.t

    def _antenna_ecef(self, pose):
        body = self.R_enu2ecef @ pose.translation() + self.base_ecef
        return body + self.ecef_T_nav.compose(pose).rotation().matrix() @ self.lever_arm

    def process(self, obs, obsb=None, rs=None, vs=None, rsb=None,
                sat=None, el=None, iu=None, obs_sd=None, ir_map=None):
        self._update_epoch_dt(obs)
        if rs is not None:
            # Preserve the public precomputed-input path with aligned base rows.
            ir = [(ir_map or {}).get(s) for s in sat]
            dd = SimpleNamespace(rs=rs, vs=vs, rsb=rsb, sat=sat, el=el, iu=iu, ir=ir, obs_sd=obs_sd)
        else:
            if self.isam2 is None:
                self.nav.t = obs.t
            dd = self.engine.prepare_double_difference_measurements(
                obs, obsb, pos_pred=self.nav.x[:3].copy()) if obsb is not None else None
            if dd is None or len(dd.iu) < 4:
                dd = SimpleNamespace(sat=(), iu=(), el=(), obs_sd=None)

        res = run_tc_epoch(self, obs, obsb, dd, {'tc_epoch': self.smoother_node_idx})
        self.epoch += 1
        self.nav.t = obs.t
        return res

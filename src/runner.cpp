#include "gnss_fgo/runner.hpp"

#include "gnss_fgo/ar.hpp"
#include "gnss_fgo/factors.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/timescale.hpp"

#include <gtsam/nonlinear/ISAM2Params.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <unordered_map>

namespace gnss_fgo {

namespace {

constexpr double kRad2Deg = cssrlib::core::R2D;
constexpr double kDeg2Rad = cssrlib::core::D2R;

void update_smoother(ImuGnssTc& tc,
                     const gtsam::NonlinearFactorGraph& graph,
                     const gtsam::Values& values,
                     int key_idx) {
    tc.tc_time += tc.epoch_dt();
    gtsam::FixedLagSmoother::KeyTimestampMap ts;
    const double t = tc.tc_time;
    ts[ImuGnssTc::Pose(key_idx)] = t;
    ts[ImuGnssTc::Vel(key_idx)] = t;
    ts[ImuGnssTc::Bias(key_idx)] = t;
    if (key_idx > 0) {
        ts[ImuGnssTc::Pose(key_idx - 1)] = t;
        ts[ImuGnssTc::Vel(key_idx - 1)] = t;
        ts[ImuGnssTc::Bias(key_idx - 1)] = t;
        ts[ImuGnssTc::Mount(key_idx - 1)] = t;
    }
    for (const auto& kv : values) {
        ts[kv.key] = t;
    }
    tc.isam2->update(graph, values, ts);
}

void record_marginal_stds(ImuGnssTc& tc,
                          const gtsam::Values& new_est,
                          int key_idx,
                          EpochInfo& info) {
    info.mount_rpy_deg = new_est.at<gtsam::Rot3>(ImuGnssTc::Mount(key_idx)).rpy() * kRad2Deg;
    try {
        const Eigen::MatrixXd pcov_mat = tc.isam2->marginalCovariance(ImuGnssTc::Pose(key_idx));
        const Eigen::Matrix3d R_b2w =
            new_est.at<gtsam::Pose3>(ImuGnssTc::Pose(key_idx)).rotation().matrix();
        const Eigen::Matrix3d rot_cov_w = R_b2w * pcov_mat.block<3, 3>(0, 0) * R_b2w.transpose();
        info.pose_rot_std_deg =
            rot_cov_w.diagonal().cwiseMax(0.0).cwiseSqrt() * kRad2Deg;
        info.pose_pos_std =
            pcov_mat.block<3, 3>(3, 3).diagonal().cwiseMax(0.0).cwiseSqrt();

        const Eigen::Vector3d vcov =
            tc.isam2->marginalCovariance(ImuGnssTc::Vel(key_idx)).diagonal();
        info.vel_std = vcov.cwiseMax(0.0).cwiseSqrt();

        const Eigen::Matrix<double, 6, 1> bcov =
            tc.isam2->marginalCovariance(ImuGnssTc::Bias(key_idx)).diagonal();
        info.bias_acc_std = bcov.head<3>().cwiseMax(0.0).cwiseSqrt();
        info.bias_gyro_std = bcov.tail<3>().cwiseMax(0.0).cwiseSqrt();

        const Eigen::Vector3d mcov =
            tc.isam2->marginalCovariance(ImuGnssTc::Mount(key_idx)).diagonal();
        info.mount_std_deg = mcov.cwiseMax(0.0).cwiseSqrt() * kRad2Deg;
    } catch (const std::exception& ex) {
        info.cov_error = ex.what();
    }
}

gtsam::SharedNoiseModel pose0_world_prior_noise(const gtsam::Pose3& pose0,
                                                double rot_sigma,
                                                double yaw_sigma = M_PI,
                                                double pos_sigma = 1e4) {
    const Eigen::Matrix3d R0 = pose0.rotation().matrix();
    Eigen::Matrix3d D_rot = Eigen::Matrix3d::Zero();
    D_rot(0, 0) = rot_sigma * rot_sigma;
    D_rot(1, 1) = rot_sigma * rot_sigma;
    D_rot(2, 2) = yaw_sigma * yaw_sigma;
    Eigen::Matrix3d cov_rot_body = R0.transpose() * D_rot * R0;
    cov_rot_body = 0.5 * (cov_rot_body + cov_rot_body.transpose());

    Eigen::Matrix<double, 6, 6> cov_pose0 = Eigen::Matrix<double, 6, 6>::Zero();
    cov_pose0.block<3, 3>(0, 0) = cov_rot_body;
    cov_pose0(3, 3) = pos_sigma * pos_sigma;
    cov_pose0(4, 4) = pos_sigma * pos_sigma;
    cov_pose0(5, 5) = pos_sigma * pos_sigma;
    return gtsam::noiseModel::Gaussian::Covariance(cov_pose0);
}

std::pair<gtsam::Pose3, gtsam::imuBias::ConstantBias> init_pose_and_bias_epoch0(
    ImuGnssTc& tc,
    const cssrlib::domain::Obs& obs,
    const Eigen::Vector3d& init_ecef,
    const Eigen::Matrix3d& R_enu2ecef) {
    const auto [week, tow_obs] = cssrlib::domain::time2gpst(obs.t);
    (void)week;
    const auto& t_imu = tc.imu_data.tow;
    auto it = std::upper_bound(
        t_imu.begin() + static_cast<std::ptrdiff_t>(tc.imu_idx),
        t_imu.end(), tow_obs + 1e-6);
    tc.imu_idx = static_cast<std::size_t>(it - t_imu.begin());

    const auto [bias_acc, bias_gyro] =
        estimate_stationary_bias(tc.imu_data, std::min<std::size_t>(3000, tc.imu_idx));
    const gtsam::imuBias::ConstantBias bias0(bias_acc, bias_gyro);
    tc.tc_bias = bias0;
    tc.has_bias_ = true;

    const std::size_t n_static = std::max<std::size_t>(
        1, std::min<std::size_t>({500, tc.imu_idx, tc.imu_data.size()}));
    const Eigen::Vector3d acc_avg =
        (tc.imu_data.size() > 0)
            ? tc.imu_data.acc.topRows(static_cast<Eigen::Index>(n_static)).colwise().mean().transpose()
            : Eigen::Vector3d(0.0, 0.0, 9.81);
    const Eigen::Vector3d acc_tilt = acc_avg - bias_acc;
    const double pitch_rad =
        std::atan2(acc_tilt[0], std::hypot(acc_tilt[1], acc_tilt[2]));
    const double roll_rad = std::atan2(acc_tilt[1], acc_tilt[2]);
    const gtsam::Rot3 rot0(euler_to_R_body2enu(roll_rad, pitch_rad, 0.0));

    const Eigen::Vector3d enu0 = R_enu2ecef.transpose() * (init_ecef - tc.base_ecef);
    const Eigen::Vector3d body_enu0 = enu0 - rot0.matrix() * tc.lever_arm;
    const gtsam::Pose3 pose0(rot0, gtsam::Point3(body_enu0));
    return {pose0, bias0};
}

gtsam::NavState setup_epoch0(ImuGnssTc& tc,
                             const cssrlib::domain::Obs& obs,
                             const Eigen::Vector3d& init_ecef,
                             const Eigen::Matrix3d& R_enu2ecef,
                             gtsam::NonlinearFactorGraph& graph,
                             gtsam::Values& values) {
    const auto [pose0, bias0] =
        init_pose_and_bias_epoch0(tc, obs, init_ecef, R_enu2ecef);
    tc.imu_params = make_imu_params(
        tc.cfg.acc_noise, tc.cfg.gyro_noise,
        tc.cfg.acc_bias_rw, tc.cfg.gyro_bias_rw);
    tc.lever_arm_tc = gtsam::Point3(tc.lever_arm);

    gtsam::ISAM2Params params;
    params.setFactorization("QR");
    params.relinearizeThreshold = 0.01;
    params.relinearizeSkip = 1;
    tc.isam2 = std::make_unique<gtsam::IncrementalFixedLagSmoother>(tc.cfg.fls_lag, params);
    tc.tc_time = 0.0;
    tc.smoother_node_idx = 0;

    values.insert(ImuGnssTc::Pose(0), pose0);
    values.insert(ImuGnssTc::Vel(0), gtsam::Vector3(0.0, 0.0, 0.0));
    values.insert(ImuGnssTc::Bias(0), bias0);

    const double rot_sigma = 2.0 * kDeg2Rad;
    graph.addPrior<gtsam::Pose3>(
        ImuGnssTc::Pose(0), pose0, pose0_world_prior_noise(pose0, rot_sigma));
    graph.addPrior<gtsam::Vector3>(
        ImuGnssTc::Vel(0), gtsam::Vector3(0.0, 0.0, 0.0),
        gtsam::noiseModel::Isotropic::Sigma(3, 1.0));

    const double ba0_sigma = std::hypot(0.02, 9.81 * std::sin(rot_sigma));
    Eigen::Matrix<double, 6, 1> bias_sig;
    bias_sig << ba0_sigma, ba0_sigma, ba0_sigma, 0.01, 0.01, 0.01;
    graph.addPrior<gtsam::imuBias::ConstantBias>(
        ImuGnssTc::Bias(0), bias0,
        gtsam::noiseModel::Diagonal::Sigmas(bias_sig));

    const gtsam::Rot3 mount0 = gtsam::Rot3::Identity();
    values.insert(ImuGnssTc::Mount(0), mount0);
    graph.emplace_shared<gtsam::PriorFactor<gtsam::Rot3>>(
        ImuGnssTc::Mount(0), mount0,
        gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(0.005, 0.03, 0.03)));

    return gtsam::NavState(pose0, Eigen::Vector3d::Zero());
}

}  // namespace

ImuGnssTc::ImuGnssTc(cssrlib::domain::Nav& nav_in,
                     const Eigen::Vector3d& pos0,
                     const Eigen::Vector3d& base_ecef_in,
                     const ImuData& imu_data_in,
                     const Eigen::Vector3d& lever_arm_in,
                     const TcConfig& cfg_in)
    : nav(nav_in),
      engine(nav_in, pos0, ""),
      base_ecef(base_ecef_in),
      imu_data(imu_data_in),
      lever_arm(lever_arm_in),
      base_pt(base_ecef_in),
      cfg(cfg_in) {
    auto [Rm, eT] = enu_frame(base_ecef);
    R_enu2ecef = Rm;
    ecef_T_nav = eT;
    nhc_lever_ = parse_vec3(cfg.nhc_lever, Eigen::Vector3d::Zero());
    apply_nav_config();
}

void ImuGnssTc::apply_nav_config() {
    nav.cfg.armode = cfg.armode;
    nav.cfg.elmin = cfg.elmin_deg * kDeg2Rad;
    nav.cfg.cnr_min = cfg.cnr_min_dbhz;
    nav.cfg.sat_band_plan = true;
}

void ImuGnssTc::update_epoch_dt(const cssrlib::domain::Obs& obs) {
    if (last_obs_t_.has_value()) {
        const double dt = cssrlib::domain::timediff(obs.t, *last_obs_t_);
        if (dt > 0.0) epoch_dt_ = dt;
    }
    last_obs_t_ = obs.t;
}

Eigen::Vector3d ImuGnssTc::antenna_ecef(const gtsam::Pose3& pose,
                                        const Eigen::Vector3d& ecef_body) const {
    const Eigen::Vector3d lever_arr(lever_arm_tc.x(), lever_arm_tc.y(), lever_arm_tc.z());
    if (lever_arr.norm() == 0.0) return ecef_body;
    const Eigen::Matrix3d R_body = ecef_T_nav.compose(pose).rotation().matrix();
    return ecef_body + R_body * lever_arr;
}

EpochResult ImuGnssTc::process(const cssrlib::domain::Obs& obs,
                               const cssrlib::domain::Obs* obsb) {
    update_epoch_dt(obs);
    if (isam2 == nullptr) {
        nav.rcv.t = obs.t;
    }

    std::optional<cssrlib::engine::DDMeasurements> prep;
    if (obsb != nullptr) {
        const Eigen::Vector3d pos_pred = nav.flt.x.head<3>();
        prep = engine.prepare_double_difference_measurements(obs, *obsb, &pos_pred);
    }

    const bool has_prep = (prep.has_value() && prep->iu.size() >= 4);
    const std::vector<int> empty_int;
    const Eigen::VectorXd empty_vec;
    const Eigen::MatrixXd empty_mat;

    const std::vector<int>& sat = has_prep ? prep->sat : empty_int;
    const std::vector<int>& iu = has_prep ? prep->iu : empty_int;
    const Eigen::VectorXd& el = has_prep ? prep->el : empty_vec;
    const Eigen::MatrixXd& rs = has_prep ? prep->rs : empty_mat;
    const Eigen::MatrixXd& vs = has_prep ? prep->vs : empty_mat;
    const Eigen::MatrixXd& rsb = has_prep ? prep->rsb : empty_mat;
    const cssrlib::domain::Obs* obs_sd = has_prep ? &prep->obs_sd : nullptr;

    std::unordered_map<int, int> ir_map;
    if (has_prep && obsb != nullptr) {
        ir_map.reserve(obsb->sat.size());
        for (std::size_t i = 0; i < obsb->sat.size(); ++i) {
            ir_map[obsb->sat[i]] = static_cast<int>(i);
        }
    }

    const int ns = static_cast<int>(sat.size());
    const Eigen::Vector3d init_ecef = nav.flt.x.head<3>();
    EpochResult out;
    out.sol_ecef = init_ecef;
    out.tag = "FLT";
    out.info.tc_epoch = smoother_node_idx;

    gtsam::NonlinearFactorGraph graph;
    gtsam::Values values;
    int key_idx = 0;
    gtsam::NavState pred_nav;
    std::optional<Eigen::Vector3d> gyro_mean;
    std::optional<gtsam::Values> estimate;

    if (isam2 == nullptr) {
        if (ns < 4) {
            ++epoch;
            nav.rcv.t = obs.t;
            return out;
        }
        key_idx = 0;
        out.info.tc_epoch = 0;
        pred_nav = setup_epoch0(*this, obs, init_ecef, R_enu2ecef, graph, values);
    } else {
        smoother_node_idx += 1;
        key_idx = smoother_node_idx;
        out.info.tc_epoch = key_idx;
        const auto [week, tow_obs] = cssrlib::domain::time2gpst(obs.t);
        (void)week;

        auto seg = build_imu_preintegration(
            imu_params, tc_bias, imu_data, imu_idx, tow_obs);
        imu_idx = seg.new_idx;
        out.info.n_imu = seg.count;
        gyro_mean = seg.gyro_mean;
        if (seg.count == 0) {
            ++epoch;
            nav.rcv.t = obs.t;
            return out;
        }

        estimate = isam2->calculateEstimate();
        if (!estimate->exists(Pose(key_idx - 1))) {
            out.info.prev_pose_missing = key_idx - 1;
            ++epoch;
            nav.rcv.t = obs.t;
            return out;
        }

        if (!pending_hold_factors_.empty()) {
            auto hold_noise = huber_noise(kSigmaHoldCyc);
            for (const auto& hf : pending_hold_factors_) {
                if (estimate->exists(hf.kt) && estimate->exists(hf.kr)) {
                    graph.emplace_shared<gtsam::BetweenFactor<double>>(
                        hf.kt, hf.kr, hf.b_val, hold_noise);
                }
            }
            pending_hold_factors_.clear();
        }

        const gtsam::Pose3 pose_prev = estimate->at<gtsam::Pose3>(Pose(key_idx - 1));
        const Eigen::Vector3d vel_prev = estimate->at<Eigen::Vector3d>(Vel(key_idx - 1));
        const gtsam::imuBias::ConstantBias bias_prev =
            estimate->at<gtsam::imuBias::ConstantBias>(Bias(key_idx - 1));
        pred_nav = seg.pim.predict(gtsam::NavState(pose_prev, vel_prev), bias_prev);

        values.insert(Pose(key_idx), pred_nav.pose());
        values.insert(Vel(key_idx), pred_nav.velocity());
        values.insert(Bias(key_idx), bias_prev);
        graph.emplace_shared<gtsam::CombinedImuFactor>(
            Pose(key_idx - 1), Vel(key_idx - 1),
            Pose(key_idx), Vel(key_idx),
            Bias(key_idx - 1), Bias(key_idx), seg.pim);

        const gtsam::Rot3 mount_prev = estimate->at<gtsam::Rot3>(Mount(key_idx - 1));
        values.insert(Mount(key_idx), mount_prev);
        const double rw = cfg.nhc_calib_rw;
        graph.emplace_shared<gtsam::BetweenFactor<gtsam::Rot3>>(
            Mount(key_idx - 1), Mount(key_idx), gtsam::Rot3::Identity(),
            gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(1e-6, rw, rw)));
    }

    // 2. Cycle-slip detection & predicted antenna ECEF
    out.info.nsat = ns;
    const auto [n_reset, _reset_keys] =
        detect_slips_and_reset_ambiguities(*this, obs, obs_sd, sat, iu);
    (void)_reset_keys;
    out.info.n_slip = n_reset;

    const Eigen::Vector3d pred_enu(
        pred_nav.pose().translation().x(),
        pred_nav.pose().translation().y(),
        pred_nav.pose().translation().z());
    const Eigen::Vector3d pred_ecef =
        antenna_ecef(pred_nav.pose(), R_enu2ecef * pred_enu + base_ecef);

    // 3. Measurement factors (DDPR, DDCP, SD Doppler, NHC)
    const Eigen::VectorXd snr_per_sat = max_snr_per_sat(obs, iu, nav.cfg.nf);
    const DdBuildResult dd_res = build_dd_factors(
        *this, graph, values, obs, obsb, obs_sd,
        rs, rsb, sat, el, iu, ir_map,
        Pose(key_idx), lever_arm_tc,
        estimate.has_value() ? &(*estimate) : nullptr,
        &snr_per_sat);
    out.info.n_dd = dd_res.n_dd;

    add_sd_doppler_factors(
        *this, graph, key_idx, obs, obs_sd, rs, vs, sat, el, iu,
        pred_ecef, gyro_mean, out.info);
    if (add_nhc_factor(*this, graph, key_idx, gyro_mean)) {
        out.info.nhc = true;
    }

    // 4. Fixed-lag smoother update
    gtsam::Values new_est;
    try {
        update_smoother(*this, graph, values, key_idx);
        new_est = isam2->calculateEstimate();
    } catch (const std::exception& ex) {
        out.info.error = ex.what();
        ++epoch;
        nav.rcv.t = obs.t;
        return out;
    }

    const gtsam::Pose3 pose_tc = new_est.at<gtsam::Pose3>(Pose(key_idx));
    last_estimate = new_est;
    tc_bias = new_est.at<gtsam::imuBias::ConstantBias>(Bias(key_idx));
    has_bias_ = true;
    const Eigen::Vector3d enu_tc(
        pose_tc.translation().x(), pose_tc.translation().y(), pose_tc.translation().z());
    const Eigen::Vector3d ecef_tc = R_enu2ecef * enu_tc + base_ecef;

    out.info.pose_rpy_deg = pose_tc.rotation().rpy() * kRad2Deg;
    out.info.pose_enu = enu_tc;
    out.info.vel_enu = new_est.at<Eigen::Vector3d>(Vel(key_idx));
    record_marginal_stds(*this, new_est, key_idx, out.info);

    // 5. Post-fit DDCP integer-jump slip check, then continuous LAMBDA AR
    const auto [flagged, reset_pf] =
        detect_postfit_slips(*this, *last_estimate, last_cp_factors_);
    out.info.n_postfit_slip = static_cast<int>(reset_pf.size());
    nav.rcv.smode = 5;
    const Eigen::Vector3d float_antenna_ecef = antenna_ecef(pose_tc, ecef_tc);
    nav.flt.x.head<3>() = float_antenna_ecef;

    std::map<int, double> sat_res;
    for (const auto& rec : last_cp_factors_) {
        if (!rec.factor) continue;
        try {
            const gtsam::Vector v = rec.factor->unwhitenedError(*last_estimate);
            if (v.size() >= 1 && std::isfinite(v[0])) {
                const double err = std::abs(v[0]);
                auto it = sat_res.find(rec.tgt_sat);
                if (it == sat_res.end() || err > it->second) {
                    sat_res[rec.tgt_sat] = err;
                }
            }
        } catch (...) {
            continue;
        }
    }

    std::map<SatFreq, gtsam::Key> amb_dict;
    for (const auto& [k, v] : sat_states_.amb_keys_dict()) {
        if (flagged.find(k) == flagged.end()) amb_dict[k] = v;
    }
    std::set<SatFreq> vis_clean;
    for (const auto& sf : dd_res.visible_sat_freqs) {
        if (flagged.find(sf) == flagged.end()) vis_clean.insert(sf);
    }

    const auto [n_fixed, fixed_pos] = run_ar(
        *this, sat, el, amb_dict, Pose(key_idx),
        &snr_per_sat, vis_clean, dd_res.seeded_sat_freqs, sat_res);

    if (nav.rcv.smode == 4 && fixed_pos.has_value()) {
        out.info.lambda_correction = (*fixed_pos - float_antenna_ecef).norm();
        out.sol_ecef = *fixed_pos;
        out.tag = "FIX";
        out.n_fixed = n_fixed;
    } else {
        out.sol_ecef = float_antenna_ecef;
        out.tag = "FLT";
        out.n_fixed = n_fixed;
    }
    out.info.bias_acc = tc_bias.accelerometer();
    out.info.bias_gyro = tc_bias.gyroscope();

    ++epoch;
    nav.rcv.t = obs.t;
    return out;
}

}  // namespace gnss_fgo

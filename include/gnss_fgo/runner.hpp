#pragma once

#include "gnss_fgo/config.hpp"
#include "gnss_fgo/slip.hpp"
#include "gnss_fgo/utils.hpp"
#include "cssrlib/domain/structs.hpp"
#include "cssrlib/engine/rtk.hpp"

#include <Eigen/Dense>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Key.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/nonlinear/IncrementalFixedLagSmoother.h>
#include <gtsam/nonlinear/Values.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace gnss_fgo {

struct HoldFactorSpec {
    gtsam::Key kt;
    gtsam::Key kr;
    double b_val = 0.0;
};

struct EpochInfo {
    int tc_epoch = 0;
    int nsat = 0;
    int n_imu = 0;
    int n_slip = 0;
    int n_dd = 0;
    int n_postfit_slip = 0;
    int doppler_sd_n = 0;
    int doppler_sd_ref = 0;
    bool nhc = false;
    std::optional<int> prev_pose_missing;
    std::string error;
    std::string cov_error;
    std::optional<double> lambda_correction;
    std::optional<Eigen::Vector3d> bias_acc;
    std::optional<Eigen::Vector3d> bias_gyro;
    std::optional<Eigen::Vector3d> pose_enu;
    std::optional<Eigen::Vector3d> vel_enu;
    std::optional<Eigen::Vector3d> pose_rpy_deg;
    std::optional<Eigen::Vector3d> mount_rpy_deg;
    std::optional<Eigen::Vector3d> pose_rot_std_deg;
    std::optional<Eigen::Vector3d> pose_pos_std;
    std::optional<Eigen::Vector3d> vel_std;
    std::optional<Eigen::Vector3d> bias_acc_std;
    std::optional<Eigen::Vector3d> bias_gyro_std;
    std::optional<Eigen::Vector3d> mount_std_deg;
};

struct EpochResult {
    Eigen::Vector3d sol_ecef = Eigen::Vector3d::Zero();
    std::string tag = "FLT";
    int n_fixed = 0;
    EpochInfo info;
};

class ImuGnssTc {
public:
    static gtsam::Key Pose(int i) { return gtsam::Symbol('P', static_cast<std::uint64_t>(i)); }
    static gtsam::Key Vel(int i) { return gtsam::Symbol('v', static_cast<std::uint64_t>(i)); }
    static gtsam::Key Bias(int i) { return gtsam::Symbol('b', static_cast<std::uint64_t>(i)); }
    static gtsam::Key Mount(int i = 0) { return gtsam::Symbol('m', static_cast<std::uint64_t>(i)); }
    static gtsam::Key N(int s, int f, int gen = 0) {
        return gtsam::Symbol(
            'n', static_cast<std::uint64_t>(gen) * 1000000ULL +
                     static_cast<std::uint64_t>(s) * 10ULL +
                     static_cast<std::uint64_t>(f));
    }

    static gtsam::SharedNoiseModel noise1(double sigma) {
        return gtsam::noiseModel::Isotropic::Sigma(1, sigma);
    }

    ImuGnssTc(cssrlib::domain::Nav& nav_in,
              const Eigen::Vector3d& pos0,
              const Eigen::Vector3d& base_ecef_in,
              const ImuData& imu_data_in,
              const Eigen::Vector3d& lever_arm_in = Eigen::Vector3d::Zero(),
              const TcConfig& cfg_in = TcConfig::from_env());

    EpochResult process(const cssrlib::domain::Obs& obs,
                        const cssrlib::domain::Obs* obsb = nullptr);

    Eigen::Vector3d antenna_ecef(const gtsam::Pose3& pose,
                                 const Eigen::Vector3d& ecef_body) const;

    SatStateMap& sat_states() { return sat_states_; }
    const SatStateMap& sat_states() const { return sat_states_; }
    std::vector<CpFactorRecord>& last_cp_factors() { return last_cp_factors_; }
    const std::vector<CpFactorRecord>& last_cp_factors() const { return last_cp_factors_; }
    std::vector<HoldFactorSpec>& pending_hold_factors() { return pending_hold_factors_; }
    const Eigen::Vector3d& nhc_lever() const { return nhc_lever_; }
    double epoch_dt() const { return epoch_dt_; }
    bool has_bias() const { return has_bias_; }

    // Public state (mirrors Python ImuGnssTc attributes for clean helper access)
    cssrlib::domain::Nav& nav;
    cssrlib::engine::rtkpos engine;
    Eigen::Vector3d base_ecef;
    const ImuData& imu_data;
    Eigen::Vector3d lever_arm;
    Eigen::Matrix3d R_enu2ecef;
    gtsam::Pose3 ecef_T_nav;
    gtsam::Point3 base_pt;
    TcConfig cfg;

    int epoch = 0;
    std::size_t imu_idx = 0;
    int smoother_node_idx = 0;
    double tc_time = 0.0;

    std::unique_ptr<gtsam::IncrementalFixedLagSmoother> isam2;
    std::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params> imu_params;
    gtsam::imuBias::ConstantBias tc_bias;
    bool has_bias_ = false;
    gtsam::Point3 lever_arm_tc{0.0, 0.0, 0.0};
    std::optional<gtsam::Values> last_estimate;

private:
    void apply_nav_config();
    void update_epoch_dt(const cssrlib::domain::Obs& obs);

    SatStateMap sat_states_;
    std::vector<CpFactorRecord> last_cp_factors_;
    std::vector<HoldFactorSpec> pending_hold_factors_;
    Eigen::Vector3d nhc_lever_ = Eigen::Vector3d::Zero();
    std::optional<cssrlib::domain::gtime_t> last_obs_t_;
    double epoch_dt_ = 0.2;
};

}  // namespace gnss_fgo

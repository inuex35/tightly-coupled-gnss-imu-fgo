#pragma once

#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/structs.hpp"

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/ImuBias.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace gnss_fgo {

inline constexpr double kHuberK = 1.345;
inline constexpr double kCauchyK = 2.385;
inline constexpr double kGloPrEfact = 1.5;

struct ImuData {
    std::vector<double> tow;
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> acc;
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> gyro;

    std::size_t size() const { return tow.size(); }
};

/// Parse PPC-Dataset IMU CSV (col 0 = tow, cols 2..4 = acc [m/s^2], cols 5..7 = gyro [deg/s -> rad/s]).
ImuData load_imu_csv(const std::string& path);

/// Parse "x,y,z" comma-separated 3-vector string.
Eigen::Vector3d parse_vec3(const std::string& s,
                           const Eigen::Vector3d& fallback = Eigen::Vector3d::Zero());

/// Build ENU-to-ECEF rotation matrix and Pose3 ecef_T_nav at base_ecef.
std::pair<Eigen::Matrix3d, gtsam::Pose3> enu_frame(const Eigen::Vector3d& base_ecef);

/// Reference NED/FRD Euler angles -> internal FLU body-to-ENU matrix.
Eigen::Matrix3d euler_to_R_body2enu(double roll, double pitch, double heading);

/// Build GTSAM PreintegratedCombinedMeasurements::Params for ENU (Z-up, g=9.81).
std::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params> make_imu_params(
    double accel_noise,
    double gyro_noise,
    double accel_bias_sigma,
    double gyro_bias_sigma,
    double integ_cov = 1e-3,
    double gravity = 9.81);

struct ImuSegmentResult {
    gtsam::PreintegratedCombinedMeasurements pim;
    int count = 0;
    Eigen::Vector3d gyro_mean = Eigen::Vector3d::Zero();
    std::size_t new_idx = 0;
};

/// Preintegrate IMU samples up to target_tow starting from imu_idx.
ImuSegmentResult build_imu_preintegration(
    const std::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params>& imu_params,
    const gtsam::imuBias::ConstantBias& bias,
    const ImuData& imu,
    std::size_t imu_idx,
    double target_tow,
    double dt_default = 0.01);

/// Coarse stationary-IMU bias estimation over the first n_max samples.
std::pair<Eigen::Vector3d, Eigen::Vector3d> estimate_stationary_bias(
    const ImuData& imu,
    std::size_t n_max,
    std::size_t n_min = 100,
    double g_expected = 9.81);

/// 1-D Huber robust noise model.
gtsam::SharedNoiseModel huber_noise(double sigma, double k = kHuberK);

/// 1-D Cauchy robust noise model.
gtsam::SharedNoiseModel cauchy_noise(double sigma, double k = kCauchyK);

/// Carrier wavelengths [m/cycle] for satellite `sat` from `obs_sd.sig`.
std::vector<double> get_wavelengths(const cssrlib::domain::Obs& obs_sd,
                                    int sat,
                                    const std::unordered_map<int, int>& glo_ch);

/// GLONASS FDMA channel number k (0 if unknown / non-GLONASS).
int glo_channel(const std::unordered_map<int, int>& glo_ch, int sat);

}  // namespace gnss_fgo

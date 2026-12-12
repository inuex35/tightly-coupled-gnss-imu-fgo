#include "gnss_fgo/utils.hpp"

#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/sat.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace gnss_fgo {

namespace {

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (start <= line.size()) {
        const std::size_t comma = line.find(',', start);
        if (comma == std::string::npos) {
            fields.emplace_back(line.substr(start));
            break;
        }
        fields.emplace_back(line.substr(start, comma - start));
        start = comma + 1;
    }
    return fields;
}

}  // namespace

ImuData load_imu_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open IMU CSV: " + path);
    }

    std::string header_line;
    if (!std::getline(in, header_line)) {
        return ImuData{};
    }

    std::vector<double> tow_v;
    std::vector<Eigen::Vector3d> acc_v;
    std::vector<Eigen::Vector3d> gyro_v;
    tow_v.reserve(100000);
    acc_v.reserve(100000);
    gyro_v.reserve(100000);

    constexpr double kDeg2Rad = cssrlib::core::D2R;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const auto f = split_csv_line(line);
        if (f.size() < 8) continue;
        tow_v.push_back(std::stod(f[0]));
        acc_v.emplace_back(std::stod(f[2]), std::stod(f[3]), std::stod(f[4]));
        gyro_v.emplace_back(std::stod(f[5]) * kDeg2Rad,
                            std::stod(f[6]) * kDeg2Rad,
                            std::stod(f[7]) * kDeg2Rad);
    }

    ImuData out;
    const std::size_t n = tow_v.size();
    out.tow = std::move(tow_v);
    out.acc.resize(static_cast<Eigen::Index>(n), 3);
    out.gyro.resize(static_cast<Eigen::Index>(n), 3);
    for (std::size_t i = 0; i < n; ++i) {
        out.acc.row(static_cast<Eigen::Index>(i)) = acc_v[i].transpose();
        out.gyro.row(static_cast<Eigen::Index>(i)) = gyro_v[i].transpose();
    }
    return out;
}

Eigen::Vector3d parse_vec3(const std::string& s, const Eigen::Vector3d& fallback) {
    const auto parts = split_csv_line(s);
    if (parts.size() != 3) return fallback;
    try {
        return Eigen::Vector3d(std::stod(parts[0]), std::stod(parts[1]), std::stod(parts[2]));
    } catch (...) {
        return fallback;
    }
}

std::pair<Eigen::Matrix3d, gtsam::Pose3> enu_frame(const Eigen::Vector3d& base_ecef) {
    const Eigen::Vector3d llh = cssrlib::domain::ecef2pos(base_ecef);
    const double lat = llh[0], lon = llh[1];
    const double sl = std::sin(lat), cl = std::cos(lat);
    const double sn = std::sin(lon), cn = std::cos(lon);
    Eigen::Matrix3d Rm;
    Rm << -sn, -sl * cn, cl * cn,
           cn, -sl * sn, cl * sn,
          0.0,       cl,      sl;
    return {Rm, gtsam::Pose3(gtsam::Rot3(Rm), gtsam::Point3(base_ecef))};
}

Eigen::Matrix3d euler_to_R_body2enu(double roll, double pitch, double heading) {
    const double cr = std::cos(roll), sr = std::sin(roll);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const double ch = std::cos(heading), sh = std::sin(heading);
    Eigen::Matrix3d R_ned2body;
    R_ned2body << cp * ch, cp * sh, -sp,
                  sr * sp * ch - cr * sh, sr * sp * sh + cr * ch, sr * cp,
                  cr * sp * ch + sr * sh, cr * sp * sh - sr * ch, cr * cp;
    Eigen::Matrix3d R_ned2enu;
    R_ned2enu << 0.0, 1.0,  0.0,
                 1.0, 0.0,  0.0,
                 0.0, 0.0, -1.0;
    Eigen::Matrix3d R_flu2frd;
    R_flu2frd << 1.0,  0.0,  0.0,
                 0.0, -1.0,  0.0,
                 0.0,  0.0, -1.0;
    return R_ned2enu * R_ned2body.transpose() * R_flu2frd;
}

std::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params> make_imu_params(
    double accel_noise,
    double gyro_noise,
    double accel_bias_sigma,
    double gyro_bias_sigma,
    double integ_cov,
    double gravity) {
    auto p = gtsam::PreintegratedCombinedMeasurements::Params::MakeSharedU(gravity);
    p->setBodyPSensor(gtsam::Pose3(gtsam::Rot3::Identity(), gtsam::Point3(0.0, 0.0, 0.0)));
    p->setAccelerometerCovariance(Eigen::Matrix3d::Identity() * (accel_noise * accel_noise));
    p->setGyroscopeCovariance(Eigen::Matrix3d::Identity() * (gyro_noise * gyro_noise));
    p->setIntegrationCovariance(Eigen::Matrix3d::Identity() * integ_cov);
    p->setBiasAccCovariance(Eigen::Matrix3d::Identity() * (accel_bias_sigma * accel_bias_sigma));
    p->setBiasOmegaCovariance(Eigen::Matrix3d::Identity() * (gyro_bias_sigma * gyro_bias_sigma));
    return p;
}

ImuSegmentResult build_imu_preintegration(
    const std::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params>& imu_params,
    const gtsam::imuBias::ConstantBias& bias,
    const ImuData& imu,
    std::size_t imu_idx,
    double target_tow,
    double dt_default) {
    gtsam::PreintegratedCombinedMeasurements pim(imu_params, bias);
    const std::size_t n_total = imu.size();
    auto it = std::upper_bound(imu.tow.begin() + static_cast<std::ptrdiff_t>(imu_idx),
                               imu.tow.end(), target_tow + 1e-6);
    const std::size_t end_idx = static_cast<std::size_t>(it - imu.tow.begin());

    int count = 0;
    Eigen::Vector3d gyro_sum = Eigen::Vector3d::Zero();
    for (std::size_t k = imu_idx; k < end_idx; ++k) {
        double d = (k > 0) ? std::round((imu.tow[k] - imu.tow[k - 1]) * 1e4) * 1e-4 : 0.0;
        const double dt = (d > 0.0 && d <= 10.0 * dt_default) ? d : dt_default;
        const Eigen::Vector3d a = imu.acc.row(static_cast<Eigen::Index>(k)).transpose();
        const Eigen::Vector3d g = imu.gyro.row(static_cast<Eigen::Index>(k)).transpose();
        pim.integrateMeasurement(a, g, dt);
        gyro_sum += g;
        ++count;
    }

    Eigen::Vector3d gyro_mean = Eigen::Vector3d::Zero();
    if (count > 0) {
        gyro_mean = gyro_sum / static_cast<double>(count);
    }
    return ImuSegmentResult{std::move(pim), count, gyro_mean, std::min(end_idx, n_total)};
}

std::pair<Eigen::Vector3d, Eigen::Vector3d> estimate_stationary_bias(
    const ImuData& imu,
    std::size_t n_max,
    std::size_t n_min,
    double g_expected) {
    const std::size_t n = std::min(n_max, imu.size());
    if (n <= n_min) {
        return {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
    }
    const Eigen::Vector3d acc_mean =
        imu.acc.topRows(static_cast<Eigen::Index>(n)).colwise().mean().transpose();
    const Eigen::Vector3d gyro_mean =
        imu.gyro.topRows(static_cast<Eigen::Index>(n)).colwise().mean().transpose();
    const double g_norm = acc_mean.norm();
    Eigen::Vector3d bias_acc = Eigen::Vector3d::Zero();
    if (g_norm > 1.0) {
        bias_acc = acc_mean - g_expected * acc_mean / g_norm;
    }
    return {bias_acc, gyro_mean};
}

gtsam::SharedNoiseModel huber_noise(double sigma, double k) {
    auto base = gtsam::noiseModel::Isotropic::Sigma(1, sigma);
    if (k <= 0.0) return base;
    return gtsam::noiseModel::Robust::Create(
        gtsam::noiseModel::mEstimator::Huber::Create(k), base);
}

gtsam::SharedNoiseModel cauchy_noise(double sigma, double k) {
    auto base = gtsam::noiseModel::Isotropic::Sigma(1, sigma);
    if (k <= 0.0) return base;
    return gtsam::noiseModel::Robust::Create(
        gtsam::noiseModel::mEstimator::Cauchy::Create(k), base);
}

int glo_channel(const std::unordered_map<int, int>& glo_ch, int sat) {
    const auto it = glo_ch.find(sat);
    if (it != glo_ch.end()) return it->second;
    const auto [sys, prn] = cssrlib::domain::sat2prn(sat);
    if (sys == cssrlib::domain::uGNSS::GLO) {
        const auto it2 = glo_ch.find(prn);
        if (it2 != glo_ch.end()) return it2->second;
    }
    return 0;
}

std::vector<double> get_wavelengths(const cssrlib::domain::Obs& obs_sd,
                                    int sat,
                                    const std::unordered_map<int, int>& glo_ch) {
    const auto [sys, prn] = cssrlib::domain::sat2prn(sat);
    (void)prn;
    const auto sys_it = obs_sd.sig.find(sys);
    if (sys_it == obs_sd.sig.end()) return {};
    const auto typ_it = sys_it->second.find(cssrlib::domain::uTYP::L);
    if (typ_it == sys_it->second.end()) return {};

    std::vector<double> lams;
    lams.reserve(typ_it->second.size());
    std::optional<int> k_opt;
    if (sys == cssrlib::domain::uGNSS::GLO) {
        k_opt = glo_channel(glo_ch, sat);
    }
    for (const auto& s : typ_it->second) {
        lams.push_back(s.wavelength(k_opt).value_or(0.0));
    }
    return lams;
}

}  // namespace gnss_fgo

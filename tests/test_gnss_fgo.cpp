#include "gnss_fgo/ar.hpp"
#include "gnss_fgo/config.hpp"
#include "gnss_fgo/factors.hpp"
#include "gnss_fgo/slip.hpp"
#include "gnss_fgo/utils.hpp"
#include "gnss_fgo/dd_ifb_factors.hpp"

#include <Eigen/Dense>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>

#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("Test failed: ") + msg);
    }
}

void test_config_and_utils() {
    auto cfg = gnss_fgo::TcConfig::from_env();
    check(std::abs(cfg.err_a - 0.003) < 1e-12, "default err_a");
    check(cfg.armode == 2, "default armode");

    const Eigen::Vector3d rb(-3800000.0, 3500000.0, 3650000.0);
    const auto [Rm, eT] = gnss_fgo::enu_frame(rb);
    check((Rm.transpose() * Rm - Eigen::Matrix3d::Identity()).norm() < 1e-12,
          "enu_frame orthonormal");
    check((eT.translation() - rb).norm() < 1e-9, "enu_frame translation");

    const Eigen::Matrix3d R_b2e = gnss_fgo::euler_to_R_body2enu(0.0, 0.0, 0.0);
    check((R_b2e.transpose() * R_b2e - Eigen::Matrix3d::Identity()).norm() < 1e-12,
          "euler_to_R_body2enu orthonormal");
    check(std::abs(R_b2e.determinant() - 1.0) < 1e-12, "euler_to_R_body2enu det=+1");
}

void test_slip_and_snr() {
    check(gnss_fgo::integer_jump(0.19, 0.19, 0.005) == 1, "integer_jump +1");
    check(gnss_fgo::integer_jump(-0.38, 0.19, 0.005) == -2, "integer_jump -2");
    check(gnss_fgo::integer_jump(0.05, 0.19, 0.005) == 0, "integer_jump none");
    check(std::abs(gnss_fgo::snr_var_scale(45.0) - 1.0) < 1e-12, "snr_var_scale at ref");
    check(std::abs(gnss_fgo::snr_var_scale(35.0) - 10.0) < 1e-12, "snr_var_scale -10dB");
}

void test_ar_ffrt_and_resolver() {
    const double th12 = gnss_fgo::ffrt_ratio_threshold(12);
    const double th40 = gnss_fgo::ffrt_ratio_threshold(40);
    check(th12 >= gnss_fgo::kFfrtMinRatio && th12 <= gnss_fgo::kFfrtMaxRatio,
          "ffrt_ratio_threshold clamped");
    check(th40 <= th12, "ffrt_ratio_threshold monotone with nb");

    // Synthetic 14-pair (8 GPS sats x 2 freqs) well-conditioned AR problem
    std::vector<gnss_fgo::SatFreq> keys;
    std::map<gnss_fgo::SatFreq, double> vals;
    std::map<int, double> elev;
    for (int s = 1; s <= 8; ++s) {
        elev[s] = (30.0 + 5.0 * s) * M_PI / 180.0;
        for (int f = 0; f < 2; ++f) {
            keys.push_back({s, f});
            vals[{s, f}] = static_cast<double>(s * 10 + f) + 0.02 * (s % 3 - 1);
        }
    }
    const Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(16, 16) * 0.01;
    gnss_fgo::AmbiguityResolver resolver(
        gnss_fgo::kFfrtP0, 15.0 * M_PI / 180.0,
        gnss_fgo::kFfrtMinRatio, gnss_fgo::kFfrtMaxRatio);
    const auto res = resolver.resolve(vals, cov, keys, elev, true);
    check(res.nb == 14, "LAMBDA fixed all 14 DD pairs");
    check(res.dd_fixed.has_value() && res.dd_fixed->size() == 14, "dd_fixed size 14");
}

void test_dd_ifb_factor() {
    const gtsam::Point3 base(0.0, 0.0, 0.0);
    const gtsam::Point3 s_ref(2e7, 0.0, 0.0);
    const gtsam::Point3 s_tgt(0.0, 2e7, 0.0);
    gnss_fgo::DoubleDifferencePseudorangeIfbFactorArm f(
        1, 2, 10.0, 10.0, 10.0, 10.0,
        s_ref, s_tgt, s_ref, s_tgt, base, 2.0,
        gtsam::Point3(0.0, 0.0, 0.0));
    const gtsam::Vector err = f.evaluateError(gtsam::Pose3::Identity(), 0.5, nullptr, nullptr);
    check(std::abs(err[0] - 1.0) < 1e-9, "DDPR IFB factor error");
}

}  // namespace

int main() {
    test_config_and_utils();
    test_slip_and_snr();
    test_ar_ffrt_and_resolver();
    test_dd_ifb_factor();
    std::cout << "All gnss_fgo C++20 unit tests passed!\n";
    return 0;
}

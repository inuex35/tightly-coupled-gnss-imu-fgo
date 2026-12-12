#pragma once

#include "gnss_fgo/slip.hpp"
#include "cssrlib/domain/structs.hpp"

#include <Eigen/Dense>
#include <gtsam/geometry/Point3.h>
#include <gtsam/inference/Key.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include <array>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>

namespace gnss_fgo {

class ImuGnssTc;
struct EpochInfo;

/// Variance scale 10^((45 - snr)/10), clipped at 20 dB-Hz.
double snr_var_scale(double snr_dbhz);

/// Variance proxy sigma^2 proportional to snr_var_scale(snr) / sin^2(el).
double ref_sat_var_proxy(double el_rad, double snr_dbhz = 0.0);

/// SNR-weighted DD observation sigma [m].
double dd_obs_sigma(const ImuGnssTc& tc,
                    bool is_pseudorange,
                    const std::array<double, 4>& snrs,
                    double dt_s);

/// Per-satellite max C/N0 [dB-Hz] across up to nf bands (0.0 if absent).
Eigen::VectorXd max_snr_per_sat(const cssrlib::domain::Obs& obs,
                                const std::vector<int>& iu,
                                int nf);

struct DdBuildResult {
    int n_dd = 0;
    std::set<SatFreq> visible_sat_freqs;
    std::set<SatFreq> seeded_sat_freqs;
};

/// Build DDPR + DDCP (including GLONASS IFB) factors.
DdBuildResult build_dd_factors(
    ImuGnssTc& tc,
    gtsam::NonlinearFactorGraph& graph,
    gtsam::Values& values,
    const cssrlib::domain::Obs& obs,
    const cssrlib::domain::Obs* obsb,
    const cssrlib::domain::Obs* obs_sd,
    const Eigen::MatrixXd& rs,
    const Eigen::MatrixXd& rsb,
    const std::vector<int>& sat,
    const Eigen::VectorXd& el,
    const std::vector<int>& iu,
    const std::unordered_map<int, int>& ir_map,
    gtsam::Key key_pose,
    const gtsam::Point3& lever,
    const gtsam::Values* existing_estimate = nullptr,
    const Eigen::VectorXd* snr = nullptr);

/// Add clock-free SD Doppler factors against the highest-SNR reference sat.
void add_sd_doppler_factors(
    const ImuGnssTc& tc,
    gtsam::NonlinearFactorGraph& graph,
    int key_idx,
    const cssrlib::domain::Obs& obs,
    const cssrlib::domain::Obs* obs_sd,
    const Eigen::MatrixXd& rs,
    const Eigen::MatrixXd& vs,
    const std::vector<int>& sat,
    const Eigen::VectorXd& el,
    const std::vector<int>& iu,
    const Eigen::Vector3d& pred_ecef,
    const std::optional<Eigen::Vector3d>& gyro_mean,
    EpochInfo& info);

/// Add Non-Holonomic Constraint factor at rear-axle pivot in FLU body frame.
bool add_nhc_factor(
    const ImuGnssTc& tc,
    gtsam::NonlinearFactorGraph& graph,
    int key_idx,
    const std::optional<Eigen::Vector3d>& gyro_mean = std::nullopt);

}  // namespace gnss_fgo

#pragma once

#include "gnss_fgo/slip.hpp"

#include <Eigen/Dense>
#include <gtsam/inference/Key.h>

#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace gnss_fgo {

class ImuGnssTc;

inline constexpr double kFfrtP0 = 0.001;
inline constexpr double kFfrtMinRatio = 1.5;
inline constexpr double kFfrtMaxRatio = 3.0;
inline constexpr double kSigmaHoldCyc = 0.01;

struct ArProblem {
    std::vector<SatFreq> keys;
    std::map<SatFreq, double> values;
    Eigen::MatrixXd cov;
    Eigen::MatrixXd cross;  // 3 x n (ENU)
    std::map<int, double> elevations;
    std::map<int, double> residuals;
    std::map<int, double> snr;
};

struct ResolverResult {
    int nb = 0;
    std::map<SatFreq, double> fixed;
    std::optional<Eigen::VectorXd> dd_fixed;
    double s0 = 0.0;
    double s1 = 0.0;
    std::vector<std::pair<SatFreq, SatFreq>> pairs;
    double thres_used = 0.0;
    int dropped = 0;
};

/// Dimension-adaptive FFRT ratio threshold for nb DD candidates.
double ffrt_ratio_threshold(int nb,
                            double p0 = kFfrtP0,
                            double thresar_min = kFfrtMinRatio,
                            double thresar_max = kFfrtMaxRatio);

class AmbiguityResolver {
public:
    static constexpr int kMinFix = 12;
    static constexpr int kMinSats = 5;
    static constexpr double kParP0 = 0.995;
    static constexpr int kParTrials = 8;

    AmbiguityResolver(double thresar = 3.0,
                      double el_mask = 0.0,
                      double thresar_min = 0.0,
                      double thresar_max = 0.0);

    double ratio_threshold(int nb) const;

    std::vector<std::pair<SatFreq, SatFreq>> double_difference(
        const std::vector<SatFreq>& keys,
        const std::map<int, double>& elevations,
        const std::map<int, double>& snr) const;

    ResolverResult resolve(
        const std::map<SatFreq, double>& float_values,
        const Eigen::MatrixXd& covariance,
        const std::vector<SatFreq>& keys,
        const std::map<int, double>& elevations,
        bool allow_partial = false,
        const std::map<int, double>& residuals = {},
        const std::map<int, double>& snr = {}) const;

private:
    struct ParResult {
        Eigen::VectorXd dd_fixed_vec;
        int nb = 0;
        double s0 = 0.0;
        double s1 = 0.0;
        double thres = 0.0;
        int dropped = 0;
    };

    static std::map<SatFreq, double> restore_sd(
        const std::vector<std::pair<SatFreq, SatFreq>>& pairs,
        const std::map<SatFreq, double>& float_values,
        const Eigen::VectorXd& bvec);

    std::optional<ParResult> partial_by_residual(
        const Eigen::VectorXd& y,
        const Eigen::MatrixXd& Q,
        const std::vector<std::pair<SatFreq, SatFreq>>& pairs,
        const std::map<int, double>& residuals) const;

    std::optional<ParResult> partial(
        const Eigen::VectorXd& y,
        const Eigen::MatrixXd& Q,
        const std::vector<std::pair<SatFreq, SatFreq>>& pairs) const;

    double thresar_ = 3.0;
    double el_mask_ = 0.0;
    double thresar_min_ = 0.0;
    double thresar_max_ = 0.0;
};

/// Assemble ArProblem from live smoother variables, or nullopt if unavailable.
std::optional<ArProblem> build_ar_problem(
    ImuGnssTc& tc,
    const std::vector<int>& sat_list,
    const std::map<SatFreq, gtsam::Key>& amb_dict,
    gtsam::Key key_pose,
    const Eigen::VectorXd* el = nullptr,
    const Eigen::VectorXd* snr = nullptr,
    const std::set<SatFreq>& visible_sat_freqs = {},
    const std::set<SatFreq>& seeded_sat_freqs = {},
    const std::map<int, double>& sat_residuals = {});

/// Conditional position update x - Qab Qb^-1 (y_float - y_fixed) in DD space.
Eigen::Vector3d fixed_state(const ImuGnssTc& tc,
                            const ArProblem& problem,
                            const ResolverResult& result);

/// Run LAMBDA AR (full fix, then partial-AR fallback). Returns (n_fixed, fixed_pos).
std::pair<int, std::optional<Eigen::Vector3d>> run_ar(
    ImuGnssTc& tc,
    const std::vector<int>& sat,
    const Eigen::VectorXd& el,
    const std::map<SatFreq, gtsam::Key>& amb_dict,
    gtsam::Key key_pose,
    const Eigen::VectorXd* snr = nullptr,
    const std::set<SatFreq>& visible_sat_freqs = {},
    const std::set<SatFreq>& seeded_sat_freqs = {},
    const std::map<int, double>& sat_residuals = {});

}  // namespace gnss_fgo

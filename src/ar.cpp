#include "gnss_fgo/ar.hpp"

#include "gnss_fgo/factors.hpp"
#include "gnss_fgo/runner.hpp"
#include "cssrlib/core/mlambda.hpp"
#include "cssrlib/domain/sat.hpp"

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/Marginals.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>

namespace gnss_fgo {

namespace {

constexpr std::array<std::array<double, 5>, 3> kFfrtPolyCoeffs = {{
    {-1.94058448e-01, -7.79023476e+00, 1.24231120e+02, -4.03126050e+02, 3.50413202e+02},
    {6.42237302e-01, -8.39813962e+00, 2.92107285e+01, -2.37577308e+01, -1.14307128e+00},
    {-2.22600390e-02, 3.23169103e-01, -1.39837429e+00, 2.19282996e+00, -5.34583971e-02},
}};

double polyval5(const std::array<double, 5>& c, double x) {
    double v = c[0];
    for (std::size_t i = 1; i < 5; ++i) {
        v = v * x + c[i];
    }
    return v;
}

double polyval3(const std::array<double, 3>& c, double x) {
    return (c[0] * x + c[1]) * x + c[2];
}

void hold_fixed_dd(ImuGnssTc& tc,
                   const std::map<SatFreq, gtsam::Key>& amb_dict,
                   const ResolverResult& res) {
    if (!res.dd_fixed.has_value() || tc.isam2 == nullptr) return;
    const gtsam::Values est = tc.isam2->calculateEstimate();
    const auto& bvec = *res.dd_fixed;
    for (std::size_t i = 0; i < res.pairs.size(); ++i) {
        const auto& [ref, tgt] = res.pairs[i];
        auto it_r = amb_dict.find(ref);
        auto it_t = amb_dict.find(tgt);
        if (it_r != amb_dict.end() && it_t != amb_dict.end() &&
            est.exists(it_r->second) && est.exists(it_t->second)) {
            tc.pending_hold_factors().push_back(
                HoldFactorSpec{it_t->second, it_r->second, std::round(bvec[static_cast<Eigen::Index>(i)])});
        }
    }
}

}  // namespace

double ffrt_ratio_threshold(int nb,
                            double p0,
                            double thresar_min,
                            double thresar_max) {
    std::array<double, 3> coeff = {
        polyval5(kFfrtPolyCoeffs[0], p0),
        polyval5(kFfrtPolyCoeffs[1], p0),
        polyval5(kFfrtPolyCoeffs[2], p0),
    };
    const double th = polyval3(coeff, 1.0 / static_cast<double>(std::min(nb, 50) + 1));
    return std::clamp(th, thresar_min, thresar_max);
}

AmbiguityResolver::AmbiguityResolver(double thresar,
                                     double el_mask,
                                     double thresar_min,
                                     double thresar_max)
    : thresar_(thresar),
      el_mask_(el_mask),
      thresar_min_(thresar_min),
      thresar_max_(thresar_max) {}

double AmbiguityResolver::ratio_threshold(int nb) const {
    if (thresar_min_ == thresar_max_) return thresar_;
    return ffrt_ratio_threshold(nb, thresar_, thresar_min_, thresar_max_);
}

std::vector<std::pair<SatFreq, SatFreq>> AmbiguityResolver::double_difference(
    const std::vector<SatFreq>& keys,
    const std::map<int, double>& elevations,
    const std::map<int, double>& snr) const {
    using GroupKey = std::pair<cssrlib::domain::uGNSS, int>;
    std::map<GroupKey, std::vector<SatFreq>> by_group;
    for (const auto& [sat, freq] : keys) {
        auto it_e = elevations.find(sat);
        const double el_val = (it_e != elevations.end())
                                  ? it_e->second
                                  : -std::numeric_limits<double>::infinity();
        if (el_val < el_mask_) continue;
        const auto sys_i = cssrlib::domain::sat2prn(sat).first;
        by_group[{sys_i, freq}].push_back({sat, freq});
    }

    std::vector<std::pair<SatFreq, SatFreq>> pairs;
    for (auto& [group, members] : by_group) {
        (void)group;
        std::sort(members.begin(), members.end());
        if (members.size() < 2) continue;

        auto best_it = members.begin();
        double best_var = std::numeric_limits<double>::infinity();
        for (auto it = members.begin(); it != members.end(); ++it) {
            const double el_v = elevations.count(it->first) ? elevations.at(it->first) : 0.0;
            const double snr_v = snr.count(it->first) ? snr.at(it->first) : 0.0;
            const double vp = ref_sat_var_proxy(el_v, snr_v);
            if (vp < best_var) {
                best_var = vp;
                best_it = it;
            }
        }
        const SatFreq ref = *best_it;
        for (const auto& k : members) {
            if (k != ref) pairs.emplace_back(ref, k);
        }
    }
    return pairs;
}

std::map<SatFreq, double> AmbiguityResolver::restore_sd(
    const std::vector<std::pair<SatFreq, SatFreq>>& pairs,
    const std::map<SatFreq, double>& float_values,
    const Eigen::VectorXd& bvec) {
    std::map<SatFreq, double> fixed;
    for (std::size_t row = 0; row < pairs.size(); ++row) {
        const auto& [ref, tgt] = pairs[row];
        if (fixed.find(ref) == fixed.end()) {
            fixed[ref] = float_values.at(ref);
        }
        fixed[tgt] = fixed[ref] - bvec[static_cast<Eigen::Index>(row)];
    }
    return fixed;
}

std::optional<AmbiguityResolver::ParResult> AmbiguityResolver::partial_by_residual(
    const Eigen::VectorXd& y,
    const Eigen::MatrixXd& Q,
    const std::vector<std::pair<SatFreq, SatFreq>>& pairs,
    const std::map<int, double>& residuals) const {
    std::set<int> tgt_sats_set;
    bool any_pos = false;
    for (const auto& [_ref, tgt] : pairs) {
        (void)_ref;
        tgt_sats_set.insert(tgt.first);
        auto it = residuals.find(tgt.first);
        if (it != residuals.end() && it->second > 0.0) any_pos = true;
    }
    if (!any_pos) return std::nullopt;

    const Eigen::VectorXd q_diag = Q.diagonal();
    std::vector<int> sat_order(tgt_sats_set.begin(), tgt_sats_set.end());
    auto score = [&](int s) -> std::pair<double, double> {
        const double r = residuals.count(s) ? residuals.at(s) : 0.0;
        double mq = 0.0;
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            if (pairs[i].second.first == s) {
                mq = std::max(mq, q_diag[static_cast<Eigen::Index>(i)]);
            }
        }
        return {r, mq};
    };
    std::sort(sat_order.begin(), sat_order.end(), [&](int a, int b) {
        return score(a) > score(b);
    });

    std::set<int> dropped;
    for (int sat : sat_order) {
        dropped.insert(sat);
        std::vector<int> keep_idx;
        std::set<int> kept_sats;
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            if (dropped.find(pairs[i].second.first) == dropped.end()) {
                keep_idx.push_back(static_cast<int>(i));
                kept_sats.insert(pairs[i].first.first);
                kept_sats.insert(pairs[i].second.first);
            }
        }
        if (static_cast<int>(keep_idx.size()) < kMinFix ||
            static_cast<int>(kept_sats.size()) < kMinSats) {
            return std::nullopt;
        }

        const Eigen::Index nk = static_cast<Eigen::Index>(keep_idx.size());
        Eigen::VectorXd y_sub(nk);
        Eigen::MatrixXd Q_sub(nk, nk);
        for (Eigen::Index r = 0; r < nk; ++r) {
            y_sub[r] = y[keep_idx[static_cast<std::size_t>(r)]];
            for (Eigen::Index c = 0; c < nk; ++c) {
                Q_sub(r, c) = Q(keep_idx[static_cast<std::size_t>(r)],
                                keep_idx[static_cast<std::size_t>(c)]);
            }
        }

        try {
            const auto [L_sub, d_raw] = cssrlib::core::ldldecom(Q_sub);
            const auto [_Lr, d_sub, _Z] = cssrlib::core::reduction(L_sub, d_raw);
            (void)_Lr;
            (void)_Z;
            if (cssrlib::core::sr_boost(d_sub) < kParP0) continue;

            const auto ml = cssrlib::core::mlambda(y_sub, Q_sub);
            if (ml.nfix <= 0 || ml.sqnorm.size() < 2) continue;

            const double s1 = ml.sqnorm[1];
            const double s0 =
                (ml.sqnorm[0] <= 1e-12 * std::max(s1, 1.0)) ? 0.0 : ml.sqnorm[0];
            const int nb = static_cast<int>(nk);
            const double thres = ratio_threshold(nb);
            if (s0 == 0.0 || s1 / s0 >= thres) {
                Eigen::VectorXd dd_fixed_vec = y;
                const Eigen::VectorXd best = ml.afix.col(0);
                std::set<int> keep_set(keep_idx.begin(), keep_idx.end());
                std::vector<int> drop_idx;
                for (int i = 0; i < static_cast<int>(pairs.size()); ++i) {
                    if (keep_set.find(i) == keep_set.end()) drop_idx.push_back(i);
                }
                for (Eigen::Index r = 0; r < nk; ++r) {
                    dd_fixed_vec[keep_idx[static_cast<std::size_t>(r)]] = best[r];
                }
                if (!drop_idx.empty()) {
                    const Eigen::Index nd = static_cast<Eigen::Index>(drop_idx.size());
                    Eigen::MatrixXd Q_dk(nd, nk);
                    Eigen::VectorXd y_drop(nd);
                    for (Eigen::Index r = 0; r < nd; ++r) {
                        y_drop[r] = y[drop_idx[static_cast<std::size_t>(r)]];
                        for (Eigen::Index c = 0; c < nk; ++c) {
                            Q_dk(r, c) = Q(drop_idx[static_cast<std::size_t>(r)],
                                           keep_idx[static_cast<std::size_t>(c)]);
                        }
                    }
                    Eigen::LDLT<Eigen::MatrixXd> ldlt(Q_sub);
                    if (ldlt.info() == Eigen::Success) {
                        const Eigen::MatrixXd gain = ldlt.solve(Q_dk.transpose()).transpose();
                        const Eigen::VectorXd upd = y_drop - gain * (y_sub - best);
                        for (Eigen::Index r = 0; r < nd; ++r) {
                            dd_fixed_vec[drop_idx[static_cast<std::size_t>(r)]] = upd[r];
                        }
                    }
                }
                return ParResult{std::move(dd_fixed_vec), nb, s0, s1, thres,
                                 static_cast<int>(drop_idx.size())};
            }
        } catch (...) {
            continue;
        }
    }
    return std::nullopt;
}

std::optional<AmbiguityResolver::ParResult> AmbiguityResolver::partial(
    const Eigen::VectorXd& y,
    const Eigen::MatrixXd& Q,
    const std::vector<std::pair<SatFreq, SatFreq>>& pairs) const {
    const int n = static_cast<int>(y.size());
    if (n <= kMinFix) return std::nullopt;

    try {
        const auto [L0, d0] = cssrlib::core::ldldecom(Q);
        const auto [L, d, Z] = cssrlib::core::reduction(L0, d0);
        const Eigen::MatrixXd iZt = Z.transpose().inverse().array().round().matrix();
        const Eigen::VectorXd z = Z.transpose() * y;
        const Eigen::MatrixXd Qz = L.transpose() * d.asDiagonal() * L;

        const int kmax = n - kMinFix;
        int k = 1;
        while (k < kmax && cssrlib::core::sr_boost(d.tail(n - k)) < kParP0) {
            ++k;
        }
        if (cssrlib::core::sr_boost(d.tail(n - k)) < kParP0) {
            return std::nullopt;
        }

        for (int trial = 0; trial < kParTrials; ++trial) {
            if (k > kmax) return std::nullopt;
            std::set<int> fixed_sats;
            for (int row = 0; row < n; ++row) {
                bool all_zero = true;
                for (int c = 0; c < k; ++c) {
                    if (iZt(row, c) != 0.0) {
                        all_zero = false;
                        break;
                    }
                }
                if (all_zero) {
                    fixed_sats.insert(pairs[static_cast<std::size_t>(row)].first.first);
                    fixed_sats.insert(pairs[static_cast<std::size_t>(row)].second.first);
                }
            }
            if (static_cast<int>(fixed_sats.size()) < kMinSats) {
                return std::nullopt;
            }

            const int nb = n - k;
            const auto [zpar, sq] = cssrlib::core::estimILS(
                L.bottomRightCorner(nb, nb), d.tail(nb), z.tail(nb), 2);
            const double sq0 = sq[0];
            const double sq1 = sq[1];
            const double thres = ratio_threshold(nb);
            if (sq0 > 0.0 && sq1 / sq0 >= thres) {
                const Eigen::MatrixXd Qz_kk = Qz.bottomRightCorner(nb, nb);
                const Eigen::MatrixXd Qz_uk = Qz.topRightCorner(k, nb);
                const Eigen::MatrixXd QP =
                    Qz_kk.transpose().ldlt().solve(Qz_uk.transpose()).transpose();
                const Eigen::VectorXd zc = z.head(k) - QP * (z.tail(nb) - zpar.col(0));
                Eigen::VectorXd z_full(n);
                z_full.head(k) = zc;
                z_full.tail(nb) = zpar.col(0);
                Eigen::VectorXd dd_fixed_vec = iZt * z_full;
                return ParResult{std::move(dd_fixed_vec), nb, sq0, sq1, thres, k};
            }
            k += std::max(1, (kmax - k) / 4);
        }
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

ResolverResult AmbiguityResolver::resolve(
    const std::map<SatFreq, double>& float_values,
    const Eigen::MatrixXd& covariance,
    const std::vector<SatFreq>& keys,
    const std::map<int, double>& elevations,
    bool allow_partial,
    const std::map<int, double>& residuals,
    const std::map<int, double>& snr) const {
    auto pairs = double_difference(keys, elevations, snr);
    std::set<int> full_sats;
    for (const auto& [ref, tgt] : pairs) {
        full_sats.insert(ref.first);
        full_sats.insert(tgt.first);
    }
    if (static_cast<int>(pairs.size()) < kMinFix ||
        static_cast<int>(full_sats.size()) < kMinSats) {
        ResolverResult r;
        r.pairs = std::move(pairs);
        return r;
    }

    std::map<SatFreq, Eigen::Index> index;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        index[keys[i]] = static_cast<Eigen::Index>(i);
    }

    const Eigen::Index np = static_cast<Eigen::Index>(pairs.size());
    const Eigen::Index nk = static_cast<Eigen::Index>(keys.size());
    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(np, nk);
    for (Eigen::Index row = 0; row < np; ++row) {
        D(row, index[pairs[static_cast<std::size_t>(row)].first]) = 1.0;
        D(row, index[pairs[static_cast<std::size_t>(row)].second]) = -1.0;
    }

    Eigen::VectorXd x(nk);
    for (Eigen::Index i = 0; i < nk; ++i) {
        x[i] = float_values.at(keys[static_cast<std::size_t>(i)]);
    }
    const Eigen::VectorXd y = D * x;
    const Eigen::MatrixXd Q = D * covariance * D.transpose();

    const auto ml = cssrlib::core::mlambda(y, Q);
    double sq0 = (ml.sqnorm.size() > 0) ? ml.sqnorm[0] : 0.0;
    const double sq1 = (ml.sqnorm.size() > 1) ? ml.sqnorm[1] : 0.0;
    if (sq0 <= 1e-12 * std::max(sq1, 1.0)) sq0 = 0.0;

    const double thres = ratio_threshold(static_cast<int>(np));
    ResolverResult result;
    result.s0 = sq0;
    result.s1 = sq1;
    result.pairs = std::move(pairs);
    result.thres_used = thres;

    if (ml.nfix <= 0) return result;

    if (sq0 > 0.0 && sq1 / sq0 < thres) {
        std::optional<ParResult> par;
        if (allow_partial) {
            if (!residuals.empty()) {
                par = partial_by_residual(y, Q, result.pairs, residuals);
            }
            if (!par.has_value()) {
                par = partial(y, Q, result.pairs);
            }
        }
        if (!par.has_value()) return result;
        result.s0 = par->s0;
        result.s1 = par->s1;
        result.thres_used = par->thres;
        result.dropped = par->dropped;
        result.nb = par->nb;
        result.dd_fixed = par->dd_fixed_vec;
        result.fixed = restore_sd(result.pairs, float_values, par->dd_fixed_vec);
        return result;
    }

    result.nb = static_cast<int>(np);
    result.dd_fixed = ml.afix.col(0);
    result.fixed = restore_sd(result.pairs, float_values, ml.afix.col(0));
    return result;
}

std::optional<ArProblem> build_ar_problem(
    ImuGnssTc& tc,
    const std::vector<int>& sat_list,
    const std::map<SatFreq, gtsam::Key>& amb_dict,
    gtsam::Key key_pose,
    const Eigen::VectorXd* el,
    const Eigen::VectorXd* snr,
    const std::set<SatFreq>& visible_sat_freqs,
    const std::set<SatFreq>& seeded_sat_freqs,
    const std::map<int, double>& sat_residuals) {
    if (tc.isam2 == nullptr) return std::nullopt;
    const gtsam::ISAM2& isam2 = tc.isam2->getISAM2();
    const gtsam::Values est = tc.isam2->calculateEstimate();
    if (!est.exists(key_pose)) return std::nullopt;

    std::set<int> present(sat_list.begin(), sat_list.end());
    std::vector<SatFreq> keys;
    std::map<SatFreq, double> values;
    for (const auto& [sf, k] : amb_dict) {
        const int s = sf.first;
        if (present.count(s) && est.exists(k) &&
            cssrlib::domain::sat2prn(s).first != cssrlib::domain::uGNSS::GLO &&
            seeded_sat_freqs.find(sf) == seeded_sat_freqs.end() &&
            (visible_sat_freqs.empty() || visible_sat_freqs.count(sf))) {
            keys.push_back(sf);
            values[sf] = est.at<double>(k);
        }
    }
    if (keys.size() < 2) return std::nullopt;

    gtsam::KeyVector kv;
    kv.reserve(keys.size() + 1);
    kv.push_back(key_pose);
    for (const auto& sf : keys) {
        kv.push_back(amb_dict.at(sf));
    }

    Eigen::MatrixXd M;
    try {
        const gtsam::JointMarginal jm = isam2.jointMarginalCovariance(kv);
        M = jm.fullMatrix();
    } catch (...) {
        return std::nullopt;
    }

    const Eigen::Index na = static_cast<Eigen::Index>(keys.size());
    if (M.rows() < 6 + na || M.cols() < 6 + na) return std::nullopt;

    Eigen::MatrixXd cov = M.block(6, 6, na, na);
    const Eigen::Matrix3d R_b2w = est.at<gtsam::Pose3>(key_pose).rotation().matrix();
    Eigen::MatrixXd cross = R_b2w * M.block(3, 6, 3, na);

    if (!cov.allFinite() || !cross.allFinite()) return std::nullopt;

    std::map<int, double> elev;
    if (el != nullptr && static_cast<std::size_t>(el->size()) == sat_list.size()) {
        std::map<int, double> el_by_sat;
        for (std::size_t i = 0; i < sat_list.size(); ++i) {
            el_by_sat[sat_list[i]] = (*el)[static_cast<Eigen::Index>(i)];
        }
        for (const auto& [s, _f] : keys) {
            (void)_f;
            elev[s] = el_by_sat[s];
        }
    } else {
        for (const auto& [s, _f] : keys) {
            (void)_f;
            elev[s] = tc.nav.rcv.el[s - 1];
        }
    }

    std::map<int, double> snr_dict;
    if (snr != nullptr && static_cast<std::size_t>(snr->size()) == sat_list.size()) {
        std::map<int, double> snr_by_sat;
        for (std::size_t i = 0; i < sat_list.size(); ++i) {
            snr_by_sat[sat_list[i]] = (*snr)[static_cast<Eigen::Index>(i)];
        }
        for (const auto& [s, _f] : keys) {
            (void)_f;
            snr_dict[s] = snr_by_sat[s];
        }
    }

    ArProblem prob;
    prob.keys = std::move(keys);
    prob.values = std::move(values);
    prob.cov = std::move(cov);
    prob.cross = std::move(cross);
    prob.elevations = std::move(elev);
    prob.residuals = sat_residuals;
    prob.snr = std::move(snr_dict);
    return prob;
}

Eigen::Vector3d fixed_state(const ImuGnssTc& tc,
                            const ArProblem& problem,
                            const ResolverResult& result) {
    const Eigen::Vector3d pos_float = tc.nav.flt.x.head<3>();
    if (!result.dd_fixed.has_value() || result.pairs.empty()) return pos_float;

    std::map<SatFreq, Eigen::Index> idx;
    for (std::size_t i = 0; i < problem.keys.size(); ++i) {
        idx[problem.keys[i]] = static_cast<Eigen::Index>(i);
    }

    const Eigen::Index np = static_cast<Eigen::Index>(result.pairs.size());
    const Eigen::Index nk = static_cast<Eigen::Index>(problem.keys.size());
    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(np, nk);
    for (Eigen::Index row = 0; row < np; ++row) {
        D(row, idx[result.pairs[static_cast<std::size_t>(row)].first]) = 1.0;
        D(row, idx[result.pairs[static_cast<std::size_t>(row)].second]) = -1.0;
    }

    Eigen::VectorXd vals(nk);
    for (Eigen::Index i = 0; i < nk; ++i) {
        vals[i] = problem.values.at(problem.keys[static_cast<std::size_t>(i)]);
    }
    const Eigen::VectorXd y_float = D * vals;
    const Eigen::VectorXd& y_fixed = *result.dd_fixed;
    const Eigen::MatrixXd Qb = D * problem.cov * D.transpose();
    const Eigen::MatrixXd Qab = problem.cross * D.transpose();

    Eigen::LDLT<Eigen::MatrixXd> ldlt(Qb);
    if (ldlt.info() != Eigen::Success) return pos_float;
    const Eigen::MatrixXd gain = ldlt.solve(Qab.transpose()).transpose();
    const Eigen::Vector3d d_enu = gain * (y_float - y_fixed);
    return pos_float - tc.R_enu2ecef * d_enu;
}

std::pair<int, std::optional<Eigen::Vector3d>> run_ar(
    ImuGnssTc& tc,
    const std::vector<int>& sat,
    const Eigen::VectorXd& el,
    const std::map<SatFreq, gtsam::Key>& amb_dict,
    gtsam::Key key_pose,
    const Eigen::VectorXd* snr,
    const std::set<SatFreq>& visible_sat_freqs,
    const std::set<SatFreq>& seeded_sat_freqs,
    const std::map<int, double>& sat_residuals) {
    if (tc.nav.cfg.armode == 0) return {0, std::nullopt};

    try {
        auto problem = build_ar_problem(
            tc, sat, amb_dict, key_pose, &el, snr,
            visible_sat_freqs, seeded_sat_freqs, sat_residuals);
        if (!problem.has_value()) return {0, std::nullopt};

        AmbiguityResolver resolver(
            kFfrtP0, tc.nav.cfg.elmaskar, kFfrtMinRatio, kFfrtMaxRatio);
        const ResolverResult res = resolver.resolve(
            problem->values, problem->cov, problem->keys, problem->elevations,
            true, problem->residuals, problem->snr);
        if (res.nb <= 0) return {0, std::nullopt};

        const Eigen::Vector3d fpos = fixed_state(tc, *problem, res);
        if (tc.nav.cfg.armode >= 2 && res.dropped == 0) {
            hold_fixed_dd(tc, amb_dict, res);
        }
        tc.nav.rcv.smode = 4;
        return {res.nb, fpos};
    } catch (...) {
        return {0, std::nullopt};
    }
}

}  // namespace gnss_fgo

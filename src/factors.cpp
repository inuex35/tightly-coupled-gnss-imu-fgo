#include "gnss_fgo/factors.hpp"

#include "gnss_fgo/dd_ifb_factors.hpp"
#include "gnss_fgo/runner.hpp"
#include "gnss_fgo/utils.hpp"
#include "cssrlib/domain/sat.hpp"

#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CarrierPhaseFactor.h>
#include <gtsam/navigation/DopplerFactor.h>
#include <gtsam/navigation/NhcFactor.h>
#include <gtsam/navigation/PseudorangeFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace gnss_fgo {

namespace {

constexpr double kSigmaAmb0Gauge = 30.0;
constexpr double kClight = 299792458.0;
constexpr double kSclkstab = 5e-12;
constexpr double kSnrRefDbhz = 45.0;
constexpr double kSnrMinDbhz = 20.0;

bool is_bds_geo(int sat) {
    const int prn = cssrlib::domain::sat2prn(sat).second;
    return prn <= 5 || (59 <= prn && prn <= 63);
}

struct AmbSeedItem {
    int sat_id;
    gtsam::Key key_n;
    double cp_rover;
    double cp_base;
    double pr_rover;
    double pr_base;
    double lam;
};

void init_dd_ambiguity_priors(
    const ImuGnssTc& tc,
    gtsam::NonlinearFactorGraph& graph,
    gtsam::Values& values,
    std::map<SatFreq, gtsam::Key>& new_amb,
    const gtsam::Values* existing_estimate,
    int freq,
    const std::array<AmbSeedItem, 2>& items,
    std::set<SatFreq>& seeded_keys) {
    for (const auto& item : items) {
        const SatFreq key_id{item.sat_id, freq};
        if (new_amb.find(key_id) != new_amb.end() || values.exists(item.key_n)) {
            continue;
        }
        if (existing_estimate != nullptr && existing_estimate->exists(item.key_n)) {
            new_amb[key_id] = item.key_n;
            continue;
        }
        const double n0_seed =
            ((item.cp_rover - item.cp_base) - (item.pr_rover - item.pr_base)) / item.lam;
        values.insert(item.key_n, n0_seed);
        graph.addPrior<double>(item.key_n, n0_seed, tc.noise1(kSigmaAmb0Gauge));
        seeded_keys.insert(key_id);
        new_amb[key_id] = item.key_n;
    }
}

gtsam::Key resolve_arc_amb_key(
    ImuGnssTc& tc,
    gtsam::NonlinearFactorGraph& graph,
    gtsam::Values& values,
    std::map<SatFreq, gtsam::Key>& new_amb,
    const gtsam::Values* existing_estimate,
    int sat_id,
    int freq) {
    const SatFreq sf{sat_id, freq};
    auto it = new_amb.find(sf);
    if (it != new_amb.end()) return it->second;

    SatState& st = tc.sat_states().get(sat_id, freq);
    if (st.amb_key.has_value() && existing_estimate != nullptr &&
        existing_estimate->exists(*st.amb_key)) {
        const gtsam::Key k_old = *st.amb_key;
        st.amb_gen += 1;
        const gtsam::Key k_new = ImuGnssTc::N(sat_id, freq, st.amb_gen);
        values.insert(k_new, existing_estimate->at<double>(k_old));
        graph.emplace_shared<gtsam::BetweenFactor<double>>(
            k_old, k_new, 0.0, tc.noise1(tc.cfg.amb_rw_sigma));
        new_amb[sf] = k_new;
        return k_new;
    }
    if (st.amb_key.has_value()) {
        st.amb_key.reset();
        st.amb_gen += 1;
    }
    return ImuGnssTc::N(sat_id, freq, st.amb_gen);
}

gtsam::Key resolve_ifb_key(
    gtsam::NonlinearFactorGraph& graph,
    gtsam::Values& values,
    const gtsam::Values* existing_estimate,
    int freq,
    std::map<int, gtsam::Key>& cache,
    std::map<int, IfbState>& ifb_map,
    unsigned char sym_char,
    double prior_sigma,
    double rw_sigma) {
    auto cit = cache.find(freq);
    if (cit != cache.end()) return cit->second;

    IfbState& st = ifb_map[freq];
    gtsam::Key key_ifb;
    if (st.key.has_value() && existing_estimate != nullptr &&
        existing_estimate->exists(*st.key)) {
        st.gen += 1;
        key_ifb = gtsam::Symbol(sym_char, (static_cast<std::uint64_t>(freq) << 20) |
                                              static_cast<std::uint64_t>(st.gen));
        values.insert(key_ifb, existing_estimate->at<double>(*st.key));
        graph.emplace_shared<gtsam::BetweenFactor<double>>(
            *st.key, key_ifb, 0.0, gtsam::noiseModel::Isotropic::Sigma(1, rw_sigma));
    } else {
        if (st.key.has_value()) {
            st.gen += 1;
        }
        key_ifb = gtsam::Symbol(sym_char, (static_cast<std::uint64_t>(freq) << 20) |
                                              static_cast<std::uint64_t>(st.gen));
        values.insert(key_ifb, 0.0);
        graph.addPrior<double>(key_ifb, 0.0,
                               gtsam::noiseModel::Isotropic::Sigma(1, prior_sigma));
    }
    st.key = key_ifb;
    cache[freq] = key_ifb;
    return key_ifb;
}

std::pair<int, int> pick_ref_sat_idx(
    const ImuGnssTc& tc,
    cssrlib::domain::uGNSS sys_id,
    const std::vector<int>& idx_sys,
    const std::vector<int>& sat,
    const Eigen::VectorXd& el,
    const Eigen::VectorXd& snr) {
    auto prev_it = tc.sat_states().ref_sats.find(sys_id);
    if (prev_it != tc.sat_states().ref_sats.end()) {
        const int prev_ref = prev_it->second;
        const bool prev_is_geo =
            (sys_id == cssrlib::domain::uGNSS::BDS && is_bds_geo(prev_ref));
        if (!prev_is_geo) {
            for (int idx : idx_sys) {
                if (sat[static_cast<std::size_t>(idx)] == prev_ref) {
                    return {idx, prev_ref};
                }
            }
        }
    }

    std::vector<int> pool;
    for (int idx : idx_sys) {
        if (!(sys_id == cssrlib::domain::uGNSS::BDS &&
              is_bds_geo(sat[static_cast<std::size_t>(idx)]))) {
            pool.push_back(idx);
        }
    }
    if (pool.empty()) pool = idx_sys;

    int best_idx = pool[0];
    double best_val = std::numeric_limits<double>::infinity();
    for (int idx : pool) {
        const double s_val = (idx < snr.size()) ? snr[idx] : 0.0;
        const double v = ref_sat_var_proxy(el[idx], s_val);
        if (v < best_val) {
            best_val = v;
            best_idx = idx;
        }
    }
    return {best_idx, sat[static_cast<std::size_t>(best_idx)]};
}

}  // namespace

double snr_var_scale(double snr_dbhz) {
    if (snr_dbhz <= 0.0 || !std::isfinite(snr_dbhz)) return 1.0;
    const double delta = std::max(kSnrRefDbhz - std::max(snr_dbhz, kSnrMinDbhz), 0.0);
    return std::pow(10.0, delta / 10.0);
}

double ref_sat_var_proxy(double el_rad, double snr_dbhz) {
    const double sin_el = std::max(std::sin(el_rad), 0.1);
    return snr_var_scale(snr_dbhz) / (sin_el * sin_el);
}

double dd_obs_sigma(const ImuGnssTc& tc,
                    bool is_pseudorange,
                    const std::array<double, 4>& snrs,
                    double dt_s) {
    const double fact = is_pseudorange ? tc.cfg.err_eratio_pr : 1.0;
    const double a = fact * tc.cfg.err_a;
    const double d = kClight * kSclkstab * dt_s;
    double var_dd = 2.0 * d * d;
    for (double s : snrs) {
        var_dd += 2.0 * (a * a) * snr_var_scale(s);
    }
    return std::sqrt(var_dd);
}

Eigen::VectorXd max_snr_per_sat(const cssrlib::domain::Obs& obs,
                                const std::vector<int>& iu,
                                int nf) {
    const Eigen::Index ns = static_cast<Eigen::Index>(iu.size());
    Eigen::VectorXd out = Eigen::VectorXd::Zero(ns);
    if (ns == 0 || obs.S.size() == 0) return out;
    const int n_cols = std::min(nf, static_cast<int>(obs.S.cols()));
    for (Eigen::Index i = 0; i < ns; ++i) {
        const int row_u = iu[static_cast<std::size_t>(i)];
        if (row_u >= obs.S.rows()) continue;
        double mx = 0.0;
        for (int f = 0; f < n_cols; ++f) {
            if (obs.S(row_u, f) > mx) mx = obs.S(row_u, f);
        }
        out[i] = mx;
    }
    return out;
}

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
    const gtsam::Values* existing_estimate,
    const Eigen::VectorXd* snr) {
    DdBuildResult res;
    tc.last_cp_factors().clear();
    const std::size_t ns = sat.size();
    if (ns == 0 || obsb == nullptr || obs_sd == nullptr) {
        return res;
    }

    const int nf = tc.nav.cfg.nf;
    const double dt_s = tc.epoch_dt();
    const Eigen::VectorXd snr_local =
        (snr != nullptr) ? *snr : max_snr_per_sat(obs, iu, nf);

    std::map<SatFreq, gtsam::Key> new_amb;
    std::map<int, gtsam::Key> glo_ifb_keys;
    std::map<int, gtsam::Key> glo_code_ifb_keys;

    std::vector<cssrlib::domain::uGNSS> sat_sys(ns);
    for (std::size_t i = 0; i < ns; ++i) {
        sat_sys[i] = cssrlib::domain::sat2prn(sat[i]).first;
    }

    // Iterate systems in ascending enum order (matching Python sorted(obs_sd.sig.keys(), key=int))
    for (const auto& [sys_id, _sig_by_typ] : obs_sd->sig) {
        (void)_sig_by_typ;
        std::vector<int> idx_sys;
        for (std::size_t i = 0; i < ns; ++i) {
            if (sat_sys[i] == sys_id) idx_sys.push_back(static_cast<int>(i));
        }
        if (idx_sys.size() < 2) continue;

        const auto [ref_idx, ref_sat] =
            pick_ref_sat_idx(tc, sys_id, idx_sys, sat, el, snr_local);
        tc.sat_states().ref_sats[sys_id] = ref_sat;
        auto ir_ref_it = ir_map.find(ref_sat);
        if (ir_ref_it == ir_map.end()) continue;
        const int ir_ref = ir_ref_it->second;

        const std::vector<double> lams =
            get_wavelengths(*obs_sd, ref_sat, tc.nav.data.glo_ch);
        const gtsam::Point3 ref_pt(rs.row(iu[static_cast<std::size_t>(ref_idx)]).head<3>());
        const gtsam::Point3 ref_base_pt(rsb.row(ir_ref).head<3>());

        for (int j_idx : idx_sys) {
            if (j_idx == ref_idx) continue;
            const int j_sat = sat[static_cast<std::size_t>(j_idx)];
            auto ir_j_it = ir_map.find(j_sat);
            if (ir_j_it == ir_map.end()) continue;
            if (sys_id == cssrlib::domain::uGNSS::BDS && is_bds_geo(j_sat)) continue;
            const int ir_j = ir_j_it->second;

            const gtsam::Point3 j_pt(rs.row(iu[static_cast<std::size_t>(j_idx)]).head<3>());
            const gtsam::Point3 j_base_pt(rsb.row(ir_j).head<3>());

            for (int f = 0; f < nf; ++f) {
                if (f >= obs_sd->P.cols()) continue;
                if (obs_sd->P(ref_idx, f) == 0.0 || obs_sd->P(j_idx, f) == 0.0) continue;

                const double pr_ref_r = obs.P(iu[static_cast<std::size_t>(ref_idx)], f);
                const double pr_ref_b = obsb->P(ir_ref, f);
                const double pr_j_r = obs.P(iu[static_cast<std::size_t>(j_idx)], f);
                const double pr_j_b = obsb->P(ir_j, f);
                if (pr_ref_r == 0.0 || pr_ref_b == 0.0 || pr_j_r == 0.0 || pr_j_b == 0.0) {
                    continue;
                }

                const bool has_s_r = (obs.S.size() > 0 && f < obs.S.cols());
                const bool has_s_b = (obsb->S.size() > 0 && f < obsb->S.cols());
                const std::array<double, 4> snrs = {
                    has_s_r ? obs.S(iu[static_cast<std::size_t>(ref_idx)], f) : 0.0,
                    has_s_b ? obsb->S(ir_ref, f) : 0.0,
                    has_s_r ? obs.S(iu[static_cast<std::size_t>(j_idx)], f) : 0.0,
                    has_s_b ? obsb->S(ir_j, f) : 0.0,
                };

                double sigma_pr = dd_obs_sigma(tc, true, snrs, dt_s);
                if (sys_id == cssrlib::domain::uGNSS::GLO) {
                    sigma_pr *= kGloPrEfact;
                }
                const double sigma_cp = dd_obs_sigma(tc, false, snrs, dt_s);

                if (sys_id == cssrlib::domain::uGNSS::GLO) {
                    const double delta_ch = static_cast<double>(
                        glo_channel(tc.nav.data.glo_ch, ref_sat) -
                        glo_channel(tc.nav.data.glo_ch, j_sat));
                    const gtsam::Key key_cifb = resolve_ifb_key(
                        graph, values, existing_estimate, f, glo_code_ifb_keys,
                        tc.sat_states().glo_code_ifb, 'c', 2.0, 1e-3);
                    graph.emplace_shared<DoubleDifferencePseudorangeIfbFactorArm>(
                        key_pose, key_cifb,
                        pr_ref_r, pr_ref_b, pr_j_r, pr_j_b,
                        ref_pt, j_pt, ref_base_pt, j_base_pt,
                        tc.base_pt, delta_ch, lever, tc.ecef_T_nav,
                        cauchy_noise(sigma_pr));
                } else {
                    graph.emplace_shared<gtsam::DoubleDifferencePseudorangeFactorArm>(
                        key_pose,
                        pr_ref_r, pr_ref_b, pr_j_r, pr_j_b,
                        ref_pt, j_pt, ref_base_pt, j_base_pt,
                        tc.base_pt, lever, tc.ecef_T_nav,
                        cauchy_noise(sigma_pr));
                }
                res.n_dd += 1;

                if (f >= obs_sd->L.cols() ||
                    obs_sd->L(ref_idx, f) == 0.0 || obs_sd->L(j_idx, f) == 0.0) {
                    continue;
                }

                if (sys_id == cssrlib::domain::uGNSS::GLO) {
                    const std::vector<double> lams_j =
                        get_wavelengths(*obs_sd, j_sat, tc.nav.data.glo_ch);
                    const double lam_ref =
                        (static_cast<std::size_t>(f) < lams.size()) ? lams[static_cast<std::size_t>(f)] : 0.0;
                    const double lam_j =
                        (static_cast<std::size_t>(f) < lams_j.size()) ? lams_j[static_cast<std::size_t>(f)] : 0.0;
                    if (lam_ref <= 0.0 || lam_j <= 0.0) continue;

                    const double cp_ref_r = obs.L(iu[static_cast<std::size_t>(ref_idx)], f) * lam_ref;
                    const double cp_ref_b = obsb->L(ir_ref, f) * lam_ref;
                    const double cp_j_r = obs.L(iu[static_cast<std::size_t>(j_idx)], f) * lam_j;
                    const double cp_j_b = obsb->L(ir_j, f) * lam_j;
                    if (cp_ref_r == 0.0 || cp_ref_b == 0.0 || cp_j_r == 0.0 || cp_j_b == 0.0) {
                        continue;
                    }

                    res.visible_sat_freqs.insert({ref_sat, f});
                    res.visible_sat_freqs.insert({j_sat, f});
                    const gtsam::Key key_n_ref = resolve_arc_amb_key(
                        tc, graph, values, new_amb, existing_estimate, ref_sat, f);
                    const gtsam::Key key_n_j = resolve_arc_amb_key(
                        tc, graph, values, new_amb, existing_estimate, j_sat, f);
                    init_dd_ambiguity_priors(
                        tc, graph, values, new_amb, existing_estimate, f,
                        std::array<AmbSeedItem, 2>{{
                            {ref_sat, key_n_ref, cp_ref_r, cp_ref_b, pr_ref_r, pr_ref_b, lam_ref},
                            {j_sat, key_n_j, cp_j_r, cp_j_b, pr_j_r, pr_j_b, lam_j},
                        }},
                        res.seeded_sat_freqs);
                    const gtsam::Key key_ifb = resolve_ifb_key(
                        graph, values, existing_estimate, f, glo_ifb_keys,
                        tc.sat_states().glo_ifb, 'g', 0.5, 1e-4);
                    const double delta_ch = static_cast<double>(
                        glo_channel(tc.nav.data.glo_ch, ref_sat) -
                        glo_channel(tc.nav.data.glo_ch, j_sat));

                    auto factor = std::make_shared<DoubleDifferenceCarrierPhaseIfbFactorArm>(
                        key_pose, key_n_ref, key_n_j, key_ifb,
                        cp_ref_r, cp_ref_b, cp_j_r, cp_j_b,
                        ref_pt, j_pt, ref_base_pt, j_base_pt,
                        tc.base_pt, lam_ref, lam_j, delta_ch,
                        lever, tc.ecef_T_nav, cauchy_noise(sigma_cp));
                    graph.add(factor);
                    tc.last_cp_factors().push_back(
                        CpFactorRecord{ref_sat, j_sat, f, 0.0, sigma_cp, factor});
                    res.n_dd += 1;
                    continue;
                }

                if (static_cast<std::size_t>(f) >= lams.size() ||
                    lams[static_cast<std::size_t>(f)] <= 0.0) {
                    continue;
                }
                const double lam = lams[static_cast<std::size_t>(f)];
                const double cp_ref_r = obs.L(iu[static_cast<std::size_t>(ref_idx)], f) * lam;
                const double cp_ref_b = obsb->L(ir_ref, f) * lam;
                const double cp_j_r = obs.L(iu[static_cast<std::size_t>(j_idx)], f) * lam;
                const double cp_j_b = obsb->L(ir_j, f) * lam;
                if (cp_ref_r == 0.0 || cp_ref_b == 0.0 || cp_j_r == 0.0 || cp_j_b == 0.0) {
                    continue;
                }

                res.visible_sat_freqs.insert({ref_sat, f});
                res.visible_sat_freqs.insert({j_sat, f});
                const gtsam::Key key_n_ref = resolve_arc_amb_key(
                    tc, graph, values, new_amb, existing_estimate, ref_sat, f);
                const gtsam::Key key_n_j = resolve_arc_amb_key(
                    tc, graph, values, new_amb, existing_estimate, j_sat, f);
                init_dd_ambiguity_priors(
                    tc, graph, values, new_amb, existing_estimate, f,
                    std::array<AmbSeedItem, 2>{{
                        {ref_sat, key_n_ref, cp_ref_r, cp_ref_b, pr_ref_r, pr_ref_b, lam},
                        {j_sat, key_n_j, cp_j_r, cp_j_b, pr_j_r, pr_j_b, lam},
                    }},
                    res.seeded_sat_freqs);

                auto factor = std::make_shared<gtsam::DoubleDifferenceCarrierPhaseFactorArm>(
                    key_pose, key_n_ref, key_n_j,
                    cp_ref_r, cp_ref_b, cp_j_r, cp_j_b,
                    ref_pt, j_pt, ref_base_pt, j_base_pt,
                    tc.base_pt, lam, lever, tc.ecef_T_nav, cauchy_noise(sigma_cp));
                graph.add(factor);
                tc.last_cp_factors().push_back(
                    CpFactorRecord{ref_sat, j_sat, f, lam, sigma_cp, factor});
                res.n_dd += 1;
            }
        }
    }

    for (const auto& [sf, k] : new_amb) {
        tc.sat_states().get(sf.first, sf.second).amb_key = k;
    }
    return res;
}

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
    EpochInfo& info) {
    (void)el;
    if (obs_sd == nullptr || iu.empty() || obs.D.size() == 0) return;

    struct DopRow {
        int sat;
        gtsam::Point3 pos;
        gtsam::Point3 vel;
        double dop;
        double lam;
        double snr;
    };
    std::vector<DopRow> rows;
    rows.reserve(iu.size());

    const int n_cols = std::min(tc.nav.cfg.nf, static_cast<int>(obs.D.cols()));
    const bool has_s = (obs.S.size() > 0);
    for (std::size_t si = 0; si < iu.size(); ++si) {
        const int i_obs = iu[si];
        if (i_obs >= obs.D.rows()) continue;
        const int s = sat[si];
        std::vector<double> lams;
        bool lams_loaded = false;
        for (int f = 0; f < n_cols; ++f) {
            const double d_obs = obs.D(i_obs, f);
            if (d_obs == 0.0) continue;
            if (!lams_loaded) {
                lams = get_wavelengths(*obs_sd, s, tc.nav.data.glo_ch);
                lams_loaded = true;
            }
            if (static_cast<std::size_t>(f) < lams.size() &&
                lams[static_cast<std::size_t>(f)] > 0.0) {
                const double snr_v = (has_s && f < obs.S.cols()) ? obs.S(i_obs, f) : 0.0;
                rows.push_back(DopRow{
                    s,
                    gtsam::Point3(rs.row(i_obs).head<3>()),
                    gtsam::Point3(vs.row(i_obs).head<3>()),
                    d_obs,
                    lams[static_cast<std::size_t>(f)],
                    snr_v,
                });
                break;
            }
        }
    }

    if (rows.size() < 2) return;

    const double sigma0 = tc.cfg.dop_sigma0;
    std::vector<double> sigmas(rows.size());
    std::size_t i_ref = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        sigmas[i] = sigma0 * std::sqrt(snr_var_scale(rows[i].snr));
        if (sigmas[i] < sigmas[i_ref]) i_ref = i;
    }

    Eigen::Vector3d omega = Eigen::Vector3d::Zero();
    if (gyro_mean.has_value()) {
        const Eigen::Vector3d bias_gyro =
            tc.has_bias() ? tc.tc_bias.gyroscope() : Eigen::Vector3d::Zero();
        omega = *gyro_mean - bias_gyro;
    }

    const gtsam::Point3 rr(pred_ecef);
    const gtsam::Point3 omega_pt(omega);
    const auto& ref = rows[i_ref];
    const double sigma_ref = sigmas[i_ref];

    int n = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (i == i_ref) continue;
        const auto& row = rows[i];
        graph.emplace_shared<gtsam::SingleDifferenceDopplerFactorArm>(
            ImuGnssTc::Pose(key_idx), ImuGnssTc::Vel(key_idx),
            row.dop, ref.dop,
            row.lam, ref.lam,
            row.pos, row.vel,
            ref.pos, ref.vel,
            rr, tc.lever_arm_tc, tc.ecef_T_nav, omega_pt,
            cauchy_noise(std::hypot(sigmas[i], sigma_ref)), 0.0, 0.0);
        ++n;
    }
    info.doppler_sd_n = n;
    info.doppler_sd_ref = ref.sat;
}

bool add_nhc_factor(
    const ImuGnssTc& tc,
    gtsam::NonlinearFactorGraph& graph,
    int key_idx,
    const std::optional<Eigen::Vector3d>& gyro_mean) {
    const double sig_lat = tc.cfg.nhc_sigma_lat;
    const double sig_vert = tc.cfg.nhc_sigma_vert;
    if (sig_lat <= 0.0 || sig_vert <= 0.0) return false;

    Eigen::Vector3d omega = Eigen::Vector3d::Zero();
    if (gyro_mean.has_value()) {
        const Eigen::Vector3d bias_gyro =
            tc.has_bias() ? tc.tc_bias.gyroscope() : Eigen::Vector3d::Zero();
        omega = *gyro_mean - bias_gyro;
    }
    auto noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector2(sig_lat, sig_vert));
    graph.emplace_shared<gtsam::NhcFactorCalib>(
        ImuGnssTc::Pose(key_idx), ImuGnssTc::Vel(key_idx), ImuGnssTc::Mount(key_idx),
        omega, tc.nhc_lever(), noise);
    return true;
}

}  // namespace gnss_fgo

#include "gnss_fgo/slip.hpp"

#include "gnss_fgo/runner.hpp"
#include "gnss_fgo/utils.hpp"
#include "cssrlib/domain/timescale.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace gnss_fgo {

bool detect_gf_slip(const cssrlib::domain::Obs& obs,
                    int row,
                    int s,
                    const std::vector<double>& lams,
                    int nf,
                    std::map<SatFreqPair, double>& prev_gf,
                    double thres) {
    const int n_f = std::min({nf, static_cast<int>(lams.size()), static_cast<int>(obs.L.cols())});
    bool slipped = false;
    for (int fa = 0; fa < n_f; ++fa) {
        const double La = obs.L(row, fa);
        if (La == 0.0 || lams[static_cast<std::size_t>(fa)] <= 0.0) continue;
        for (int fb = fa + 1; fb < n_f; ++fb) {
            const double Lb = obs.L(row, fb);
            if (Lb == 0.0 || lams[static_cast<std::size_t>(fb)] <= 0.0) continue;
            const double gf = La * lams[static_cast<std::size_t>(fa)] -
                              Lb * lams[static_cast<std::size_t>(fb)];
            const SatFreqPair key{s, fa, fb};
            auto it = prev_gf.find(key);
            if (it != prev_gf.end() && it->second != 0.0 && std::abs(gf - it->second) > thres) {
                slipped = true;
            }
            prev_gf[key] = gf;
        }
    }
    return slipped;
}

std::set<int> detect_dop_slip(const cssrlib::domain::Obs& obs,
                              int row,
                              int s,
                              int nf,
                              double tow,
                              std::map<SatFreq, DopPrev>& prev_dop) {
    std::set<int> slipped;
    const int n_f = std::min({nf, static_cast<int>(obs.L.cols()), static_cast<int>(obs.D.cols())});
    for (int f = 0; f < n_f; ++f) {
        const double L_val = obs.L(row, f);
        const double D_val = obs.D(row, f);
        if (L_val == 0.0 || D_val == 0.0) continue;
        const SatFreq key{s, f};
        auto it = prev_dop.find(key);
        if (it != prev_dop.end()) {
            const double dt = tow - it->second.tow;
            if (dt > 0.0 && dt <= kDopSlipMaxDtS) {
                if (std::abs((L_val - it->second.L) + 0.5 * (D_val + it->second.D) * dt) >
                    kDopSlipThresCyc) {
                    slipped.insert(f);
                }
            }
        }
        prev_dop[key] = DopPrev{L_val, D_val, tow};
    }
    return slipped;
}

int integer_jump(double res_m, double lam, double sigma_m, double z) {
    if (lam <= 0.0 || !std::isfinite(res_m)) return 0;
    const int k = static_cast<int>(std::llround(res_m / lam));
    if (k != 0 && std::abs(res_m - static_cast<double>(k) * lam) <= z * sigma_m) {
        return k;
    }
    return 0;
}

std::pair<std::set<SatFreq>, std::set<SatFreq>> detect_postfit_slips(
    ImuGnssTc& tc,
    const gtsam::Values& est,
    const std::vector<CpFactorRecord>& cp_factors) {
    std::map<SatFreq, int> jumps;
    std::map<SatFreq, std::vector<std::pair<int, int>>> groups;

    for (const auto& rec : cp_factors) {
        if (rec.lam <= 0.0 || !rec.factor) continue;
        double res = 0.0;
        try {
            const gtsam::Vector v = rec.factor->unwhitenedError(est);
            if (v.size() < 1 || !std::isfinite(v[0])) continue;
            res = v[0];
        } catch (...) {
            continue;
        }
        groups[{rec.ref_sat, rec.freq}].emplace_back(
            rec.tgt_sat, integer_jump(res, rec.lam, rec.sigma));
    }

    for (const auto& [rf, items] : groups) {
        bool all_nonzero = (items.size() >= 2);
        std::set<int> ks;
        for (const auto& [j_sat, k] : items) {
            if (k == 0) all_nonzero = false;
            ks.insert(k);
        }
        if (all_nonzero) {
            jumps[rf] = (ks.size() == 1) ? -(*ks.begin()) : 0;
            continue;
        }
        jumps[rf] = 0;
        for (const auto& [j_sat, k] : items) {
            jumps[{j_sat, rf.second}] = k;
        }
    }

    auto& prev = tc.sat_states().postfit_jump;
    std::set<SatFreq> flagged;
    std::set<SatFreq> reset;
    for (const auto& [sf, k] : jumps) {
        if (k == 0) {
            prev.erase(sf);
            continue;
        }
        flagged.insert(sf);
        auto it = prev.find(sf);
        if (it != prev.end() && it->second == k) {
            reset.insert(sf);
            prev.erase(it);
        } else {
            prev[sf] = k;
        }
    }

    for (const auto& sf : reset) {
        SatState& st = tc.sat_states().get(sf.first, sf.second);
        st.amb_key.reset();
        st.amb_gen += 1;
    }
    return {flagged, reset};
}

std::pair<int, std::set<SatFreq>> detect_slips_and_reset_ambiguities(
    ImuGnssTc& tc,
    const cssrlib::domain::Obs& obs,
    const cssrlib::domain::Obs* obs_sd,
    const std::vector<int>& sat,
    const std::vector<int>& iu) {
    const int nf = tc.nav.cfg.nf;
    const std::size_t ns = sat.size();
    std::set<SatFreq> reset_keys;
    std::set<SatFreq> current_sats;
    const auto [week, tow] = cssrlib::domain::time2gpst(obs.t);
    (void)week;

    for (std::size_t i = 0; i < ns; ++i) {
        const int s = sat[i];
        const int row_u = iu[i];
        const std::vector<double> lams =
            (obs_sd != nullptr) ? get_wavelengths(*obs_sd, s, tc.nav.data.glo_ch)
                                : std::vector<double>{};
        for (int f = 0; f < nf; ++f) {
            current_sats.insert({s, f});
            SatState& st = tc.sat_states().get(s, f);
            st.outage_count = 0;
            if (row_u < obs.lli.rows() && f < obs.lli.cols() &&
                (obs.lli(row_u, f) & 1) != 0) {
                reset_keys.insert({s, f});
            }
        }
        if (nf >= 2 && lams.size() >= 2 &&
            detect_gf_slip(obs, row_u, s, lams, nf,
                           tc.sat_states().prev_gf_m, tc.cfg.thres_slip)) {
            for (int f = 0; f < nf; ++f) {
                reset_keys.insert({s, f});
            }
        }
        for (int f : detect_dop_slip(obs, row_u, s, nf, tow, tc.sat_states().prev_dop_phi)) {
            reset_keys.insert({s, f});
        }
    }

    const int maxout = tc.sat_states().maxout;
    for (auto& [key, st] : tc.sat_states().track) {
        if (current_sats.find(key) == current_sats.end()) {
            st.outage_count += 1;
            if (st.outage_count > maxout) {
                reset_keys.insert(key);
            }
        }
    }

    int n_reset = 0;
    for (const auto& key : reset_keys) {
        SatState& st = tc.sat_states().get(key.first, key.second);
        if (st.amb_key.has_value()) {
            st.amb_key.reset();
            ++n_reset;
        }
        st.amb_gen += 1;
    }
    return {n_reset, reset_keys};
}

}  // namespace gnss_fgo

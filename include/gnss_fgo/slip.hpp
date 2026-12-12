#pragma once

#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/structs.hpp"

#include <gtsam/inference/Key.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/Values.h>

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace gnss_fgo {

class ImuGnssTc;

using SatFreq = std::pair<int, int>;
using SatFreqPair = std::tuple<int, int, int>;  // (sat, fa, fb)

inline constexpr double kDopSlipThresCyc = 1.0;
inline constexpr double kDopSlipMaxDtS = 1.0;
inline constexpr double kPostfitZ = 3.29;

struct SatState {
    int outage_count = 0;
    std::optional<gtsam::Key> amb_key;
    int amb_gen = 0;
};

struct DopPrev {
    double L = 0.0;
    double D = 0.0;
    double tow = 0.0;
};

struct IfbState {
    std::optional<gtsam::Key> key;
    int gen = 0;
};

struct SatStateMap {
    std::map<SatFreq, SatState> track;
    std::map<SatFreqPair, double> prev_gf_m;
    std::map<SatFreq, DopPrev> prev_dop_phi;
    std::map<SatFreq, int> postfit_jump;
    std::map<cssrlib::domain::uGNSS, int> ref_sats;
    std::map<int, IfbState> glo_ifb;
    std::map<int, IfbState> glo_code_ifb;
    int maxout = 5;

    SatState& get(int sat, int freq) {
        return track[{sat, freq}];
    }

    std::map<SatFreq, gtsam::Key> amb_keys_dict() const {
        std::map<SatFreq, gtsam::Key> out;
        for (const auto& [sf, st] : track) {
            if (st.amb_key.has_value()) {
                out[sf] = *st.amb_key;
            }
        }
        return out;
    }
};

struct CpFactorRecord {
    int ref_sat = 0;
    int tgt_sat = 0;
    int freq = 0;
    double lam = 0.0;
    double sigma = 0.0;
    gtsam::NoiseModelFactor::shared_ptr factor;
};

/// Multi-frequency geometry-free (La - Lb) jump detector.
bool detect_gf_slip(const cssrlib::domain::Obs& obs,
                    int row,
                    int s,
                    const std::vector<double>& lams,
                    int nf,
                    std::map<SatFreqPair, double>& prev_gf,
                    double thres);

/// Per-frequency Doppler-aided cycle-slip detector: |dPhi + D_mean*dt|.
std::set<int> detect_dop_slip(const cssrlib::domain::Obs& obs,
                              int row,
                              int s,
                              int nf,
                              double tow,
                              std::map<SatFreq, DopPrev>& prev_dop);

/// Nonzero integer k if DDCP residual equals k*lam within z*sigma, else 0.
int integer_jump(double res_m, double lam, double sigma_m, double z = kPostfitZ);

/// Post-fit DDCP integer-jump check; returns (flagged, reset) (sat, freq) sets.
std::pair<std::set<SatFreq>, std::set<SatFreq>> detect_postfit_slips(
    ImuGnssTc& tc,
    const gtsam::Values& est,
    const std::vector<CpFactorRecord>& cp_factors);

/// LLI + multi-freq GF + Doppler-phase slip detection plus outage expiry.
std::pair<int, std::set<SatFreq>> detect_slips_and_reset_ambiguities(
    ImuGnssTc& tc,
    const cssrlib::domain::Obs& obs,
    const cssrlib::domain::Obs* obs_sd,
    const std::vector<int>& sat,
    const std::vector<int>& iu);

}  // namespace gnss_fgo

#include "gnss_fgo/config.hpp"
#include "gnss_fgo/runner.hpp"
#include "gnss_fgo/utils.hpp"

#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/structs.hpp"
#include "cssrlib/domain/timescale.hpp"
#include "cssrlib/fileio/reader.hpp"
#include "cssrlib/fileio/sync.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

struct RefPoint {
    double tow = 0.0;
    Eigen::Vector3d ecef = Eigen::Vector3d::Zero();
    Eigen::Vector3d vel = Eigen::Vector3d::Zero();
};

std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= line.size()) {
        const std::size_t pos = line.find(',', start);
        if (pos == std::string::npos) {
            out.push_back(line.substr(start));
            break;
        }
        out.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

std::string trim(const std::string& s) {
    std::size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    std::size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::vector<RefPoint> load_reference_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open reference CSV: " + path);
    }
    std::string header;
    if (!std::getline(in, header)) return {};
    const auto cols = split_csv(header);
    auto col_idx = [&](const std::string& name) -> int {
        for (std::size_t i = 0; i < cols.size(); ++i) {
            if (trim(cols[i]) == name) return static_cast<int>(i);
        }
        return -1;
    };
    const int i_tow = col_idx("GPS TOW (s)");
    const int i_x = col_idx("ECEF X (m)");
    const int i_y = col_idx("ECEF Y (m)");
    const int i_z = col_idx("ECEF Z (m)");
    const int i_ve = col_idx("East Velocity (m/s)");
    const int i_vn = col_idx("North Velocity (m/s)");
    const int i_vu = col_idx("Up Velocity (m/s)");
    if (i_tow < 0 || i_x < 0 || i_y < 0 || i_z < 0 || i_ve < 0 || i_vn < 0 || i_vu < 0) {
        throw std::runtime_error("Reference CSV missing required columns");
    }

    std::vector<RefPoint> ref;
    ref.reserve(20000);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const auto f = split_csv(line);
        const int mx = std::max({i_tow, i_x, i_y, i_z, i_ve, i_vn, i_vu});
        if (static_cast<int>(f.size()) <= mx) continue;
        RefPoint p;
        p.tow = std::stod(f[static_cast<std::size_t>(i_tow)]);
        p.ecef = Eigen::Vector3d(std::stod(f[static_cast<std::size_t>(i_x)]),
                                 std::stod(f[static_cast<std::size_t>(i_y)]),
                                 std::stod(f[static_cast<std::size_t>(i_z)]));
        p.vel = Eigen::Vector3d(std::stod(f[static_cast<std::size_t>(i_ve)]),
                                std::stod(f[static_cast<std::size_t>(i_vn)]),
                                std::stod(f[static_cast<std::size_t>(i_vu)]));
        ref.push_back(p);
    }
    return ref;
}

double env_double(const char* name, double def) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def;
    try {
        return std::stod(v);
    } catch (...) {
        return def;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <rover.obs> <base.obs> <nav_file> <imu.csv> <reference.csv>\n";
        return 1;
    }

    const std::string obsfile = argv[1];
    const std::string basefile = argv[2];
    const std::string navfile = argv[3];
    const std::string imufile = argv[4];
    const std::string reffile = argv[5];

    const auto t_start = std::chrono::steady_clock::now();

    const int nav_nf = 3;
    cssrlib::fileio::rnxdec dec;
    cssrlib::fileio::rnxdec decb;
    if (dec.decode_obsh(obsfile) < 0 || decb.decode_obsh(basefile) < 0) {
        std::cerr << "Error: failed to decode RINEX observation headers\n";
        return 1;
    }

    const std::set<cssrlib::domain::uGNSS> systems = {
        cssrlib::domain::uGNSS::GPS,
        cssrlib::domain::uGNSS::GAL,
        cssrlib::domain::uGNSS::QZS,
        cssrlib::domain::uGNSS::BDS,
        cssrlib::domain::uGNSS::GLO,
    };
    auto [sigs, sigsb] = cssrlib::fileio::auto_detect_signals(
        dec.sig_map, &decb.sig_map, nav_nf,
        {cssrlib::domain::uTYP::C, cssrlib::domain::uTYP::L, cssrlib::domain::uTYP::S},
        systems, false);

    // Add rover Doppler on the same picked bands
    std::map<cssrlib::domain::uGNSS, std::vector<int>> rov_picks_by_sys;
    for (const auto& s : sigs) {
        if (s.typ != cssrlib::domain::uTYP::L) continue;
        const int band = static_cast<int>(s.sig) / 100;
        auto& bands = rov_picks_by_sys[s.sys];
        if (std::find(bands.begin(), bands.end(), band) == bands.end()) {
            bands.push_back(band);
        }
    }
    for (const auto& [sys_id, bands] : rov_picks_by_sys) {
        auto sm_it = dec.sig_map.find(sys_id);
        if (sm_it == dec.sig_map.end()) continue;
        std::map<int, cssrlib::domain::rSigRnx> rov_typ_d;
        for (const auto& [_idx, sig] : sm_it->second) {
            (void)_idx;
            if (sig.typ == cssrlib::domain::uTYP::D) {
                rov_typ_d[static_cast<int>(sig.sig) / 100] = sig;
            }
        }
        for (int band : bands) {
            auto dit = rov_typ_d.find(band);
            if (dit != rov_typ_d.end()) sigs.push_back(dit->second);
        }
    }

    dec.setSignals(sigs);
    decb.setSignals(sigsb);

    cssrlib::domain::Nav nav(nav_nf);
    dec.decode_nav(navfile, nav);
    for (const auto& [k, v] : dec.glo_ch) {
        nav.data.glo_ch[k] = v;
    }

    const Eigen::Vector3d base_ecef = decb.pos;
    if (base_ecef.norm() == 0.0) {
        std::cerr << "Error: base position not found in RINEX header\n";
        return 1;
    }

    const auto ref = load_reference_csv(reffile);
    std::vector<double> ref_tows(ref.size());
    for (std::size_t i = 0; i < ref.size(); ++i) ref_tows[i] = ref[i].tow;

    const auto imu_data = gnss_fgo::load_imu_csv(imufile);
    std::printf("Loaded %zu IMU samples, %zu reference points\n",
                imu_data.size(), ref.size());

    const char* lever_env = std::getenv("LEVER_ARM");
    const Eigen::Vector3d lever_arm = gnss_fgo::parse_vec3(
        (lever_env && lever_env[0]) ? std::string(lever_env) : "0.31,0,0.55",
        Eigen::Vector3d(0.31, 0.0, 0.55));

    nav.cfg.rb = base_ecef;
    nav.cfg.pmode = 1;
    nav.cfg.ephopt = 0;
    const Eigen::Vector3d pos0 = (dec.pos.norm() > 0.0) ? dec.pos : base_ecef;

    gnss_fgo::ImuGnssTc tc(nav, pos0, base_ecef, imu_data, lever_arm);

    int nep = 1000000000;
    std::string nep_label = "all (until rover end)";
    if (const char* nep_env = std::getenv("MAX_EP"); nep_env && nep_env[0]) {
        const std::string s(nep_env);
        if (s != "all" && s != "auto" && s != "0") {
            nep = std::stoi(s);
            nep_label = s;
        }
    }

    std::printf("Base: [%.4f, %.4f, %.4f]\n", base_ecef[0], base_ecef[1], base_ecef[2]);
    std::printf("Lever arm (FLU input): [%.3f, %.3f, %.3f]\n",
                lever_arm[0], lever_arm[1], lever_arm[2]);
    std::printf("Max epochs: %s\n\n", nep_label.c_str());

    const double maxage = env_double("BASE_MAXAGE", 30.0);
    const bool quiet = (std::getenv("QUIET") != nullptr);

    struct Rec {
        std::string tag;
        double err3d = 0.0;
        Eigen::Vector3d enu = Eigen::Vector3d::Zero();
    };
    std::vector<Rec> results;
    double ref_match_dt_max = 0.0;
    int ne = 0;

    cssrlib::fileio::sync_obs_hold(
        dec, decb,
        [&](const cssrlib::fileio::SyncedEpoch& se) -> bool {
            if (ne >= nep) return false;
            const auto [week, tow_obs] = cssrlib::domain::time2gpst(se.obs.t);
            (void)week;

            // Nearest reference point by TOW
            auto it = std::lower_bound(ref_tows.begin(), ref_tows.end(), tow_obs);
            std::size_t ri_ref = 0;
            if (it == ref_tows.end()) {
                ri_ref = ref_tows.size() - 1;
            } else if (it == ref_tows.begin()) {
                ri_ref = 0;
            } else {
                const std::size_t i1 = static_cast<std::size_t>(it - ref_tows.begin());
                const std::size_t i0 = i1 - 1;
                ri_ref = (std::abs(ref_tows[i0] - tow_obs) <= std::abs(ref_tows[i1] - tow_obs))
                             ? i0
                             : i1;
            }
            ref_match_dt_max = std::max(ref_match_dt_max, std::abs(ref_tows[ri_ref] - tow_obs));
            const Eigen::Vector3d& ref_ecef = ref[ri_ref].ecef;
            const Eigen::Vector3d& ref_vel = ref[ri_ref].vel;

            const auto res = tc.process(se.obs, se.obsb ? &(*se.obsb) : nullptr);
            const Eigen::Vector3d enu_err =
                cssrlib::domain::ecef2enu(cssrlib::domain::ecef2pos(ref_ecef),
                                          res.sol_ecef - ref_ecef);
            const double err_3d = (res.sol_ecef - ref_ecef).norm();
            results.push_back(Rec{res.tag, err_3d, enu_err});

            if (!quiet) {
                const double vel_mag = std::hypot(ref_vel[0], ref_vel[1]);
                std::string extra;
                if (res.info.prev_pose_missing.has_value()) {
                    extra += " PREV_MISSING(k=" + std::to_string(*res.info.prev_pose_missing) + ")";
                }
                if (!res.info.error.empty()) {
                    extra += " ERR[" + res.info.error.substr(0, 120) + "]";
                }
                if (res.info.bias_acc.has_value()) {
                    if (res.info.n_slip > 0) extra += " slip=" + std::to_string(res.info.n_slip);
                    if (res.info.n_dd == 0) extra += " SKIP(ns=" + std::to_string(res.info.nsat) + ")";
                    if (res.info.nhc) extra += " NHC";
                    if (res.info.lambda_correction.has_value()) {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), " lcorr=%.3f", *res.info.lambda_correction);
                        extra += buf;
                    }
                }
                std::printf("Ep %3d: %s E=%+.4f N=%+.4f U=%+.4f 3D=%.4fm nb=%d vel=%.2f%s\n",
                            ne, res.tag.c_str(), enu_err[0], enu_err[1], enu_err[2],
                            err_3d, res.n_fixed, vel_mag, extra.c_str());
            }
            ++ne;
            return ne < nep;
        },
        maxage, 0.2);

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed_s =
        std::chrono::duration<double>(t_end - t_start).count();

    std::printf("\n============================================================\n");
    std::printf("IMU/GNSS TC Results (C++20): %zu epochs in %.3fs (%.1f ep/s)\n",
                results.size(), elapsed_s,
                results.empty() ? 0.0 : static_cast<double>(results.size()) / elapsed_s);
    std::printf("============================================================\n");
    std::printf("  ref match max|dt|: %.3fs\n", ref_match_dt_max);

    if (results.empty()) return 0;

    std::size_t n_fix = 0;
    double sum_e2 = 0.0, sum_n2 = 0.0, sum_u2 = 0.0, sum_3d2 = 0.0, sum_fix3d2 = 0.0;
    std::size_t n_lt50 = 0;
    std::vector<double> errs;
    errs.reserve(results.size());
    for (const auto& r : results) {
        errs.push_back(r.err3d);
        sum_3d2 += r.err3d * r.err3d;
        sum_e2 += r.enu[0] * r.enu[0];
        sum_n2 += r.enu[1] * r.enu[1];
        sum_u2 += r.enu[2] * r.enu[2];
        if (r.err3d < 0.5) ++n_lt50;
        if (r.tag == "FIX") {
            ++n_fix;
            sum_fix3d2 += r.err3d * r.err3d;
        }
    }
    std::sort(errs.begin(), errs.end());
    const double median = (errs.size() % 2 == 1)
                              ? errs[errs.size() / 2]
                              : 0.5 * (errs[errs.size() / 2 - 1] + errs[errs.size() / 2]);
    const double inv_n = 1.0 / static_cast<double>(results.size());
    std::printf("\nAll (%zu ep, %zu fix (%.1f%%), %zu flt):\n",
                results.size(), n_fix, 100.0 * static_cast<double>(n_fix) * inv_n,
                results.size() - n_fix);
    std::printf("  3D RMS: %.4fm, median: %.4fm, <50cm: %.1f%%\n",
                std::sqrt(sum_3d2 * inv_n), median,
                100.0 * static_cast<double>(n_lt50) * inv_n);
    std::printf("  E RMS:  %.4fm\n", std::sqrt(sum_e2 * inv_n));
    std::printf("  N RMS:  %.4fm\n", std::sqrt(sum_n2 * inv_n));
    std::printf("  U RMS:  %.4fm\n", std::sqrt(sum_u2 * inv_n));
    if (n_fix > 0) {
        std::printf("  Fix 3D RMS: %.4fm\n",
                    std::sqrt(sum_fix3d2 / static_cast<double>(n_fix)));
    }
    return 0;
}

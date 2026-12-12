#pragma once

#include <cmath>
#include <cstdlib>
#include <string>

namespace gnss_fgo {

// 1. Sensor datasheet specs (Tamagawa TAG300N1 / ADIS16505-2)
inline constexpr double kSpecAccelNoise = 2.84e-4;
inline constexpr double kSpecGyroNoise = 4.01e-5;
inline constexpr double kSpecAccelBiasStab = 3.14e-4;
inline constexpr double kSpecBiasCorrTimeS = 1000.0;
inline constexpr double kSpecGyroBiasRw = 9.70e-6;

// 2. Measured vehicle chassis vibration PSD (idling / urban driving)
inline constexpr double kVibAccelNoise = 2.83e-3;
inline constexpr double kVibGyroNoise = 4.01e-3;

// 3. Combined effective white noise PSDs
inline double default_imu_accel_noise() {
    return std::hypot(kSpecAccelNoise, kVibAccelNoise);
}
inline double default_imu_gyro_noise() {
    return std::hypot(kSpecGyroNoise, kVibGyroNoise);
}
inline double default_imu_accel_bias_sigma() {
    return kSpecAccelBiasStab / std::sqrt(kSpecBiasCorrTimeS);
}
inline constexpr double kDefaultImuGyroBiasSigma = kSpecGyroBiasRw;

struct TcConfig {
    // 1. GNSS observation model
    double err_a = 0.003;
    double err_eratio_pr = 300.0;
    double elmin_deg = 15.0;
    double cnr_min_dbhz = 25.0;

    // 2. Non-holonomic vehicle constraint
    double nhc_sigma_lat = 0.3;
    double nhc_sigma_vert = 0.2;
    std::string nhc_lever = "0,0,0";
    double nhc_calib_rw = 1e-5;

    // 3. Cycle slip, ambiguity random walk, AR & sliding window
    double thres_slip = 0.15;
    double amb_rw_sigma = 0.001;
    int armode = 2;
    double fls_lag = 1.0;

    // SD Doppler sigma [m/s]
    double dop_sigma0 = 0.03;

    // 4. IMU noise PSDs
    double acc_noise = default_imu_accel_noise();
    double gyro_noise = default_imu_gyro_noise();
    double acc_bias_rw = default_imu_accel_bias_sigma();
    double gyro_bias_rw = kDefaultImuGyroBiasSigma;

    static TcConfig from_env() {
        TcConfig cfg;
        auto get_d = [](const char* name, double def) -> double {
            const char* v = std::getenv(name);
            if (!v || v[0] == '\0') return def;
            try {
                return std::stod(v);
            } catch (...) {
                return def;
            }
        };
        auto get_i = [](const char* name, int def) -> int {
            const char* v = std::getenv(name);
            if (!v || v[0] == '\0') return def;
            try {
                return std::stoi(v);
            } catch (...) {
                return def;
            }
        };
        auto get_s = [](const char* name, const std::string& def) -> std::string {
            const char* v = std::getenv(name);
            if (!v || v[0] == '\0') return def;
            return std::string(v);
        };

        cfg.err_a = get_d("ERR_A", cfg.err_a);
        cfg.err_eratio_pr = get_d("ERR_ERATIO_PR", cfg.err_eratio_pr);
        cfg.elmin_deg = get_d("ELMIN_DEG", cfg.elmin_deg);
        cfg.cnr_min_dbhz = get_d("CNR_MIN_DBHZ", cfg.cnr_min_dbhz);
        cfg.nhc_sigma_lat = get_d("NHC_SIGMA_LAT", cfg.nhc_sigma_lat);
        cfg.nhc_sigma_vert = get_d("NHC_SIGMA_VERT", cfg.nhc_sigma_vert);
        cfg.nhc_lever = get_s("NHC_LEVER", cfg.nhc_lever);
        cfg.nhc_calib_rw = get_d("NHC_CALIB_RW", cfg.nhc_calib_rw);
        cfg.thres_slip = get_d("THRES_SLIP", cfg.thres_slip);
        cfg.amb_rw_sigma = get_d("AMB_RW_SIGMA", cfg.amb_rw_sigma);
        cfg.armode = get_i("ARMODE", cfg.armode);
        cfg.fls_lag = get_d("FLS_LAG", cfg.fls_lag);
        cfg.dop_sigma0 = get_d("DOP_SIGMA0", cfg.dop_sigma0);
        cfg.acc_noise = get_d("ACC_NOISE", cfg.acc_noise);
        cfg.gyro_noise = get_d("GYRO_NOISE", cfg.gyro_noise);
        cfg.acc_bias_rw = get_d("ACC_BIAS_RW", cfg.acc_bias_rw);
        cfg.gyro_bias_rw = get_d("GYRO_BIAS_RW", cfg.gyro_bias_rw);
        return cfg;
    }
};

}  // namespace gnss_fgo

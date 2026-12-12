# Tightly-Coupled GNSS/IMU Factor Graph Optimization (Pure C++20)

Pure C++20 implementation of the tightly-coupled multi-GNSS RTK + IMU factor-graph optimizer (`ImuGnssTc`), linking directly against C++ GTSAM 4.3+ and the pure C++20 port of `cssrlib`.

## Layout

- `include/gnss_fgo/`: Public C++20 headers (`config.hpp`, `utils.hpp`, `slip.hpp`, `dd_ifb_factors.hpp`, `factors.hpp`, `ar.hpp`, `runner.hpp`)
- `src/`: Library sources (`libgnss_fgo.a`)
- `examples/run_imu_gnss_tc.cpp`: Sequential IMU/GNSS TC CLI
- `tests/test_gnss_fgo.cpp`: CTest unit test suite

## Build & Test

Requires a C++20 compiler, CMake >= 3.20, Ninja, Eigen3, a built C++ GTSAM tree (`-DCMAKE_PREFIX_PATH=<gtsam_build>`), and the pure C++20 `cssrlib` repo (`-DCSSRLIB_DIR=/path/to/cssrlib-numba`).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/home/ubuntu/gtsam/build \
  -DCSSRLIB_DIR=/home/ubuntu/cssrlib-numba
cmake --build build
ctest --test-dir build --output-on-failure
```

## Run

```bash
MAX_EP=500 ./build/run_imu_gnss_tc \
  data/PPC-Dataset/nagoya/run1/rover.obs \
  data/PPC-Dataset/nagoya/run1/base.obs \
  data/PPC-Dataset/nagoya/run1/base.nav \
  data/PPC-Dataset/nagoya/run1/imu.csv \
  data/PPC-Dataset/nagoya/run1/reference.csv
```

All `TcConfig` parameters (`ERR_A`, `ERR_ERATIO_PR`, `ELMIN_DEG`, `CNR_MIN_DBHZ`, `NHC_SIGMA_LAT`, `NHC_SIGMA_VERT`, `NHC_LEVER`, `NHC_CALIB_RW`, `THRES_SLIP`, `AMB_RW_SIGMA`, `ARMODE`, `FLS_LAG`, `DOP_SIGMA0`, `ACC_NOISE`, `GYRO_NOISE`, `ACC_BIAS_RW`, `GYRO_BIAS_RW`) as well as `MAX_EP`, `LEVER_ARM`, `BASE_MAXAGE`, and `QUIET` are configurable via environment variables.

## Benchmark (`nagoya/run1`, `MAX_EP=500`)

| Implementation | Wall time | Fix rate | 3D RMS | Median | E / N / U RMS |
|---|---:|---:|---:|---:|---:|
| Python `cssrlib` + Python `gnss_fgo` | 43.60 s | 99.8% (499/500) | 0.1046 m | 0.1179 m | 0.0726 / 0.0423 / 0.0624 m |
| Pure C++20 (`feat/pure-cpp`) | **30.14 s** | **99.8% (499/500)** | **0.1046 m** | **0.1179 m** | **0.0726 / 0.0423 / 0.0624 m** |

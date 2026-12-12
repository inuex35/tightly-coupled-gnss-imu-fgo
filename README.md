# tightly-coupled-gnss-imu-fgo

[![DOI](https://zenodo.org/badge/github/1234333775.svg)](https://doi.org/10.5281/zenodo.24919214)

**Open-source tightly-coupled GNSS RTK + IMU factor-graph optimization**

*carrier-phase RTK · LAMBDA AR · GTSAM · minimal parameters · ~2.5k LOC Python*

Turn raw **RINEX GNSS + 100 Hz IMU** logs into centimeter-accurate trajectories in deep urban canyons — **zero per-drive tuning** (just pass `LEVER_ARM`):

- **Run on your own data** — supply `rover.obs`, `base.obs`, `base.nav`, `imu.csv`, and `LEVER_ARM` for online-style **Sequential** or highest-accuracy **Batch** post-processing
- **Reproduce urban benchmarks** — end-to-end evaluation on 6 full urban drives in Tokyo & Nagoya ([PPC-Dataset](https://github.com/taroz/PPC-Dataset))
- **Embed or extend in Python** — call `ImuGnssTc` / `run_batch` as a library or swap GTSAM factors, robust noise, and AR strategies

![overview](docs/overview.png)

## What's inside

- **RTK**: Double-differenced pseudorange & carrier-phase factors with robust noise
- **AR**: LAMBDA + partial integer ambiguity resolution with fix-and-hold
- **IMU & velocity**: 100 Hz IMU preintegration, vehicle non-holonomic constraint (NHC), and Doppler velocity
- **Integrity**: Cycle-slip detection and automatic ambiguity reset
- **GTSAM**: DD, NHC, and SD Doppler factors upstream ([post](https://gtsam.org/2026/06/10/rtk-gnss-double-difference.html))

## Results

Measured on [PPC-Dataset](https://github.com/taroz/PPC-Dataset) with default settings:

### Sequential (`examples/run_imu_gnss_tc.py`) — online Fixed-Lag Smoother

| run         | length    | AllRMS  | median  | FixRMS  | fix %  | <50 cm | Max     |
|-------------|-----------|---------|---------|---------|--------|--------|---------|
| tokyo run1  | 11951 ep  |  0.45 m | 0.039 m | 0.11 m  | 79.3 % | 91.2 % |  7.19 m |
| tokyo run2  |  9151 ep  |  0.65 m | 0.031 m | 0.07 m  | 87.1 % | 95.4 % |  6.85 m |
| tokyo run3  | 15301 ep  |  0.37 m | 0.029 m | 0.07 m  | 91.2 % | 98.1 % |  6.06 m |
| nagoya run1 |  7651 ep  |  0.58 m | 0.114 m | 0.12 m  | 82.6 % | 93.3 % |  6.57 m |
| nagoya run2 |  9451 ep  |  1.02 m | 0.215 m | 0.47 m  | 72.0 % | 66.0 % |  3.23 m |
| nagoya run3 |  5201 ep  |  0.35 m | 0.119 m | 0.15 m  | 73.2 % | 94.4 % |  2.57 m |

![tokyo_defaults](docs/tokyo_defaults.png)

![nagoya_defaults](docs/nagoya_defaults.png)

### Batch (`examples/run_batch_tc.py`) — offline whole-run MAP smoothing

| run         | length    | AllRMS  | median  | FixRMS  | fix %  | <50 cm | Max     |
|-------------|-----------|---------|---------|---------|--------|--------|---------|
| tokyo run1  | 11951 ep  |  0.16 m | 0.039 m | 0.10 m  | 64.6 % | 97.4 % |  0.82 m |
| tokyo run2  |  9151 ep  |  0.17 m | 0.033 m | 0.07 m  | 66.3 % | 97.8 % |  1.22 m |
| tokyo run3  | 15301 ep  |  0.12 m | 0.032 m | 0.06 m  | 70.8 % | 99.5 % |  2.10 m |
| nagoya run1 |  7651 ep  |  0.39 m | 0.122 m | 0.13 m  | 61.3 % | 96.7 % |  5.50 m |
| nagoya run2 |  9451 ep  |  0.82 m | 0.197 m | 0.72 m  | 62.4 % | 62.9 % |  2.42 m |
| nagoya run3 |  5201 ep  |  0.23 m | 0.110 m | 0.21 m  | 64.8 % | 92.3 % |  0.92 m |

![tokyo_batch](docs/tokyo_batch.png)

![nagoya_batch](docs/nagoya_batch.png)

## Quick start

Linux x86_64, Python 3.12 (with [pixi](https://pixi.sh)):

```bash
pixi install
pixi run install-py
```

Or with `uv` (requires `g++`, `cmake`, `libboost-dev`, and `libeigen3-dev`):

```bash
uv venv && source .venv/bin/activate
uv pip install gtsam-develop scikit-build-core ninja
uv pip install --no-build-isolation -e .
```

The build also compiles `_cpp_frontend` (C++20 `cssrlib` DD front-end, RINEX observation decoder, and MLAMBDA). It uses `CSSRLIB_CPP_DIR` if a local checkout is present and otherwise fetches `inuex35/cssrlib-numba@feat/cpp-port` via CMake `FetchContent`. Set `GNSS_FGO_DISABLE_CPP=1` to fall back to the Python `cssrlib` backend.

Run from the CLI (`reference.csv` is optional; set `SAVE_NPZ` / `OUT_NPZ` to export trajectories, FIX flags, and residuals, and plot with `examples/plot_defaults.py`):

```bash
LEVER_ARM=0.31,0,0.55 python examples/run_imu_gnss_tc.py rover.obs base.obs base.nav imu.csv reference.csv
LEVER_ARM=0.31,0,0.55 python examples/run_batch_tc.py    rover.obs base.obs base.nav imu.csv reference.csv
```

Or call the batch pipeline from Python:

```python
from gnss_fgo.batch import load_imu_csv, prepare, run_batch

meas = prepare("rover.obs", "base.obs", "base.nav")
res = run_batch(meas, load_imu_csv("imu.csv"))  # res["tc_fix"], res["fix"]
```

## Architecture

Flat module layout under `src/gnss_fgo/`:

| Module | Role |
|---|---|
| `runner.py` | `ImuGnssTc.process(obs, obsb)` entry point and epoch flow (IMU prediction → slip check → factors → iSAM2 → `run_ar`) |
| `factors.py` | measurement → GTSAM factor builders (DD PR/CP, SD Doppler, NHC, ambiguity seeding) |
| `slip.py` | `SatStateMap` and cycle-slip detection (LLI, geometry-free, Doppler-phase) |
| `ar.py` | LAMBDA + partial AR with dimension-adaptive FFRT and full-AR fix-and-hold |
| `config.py` | `TcConfig` and `BatchConfig` |
| `utils.py` | geometry, IMU params/preintegration, signal auto-detection, Huber / Cauchy robust noise |
| `batch.py`, `batch_ar.py`, `batch_graph.py`, `batch_preparation.py` | offline whole-run batch TC pipeline, front-end prep, and global AR |
| `_cpp_accel.py`, `cpp/cpp_frontend_bindings.cpp` | optional C++20 `cssrlib` accelerator for DD front-end prep, RINEX obs decoding, and MLAMBDA (`GNSS_FGO_DISABLE_CPP=1` to disable) |

## Configuration

Minimal parameter surface — `TcConfig` has only **13** physical/statistical parameters (and `BatchConfig` shares its GNSS/NHC defaults), working out of the box with defaults and overridable via env vars (`ERR_A`, `DOP_SIGMA0`, `ARMODE`, `FLS_LAG`, `BATCH_SOLVER`, `LEVER_ARM`, …).

## License

BSD 3-Clause. Built on [GTSAM](https://github.com/borglab/gtsam) and [cssrlib](https://github.com/hirokawa/cssrlib); evaluated on [PPC-Dataset](https://github.com/taroz/PPC-Dataset).

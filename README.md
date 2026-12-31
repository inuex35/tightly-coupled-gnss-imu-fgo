# tightly-coupled-gnss-imu-fgo

[![DOI](https://zenodo.org/badge/github/1234333775.svg)](https://doi.org/10.5281/zenodo.24919214)

**Open-source tightly-coupled GNSS RTK + IMU factor-graph optimization**

*carrier-phase RTK · LAMBDA AR · GTSAM · minimal parameters · Python*

Turn raw **RINEX GNSS + 100 Hz IMU** logs into centimeter-accurate trajectories in deep urban canyons — **zero per-drive tuning** (just pass `LEVER_ARM`):

- **Run on your own data** — supply `rover.obs`, `base.obs`, `base.nav`, `imu.csv`, and `LEVER_ARM` for online-style **Sequential** or highest-accuracy **Batch** post-processing
- **Reproduce urban benchmarks** — end-to-end evaluation on 6 full urban drives in Tokyo & Nagoya ([PPC-Dataset](https://github.com/taroz/PPC-Dataset))
- **Embed or extend in Python** — call `ImuGnssTc` / `run_batch` as a library or swap GTSAM factors, robust noise, and AR strategies

![overview](docs/overview.png)

## What's inside

- **RTK**: Satellite differences for rover-minus-base pseudorange and carrier phase
- **AR**: LAMBDA + partial integer ambiguity resolution with fix-and-hold
- **IMU & velocity**: 100 Hz IMU preintegration, vehicle non-holonomic constraint (NHC), and rover Doppler with receiver clock drift removed by differencing
- **Integrity**: Cycle-slip detection and automatic ambiguity reset
- **GTSAM**: DD, NHC, and SD Doppler factors upstream ([post](https://gtsam.org/2026/06/10/rtk-gnss-double-difference.html))

## Results

For pseudorange, carrier phase and rover Doppler, both pipelines use the first satellite in each group as the reference. GTSAM accounts for the correlation introduced by the shared reference.
We evaluated six [PPC-Dataset](https://github.com/taroz/PPC-Dataset) drives with a
local GTSAM build and a lever arm of (0.31, 0, 0.55) m in the vehicle frame (forward, left, up).

Errors are 3D distances to ground truth. RMS, median, maximum and the percentage
below 50 cm include both FIX and FLOAT epochs. FIX RMS uses only FIX epochs.
Each total pools all 58,706 epochs across the six drives.
The batch results below predate the shared AR candidate checks described in
[Architecture](#architecture).

### Sequential (`examples/run_imu_gnss_tc.py`) — online Fixed-Lag Smoother

| Drive | Epochs | RMS (m) | Median (m) | FIX RMS (m) | FIX (%) | <50 cm (%) | Max (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tokyo run1 | 11,951 | 0.490 | 0.035 | 0.131 | 81.49 | 92.34 | 8.19 |
| Tokyo run2 | 9,151 | 0.578 | 0.030 | 0.069 | 87.29 | 95.53 | 6.54 |
| Tokyo run3 | 15,301 | 0.319 | 0.029 | 0.070 | 91.27 | 98.20 | 5.37 |
| Nagoya run1 | 7,651 | 0.402 | 0.114 | 0.115 | 83.24 | 95.07 | 5.07 |
| Nagoya run2 | 9,451 | 1.017 | 0.197 | 0.645 | 75.79 | 67.21 | 3.69 |
| Nagoya run3 | 5,201 | 0.372 | 0.121 | 0.354 | 72.87 | 94.46 | 3.08 |
| **Total** | 58,706 | 0.572 | 0.054 | 0.279 | 83.49 | 90.86 | 8.19 |

![tokyo_defaults](docs/tokyo_defaults.png)

![nagoya_defaults](docs/nagoya_defaults.png)

### Batch (`examples/run_batch_tc.py`) — offline whole-run MAP smoothing (GNC-GM)

| Drive | Epochs | RMS (m) | Median (m) | FIX RMS (m) | FIX (%) | <50 cm (%) | Max (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tokyo run1 | 11,951 | 0.155 | 0.034 | 0.133 | 73.78 | 96.59 | 0.71 |
| Tokyo run2 | 9,151 | 0.169 | 0.028 | 0.101 | 72.82 | 98.18 | 1.17 |
| Tokyo run3 | 15,301 | 0.107 | 0.030 | 0.060 | 71.60 | 99.28 | 1.30 |
| Nagoya run1 | 7,651 | 0.388 | 0.118 | 0.123 | 56.99 | 97.73 | 5.47 |
| Nagoya run2 | 9,451 | 0.836 | 0.203 | 0.773 | 63.62 | 63.63 | 2.37 |
| Nagoya run3 | 5,201 | 0.134 | 0.110 | 0.115 | 59.60 | 99.29 | 0.75 |
| **Total** | 58,706 | 0.382 | 0.051 | 0.315 | 67.98 | 92.62 | 5.47 |

![tokyo_batch](docs/tokyo_batch.png)

![nagoya_batch](docs/nagoya_batch.png)

## Quick start

Use GTSAM Python bindings with the `NhcFactor` overload that takes a `Pose3` vehicle-frame key. The older `4.3.2.dev202612301628` wheel interprets this key as a translation. Until a compatible wheel is available, use bindings built from GTSAM develop (tested at `af1376fae`) in place of the wheel below.

On Ubuntu (Python 3.12):

```bash
sudo apt-get install -y build-essential libeigen3-dev
uv venv --python 3.12
source .venv/bin/activate
uv pip install --pre --upgrade gtsam-develop
python -c 'import gtsam; assert hasattr(gtsam.NhcFactor, "body_P_vehicle"), "Update GTSAM for Pose3 NHC support"'
uv pip install -e .
```

Run sequential or batch processing:

```bash
LEVER_ARM=0.31,0,0.55 python examples/run_imu_gnss_tc.py rover.obs base.obs base.nav imu.csv reference.csv
LEVER_ARM=0.31,0,0.55 python examples/run_batch_tc.py rover.obs base.obs base.nav imu.csv
```

## Architecture

- **GNSS:** Correlated reference-difference RTK and Doppler factors in GTSAM, with signal-specific wavelengths, noise weights, and GLONASS inter-frequency bias estimation.
- **Optimization:** Sequential fixed-lag smoothing (iSAM2) and batch smoothing (GNC-GM), using shared GNSS and NHC factor builders and IMU preintegration.
- **Ambiguity resolution:** AmbiguityGraph, full and partial MLAMBDA with adaptive FFRT, and fix-and-hold. GLONASS ambiguities remain float.

Flat module layout under `src/gnss_fgo/`:

| Module | Role |
|---|---|
| `runner.py` | `ImuGnssTc.process(obs, obsb)` entry point and epoch flow (IMU prediction → slip check → factors → iSAM2 → `run_ar`) |
| `factors.py` | measurement → GTSAM factor builders (DD PR/CP, SD Doppler, NHC, ambiguity seeding) |
| `slip.py` | `SatStateMap` and cycle-slip detection (LLI, geometry-free, Doppler-phase) |
| `ar.py` | LAMBDA + partial AR with dimension-adaptive FFRT and full-AR fix-and-hold |
| `config.py` | `TcConfig` and `BatchConfig` |
| `utils.py` | geometry, IMU params/preintegration, signal auto-detection, Huber / Cauchy / Geman-McClure robust noise |
| `batch.py`, `batch_ar.py`, `batch_graph.py`, `batch_preparation.py` | offline whole-run batch TC pipeline (GNC-GM), front-end prep, and global AR |

## Configuration

Both solvers read GNSS, IMU and NHC settings from `TcConfig`. Override fields with uppercase environment variables.

- `NHC_LEVER` is the offset from the IMU to the rear axle in body coordinates (forward, left, up) in meters. It defaults to `0,0,0`. Use `LEVER_ARM` for the GNSS antenna offset.
- Both solvers use GTSAM's native `NhcFactor` with a `Pose3` vehicle frame. The prior centers the frame at zero rotation and `NHC_LEVER`. Roll and translation have tight but finite standard deviations (0.0001 rad and 0.0001 m per axis). Pitch and yaw have wider priors (0.03 rad sequential, 0.1 rad batch).
- Sequential processing links successive frames with a `BetweenFactorPose3` random walk. `NHC_CALIB_RW` sets the pitch and yaw standard deviation in rad per step. Roll and translation use 0.000001 rad and 0.000001 m per step. Batch processing shares one frame across the trajectory.
- Set either `NHC_SIGMA_LAT` or `NHC_SIGMA_VERT` to zero to disable the entire non-holonomic constraint in both solvers.

## License

BSD 3-Clause. Built on [GTSAM](https://github.com/borglab/gtsam) and [cssrlib](https://github.com/hirokawa/cssrlib); evaluated on [PPC-Dataset](https://github.com/taroz/PPC-Dataset).

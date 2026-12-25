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

- **RTK**: Clock projection for rover-minus-base pseudorange and carrier phase
- **AR**: LAMBDA + partial integer ambiguity resolution with fix-and-hold
- **IMU & velocity**: 100 Hz IMU preintegration, vehicle non-holonomic constraint (NHC), and rover Doppler with receiver clock drift projected out
- **Integrity**: Cycle-slip detection and automatic ambiguity reset
- **GTSAM**: DD, NHC, and SD Doppler factors upstream ([post](https://gtsam.org/2026/06/10/rtk-gnss-double-difference.html))

## Results

Both pipelines use clock projection for pseudorange, carrier phase and rover Doppler.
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

This repository is Python-only. It uses upstream GTSAM factors directly.
There is no local C++ extension or `_extra_factors` build step.

Use a GTSAM build with satellite-difference bindings for GLONASS and
`ClockElimination.Projection` support in both single-difference Doppler factors.
The December 23 wheel only covers the GLONASS requirement. If the check
below fails, install a compatible GTSAM build in the same environment.

Linux x86_64, Python 3.12 (with [pixi](https://pixi.sh)):

```bash
pixi install
pixi run install-py
```

Or with `uv` on Ubuntu 24.04. The `cssrlib` dependency in `pyproject.toml`
builds its own C++ backend and requires Eigen 3.4 and a C++20 compiler.

```bash
sudo apt-get install -y build-essential libeigen3-dev
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --pre 'gtsam-develop>=4.3.2.dev202612231738'
uv pip install -e .
```

Verify the GLONASS and Doppler bindings in the active environment (use `pixi run python` with pixi):

```bash
python -c "from gtsam import SatelliteDifferencePseudorangeFactor, SatelliteDifferencePseudorangeFactorArm, SatelliteDifferenceCarrierPhaseFactor, SatelliteDifferenceCarrierPhaseFactorArm"
python - <<'PY'
import gtsam as g
import numpy as np

mode = g.ClockElimination.Projection
arm = g.gnss.LeverArm(np.zeros(3), np.zeros(3))
g.SingleDifferenceDopplerFactor(0, mode, None)
g.SingleDifferenceDopplerFactorArm(1, 0, arm, mode, None)
PY
```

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

Batch cache version 3 stores one row per satellite and signal, with Doppler
columns matched by carrier band. Rebuild older caches (including version 2) to
apply the corrected Doppler and cycle-slip preparation. Set `CACHE` to a new
path to regenerate observations from RINEX. The output `cp_res` contains one
projected residual in meters per carrier row (`ARC >= 0`), including GLONASS.

## Architecture

The GNSS frontend supplies per-satellite wavelengths. Both pipelines use
GTSAM clock projection per constellation and frequency. For GLONASS, they link
channel corrections to separate code and phase IFB slopes per band with a
0.1 mm constraint standard deviation.

Both pipelines build integer cycles with `AmbiguityGraph` and require at least
five eligible satellites. They test the full MLAMBDA solution first, then
progressively smaller subsets in Z space. Each candidate needs at least 12
integer combinations, 99.5% bootstrapped success probability and a passing
dimension-dependent FFRT ratio. GLONASS ambiguities remain float.

Sequential AR uses GTSAM to condition the pose in the iSAM2 tangent space.
Only a full fix is held across updates. Batch AR applies the same criteria
to selected arc covariances. Setting `AR_RATIO` overrides FFRT for both full
and partial batch candidates. Only integer differences recoverable from the
fixed combinations can be merged across epochs. An epoch can inherit a FIX
from other epochs on the same continuous arcs, even when its own `ratio_pass`
is false. Each epoch still needs at least four independent resolved differences
across four or more satellites and at most 5 cm of carrier residual spread
within each resolved component.

Both pipelines convert rover
Doppler to range rate using each signal's wavelength and SNR-based noise.
GTSAM projects out the common receiver clock drift once per epoch.
This requires neither a reference satellite nor base-station Doppler.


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
- Set either `NHC_SIGMA_LAT` or `NHC_SIGMA_VERT` to zero to disable the entire non-holonomic constraint in both solvers.

## License

BSD 3-Clause. Built on [GTSAM](https://github.com/borglab/gtsam) and [cssrlib](https://github.com/hirokawa/cssrlib); evaluated on [PPC-Dataset](https://github.com/taroz/PPC-Dataset).

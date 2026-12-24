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
- **IMU & velocity**: 100 Hz IMU preintegration, vehicle non-holonomic constraint (NHC), and Doppler velocity
- **Integrity**: Cycle-slip detection and automatic ambiguity reset
- **GTSAM**: DD, NHC, and SD Doppler factors upstream ([post](https://gtsam.org/2026/06/10/rtk-gnss-double-difference.html))

## Results

These [PPC-Dataset](https://github.com/taroz/PPC-Dataset) benchmarks predate the migration to reference-free code and phase processing.

### Sequential (`examples/run_imu_gnss_tc.py`) — online Fixed-Lag Smoother

| run         | length    | AllRMS  | median  | FixRMS  | fix %  | <50 cm | Max     |
|-------------|-----------|---------|---------|---------|--------|--------|---------|
| tokyo run1  | 11951 ep  |  0.45 m | 0.038 m | 0.13 m  | 80.8 % | 91.3 % |  7.19 m |
| tokyo run2  |  9151 ep  |  0.65 m | 0.031 m | 0.08 m  | 87.0 % | 94.9 % |  6.86 m |
| tokyo run3  | 15301 ep  |  0.36 m | 0.028 m | 0.07 m  | 91.1 % | 98.1 % |  6.06 m |
| nagoya run1 |  7651 ep  |  0.53 m | 0.114 m | 0.12 m  | 82.6 % | 93.4 % |  5.95 m |
| nagoya run2 |  9451 ep  |  1.02 m | 0.216 m | 0.63 m  | 73.9 % | 66.4 % |  4.59 m |
| nagoya run3 |  5201 ep  |  0.25 m | 0.118 m | 0.14 m  | 74.0 % | 97.4 % |  3.20 m |

![tokyo_defaults](docs/tokyo_defaults.png)

![nagoya_defaults](docs/nagoya_defaults.png)

### Batch (`examples/run_batch_tc.py`) — offline whole-run MAP smoothing (GNC-GM)

| run         | length    | AllRMS  | median  | FixRMS  | fix %  | <50 cm | Max     |
|-------------|-----------|---------|---------|---------|--------|--------|---------|
| tokyo run1  | 11951 ep  |  0.16 m | 0.037 m | 0.14 m  | 78.1 % | 96.7 % |  0.75 m |
| tokyo run2  |  9151 ep  |  0.17 m | 0.031 m | 0.09 m  | 70.9 % | 97.1 % |  1.03 m |
| tokyo run3  | 15301 ep  |  0.12 m | 0.030 m | 0.06 m  | 75.4 % | 99.2 % |  2.01 m |
| nagoya run1 |  7651 ep  |  0.37 m | 0.121 m | 0.14 m  | 73.7 % | 97.1 % |  5.26 m |
| nagoya run2 |  9451 ep  |  0.81 m | 0.196 m | 0.77 m  | 68.9 % | 63.7 % |  2.37 m |
| nagoya run3 |  5201 ep  |  0.12 m | 0.105 m | 0.11 m  | 70.9 % | 99.3 % |  0.75 m |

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
python -c "import gtsam as g; g.SingleDifferenceDopplerFactor(0, g.ClockElimination.Projection, None)"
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

Batch cache version 2 stores one row per satellite and signal. Older pair-based
caches lack individual signal weights and GLONASS channels. Set `CACHE` to a new
path to regenerate observations from RINEX. The output `cp_res` contains one
projected residual in meters per carrier row (`ARC >= 0`), including GLONASS.

## Architecture

The GNSS frontend supplies per-satellite wavelengths. Both pipelines use
GTSAM clock projection per constellation and frequency. For GLONASS, they link
channel corrections to separate code and phase IFB slopes per band with a
0.1 mm constraint standard deviation.
`AmbiguityGraph` supplies the integer cycle basis. Batch AR projects selected
arc covariances onto these cycles and merges consistent integer constraints
across epochs. A batch FIX requires at least four independent differences
and four satellites. The residual spread within each resolved component must
be at most 5 cm. GLONASS ambiguities remain float. Both pipelines convert rover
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

Minimal parameter surface — `TcConfig` has only **13** physical/statistical parameters (and `BatchConfig` shares its GNSS/NHC defaults), working out of the box with defaults and overridable via env vars (`ERR_A`, `DOP_SIGMA0`, `ARMODE`, `FLS_LAG`, `BATCH_SOLVER`, `LEVER_ARM`, …).

## License

BSD 3-Clause. Built on [GTSAM](https://github.com/borglab/gtsam) and [cssrlib](https://github.com/hirokawa/cssrlib); evaluated on [PPC-Dataset](https://github.com/taroz/PPC-Dataset).

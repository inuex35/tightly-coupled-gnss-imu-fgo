# UrbanNav benchmark

Run with the same estimator defaults as PPC, except for the published-data
sensor conventions (lever arm, IMU noise, Doppler scale, and GNSS epoch interval). Raw
antenna-vs-reference error is the primary metric. The Tokyo FIX-fitted ENU
alignment is reported separately as a diagnostic, not absolute accuracy.

## Reproduce

Download GNSS/IMU/reference files from [UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset)
and the 1 Hz HKSC observations and navigation messages from
[Hong Kong SatRef](https://www.geodetic.gov.hk/en/rinex/ftp_RINEX.htm).
No LiDAR or camera data is required. For Tokyo, use
`Tokyo/Tokyo_Data/{Odaiba,Shinjuku}/` under `URBANNAV_DIR`.
For Hong Kong, use `HK-{Medium,Deep,Harsh}/` with `gnss/*.obs`,
`imu.csv` (Xsens), `gt.txt`, and `SatRef/` containing the decoded HKSC
1 Hz observation files (DOY 137 hour 02, 141 hour 06, 138 hours 03–04)
and merged RINEX 3 navigation files for those days. See the filenames in
`examples/run_urbannav.py`. Install the benchmark extra: `pip install -e ".[benchmark]"`.

```bash
python examples/run_urbannav.py Odaiba seq --data-dir /path/to/UrbanNav
python examples/run_urbannav.py Shinjuku batch --data-dir /path/to/UrbanNav
python examples/run_urbannav.py HK-Deep seq --data-dir /path/to/UrbanNav
```

The script saves prepared inputs and `seq.npz` or `batch.npz` in
`--work-dir` (default: `/tmp/urbannav_<sequence>`). `URBANNAV_DIR` can also
set the data root. Dataset defaults are in
[`urbannav_tokyo.yaml`](../examples/configs/urbannav_tokyo.yaml) and
[`urbannav_hk.yaml`](../examples/configs/urbannav_hk.yaml).
Override any setting with a YAML file, for example `custom.yaml`:

```yaml
DOP_SIGMA0: 0.05
ARMODE: 2
FLS_LAG: 2
LEVER_ARM: [-0.56, 0, -0.21]
```

Run with:

```bash
python examples/run_urbannav.py HK-Deep seq --data-dir /path/to/UrbanNav \
  --config custom.yaml --work-dir results/hk-deep --max-epochs 1000
```

- IMU: `ACC_NOISE`, `GYRO_NOISE`, `ACC_BIAS_RW`, `GYRO_BIAS_RW`
- GNSS: `ERR_A`, `ERR_ERATIO_PR`, `ELMIN_DEG`, `CNR_MIN_DBHZ`, `DOP_SIGMA0`, `DT_FILL`
- Vehicle: `LEVER_ARM`, `NHC_LEVER`, `NHC_SIGMA_LAT`, `NHC_SIGMA_VERT`, `NHC_CALIB_RW`
- Estimation: `MAX_EP`, `ARMODE` (seq: 0/off, 1/continuous, 2/fix-and-hold), `FLS_LAG` (seq), `AR_RATIO` and `BATCH_MAX_ITERS` (batch)

See [config.py](../src/gnss_fgo/config.py) for complete parameters and units.
Precedence: command-line epoch limit, environment variables, custom YAML,
dataset YAML, estimator defaults.

Epochs without ground truth within 0.1 s remain in the estimator but are
excluded from error statistics. Tokyo uses a 0.2 s gap-fill interval;
Hong Kong retains native 1 Hz observation epochs. AR is enabled by default.

HK-Tunnel is excluded because of the prolonged complete GNSS outage.

The Hong Kong splitter F9P shares the rear geodetic antenna with SPAN-CPT.
Use the Xsens-to-antenna FLU lever arm (-0.560, 0, -0.210) m
([UrbanNav #34](https://github.com/IPNL-POLYU/UrbanNavDataset/issues/34#issuecomment-1367958518)).
The Medium reference is exported at the shared antenna L1 phase center
([UrbanNav #95](https://github.com/IPNL-POLYU/UrbanNavDataset/issues/95#issuecomment-6394701200));
we assume the same reference-point convention for Deep and Harsh. The
shared RF antenna can induce correlated GNSS errors in the estimate and reference.

The F9P nominal Doppler scale is 0.05 m/s from its
[velocity accuracy specification](https://content.u-blox.com/sites/default/files/documents/ZED-F9P-01B_DataSheet_UBX-17051259.pdf)
(50% at 30 m/s), not a measured per-satellite Doppler standard deviation.
Hong Kong uses the dataset's published average-axis
[Xsens IMU parameters](https://github.com/IPNL-POLYU/UrbanNavDataset/blob/master/UrbanNav-HK-Medium-Urban-1/xsens_imu_param.yaml)
(identical for Medium, Deep and Harsh). The YAML format matches legacy
[imu_utils](https://github.com/gaowenliang/imu_utils), whose white-noise
export scales the one-second Allan deviation by the square root of sample
rate. We interpret the reported noise as sample noise and divide by
sqrt(400) for GTSAM's continuous-time density. One-second gyroscope Allan
deviations from stationary UrbanNav segments support this interpretation.
The legacy `w` fields represent bias instability rather than random-walk
density ([unit discussion](https://github.com/gaowenliang/imu_utils/issues/36));
the exact calibration tool version is not stated, so bias random-walk
values remain the previous Xsens-based approximations.
Tokyo's TAG264 noise parameters could not be verified; it uses the estimator's
TAG300-based approximations. The Tokyo lever arm is also unknown and assumed zero.
Other estimator parameters (including code/phase noise, QC, NHC and AR)
remain shared defaults, not receiver-specific specifications.

## Current results

GTSAM 4.3.2.dev202701011654, cssrlib-numba pinned by the project,
ambiguity resolution enabled. Batch results used SciPy 2.0.0rc1.
Sequential Doppler uses valid rover observations independently of common
rover/base observations, including epochs without common satellites.
Code and carrier-phase processing is unchanged.

### Raw antenna vs reference

| Sequence | Mode | GT epochs | FIX (%) | RMS (m) | Median (m) | <0.5 m (%) | <3 m (%) | FIX RMS (m) | Max (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Odaiba | seq | 6,206/6,206 | 50.98 | 0.791 | 0.722 | 2.27 | 99.92 | 0.722 | 5.68 |
| Odaiba | batch | 6,206/6,206 | 63.49 | 1.033 | 0.720 | 0.16 | 100.00 | 0.722 | 2.29 |
| Shinjuku | seq | 10,476/10,476 | 50.11 | 1.542 | 0.755 | 2.17 | 91.15 | 0.758 | 8.65 |
| Shinjuku | batch | 10,476/10,476 | 65.71 | 1.444 | 0.743 | 2.97 | 93.86 | 0.772 | 5.87 |
| HK-Medium | seq | 786/786 | 4.71 | 3.428 | 1.878 | 0.51 | 67.81 | 0.621 | 10.35 |
| HK-Deep | seq | 1,535/1,535 | 27.82 | 1.607 | 0.739 | 4.10 | 91.21 | 0.741 | 4.88 |
| HK-Harsh | seq | 2,312/3,350 | 5.93 | 5.472 | 3.141 | 0.91 | 47.40 | 1.601 | 19.18 |

### Tokyo datum-aligned diagnostic

The constant ENU offset is estimated from the FIX epochs of each result;
the aligned error is not absolute positioning accuracy.

| Sequence | Mode | Fitted ENU offset (m) | RMS (m) | Median (m) | <0.5 m (%) | <3 m (%) | FIX RMS (m) | Max (m) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Odaiba | seq | (-0.709, -0.009, -0.058) | 0.408 | 0.066 | 86.00 | 99.89 | 0.077 | 5.43 |
| Odaiba | batch | (-0.710, -0.011, -0.066) | 0.588 | 0.050 | 77.88 | 100.00 | 0.060 | 1.74 |
| Shinjuku | seq | (-0.721, -0.036, -0.073) | 1.459 | 0.107 | 81.41 | 90.25 | 0.159 | 9.01 |
| Shinjuku | batch | (-0.727, -0.033, -0.073) | 1.224 | 0.086 | 84.67 | 94.64 | 0.179 | 5.72 |

## Trajectories and error

Black lines denote ground truth. The left panels show FIX/FLOAT status;
the middle panels color the GT-matched trajectory by raw 3D error
(clipped at 3 m for visualization). The right panels show unclipped
3D error over time, with FIX epochs in green.

### Tokyo — sequential

![UrbanNav Tokyo sequential trajectories and errors](urbannav_tokyo_seq.png)

### Hong Kong — sequential

![UrbanNav Hong Kong sequential trajectories and errors](urbannav_hk_seq.png)

Regenerate the figures from saved NPZ results using the plot extra
(`pip install -e ".[plot]"`), for example:

```bash
python examples/plot_urbannav.py Odaiba=results/Odaiba-seq/seq.npz \
  Shinjuku=results/Shinjuku-seq/seq.npz -o docs/urbannav_tokyo_seq.png
```

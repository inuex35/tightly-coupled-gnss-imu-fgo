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
`examples/run_urbannav.py`.

```bash
URBANNAV_DIR=/path/to/UrbanNav python examples/run_urbannav.py Odaiba seq
URBANNAV_DIR=/path/to/UrbanNav python examples/run_urbannav.py Shinjuku batch
URBANNAV_DIR=/path/to/UrbanNav python examples/run_urbannav.py HK-Deep seq
```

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
(identical for Medium, Deep and Harsh), derived from Allan variance analysis.
Tokyo's TAG264 noise parameters could not be verified; it uses the estimator's
TAG300-based approximations. The Tokyo lever arm is also unknown and assumed zero.
Other estimator parameters (including code/phase noise, QC, NHC and AR)
remain shared defaults, not receiver-specific specifications.

## Current results

GTSAM 4.3.2.dev202701011654, cssrlib-numba pinned by the project,
ambiguity resolution enabled. Batch results used SciPy 2.0.0rc1.

### Raw antenna vs reference

| Sequence | Mode | GT epochs | FIX (%) | RMS (m) | Median (m) | <0.5 m (%) | <3 m (%) | FIX RMS (m) | Max (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Odaiba | seq | 6,206/6,206 | 50.95 | 0.802 | 0.723 | 2.96 | 99.81 | 0.721 | 5.68 |
| Odaiba | batch | 6,206/6,206 | 63.49 | 1.033 | 0.720 | 0.16 | 100.00 | 0.722 | 2.29 |
| Shinjuku | seq | 10,476/10,476 | 50.32 | 2.789 | 0.760 | 1.92 | 86.94 | 1.776 | 12.58 |
| Shinjuku | batch | 10,476/10,476 | 65.71 | 1.444 | 0.743 | 2.97 | 93.86 | 0.772 | 5.87 |
| HK-Medium | seq | 786/786 | 4.58 | 3.540 | 1.457 | 3.31 | 81.81 | 0.619 | 18.94 |
| HK-Deep | seq | 1,535/1,535 | 27.56 | 1.196 | 0.742 | 4.04 | 99.41 | 0.736 | 5.33 |
| HK-Harsh | seq | 2,312/3,350 | 7.48 | 7.532 | 3.549 | 0.82 | 43.99 | 1.703 | 26.91 |

### Tokyo datum-aligned diagnostic

The constant ENU offset is estimated from the FIX epochs of each result;
the aligned error is not absolute positioning accuracy.

| Sequence | Mode | Fitted ENU offset (m) | RMS (m) | Median (m) | <0.5 m (%) | <3 m (%) | FIX RMS (m) | Max (m) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Odaiba | seq | (-0.709, -0.009, -0.058) | 0.449 | 0.070 | 84.66 | 99.81 | 0.058 | 5.43 |
| Odaiba | batch | (-0.710, -0.011, -0.066) | 0.588 | 0.050 | 77.88 | 100.00 | 0.060 | 1.74 |
| Shinjuku | seq | (-0.722, -0.036, -0.069) | 2.809 | 0.123 | 78.64 | 86.98 | 1.765 | 12.60 |
| Shinjuku | batch | (-0.727, -0.033, -0.073) | 1.224 | 0.086 | 84.67 | 94.64 | 0.179 | 5.72 |

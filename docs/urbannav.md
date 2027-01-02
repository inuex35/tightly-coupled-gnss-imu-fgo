# UrbanNav benchmark

Run with the same estimator defaults as PPC, except for the published-data
sensor conventions (lever arm, IMU noise, and GNSS epoch interval). Raw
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

## Current results

GTSAM 4.3.2.dev202701011654, cssrlib-numba pinned by the project,
ambiguity resolution enabled. Batch results used SciPy 2.0.0rc1.

### Raw antenna vs reference

| Sequence | Mode | GT epochs | FIX (%) | RMS (m) | Median (m) | <0.5 m (%) | <3 m (%) | FIX RMS (m) | Max (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Odaiba | seq | 6,206/6,206 | 50.97 | 0.791 | 0.722 | 3.06 | 99.84 | 0.721 | 5.68 |
| Odaiba | batch | 6,206/6,206 | 63.55 | 0.892 | 0.720 | 0.13 | 100.00 | 0.722 | 1.72 |
| Shinjuku | seq | 10,476/10,476 | 50.30 | 2.688 | 0.761 | 2.50 | 87.16 | 1.773 | 11.95 |
| Shinjuku | batch | 10,476/10,476 | 65.71 | 1.358 | 0.743 | 2.88 | 94.02 | 0.772 | 5.29 |
| HK-Medium | seq | 786/786 | 4.58 | 3.501 | 1.414 | 4.96 | 81.93 | 0.620 | 20.59 |
| HK-Deep | seq | 1,535/1,535 | 27.82 | 1.162 | 0.846 | 1.37 | 99.02 | 0.740 | 3.21 |
| HK-Harsh | seq | 2,312/3,350 | 7.40 | 5.893 | 3.052 | 0.09 | 49.26 | 1.710 | 25.02 |

### Tokyo datum-aligned diagnostic

The constant ENU offset is estimated from the FIX epochs of each result;
the aligned error is not absolute positioning accuracy.

| Sequence | Mode | Fitted ENU offset (m) | RMS (m) | Median (m) | <0.5 m (%) | <3 m (%) | FIX RMS (m) | Max (m) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Odaiba | seq | (-0.709, -0.009, -0.058) | 0.435 | 0.069 | 84.50 | 99.84 | 0.058 | 5.43 |
| Odaiba | batch | (-0.710, -0.011, -0.066) | 0.414 | 0.050 | 80.24 | 100.00 | 0.060 | 1.20 |
| Shinjuku | seq | (-0.722, -0.036, -0.069) | 2.703 | 0.125 | 78.77 | 87.10 | 1.762 | 11.97 |
| Shinjuku | batch | (-0.727, -0.033, -0.073) | 1.111 | 0.086 | 84.61 | 94.85 | 0.179 | 5.10 |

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
For Hong Kong, use `HK-{Medium,Deep,Harsh,Tunnel}/` with `gnss/*.obs`,
`imu.csv` (Xsens), `gt.txt`, and `SatRef/` containing the decoded HKSC
1 Hz observation files (DOY 137 hour 02, 141 hour 06, 138 hours 03–04 and 07)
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

## Historical results (December 2026, pre-v1.2.0)

The original PR measured these results on the older implementation.
Tokyo numbers use a FIX-fitted ENU offset; Hong Kong numbers are raw.
The updated benchmark is being rerun against the current implementation.

## Tokyo (`u-blox F9P`, 5 Hz) — ENU-Datum-Corrected

### Sequential

| Sequence | Epochs | FIX Rate | ALL median | ALL `<0.5 m` | ALL `<3 m` | ALL `<5 m` | ALL 3D RMS | FIX 3D RMS | ALL Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Odaiba** | 6,206 | 50.9% | 0.068 m | 83.9% | 100.0% | 100.0% | 0.366 m | 0.061 m | 2.28 m |
| **Shinjuku** | 10,476 | 49.8% | 0.114 m | 81.7% | 90.7% | 93.9% | 1.967 m | 0.168 m | 11.88 m |

### Batch (GNC-GM)

| Sequence | Epochs | FIX Rate | ALL median | ALL `<0.5 m` | ALL `<3 m` | ALL `<5 m` | ALL 3D RMS | FIX 3D RMS | ALL Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Odaiba** | 6,205 | 73.6% | 0.050 m | 82.8% | 100.0% | 100.0% | 0.561 m | 0.238 m | 1.68 m |
| **Shinjuku** | 10,475 | 76.5% | 0.085 m | 85.4% | 94.6% | 100.0% | 1.127 m | 0.359 m | 4.82 m |

## Hong Kong (`u-blox F9P splitter`, 1 Hz + SatRef `hksc`, Xsens MTi-10 Datasheet IMU) — Raw Antenna vs GT (Sequential)

| Sequence | Epochs | FIX Rate | ALL 3D RMS | ALL median | `<3 m` | ALL Max | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **HK-Medium (TST)** | 786 | 2.2% | 4.025 m | 1.666 m | 78.5% | 26.80 m | 1 Hz + extended `SKIP(ns=0)` blockage |
| **HK-Deep (Whampoa)** | 1,535 | 26.1% | 1.112 m | 0.873 m | 100.0% | 2.34 m | Includes ~0.6 m GT-to-antenna offset |
| **HK-Harsh (Mongkok)** | 2,312 | 4.1% | 5.765 m | 3.050 m | 49.1% | 24.60 m | GT-matched segment (2,312 / 3,350 ep) |
| **HK-Tunnel (CHTunnel)** | 288 | 28.1% | 964.9 m | 8.389 m | 38.5% | 2548.5 m | Includes full underwater tunnel outage |

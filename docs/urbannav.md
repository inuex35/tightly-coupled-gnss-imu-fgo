# UrbanNav Verification (Zero-Shot, Default TC Parameters)

Evaluated with `examples/run_urbannav.py` using default PPC parameters (no UrbanNav-specific tuning).
Note that UrbanNav Tokyo `reference.csv` has a constant ~0.72 m East base/datum ENU offset relative to the Trimble base RINEX header (identical across Odaiba and Shinjuku), so Tokyo metrics are reported after subtracting the fixed ENU median offset on FIX epochs; Hong Kong `gt.txt` is reported as raw antenna vs GT (includes ~0.6 m GT-to-antenna offset).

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

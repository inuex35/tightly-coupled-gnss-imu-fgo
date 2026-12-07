# UrbanNav Verification (Zero-Shot, Default TC Parameters)

Evaluated with `examples/run_urbannav.py` using default PPC parameters (no UrbanNav-specific tuning).
Note that UrbanNav Tokyo `reference.csv` and HK `gt.txt` are referenced to the vehicle INS/SPAN origin rather than the GNSS antenna (~0.6–0.7 m constant body-frame offset), so lever-arm-corrected metrics are reported alongside raw antenna-vs-GT numbers.

## Tokyo (`u-blox F9P`, 5 Hz) — Lever-Arm-Corrected (Sequential)

| Sequence | Epochs | FIX Rate | ALL median | ALL `<0.5 m` | ALL `<3 m` | ALL `<5 m` | ALL 3D RMS | FIX 3D RMS | ALL Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Odaiba** | 6,206 | 49.3% | 0.072 m | 70.2% | 100.0% | 100.0% | 0.634 m | 0.058 m | 2.53 m |
| **Shinjuku** | 10,476 | 50.3% | 0.126 m | 82.0% | 95.8% | 100.0% | 1.778 m | 0.172 m | 14.96 m |

- **Odaiba (Batch)**: FIX rate 57.4% (3,561 / 6,205); raw antenna-vs-GT FIX median 0.710 m, max 0.86 m.

## Hong Kong (`u-blox F9P splitter`, 1 Hz + SatRef `hksc`, Xsens MTi-10 Datasheet IMU) — Raw Antenna vs GT (Sequential)

| Sequence | Epochs | FIX Rate | ALL 3D RMS | ALL median | `<3 m` | ALL Max | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **HK-Medium (TST)** | 786 | 1.7% | 4.112 m | 2.179 m | 70.5% | 23.31 m | 1 Hz + extended `SKIP(ns=0)` blockage |
| **HK-Deep (Whampoa)** | 1,535 | 25.4% | 1.153 m | 1.040 m | 100.0% | 2.62 m | Includes ~0.6 m GT-to-antenna offset |
| **HK-Harsh (Mongkok)** | 2,312 | 4.3% | 7.005 m | 2.798 m | 51.7% | 35.69 m | GT-matched segment (2,312 / 3,350 ep) |
| **HK-Tunnel (CHTunnel)** | 288 | 32.3% | 700.4 m | 3.876 m | 48.3% | 1993.1 m | Includes full underwater tunnel outage |

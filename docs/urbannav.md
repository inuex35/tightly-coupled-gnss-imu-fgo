# UrbanNav Verification (Zero-Shot, Default TC Parameters)

Evaluated with `examples/run_urbannav.py` using default PPC parameters (no UrbanNav-specific tuning).
Note that UrbanNav Tokyo `reference.csv` and HK `gt.txt` are referenced to the vehicle INS/SPAN origin rather than the GNSS antenna (~0.6–0.7 m constant body-frame offset), so lever-arm-corrected metrics are reported alongside raw antenna-vs-GT numbers.

## Tokyo (`u-blox F9P`, 5 Hz) — Lever-Arm-Corrected (Sequential)

| Sequence | Epochs | FIX Rate | ALL median | ALL `<0.5 m` | ALL `<3 m` | ALL `<5 m` | ALL 3D RMS | FIX 3D RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Odaiba** | 6,206 | 42.7% | 0.081 m | 60.5% | 95.2% | 100.0% | 1.259 m | 0.034 m |
| **Shinjuku** | 10,476 | 48.8% | 0.165 m | 80.4% | 95.6% | 96.5% | 1.706 m | 0.162 m |

- **Odaiba (Batch)**: FIX rate 57.4% (3,561 / 6,205); raw antenna-vs-GT FIX median 0.710 m, max 0.86 m.

## Hong Kong (`u-blox F9P splitter`, 1 Hz + SatRef `hksc`, Xsens MTi-10 Datasheet IMU) — Raw Antenna vs GT (Sequential)

| Sequence | Epochs | FIX Rate | ALL 3D RMS | ALL median | `<3 m` | Notes |
|---|---:|---:|---:|---:|---:|---|
| **HK-Medium (TST)** | 786 | 1.7% | 4.207 m | 2.096 m | 70.5% | 1 Hz + extended `SKIP(ns=0)` blockage |
| **HK-Deep (Whampoa)** | 1,535 | 24.4% | 1.161 m | 1.013 m | 100.0% | Includes ~0.6 m GT-to-antenna offset |
| **HK-Harsh (Mongkok)** | 3,350 | 3.8% | 358.9 m | 4.764 m | — | Partial GT (`max|dt|=585 s`) |
| **HK-Tunnel (CHTunnel)** | 288 | 26.0% | 929.6 m | 78.28 m | — | Includes full underwater tunnel outage |

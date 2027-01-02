# UrbanNav benchmark

## Reproduce

Install the benchmark and plotting extras: `pip install -e ".[benchmark,plot]"`.

Download GNSS, IMU and reference files from [UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset) and 1 Hz HKSC observations/navigation from [SatRef](https://www.geodetic.gov.hk/en/rinex/ftp_RINEX.htm). Place Tokyo data in `Tokyo/Tokyo_Data/{Odaiba,Shinjuku}/`; Hong Kong data in `HK-{Medium,Deep,Harsh}/` (`gnss/*.obs`, `imu.csv`, `gt.txt`) and `SatRef/` (DOY 137 hour 02, 141 hour 06, 138 hours 03–04, plus daily merged RINEX 3 nav). See [runner](../examples/run_urbannav.py) for exact filenames.

```bash
python examples/run_urbannav.py Odaiba seq --data-dir /path/to/UrbanNav
python examples/run_urbannav.py Shinjuku batch --data-dir /path/to/UrbanNav
python examples/run_urbannav.py HK-Deep seq --data-dir /path/to/UrbanNav
```

Dataset settings: [Tokyo YAML](../examples/configs/urbannav_tokyo.yaml), [HK YAML](../examples/configs/urbannav_hk.yaml). Pass `--config custom.yaml` to override parameters; see [config.py](../src/gnss_fgo/config.py). Optional `--work-dir` sets the NPZ output directory, `--max-epochs` limits the run. Environment variables override YAML.

- F9P Doppler scale: 0.05 m/s ([nominal receiver velocity accuracy](https://content.u-blox.com/sites/default/files/documents/ZED-F9P-01B_DataSheet_UBX-17051259.pdf), not per-satellite measured noise).
- Tokyo: TAG300-based approximate IMU noise, unknown lever arm assumed zero, 0.2 s gap fill.
- Hong Kong: [published Xsens sample noise](https://github.com/IPNL-POLYU/UrbanNavDataset/blob/master/UrbanNav-HK-Medium-Urban-1/xsens_imu_param.yaml) divided by √400 ([legacy imu_utils units](https://github.com/gaowenliang/imu_utils/issues/36)); bias RW remains approximate. Rear splitter antenna lever arm (-0.56, 0, -0.21) m [FLU](https://github.com/IPNL-POLYU/UrbanNavDataset/issues/34#issuecomment-1367958518), [shared antenna reference](https://github.com/IPNL-POLYU/UrbanNavDataset/issues/95#issuecomment-6394701200) assumed for all HK sequences; correlated GNSS errors possible. Native 1 Hz epochs.

## Results

GTSAM 4.3.2.dev202701011654, project-pinned cssrlib, AR enabled, SciPy 2.0.0rc1 for batch. GT matched within 0.1 s; unmatched epochs excluded from statistics. HK-Tunnel excluded (prolonged GNSS outage).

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

Tokyo: FIX/FLOAT and datum-aligned 3D error (0–0.5 m color scale), using the fitted offsets in the table above. Hong Kong: raw GT-matched error (0–3 m color scale). Harsh epochs without GT are not error-colored.

### Tokyo — sequential

![UrbanNav Tokyo sequential trajectories and errors](urbannav_tokyo_seq.png)

### Tokyo — batch

![UrbanNav Tokyo batch trajectories and errors](urbannav_tokyo_batch.png)

### Hong Kong — sequential

![UrbanNav Hong Kong sequential trajectories and errors](urbannav_hk_seq.png)

```bash
python examples/plot_urbannav.py Odaiba=results/Odaiba-seq/seq.npz \
  Shinjuku=results/Shinjuku-seq/seq.npz --align-fix --map-only --clip 0.5 \
  -o docs/urbannav_tokyo_seq.png
```

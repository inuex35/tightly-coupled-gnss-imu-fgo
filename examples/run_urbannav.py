#!/usr/bin/env python3
"""Prepare and evaluate UrbanNav (Tokyo Odaiba/Shinjuku & Hong Kong) drives."""

import csv
import os
import re
import runpy
import sys
from pathlib import Path

import numpy as np
from cssrlib.gnss import ecef2pos, pos2ecef, xyz2enu

_REF_HDR = (
    "GPS TOW (s),GPS Week,Latitude (deg),Longitude (deg),Ellipsoid Height (m),"
    "ECEF X (m),ECEF Y (m),ECEF Z (m),Roll (deg),Pitch (deg),Heading (deg),"
    "East Velocity (m/s),North Velocity (m/s),Up Velocity (m/s)"
)
_IMU_HDR = (
    "GPS TOW (s),GPS Week,Acc X,Acc Y,Acc Z,"
    "Gyro X (deg/s),Gyro Y (deg/s),Gyro Z (deg/s)"
)


def _fix_rinex_bds_c1i(src: Path, dst: Path) -> None:
    """Map RINEX 3.02 BeiDou 1I observation codes to 2I for cssrlib."""
    with open(src) as f, open(dst, "w") as g:
        in_hdr = True
        for line in f:
            if in_hdr and line.startswith("C ") and "SYS / # / OBS TYPES" in line:
                line = re.sub(r"([CLDS])1I", r"\g<1>2I", line)
            if in_hdr and "END OF HEADER" in line:
                in_hdr = False
            g.write(line)


def _prepare_tokyo(name: str, data_root: Path, work: Path):
    src = data_root / "Tokyo" / "Tokyo_Data" / name
    rov, base = work / "rover.obs", work / "base.obs"
    _fix_rinex_bds_c1i(src / "rover_ublox.obs", rov)
    _fix_rinex_bds_c1i(src / "base_trimble.obs", base)

    m = np.loadtxt(src / "imu.csv", delimiter=",", skiprows=1)
    # UrbanNav Tokyo IMU is FRD [rad/s] -> body FLU [deg/s]
    imu_out = np.column_stack([
        m[:, 0], m[:, 1],
        m[:, 2], -m[:, 3], -m[:, 4],
        np.rad2deg(m[:, 5]), np.rad2deg(-m[:, 6]), np.rad2deg(-m[:, 7]),
    ])
    imu_csv = work / "imu_flu.csv"
    np.savetxt(imu_csv, imu_out, delimiter=",", header=_IMU_HDR, comments="")

    ref_csv = work / "reference.csv"
    with open(src / "reference.csv") as f, open(ref_csv, "w") as g:
        hdr = ",".join(c.strip() for c in f.readline().split(","))
        hdr = (hdr.replace("Velocity X (m/s)", "East Velocity (m/s)")
                  .replace("Velocity Y (m/s)", "North Velocity (m/s)")
                  .replace("Velocity Z (m/s)", "Up Velocity (m/s)"))
        g.write(hdr + "\n")
        g.write(f.read())

    # UrbanNav Tokyo has no published IMU->antenna lever arm (reference.csv is
    # aligned to the antenna up to a fixed ~0.72 m East base/datum offset).
    lever = "0,0,0"
    # Tamagawa TAG264 (50 Hz) shares the tactical MEMS family in utils.py defaults
    return rov, base, src / "base.nav", imu_csv, ref_csv, lever, "0.2", {}


def _prepare_hk(name: str, data_root: Path, work: Path):
    cases = {
        "HK-Medium": ("UrbanNav-HK-Medium-Urban-1.ublox.f9p.splitter.obs", "hksc_137_02.obs", "hksc_137.nav"),
        "HK-Deep": ("UrbanNav-HK-Deep-Urban-1.ublox.f9p.splitter.obs", "hksc_141_06.obs", "hksc_141.nav"),
        "HK-Harsh": ("UrbanNav-HK-Harsh-Urban-1.ublox.f9p.splitter.obs", "hksc_138_03.obs", "hksc_138.nav"),
        "HK-Tunnel": ("20210518.tunnel.cht.ublox.f9p.splitter.obs", "hksc_138_07.obs", "hksc_138.nav"),
    }
    rov_name, base_name, nav_name = cases[name]
    src = data_root / name
    satref = data_root / "SatRef"
    rov = src / "gnss" / rov_name
    base = work / "base.obs"
    _fix_rinex_bds_c1i(satref / base_name, base)

    with open(src / "gt.txt") as f:
        lines = [ln for ln in f if ln.strip() and ln.strip()[0].isdigit()]
    ref_rows = []
    for ln in lines:
        p = ln.split()
        if len(p) < 15:
            continue
        week, tow = int(float(p[1])), float(p[2])
        lat = float(p[3]) + np.sign(float(p[3]) or 1) * (float(p[4]) / 60.0 + float(p[5]) / 3600.0)
        lon = float(p[6]) + np.sign(float(p[6]) or 1) * (float(p[7]) / 60.0 + float(p[8]) / 3600.0)
        h = float(p[9])
        ecef = pos2ecef([np.deg2rad(lat), np.deg2rad(lon), h])
        ref_rows.append((tow, week, lat, lon, h, *ecef, float(p[15]), float(p[16]), float(p[17]), 0.0, 0.0, 0.0))
    ref_csv = work / "reference.csv"
    np.savetxt(ref_csv, ref_rows, delimiter=",", header=_REF_HDR, comments="")

    imu_rows = []
    with open(src / "imu.csv") as f:
        r = csv.reader(f)
        hdr = next(r)
        it = hdr.index("%time")
        igx, igy, igz = (hdr.index(f"field.angular_velocity.{a}") for a in "xyz")
        iax, iay, iaz = (hdr.index(f"field.linear_acceleration.{a}") for a in "xyz")
        for row in r:
            t_gps = float(row[it]) * 1e-9 - 315964800.0 + 18.0
            wk = int(t_gps // 604800.0)
            tow = t_gps - wk * 604800.0
            ax, ay, az = float(row[iax]), float(row[iay]), float(row[iaz])
            gx, gy, gz = float(row[igx]), float(row[igy]), float(row[igz])
            # UrbanNav HK Xsens IMU is RFU [rad/s] -> body FLU [deg/s]
            imu_rows.append((tow, wk, ay, -ax, az, np.rad2deg(gy), np.rad2deg(-gx), np.rad2deg(gz)))
    imu_csv = work / "imu_flu.csv"
    np.savetxt(imu_csv, imu_rows, delimiter=",", header=_IMU_HDR, comments="")
    # Xsens MTi-10 datasheet + vehicle vibration PSD (matching utils.py formulas):
    #   acc_n = hypot(60 ug/sqrt(Hz) = 5.88e-4, vib 2.83e-3) = 2.89e-3 m/s^2/sqrt(Hz)
    #   gyr_n = hypot(0.03 deg/s/sqrt(Hz) = 5.24e-4, vib 4.01e-3) = 4.04e-3 rad/s/sqrt(Hz)
    #   acc_w = 15 ug / sqrt(1000 s) = 1.47e-4 / 31.62 = 4.65e-6 m/s^2/sqrt(s)
    #   gyr_w = 18 deg/hr = 8.73e-5 rad/s (kept un-divided for thermal drift, as in utils.py)
    imu_cfg = {"ACC_NOISE": "2.89e-3", "GYRO_NOISE": "4.04e-3", "ACC_BIAS_RW": "4.65e-6", "GYRO_BIAS_RW": "8.73e-5"}
    return rov, base, satref / nav_name, imu_csv, ref_csv, "0,0.86,0.31", "none", imu_cfg


def _print_offset_corrected(npz_path: Path, ref_csv: Path, is_batch: bool, fixed_enu: bool) -> None:
    d = np.load(npz_path)
    R_e2n = xyz2enu(ecef2pos(d["base_xyz"]))
    sol = d["tc_fix"] if is_batch else d["sol_xyz"]
    valid = ~np.isnan(d["truth_xyz"]).any(axis=1)
    fix = (d["fix"].astype(bool) if is_batch else (d["smode"] == 4)) & valid
    err_enu = (sol - d["truth_xyz"]) @ R_e2n.T
    if fixed_enu:
        off = np.median(err_enu[fix], axis=0)
        e3 = np.linalg.norm(err_enu - off, axis=1)
        label = "ENU-datum-corrected"
    else:
        ref = np.loadtxt(ref_csv, delimiter=",", skiprows=1)
        idx = np.clip(np.searchsorted(ref[:, 0], d["tow"]), 0, len(ref) - 1)
        yaw = np.pi / 2.0 - np.deg2rad(ref[idx, 10])
        c, s = np.cos(yaw), np.sin(yaw)
        bx = c * err_enu[:, 0] + s * err_enu[:, 1]
        by = -s * err_enu[:, 0] + c * err_enu[:, 1]
        bz = err_enu[:, 2]
        off = np.array([np.median(bx[fix]), np.median(by[fix]), np.median(bz[fix])])
        off_enu = np.column_stack([c * off[0] - s * off[1], s * off[0] + c * off[1], np.full_like(c, off[2])])
        e3 = np.linalg.norm(err_enu - off_enu, axis=1)
        label = "Lever-corrected"
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    print(
        f"\n{label} ({off.round(3)} m, n={valid.sum()}): "
        f"ALL RMS={rms(e3[valid]):.3f}m med={np.median(e3[valid]):.3f}m max={e3[valid].max():.2f}m "
        f"<0.5m={100 * (e3[valid] < 0.5).mean():.1f}% <3m={100 * (e3[valid] < 3.0).mean():.1f}% | "
        f"FIX({100 * fix.sum() / valid.sum():.1f}%) RMS={rms(e3[fix]):.3f}m med={np.median(e3[fix]):.3f}m"
    )


def main():
    if len(sys.argv) < 2:
        print("Usage: python examples/run_urbannav.py <Odaiba|Shinjuku|HK-Medium|HK-Deep|HK-Harsh|HK-Tunnel> [seq|batch]")
        sys.exit(1)
    seq = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "seq"
    data_root = Path(os.environ.get("URBANNAV_DIR", "data/UrbanNav"))
    work = Path(f"/tmp/urbannav_{seq.lower()}")
    work.mkdir(parents=True, exist_ok=True)

    if seq in ("Odaiba", "Shinjuku"):
        rov, base, nav, imu, ref, lever, dt_fill, imu_cfg = _prepare_tokyo(seq, data_root, work)
    else:
        rov, base, nav, imu, ref, lever, dt_fill, imu_cfg = _prepare_hk(seq, data_root, work)

    out_npz = work / f"{mode}.npz"
    os.environ.setdefault("LEVER_ARM", lever)
    os.environ.setdefault("DT_FILL", dt_fill)
    for k, v in imu_cfg.items():
        os.environ.setdefault(k, v)
    os.environ["SAVE_NPZ" if mode == "seq" else "OUT_NPZ"] = str(out_npz)

    script = "examples/run_imu_gnss_tc.py" if mode == "seq" else "examples/run_batch_tc.py"
    sys.argv = [script, str(rov), str(base), str(nav), str(imu), str(ref)]
    runpy.run_path(script, run_name="__main__")
    _print_offset_corrected(out_npz, ref, is_batch=(mode == "batch"), fixed_enu=(seq in ("Odaiba", "Shinjuku")))


if __name__ == "__main__":
    main()

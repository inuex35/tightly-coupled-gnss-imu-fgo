#!/usr/bin/env python3
"""Prepare and evaluate UrbanNav (Tokyo Odaiba/Shinjuku & Hong Kong) drives."""

import argparse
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
    # TAG264 (50 Hz): published noise densities are unavailable; retain the
    # estimator's TAG300-based IMU defaults as an approximate profile.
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
        if len(p) < 18:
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
    # Legacy imu_utils-format calibration: n is sample noise, w is bias
    # instability (not bias diffusion). Convert n at 400 Hz to density;
    # retain the previous approximate Xsens bias random-walk parameters.
    imu_cfg = {
        "ACC_NOISE": str(1.1197412605492375e-02 / np.sqrt(400.0)),
        "GYRO_NOISE": str(1.0270904839480961e-02 / np.sqrt(400.0)),
        "ACC_BIAS_RW": "4.65e-6",
        "GYRO_BIAS_RW": "8.73e-5",
    }
    # Rear shared F9P antenna: Xsens->antenna RFU (0, -0.56, -0.21) m
    # (UrbanNav issue #34), converted to FLU.
    return rov, base, satref / nav_name, imu_csv, ref_csv, "-0.56,0,-0.21", "none", imu_cfg


def _print_metrics(npz_path: Path, *, tokyo: bool) -> None:
    """Report raw errors and a separately labelled Tokyo datum diagnostic."""
    with np.load(npz_path) as d:
        R_e2n = xyz2enu(ecef2pos(d["base_xyz"]))
        err_enu = (d["sol_xyz"] - d["truth_xyz"]) @ R_e2n.T
        valid = np.isfinite(err_enu).all(axis=1)
        fix = (d["smode"] == 4) & valid
    if not valid.any():
        print("No GT-matched epochs")
        return

    def report(label, errors):
        e3 = np.linalg.norm(errors[valid], axis=1)
        fixed = e3[fix[valid]]
        fix_rms = np.sqrt(np.mean(fixed ** 2)) if fixed.size else float("nan")
        print(
            f"{label}: n={valid.sum()}/{len(valid)} FIX={100*fix.sum()/valid.sum():.2f}% "
            f"RMS={np.sqrt(np.mean(e3 ** 2)):.4f}m median={np.median(e3):.4f}m "
            f"<0.5m={100*(e3 < 0.5).mean():.2f}% <3m={100*(e3 < 3).mean():.2f}% "
            f"FIX RMS={fix_rms:.4f}m max={e3.max():.4f}m"
        )

    report("Raw antenna vs GT", err_enu)
    if tokyo and fix.any():
        offset = np.median(err_enu[fix], axis=0)
        report(f"Aligned diagnostic (FIX-fitted ENU offset {offset.round(3)} m)",
               err_enu - offset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", choices=("Odaiba", "Shinjuku", "HK-Medium",
                                            "HK-Deep", "HK-Harsh", "HK-Tunnel"))
    parser.add_argument("mode", choices=("seq", "batch"), nargs="?", default="seq")
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    seq, mode = args.sequence, args.mode
    data_root = Path(os.environ.get("URBANNAV_DIR", "data/UrbanNav"))
    work = args.work_dir or Path(f"/tmp/urbannav_{seq.lower()}")
    work.mkdir(parents=True, exist_ok=True)

    if seq in ("Odaiba", "Shinjuku"):
        rov, base, nav, imu, ref, lever, dt_fill, imu_cfg = _prepare_tokyo(seq, data_root, work)
    else:
        rov, base, nav, imu, ref, lever, dt_fill, imu_cfg = _prepare_hk(seq, data_root, work)

    out_npz = work / f"{mode}.npz"
    os.environ.setdefault("LEVER_ARM", lever)
    os.environ.setdefault("DT_FILL", dt_fill)
    # F9P velocity accuracy is 0.05 m/s (50% at 30 m/s); use it as a
    # nominal raw Doppler scale, not a measured per-satellite standard deviation.
    os.environ.setdefault("DOP_SIGMA0", "0.05")
    for k, v in imu_cfg.items():
        os.environ.setdefault(k, v)
    os.environ["SAVE_NPZ" if mode == "seq" else "OUT_NPZ"] = str(out_npz)

    script = Path(__file__).with_name("run_imu_gnss_tc.py" if mode == "seq" else "run_batch_tc.py")
    out_npz.unlink(missing_ok=True)
    sys.argv = [str(script), str(rov), str(base), str(nav), str(imu), str(ref)]
    runpy.run_path(str(script), run_name="__main__")
    _print_metrics(out_npz, tokyo=seq in ("Odaiba", "Shinjuku"))


if __name__ == "__main__":
    main()

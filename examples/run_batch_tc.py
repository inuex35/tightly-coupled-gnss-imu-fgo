"""Batch (whole-run) tightly-coupled GNSS RTK + IMU on one drive.

Usage:
  python examples/run_batch_tc.py rover.obs base.obs base.nav imu.csv [reference.csv]

Env (besides the BatchConfig ones, see src/gnss_fgo/config.py):
  BASE_LLH   base antenna "lat,lon,h" [deg, deg, m]; default base.obs header.
             PPC-Dataset README: tokyo 35.66633426,139.79220181,59.82,
             nagoya 35.13470947,136.97757427,104.718
  LEVER_ARM  antenna in body FLU [m]; tokyo 0.31,0,0.55, nagoya 0.593,0.670,1.216
  CACHE      .npz of the front-end arrays: read if present, else written
  MAX_EP     process only the first MAX_EP rover epochs
  DT_FILL    gap-fill interval in seconds (default 0.2; none disables)
  OUT_NPZ    write trajectories, FIX flags and integer relations here

The LM solves run on gtsam.cuda (cuDSS) when available, else on the CPU.
"""
import os
import sys

import numpy as np

from gnss_fgo.batch import BatchConfig, load, load_imu_csv, prepare, run_batch, save
from gnss_fgo.config import observation_fill_from_env


def base_ecef_from_env():
    if "BASE_LLH" not in os.environ:
        return None
    from cssrlib.gnss import pos2ecef
    lat, lon, h = (float(v) for v in os.environ["BASE_LLH"].split(","))
    return pos2ecef(np.array([np.deg2rad(lat), np.deg2rad(lon), h]))


def reference_ecef(path, tow):
    """reference.csv ECEF (antenna phase centre) at the rover epochs; NaN if missing."""
    ref = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    out = np.full((len(tow), 3), np.nan)
    if not len(ref):
        return out
    times = ref[:, 0]
    right = np.clip(np.searchsorted(times, tow), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    sel = np.where(abs(times[left] - tow) <= abs(times[right] - tow), left, right)
    valid = abs(times[sel] - tow) <= 0.1 + 1e-8
    out[valid] = ref[sel[valid], 5:8]
    return out


def summary(name, est, truth, mask=None):
    e = np.linalg.norm(est - truth, axis=1)
    if mask is not None:
        e = e[mask]
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return f"{name:10s}: no epochs"
    return (f"{name:10s}: n={len(e):6d} RMS {np.sqrt(np.mean(e ** 2)):7.3f} m  "
            f"median {np.median(e):6.3f} m  <0.5 m {100 * np.mean(e < 0.5):5.1f}%  "
            f"<3 m {100 * np.mean(e < 3):5.1f}%  max {e.max():7.2f} m")


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    rover, base, nav, imu_csv = sys.argv[1:5]
    ref_csv = sys.argv[5] if len(sys.argv) > 5 else None
    cfg = BatchConfig()
    cache = os.environ.get("CACHE")
    max_ep = int(os.environ["MAX_EP"]) if "MAX_EP" in os.environ else None

    if cache and os.path.exists(cache):
        meas = load(cache)
        print(f"front end: loaded {cache}")
    else:
        meas = prepare(rover, base, nav, base_ecef_from_env(), max_ep,
                       elmin_deg=cfg.tc.elmin_deg, gf_jump=cfg.tc.thres_slip,
                       dt_fill=observation_fill_from_env(), cnr_min_dbhz=cfg.tc.cnr_min_dbhz)
        if cache:
            save(cache, meas)
    if max_ep and len(meas["tow"]) > max_ep:
        meas = dict(meas, tow=meas["tow"][:max_ep],
                    rows=meas["rows"][meas["rows"][:, 0] < max_ep],
                    dop=meas["dop"][meas["dop"][:, 0] < max_ep])

    out_npz = os.environ.get("OUT_NPZ") or os.environ.get("SAVE_NPZ")
    print(f"lever arm (FLU) {cfg.lever}, solver {cfg.solver}")
    res = run_batch(meas, load_imu_csv(imu_csv), cfg, compute_stds=bool(out_npz))

    if ref_csv:
        truth = reference_ecef(ref_csv, res["tow"])
        print(summary("GNSS-only", res["gnss_fix"], truth))
        print(summary("TC float", res["tc_float"], truth))
        print(summary("TC fix", res["tc_fix"], truth))
        print(summary("  FIX", res["tc_fix"], truth, res["fix"]))
        print(summary("  not FIX", res["tc_fix"], truth, ~res["fix"]))
        res["truth"] = truth
        res["truth_xyz"] = truth
        res["err3d"] = np.linalg.norm(res["tc_fix"] - truth, axis=1)
    if out_npz:
        res.update(
            sol_xyz=res["tc_fix"],
            base_xyz=meas["rb"],
            smode=np.where(res["fix"], 4, 5),
        )
        np.savez(out_npz, **{k: v for k, v in res.items() if k != "stats"})
        print(f"saved {out_npz}")


if __name__ == "__main__":
    main()

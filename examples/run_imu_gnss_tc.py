#!/usr/bin/env python3
"""IMU/GNSS tight coupling example.

CombinedImuFactor + DDFactorArm + SD Doppler + NHC.

Usage:
  python run_imu_gnss_tc.py <rover.obs> <base.obs> <nav_file> <imu.csv> <reference.csv>

Environment variables:
  MAX_EP       : max epochs (default: end of rover.obs)
  LEVER_ARM    : lever arm x,y,z in body FLU (default "0.31,0,0.55")
  SAVE_NPZ     : write per-epoch diagnostics to this path
  DT_FILL      : gap-fill interval in seconds (default 0.2; none disables)
  (pipeline knobs: every TcConfig field is an env var — see config.py)
"""

import sys
import os
import csv
from itertools import islice
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import cssrlib.rinex as rn
import cssrlib.gnss as gn
from gnss_fgo.config import lever_arm_from_env, observation_fill_from_env
from gnss_fgo import ImuGnssTc, load_imu_csv
from gnss_fgo.utils import open_rinex


def diagnostic_arrays(records):
    """Pack optional scalar and 3-vector diagnostics, filling missing epochs."""
    for key in sorted({k for row in records for k in row}):
        values = [row.get(key) for row in records]
        sample = next((v for v in values if v is not None), None)
        if isinstance(sample, (bool, np.bool_)):
            yield key, np.asarray(values, dtype=bool)
        elif isinstance(sample, (int, float, np.integer, np.floating)):
            yield key, np.asarray(values, dtype=float)
        elif np.shape(sample) == (3,):
            missing = np.full(3, np.nan)
            yield key, np.array([missing if v is None else v for v in values], dtype=float)


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    obsfile, basefile, navfile, imufile, reffile = sys.argv[1:6]
    dec, decb, nav = open_rinex(obsfile, basefile, navfile)
    base_ecef = np.array(list(decb.pos))
    if np.linalg.norm(base_ecef) == 0:
        print("Error: base position not found in RINEX header")
        sys.exit(1)

    fields = ['GPS TOW (s)', *(f'ECEF {axis} (m)' for axis in 'XYZ'),
              *(f'{axis} Velocity (m/s)' for axis in ('East', 'North', 'Up'))]
    with open(reffile) as f:
        ref = np.array([[float(row[k]) for k in fields] for row in csv.DictReader(f)])
    ref_tows = ref[:, 0]
    imu_data = load_imu_csv(imufile, as_arrays=True)
    print(f"Loaded {len(imu_data[0])} IMU samples, {len(ref)} reference points")

    lever_arm = lever_arm_from_env()
    nav.rb = base_ecef.tolist()
    nav.pmode = 1
    nav.ephopt = 0
    pos0 = np.array(dec.pos) if np.linalg.norm(dec.pos) > 0 else base_ecef.copy()

    tc = ImuGnssTc(nav, pos0, base_ecef, imu_data,
                   lever_arm=lever_arm)

    limit = os.getenv('MAX_EP', '').strip().lower()
    nep = None if limit in ('', 'all', 'auto', '0') else int(limit)
    nep_label = 'all (until rover end)' if nep is None else str(nep)
    print(f"Base: {base_ecef}")
    print(f"Lever arm (FLU input): {lever_arm}")
    print(f"Max epochs: {nep_label}")
    print()

    savefile = os.getenv('SAVE_NPZ')
    diagnostics = []
    results = []
    ref_match_dt_max = 0.0
    maxage = float(os.environ.get('BASE_MAXAGE', '30.0'))
    sync_gen = rn.sync_obs_hold(dec, decb, maxage=maxage, dt_fill=observation_fill_from_env())
    for ne, (obs, obsb, _) in enumerate(islice(sync_gen, nep)):
        _, tow_obs = gn.time2gpst(obs.t)
        ri_ref = int(np.argmin(np.abs(ref_tows - tow_obs)))
        dt_ref = abs(float(ref_tows[ri_ref]) - float(tow_obs))
        if dt_ref <= 0.1 + 1e-8:
            ref_match_dt_max = max(ref_match_dt_max, dt_ref)
            ref_ecef, ref_vel = ref[ri_ref, 1:4], ref[ri_ref, 4:]
        else:
            ref_ecef = ref_vel = np.full(3, np.nan)

        sol, tag, nb, info = tc.process(obs, obsb)

        enu_err = (gn.ecef2enu(gn.ecef2pos(ref_ecef), sol - ref_ecef)
                   if dt_ref <= 0.1 + 1e-8 else np.full(3, np.nan))
        err_3d = np.linalg.norm(sol - ref_ecef)
        smode = {'FIX': 4, 'FLT': 5}.get(tag, 0)
        rec = dict(enu=enu_err, err3d=err_3d, smode=smode)
        if savefile:
            rec.update(ne=ne, tow=float(tow_obs), nb=nb, sol_xyz=np.copy(sol),
                       truth_xyz=ref_ecef, ref_vel=ref_vel)
            diagnostics.append(info)
        results.append(rec)

        vel_mag = np.linalg.norm(ref_vel[:2])
        extra = ""
        if 'prev_pose_missing' in info:
            extra += f" PREV_MISSING(k={info['prev_pose_missing']})"
        if info.get('error'):
            e_msg = info['error'].replace('\n', ' | ').replace('(', '[').replace(')', ']')
            extra += f" ERR[{e_msg[:200]}]"
        if 'bias_acc' in info:
            slip = info.get('n_slip', 0)
            if slip > 0:
                extra += f" slip={slip}"
            if info.get('n_dd', 0) == 0:
                extra += f" SKIP(ns={info.get('nsat', 0)})"
            if info.get('nhc'):
                extra += " NHC"
            if 'lambda_correction' in info:
                extra += f" λcorr={info['lambda_correction']:.3f}"

        print(f"Ep {ne:3d}: {tag} E={enu_err[0]:+.4f} "
              f"N={enu_err[1]:+.4f} U={enu_err[2]:+.4f} "
              f"3D={err_3d:.4f}m nb={nb} vel={vel_mag:.2f}{extra}")

    dec.fobs.close()
    decb.fobs.close()

    # Summary
    print(f"\n{'='*60}")
    print(f"IMU/GNSS TC Results: {len(results)} epochs")
    print(f"{'='*60}")
    print(f"  ref match max|dt|: {ref_match_dt_max:.3f}s")

    if not results:
        return

    out = {key: np.array([r[key] for r in results]) for key in results[0]}
    valid = np.isfinite(out['err3d'])
    err_all = out['err3d'][valid]
    fix = out['smode'][valid] == 4
    n_flt = np.count_nonzero(out['smode'][valid] == 5)
    if valid.any():
        print(f"\nAll ({valid.sum()}/{len(results)} ep with GT, "
              f"{fix.sum()} fix ({100*fix.mean():.1f}%), {n_flt} flt):")
        print(f"  3D RMS: {np.sqrt(np.mean(err_all**2)):.4f}m, "
              f"median: {np.median(err_all):.4f}m, "
              f"<50cm: {100.0*np.mean(err_all < 0.5):.1f}%")
        for axis, errors in zip('ENU', out['enu'][valid].T):
            print(f"  {axis} RMS:  {np.sqrt(np.mean(errors**2)):.4f}m")
        if fix.any():
            print(f"  Fix 3D RMS: {np.sqrt(np.mean(err_all[fix]**2)):.4f}m")

    if savefile:
        out['base_xyz'] = base_ecef
        for key, values in diagnostic_arrays(diagnostics):
            out.setdefault(key, values)
        np.savez(savefile, **out)
        print(f"\nSaved {len(out)} variables to {savefile}: "
              f"{', '.join(sorted(out.keys()))}")


if __name__ == '__main__':
    main()

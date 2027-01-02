#!/usr/bin/env python3
"""Plot raw UrbanNav trajectories, FIX status and GT-matched 3D errors."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_defaults import draw_fix_status_panel, draw_panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", metavar="LABEL=RESULT.npz")
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--clip", type=float, default=0.5,
                        help="Trajectory color scale upper bound [m]")
    args = parser.parse_args()
    if args.clip <= 0:
        parser.error("--clip must be positive")

    n = len(args.runs)
    fig, axes = plt.subplots(2, n, squeeze=False,
                            figsize=(5 * n, 9), layout="constrained")
    for col, run in enumerate(args.runs):
        label, path = run.split("=", 1)
        with np.load(path) as raw:
            d = {k: raw[k] for k in ("truth_xyz", "sol_xyz", "smode")}
        valid = np.isfinite(d["truth_xyz"]).all(axis=1) & np.isfinite(d["sol_xyz"]).all(axis=1)
        if not valid.any():
            raise ValueError(f"No GT-matched epochs in {path}")
        d["base_xyz"] = d["truth_xyz"][valid][0]
        d["err3d"] = np.where(valid, np.linalg.norm(d["sol_xyz"] - d["truth_xyz"], axis=1), np.nan)
        fix = (d["smode"] == 4) & valid
        rms = np.sqrt(np.nanmean(d["err3d"] ** 2))
        fix_rms = np.sqrt(np.mean(d["err3d"][fix] ** 2)) if fix.any() else np.nan

        draw_fix_status_panel(axes[0, col], d)
        axes[0, col].set_title(f"{label} ({valid.sum():,}/{len(valid):,} GT epochs)\n"
                               f"RMS={rms:.2f} m  FIX RMS={fix_rms:.3f} m  FIX={100 * fix.sum()/valid.sum():.1f}%")
        sc = draw_panel(axes[1, col], d, args.clip, "RdYlBu_r")

    fig.colorbar(sc, ax=axes[1, :], orientation="horizontal",
                 label=f"Raw 3D error [m] (clip {args.clip:g} m)", extend="max", shrink=0.8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

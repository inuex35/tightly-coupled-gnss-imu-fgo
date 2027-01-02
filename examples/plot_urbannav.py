#!/usr/bin/env python3
"""Plot raw UrbanNav trajectories, FIX status and GT-matched 3D errors."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_defaults import to_enu


def draw_row(axes, label, filename, clip):
    with np.load(filename) as d:
        truth = d["truth_xyz"]
        sol = d["sol_xyz"]
        fix = d["smode"] == 4
        time = (d["tow"] - d["tow"][0]) / 60
    valid = np.isfinite(truth).all(axis=1) & np.isfinite(sol).all(axis=1)
    if not valid.any():
        raise ValueError(f"No GT-matched epochs in {filename}")
    origin = truth[valid][0]
    gt = to_enu(truth, origin)
    est = to_enu(sol, origin)
    err = np.where(valid, np.linalg.norm(sol - truth, axis=1), np.nan)
    rms = np.sqrt(np.nanmean(err ** 2))
    fix_rms = np.sqrt(np.mean(err[valid & fix] ** 2)) if (valid & fix).any() else np.nan

    for ax in axes[:2]:
        ax.plot(gt[:, 0], gt[:, 1], color="black", lw=1.0, label="GT")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(xlabel="East [m]", ylabel="North [m]")
        ax.grid(alpha=0.2)

    ax = axes[0]
    for mask, color, name in ((~fix, "#d95f02", "FLOAT"), (fix, "#1b9e77", "FIX")):
        ax.scatter(est[mask, 0], est[mask, 1], s=5, c=color, label=name, alpha=0.75)
    ax.legend(loc="best", framealpha=0.9, fontsize=8, markerscale=2)
    ax.set_title(f"{label}: {100 * fix[valid].mean():.1f}% FIX")

    ax = axes[1]
    sc = ax.scatter(est[valid, 0], est[valid, 1], c=err[valid],
                    vmin=0, vmax=clip, cmap="turbo", s=5)
    ax.set_title(f"3D RMS {rms:.2f} m · FIX RMS {fix_rms:.2f} m")

    ax = axes[2]
    ax.plot(time, err, color="#555555", lw=0.8, label="All")
    ax.scatter(time[valid & fix], err[valid & fix], s=4, c="#1b9e77", label="FIX")
    ax.axhline(0.5, color="#888888", ls="--", lw=0.8, label="0.5 m")
    ax.set(xlabel="Elapsed time [min]", ylabel="3D error [m]",
           title=f"GT matched {valid.sum():,}/{len(valid):,} epochs")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    return sc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", metavar="LABEL=RESULT.npz")
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--clip", type=float, default=3.0,
                        help="Trajectory color scale upper bound [m]; time plots are unclipped")
    args = parser.parse_args()
    fig, axes = plt.subplots(len(args.runs), 3, squeeze=False,
                            figsize=(13, 4 * len(args.runs)), layout="constrained")
    for row, run in zip(axes, args.runs):
        label, path = run.split("=", 1)
        sc = draw_row(row, label, Path(path), args.clip)
    fig.colorbar(sc, ax=axes[:, 1], label="Raw 3D error [m]", extend="max", shrink=0.86)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()

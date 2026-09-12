#!/usr/bin/env python3
"""Plot GPU vs. CPU (serial and OpenMP) time per simulation step.

Takes three already-measured ms/step numbers as arguments (see
cpu/README.md and PERFORMANCE_IDEAS.md for how to produce them: build
and run src/simulation.cu's non-LIVE_VIEW path and cpu/fluid_sim_cpu.cpp
at a matching grid size and step count, then divide seconds by steps).
Kept as plain arguments rather than re-running anything itself, so this
script stays a pure plotting step, decoupled from how long the actual
benchmark runs take.

Usage:
    python3 scripts/plot_gpu_vs_cpu.py --gpu 7.35 --cpu-serial 216.47 --cpu-omp 67.28 \
        --threads 16 --grid 1024x1024 [-o out.png]
"""

import argparse

import matplotlib.pyplot as plt

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"
GRID_COLOR = "#e3e2dd"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=float, required=True, help="GPU ms/step")
    parser.add_argument("--cpu-serial", type=float, required=True, help="CPU serial ms/step")
    parser.add_argument("--cpu-omp", type=float, required=True, help="CPU OpenMP ms/step")
    parser.add_argument("--threads", type=int, default=None, help="thread count used for the OpenMP run")
    parser.add_argument("--grid", default="1024×1024", help="grid size label, e.g. 1024x1024")
    parser.add_argument("-o", "--out", default="assets/gpu_vs_cpu.png", help="output PNG path")
    args = parser.parse_args()

    omp_label = f"CPU\n(OpenMP, {args.threads} threads)" if args.threads else "CPU\n(OpenMP)"
    labels = ["GPU", "CPU\n(serial)", omp_label]
    values = [args.gpu, args.cpu_serial, args.cpu_omp]
    colors = [BLUE, ORANGE, AQUA]

    fig, ax = plt.subplots(figsize=(6.5, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    x = list(range(len(labels)))
    bars = ax.bar(x, values, width=0.55, color=colors, zorder=3)
    for xi, v in zip(x, values):
        ax.text(xi, v + max(values) * 0.02, f"{v:.1f} ms", ha="center", va="bottom",
                fontsize=11, color=TEXT_PRIMARY, fontweight="bold")

    slower_serial = args.cpu_serial / args.gpu
    slower_omp = args.cpu_omp / args.gpu
    ax.text(1, values[1] * 0.5, f"{slower_serial:.1f}×\nslower", ha="center", va="center",
             fontsize=9, color="#ffffff")
    ax.text(2, values[2] * 0.5, f"{slower_omp:.1f}×\nslower", ha="center", va="center",
             fontsize=9, color="#ffffff")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, color=TEXT_PRIMARY)
    ax.set_ylabel("Time per simulation step (ms)", color=TEXT_SECONDARY, fontsize=10)
    ax.set_ylim(0, max(values) * 1.15)
    ax.set_title(f"GPU vs. CPU, same algorithm, {args.grid} grid", fontsize=13, color=TEXT_PRIMARY, pad=12, loc="left")

    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", length=0)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

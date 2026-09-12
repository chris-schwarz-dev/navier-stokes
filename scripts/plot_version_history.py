#!/usr/bin/env python3
"""Plot per-step GPU time across the tagged version history.

Reads "<version>__w=<W>_h=<H>_N=<N>.dat" files produced by
scripts/benchmark_versions.sh (each line: "<block_size> <seconds>"),
filtered to one specific N (so pre-existing committed .dat files from
other runs, or other block-size sweeps living in the same
benchmark_results/ directory, are not mixed in by accident), divides
seconds by N to get milliseconds/step, and plots one bar per version in
chronological order (parsed from the "vNN-..." tag prefix).

Usage:
    BENCH_N_UPDATES=300 BENCH_BLOCK_SIZES="16" scripts/benchmark_versions.sh v0-initial v1-live-view ...
    python3 scripts/plot_version_history.py --n 300 [results_dir] [-o out.png]
"""

import argparse
import pathlib
import re
import sys

import matplotlib.pyplot as plt

BLUE = "#2a78d6"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"
GRID = "#e3e2dd"


def version_sort_key(name: str):
    m = re.match(r"v(\d+)", name)
    return int(m.group(1)) if m else 10**9


def load_ms_per_step(path: pathlib.Path, n_updates: int) -> float:
    line = path.read_text().strip().splitlines()[0]
    _block, seconds = line.split()
    return float(seconds) / n_updates * 1000.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", nargs="?", default="benchmark_results",
                         help="directory of <version>__*.dat files (default: benchmark_results)")
    parser.add_argument("--n", type=int, required=True,
                         help="N_updates the results were run with (selects <version>__..._N=<n>.dat files only)")
    parser.add_argument("-o", "--out", default="assets/version_history.png",
                         help="output PNG path (default: assets/version_history.png)")
    args = parser.parse_args()

    results_dir = pathlib.Path(args.results_dir)
    suffix = f"_N={args.n}.dat"
    files = sorted(results_dir.glob(f"*__*{suffix}"))
    if not files:
        print(f"No '<version>__*{suffix}' files found in {results_dir}/", file=sys.stderr)
        sys.exit(1)

    entries = []
    for path in files:
        version = path.name.split("__", 1)[0]
        entries.append((version, load_ms_per_step(path, args.n)))
    entries.sort(key=lambda e: version_sort_key(e[0]))

    versions = [e[0] for e in entries]
    ms = [e[1] for e in entries]
    y = list(range(len(versions)))

    fig, ax = plt.subplots(figsize=(10.5, max(4, 0.42 * len(versions))), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    ax.barh(y, ms, height=0.62, color=BLUE, zorder=3)
    for yi, v in zip(y, ms):
        ax.text(v + max(ms) * 0.012, yi, f"{v:.2f} ms", va="center", ha="left",
                fontsize=9, color=TEXT_PRIMARY)

    ax.set_yticks(y)
    ax.set_yticklabels(versions, fontsize=9, color=TEXT_PRIMARY)
    ax.invert_yaxis()  # v0 at top, reading down through history
    ax.set_xlabel(f"Time per simulation step (ms, {args.n} steps averaged, 1024×1024, block 16×16)",
                   color=TEXT_SECONDARY, fontsize=10)
    ax.set_xlim(0, max(ms) * 1.14)

    speedup = ms[0] / ms[-1]
    ax.set_title(f"CUDA fluid solver: {speedup:.1f}× faster, {versions[0]} → {versions[-1]}\n"
                 "(same block size throughout, isolating kernel-code changes)",
                 fontsize=12.5, color=TEXT_PRIMARY, pad=12, loc="left")

    ax.grid(True, axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Overlay Benchamark() timing results from multiple project versions.

Reads every "<version>__<...>.dat" file produced by
scripts/benchmark_versions.sh (each line: "<block_size> <seconds>") and
plots block size vs. execution time as one line per version, so you can
see whether a change made the solver faster or slower.

Usage:
    python3 scripts/plot_benchmark_comparison.py [results_dir] [-o out.png]
"""

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt

# Categorical palette, fixed order (blue, orange, aqua, yellow, magenta,
# green, violet, red) -- validated for colorblind-safe adjacent contrast.
# Assigned by version in this fixed order, never re-cycled by rank.
CATEGORICAL_COLORS = [
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100",
    "#e87ba4", "#008300", "#4a3aa7", "#e34948",
]


def load_series(path: pathlib.Path):
    block_sizes, seconds = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        b, s = line.split()
        block_sizes.append(int(b))
        seconds.append(float(s))
    order = sorted(range(len(block_sizes)), key=lambda i: block_sizes[i])
    return [block_sizes[i] for i in order], [seconds[i] for i in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", nargs="?", default="benchmark_results",
                         help="directory of <version>__*.dat files (default: benchmark_results)")
    parser.add_argument("-o", "--out", default="benchmark_comparison.png",
                         help="output PNG path (default: benchmark_comparison.png)")
    args = parser.parse_args()

    results_dir = pathlib.Path(args.results_dir)
    files = sorted(results_dir.glob("*__*.dat"))
    if not files:
        print(f"No '<version>__*.dat' files found in {results_dir}/", file=sys.stderr)
        sys.exit(1)
    if len(files) > len(CATEGORICAL_COLORS):
        print(f"Warning: {len(files)} versions but only {len(CATEGORICAL_COLORS)} "
              "palette slots defined; extra series will repeat colors.", file=sys.stderr)

    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    for i, path in enumerate(files):
        version = path.name.split("__", 1)[0]
        color = CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)]
        x, y = load_series(path)
        ax.plot(x, y, marker="o", markersize=7, linewidth=2, color=color, label=version)
        ax.annotate(version, (x[-1], y[-1]), color=color, fontsize=9,
                    xytext=(6, 0), textcoords="offset points", va="center")

    ax.set_xscale("log", base=2)
    ax.set_xlabel("CUDA block size (N x N threads)")
    ax.set_ylabel("Execution time (s)")
    ax.set_title("Solver performance by version")
    ax.grid(True, which="both", color="#e3e2dd", linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

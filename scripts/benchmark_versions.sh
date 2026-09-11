#!/usr/bin/env bash
# Build and run the solver's Benchamark() pass for several git refs
# (tags/branches/commits) in isolated worktrees, so you can compare
# performance across versions without disturbing your working tree.
#
# Usage:
#   scripts/benchmark_versions.sh <ref1> [ref2] ...
#
# Each ref must build with plain `nvcc -o simulation simulation.cu`
# (i.e. the non-LIVE_VIEW default path, which runs Benchamark()).
# Results land in benchmark_results/<ref>__<original-filename>.dat
#
# Then compare them with:
#   python3 scripts/plot_benchmark_comparison.py

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "Usage: $0 <ref1> [ref2] ..." >&2
    exit 1
fi

repo_root=$(git rev-parse --show-toplevel)
results_dir="$repo_root/benchmark_results"
mkdir -p "$results_dir"

for ref in "$@"; do
    safe_name=$(echo "$ref" | tr '/' '_')
    worktree_dir=$(mktemp -d "/tmp/benchmark_${safe_name}.XXXXXX")

    echo "=== $ref: preparing worktree at $worktree_dir ==="
    git -C "$repo_root" worktree add --detach "$worktree_dir" "$ref" >/dev/null

    echo "=== $ref: building ==="
    (cd "$worktree_dir" && nvcc -o simulation simulation.cu)

    echo "=== $ref: running Benchamark() (this can take a while) ==="
    (cd "$worktree_dir" && ./simulation)

    shopt -s nullglob
    produced=("$worktree_dir"/w=*_N=*.dat)
    shopt -u nullglob
    if [ "${#produced[@]}" -eq 0 ]; then
        echo "Warning: $ref produced no w=*_N=*.dat file, skipping." >&2
    else
        for f in "${produced[@]}"; do
            cp "$f" "$results_dir/${safe_name}__$(basename "$f")"
            echo "=== $ref: saved $(basename "$f") -> benchmark_results/${safe_name}__$(basename "$f") ==="
        done
    fi

    git -C "$repo_root" worktree remove --force "$worktree_dir"
done

echo
echo "Done. Compare with: python3 scripts/plot_benchmark_comparison.py"

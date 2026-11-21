#!/usr/bin/env bash
# Build and run the solver's Benchamark() pass for several git refs
# (tags/branches/commits) in isolated worktrees, so you can compare
# performance across versions without disturbing your working tree.
#
# Usage:
#   scripts/benchmark_versions.sh <ref1> [ref2] ...
#
# Each ref's own main() is run as-is (its own scene setup, its own
# Benchamark() call), which is what makes this a fair comparison: every
# ref since v0-initial sets up the same scene (a sphere in tube flow)
# and only ever touches the dye field on this path, so results are
# already apples-to-apples on "the same simulation" without needing to
# normalize anything, including across refs whose kernels.cu changed
# what work happens on that same scene (for example v8-v14 diffused and
# advected a temperature field nothing on this path ever uses, at a
# real cost later refs removed, see PERFORMANCE_IDEAS.md item 11).
#
# Each ref builds with its Makefile if it has one, otherwise with plain `nvcc`; works with both the current
# src/simulation.cu layout and the flat simulation.cu layout every ref
# before the project-structure cleanup used (auto-detected).
# Results land in benchmark_results/<ref>__<original-filename>.dat
#
# Optional overrides, applied only to the checked-out worktree copy of
# each ref's main() before building, never to the actual tagged commit:
#   BENCH_N_UPDATES=300 BENCH_BLOCK_SIZES="8 16 32" scripts/benchmark_versions.sh <ref1> ...
# main()'s own hardcoded default (5000 updates x block sizes
# 1,2,4,8,16,32) is impractically slow across many refs, particularly
# the small block sizes at the default 1024x1024 grid, so a comparison
# across several refs will usually want to override this to something
# faster. Set either or both; the other keeps that ref's own hardcoded
# value.
#
# Then compare results with:
#   python3 scripts/plot_benchmark_comparison.py

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "Usage: $0 <ref1> [ref2] ..." >&2
    echo "Optional: BENCH_N_UPDATES=300 BENCH_BLOCK_SIZES=\"8 16 32\" $0 <ref1> ..." >&2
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

    if [ -f "$worktree_dir/src/simulation.cu" ]; then
        sim_file="$worktree_dir/src/simulation.cu"
    else
        sim_file="$worktree_dir/simulation.cu"
    fi

    if [ -n "${BENCH_N_UPDATES:-}" ] || [ -n "${BENCH_BLOCK_SIZES:-}" ]; then
        n_updates="${BENCH_N_UPDATES:-5000}"
        # shellcheck disable=SC2206 # intentional word-splitting of a space-separated list
        block_sizes_arr=(${BENCH_BLOCK_SIZES:-1 2 4 8 16 32})
        block_count="${#block_sizes_arr[@]}"
        block_sizes_csv=$(IFS=,; echo "${block_sizes_arr[*]}")
        # Edits only this worktree's own checked-out copy of the file;
        # git worktree gives every ref its own working directory for
        # exactly this reason, and nothing here is ever committed back,
        # so the actual tagged commit is untouched.
        sed -i \
            -e "s/int grids\[\] = {[^}]*};/int grids[] = {${block_sizes_csv}};/" \
            -e "s/Benchamark([0-9]*, grids, [0-9]*,/Benchamark(${n_updates}, grids, ${block_count},/" \
            "$sim_file"
        echo "=== $ref: patched to N_updates=${n_updates}, block sizes=[${block_sizes_csv}] (worktree copy only) ==="
    fi

    echo "=== $ref: building ==="
    if [ -f "$worktree_dir/Makefile" ]; then
        (cd "$worktree_dir" && make simulation)   # multi-file layout (one .cu per area)
    else
        (cd "$worktree_dir" && nvcc -o simulation "$sim_file")
    fi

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

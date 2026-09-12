# CUDA Fluid Simulation

A 2D incompressible fluid (dye/smoke) simulation on the GPU, using a
stable-fluids-style solver: advection, implicit diffusion, buoyancy,
and a Jacobi-iteration pressure projection to keep the velocity field
divergence-free. Solid boundaries (walls, a sphere, or the TUM logo)
are supported as obstacles.

## Project layout

```
src/            simulation source (single translation unit, see below)
data/           input data files (currently just the TUM logo bitmap)
cpu/            CPU reference implementation, for GPU-vs-CPU benchmarking
scripts/        cross-version benchmarking and charting tools
assets/         committed charts embedded in this README
third_party/    vendored Dear ImGui
build_live.sh   builds the live viewer (see below)
```

Build from and run the resulting binary from the repo root: paths like
`data/tum_logo_array.txt` are relative to the working directory the
binary is run from, not to its own location.

## Building

The simulation compiles as a single translation unit (`src/simulation.cu`
pulls in the other `.cu` files under `src/` via `#include`).

### Default build (file-saving / benchmark path)

```
nvcc -o simulation src/simulation.cu
```

Runs whatever is active at the bottom of `main()` in `src/simulation.cu`,
by default the Jacobi-block-size `Benchamark(...)` run, which writes
timing results to a `.dat` file (`w=<width>_h=<height>_N=<updates>.dat`,
one `block_size seconds` line per grid size tested). The commented-out
per-step `.dat`/`.bin` snapshot loop (`write_to_file`,
`save_gpu_pitched_array_to_file`) is still there and can be re-enabled
the same way it always was.

### Live viewer build

```
./build_live.sh
./simulation
```

A plain `nvcc` command is not enough for this build: the parameter
control panel uses Dear ImGui (vendored under `third_party/imgui`,
plain C++, not CUDA), so it is compiled separately with `g++` and
linked together with the `nvcc`-compiled simulation. `build_live.sh`
does this in one step and caches ImGui's own object files under
`build/imgui/` (delete that directory to force a full rebuild, for
example after updating the vendored ImGui version).

Opens a window and renders the dye field directly, step by step, via
OpenGL, with no `.dat` files and no notebook step needed to see the
result. Obstacles (tube walls, the sphere, the TUM logo) are drawn as a
flat gray so they're visible. The window title shows the current step
count, steps/sec, and scene status. Controls:

| Key | Action |
|-----|--------|
| `1`-`7` | switch to that scene |
| `[` / `]` | step to the previous/next scene |
| `Space` | pause or resume |
| `R` | reset the current scene |
| `B` | toggle buoyancy on or off |
| `T` | toggle between the dye and temperature views |
| `Esc` | quit |

A "Simulation controls" panel (Dear ImGui) lets you adjust step size,
viscosity, and Jacobi iteration count live, plus inflow speed, obstacle
radius, or buoyancy strength when the active scene uses them, and the
grid resolution (applies on demand via a button, since it reallocates
every buffer). See `src/imgui_overlay.cpp`.

Scenes are listed in `src/scene_registry.cu`, each wrapping one of the
`init_*_sim` functions from `src/simulation_types.cu`. Only scene 7 (the
TUM logo heat source) drives any temperature/buoyancy simulation; every
other scene skips that work entirely (see `PERFORMANCE_IDEAS.md` item
11), so the temperature view only shows anything on that scene.

This path only touches `main()`'s I/O and, for scene switching and
resizing, which fields get (re)initialized. The physics
(`simulation_update_step` in `src/kernels.cu`) is identical between both
builds.

Requires GLFW, GLEW, and OpenGL dev libraries (`libglfw3-dev`,
`libglew-dev`, `libgl1-mesa-dev` or equivalent), and a C++ compiler
(`g++`) for the Dear ImGui object files.

## Files

- `src/simulation.cu`: `main()`, driver loop, scene setup
- `src/simulation_types.cu`: named scene initializers (sphere, tube flow, TUM logo, and so on)
- `src/fields.cu`: GPU buffer allocation, spliced directly into `main()` via `#include`
- `src/boundary.cu`: boundary-mask kernels and boundary I/O
- `src/skalar_fields.cu` / `src/vector_fields.cu`: scalar/vector field init kernels
- `src/kernels.cu`: advection, diffusion, buoyancy, pressure projection
- `src/helpers.cu`: file I/O and benchmarking
- `src/renderer.cu`: live OpenGL viewer (only compiled with `-DLIVE_VIEW`)
- `src/scene_registry.cu`: runtime scene switching and grid resize for the live viewer
- `src/imgui_overlay.h` / `src/imgui_overlay.cpp`: the live parameter control panel
- `data/tum_logo_array.txt`: TUM logo bitmap, loaded at a fixed 840x490 resolution
- `third_party/imgui/`: vendored Dear ImGui (see its `LICENSE.txt`)
- `build_live.sh`: builds the live viewer (compiles ImGui + `nvcc`, then links)
- `PERFORMANCE_IDEAS.md`: tracked list of speed improvements applied to this project, with tagged benchmark checkpoints for each
- `cpu/fluid_sim_cpu.cpp`: CPU reference implementation (single-threaded and OpenMP), for GPU-vs-CPU benchmarking, see `cpu/README.md`

## Performance

Every item in `PERFORMANCE_IDEAS.md` is measured, not assumed: each is
tagged as a checkpoint (`v0-initial` through `v15-conditional-temperature`
cover the 11 GPU speedups tracked there; `v16`/`v17` are unrelated
project-structure/tooling changes with no kernel effect), so any two
points in the project's history can be timed against each other with
`scripts/benchmark_versions.sh` (below).

![Per-step time across the tagged version history, v0-initial through v15-conditional-temperature, 1.6x faster with the block size held fixed](assets/version_history.png)

Held at a single fixed block size (16x16) across every version, this
isolates the effect of the kernel-code changes themselves from the
block-size retuning in `v14` (see below): **1.6x** from `v0-initial` to
`v15-conditional-temperature`, more modest than the sum of the
individual item write-ups might suggest, because several items are
correctness fixes that *add* work (`v8`/`v9`, temperature diffusion and
advection) rather than pure speedups, and the Red-Black Gauss-Seidel
pressure solve (`v6`) trades raw per-step speed for solution accuracy at
the same fixed iteration count, not fewer iterations. Also visible
honestly rather than smoothed over: `v12` (shared-memory tiling) and
`v13` (texture-based advection) show a slight *regression* at this
specific block size. That doesn't contradict `v14`'s own conclusion
(16x16 beats 32x32 for the final, fully-tiled-and-textured kernels, see
`PERFORMANCE_IDEAS.md` item 10) — it surfaces a real, separate
interaction: `v12`'s shared-memory tile is a fixed-size array regardless
of the actual block size in use, which wastes proportionally more
shared memory per block at 16x16 than at its intended 32x32 max,
something a per-item A/B test against whatever the default was *at the
time* (32x32, for every item up to `v13`) would never surface.

Accounting for the block-size retuning too (`v0-initial` at its own
original default of 32x32, the value the project actually shipped with,
vs. `v15-conditional-temperature` at its new default of 16x16): **1.7x**
overall.

![GPU vs CPU (serial and 16-thread OpenMP) time per simulation step at a 1024x1024 grid: GPU 7.3ms, CPU serial 208.1ms (28.3x slower), CPU OpenMP 77.3ms (10.5x slower)](assets/gpu_vs_cpu.png)

The same algorithm also runs on the CPU (`cpu/fluid_sim_cpu.cpp`, see
`cpu/README.md`), single-threaded or with OpenMP, as a reference point
for how much the GPU itself is buying: at a 1024x1024 grid, this GPU is
**~28x** faster than a single CPU core and **~10x** faster than 16 CPU
threads together.

Reproduce either chart:

```
python3 -m venv .venv && .venv/bin/pip install matplotlib   # PEP 668: a plain `pip install` is refused on most systems now

BENCH_N_UPDATES=300 BENCH_BLOCK_SIZES="16" scripts/benchmark_versions.sh \
    v0-initial v1-live-view v2-no-per-step-alloc v3-less-frequent-convergence-check \
    v4-cudamemcpy2d v5-gl-interop-rendering v6-red-black-pressure v7-block-reduction-sum \
    v8-heat-source-diffusion v9-heat-source-advection v10-boundary-visible v11-fused-kernels \
    v12-shared-memory-tiling v13-texture-advection v14-block-size-16x16 v15-conditional-temperature
.venv/bin/python3 scripts/plot_version_history.py --n 300

g++ -O3 -o cpu/fluid_sim_cpu_serial cpu/fluid_sim_cpu.cpp
g++ -O3 -fopenmp -o cpu/fluid_sim_cpu_omp cpu/fluid_sim_cpu.cpp
./cpu/fluid_sim_cpu_serial 300 1024 1024
./cpu/fluid_sim_cpu_omp 300 1024 1024
# GPU ms/step: (seconds / 300 * 1000) from the v15-conditional-temperature
# result the version-history run above already produced (block 16, N=300)
.venv/bin/python3 scripts/plot_gpu_vs_cpu.py --gpu <ms> --cpu-serial <ms> --cpu-omp <ms> --threads 16
```

## Benchmarking across versions

`scripts/benchmark_versions.sh` builds and times multiple tagged versions
of this project side by side, each in its own isolated `git worktree` so
your working tree is untouched:

```
scripts/benchmark_versions.sh v0-initial v1-live-view
python3 scripts/plot_benchmark_comparison.py   # requires matplotlib, see the venv command above
```

This overlays each version's block-size-vs-time results from
`Benchamark()` into `benchmark_comparison.png`. Tag a commit whenever you
want a comparison point: `git tag v2-my-change` (add `-m "..."` for an
annotated tag) then include it in the command above.

main()'s own hardcoded `Benchamark()` call (5000 updates x block sizes
1,2,4,8,16,32) is impractically slow across many refs, particularly the
smallest block sizes at the default 1024x1024 grid; set
`BENCH_N_UPDATES`/`BENCH_BLOCK_SIZES` (see the reproduction commands
above) to override it, patched only into each ref's isolated worktree
copy before building, never into the actual tagged commit.

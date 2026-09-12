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
scripts/        cross-version benchmarking tools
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

## Benchmarking across versions

`scripts/benchmark_versions.sh` builds and times multiple tagged versions
of this project side by side, each in its own isolated `git worktree` so
your working tree is untouched:

```
scripts/benchmark_versions.sh v0-initial v1-live-view
python3 scripts/plot_benchmark_comparison.py   # requires matplotlib: pip install matplotlib
```

This overlays each version's block-size-vs-time results from
`Benchamark()` into `benchmark_comparison.png`. Tag a commit whenever you
want a comparison point: `git tag v2-my-change` (add `-m "..."` for an
annotated tag) then include it in the command above.

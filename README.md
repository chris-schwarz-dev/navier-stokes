# CUDA Fluid Simulation

A 2D incompressible fluid (dye/smoke) simulation on the GPU, using a
stable-fluids-style solver: advection, implicit diffusion, buoyancy,
and a Jacobi-iteration pressure projection to keep the velocity field
divergence-free. Solid boundaries (walls, a sphere, or the TUM logo)
are supported as obstacles.

## Building

The simulation compiles as a single translation unit (`simulation.cu`
pulls in the other `.cu` files via `#include`).

### Default build (file-saving / benchmark path)

```
nvcc -o simulation simulation.cu
```

Runs whatever is active at the bottom of `main()` in `simulation.cu`,
by default the Jacobi-block-size `Benchamark(...)` run, which writes
timing results to a `.dat` file (`w=<width>_h=<height>_N=<updates>.dat`,
one `block_size seconds` line per grid size tested). The commented-out
per-step `.dat`/`.bin` snapshot loop (`write_to_file`,
`save_gpu_pitched_array_to_file`) is still there and can be re-enabled
the same way it always was.

### Live viewer build

```
nvcc -DLIVE_VIEW -o simulation simulation.cu -lGLEW -lglfw -lGL
```

Opens a window and renders the dye field directly, step by step, via
OpenGL, with no `.dat` files and no notebook step needed to see the
result. The window title shows the current step count, steps/sec, and
scene status. Controls:

| Key | Action |
|-----|--------|
| `1`-`7` | switch to that scene |
| `[` / `]` | step to the previous/next scene |
| `Space` | pause or resume |
| `R` | reset the current scene |
| `B` | toggle buoyancy on or off |
| `Esc` | quit |

Scenes are listed in `scene_registry.cu`, each wrapping one of the
`init_*_sim` functions from `simulation_types.cu`.

This path only touches `main()`'s I/O and, for scene switching, which
fields get re-initialized. The physics (`simulation_update_step` in
`kernels.cu`) is identical between both builds.

Requires GLFW, GLEW, and OpenGL dev libraries (`libglfw3-dev`,
`libglew-dev`, `libgl1-mesa-dev` or equivalent).

## Files

- `simulation.cu`: `main()`, driver loop, scene setup
- `simulation_types.cu`: named scene initializers (sphere, tube flow, TUM logo, and so on)
- `fields.cu`: GPU buffer allocation, spliced directly into `main()` via `#include`
- `boundary.cu`: boundary-mask kernels and boundary I/O
- `skalar_fields.cu` / `vector_fields.cu`: scalar/vector field init kernels
- `kernels.cu`: advection, diffusion, buoyancy, pressure projection
- `helpers.cu`: file I/O and benchmarking
- `renderer.cu`: live OpenGL viewer (only compiled with `-DLIVE_VIEW`)
- `scene_registry.cu`: runtime scene switching for the live viewer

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

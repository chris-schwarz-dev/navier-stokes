# CUDA Fluid Simulation

A 2D incompressible fluid (dye/smoke) simulation on the GPU, using a
stable-fluids-style solver: semi-Lagrangian advection, implicit
(backward-Euler) diffusion, buoyancy, and a pressure projection solved
with red-black Gauss-Seidel to keep the velocity field divergence-free.
Solid boundaries (walls, a sphere, the TUM logo, an airfoil) are
supported as obstacles.

![Temperature view of scene 7: the TUM logo acts as a heat source and drives a buoyant plume that rolls up into vortices (captured from the live viewer, 3x speed)](assets/heat_plume.gif)

> **About the TUM logo:** this is a personal hobby project by a student of the Technical University of Munich
> (TUM). It is not an official TUM project and is not affiliated with, sponsored or endorsed by TUM. The TUM logo
> is a trademark of TUM; it is used here only as an obstacle and heat-source shape in scenes 6 and 7, and it is
> not covered by this repository's licence (see [LICENSE](LICENSE)).

## Authorship (human vs. LLM)

I wrote the first version by hand, including all of the computational logic, and it was fully
functional. The surrounding infrastructure, such as the live display, went beyond what I knew at the time.
For later versions I proposed most of the improvements, and a large part of the implementation was done with
an LLM (Claude Code). The decisions about the core calculation and its optimization were mine.

A review pass in November 2026 (implemented with Claude Code) split the code into separate translation
units with a Makefile, fixed the implicit diffusion (it used the current iterate instead of the field at the
start of the step as its right-hand side, so the effective viscosity grew with the iteration count), made the
velocity limiter an explicit step, fixed an out-of-bounds read in `add_force`, made the benchmark fair, and
added physics tests (see [Testing](#testing)).

## Scenes

Captured from the live viewer at a 1024x1024 grid (keys `1`-`7` switch scenes; the wind-tunnel scenes `8`, `9`, `0` are [below](#wind-tunnel-turbulent-wakes-and-an-airfoil)):

| | |
|---|---|
| ![Dye lines flowing around a sphere in a tube, with a dye-free wake behind it](assets/scene1_sphere_wake.png) | ![A dye blob pushed upward by a force, rolling up into a vortex ring](assets/scene2_vortex_ring.png) |
| Scene 1: dye lines around a sphere in tube flow | Scene 2: sphere with an upward force, rolling up into a vortex ring |
| ![Dye lines in tube flow parting around the TUM logo as a solid obstacle](assets/scene6_logo_obstacle.png) | ![Temperature view: a hot plume rising from the TUM logo heat source](assets/scene7_heat_plume.png) |
| Scene 6: the TUM logo as an obstacle in tube flow | Scene 7: the TUM logo as a heat source (temperature view) |

## Wind tunnel: turbulent wakes and an airfoil

Scenes 8-10 (keys `8`, `9`, `0`) run in a 1536x512 channel at low viscosity (0.02, set when you switch
to the scene; the slider still works). They differ from the tube-flow scenes above in three ways
(`src/wind_tunnel.cu`):

- **Inlet and outlet.** The inlet velocity and smoke streaks are re-imposed on the left every step,
  and the right edge copies its neighbour column (zero gradient), so the wake leaves the domain.
- **A small disturbance.** The inlet carries a 2% transverse wobble. A perfectly symmetric setup can
  keep a symmetric wake for a long time; this lets vortex shedding start on its own.
- **Vorticity confinement** (Fedkiw, Stam and Jensen, 2001). The first-order advection damps small
  eddies far more than the physical viscosity does. Confinement adds a force that spins velocity
  back up around existing vortex cores; the slider sets its strength (0 = off).

![Wind tunnel, scene 8: smoke streaks flowing past a cylinder, which sheds a Kármán vortex street (2x speed)](assets/vortex_street.gif)

| | |
|---|---|
| ![Scene 9: several cylinders and a square block whose wakes merge into turbulent mixing](assets/scene9_obstacle_field.png) | ![Scene 10: smoke streaks flowing over a NACA 2412 airfoil at 8 degrees angle of attack](assets/scene10_naca2412.png) |
| Scene 9: staggered obstacles, interacting wakes | Scene 10: NACA 2412 airfoil, 8° angle of attack (slider, applies on `R`) |

The cylinder is 64 cells across and the inflow speed is 8 cells per unit time, so the nominal Reynolds
number is $Re = UD/\nu \approx 8 \cdot 64 / 0.02 \approx 26{,}000$. The effective value is much
lower, because the numerical damping of the advection scheme acts like extra viscosity. Two limits
apply: this is 2D flow, and real turbulence is three-dimensional; and vorticity confinement is a
visual-fidelity technique, not a turbulence model, so these scenes look right but are not quantitative.

The airfoil is a NACA 2412 (2% camber at 40% chord, 12% thickness, the section used on the Cessna
172), generated from the NACA 4-digit formulas inside a CUDA kernel. Larger angles (15-20°) should
make the flow separate from the upper surface (stall); the angle where that happens in this solver is not measured yet.

## How it works

Each time step solves the incompressible Navier-Stokes equations on a
uniform grid with operator splitting:

$$
\frac{\partial \mathbf{u}}{\partial t} = -(\mathbf{u}\cdot\nabla)\mathbf{u} + \nu\nabla^2\mathbf{u} - \nabla p + \mathbf{f},
\qquad \nabla\cdot\mathbf{u} = 0
$$

Forces (including buoyancy from the temperature field) are applied
first, then the velocity is advected (semi-Lagrangian, sampled through a
CUDA texture), diffused implicitly (backward Euler: $(I - a\nabla^2)\,\mathbf{u}^{n+1} = \mathbf{u}^n$
with $a = \nu\,\Delta t/\Delta x^2$, solved with Jacobi iterations), and projected onto its
divergence-free part by solving $\nabla^2 p = \nabla\cdot\mathbf{u}$
with red-black Gauss-Seidel and subtracting $\nabla p$. Dye and
temperature are then diffused and carried along by the final velocity.
One call of `simulation_update_step` (`src/kernels.cu`) launches these
kernels in this order:

```mermaid
flowchart LR
    F["compute_sum +<br/>apply_buoyancy_force"] --> LV["limit_velocity<br/>(|u|, |v| <= 0.9 dx/dt)"]
    LV --> AF[add_force]
    AF --> AV["advect_velocity<br/>(texture sampled)"]
    AV --> VD["vel_diffusion_implicit<br/>(up to N iterations)"]
    VD --> DIV[calc_divergence]
    DIV --> P["calc_pressure_rb<br/>(red/black, N iterations)"]
    P --> SG[subtract_pressure_gradient]
    SG --> DD["skalar_diffusion_implicit<br/>+ advect_skalar (dye)"]
    DD -->|scene 7 only| TT["diffusion + advection<br/>(temperature)"]
```

The diffusion loops stop early once the field stops changing, but they
only check every 4th iteration because each check means a blocking copy
from device to host. `update_vector_boundary` runs after every velocity
update to enforce the solid obstacles (omitted above).

Each file in `src/` is its own translation unit with a matching `.cuh` header; the `Makefile` compiles
them separately and links them. All GPU buffers live in one `Fields` struct (`src/fields.cuh`).
`-DLIVE_VIEW` switches the driver loop in `simulation.cu` between the OpenGL viewer and the benchmark path:

```mermaid
flowchart TB
    main["simulation.cu<br/>main(), driver loop"]
    subgraph setup [Setup]
        fields["fields.cu<br/>struct Fields: GPU buffers"]
        scenes["scene_registry.cu<br/>scene switch, resize"]
        types["simulation_types.cu<br/>init_*_sim scenes"]
        init["skalar_fields.cu / vector_fields.cu / boundary.cu<br/>initial fields, obstacle masks"]
    end
    kernels["kernels.cu<br/>simulation_update_step"]
    subgraph live ["-DLIVE_VIEW"]
        renderer["renderer.cu<br/>OpenGL + CUDA-GL interop"]
        overlay["imgui_overlay.cpp<br/>parameter panel"]
    end
    helpers["helpers.cu<br/>file I/O, Benchamark()"]
    main --> fields
    main --> scenes --> types --> init
    main -->|every step| kernels
    main -->|live build| renderer
    renderer --- overlay
    main -->|default build| helpers
```

## Project layout

```
src/            simulation source: one .cu per area, declarations in the matching .cuh
tests/          physics tests (make test)
data/           input data files (currently just the TUM logo bitmap)
cpu/            CPU reference implementation, for GPU-vs-CPU benchmarking
scripts/        cross-version benchmarking and charting tools
assets/         committed charts embedded in this README
third_party/    vendored Dear ImGui
Makefile        make / make live / make test
build_live.sh   same as make live (kept for old instructions)
```

Build from and run the resulting binary from the repo root: paths like
`data/tum_logo_array.txt` are relative to the working directory the
binary is run from, not to its own location.

## Building

Needs the CUDA toolkit (`nvcc`) and `make`; tested with CUDA 12.0 under WSL2 (Ubuntu). `ARCH=native`
(the default) builds for the GPU in the machine; pass e.g. `ARCH=sm_86` to cross-build.

### Default build (benchmark path)

```
make
./simulation                 # 5000 steps x block sizes 1, 2, 4, 8, 16, 32
./simulation 500 8 16 32     # or: <steps> <block sizes...>
```

Runs the block-size benchmark on scene 1: for every block size it reloads the scene, runs 50 untimed
warm-up steps, then times the steps three times (each from a fresh scene) and writes the median to
`w=<width>_h=<height>_N=<updates>.dat` (one `block_size seconds` line per size; min and max are printed). The commented-out
per-step `.dat`/`.bin` snapshot loop (`write_to_file`,
`save_gpu_pitched_array_to_file`) is still there and can be re-enabled
the same way it always was.

### Live viewer build

```
make live
./simulation
```

The parameter control panel uses Dear ImGui (vendored under `third_party/imgui`, plain C++, not CUDA),
compiled with `g++` and linked with the `nvcc`-compiled objects; the object files are cached under `build/`
(`make clean` forces a full rebuild).

![The live viewer window: dye flowing around a sphere, with the Simulation controls panel open in the top-left corner](assets/live_viewer.png)

Opens a window and renders the dye field directly, step by step, via
OpenGL, with no `.dat` files and no notebook step needed to see the
result. Obstacles (tube walls, the sphere, the TUM logo) are drawn as a
flat gray so they're visible. The window title shows the current step
count, steps/sec, and scene status. Controls:

| Key | Action |
|-----|--------|
| `1`-`9`, `0` | switch to that scene (`0` = scene 10) |
| `[` / `]` | step to the previous/next scene |
| `Space` | pause or resume |
| `R` | reset the current scene |
| `B` | toggle buoyancy on or off |
| `T` | toggle between the dye and temperature views |
| `Esc` | quit |

A "Simulation controls" panel (Dear ImGui) lets you adjust step size,
viscosity, and the iteration count (diffusion solves and pressure sweeps) live, plus inflow speed, obstacle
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
- `src/common.cuh`: shared includes and the `CUDA_CHECK` macro
- `src/fields.cuh` / `src/fields.cu`: `struct Fields` (every GPU buffer, pitch and launch shape), allocation, reset, resize
- `src/boundary.cu`: boundary-mask kernels and boundary I/O
- `src/skalar_fields.cu` / `src/vector_fields.cu`: scalar/vector field init kernels
- `src/kernels.cu`: advection, diffusion, buoyancy, velocity limiter, pressure projection, `simulation_update_step`
- `src/helpers.cu`: file I/O and benchmarking
- `src/renderer.cu`: live OpenGL viewer (only compiled with `-DLIVE_VIEW`)
- `src/scene_registry.cu`: runtime scene switching and grid resize for the live viewer
- `src/wind_tunnel.cu`: wind-tunnel scenes 8-10: inlet/outlet conditions, vorticity confinement, cylinder/obstacle/NACA airfoil geometry
- `src/imgui_overlay.h` / `src/imgui_overlay.cpp`: the live parameter control panel
- `data/tum_logo_array.txt`: TUM logo bitmap, loaded at a fixed 840x490 resolution
- `third_party/imgui/`: vendored Dear ImGui (see its `LICENSE.txt`)
- `Makefile`: default, live and test builds; `build_live.sh` is a wrapper for `make live`
- `tests/test_physics.cu`: physics tests against exact results (`make test`)
- `tests/test_cavity.cu`: lid-driven cavity against Ghia et al. (`make test`, `make cavity`)
- `PERFORMANCE_IDEAS.md`: tracked list of speed improvements applied to this project, with tagged benchmark checkpoints for each
- `cpu/fluid_sim_cpu.cpp`: CPU reference implementation (single-threaded and OpenMP), for GPU-vs-CPU benchmarking, see `cpu/README.md`

## Testing

```
make test
```

`tests/test_physics.cu` checks the solver against mathematics, not against an earlier version of itself
(that only shows "unchanged", and the CPU port shares the same arithmetic):

- **Backward-Euler diffusion.** With the 5-point Laplacian, the variance of a blob far from walls grows by
  exactly $2a$ per step in each direction, whatever the number of iterations once the solve has converged.
  Checked for the kernel and through `simulation_update_step`, at 20 and 60 iterations (measured 0.9997 and
  1.0000, expected 1). With the old right-hand side the same test gives 6.67 at 20 iterations and 20.0 at
  60: the bug the fix removed, and the proof that the test can see it.
- **Viscosity** (the same moment test on one velocity component), **mass conservation** next to an
  insulating obstacle, and the **projection** removing 98% of the divergence of a smooth gradient field.

`tests/test_cavity.cu` checks the whole step against a published solution: the lid-driven cavity at
Re = 100 (closed square box, top wall moving, `StepParams::lid_u`; walls on the outer ring of cells, box
side n-1 cells, viscosity from Re = U L / nu) against the centreline velocity tables of Ghia, Ghia & Shin
(J. Comput. Phys. 48, 1982). The run goes to steady state, then compares u along the vertical and v along
the horizontal centreline at the 17 + 17 tabulated points. `make test` runs the 33, 65 and 129 grids;
`make cavity` (about 3 minutes) adds 257 and two parameter studies. Measured on 2026-11-20 (RTX 3050 Ti),
errors in units of the lid speed U, `N = 20`, `dt = 0.5`:

| grid | max error u | max error v | min of u on the centreline (Ghia: -0.2109) |
|---|---|---|---|
| 33 x 33 | 0.046 | 0.062 | -0.167 |
| 65 x 65 | 0.022 | 0.028 | -0.189 |
| 129 x 129 | 0.010 | 0.010 | -0.201 |
| 257 x 257 | 0.003 | 0.005 | -0.208 |

- The error shrinks by about 2x per grid doubling: the scheme is first order (semi-Lagrangian advection).
  Ghia's own solution is a 129 x 129 second-order one, so differences of a few thousandths of U at 257 are
  inside the reference's error.
- The iteration budget is not what limits accuracy here: N = 20, 100 and 400 give the same error at 129 x 129
  (N = 5 is slightly worse: 0.016 vs 0.010). Halving the time step from 0.5 to 0.125 changes it from 0.010
  to 0.008. The remaining error is spatial.
- Residual divergence of the final field is about 1% of the velocity gradient (L2, interior cells), the
  collocated-grid projection limit described below.
- A 30% error in the viscosity makes the 129 x 129 test fail (checked by mutation).
- At Re = 100 the flow is smooth. Higher Re (Ghia tabulates up to 10,000) would mostly measure the
  numerical diffusion of the advection scheme; it has not been run.

## Status

Feature-complete for the scenes above. Built and tested headless on WSL2 (Ubuntu) with CUDA 12.0; the
live viewer additionally needs OpenGL, GLFW and GLEW. Not done: multigrid, a staggered grid, 3D (see below).

## Known limitations

- **Collocated grid.** Velocity and pressure live at the same points, and the divergence and gradient use
  central differences, so the projection is approximate: a checkerboard pressure mode is invisible to the
  gradient, and the divergence after projection is small but not zero. A staggered (MAC) grid fixes both.
- **Pressure solve not converged.** 20 red-black Gauss-Seidel sweeps (warm-started from the previous step's
  pressure) remove the high-frequency error; the smooth part converges in $O(n^2)$ sweeps. There is no
  residual check. Multigrid would make the cost independent of the grid size.
- **Diffusion iterations.** Jacobi converges with factor $4a/(1+4a)$ per iteration: at the default
  $a = 1.5$ about 5% of the first correction is left after 20 iterations, and the early exit stops when no
  cell changes by more than `epsilon` (1.0).
- **Velocity limiter.** `limit_velocity` clamps each velocity component to $0.9\,\Delta x/\Delta t$
  (9 cells per time unit at the defaults). Semi-Lagrangian advection would be stable without it; it keeps
  back-traces short, but it also truncates real speeds: in scene 1 without it, 17% of the cells exceed
  the cap after 300 steps, peaking at 9.9 (measured at 256x256 with `vmax <= 0`, which switches it off).
- **Numerical diffusion.** First-order semi-Lagrangian advection smooths every step, so the effective
  Reynolds number is far below the nominal one; vorticity confinement in the wind-tunnel scenes is a visual
  technique, not a turbulence model. 2D only.
- **Solid cells in the pressure solve.** The pressure stencil does not exclude solid neighbours; the
  Neumann boundary is applied after each sweep instead.
- **Not bitwise reproducible with temperature.** The buoyancy reference temperature is a float `atomicAdd`
  sum, whose order depends on block scheduling: two runs of scene 7 differ by ~3e-5 after 60 steps.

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

The charts above were measured before the November 2026 changes; the hardware was not recorded. Measured
again after them (scene 1, 1024x1024, 16x16 blocks, best of four interleaved runs):

| | old code (`132f34f`) | after the diffusion fix (default viscosity 15) |
|---|---|---|
| GPU, RTX 3050 Ti Laptop (sm_86), CUDA 12.0 under WSL2, driver 555.97 | 7.9 ms/step | 9.0 ms/step |
| CPU, Ryzen 9 5900HS, serial / OpenMP 16 threads | | 104 / 48 ms/step |

The fixed solve is ~15% slower because it now runs its iterations instead of stopping early. The laptop GPU
throttles under sustained load (735 MHz at 87 °C during the long benchmark), so long runs vary by 2x; the
table uses short interleaved runs, and the block-size ranking on this GPU is not settled by these
measurements.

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

## License

MIT, see [LICENSE](LICENSE). Vendored Dear ImGui keeps its own MIT licence; the TUM logo bitmap is not covered (see LICENSE).

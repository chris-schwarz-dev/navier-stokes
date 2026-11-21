# Performance improvement ideas

Notes from a pass over the solver looking for ways to speed up the
simulation, ranked roughly by expected impact. Grounded in the code as
of `live_sim` (commit 58bb8f0). Checked items have been applied.

Each applied item is tagged as a checkpoint (alongside `v0-initial` and
`v1-live-view`) so it can be benchmarked against earlier and later
versions with `scripts/benchmark_versions.sh <tag> <tag> ...` plus
`scripts/plot_benchmark_comparison.py` (see README.md).

See README.md's "Performance" section for the actual measured numbers
across this whole tag history (not just claims per-item): a real,
reproducible cross-version comparison chart plus a GPU-vs-CPU
(`cpu/fluid_sim_cpu.cpp`) comparison, both committed under `assets/`.

Note for future comparisons: `v8-heat-source-diffusion` (between v7 and
whatever comes next) is a correctness fix, not a perf item from this
list, but it adds a real, unconditional temperature-diffusion Jacobi
loop to every simulation_update_step call, for every scene (see its own
commit message). A timing difference across that tag is expected and
is not a regression in any of the items below.

- [x] **1. Stop allocating/freeing GPU memory every step.**
  `simulation_update_step` (`kernels.cu`) called `cudaMalloc`/`cudaFree`
  for `T_avg` and `d_dif`, and `malloc`/`free` for `h_dif`, on every
  single call, i.e. every frame in the live viewer and every iteration
  of the benchmark loop. `cudaMalloc`/`cudaFree` are synchronizing
  driver calls; doing them dozens of times a second is pure waste since
  these buffers are the same fixed size (one float, one int) on every
  call regardless of grid resolution. Fixed by allocating them once in
  the caller and passing them in. Tagged `v2-no-per-step-alloc`.

- [x] **2. Remove the per-iteration convergence check in the Jacobi
  loops.** The velocity-diffusion loop and dye-diffusion loop in
  `simulation_update_step` each iteration: run the diffusion kernel,
  then run a full-grid `differences`/`vec_differences` kernel, a
  `cudaMemset`, and a blocking `cudaMemcpy` device-to-host to check
  `h_dif`. That is a full GPU pipeline drain and CPU/GPU sync point on
  every one of up to `N` (20) iterations, twice per step. On a
  1024x1024 grid the actual kernel work per iteration is small relative
  to this sync overhead, so this was likely the largest remaining cost
  in the step. Note the pressure Jacobi loop (`calc_pressure` in
  `kernels.cu`) has no early exit at all already, it always runs the
  full `N` passes, so there was nothing to change there. Fixed by
  checking convergence only every `CONVERGENCE_CHECK_INTERVAL` (4)
  iterations, and always on the last one so `N` is still respected,
  cutting the blocking syncs by roughly 4x while keeping the early-exit
  behavior (chosen over dropping the check entirely, since `N` is
  user-adjustable live via the ImGui panel and early exit still matters
  when it's set high). Tagged `v3-less-frequent-convergence-check`.

- [x] **3. Fix the row-by-row host<->device copies.** The render loop
  and boundary upload in `simulation.cu` (`main()`) each copy a field
  with a `for` loop of `height` (1024) separate `cudaMemcpy` calls
  instead of one `cudaMemcpy2D`. Each `cudaMemcpy` has fixed API/launch
  overhead, so this was ~1024x more driver calls than needed. Fixed by
  replacing all three live-code occurrences (the startup boundary dump,
  the per-scene-load boundary refresh, and the every-frame dye-field
  copy for rendering) with a single `cudaMemcpy2D(...)` call each, the
  way `init_tum_logo_skalar_field` in `skalar_fields.cu` already did it
  correctly. (A fourth occurrence exists only inside the commented-out
  file-saving loop in `main()`, dead code, left as is.) Tagged
  `v4-cudamemcpy2d`.

- [x] **4. Skip the host round-trip for rendering entirely.** Every
  frame: GPU dye field -> host buffer -> `glTexSubImage2D` upload back
  to GPU. Fixed with CUDA-OpenGL interop
  (`cudaGraphicsGLRegisterImage`/`cudaGraphicsMapResources` in
  `renderer.cu`): `render_dye_field` now copies the dye field directly
  from device memory into the GL texture's own storage
  (`cudaMemcpy2DToArray`, device-to-device), no host buffer and no PCIe
  round trip through the CPU. `simulation.cu` no longer allocates or
  copies into an `h_dye` host buffer at all.

  Important portability note found while testing this: CUDA/GL interop
  is not available on every platform, `cudaGraphicsGLRegisterImage`
  reliably fails under WSL2 specifically with "OS call failed or
  operation not supported on this OS", even though CUDA compute and
  OpenGL both work fine independently there. `init_live_view` treats
  that failure as non-fatal and `render_dye_field` falls back to the
  original host-buffer-copy path (`g_dye_interop_available`) in that
  case, so the viewer still runs everywhere, it just only gets this
  speedup where interop is actually supported. Verified by running the
  live viewer on this WSL2 machine: it falls back and runs without
  crashing; the interop path itself could not be visually verified on
  this machine since it isn't reachable here, worth confirming on a
  native Linux/Windows setup with working interop if one is available.
  Tagged `v5-gl-interop-rendering`.

- [x] **5. Faster pressure solve.** Plain Jacobi (`calc_pressure` in
  `kernels.cu`) converged slowly, which is why `N` (20) fixed
  iterations are needed with no early exit. Replaced with Red-Black
  Gauss-Seidel (`calc_pressure_rb`): two passes per iteration over
  alternating checkerboard cells ((x+y) even/odd), updating `p` in
  place instead of ping-ponging between `p`/`p2` (safe without double
  buffering since every cell's 4 neighbors in this 5-point stencil
  always have the opposite color, so the two color passes never race).
  Converges roughly twice as fast per iteration than Jacobi for the
  same memory traffic, since the black pass already sees this same
  iteration's freshly updated red values. A conjugate-gradient or
  multigrid solver would do better still, but is a bigger rewrite.

  This changes core solver math (unlike items 1-4), so it was checked
  numerically with a throwaway test harness (not committed): ran the
  real scene setup for 400 steps at 256x256 and compared field
  statistics against the previous Jacobi version run the same way. No
  NaN/Inf either way; dye field stayed in the same bounded, physically
  sensible range in both, and the dye/pressure sums tracked each other
  closely (within ~2%) at every checkpoint, the small remaining
  difference being expected since RBGS reaches a more converged
  pressure solution than Jacobi in the same `N` iterations. Tagged
  `v6-red-black-pressure`.

- [x] **6. Replace the `compute_sum` atomic reduction.** `compute_sum`
  in `kernels.cu` had every thread `atomicAdd` into one global float,
  i.e. up to ~1M threads (at the default 1024x1024) all contending for
  a single memory location every step. Fixed with a block-level
  shared-memory tree reduction: each block reduces its own threads'
  values into one partial sum first, and only thread 0 of each block
  does one `atomicAdd`, cutting the atomic contention from one add per
  cell down to one add per block. Needs
  `blockDim.x*blockDim.y*sizeof(float)` bytes of dynamic shared memory,
  passed as the kernel's third `<<<...>>>` launch argument; assumes
  `blockDim.x*blockDim.y` is a power of two, true for every block shape
  actually used in this project.

  Verified with a throwaway test harness (not committed, written to the
  scratchpad directory this time): filled a 1024x1024 field with a
  non-trivial pattern (so summation order actually matters), compared
  the GPU reduction's result against a plain double-accumulator CPU sum
  of the same data, for every block size Benchamark in `helpers.cu`
  actually exercises (1x1 through 32x32). All matched to within ~1e-6
  relative error, consistent with normal floating-point summation-order
  noise for a million-element sum, not a bug. Tagged
  `v7-block-reduction-sum`.

- [x] **7. Shared-memory tiling for the stencil kernels.**
  `vel_diffusion_implicit`, `skalar_diffusion_implicit`,
  `calc_pressure_rb`, `calc_divergence`, `subtract_pressure_gradient`
  (all in `kernels.cu`) each independently re-fetched every neighbor
  from global memory, with no reuse across threads in a block. Each now
  loads a (blockDim.x+2) x (blockDim.y+2) tile of its own block's cells
  plus a 1-cell halo into `__shared__` memory once, then reads all 4
  neighbors from there instead. Sized for the largest block this
  project ever launches (32x32); smaller blocks (Benchamark's smaller
  test sizes) just use less of the tile. Halo loads clamp to
  `[0, width-1]`/`[0, height-1]`, safe for any grid size including ones
  not evenly divisible by the block size (the live viewer's grid-resize
  control allows arbitrary dimensions). `calc_pressure_rb`'s tiling
  needed its own reasoning since it updates its buffer in place across
  two color passes; see its own comment for why loading every cell's
  value into the shared tile regardless of color, before either pass
  checks its own color, does not introduce any new race. Only the
  float/float2 field data is tiled, not the boundary mask, to keep the
  change smaller (see item 6's note on why that data is the dominant
  bandwidth consumer). The boundary mask's own out-of-bounds-safety was
  incidentally tightened along the way: `x`/`y` are now checked against
  `width`/`height` before the boundary mask is read in every kernel
  here, not after.

  Verified numerically (not committed) after every single kernel was
  changed, not just once at the end: ran scene 7 for 500 steps through
  the real `load_scene()` path, at both a power-of-2 grid (256x256) and
  a grid not evenly divisible by the block size (250x199, to exercise
  the halo-clamping specifically), comparing dye/temperature/velocity/
  pressure field statistics against the pre-tiling kernels each time.
  All matched to about 7-8 significant figures throughout, consistent
  with floating-point reordering, not a behavior change, at every step
  of the rewrite. Tagged `v12-shared-memory-tiling`.

- [x] **8. Texture memory for advection.** `advect_velocity` and
  `advect_skalar` (used for dye and, since v9, temperature) did manual
  4-sample bilinear interpolation from global memory. Each source field
  is now bound as a CUDA texture object (`cudaResourceTypePitch2D`,
  reading the existing pitched device buffer directly, no copy into a
  separate `cudaArray` needed) with hardware linear filtering and
  clamp-to-edge addressing, so the texture unit does that interpolation
  itself, through the texture cache, replacing the 4 separate global
  loads (redundantly repeated by every neighboring thread whose own
  sample overlaps) with one `tex2D` fetch. `dye_old`/`u_old`'s pointer
  changes every step (ping-ponged after each `advect_*` call), so a
  fresh texture object is created and destroyed around each call rather
  than cached; `advect_skalar`/`advect_velocity` are each called only
  once per step (not in a Jacobi-style loop), so this is a small, fixed
  per-step cost.

  Unlike every other item on this list, this one is **not** a
  bit-for-bit-modulo-reordering change: GPU texture hardware
  interpolates with quantized (typically 9-bit fractional) weights
  instead of full float32, a well-known, standard, and generally
  accepted tradeoff for this exact technique (GPU Gems, chapter 38, "Fast
  Fluid Dynamics Simulation on the GPU", by Mark Harris, builds its
  advection on the same hardware bilinear filtering). Quantified with a
  throwaway test harness (not committed): ran scene 1 (tube flow, heavy
  advection) for 500 steps at 256x256 and dumped the full dye and
  velocity fields for a per-cell diff against the pre-texture version.
  Dye (range 0-100): max per-cell difference 0.20, mean 0.017 (about
  0.2% and 0.02% of the field's range). Velocity (range roughly -1 to
  8.7): max per-cell difference 0.0069, mean 0.00064. No NaN, no
  blow-up, aggregate sums matched to ~3e-4 relative. Worth knowing
  about if any future check on this project ever expects bit-exact
  reproducibility from the advection step specifically; everything else
  in `simulation_update_step` still is. Tagged `v13-texture-advection`.

- [x] **9. Reduce kernel-launch count.** A single
  `simulation_update_step` call launches somewhere around 150-250
  kernels once both Jacobi loops at `N` (20) each are counted with
  their boundary-update passes. At this grid size, launch overhead is
  non-trivial relative to per-kernel work. After item 2 (which removes
  the worst offenders), fused two producer/consumer kernel pairs that
  each communicated through a scratch field nothing else ever reads:
  `simple_bouyancy_2` + `add_force_buoyancy` (through `bouyancy_force`)
  became one `apply_buoyancy_force` kernel, and `calc_gradient` +
  `add_force(..., -1.0f, ...)` (through `gradient`) became one
  `subtract_pressure_gradient` kernel. Each fusion removes one kernel
  launch and one full float2-grid round trip (write then immediately
  read back) per step. Also fixed a latent out-of-bounds read while
  rewriting these: both replaced kernels checked the boundary mask
  before checking `x`/`y` against `width`/`height`, so for a thread
  past `height` (possible since grid dimensions round up to a full
  block) they could read `boundary` past its allocated `height` rows;
  the new kernels check bounds first. `bouyancy_force` and `gradient`
  are still allocated and threaded through `simulation_update_step`'s
  signature for now (like `p2` after item 5), just unused inside it.

  Verified numerically (not committed): ran scene 7 for 500 steps at
  256x256 through the real `load_scene()` path, once against these
  fused kernels and once against the pre-fusion `kernels.cu` (via
  `git show HEAD:kernels.cu`), and compared dye/temperature/velocity
  field statistics. They matched to about 8 significant figures
  (~1e-8 relative difference), consistent with ordinary
  floating-point reordering, not a behavior change.

- [x] **10. Block size tuning.** The fixed `dim3 block(32, 32)` in
  `simulation.cu` was the max thread count per block, which for
  register-light, shared-memory-free kernels isn't necessarily optimal
  for occupancy. Profiled with the project's own `Benchamark()`
  (`helpers.cu`) rather than guessing, run against the final kernels
  (after items 7-9 landed, since the right answer depends on the final
  kernel shapes, as this item originally noted): 300 updates at the
  default 1024x1024 grid, block sizes 4x4/8x8/16x16/32x32 (skipped
  1x1/2x2, unrealistic choices that take very long at this grid size
  and would say nothing useful). Real results:

  | block | seconds (300 steps) | ms/step |
  |---|---|---|
  | 4x4 | 7.28 | 24.3 |
  | 8x8 | 3.01 | 10.0 |
  | 16x16 | 2.61 | 8.7 |
  | 32x32 (old default) | 3.45 | 11.5 |

  16x16 won, by a reproducible ~25% over 32x32 (confirmed with a second
  independent run: 2.36s/3.06s and 2.40s/3.34s for 16x16/32x32). Cause
  not profiled. The first guess here was the fixed 34x34 shared tile,
  but that is only ~4.6 KB per block, far below the shared memory per
  SM. A likelier cause (corrected 2026-11, still to be confirmed with
  Nsight Compute's achieved occupancy) is the thread limit: on sm_86 an
  SM holds at most 1536 threads, so a 1024-thread 32x32 block fits only
  once (67% occupancy), while six 256-thread 16x16 blocks fill it. The
  GPU these numbers came from was not recorded, and on an RTX 3050 Ti
  Laptop the ranking was not reproducible under thermal throttling
  (README, Performance). Changed the default
  in `simulation.cu` and `scene_registry.cu`'s `resize_simulation` from
  32x32 to 16x16 based on this.

  Verified numerically (not committed): ran scene 7 for 500 steps at
  256x256 with each of block sizes 4x4/8x8/16x16/32x32 and compared
  dye/temperature sums. All four matched to about 7-8 significant
  figures, confirming block size only changes speed here, not results.
  Tagged `v14-block-size-16x16`.

All 10 items are now done.

## Post-completion follow-up

- [x] **11. Skip the temperature pipeline for scenes that don't use
  it.** User's observation: only one scene (7, the TUM logo heat
  source) ever actually uses `temp_field`; every other scene diffuses
  and advects a field that stays permanently 0, paying for a second
  full N-iteration diffusion loop plus advection every step for
  nothing observable. Fixed by gating that loop (and its texture-based
  advection) behind `simulate_temperature` (`heat_source_value != 0.0f`,
  the same signal `load_tum_logo_heat_source_scene` already sets), in
  `simulation_update_step`. `compute_sum`/`apply_buoyancy_force`
  themselves stay unconditional even though their result is also
  always exactly 0 for those scenes: `apply_buoyancy_force` is the
  *only* place in the whole step that clamps velocity to
  `[-vmax, vmax]` (see its own comment), so gating it too silently
  removed the simulation's only velocity bound for every non-heat
  scene, not just a zero force. Caught this exactly the way it should
  be caught: a first attempt that gated both was tested numerically
  against the ungated version and scene 1's dye sum measurably
  diverged over 300 steps (not floating-point noise, a real behavior
  change); narrowing the gate to just the diffusion+advection loop
  fixed it. Verified again after the fix: scene 1 (no heat source)
  now matches the ungated version's dye sum **exactly**
  (`9439292.532557` both), confirming the corrected gate changes
  nothing observable; scene 7 (heat source) is unaffected (~8 sig
  figs, normal fp reordering) and still simulates temperature fully.
  About 12% faster for scene 1 at 1024x1024 (6.97 ms/step vs 7.92
  ms/step over 300 steps). Tagged `v15-conditional-temperature`.

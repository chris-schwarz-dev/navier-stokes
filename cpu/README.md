# CPU reference implementation

A CPU port of the GPU solver (`../src/kernels.cu`'s
`simulation_update_step`), for a fair single-/multi-threaded CPU timing
comparison against it. See `fluid_sim_cpu.cpp`'s own top comment for
the full rationale and what is and isn't ported.

Minimal on purpose: just the numerical scheme (advection, diffusion,
pressure projection) for the exact scene the GPU benchmark path itself
uses (a sphere obstacle in tube flow with dye inlet lines), dye field
only, no rendering, no scene registry, no ImGui, no temperature/
heat-source machinery (which the GPU path also skips for this scene,
see `../PERFORMANCE_IDEAS.md` item 11). Same numerical scheme the GPU
version settled on, not a simplified one.

## Building and running

```
g++ -O3 -o fluid_sim_cpu_serial fluid_sim_cpu.cpp
g++ -O3 -fopenmp -o fluid_sim_cpu_omp fluid_sim_cpu.cpp

./fluid_sim_cpu_serial [N_updates] [width] [height]
./fluid_sim_cpu_omp    [N_updates] [width] [height]
```

Defaults: 300 updates, 1024x1024 (matching the GPU benchmark's default
grid). Thread count for the OpenMP build follows the usual OpenMP
environment variables (`OMP_NUM_THREADS=4 ./fluid_sim_cpu_omp ...`),
defaulting to all available cores.

Compare against the GPU build at a matching update count and grid
size, for example:

```
make -C .. simulation && (cd .. && ./simulation 300 16)   # headless benchmark, 300 steps, 16x16 blocks
```

(the GPU's own `Benchamark()` sweeps several block sizes and defaults
to 5000 updates; see `../PERFORMANCE_IDEAS.md`'s note on
`BENCH_N_UPDATES`/`BENCH_BLOCK_SIZES` in `../scripts/benchmark_versions.sh`
for a faster, single-block-size run instead).

## Verified

Both binaries produce identical results at any thread count (the
algorithm is deterministic: Red-Black Gauss-Seidel and Jacobi are both
race-free by construction, see the source comments). Cross-checked
against the GPU build from before texture advection at 256x256/500 steps:
dye field sum matched to about 9 significant figures (a sum is a weak
check; the physics tests in `../tests/` are the independent one). A small
(~7e-4 relative) difference remains against later GPU builds, because GPU
texture-hardware advection (`PERFORMANCE_IDEAS.md` item 8) uses
quantized interpolation weights that this plain-float32 CPU port
doesn't; expected and documented, not a bug.

Since November 2026 the CPU port and the GPU solver both use the fixed backward-Euler diffusion
(constant right-hand side u^n, see src/kernels.cu) and the same default viscosity (15).

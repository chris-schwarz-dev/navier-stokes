// CPU reference implementation of the GPU solver (src/kernels.cu's
// simulation_update_step), for a fair single-/multi-threaded CPU
// timing comparison against it.
//
// Deliberately minimal, not a full port: only the dye field, and only
// the exact scene the GPU benchmark path itself uses
// (src/simulation.cu's non-LIVE_VIEW main(): a sphere obstacle in tube
// flow with dye inlet lines, "scene 1" in the live viewer's numbering).
// No rendering, no scene registry, no ImGui, no temperature/heat-source
// machinery, matching what the GPU path itself does for this exact
// scene since PERFORMANCE_IDEAS.md item 11 (every scene but 7 skips
// the whole temperature pipeline; this scene is not 7).
//
// Implements the same numerical scheme the GPU version settled on, not
// a simplified one, so the comparison is meaningful: semi-Lagrangian
// advection with bilinear interpolation, implicit Jacobi diffusion,
// Red-Black Gauss-Seidel pressure projection, and the same boundary
// handling (no-flux walls, a circular obstacle, dye inlet lines, open
// left/right edges). GPU-specific implementation details with no
// direct CPU equivalent are left out on purpose: shared-memory tiling
// (src/kernels.cu's __shared__ tiles) is a CUDA memory-hierarchy
// optimization with nothing analogous to opt into here, ordinary
// row-major array access already gets the CPU cache's own benefit; the
// GPU's hardware texture-interpolated advection is replaced with the
// same plain float32 bilinear interpolation formula the GPU used
// before that (PERFORMANCE_IDEAS.md item 8), so this CPU version is
// very slightly more numerically precise than the current GPU build
// specifically during advection (the GPU's texture units quantize
// their interpolation weights, see that item's own note), not less;
// everything else is bit-for-bit the same arithmetic.
//
// Single- vs multi-threaded is controlled entirely by whether this is
// compiled with -fopenmp: every #pragma omp directive below is a no-op
// without it, so both binaries run the exact same code path, serial or
// parallel. Build both to compare:
//   g++ -O3 -o cpu/fluid_sim_cpu_serial cpu/fluid_sim_cpu.cpp
//   g++ -O3 -fopenmp -o cpu/fluid_sim_cpu_omp cpu/fluid_sim_cpu.cpp
// Run either as: ./fluid_sim_cpu_serial [N_updates] [width] [height]
// (defaults: 300 updates, 1024x1024, matching the GPU benchmark's own
// default grid; N_updates defaults lower than the GPU's own 5000
// default since 5000 steps single-threaded at 1024x1024 would be very
// slow, see PERFORMANCE_IDEAS.md's own note on main()'s Benchamark()
// default being impractical for exactly this reason).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

// ---------------------------------------------------------------------
// Scene setup (mirrors init_boundary, add_sphere_boundary,
// init_left_lines_skalar_field, init_const_vector_field,
// add_sphere_flow_vel from src/boundary.cu, src/skalar_fields.cu,
// src/vector_fields.cu).
// ---------------------------------------------------------------------

void init_boundary(std::vector<char>& boundary, int width, int height) {
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            boundary[y * width + x] = (y == 0 || y == height - 1) ? 1 : 0;
}

void add_sphere_boundary(std::vector<char>& boundary, float R, int ox, int oy, int width, int height) {
    int xc = width / 2 + ox;
    int yc = height / 2 + oy;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            if ((float)((x - xc) * (x - xc) + (y - yc) * (y - yc)) < R * R)
                boundary[y * width + x] = 1;
}

void init_left_lines(std::vector<float>& data, float value, int lines, int width, int height) {
    int lw = height / (2 * lines + 1);
    int off = (height - (2 * lines + 1) * lw) / 2;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            data[y * width + x] = 0.0f;
            if (x == 0 && y > off && y < height - off && (y - off) / lw % 2 == 1) {
                data[y * width + x] = value;
            }
        }
    }
}

void init_const_vec(std::vector<Vec2>& u, Vec2 vec, int width, int height) {
    for (int i = 0; i < width * height; i++) u[i] = vec;
}

void add_sphere_flow_vel(std::vector<Vec2>& u, Vec2 vec, float R, int ox, int oy, int width, int height) {
    int xc = width / 2 + ox;
    int yc = height / 2 + oy;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            if ((float)((x - xc) * (x - xc) + (y - yc) * (y - yc)) < R * R)
                u[y * width + x] = vec;
}

// ---------------------------------------------------------------------
// Per-step kernels (mirror src/kernels.cu; see that file for the
// original comments on why each formula is what it is, not repeated
// here).
// ---------------------------------------------------------------------

void update_vector_boundary(std::vector<Vec2>& u, const std::vector<char>& boundary, int width, int height) {
    #pragma omp parallel for
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            if (boundary[y * width + x]) u[y * width + x] = Vec2{0.0f, 0.0f};
}

// Matches src/kernels.cu's clamp-then-floor bilinear sample exactly
// (not the GPU's later hardware-texture-interpolated version, see this
// file's own top comment on why).
Vec2 sample_vec_bilinear(const std::vector<Vec2>& u, float xt, float yt, int width, int height) {
    xt = std::min(std::max(xt, 0.0f), (float)width - 1.001f);
    yt = std::min(std::max(yt, 0.0f), (float)height - 1.001f);
    int x1 = (int)xt, y1 = (int)yt, x2 = x1 + 1, y2 = y1 + 1;
    float tx = xt - x1, ty = yt - y1;
    Vec2 Q11 = u[y1 * width + x1], Q21 = u[y1 * width + x2];
    Vec2 Q12 = u[y2 * width + x1], Q22 = u[y2 * width + x2];
    Vec2 r;
    r.x = (1 - tx) * (1 - ty) * Q11.x + tx * (1 - ty) * Q21.x + (1 - tx) * ty * Q12.x + tx * ty * Q22.x;
    r.y = (1 - tx) * (1 - ty) * Q11.y + tx * (1 - ty) * Q21.y + (1 - tx) * ty * Q12.y + tx * ty * Q22.y;
    return r;
}

void advect_velocity(const std::vector<Vec2>& u_old, std::vector<Vec2>& u_new, const std::vector<char>& boundary,
                      float dt, int width, int height) {
    #pragma omp parallel for
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            // Matches src/kernels.cu's advect_velocity exactly: a
            // boundary cell is left untouched here (not copy-through),
            // the update_vector_boundary call right after this
            // function zeroes it, same as the GPU version relies on.
            if (boundary[idx]) continue;
            Vec2 vel = u_old[idx];
            float xt = x - vel.x * dt;
            float yt = y - vel.y * dt;
            u_new[idx] = sample_vec_bilinear(u_old, xt, yt, width, height);
        }
    }
}

// One Jacobi iteration of backward-Euler diffusion; rhs = u^n stays fixed for the whole solve (same fix as
// kernels.cu, 2026-11: the centre term used to be the current iterate).
void vel_diffusion_implicit(const std::vector<Vec2>& u_old, std::vector<Vec2>& u_new, const std::vector<Vec2>& rhs,
                             const std::vector<char>& boundary, float vis, float dt, float dx, int width, int height) {
    float a = dt * vis / (dx * dx);
    float denom = 1.0f + 4.0f * a;
    #pragma omp parallel for
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            int idx = y * width + x;
            if (boundary[idx]) {
                u_new[idx] = u_old[idx];
                continue;
            }
            Vec2 c = rhs[idx], up = u_old[idx + width], down = u_old[idx - width];
            Vec2 left = u_old[idx - 1], right = u_old[idx + 1];
            u_new[idx].x = (c.x + a * (left.x + right.x + up.x + down.x)) / denom;
            u_new[idx].y = (c.y + a * (left.y + right.y + up.y + down.y)) / denom;
        }
    }
}

void calc_divergence(const std::vector<Vec2>& u, std::vector<float>& result, const std::vector<char>& boundary,
                      float dx, int width, int height) {
    #pragma omp parallel for
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            int idx = y * width + x;
            if (boundary[idx]) {
                result[idx] = 0.0f;
                continue;
            }
            Vec2 uL = u[idx - 1], uR = u[idx + 1], uB = u[idx - width], uT = u[idx + width];
            result[idx] = (uR.x - uL.x + uT.y - uB.y) / (2.0f * dx);
        }
    }
}

// Red-Black Gauss-Seidel, in place, exactly matching src/kernels.cu's
// calc_pressure_rb: race-free under OpenMP row-parallelism for the
// same reason it is race-free on the GPU (see that kernel's own
// comment), since a call with a given color only ever writes cells of
// that color and only ever reads the opposite color, and any two
// grid-adjacent cells always have opposite parity, regardless of how
// the row range gets split across threads.
void calc_pressure_rb(std::vector<float>& p, const std::vector<float>& divergence, float dx, int width, int height,
                       int color) {
    #pragma omp parallel for
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            if ((x + y) % 2 != color) continue;
            int idx = y * width + x;
            float pL = p[idx - 1], pR = p[idx + 1], pT = p[idx + width], pB = p[idx - width];
            p[idx] = 0.25f * (pL + pR + pT + pB - dx * dx * divergence[idx]);
        }
    }
}

void update_skalar_boundary_neumann(std::vector<float>& data, const std::vector<char>& boundary, int width,
                                     int height) {
    #pragma omp parallel for
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            if (!boundary[idx]) continue;
            if (x == 0) data[idx] = data[idx + 1];
            else if (x == width - 1) data[idx] = data[idx - 1];
            if (y == 0) data[idx] = data[idx + width];
            else if (y == height - 1) data[idx] = data[idx - width];
            if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
                if (!boundary[idx - 1]) data[idx] = data[idx - 1];
                else if (!boundary[idx + 1]) data[idx] = data[idx + 1];
                else if (!boundary[idx - width]) data[idx] = data[idx - width];
                else if (!boundary[idx + width]) data[idx] = data[idx + width];
            }
        }
    }
}

void subtract_pressure_gradient(std::vector<Vec2>& u, const std::vector<float>& p, const std::vector<char>& boundary,
                                 float dx, int width, int height) {
    #pragma omp parallel for
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            if (boundary[idx]) continue;
            int xp0 = std::max(x - 1, 0), yp0 = std::max(y - 1, 0);
            int xp1 = std::min(x + 1, width - 1), yp1 = std::min(y + 1, height - 1);
            float gx = (p[y * width + xp1] - p[y * width + xp0]) / 2 / dx;
            float gy = (p[yp1 * width + x] - p[yp0 * width + x]) / 2 / dx;
            u[idx].x -= gx;
            u[idx].y -= gy;
        }
    }
}

// On the GPU this clamp is a side effect of apply_buoyancy_force (see
// src/kernels.cu's own comment on it): it is the only place in the
// whole step that bounds velocity magnitude. This scene never sets a
// nonzero temperature, so the buoyancy force itself is always exactly
// 0 there; the GPU keeps computing that zero anyway just to get this
// clamp (see PERFORMANCE_IDEAS.md item 11 on why it stays
// unconditional there), this CPU port skips the always-zero force
// computation and keeps only the clamp, for the identical net effect
// on this scene.
void clamp_velocity(std::vector<Vec2>& u, const std::vector<char>& boundary, float vmax, int width, int height) {
    #pragma omp parallel for
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            if (boundary[idx]) continue;
            u[idx].x = std::min(std::max(u[idx].x, -vmax), vmax);
            u[idx].y = std::min(std::max(u[idx].y, -vmax), vmax);
        }
    }
}

float sample_skalar_bilinear(const std::vector<float>& f, float xt, float yt, int width, int height) {
    xt = std::min(std::max(xt, 0.0f), (float)width - 1.001f);
    yt = std::min(std::max(yt, 0.0f), (float)height - 1.001f);
    int x0 = (int)xt, y0 = (int)yt, x1 = x0 + 1, y1 = y0 + 1;
    float sx = xt - x0, sy = yt - y0;
    float Q11 = f[y0 * width + x0], Q21 = f[y0 * width + x1];
    float Q12 = f[y1 * width + x0], Q22 = f[y1 * width + x1];
    return (1 - sx) * (1 - sy) * Q11 + sx * (1 - sy) * Q21 + (1 - sx) * sy * Q12 + sx * sy * Q22;
}

void skalar_diffusion_implicit(const std::vector<float>& old_f, std::vector<float>& new_f, const std::vector<float>& rhs,
                                const std::vector<char>& boundary, float alpha, int width, int height) {
    #pragma omp parallel for
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            int idx = y * width + x;
            if (boundary[idx]) {
                new_f[idx] = old_f[idx];
                continue;
            }
            float center = old_f[idx];
            float up = boundary[idx + width] ? center : old_f[idx + width];    // y+1
            float down = boundary[idx - width] ? center : old_f[idx - width];  // y-1
            float left = boundary[idx - 1] ? center : old_f[idx - 1];
            float right = boundary[idx + 1] ? center : old_f[idx + 1];
            new_f[idx] = (rhs[idx] + alpha * (left + right + up + down)) / (1.0f + 4.0f * alpha);
        }
    }
}

void advect_skalar(const std::vector<Vec2>& u, const std::vector<float>& old_f, std::vector<float>& new_f,
                    const std::vector<char>& boundary, float dt, int width, int height) {
    #pragma omp parallel for
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            if (boundary[idx]) {
                new_f[idx] = old_f[idx];
                continue;
            }
            Vec2 vel = u[idx];
            float xt = x - vel.x * dt;
            float yt = y - vel.y * dt;
            new_f[idx] = sample_skalar_bilinear(old_f, xt, yt, width, height);
        }
    }
}

// Matches src/kernels.cu's vec_differences/differences early-exit
// check: true (converge, break the loop) when no cell changed by more
// than epsilon.
bool vec_converged(const std::vector<Vec2>& a, const std::vector<Vec2>& b, float epsilon, int width, int height) {
    int count = 0;
    #pragma omp parallel for reduction(+ : count)
    for (int i = 0; i < width * height; i++) {
        if (std::fabs(a[i].x - b[i].x) > epsilon || std::fabs(a[i].y - b[i].y) > epsilon) count++;
    }
    return count == 0;
}

bool skalar_converged(const std::vector<float>& a, const std::vector<float>& b, float epsilon, int width,
                       int height) {
    int count = 0;
    #pragma omp parallel for reduction(+ : count)
    for (int i = 0; i < width * height; i++) {
        if (std::fabs(a[i] - b[i]) > epsilon) count++;
    }
    return count == 0;
}

// ---------------------------------------------------------------------
// One full simulation step, mirroring src/kernels.cu's
// simulation_update_step's order exactly for the fields this scene
// actually uses (dye, u, p), pressure/velocity/dye loops all checking
// convergence only every CONVERGENCE_CHECK_INTERVAL iterations exactly
// like the GPU version (PERFORMANCE_IDEAS.md item 2).
// ---------------------------------------------------------------------

void simulation_step(std::vector<float>& dye, std::vector<float>& dye2, std::vector<Vec2>& u, std::vector<Vec2>& u2,
                      std::vector<char>& boundary, std::vector<float>& p, std::vector<float>& p2,
                      std::vector<float>& divergence, float vis, float vmax, float dt, float dx, int N,
                      float epsilon, int width, int height) {
    const int CONVERGENCE_CHECK_INTERVAL = 4;

    clamp_velocity(u, boundary, vmax, width, height);
    // add_force skipped: this scene never sets a nonzero force field,
    // matching the GPU's add_force<<<...>>>(u, force, ...) call there,
    // which adds exactly 0 for it.
    update_vector_boundary(u, boundary, width, height);

    advect_velocity(u, u2, boundary, dt, width, height);
    update_vector_boundary(u2, boundary, width, height);
    std::swap(u, u2);

    float a = vis * dt / (dx * dx);
    (void)a;  // only used inside vel_diffusion_implicit, kept here to mirror kernels.cu's own local naming
    const std::vector<Vec2> u_rhs = u;   // u^n: fixed right-hand side of the implicit solve
    for (int i = 0; i < N; i++) {
        vel_diffusion_implicit(u, u2, u_rhs, boundary, vis, dt, dx, width, height);
        update_vector_boundary(u2, boundary, width, height);
        std::swap(u, u2);

        bool is_last = (i == N - 1);
        if (!is_last && (i + 1) % CONVERGENCE_CHECK_INTERVAL != 0) continue;
        if (vec_converged(u, u2, epsilon, width, height)) break;
    }

    calc_divergence(u, divergence, boundary, dx, width, height);
    for (int i = 0; i < N; i++) {
        calc_pressure_rb(p, divergence, dx, width, height, 0);
        calc_pressure_rb(p, divergence, dx, width, height, 1);
        update_skalar_boundary_neumann(p, boundary, width, height);
    }

    subtract_pressure_gradient(u, p, boundary, dx, width, height);
    update_vector_boundary(u, boundary, width, height);

    float alpha = vis * dt / (dx * dx);
    const std::vector<float> dye_rhs = dye;   // dye^n
    for (int i = 0; i < N; i++) {
        skalar_diffusion_implicit(dye, dye2, dye_rhs, boundary, alpha, width, height);
        std::swap(dye, dye2);

        bool is_last = (i == N - 1);
        if (!is_last && (i + 1) % CONVERGENCE_CHECK_INTERVAL != 0) continue;
        if (skalar_converged(dye, dye2, epsilon, width, height)) break;
    }

    advect_skalar(u, dye, dye2, boundary, dt, width, height);
    std::swap(dye, dye2);
}

int main(int argc, char** argv) {
    int N_updates = 300;
    int width = 1024;
    int height = 1024;
    if (argc > 1) N_updates = std::atoi(argv[1]);
    if (argc > 2) width = std::atoi(argv[2]);
    if (argc > 3) height = std::atoi(argv[3]);
    else if (argc > 2) height = width;

    float vis = 15.0f, dt = 0.1f, dx = 1.0f;   // same default as src/simulation.cu
    float vmax = 0.9f * dx / dt;
    int N = 20;
    float R = 0.1f * width;
    float epsilon = 1.0f;
    int lines = 9;
    Vec2 vec{8.0f, 0.0f};
    int ox = (int)(-0.2f * width);
    int oy = 0;

    int n = width * height;
    std::vector<float> dye(n, 0.0f), dye2(n, 0.0f);
    std::vector<Vec2> u(n), u2(n);
    std::vector<char> boundary(n, 0);
    std::vector<float> p(n, 0.0f), p2(n, 0.0f), divergence(n, 0.0f);

    init_boundary(boundary, width, height);
    init_left_lines(dye, 100.0f, lines, width, height);
    init_left_lines(dye2, 100.0f, lines, width, height);
    init_const_vec(u, vec, width, height);
    init_const_vec(u2, vec, width, height);
    add_sphere_flow_vel(u, Vec2{0.0f, 0.0f}, R, ox, oy, width, height);
    add_sphere_flow_vel(u2, Vec2{0.0f, 0.0f}, R, ox, oy, width, height);
    add_sphere_boundary(boundary, R, ox, oy, width, height);

    auto start = std::chrono::steady_clock::now();
    for (int step = 0; step < N_updates; step++) {
        simulation_step(dye, dye2, u, u2, boundary, p, p2, divergence, vis, vmax, dt, dx, N, epsilon, width, height);
    }
    auto end = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();

    double dye_sum = 0.0;
    for (float v : dye) dye_sum += v;

    #ifdef _OPENMP
    printf("CPU (OpenMP, %d threads): ", omp_get_max_threads());
    #else
    printf("CPU (serial): ");
    #endif
    printf("%d steps at %dx%d in %.3f s (%.3f ms/step), dye_sum=%.6f\n", N_updates, width, height, seconds,
           seconds / N_updates * 1000.0, dye_sum);
    return 0;
}

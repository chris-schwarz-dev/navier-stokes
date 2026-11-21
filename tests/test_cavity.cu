// tests/test_cavity.cu - lid-driven cavity at Re = 100 against Ghia, Ghia & Shin (1982), the standard
// reference for incompressible solvers (J. Comput. Phys. 48, 387-411, tables I and II, Re = 100 column).
//
// Setup: a closed square box, no-slip walls on all four sides, the top wall moving with speed U along x
// (StepParams::lid_u). Walls sit on the centres of the outer ring of cells, so the box side is
// L = (n-1) cells; velocities are in cells per time unit (dx = 1, as everywhere in this code). nu = U L / Re.
// Run to steady state, then compare u(x = L/2, y) and v(x, y = L/2) with the 17 + 17 tabulated points.
//
// What this does and does not show:
//   - It checks the whole step (forces, advection, diffusion, projection, boundaries) on a flow with a known
//     answer, which none of the other tests do. The solver is first-order (semi-Lagrangian advection) on a
//     collocated grid with a fixed iteration budget, so an exact match is not expected: the test reports the
//     error, how it shrinks with the grid, and how much of it is the iteration budget (N) and the time step.
//   - The reference has its own discretisation error (a 129 x 129 second-order solution), so differences
//     of a fraction of a percent of U are not meaningful.
//
// Run: make cavity (full study, ~1 min) or make test (the 33, 65 and 129 grids only).
#include "fields.cuh"
#include "kernels.cuh"

#include <vector>
#include <algorithm>
#include <cstring>

static int failures = 0;

// Ghia et al. 1982, Re = 100.  y positions (table I) and x positions (table II) are multiples of 1/128.
static const double GY[17] = {0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5000,
                              0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0000};
static const double GU[17] = {0.00000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581,
                              -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1.00000};
static const double GX[17] = {0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5000,
                              0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0000};
static const double GV[17] = {0.00000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527, 0.05454,
                              -0.24533, -0.22445, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0.00000};

// Cubic Lagrange interpolation of samples f[0..n-1] at x = i/(n-1), evaluated at s in [0,1].
static double sample(const std::vector<double>& f, double s) {
    int n = (int)f.size();
    double t = s * (n - 1);
    int i0 = std::min(std::max((int)floor(t) - 1, 0), n - 4);
    double r = 0;
    for (int a = 0; a < 4; a++) {
        double w = 1;
        for (int b = 0; b < 4; b++)
            if (b != a) w *= (t - (i0 + b)) / double(a - b);
        r += w * f[i0 + a];
    }
    return r;
}

struct Result {
    int n, N, steps;
    float dt;
    double err_u, err_v;          // max |difference| over the 17 points, in units of U
    double rms_u, rms_v;          // root-mean-square over the 17 points
    double umin, umin_y;          // minimum of u on the vertical centreline (Ghia: -0.2109 at y = 0.4531)
    double settle;                // max |du| per unit time over the last chunk (steady state check)
    double div_ratio;             // L2 divergence of the final field relative to the L2 of |grad u|
    std::vector<double> u_line, v_line;
};

static std::vector<float2> download_u(Fields& F) {
    std::vector<float2> u(size_t(F.width) * F.height);
    CUDA_CHECK(cudaMemcpy2D(u.data(), F.width * sizeof(float2), F.u, F.pitch_vector, F.width * sizeof(float2), F.height,
                            cudaMemcpyDeviceToHost));
    return u;
}

static Result run_cavity(int n, int N, float dt, double Re, int max_steps, bool verbose) {
    Fields F;
    create_fields(F, n, n, 0.25f);
    // closed box: all four sides solid (the default mask only has the top and bottom rows)
    std::vector<char> mask(size_t(n) * n, 0);
    for (int i = 0; i < n; i++) mask[i] = mask[size_t(n - 1) * n + i] = mask[size_t(i) * n] = mask[size_t(i) * n + n - 1] = 1;
    CUDA_CHECK(cudaMemcpy2D(F.boundary, F.pitch_boundary, mask.data(), n, n, n, cudaMemcpyHostToDevice));

    const double U = 1.0, L = n - 1;
    StepParams P;
    P.vis = float(U * L / Re);
    P.bouyancy = 0.0f;
    P.vmax = 0.0f;                // limiter off: it is a visual-stability aid, not part of the physics
    P.dt = dt;
    P.dx = 1.0f;
    P.N = N;
    P.epsilon = 1e-6f;            // practically no early exit of the diffusion solves
    P.lid_u = float(U);
    StepScratch S;
    create_step_scratch(S);

    Result R{};
    R.n = n; R.N = N; R.dt = dt;
    const int chunk = std::max(1, int(10.0 * L / U / dt / 5));          // 2 convective times per chunk
    std::vector<float2> prev = download_u(F);
    int step = 0;
    while (step < max_steps) {
        for (int i = 0; i < chunk; i++, step++) simulation_update_step(F, P, F.grid, F.block, S);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float2> cur = download_u(F);
        double d = 0;
        for (size_t i = 0; i < cur.size(); i++) d = std::max(d, (double)std::max(fabsf(cur[i].x - prev[i].x), fabsf(cur[i].y - prev[i].y)));
        R.settle = d / (chunk * dt) * (L / U);       // change per convective time, relative to U
        prev.swap(cur);
        if (verbose) printf("    n=%d N=%d dt=%.3f step %6d (t = %6.1f L/U): max change per L/U = %.2e\n", n, N, dt, step, step * dt * U / L, R.settle);
        if (R.settle < 3e-4) break;      // the pressure warm start jitters at ~1e-4 per L/U, far below the errors measured
    }
    R.steps = step;

    const int c = (n - 1) / 2;
    R.u_line.resize(n); R.v_line.resize(n);
    for (int i = 0; i < n; i++) {
        R.u_line[i] = prev[size_t(i) * n + c].x / U;     // along y at x = L/2
        R.v_line[i] = prev[size_t(c) * n + i].y / U;     // along x at y = L/2
    }
    double su = 0, sv = 0;
    for (int k = 0; k < 17; k++) {
        double du = sample(R.u_line, GY[k]) - GU[k], dv = sample(R.v_line, GX[k]) - GV[k];
        R.err_u = std::max(R.err_u, fabs(du)); R.err_v = std::max(R.err_v, fabs(dv));
        su += du * du; sv += dv * dv;
    }
    R.rms_u = sqrt(su / 17); R.rms_v = sqrt(sv / 17);
    R.umin = 1e9;
    for (int i = 0; i < n; i++)
        if (R.u_line[i] < R.umin) { R.umin = R.u_line[i]; R.umin_y = double(i) / (n - 1); }

    // divergence of the final field (interior cells, central differences), relative to the velocity gradient
    double d2 = 0, g2 = 0;
    for (int y = 2; y < n - 2; y++)
        for (int x = 2; x < n - 2; x++) {
            float2 l = prev[size_t(y) * n + x - 1], r = prev[size_t(y) * n + x + 1];
            float2 b = prev[size_t(y - 1) * n + x], t = prev[size_t(y + 1) * n + x];
            double dv = 0.5 * (r.x - l.x + t.y - b.y);
            double gg = 0.25 * ((r.x - l.x) * (r.x - l.x) + (t.x - b.x) * (t.x - b.x) + (r.y - l.y) * (r.y - l.y) + (t.y - b.y) * (t.y - b.y));
            d2 += dv * dv; g2 += gg;
        }
    R.div_ratio = sqrt(d2 / std::max(g2, 1e-30));

    destroy_step_scratch(S);
    destroy_fields(F);
    return R;
}

static void print_row(const Result& r) {
    printf("  n=%3d  N=%3d  dt=%.3f  steps=%6d  err_u=%.4f  err_v=%.4f  rms_u=%.4f  rms_v=%.4f  u_min=%.4f at y=%.4f  div=%.3f  settle=%.1e\n",
           r.n, r.N, r.dt, r.steps, r.err_u, r.err_v, r.rms_u, r.rms_v, r.umin, r.umin_y, r.div_ratio, r.settle);
}

static void check(bool ok, const char* name, double got, double limit, const char* rel) {
    printf("[%s] %-62s got %.4f, want %s %.4f\n", ok ? "PASS" : "FAIL", name, got, rel, limit);
    if (!ok) failures++;
}

int main(int argc, char** argv) {
    bool full = argc > 1 && !strcmp(argv[1], "--full");
    bool verbose = argc > 1 && !strcmp(argv[1], "--verbose");
    printf("lid-driven cavity, Re = 100, reference Ghia et al. 1982 (errors in units of the lid speed U)\n");
    printf("Ghia: u_min = -0.2109 at y = 0.4531\n");
    std::vector<int> grids = full ? std::vector<int>{33, 65, 129, 257} : std::vector<int>{33, 65, 129};
    // limits: about 1.5x what was measured on 2026-11-20 (README, Testing)
    const double lim_u[] = {0.07, 0.035, 0.015, 0.006}, lim_v[] = {0.09, 0.042, 0.015, 0.008};
    std::vector<Result> base;
    for (size_t g = 0; g < grids.size(); g++) {
        Result r = run_cavity(grids[g], 20, 0.5f, 100.0, 200000, verbose);
        print_row(r);
        char name[96];
        snprintf(name, sizeof name, "n=%d: max |u - Ghia| on the vertical centreline", grids[g]);
        check(r.err_u < lim_u[g], name, r.err_u, lim_u[g], "<");
        snprintf(name, sizeof name, "n=%d: max |v - Ghia| on the horizontal centreline", grids[g]);
        check(r.err_v < lim_v[g], name, r.err_v, lim_v[g], "<");
        snprintf(name, sizeof name, "n=%d: steady state reached (change per L/U)", grids[g]);
        check(r.settle < 3e-4, name, r.settle, 3e-4, "<");
        snprintf(name, sizeof name, "n=%d: residual divergence / velocity gradient", grids[g]);
        check(r.div_ratio < 0.05, name, r.div_ratio, 0.05, "<");
        base.push_back(r);
    }
    for (size_t g = 1; g < base.size(); g++) {
        char name[96];
        snprintf(name, sizeof name, "error shrinks >= 1.6x from n=%d to n=%d (max of u and v)", grids[g - 1], grids[g]);
        double e0 = std::max(base[g - 1].err_u, base[g - 1].err_v), e1 = std::max(base[g].err_u, base[g].err_v);
        check(e0 / e1 > 1.6, name, e0 / e1, 1.6, ">");
    }
    check(fabs(base[2].umin + 0.2109) < 0.02, "n=129: minimum of u on the centreline vs Ghia -0.2109", base[2].umin, -0.2109, "within 0.02 of");
    if (full) {
        printf("effect of the iteration budget N (n = 129, dt = 0.5):\n");
        for (int N : {5, 20, 100, 400}) print_row(run_cavity(129, N, 0.5f, 100.0, 200000, verbose));
        printf("effect of the time step (n = 129, N = 20):\n");
        for (float dt : {1.0f, 0.5f, 0.25f, 0.125f}) print_row(run_cavity(129, 20, dt, 100.0, 400000, verbose));
    }
    printf("%s: %d failure(s)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}

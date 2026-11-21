// tests/test_physics.cu - physics checks of the solver against exact results (run: make test).
//
// These compare the GPU code with mathematics, not with an earlier version of itself (that only proves
// "unchanged", and the CPU port in cpu/ shares the same arithmetic, so it reproduces the same bugs).
//
//  1. Backward-Euler diffusion: for (I - a L) x = x^n with the 5-point Laplacian L, the second moment of a
//     blob far from walls grows by exactly 2a per step in each direction (sum_i i^2 (L f)_i = 2 sum_i f_i,
//     and mass is conserved), whatever the iteration count once the solve has converged. The old bug
//     (iterate as the centre term) grew it by about 2a/(1+4a) per ITERATION instead.
//  2. The same through simulation_update_step for dye (zero velocity: advection is the identity).
//  3. Velocity diffusion: the same moment test on one velocity component (viscosity is what it says).
//  4. Mass conservation of dye diffusion next to an insulating (no-flux) obstacle.
//  5. Projection: a smooth field with divergence loses most of it after the pressure solve
//     (collocated grid: not machine zero, see README "Known limitations").
#include "fields.cuh"
#include "kernels.cuh"
#include "scene_registry.cuh"
#include "skalar_fields.cuh"
#include "vector_fields.cuh"
#include "boundary.cuh"

#include <vector>

static int failures = 0;

static void check(bool ok, const char* name, const char* fmt, double got, double want) {
    printf("[%s] %-58s ", ok ? "PASS" : "FAIL", name);
    printf(fmt, got, want);
    printf("\n");
    if (!ok) failures++;
}

static std::vector<float> download(const float* d, size_t pitch, int w, int h) {
    std::vector<float> v(size_t(w) * h);
    CUDA_CHECK(cudaMemcpy2D(v.data(), w * sizeof(float), d, pitch, w * sizeof(float), h, cudaMemcpyDeviceToHost));
    return v;
}

static void upload(float* d, size_t pitch, const std::vector<float>& v, int w, int h) {
    CUDA_CHECK(cudaMemcpy2D(d, pitch, v.data(), w * sizeof(float), w * sizeof(float), h, cudaMemcpyHostToDevice));
}

struct Moments { double mass, var_x, var_y; };

static Moments moments(const std::vector<float>& f, int w, int h) {
    double m = 0, mx = 0, my = 0, mxx = 0, myy = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double v = f[size_t(y) * w + x];
            m += v; mx += v * x; my += v * y; mxx += v * x * x; myy += v * y * y;
        }
    double cx = mx / m, cy = my / m;
    return {m, mxx / m - cx * cx, myy / m - cy * cy};
}

static std::vector<float> gaussian(int w, int h, double cx, double cy, double sigma, double amp) {
    std::vector<float> v(size_t(w) * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            v[size_t(y) * w + x] = float(amp * exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * sigma * sigma)));
    return v;
}

// One backward-Euler step of a scalar field with `iters` Jacobi iterations (the kernel the step uses).
static void be_step_scalar(Fields& F, float*& x, float*& x2, float alpha, int iters) {
    CUDA_CHECK(cudaMemcpy(F.rhs_s, x, F.pitch_skalar * F.height, cudaMemcpyDeviceToDevice));
    for (int i = 0; i < iters; i++) {
        skalar_diffusion_implicit<<<F.grid, F.block>>>(x, x2, F.rhs_s, F.boundary, alpha, F.pitch_skalar, F.pitch_boundary, F.width, F.height);
        std::swap(x, x2);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

static void test_scalar_diffusion(Fields& F) {
    const int w = F.width, h = F.height;
    const float alpha = 0.5f;            // the default nu = 5, dt = 0.1, dx = 1
    for (int iters : {20, 60}) {
        reset_fields_to_default(F);
        upload(F.dye, F.pitch_skalar, gaussian(w, h, w / 2.0, h / 2.0, 6.0, 100.0), w, h);
        Moments m0 = moments(download(F.dye, F.pitch_skalar, w, h), w, h);
        be_step_scalar(F, F.dye, F.dye2, alpha, iters);
        Moments m1 = moments(download(F.dye, F.pitch_skalar, w, h), w, h);
        char name[96];
        snprintf(name, sizeof name, "BE diffusion, %d iterations: variance growth = 2a", iters);
        double growth = 0.5 * ((m1.var_x - m0.var_x) + (m1.var_y - m0.var_y));
        check(fabs(growth - 2 * alpha) < 0.01 * 2 * alpha, name, "got %.5f, want %.5f", growth, 2 * alpha);
        snprintf(name, sizeof name, "BE diffusion, %d iterations: mass conserved", iters);
        check(fabs(m1.mass / m0.mass - 1) < 1e-4, name, "ratio %.7f, want %.0f", m1.mass / m0.mass, 1.0);
    }
}

static void test_step_dye_diffusion(Fields& F) {
    const int w = F.width, h = F.height;
    for (int N : {20, 60}) {
        reset_fields_to_default(F);                            // zero velocity, walls on the outer ring
        upload(F.dye, F.pitch_skalar, gaussian(w, h, w / 2.0, h / 2.0, 6.0, 100.0), w, h);
        Moments m0 = moments(download(F.dye, F.pitch_skalar, w, h), w, h);
        StepParams P{5.0f, 0.0f, 9.0f, 0.1f, 1.0f, N, 1e-7f};   // epsilon tiny: no early exit
        StepScratch S;
        create_step_scratch(S);
        simulation_update_step(F, P, F.grid, F.block, S);
        destroy_step_scratch(S);
        Moments m1 = moments(download(F.dye, F.pitch_skalar, w, h), w, h);
        double a = P.vis * P.dt / (P.dx * P.dx);
        double growth = 0.5 * ((m1.var_x - m0.var_x) + (m1.var_y - m0.var_y));
        char name[96];
        snprintf(name, sizeof name, "simulation_update_step dye, N = %d: growth = 2a", N);
        check(fabs(growth - 2 * a) < 0.01 * 2 * a, name, "got %.5f, want %.5f", growth, 2 * a);
    }
}

static void test_velocity_diffusion(Fields& F) {
    const int w = F.width, h = F.height;
    reset_fields_to_default(F);
    std::vector<float> g = gaussian(w, h, w / 2.0, h / 2.0, 6.0, 5.0);
    std::vector<float2> u(size_t(w) * h);
    for (size_t i = 0; i < u.size(); i++) u[i] = make_float2(g[i], 0.0f);
    CUDA_CHECK(cudaMemcpy2D(F.u, F.pitch_vector, u.data(), w * sizeof(float2), w * sizeof(float2), h, cudaMemcpyHostToDevice));
    std::vector<float> ux(size_t(w) * h);
    auto read_ux = [&]() {
        CUDA_CHECK(cudaMemcpy2D(u.data(), w * sizeof(float2), F.u, F.pitch_vector, w * sizeof(float2), h, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < u.size(); i++) ux[i] = u[i].x;
        return moments(ux, w, h);
    };
    Moments m0 = read_ux();
    const float vis = 5.0f, dt = 0.1f, dx = 1.0f;
    CUDA_CHECK(cudaMemcpy(F.rhs_v, F.u, F.pitch_vector * h, cudaMemcpyDeviceToDevice));
    for (int i = 0; i < 40; i++) {
        vel_diffusion_implicit<<<F.grid, F.block>>>(F.u, F.u2, F.rhs_v, F.boundary, vis, dt, dx, F.pitch_vector, F.pitch_boundary, w, h);
        std::swap(F.u, F.u2);
    }
    Moments m1 = read_ux();
    double a = vis * dt / (dx * dx);
    double growth = 0.5 * ((m1.var_x - m0.var_x) + (m1.var_y - m0.var_y));
    check(fabs(growth - 2 * a) < 0.01 * 2 * a, "velocity diffusion (u.x blob): growth = 2 nu dt", "got %.5f, want %.5f", growth, 2 * a);
}

static void test_mass_with_obstacle(Fields& F) {
    const int w = F.width, h = F.height;
    reset_fields_to_default(F);
    add_sphere_boundary<<<F.grid, F.block>>>(F.boundary, 10.0f, 12, 0, F.pitch_boundary, w, h);  // disc right of centre
    upload(F.dye, F.pitch_skalar, gaussian(w, h, w / 2.0 - 4, h / 2.0, 6.0, 100.0), w, h);
    // the disc's own cells must start empty, or the mass inside it would be counted but frozen
    std::vector<float> d = download(F.dye, F.pitch_skalar, w, h);
    std::vector<char> b(size_t(w) * h);
    CUDA_CHECK(cudaMemcpy2D(b.data(), w, F.boundary, F.pitch_boundary, w, h, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < d.size(); i++) if (b[i]) d[i] = 0.0f;
    upload(F.dye, F.pitch_skalar, d, w, h);
    double m0 = moments(d, w, h).mass;
    for (int s = 0; s < 10; s++) be_step_scalar(F, F.dye, F.dye2, 0.5f, 40);
    double m1 = moments(download(F.dye, F.pitch_skalar, w, h), w, h).mass;
    check(fabs(m1 / m0 - 1) < 1e-3, "no-flux obstacle: dye mass conserved over 10 steps", "ratio %.6f, want %.0f", m1 / m0, 1.0);
}

static double div_norm(Fields& F) {
    calc_divergence<<<F.grid, F.block>>>(F.u, F.div_field, F.boundary, 1.0f, F.pitch_skalar, F.pitch_vector, F.pitch_boundary, F.width, F.height);
    std::vector<float> d = download(F.div_field, F.pitch_skalar, F.width, F.height);
    double s = 0;
    for (int y = 2; y < F.height - 2; y++)
        for (int x = 2; x < F.width - 2; x++) s += double(d[size_t(y) * F.width + x]) * d[size_t(y) * F.width + x];
    return sqrt(s);
}

static void test_projection(Fields& F) {
    const int w = F.width, h = F.height;
    reset_fields_to_default(F);
    // smooth pure-gradient field u = grad(phi), phi = cos(2 pi x / W) cos(2 pi y / H): all divergence, and no
    // flow through the walls (a field that pushes flow through a wall cannot be made divergence-free).
    std::vector<float2> u(size_t(w) * h);
    const double kx = 2 * M_PI / w, ky = 2 * M_PI / h, A = 10.0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            u[size_t(y) * w + x] = make_float2(float(-A * kx * sin(kx * x) * cos(ky * y)), float(-A * ky * cos(kx * x) * sin(ky * y)));
    CUDA_CHECK(cudaMemcpy2D(F.u, F.pitch_vector, u.data(), w * sizeof(float2), w * sizeof(float2), h, cudaMemcpyHostToDevice));
    double d0 = div_norm(F);
    for (int i = 0; i < 2000; i++) {
        calc_pressure_rb<<<F.grid, F.block>>>(F.pressure, F.div_field, 1.0f, F.pitch_skalar, w, h, 0);
        calc_pressure_rb<<<F.grid, F.block>>>(F.pressure, F.div_field, 1.0f, F.pitch_skalar, w, h, 1);
        update_skalar_boundary_Neumann<<<F.grid, F.block>>>(F.pressure, F.boundary, F.pitch_skalar, F.pitch_boundary, w, h);
    }
    subtract_pressure_gradient<<<F.grid, F.block>>>(F.u, F.pressure, F.boundary, 1.0f, F.pitch_skalar, F.pitch_vector, F.pitch_boundary, w, h);
    double d1 = div_norm(F);
    check(d1 < 0.1 * d0, "projection (converged solve): divergence norm reduced > 10x", "ratio %.4f, want < %.1f", d1 / d0, 0.1);
}

int main() {
    Fields F;
    create_fields(F, 128, 128, 0.25f);
    test_scalar_diffusion(F);
    test_step_dye_diffusion(F);
    test_velocity_diffusion(F);
    test_mass_with_obstacle(F);
    test_projection(F);
    CUDA_CHECK(cudaDeviceSynchronize());
    destroy_fields(F);
    printf("%s: %d failure(s)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}

// Wind-tunnel scenes: a wide channel with a forced inflow on the left, an
// open (zero-gradient) outflow on the right, smoke streaks injected at the
// inlet, and optional vorticity confinement to keep small eddies alive.
//
// Why these pieces exist:
// - The older tube-flow scenes only keep their inflow because the
//   semi-Lagrangian trace-back clamps to the left column. That works, but
//   the inlet slowly loses momentum. wind_tunnel_edges() re-imposes the
//   inlet velocity and the smoke every step instead.
// - A perfectly symmetric setup can keep a symmetric wake for a very long
//   time. The inlet carries a small transverse wobble (TunnelParams::
//   perturbation) so vortex shedding starts on its own.
// - First-order semi-Lagrangian advection damps small vortices much more
//   than the physical viscosity does. Vorticity confinement (Fedkiw, Stam
//   and Jensen 2001) adds a force that pushes velocity back around existing
//   vortex cores; eps = 0 switches it off.
//
// Coordinates: row 0 is the TOP of the window (see renderer.cu), so "up" on
// screen is -y.

struct TunnelParams {
    float aoa_deg = 8.0f;          // airfoil angle of attack, nose up
    float vort_eps = 0.25f;        // vorticity confinement strength, 0 = off
    float perturbation = 0.02f;    // inlet transverse wobble, fraction of U
    int streaks = 16;              // smoke streaks across the inlet
};

TunnelParams g_tunnel;

const int TUNNEL_WIDTH = 1536;
const int TUNNEL_HEIGHT = 512;

bool is_tunnel_scene(int scene_id) {
    return scene_id == 8 || scene_id == 9 || scene_id == 10;
}

// Inlet (x = 0, 1): velocity (U, wobble) and smoke streaks.
// Outlet (x = width-1): copy of the column next to it (zero gradient), so
// the wake leaves the domain instead of reflecting.
__global__ void wind_tunnel_edges(float2* u, float* dye, float U, float wobble, float phase, int streaks,
                                  size_t pitch_vector, size_t pitch_skalar, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (y < 1 || y >= height - 1) return;
    size_t pv = pitch_vector / sizeof(float2);
    size_t ps = pitch_skalar / sizeof(float);

    if (x <= 1) {
        float v = wobble * U * sinf(phase + 6.2831853f * 3.0f * y / height);
        u[y * pv + x] = make_float2(U, v);
        int period = max(height / max(streaks, 1), 4);
        dye[y * ps + x] = ((y % period) < period / 4) ? 100.0f : 0.0f;
    } else if (x == width - 1) {
        u[y * pv + x] = u[y * pv + x - 1];
        dye[y * ps + x] = dye[y * ps + x - 1];
    }
}

// w = dv/dx - du/dy (central differences), 0 on the outermost ring.
__global__ void compute_vorticity(const float2* u, float* w, size_t pitch_vector, size_t pitch_skalar,
                                  int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= width || y >= height) return;
    size_t pv = pitch_vector / sizeof(float2);
    size_t ps = pitch_skalar / sizeof(float);
    if (x < 1 || y < 1 || x >= width - 1 || y >= height - 1) {
        w[y * ps + x] = 0.0f;
        return;
    }
    float dvdx = 0.5f * (u[y * pv + x + 1].y - u[y * pv + x - 1].y);
    float dudy = 0.5f * (u[(y + 1) * pv + x].x - u[(y - 1) * pv + x].x);
    w[y * ps + x] = dvdx - dudy;
}

// f = eps * (N x w z_hat) with N = grad|w| / |grad|w||, i.e. a force that
// points around each vortex core in the direction it already spins.
__global__ void apply_vorticity_confinement(float2* u, const float* w, const char* boundary, float eps, float dt,
                                            size_t pitch_vector, size_t pitch_skalar, size_t pitch_boundary,
                                            int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < 2 || y < 2 || x >= width - 2 || y >= height - 2) return;
    const char* b = boundary + y * pitch_boundary;
    if (b[x] || b[x - 1] || b[x + 1] || b[x - pitch_boundary] || b[x + pitch_boundary]) return;

    size_t pv = pitch_vector / sizeof(float2);
    size_t ps = pitch_skalar / sizeof(float);
    float gx = 0.5f * (fabsf(w[y * ps + x + 1]) - fabsf(w[y * ps + x - 1]));
    float gy = 0.5f * (fabsf(w[(y + 1) * ps + x]) - fabsf(w[(y - 1) * ps + x]));
    float len = sqrtf(gx * gx + gy * gy) + 1e-5f;
    float om = w[y * ps + x];
    float2 vel = u[y * pv + x];
    vel.x += dt * eps * (gy / len) * om;
    vel.y -= dt * eps * (gx / len) * om;
    u[y * pv + x] = vel;
}

// NACA 4-digit airfoil (m = max camber, p = its chord position, t = max
// thickness, all as fractions of the chord), leading edge at (x_le, y_le),
// rotated nose-up by alpha. Cells inside the profile become solid.
__global__ void add_naca4_boundary(char* boundary, float m, float p, float t, float chord, float x_le, float y_le,
                                   float alpha_rad, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= width || y >= height) return;

    float dx = x - x_le;
    float dy = y - y_le;
    float ca = cosf(alpha_rad), sa = sinf(alpha_rad);
    float s = dx * ca + dy * sa;          // distance along the chord
    float n_up = dx * sa - dy * ca;       // distance from the chord line, positive = up on screen
    if (s < 0.0f || s > chord) return;

    float xc = s / chord;
    float yt = 5.0f * t * (0.2969f * sqrtf(xc) - 0.1260f * xc - 0.3516f * xc * xc
                           + 0.2843f * xc * xc * xc - 0.1015f * xc * xc * xc * xc);
    float yc = 0.0f;
    if (m > 0.0f) {
        yc = (xc < p) ? m / (p * p) * (2.0f * p * xc - xc * xc)
                      : m / ((1.0f - p) * (1.0f - p)) * ((1.0f - 2.0f * p) + 2.0f * p * xc - xc * xc);
    }
    if (fabsf(n_up / chord - yc) <= yt) {
        boundary[y * pitch_boundary + x] = 1;
    }
}

// Disc obstacle centred at (cx, cy); unlike add_sphere_boundary this takes
// absolute coordinates, which is easier for several obstacles.
__global__ void add_disc_boundary(char* boundary, float cx, float cy, float r, size_t pitch_boundary,
                                  int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= width || y >= height) return;
    if ((x - cx) * (x - cx) + (y - cy) * (y - cy) < r * r) {
        boundary[y * pitch_boundary + x] = 1;
    }
}

// Axis-aligned square obstacle, centre (cx, cy), half side h.
__global__ void add_square_boundary(char* boundary, float cx, float cy, float h, size_t pitch_boundary,
                                    int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= width || y >= height) return;
    if (fabsf(x - cx) <= h && fabsf(y - cy) <= h) {
        boundary[y * pitch_boundary + x] = 1;
    }
}

// Called once per step before simulation_update_step, for tunnel scenes only.
// w_scratch may be any scalar buffer that simulation_update_step overwrites
// before reading (div_field is: calc_divergence writes it first).
void wind_tunnel_pre_step(float2* u, float* dye, float* w_scratch, const char* boundary, float U, float dt, int step,
                          size_t pitch_vector, size_t pitch_skalar, size_t pitch_boundary,
                          int width, int height, dim3 grid, dim3 block) {
    float phase = 0.05f * step;
    wind_tunnel_edges<<<grid, block>>>(u, dye, U, g_tunnel.perturbation, phase, g_tunnel.streaks,
                                       pitch_vector, pitch_skalar, width, height);
    if (g_tunnel.vort_eps > 0.0f) {
        compute_vorticity<<<grid, block>>>(u, w_scratch, pitch_vector, pitch_skalar, width, height);
        apply_vorticity_confinement<<<grid, block>>>(u, w_scratch, boundary, g_tunnel.vort_eps, dt,
                                                     pitch_vector, pitch_skalar, pitch_boundary, width, height);
    }
}

// Scene setup. Velocity starts as the uniform inflow everywhere (with the
// obstacle cells zeroed by the solver's own boundary handling).
void init_tunnel_scene(int scene_id, float2* u, float2* u2, char* boundary, float U,
                       size_t pitch_vector, size_t pitch_boundary, int width, int height, dim3 grid, dim3 block) {
    init_const_vector_field<<<grid, block>>>(u, make_float2(U, 0.0f), pitch_vector, width, height);
    init_const_vector_field<<<grid, block>>>(u2, make_float2(U, 0.0f), pitch_vector, width, height);
    float H = (float)height;

    if (scene_id == 8) {
        // One cylinder, 1/8 of the channel height, slightly off-centre.
        add_disc_boundary<<<grid, block>>>(boundary, 0.15f * width, 0.5f * H + 2.0f, 0.0625f * H,
                                           pitch_boundary, width, height);
    } else if (scene_id == 9) {
        // Staggered obstacles: wakes interact and mix.
        add_disc_boundary<<<grid, block>>>(boundary, 0.12f * width, 0.30f * H, 0.05f * H, pitch_boundary, width, height);
        add_disc_boundary<<<grid, block>>>(boundary, 0.12f * width, 0.72f * H, 0.05f * H, pitch_boundary, width, height);
        add_square_boundary<<<grid, block>>>(boundary, 0.25f * width, 0.52f * H, 0.045f * H, pitch_boundary, width, height);
        add_disc_boundary<<<grid, block>>>(boundary, 0.38f * width, 0.25f * H, 0.035f * H, pitch_boundary, width, height);
        add_disc_boundary<<<grid, block>>>(boundary, 0.40f * width, 0.68f * H, 0.04f * H, pitch_boundary, width, height);
    } else if (scene_id == 10) {
        // NACA 2412 (2% camber at 40% chord, 12% thick), chord 1/4 of the tunnel length.
        float chord = 0.25f * width;
        float alpha = g_tunnel.aoa_deg * 3.14159265f / 180.0f;
        add_naca4_boundary<<<grid, block>>>(boundary, 0.02f, 0.4f, 0.12f, chord, 0.18f * width,
                                            0.5f * H, alpha, pitch_boundary, width, height);
    }
}

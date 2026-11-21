// wind_tunnel.cuh - wide-channel scenes 8-10: inlet/outlet, vorticity confinement, obstacles.
#pragma once
#include "common.cuh"

struct TunnelParams {
    float aoa_deg = 8.0f;          // airfoil angle of attack, nose up
    float vort_eps = 0.25f;        // vorticity confinement strength, 0 = off
    float perturbation = 0.02f;    // inlet transverse wobble, fraction of U
    int streaks = 16;              // smoke streaks across the inlet
};

extern TunnelParams g_tunnel;

const int TUNNEL_WIDTH = 1536;
const int TUNNEL_HEIGHT = 512;

bool is_tunnel_scene(int scene_id);
__global__ void wind_tunnel_edges(float2* u, float* dye, float U, float wobble, float phase, int streaks, size_t pitch_vector, size_t pitch_skalar, int width, int height);
__global__ void compute_vorticity(const float2* u, float* w, size_t pitch_vector, size_t pitch_skalar, int width, int height);
__global__ void apply_vorticity_confinement(float2* u, const float* w, const char* boundary, float eps, float dt, size_t pitch_vector, size_t pitch_skalar, size_t pitch_boundary, int width, int height);
__global__ void add_naca4_boundary(char* boundary, float m, float p, float t, float chord, float x_le, float y_le, float alpha_rad, size_t pitch_boundary, int width, int height);
__global__ void add_disc_boundary(char* boundary, float cx, float cy, float r, size_t pitch_boundary, int width, int height);
__global__ void add_square_boundary(char* boundary, float cx, float cy, float h, size_t pitch_boundary, int width, int height);
void wind_tunnel_pre_step(float2* u, float* dye, float* w_scratch, const char* boundary, float U, float dt, int step, size_t pitch_vector, size_t pitch_skalar, size_t pitch_boundary, int width, int height, dim3 grid, dim3 block);
void init_tunnel_scene(int scene_id, float2* u, float2* u2, char* boundary, float U, size_t pitch_vector, size_t pitch_boundary, int width, int height, dim3 grid, dim3 block);

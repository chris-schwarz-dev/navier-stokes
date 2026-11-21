// kernels.cuh - The solver: advection, forces, diffusion, projection, and simulation_update_step().
#pragma once
#include "common.cuh"
#include "fields.cuh"

// Largest block the tiled kernels support: their shared tile is (MAX_TILE+2)^2 (block + 1-cell halo).
const int MAX_TILE = 32;

// Physical and solver parameters of one step.
struct StepParams {
    float vis;        // kinematic viscosity (grid units)
    float bouyancy;   // buoyancy coefficient (temperature scenes)
    float vmax;       // velocity limiter, per component; <= 0 switches it off (see limit_velocity)
    float dt;
    float dx;
    int N;            // iterations per implicit diffusion solve and red-black pressure sweeps
    float epsilon;    // early exit of the diffusion solves: max |change| per iteration
    float lid_u = 0.0f;   // x-velocity of the solid cells in the top row (moving lid); 0 for every scene
};

// Small device buffers the step reuses (allocated once, not per step).
struct StepScratch {
    float* T_avg = nullptr;
    int* d_dif = nullptr;
    int* h_dif = nullptr;
};
void create_step_scratch(StepScratch& s);
void destroy_step_scratch(StepScratch& s);

// One time step: forces, velocity limiter, advection, implicit diffusion, pressure projection, then dye and
// temperature. Swaps the ping-pong buffers inside F, so F always points at the current fields afterwards.
void simulation_update_step(Fields& F, const StepParams& P, dim3 grid, dim3 block, StepScratch& S);

cudaTextureObject_t create_skalar_texture(float* data, size_t pitch, int width, int height);
cudaTextureObject_t create_vector_texture(float2* data, size_t pitch, int width, int height);
__global__ void advect_skalar(float2* u, float* dye_old, cudaTextureObject_t dye_old_tex, float* dye_new, char* boundary, float dt, float dx, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height);
__global__ void advect_velocity(float2* u_old, cudaTextureObject_t u_old_tex, float2* u_new, char* boundary, float dt, float dx, size_t pitch_vector, size_t pitch_boundary, int width, int height);
__global__ void subtract_pressure_gradient(float2* u, const float* __restrict__ p, char* boundary, float dx, size_t pitch_scalar, size_t pitch_vector, size_t pitch_boundary, int width, int height);
__global__ void calc_divergence(float2* u, float* result, char* boundary, float dx, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height);
__global__ void compute_sum(float* dye, float* d_sum, size_t pitch, int width, int height);
__global__ void simple_bouyancy(float* temp, float2* force, float dt, float sig, float* t_avg, size_t pitch_skalar, size_t pitch_vector, int width, int height);
__global__ void differences(float* d_data_old,float* d_data_new, int* result, float epsilon, size_t pitch, int width, int height);
__global__ void vec_differences(float2* d_data_old,float2* d_data_new, int* result, float epsilon, size_t pitch, int width, int height);
__global__ void add_force(float2* u, float2* force, char* boundary, float dt, size_t pitch_vector, size_t pitch_boundary, int width, int height);
__global__ void apply_buoyancy_force(float2* u, float* temp, char* boundary, float dt, float sig, float alpha, float* t_avg, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height);
__global__ void skalar_diffusion_implicit( float* dye_old, float* dye_new, const float* rhs, const char* boundary, float alpha, size_t pitch, size_t pitch_boundary,int width, int height );
__global__ void vel_diffusion_implicit(float2* u_old, float2* u_new, const float2* rhs, const char* boundary, float vis,float dt,float dx,size_t pitch_vec, size_t pitch_boundary, int width,int height);
__global__ void calc_pressure_rb(float* p, const float* divergence, float dx, size_t pitch_skalar, int width, int height, int color);
__global__ void limit_velocity(float2* u, const char* boundary, float vmax, size_t pitch_vector, size_t pitch_boundary, int width, int height);

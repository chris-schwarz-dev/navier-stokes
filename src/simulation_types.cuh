// simulation_types.cuh - Scene set-up helpers (one init_*_sim per scene).
#pragma once
#include "common.cuh"

void init_sphere_force_sim(float* dye1, float* dye2, float2* force, float val, float R, size_t pitch_skalar, size_t pitch_vector, int width, int height, dim3 grid, dim3 block);
void init_large_sphere_force_sim(float* dye1, float* dye2, float2* force, float val, float R, size_t pitch_skalar, size_t pitch_vector, int width, int height, dim3 grid, dim3 block);
void init_sphere_in_tube_flow_sim(float* dye1, float* dye2, float2* u, float2* u2, float2 vec, float R, size_t pitch_skalar, size_t pitch_vector, int width, int height, dim3 grid, dim3 block);
void init_lines_in_tube_flow_sim(float* dye1, float* dye2, int lines, float2* u, float2* u2, float2 vec, size_t pitch_skalar, size_t pitch_vector, int width, int height, dim3 grid, dim3 block);
void init_lines_around_sphere_in_tube_flow_sim(float* dye1, float* dye2, int lines, float2* u, float2* u2, float2 vec, char* boundary, float R, int ox, int oy, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height, dim3 grid, dim3 block);
void init_tum_logo_diffusion_sim(float* dye1, float* dye2, float* logo, float scale, size_t pitch_skalar, size_t pitch_vector, size_t pitch_logo, int width, int height, dim3 grid, dim3 block);
void init_tum_logo_force_sim(float* dye1, float* dye2, float2* force, float val, float R, float* logo, float scale, size_t pitch_skalar, size_t pitch_vector, size_t pitch_logo, int width, int height, dim3 grid, dim3 block);
void init_tum_logo_object_sim(float* dye1, float* dye2, int lines, float2* u, float2* u2, float2 vec, char* boundary, float* logo, float scale, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, size_t pitch_logo, int width, int height, dim3 grid, dim3 block);
void init_tum_logo_heat_source(float* dye1, float* dye2, float2* u, float2* u2, float2 vec, char* boundary, float* logo, float scale, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, size_t pitch_logo, int width, int height, dim3 grid, dim3 block);
void init_heat_souce_top_bot_sphere_dye(float* dye1, float* dye2, float* temp, float R, size_t pitch_skalar, int width, int height, dim3 grid, dim3 block);

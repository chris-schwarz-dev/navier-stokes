// vector_fields.cuh - Vector-field initialisers and the velocity boundary update.
#pragma once
#include "common.cuh"

__global__ void init_vector_field(float2* data, size_t pitch, int width, int height);
__global__ void init_empty_vector_field(float2* data, size_t pitch, int width, int height);
__global__ void init_tube_vector_field(float2* data, float val, size_t pitch, int width, int height);
__global__ void init_tube_vector_field_object(float2* data, char* boundary, float val, size_t pitch_vector, size_t pitch_boundary, int width, int height);
__global__ void init_center_upwards_force_vector_field(float2* data, float value, float R, size_t pitch, int width, int height);
__global__ void init_random_vector_field(float2* field, size_t pitch, int width, int height, unsigned int seed);
__global__ void add_tube_flow(float2* data, float val, size_t pitch, int width, int height);
__global__ void add_sphere_flow_vel(float2* data, float2 vec, float R, int dx, int dy, size_t pitch, int width, int height);
__global__ void add_engpass_boundary_flow(float2* data, float2 vec, int Lx, int Ly, size_t pitch, int width, int height);
__global__ void init_const_vector_field(float2* data, float2 vec, size_t pitch, int width, int height);
__global__ void update_object_vec_boundary(float2* data, char* boundary, size_t pitch_vector, size_t pitch_boundary, int width, int height);
// Solid cells get velocity 0 (no-slip wall at the cell centre). Exception: solid cells of the top row
// (y == height-1) get (lid_u, 0), a wall moving along x, for the lid-driven cavity test. 0 = ordinary wall.
__global__ void update_vector_boundary(float2* data, char* boundary, size_t pitch_vector, size_t pitch_boundary,int width, int height, float lid_u = 0.0f);
__global__ void init_source_vector_field(float2* data, int width, int height);
__global__ void add_tum_logo_flow(float2* data, float2 vec, float* logo, float scale, size_t pitch_vector, size_t pitch_boundary, size_t pitch_logo, int width, int height);
void plot_vector_field(float2* d_data, size_t pitch, int width, int height);

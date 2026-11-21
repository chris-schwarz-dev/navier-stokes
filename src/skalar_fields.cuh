// skalar_fields.cuh - Scalar-field initialisers and the Neumann boundary update.
#pragma once
#include "common.cuh"

__global__ void init_skalar_field(float* data, size_t pitch, int width, int height);
__global__ void init_linear_skalar_field(float* data, size_t pitch, int width, int height);
__global__ void init_const_skalar_field(float* data, float value, size_t pitch, int width, int height);
__global__ void add_top_bot_field(float* data, float top, float bot, size_t pitch, int width, int height);
__global__ void init_left_lines_skalar_field(float* data, float value, int lines, size_t pitch, int width, int height);
__global__ void init_circle_skalar_field(float* data, float value, float R, size_t pitch, int width, int height);
__global__ void add_circle_skalar_field(float* data, float value, float R, size_t pitch, int width, int height);
__global__ void init_spherical_skalar_field(float* data, size_t pitch, int width, int height);
void init_tum_logo_skalar_field(float* data, size_t pitch, int width, int height);
void get_logo(float* data, size_t pitch, int lw, int lh);
__global__ void init_tum_logo_field(float* data, float* logo, float scale, size_t pitch, size_t pitch_logo, int width, int height);
__global__ void update_skalar_boundary_Neumann(float* data, char* boundary, size_t pitch, size_t pitch_boundary, int width, int height);

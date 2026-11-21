// boundary.cuh - Solid-cell mask: walls, sphere, logo, heat-source ring.
#pragma once
#include "common.cuh"

__global__ void add_boundary_adjacent_heat(float* data, const char* boundary, float value, size_t pitch, size_t pitch_boundary, int width, int height);
__global__ void init_boundary(char* data, size_t pitch, int width, int height);
__global__ void add_sphere_boundary(char* data, float R, int ox, int oy, size_t pitch, int width, int height);
__global__ void add_tum_logo_boundary(char* data, float* logo, float scale, size_t pitch_boundary, size_t pitch_logo, int width, int height);
__global__ void init_tum_logo_boundary(char* data, float* logo, float scale, size_t pitch, size_t pitch_logo, int width, int height);
void write_to_file_boundary(const char* u, int iter, int width, int height);

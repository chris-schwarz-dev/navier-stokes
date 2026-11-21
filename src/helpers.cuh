// helpers.cuh - File output and the block-size benchmark.
#pragma once
#include "common.cuh"
#include "fields.cuh"
#include "kernels.cuh"

void write_to_file(const float* u, int iter, float dt, int width, int height);
void write_boundary_to_file(const char* u, float dt, int width, int height);
void write_vector_to_file(const float2* u, int iter, float dt, int width, int height);
void write_vector_x_to_file(const float2* u, int iter, float dt, int width, int height);
void write_vector_y_to_file(const float2* u, int iter, float dt, int width, int height);
void save_gpu_pitched_array_to_file(const float* d_data, int iter, int grid, float dt, size_t pitch, int width, int height);
void save_gpu_pitched_array_to_file_2(const float* d_data, int iter, int grid, float dt, size_t pitch, int width, int height);

// Block-size benchmark, see helpers.cu.
void Benchamark(int N_updates, int* grid_sizes, int num, Fields& F, const StepParams& P,
                int scene, int lines, float R, float2 vec, int warmup = 50, int repeats = 3);

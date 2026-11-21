// fields.cu - allocation, reset and resize of the simulation's GPU buffers (struct Fields, fields.cuh).
#include "fields.cuh"
#include "skalar_fields.cuh"
#include "vector_fields.cuh"
#include "boundary.cuh"

// 16x16, not the hardware-max 32x32: PERFORMANCE_IDEAS.md item 10 measured 16x16 as consistently faster
// for this project's final kernels at the default 1024x1024 grid.
void create_fields(Fields& c, int width, int height, float scale) {
    const int lw = 840, lh = 490;
    cudaMallocPitch(&c.logo, &c.pitch_logo, lw * sizeof(float), lh);
    get_logo(c.logo, c.pitch_logo, lw, lh);
    c.scale = scale;
    c.width = width;
    c.height = height;
    c.block = dim3(16, 16);
    c.grid = dim3((width + c.block.x - 1) / c.block.x, (height + c.block.y - 1) / c.block.y);
    allocate_all_fields(c);
    reset_fields_to_default(c);
}

void destroy_fields(Fields& c) {
    free_all_fields(c);
    cudaFree(c.logo);
    c.logo = nullptr;
}

// Clears every field back to its starting state (zero dye, zero
// velocity, plain outer-wall boundary) so a scene switch or reset does
// not mix in whatever the previous scene left behind.
void reset_fields_to_default(Fields& c) {
    init_const_skalar_field<<<c.grid, c.block>>>(c.dye, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.dye2, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.pressure, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.rhs_s, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.div_field, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.temp_field, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.temp_field2, 0, c.pitch_skalar, c.width, c.height);

    init_empty_vector_field<<<c.grid, c.block>>>(c.u, c.pitch_vector, c.width, c.height);
    init_empty_vector_field<<<c.grid, c.block>>>(c.u2, c.pitch_vector, c.width, c.height);
    init_empty_vector_field<<<c.grid, c.block>>>(c.f_field, c.pitch_vector, c.width, c.height);
    init_empty_vector_field<<<c.grid, c.block>>>(c.rhs_v, c.pitch_vector, c.width, c.height);

    init_boundary<<<c.grid, c.block>>>(c.boundary, c.pitch_boundary, c.width, c.height);
    cudaMemset(c.heat_source_boundary, 0, c.pitch_boundary * c.height);
    c.heat_source_value = 0.0f;
}


void free_all_fields(Fields& c) {
    cudaFree(c.dye);
    cudaFree(c.dye2);
    cudaFree(c.pressure);
    cudaFree(c.rhs_s);
    cudaFree(c.div_field);
    cudaFree(c.temp_field);
    cudaFree(c.temp_field2);
    cudaFree(c.heat_source_boundary);
    cudaFree(c.boundary);
    cudaFree(c.u);
    cudaFree(c.u2);
    cudaFree(c.f_field);
    cudaFree(c.rhs_v);
}


// Allocates every field at whatever c.width/c.height currently are.
// Used by create_fields() at startup and by resize_simulation().
void allocate_all_fields(Fields& c) {
    cudaMallocPitch(&c.dye, &c.pitch_skalar, c.width * sizeof(float), c.height);
    cudaMalloc(&c.dye2, c.pitch_skalar * c.height);
    cudaMalloc(&c.pressure, c.pitch_skalar * c.height);
    cudaMalloc(&c.rhs_s, c.pitch_skalar * c.height);
    cudaMalloc(&c.div_field, c.pitch_skalar * c.height);
    cudaMalloc(&c.temp_field, c.pitch_skalar * c.height);
    cudaMalloc(&c.temp_field2, c.pitch_skalar * c.height);

    cudaMallocPitch(&c.boundary, &c.pitch_boundary, c.width * sizeof(char), c.height);
    cudaMalloc(&c.heat_source_boundary, c.pitch_boundary * c.height);

    cudaMallocPitch((void**)&c.u, &c.pitch_vector, c.width * sizeof(float2), c.height);
    cudaMallocPitch((void**)&c.u2, &c.pitch_vector, c.width * sizeof(float2), c.height);
    cudaMallocPitch((void**)&c.f_field, &c.pitch_vector, c.width * sizeof(float2), c.height);
    cudaMallocPitch((void**)&c.rhs_v, &c.pitch_vector, c.width * sizeof(float2), c.height);
    CUDA_CHECK(cudaGetLastError());
}


// Frees every field, reallocates all of them at new_width/new_height,
// and updates width/height/grid/block. Does not load a scene: the
// caller should call load_scene() again afterward, since every buffer
// comes back uninitialized. logo is untouched, it does not depend on
// the simulation's own resolution.
void resize_simulation(Fields& c, int new_width, int new_height) {
    free_all_fields(c);

    c.width = new_width;
    c.height = new_height;
    c.block = dim3(16, 16);  // same default as create_fields(), see its comment
    c.grid = dim3((new_width + c.block.x - 1) / c.block.x, (new_height + c.block.y - 1) / c.block.y);

    allocate_all_fields(c);
}

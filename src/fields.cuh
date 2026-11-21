// fields.cuh - every GPU buffer of the simulation, with its pitches and launch shape, in one struct.
//
// Before this file existed, fields.cu was a code fragment #included into the middle of main(), so the
// buffers were main()'s local variables and every function that needed them took ~20 parameters.
// The scene loaders and the resize path work on a Fields& now (scene_registry.cuh keeps the old name
// SceneContext as an alias).
#pragma once
#include "common.cuh"

struct Fields {
    float* dye = nullptr;            // dye (passive scalar) and its ping-pong buffer
    float* dye2 = nullptr;
    float2* u = nullptr;             // velocity and its ping-pong buffer
    float2* u2 = nullptr;
    float2* f_field = nullptr;       // constant external force (scene 2)
    float* pressure = nullptr;       // pressure (solved in place by red-black Gauss-Seidel, warm-started)
    float* rhs_s = nullptr;          // fixed right-hand side of the implicit diffusion solve (scalars)
    float2* rhs_v = nullptr;         // fixed right-hand side of the implicit diffusion solve (velocity)
    float* div_field = nullptr;      // divergence; also the vorticity scratch of the wind-tunnel scenes
    float* temp_field = nullptr;     // temperature and its ping-pong buffer
    float* temp_field2 = nullptr;
    char* heat_source_boundary = nullptr;  // ring of fluid cells pinned to heat_source_value (scene 7)
    float heat_source_value = 0.0f;
    char* boundary = nullptr;        // solid mask: nonzero = solid cell
    float* logo = nullptr;           // TUM logo bitmap (840 x 490), independent of the grid size
    float scale = 0.25f;
    size_t pitch_skalar = 0, pitch_vector = 0, pitch_boundary = 0, pitch_logo = 0;
    int width = 0, height = 0;
    dim3 grid, block;
};

// Allocates and zero-initialises every buffer at width x height (16x16 blocks) and loads the logo.
void create_fields(Fields& c, int width, int height, float scale);
// Frees every buffer, the logo included.
void destroy_fields(Fields& c);

void reset_fields_to_default(Fields& c);
void free_all_fields(Fields& c);
void allocate_all_fields(Fields& c);
void resize_simulation(Fields& c, int new_width, int new_height);

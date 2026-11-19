// Runtime scene switching for the live viewer.
//
// The scenes themselves are the init_*_sim functions in
// simulation_types.cu. This file only adds a small layer on top so the
// live viewer can pick one at runtime (number keys) instead of picking
// one scene at compile time in main(). None of the physics in
// kernels.cu is touched by this file.

// Most members are references, not values: resize_simulation() below
// needs to reassign the caller's actual pointer/pitch/dimension
// variables (a full reallocation at a new grid size), not just write
// through to whatever buffer they happened to point at when this
// struct was built. logo, scale, and pitch_logo never change size, so
// those stay plain values.
struct SceneContext {
    float*& dye;
    float*& dye2;
    float2*& u;
    float2*& u2;
    float2*& f_field;
    float2*& buoyancy_field;
    float2*& gradient_field;
    float*& pressure;
    float*& pressure2;
    float*& div_field;
    float*& temp_field;
    float*& temp_field2;
    char*& heat_source_boundary;
    float& heat_source_value;
    char*& boundary;
    float* logo;
    float scale;
    size_t& pitch_skalar;
    size_t& pitch_vector;
    size_t& pitch_boundary;
    size_t pitch_logo;
    int& width;
    int& height;
    dim3& grid;
    dim3& block;
};

const int SCENE_COUNT = 10;

const char* scene_name(int scene_id) {
    switch (scene_id) {
        case 1: return "lines around sphere in tube flow";
        case 2: return "sphere with upward force";
        case 3: return "sphere in tube flow";
        case 4: return "parallel lines in tube flow";
        case 5: return "TUM logo diffusion";
        case 6: return "TUM logo as obstacle in tube flow";
        case 7: return "TUM logo as heat source";
        case 8: return "wind tunnel: cylinder wake";
        case 9: return "wind tunnel: obstacle field";
        case 10: return "wind tunnel: NACA 2412 airfoil";
        default: return "unknown";
    }
}

// Clears every field back to its starting state (zero dye, zero
// velocity, plain outer-wall boundary) so a scene switch or reset does
// not mix in whatever the previous scene left behind.
void reset_fields_to_default(SceneContext& c) {
    init_const_skalar_field<<<c.grid, c.block>>>(c.dye, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.dye2, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.pressure, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.pressure2, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.div_field, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.temp_field, 0, c.pitch_skalar, c.width, c.height);
    init_const_skalar_field<<<c.grid, c.block>>>(c.temp_field2, 0, c.pitch_skalar, c.width, c.height);

    init_empty_vector_field<<<c.grid, c.block>>>(c.u, c.pitch_vector, c.width, c.height);
    init_empty_vector_field<<<c.grid, c.block>>>(c.u2, c.pitch_vector, c.width, c.height);
    init_empty_vector_field<<<c.grid, c.block>>>(c.f_field, c.pitch_vector, c.width, c.height);
    init_empty_vector_field<<<c.grid, c.block>>>(c.buoyancy_field, c.pitch_vector, c.width, c.height);
    init_empty_vector_field<<<c.grid, c.block>>>(c.gradient_field, c.pitch_vector, c.width, c.height);

    init_boundary<<<c.grid, c.block>>>(c.boundary, c.pitch_boundary, c.width, c.height);
    cudaMemset(c.heat_source_boundary, 0, c.pitch_boundary * c.height);
    c.heat_source_value = 0.0f;
}

void load_tum_logo_heat_source_scene(SceneContext& c);

// Resets all fields, then sets up the requested scene. lines, R, ox, oy
// and vec are the same scene parameters main() already defines; they
// are passed straight through to whichever init_*_sim function the
// scene needs.
void load_scene(SceneContext& c, int scene_id, int lines, float R, float2 vec) {
    reset_fields_to_default(c);

    int ox = -0.2 * c.width;
    int oy = 0;

    switch (scene_id) {
        case 1:
            init_lines_around_sphere_in_tube_flow_sim(c.dye, c.dye2, lines, c.u, c.u2, vec, c.boundary, R, ox, oy,
                                                        c.pitch_skalar, c.pitch_vector, c.pitch_boundary,
                                                        c.width, c.height, c.grid, c.block);
            break;
        case 2:
            init_sphere_force_sim(c.dye, c.dye2, c.f_field, 100.0f, R,
                                   c.pitch_skalar, c.pitch_vector, c.width, c.height, c.grid, c.block);
            break;
        case 3:
            init_sphere_in_tube_flow_sim(c.dye, c.dye2, c.u, c.u2, vec, R,
                                          c.pitch_skalar, c.pitch_vector, c.width, c.height, c.grid, c.block);
            break;
        case 4:
            init_lines_in_tube_flow_sim(c.dye, c.dye2, lines, c.u, c.u2, vec,
                                         c.pitch_skalar, c.pitch_vector, c.width, c.height, c.grid, c.block);
            break;
        case 5:
            init_tum_logo_diffusion_sim(c.dye, c.dye2, c.logo, c.scale,
                                         c.pitch_skalar, c.pitch_vector, c.pitch_logo, c.width, c.height, c.grid, c.block);
            break;
        case 6:
            init_tum_logo_object_sim(c.dye, c.dye2, lines, c.u, c.u2, vec, c.boundary, c.logo, c.scale,
                                      c.pitch_skalar, c.pitch_vector, c.pitch_boundary, c.pitch_logo,
                                      c.width, c.height, c.grid, c.block);
            break;
        case 7:
            load_tum_logo_heat_source_scene(c);
            break;
        case 8:
        case 9:
        case 10:
            init_tunnel_scene(scene_id, c.u, c.u2, c.boundary, vec.x,
                              c.pitch_vector, c.pitch_boundary, c.width, c.height, c.grid, c.block);
            break;
        default:
            break;
    }
}

// The TUM logo as a solid obstacle that heats the still fluid touching
// it, driving buoyant convection with no imposed flow. Builds the
// logo's outline into c.heat_source_boundary (separate from
// c.boundary, which already has the tube walls in it) purely so
// add_boundary_adjacent_heat only sees the logo's own shape and does
// not also heat the fluid touching the top/bottom walls.
//
// c.heat_source_boundary and c.heat_source_value are not just used
// once here: simulation_update_step re-applies them every step (after
// diffusing temperature) to keep pinning this ring of cells back to
// heat_source_value, which is what makes the logo act as a genuine
// persistent heat source instead of a one-time value that only ever
// cools down.
void load_tum_logo_heat_source_scene(SceneContext& c) {
    init_tum_logo_boundary<<<c.grid, c.block>>>(c.boundary, c.logo, c.scale, c.pitch_boundary, c.pitch_logo, c.width, c.height);
    init_tum_logo_boundary<<<c.grid, c.block>>>(c.heat_source_boundary, c.logo, c.scale, c.pitch_boundary, c.pitch_logo, c.width, c.height);
    c.heat_source_value = 300.0f;

    add_boundary_adjacent_heat<<<c.grid, c.block>>>(c.temp_field, c.heat_source_boundary, c.heat_source_value, c.pitch_skalar, c.pitch_boundary, c.width, c.height);
    // Seed some dye in the same halo too, so the buoyant plume the heat
    // drives is visible immediately rather than waiting for diffusion
    // to spread the heat itself; the temperature field can also be
    // viewed directly in the live viewer (t key), where this initial
    // dye puff is not needed to see the effect.
    add_boundary_adjacent_heat<<<c.grid, c.block>>>(c.dye, c.heat_source_boundary, 80.0f, c.pitch_skalar, c.pitch_boundary, c.width, c.height);
    add_boundary_adjacent_heat<<<c.grid, c.block>>>(c.dye2, c.heat_source_boundary, 80.0f, c.pitch_skalar, c.pitch_boundary, c.width, c.height);
}

void free_all_fields(SceneContext& c) {
    cudaFree(c.dye);
    cudaFree(c.dye2);
    cudaFree(c.pressure);
    cudaFree(c.pressure2);
    cudaFree(c.div_field);
    cudaFree(c.temp_field);
    cudaFree(c.temp_field2);
    cudaFree(c.heat_source_boundary);
    cudaFree(c.boundary);
    cudaFree(c.u);
    cudaFree(c.u2);
    cudaFree(c.f_field);
    cudaFree(c.buoyancy_field);
    cudaFree(c.gradient_field);
}

// Allocates every field at whatever c.width/c.height currently are.
// Mirrors the allocation fields.cu does once at startup; this is the
// same thing, just callable again at a new size.
void allocate_all_fields(SceneContext& c) {
    cudaMallocPitch(&c.dye, &c.pitch_skalar, c.width * sizeof(float), c.height);
    cudaMalloc(&c.dye2, c.pitch_skalar * c.height);
    cudaMalloc(&c.pressure, c.pitch_skalar * c.height);
    cudaMalloc(&c.pressure2, c.pitch_skalar * c.height);
    cudaMalloc(&c.div_field, c.pitch_skalar * c.height);
    cudaMalloc(&c.temp_field, c.pitch_skalar * c.height);
    cudaMalloc(&c.temp_field2, c.pitch_skalar * c.height);

    cudaMallocPitch(&c.boundary, &c.pitch_boundary, c.width * sizeof(char), c.height);
    cudaMalloc(&c.heat_source_boundary, c.pitch_boundary * c.height);

    cudaMallocPitch((void**)&c.u, &c.pitch_vector, c.width * sizeof(float2), c.height);
    cudaMallocPitch((void**)&c.u2, &c.pitch_vector, c.width * sizeof(float2), c.height);
    cudaMallocPitch((void**)&c.f_field, &c.pitch_vector, c.width * sizeof(float2), c.height);
    cudaMallocPitch((void**)&c.buoyancy_field, &c.pitch_vector, c.width * sizeof(float2), c.height);
    cudaMallocPitch((void**)&c.gradient_field, &c.pitch_vector, c.width * sizeof(float2), c.height);
}

// Frees every field, reallocates all of them at new_width/new_height,
// and updates width/height/grid/block. Does not load a scene: the
// caller should call load_scene() again afterward, since every buffer
// comes back uninitialized. logo is untouched, it does not depend on
// the simulation's own resolution.
void resize_simulation(SceneContext& c, int new_width, int new_height) {
    free_all_fields(c);

    c.width = new_width;
    c.height = new_height;
    c.block = dim3(16, 16);  // see the matching comment on main()'s own dim3 block(16, 16) in simulation.cu
    c.grid = dim3((new_width + c.block.x - 1) / c.block.x, (new_height + c.block.y - 1) / c.block.y);

    allocate_all_fields(c);
}

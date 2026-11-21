#include "simulation_types.cuh"
#include "skalar_fields.cuh"
#include "vector_fields.cuh"
#include "boundary.cuh"




void init_sphere_force_sim(float* dye1, float* dye2, float2* force, float val, float R, size_t pitch_skalar, size_t pitch_vector, int width, int height, dim3 grid, dim3 block){
    init_circle_skalar_field<<<grid, block>>>(dye1, 100.0f, R, pitch_skalar, width, height);
    init_circle_skalar_field<<<grid, block>>>(dye2, 100.0f, R, pitch_skalar, width, height);

    init_center_upwards_force_vector_field<<<grid, block>>>(force, val, R, pitch_vector, width, height);
}

void init_large_sphere_force_sim(float* dye1, float* dye2, float2* force, float val, float R, size_t pitch_skalar, size_t pitch_vector, int width, int height, dim3 grid, dim3 block){
    init_circle_skalar_field<<<grid, block>>>(dye1, 100.0f, width*0.3, pitch_skalar, width, height);
    init_circle_skalar_field<<<grid, block>>>(dye2, 100.0f, width*0.3, pitch_skalar, width, height);

    init_center_upwards_force_vector_field<<<grid, block>>>(force, val, R, pitch_vector, width, height);
}

void init_sphere_in_tube_flow_sim(float* dye1, float* dye2, float2* u, float2* u2,  float2 vec, float R, size_t pitch_skalar, size_t pitch_vector, int width, int height, dim3 grid, dim3 block){
    init_circle_skalar_field<<<grid, block>>>(dye1, 100.0f, R, pitch_skalar, width, height);
    init_circle_skalar_field<<<grid, block>>>(dye2, 100.0f, R, pitch_skalar, width, height);

    init_const_vector_field<<<grid, block>>>(u, vec, pitch_vector, width, height);
    init_const_vector_field<<<grid, block>>>(u2, vec, pitch_vector, width, height);
}

void init_lines_in_tube_flow_sim(float* dye1, float* dye2, int lines, float2* u, float2* u2,  float2 vec, size_t pitch_skalar, size_t pitch_vector, int width, int height, dim3 grid, dim3 block){
    init_left_lines_skalar_field<<<grid, block>>>(dye1, 100.0f, lines, pitch_skalar, width, height);
    init_left_lines_skalar_field<<<grid, block>>>(dye2, 100.0f, lines, pitch_skalar, width, height);

    init_const_vector_field<<<grid, block>>>(u, vec, pitch_vector, width, height);
    init_const_vector_field<<<grid, block>>>(u2, vec, pitch_vector, width, height);
}


void init_lines_around_sphere_in_tube_flow_sim(float* dye1, float* dye2, int lines, float2* u, float2* u2,  float2 vec, char* boundary, float R, int ox, int oy, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height, dim3 grid, dim3 block){
    init_left_lines_skalar_field<<<grid, block>>>(dye1, 100.0f, lines, pitch_skalar, width, height);
    init_left_lines_skalar_field<<<grid, block>>>(dye2, 100.0f, lines, pitch_skalar, width, height);

    init_const_vector_field<<<grid, block>>>(u, vec, pitch_vector, width, height);
    init_const_vector_field<<<grid, block>>>(u2, vec, pitch_vector, width, height);
    
    add_sphere_flow_vel<<<grid, block>>>(u, make_float2(0.0f, 0.0f), R, ox, oy, pitch_vector, width, height);
    add_sphere_flow_vel<<<grid, block>>>(u2, make_float2(0.0f, 0.0f), R, ox, oy, pitch_vector, width, height);

    add_sphere_boundary<<<grid, block>>>(boundary, R, ox, oy, pitch_boundary, width, height);
}


void init_tum_logo_diffusion_sim(float* dye1, float* dye2, float* logo, float scale, size_t pitch_skalar, size_t pitch_vector, size_t pitch_logo, int width, int height, dim3 grid, dim3 block){
    init_tum_logo_field<<<grid, block>>>(dye1, logo, scale, pitch_skalar, pitch_logo, width, height);
    init_tum_logo_field<<<grid, block>>>(dye2, logo, scale, pitch_skalar, pitch_logo, width, height);
}


void init_tum_logo_force_sim(float* dye1, float* dye2, float2* force, float val, float R, float* logo, float scale, size_t pitch_skalar, size_t pitch_vector, size_t pitch_logo, int width, int height, dim3 grid, dim3 block){
    init_tum_logo_field<<<grid, block>>>(dye1, logo, scale, pitch_skalar, pitch_logo, width, height);
    init_tum_logo_field<<<grid, block>>>(dye2, logo, scale, pitch_skalar, pitch_logo, width, height);
    init_center_upwards_force_vector_field<<<grid, block>>>(force, val, R, pitch_vector, width, height);
}




void init_tum_logo_object_sim(float* dye1, float* dye2, int lines, float2* u, float2* u2, float2 vec, char* boundary, float* logo, float scale, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, size_t pitch_logo, int width, int height, dim3 grid, dim3 block){
    init_tum_logo_boundary<<<grid, block>>>(boundary, logo, scale, pitch_boundary, pitch_logo, width, height);

    init_const_vector_field<<<grid, block>>>(u, vec, pitch_vector, width, height);
    init_const_vector_field<<<grid, block>>>(u2, vec, pitch_vector, width, height);
    update_object_vec_boundary<<<grid, block>>>(u, boundary, pitch_vector, pitch_boundary, width, height);
    update_object_vec_boundary<<<grid, block>>>(u2, boundary, pitch_vector, pitch_boundary, width, height);

    init_left_lines_skalar_field<<<grid, block>>>(dye1, 100.0f, lines, pitch_skalar, width, height);
    init_left_lines_skalar_field<<<grid, block>>>(dye2, 100.0f, lines, pitch_skalar, width, height);
}

void init_tum_logo_heat_source(float* dye1, float* dye2, float2* u, float2* u2, float2 vec, char* boundary, float* logo, float scale, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, size_t pitch_logo, int width, int height, dim3 grid, dim3 block){
    init_tum_logo_boundary<<<grid, block>>>(boundary, logo, scale, pitch_boundary, pitch_logo, width, height);

    //init_left_lines_skalar_field<<<grid, block>>>(dye1, 100.0f, 9, pitch_skalar, width, height);
    //init_left_lines_skalar_field<<<grid, block>>>(dye2, 100.0f, 9, pitch_skalar, width, height);

    init_tum_logo_field<<<grid, block>>>(dye1, logo, scale, pitch_skalar, pitch_logo, width, height);
    init_tum_logo_field<<<grid, block>>>(dye2, logo, scale, pitch_skalar, pitch_logo, width, height);
    //add_tum_logo_flow<<<grid, block>>>(u, vec, logo, scale, pitch_vector, pitch_boundary, pitch_logo,  width, height);
    //add_tum_logo_flow<<<grid, block>>>(u2, vec, logo, scale, pitch_vector, pitch_boundary, pitch_logo,  width, height);
    
}


void init_heat_souce_top_bot_sphere_dye(float* dye1, float* dye2, float* temp, float R, size_t pitch_skalar, int width, int height, dim3 grid, dim3 block){
    init_const_skalar_field<<<grid, block>>>(dye1, 200.0f, pitch_skalar, width, height);
    init_const_skalar_field<<<grid, block>>>(dye2, 200.0f, pitch_skalar, width, height);
    add_top_bot_field<<<grid, block>>>(dye1, 300.0f, 100.0f, pitch_skalar, width, height);
    add_top_bot_field<<<grid, block>>>(dye2, 300.0f, 100.0f, pitch_skalar, width, height);
    add_circle_skalar_field<<<grid, block>>>(dye1, 300.0f, R, pitch_skalar, width, height);
    add_circle_skalar_field<<<grid, block>>>(dye2, 300.0f, R, pitch_skalar, width, height);

    //init_top_bot_field<<<grid, block>>>(temp, 300.0f, 400.0f, 270.0f, pitch_skalar, width, height);
    //add_circle_skalar_field<<<grid, block>>>(temp, 400.0f, R, pitch_skalar, width, height);
}


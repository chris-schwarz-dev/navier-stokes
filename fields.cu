

float* logo;
int lw=840;
int lh=490;
cudaMallocPitch(&logo, &pitch_logo, lw * sizeof(float), lh);
get_logo(logo, pitch_logo, lw, lh);


float* dye_field;
cudaMallocPitch(&dye_field, &pitch_skalar, width * sizeof(float), height);
init_const_skalar_field<<<grid, block>>>(dye_field, 0, pitch_skalar, width, height);
    
float* dye_field_2;
cudaMalloc(&dye_field_2, pitch_skalar * height);
init_const_skalar_field<<<grid, block>>>(dye_field_2, 0, pitch_skalar, width, height);

float* pressure_field;
cudaMalloc(&pressure_field, pitch_skalar * height);
init_const_skalar_field<<<grid, block>>>(pressure_field, 0, pitch_skalar, width, height);

float* pressure_field_2;
cudaMalloc(&pressure_field_2, pitch_skalar * height);
init_const_skalar_field<<<grid, block>>>(pressure_field_2, 0, pitch_skalar, width, height);

float* div_field;
cudaMalloc(&div_field, pitch_skalar * height);
init_const_skalar_field<<<grid, block>>>(div_field, 0, pitch_skalar, width, height);

float* temp_field;
cudaMalloc(&temp_field, pitch_skalar * height);
init_const_skalar_field<<<grid, block>>>(temp_field, 0, pitch_skalar, width, height);

float* temp_field_2;
cudaMalloc(&temp_field_2, pitch_skalar * height);
init_const_skalar_field<<<grid, block>>>(temp_field_2, 0, pitch_skalar, width, height);


char* boundary;
cudaMallocPitch(&boundary, &pitch_boundary, width * sizeof(char), height);
init_boundary<<<grid, block>>>(boundary, pitch_boundary, width, height);

// Marks the ring of fluid cells touching a designated heat-source
// object (set up per-scene, see load_tum_logo_heat_source_scene in
// scene_registry.cu), separate from `boundary` itself since that also
// holds ordinary insulating walls/obstacles that must not be heated.
// Empty (all zero) by default, which makes simulation_update_step's
// temperature-diffusion step a no-op for every scene that does not set
// one up.
char* heat_source_boundary;
cudaMalloc(&heat_source_boundary, pitch_boundary * height);
cudaMemset(heat_source_boundary, 0, pitch_boundary * height);
float heat_source_value = 0.0f;


float2* u_field;
cudaMallocPitch((void**)&u_field, &pitch_vector, width * sizeof(float2), height);
init_empty_vector_field<<<grid, block>>>(u_field, pitch_vector, width, height);


float2* u_field_2;
cudaMallocPitch((void**)&u_field_2, &pitch_vector, width * sizeof(float2), height);
init_empty_vector_field<<<grid, block>>>(u_field_2, pitch_vector, width, height);



float2* f_field;
cudaMallocPitch((void**)&f_field, &pitch_vector, width * sizeof(float2), height);
init_empty_vector_field<<<grid, block>>>(f_field, pitch_vector, width, height);

float2* buoyancy_field;
cudaMallocPitch((void**)&buoyancy_field, &pitch_vector, width * sizeof(float2), height);
init_empty_vector_field<<<grid, block>>>(buoyancy_field, pitch_vector, width, height);

float2* gradient_field;
cudaMallocPitch((void**)&gradient_field, &pitch_vector, width * sizeof(float2), height);
init_empty_vector_field<<<grid, block>>>(gradient_field,  pitch_vector, width, height);
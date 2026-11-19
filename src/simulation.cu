
#include <iostream>
#include <fstream>
#include <cmath>
#include <sstream>
#include <math.h>
#include <filesystem> 

#include <stdio.h>
#include <stdlib.h>
#include <stdexcept>
#include <string.h>
#include <dirent.h>
#include <unistd.h>
#include <sys/stat.h>
#include <curand_kernel.h>








#include "skalar_fields.cu"
#include "boundary.cu"
#include "vector_fields.cu"
#include "kernels.cu"

#include "simulation_types.cu"
#include "wind_tunnel.cu"
#include "scene_registry.cu"


#include "helpers.cu"

#ifdef LIVE_VIEW
#include "renderer.cu"
#include "imgui_overlay.h"
#endif


int main(){
    int width=1024;
    int height=1024;
    float scale=0.25f;

    int timesteps=5000;
    int save_interval=10;

    // 16x16, not the hardware-max 32x32: PERFORMANCE_IDEAS.md item 10
    // measured 16x16 as consistently ~25% faster than 32x32 for this
    // project's final (fused, tiled, texture-advected) kernels, at this
    // 1024x1024 default grid.
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,  (height + block.y - 1) / block.y);


    size_t pitch_skalar;
    size_t pitch_vector;
    size_t pitch_logo;
    size_t pitch_boundary;
    
    
    float vis=5.0f;//0.1f;//0.5f;//0.001; for turbulence? 
    float dt=0.1f;
    float dx=1;
    float vmax= 0.9*dx/dt;
    int N=20;
    float R=0.1*width;
    float epsilon=1.0f;
    float bouyancy=-0.01f;//-0.01f;
    int lines = 9;
    int Lx=0.1*width;
    int Ly=0.5*height;
    //dt

    // Allocated once and reused for every simulation_update_step call
    // below (once per frame in the live viewer), instead of letting
    // that function cudaMalloc/cudaFree them on every single step (see
    // PERFORMANCE_IDEAS.md, item 1).
    float* T_avg;
    cudaMalloc(&T_avg, sizeof(float));
    int* d_dif;
    cudaMalloc(&d_dif, sizeof(int));
    int* h_dif = (int*)malloc(sizeof(int));

    //float stabilität = vis*dt/(dx*dx)<0.25?;


    float* h_output= new float[width * height];

    float2 vec;
    vec.x=8.0f;
    vec.y=0.0f;
    float RE=height*vec.x/vis;

    #include "fields.cu"

    

    //init_sphere_force_sim(dye_field, dye_field_2, f_field, 100.0f,  R, pitch_skalar, pitch_vector, width, height, grid, block);
    //init_large_sphere_force_sim(dye_field, dye_field_2, f_field, 100.0f,  R, pitch_skalar, pitch_vector, width, height, grid, block);
    //init_lines_in_tube_flow_sim(dye_field, dye_field_2, 5, u_field, u_field_2, vec, pitch_skalar, pitch_vector, width, height, grid, block);
    //init_sphere_in_tube_flow_sim(dye_field, dye_field_2, u_field, u_field_2, vec, R, pitch_skalar, pitch_vector, width, height, grid, block);
    //init_tum_logo_diffusion_sim(dye_field, dye_field_2, logo, scale, pitch_skalar, pitch_vector, pitch_logo, width, height, grid, block);
    //vis=1;
    //init_tum_logo_force_sim(dye_field, dye_field_2, f_field, 2.0f, R,  logo, scale, pitch_skalar,pitch_vector, pitch_logo, width, height, grid, block);
    init_lines_around_sphere_in_tube_flow_sim(dye_field, dye_field_2, lines, u_field, u_field_2, vec, boundary, R, -0.2*width, 0, pitch_skalar, pitch_vector,pitch_boundary, width, height, grid, block);
    //init_enpass_sim(dye_field, dye_field_2, lines, u_field, u_field_2, vec, boundary, pitch_skalar, pitch_vector, pitch_boundary, Lx, Ly, width, height, grid, block);
    
    //init_heat_souce_top_bot_sphere_dye(dye_field, dye_field_2, temp_field, R, pitch_skalar, width, height, grid, block);
    //init_tum_logo_object_sim(dye_field, dye_field_2, lines, u_field, u_field_2, vec, boundary, logo, scale, pitch_skalar,  pitch_vector,  pitch_boundary,  pitch_logo, width,  height, grid,  block);
    //init_tum_logo_heat_source(dye_field, dye_field_2, u_field, u_field_2, make_float2(0.0f, 1.0f), boundary, logo, scale, pitch_skalar, pitch_vector, pitch_boundary, pitch_logo, width, height, grid, block);
    

    
    /*
    cudaEvent_t start, stop;
	float milliseconds = 0;
    float *u = new float[width*height]();
    
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);
	

    float* h_output_skalar= new float[width * height];
    float2* h_output_vector= new float2[width * height];
    */
    char* h_output_boundary= new char[width * height];

    std::string folder ="w="+std::to_string(width)+"_h="+ std::to_string(height)+ "_dt="+std::to_string(dt);
    std::error_code ec;
    std::filesystem::remove_all(folder, ec);



    // A single cudaMemcpy2D call instead of a height-iteration loop of
    // separate cudaMemcpy calls: each cudaMemcpy has fixed API/launch
    // overhead, so looping it per row multiplies that overhead by
    // height for no benefit, cudaMemcpy2D already knows how to walk a
    // pitched source with one call.
    cudaMemcpy2D(h_output_boundary, width * sizeof(char), boundary, pitch_boundary,
                 width * sizeof(char), height, cudaMemcpyDeviceToHost);
    write_boundary_to_file(h_output_boundary, dt, width, height);

#ifdef LIVE_VIEW
    // Live viewer: render the dye field directly to a window each step
    // instead of writing .dat/.bin snapshots to disk. The physics call
    // below is unchanged from the file-saving path.
    if (!init_live_view(width, height, "CUDA Fluid Simulation - Live")) {
        std::cerr << "Failed to initialize live view window.\n";
        return 1;
    }
    // Must run after init_live_view's own glfwSetKeyCallback: Dear
    // ImGui's GLFW backend chains whatever key callback was already
    // installed on the window, so it needs one already there to chain.
    if (!init_imgui_overlay(live_view_window())) {
        std::cerr << "Failed to initialize the controls overlay.\n";
        return 1;
    }
    update_boundary_overlay(h_output_boundary, width, height);

    std::cout << "Controls: 1-" << SCENE_COUNT << " switch scene, [ and ] step to previous/next scene, "
              << "space pause or resume, r reset scene, b toggle buoyancy, t toggle temperature view, esc quit.\n";

    int step = 0;
    int current_scene = 1;  // matches the scene already set up above
    int pending_width = width;
    int pending_height = height;

    // Reloads current_scene into the existing (possibly just resized)
    // buffers, and refreshes the boundary overlay to match. Shared by
    // the scene-switch/reset path and the post-resize path below.
    auto reload_current_scene = [&]() {
        SceneContext ctx{dye_field, dye_field_2, u_field, u_field_2,
                          f_field, buoyancy_field, gradient_field,
                          pressure_field, pressure_field_2, div_field, temp_field,
                          temp_field_2, heat_source_boundary, heat_source_value,
                          boundary, logo, scale,
                          pitch_skalar, pitch_vector, pitch_boundary, pitch_logo,
                          width, height, grid, block};
        load_scene(ctx, current_scene, lines, R, vec);
        step = 0;

        cudaMemcpy2D(h_output_boundary, width * sizeof(char), boundary, pitch_boundary,
                     width * sizeof(char), height, cudaMemcpyDeviceToHost);
        update_boundary_overlay(h_output_boundary, width, height);
    };

    // Reallocates every field at new_w x new_h and resizes the window. The
    // caller reloads a scene afterwards (every buffer comes back empty).
    auto resize_all = [&](int new_w, int new_h) {
        SceneContext ctx{dye_field, dye_field_2, u_field, u_field_2,
                          f_field, buoyancy_field, gradient_field,
                          pressure_field, pressure_field_2, div_field, temp_field,
                          temp_field_2, heat_source_boundary, heat_source_value,
                          boundary, logo, scale,
                          pitch_skalar, pitch_vector, pitch_boundary, pitch_logo,
                          width, height, grid, block};
        resize_simulation(ctx, new_w, new_h);
        delete[] h_output_boundary;
        h_output_boundary = new char[width * height];
        resize_live_view(width, height);
        pending_width = width;
        pending_height = height;
    };

    // The wind-tunnel scenes (8-10) run in a wide 3:1 channel at low
    // viscosity; the original scenes go back to the square grid and the
    // default viscosity. Only applied when the scene actually changes, so a
    // reset (R) keeps whatever the sliders say.
    const int default_width = width, default_height = height;
    const float default_vis = vis;
    auto enter_scene = [&](int scene_id) {
        bool tunnel = is_tunnel_scene(scene_id);
        int want_w = tunnel ? TUNNEL_WIDTH : default_width;
        int want_h = tunnel ? TUNNEL_HEIGHT : default_height;
        if (want_w != width || want_h != height) {
            resize_all(want_w, want_h);
        }
        vis = tunnel ? 0.02f : default_vis;
    };

    while (!live_view_should_close()) {
        int requested_scene = live_view_take_scene_request();
        int scene_delta = live_view_take_scene_delta();
        bool reset_requested = live_view_take_reset_request();

        if ((requested_scene != -1 && requested_scene != current_scene && requested_scene <= SCENE_COUNT)
                || scene_delta != 0 || reset_requested) {
            int previous_scene = current_scene;
            if (requested_scene != -1 && requested_scene <= SCENE_COUNT) {
                current_scene = requested_scene;
            } else if (scene_delta != 0) {
                // wrap around within 1..SCENE_COUNT
                current_scene = ((current_scene - 1 + scene_delta + SCENE_COUNT) % SCENE_COUNT) + 1;
            }
            if (current_scene != previous_scene) {
                enter_scene(current_scene);
            }
            reload_current_scene();
        }

        if (!live_view_paused()) {
            if (is_tunnel_scene(current_scene)) {
                wind_tunnel_pre_step(u_field, dye_field, div_field, boundary, vec.x, dt, step,
                                     pitch_vector, pitch_skalar, pitch_boundary,
                                     width, height, grid, block);
            }
            float active_bouyancy = live_view_buoyancy_enabled() ? bouyancy : 0.0f;
            simulation_update_step(dye_field, dye_field_2,
                                u_field, u_field_2,
                                boundary,
                                pressure_field, pressure_field_2,
                                temp_field, temp_field_2, heat_source_boundary, heat_source_value,
                                f_field, buoyancy_field, gradient_field,
                                div_field,
                                vis, active_bouyancy, vmax, dt, dx, N, epsilon,
                                pitch_skalar, pitch_vector, pitch_boundary,
                                width, height,
                                grid, block,
                                T_avg, d_dif, h_dif);
            // dye_field/dye_field_2 (and u_field/u_field_2, pressure_field/
            // pressure_field_2) are passed by reference above, so
            // simulation_update_step already left them pointing at the
            // correct, current buffer. No manual swap needed here.
            step++;
        }

        char status[128];
        snprintf(status, sizeof(status), "scene %d (%s)%s%s%s",
                 current_scene, scene_name(current_scene),
                 live_view_paused() ? ", paused" : "",
                 live_view_buoyancy_enabled() ? "" : ", buoyancy off",
                 live_view_show_temperature() ? ", temperature view" : "");
        if (live_view_show_temperature()) {
            // Temperature runs on a different scale than dye (up to
            // heat_source_value at an active heat source, 0 with no
            // heat source in the scene at all), so it needs its own
            // max_value instead of dye's default ~100; floored at 1 so
            // a scene with no heat source (heat_source_value 0) still
            // renders as a sane all-zero field instead of a 0/0 in the
            // colormap shader.
            render_dye_field(temp_field, pitch_skalar, width, height, step, status,
                              fmaxf(heat_source_value, 1.0f));
        } else {
            render_dye_field(dye_field, pitch_skalar, width, height, step, status);
        }

        SimControls controls{dt, vis, vec.x, bouyancy, R, N,
                              g_tunnel.vort_eps, g_tunnel.aoa_deg, current_scene,
                              width, height, pending_width, pending_height};
        bool apply_resize = draw_controls_overlay(controls);

        present_frame();

        if (apply_resize) {
            resize_all(pending_width, pending_height);
            reload_current_scene();
        }
    }

    shutdown_imgui_overlay();
    shutdown_live_view();
#else
    /*


    cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);
	

    for (int i=0; i< timesteps; i++){
        if (i%save_interval==0){
            for (int j = 0; j < height; j++) {
                    cudaMemcpy(&h_output_skalar[j * width], (char*)dye_field + j * pitch_skalar, width * sizeof(float), cudaMemcpyDeviceToHost);
                    //cudaMemcpy(&h_output_vector[j * width], (char*)u_field + j * pitch_vector, width * sizeof(float2), cudaMemcpyDeviceToHost);
                    //cudaMemcpy(&h_output_boundary[j * width], (char*)((char*)boundary + j * pitch_boundary), width * sizeof(char), cudaMemcpyDeviceToHost);
                }
            write_to_file(h_output_skalar, i, dt, width, height);
            //write_boundary_to_file(h_output_boundary, i, dt, width, height);
            //write_vector_x_to_file(h_output_vector, i, dt, width, height);
            //write_vector_y_to_file(h_output_vector, i, dt, width, height);
            save_gpu_pitched_array_to_file(dye_field, i, dt, pitch_skalar,  width, height);
            std::cout << "Saved step " << i << " to file.\n";
        }

        simulation_update_step(dye_field, dye_field_2, 
                            u_field, u_field_2, 
                            boundary, 
                            pressure_field, pressure_field_2,
                            temp_field, temp_field_2, heat_source_boundary, heat_source_value,
                            f_field, buoyancy_field, gradient_field,
                            div_field, 
                            vis, bouyancy, vmax, dt, dx, N, epsilon,
                            pitch_skalar, pitch_vector, pitch_boundary,
                            width, height,
                            grid, block,
                            T_avg, d_dif, h_dif);
        std::swap(dye_field, dye_field_2);

    }
    
    cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	cudaEventElapsedTime(&milliseconds, start, stop);

	std::cout << "Execution Time: " << milliseconds / 1000.0 << " seconds" << std::endl;

	cudaEventDestroy(start);
	cudaEventDestroy(stop);
    */
   int grids[] = {1, 2, 4, 8, 16, 32};
    //int* grids = {1, 2, 4, 8, 16, 32};

    Benchamark(5000, grids, 6,
                dye_field, dye_field_2, 
                u_field, u_field_2, 
                boundary, 
                pressure_field, pressure_field_2,
                temp_field, temp_field_2, heat_source_boundary, heat_source_value,
                f_field, buoyancy_field, gradient_field,
                div_field, 
                vis, bouyancy, vmax, dt, dx, N, epsilon,
                pitch_skalar, pitch_vector, pitch_boundary,
                width, height);
#endif






    free(h_dif);
    cudaFree(d_dif);
    cudaFree(T_avg);

    cudaFree(logo);
    cudaFree(dye_field);
    cudaFree(dye_field_2);
    cudaFree(pressure_field);
    cudaFree(pressure_field_2);
    cudaFree(div_field);
    // temp_field itself was never freed here even before temp_field_2
    // and heat_source_boundary existed, a pre-existing leak; freeing
    // all three together now.
    cudaFree(temp_field);
    cudaFree(temp_field_2);
    cudaFree(heat_source_boundary);
    cudaFree(boundary);


    cudaFree(u_field);
    cudaFree(u_field_2);
    cudaFree(f_field);
    cudaFree(gradient_field);



    return 0;
}



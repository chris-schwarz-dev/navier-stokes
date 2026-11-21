// simulation.cu - entry point: the live viewer (-DLIVE_VIEW) or the headless block-size benchmark.
#include "common.cuh"
#include "fields.cuh"
#include "kernels.cuh"
#include "scene_registry.cuh"
#include "simulation_types.cuh"
#include "wind_tunnel.cuh"
#include "helpers.cuh"

#ifdef LIVE_VIEW
#include "renderer.cuh"
#include "imgui_overlay.h"
#endif


int main(int argc, char** argv){
    // Every GPU buffer, its pitch and the launch shape live in one struct (fields.cuh). width/height/grid/block
    // are aliases into it, so a resize (resize_simulation) updates what the rest of main() sees.
    Fields F;
    create_fields(F, 1024, 1024, 0.25f);
    int& width = F.width;
    int& height = F.height;
    dim3& grid = F.grid;
    dim3& block = F.block;

    int timesteps=5000;
    int save_interval=10;



    
    
    // Kinematic viscosity in grid units. 15 since the diffusion fix (2026-11): the old diffusion loop
    // diffused about 3x more than its nominal viscosity at these settings, so the old default of 5 behaved
    // like 15 (measured: the fixed solver at 15 reproduces the old scene-1 velocity field, rms difference
    // 0.02 vs 0.40 at 5). Same look, and the number now means what it says.
    float vis=15.0f;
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

    // Small device buffers every step reuses (allocated once, not per step: PERFORMANCE_IDEAS.md item 1).
    StepScratch S;
    create_step_scratch(S);



    float* h_output= new float[width * height];

    float2 vec;
    vec.x=8.0f;
    vec.y=0.0f;
    float RE=height*vec.x/vis;


    

    init_lines_around_sphere_in_tube_flow_sim(F.dye, F.dye2, lines, F.u, F.u2, vec, F.boundary, R, -0.2*width, 0, F.pitch_skalar, F.pitch_vector,F.pitch_boundary, width, height, grid, block);
    
    

    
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
    cudaMemcpy2D(h_output_boundary, width * sizeof(char), F.boundary, F.pitch_boundary,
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
        SceneContext& ctx = F;
        load_scene(ctx, current_scene, lines, R, vec);
        step = 0;

        cudaMemcpy2D(h_output_boundary, width * sizeof(char), F.boundary, F.pitch_boundary,
                     width * sizeof(char), height, cudaMemcpyDeviceToHost);
        update_boundary_overlay(h_output_boundary, width, height);
    };

    // Reallocates every field at new_w x new_h and resizes the window. The
    // caller reloads a scene afterwards (every buffer comes back empty).
    auto resize_all = [&](int new_w, int new_h) {
        SceneContext& ctx = F;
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
                wind_tunnel_pre_step(F.u, F.dye, F.div_field, F.boundary, vec.x, dt, step,
                                     F.pitch_vector, F.pitch_skalar, F.pitch_boundary,
                                     width, height, grid, block);
            }
            // vmax follows the current dt (the dt slider used to leave the limiter at its startup value).
            StepParams P{vis, live_view_buoyancy_enabled() ? bouyancy : 0.0f, 0.9f * dx / dt, dt, dx, N, epsilon};
            simulation_update_step(F, P, grid, block, S);   // swaps F's ping-pong buffers itself
            step++;
        }

        char status[128];
        snprintf(status, sizeof(status), "scene %d (%s)%s%s%s",
                 current_scene, scene_name(current_scene),
                 live_view_paused() ? ", paused" : "",
                 live_view_buoyancy_enabled() ? "" : ", buoyancy off",
                 live_view_show_temperature() ? ", temperature view" : "");
        if (live_view_show_temperature()) {
            // Temperature has its own scale (up to heat_source_value at a source, 0 without one), so it gets its own
            // max_value instead of dye's ~100; floored at 1 so a scene without a heat source still renders as a valid
            // all-zero field.
            render_dye_field(F.temp_field, F.pitch_skalar, width, height, step, status,
                              fmaxf(F.heat_source_value, 1.0f));
        } else {
            render_dye_field(F.dye, F.pitch_skalar, width, height, step, status);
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
    // Headless: the block-size benchmark on scene 1 (the sphere in tube flow every version since v0 runs).
    // benchmark_versions.sh patches the two lines below (grids[] and the first three arguments) in old refs.
    // Optional: ./simulation <steps> <block sizes...>, e.g. ./simulation 500 8 16 32
    int grids[] = {1, 2, 4, 8, 16, 32};
    StepParams P{vis, bouyancy, vmax, dt, dx, N, epsilon};
    if (argc > 2) {
        int custom[16], n = 0;
        for (int i = 2; i < argc && n < 16; i++) custom[n++] = atoi(argv[i]);
        Benchamark(atoi(argv[1]), custom, n, F, P, 1, lines, R, vec);
    } else {
        Benchamark(5000, grids, 6, F, P, 1, lines, R, vec);
    }
#endif






    destroy_step_scratch(S);

    destroy_fields(F);



    return 0;
}



#include "imgui_overlay.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

bool init_imgui_overlay(GLFWwindow* window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    // Do not write/read imgui.ini next to the binary, this is a small
    // fixed control panel, not a layout worth persisting.
    io.IniFilename = nullptr;

    // install_callbacks=true here relies on Dear ImGui's GLFW backend
    // chaining whatever key/mouse callbacks were already installed on
    // this window (it saves the previous callback and calls it after
    // its own handling), so this must run after renderer.cu's own
    // glfwSetKeyCallback, not before, or the chain has nothing to save.
    if (!ImGui_ImplGlfw_InitForOpenGL(window, true)) {
        return false;
    }
    if (!ImGui_ImplOpenGL3_Init("#version 330 core")) {
        return false;
    }
    return true;
}

void shutdown_imgui_overlay() {
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

bool draw_controls_overlay(SimControls& c) {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    bool apply_resize = false;

    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::Begin("Simulation controls");

    ImGui::SliderFloat("Step size (dt)", &c.dt, 0.01f, 0.5f, "%.3f");
    ImGui::SliderFloat("Viscosity", &c.vis, 0.0f, 60.0f, "%.2f");
    // N drives both the Jacobi iterations of the implicit diffusion solves and the red-black Gauss-Seidel
    // sweeps of the pressure solve.
    ImGui::SliderInt("Iterations (diffusion, pressure)", &c.N, 1, 60);
    ImGui::TextDisabled("dt, viscosity, and iterations apply next step.");

    // Inflow speed and obstacle radius are only read once, when a
    // scene is (re)loaded, not every step, so changing them here only
    // takes effect the next time you press R or switch scenes.
    bool scene_is_tunnel = (c.current_scene >= 8 && c.current_scene <= 10);
    if (scene_is_tunnel) {
        ImGui::SliderFloat("Vorticity confinement", &c.vort_eps, 0.0f, 1.0f, "%.2f");
    }

    bool scene_has_inflow = (c.current_scene == 1 || c.current_scene == 3 ||
                              c.current_scene == 4 || c.current_scene == 6 || scene_is_tunnel);
    bool scene_has_obstacle_radius = (c.current_scene == 1 || c.current_scene == 2 ||
                                       c.current_scene == 3);
    bool scene_has_buoyancy = (c.current_scene == 7);
    bool scene_has_airfoil = (c.current_scene == 10);

    if (scene_has_inflow || scene_has_obstacle_radius || scene_has_buoyancy || scene_has_airfoil) {
        ImGui::Separator();
        ImGui::Text("Scene setup (applies on next reset/switch, press R)");
    }
    if (scene_has_inflow) {
        ImGui::SliderFloat("Inflow speed", &c.inflow_speed, 0.0f, 20.0f, "%.2f");
    }
    if (scene_has_obstacle_radius) {
        ImGui::SliderFloat("Obstacle radius", &c.R, 5.0f, 300.0f, "%.0f");
    }
    if (scene_has_buoyancy) {
        ImGui::SliderFloat("Buoyancy strength", &c.bouyancy, -0.2f, 0.2f, "%.3f");
    }
    if (scene_has_airfoil) {
        ImGui::SliderFloat("Angle of attack (deg)", &c.aoa_deg, -10.0f, 25.0f, "%.1f");
    }

    ImGui::Separator();
    ImGui::Text("Grid size: %d x %d", c.width, c.height);
    ImGui::InputInt("Width", &c.pending_width, 32);
    ImGui::InputInt("Height", &c.pending_height, 32);
    if (c.pending_width < 64) c.pending_width = 64;
    if (c.pending_height < 64) c.pending_height = 64;
    if (c.pending_width > 4096) c.pending_width = 4096;
    if (c.pending_height > 4096) c.pending_height = 4096;
    ImGui::TextDisabled("Reallocates everything and resets the current scene.");
    if (ImGui::Button("Apply resize")) {
        apply_resize = (c.pending_width != c.width || c.pending_height != c.height);
    }

    ImGui::End();

    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    return apply_resize;
}

// Live parameter controls for the viewer, built with Dear ImGui
// (vendored under third_party/imgui). Compiled separately from the
// rest of the project (see build_live.sh) since it is plain C++, not
// CUDA, and linked into the final binary.
#pragma once

#include <GLFW/glfw3.h>

// References into main()'s own variables, so moving a slider changes
// the actual value the simulation uses next step. Which ones are shown
// depends on current_scene, since not every parameter applies to every
// scene (inflow speed means nothing for a still-fluid scene, for
// example).
struct SimControls {
    float& dt;
    float& vis;
    float& inflow_speed;   // vec.x in main()
    float& bouyancy;
    float& R;
    int& N;
    float& vort_eps;       // vorticity confinement, wind-tunnel scenes only
    float& aoa_deg;        // airfoil angle of attack, scene 10 only
    int current_scene;
    int width;
    int height;
    // Edited by number boxes; only actually resizes the simulation
    // when the user presses Apply, since that reallocates every GPU
    // buffer and is too heavy to do on every keystroke or drag.
    int& pending_width;
    int& pending_height;
};

bool init_imgui_overlay(GLFWwindow* window);
void shutdown_imgui_overlay();

// Draws the controls window over the current frame. Returns true
// exactly on the frame the user clicks "Apply resize", with
// pending_width/pending_height holding the requested size.
bool draw_controls_overlay(SimControls& controls);

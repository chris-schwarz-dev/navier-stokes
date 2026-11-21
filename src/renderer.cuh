// renderer.cuh - the live OpenGL viewer (only built with -DLIVE_VIEW, see the Makefile).
#pragma once
#include "common.cuh"

struct GLFWwindow;

bool init_live_view(int width, int height, const char* title);
GLFWwindow* live_view_window();
void update_boundary_overlay(const char* h_boundary, int width, int height);
void resize_live_view(int new_width, int new_height);
bool live_view_should_close();
bool live_view_paused();
bool live_view_buoyancy_enabled();
bool live_view_show_temperature();
bool live_view_take_reset_request();
int live_view_take_scene_request();
int live_view_take_scene_delta();
void render_dye_field(const float* d_dye, size_t pitch_skalar, int width, int height, int step, const char* status = "",
                      float max_value = 100.0f, float gamma = 0.5f);
void present_frame();
void shutdown_live_view();

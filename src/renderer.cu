// Live OpenGL viewer for the CUDA fluid simulation.
//
// Purpose: show the dye field directly in a window every step, instead of
// writing .dat/.bin snapshots to disk and turning them into a video with
// the Jupyter notebooks. The simulation itself (kernels.cu / helpers.cu)
// is untouched, this file takes the dye field straight from device memory
// each frame and draws it as a colormapped full-screen quad. Where
// CUDA/GL interop is available (see g_dye_resource below) that device
// memory is copied directly into the GL texture's own storage, no host
// buffer involved; where it is not (see g_dye_interop_available), it
// falls back to a host-buffer copy the same way this used to always
// work.
//
// Only compiled in when built with -DLIVE_VIEW (see README).

#include "renderer.cuh"

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

GLFWwindow* g_window = nullptr;
GLuint g_texture = 0;
GLuint g_boundary_texture = 0;
GLuint g_program = 0;
GLuint g_vao = 0;
GLint  g_uniform_max_value = -1;
GLint  g_uniform_gamma = -1;
int    g_tex_width = 0;
int    g_tex_height = 0;
std::string g_title_base;

// CUDA's view of g_texture's storage, registered in init_live_view and
// re-registered on every resize (the texture's storage is reallocated
// on resize, which invalidates the registration tied to the old
// storage). WriteDiscard because render_dye_field only ever overwrites
// the whole texture, never reads it back.
cudaGraphicsResource_t g_dye_resource = nullptr;

// False whenever cudaGraphicsGLRegisterImage failed, which happens
// reliably under WSL2 ("OS call failed or operation not supported on
// this OS") even though CUDA compute and OpenGL both work fine on
// their own there; CUDA/GL interop specifically just isn't available.
// render_dye_field falls back to a host-buffer copy in that case
// instead of treating it as fatal.
bool g_dye_interop_available = false;

// Input state set by key_callback and read once per frame by main().
// This runs single threaded (GLFW callbacks fire during glfwPollEvents,
// called from the same thread as the render loop), so plain globals are
// fine here, no locking needed.
bool g_paused = false;
bool g_buoyancy_enabled = true;
bool g_reset_requested = false;
bool g_show_temperature = false;  // false: render dye (default); true: render temperature
int  g_scene_request = -1;  // -1 means no pending request
int  g_scene_delta = 0;     // +1 or -1 to step to the next/previous scene

void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    (void)scancode;
    (void)mods;
    if (action != GLFW_PRESS) {
        return;
    }
    if (key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(window, GLFW_TRUE);
    } else if (key == GLFW_KEY_SPACE) {
        g_paused = !g_paused;
    } else if (key == GLFW_KEY_R) {
        g_reset_requested = true;
    } else if (key == GLFW_KEY_B) {
        g_buoyancy_enabled = !g_buoyancy_enabled;
    } else if (key == GLFW_KEY_T) {
        g_show_temperature = !g_show_temperature;
    } else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) {
        g_scene_request = key - GLFW_KEY_0;
    } else if (key == GLFW_KEY_0) {
        g_scene_request = 10;
    } else if (key == GLFW_KEY_RIGHT_BRACKET) {
        g_scene_delta = 1;
    } else if (key == GLFW_KEY_LEFT_BRACKET) {
        g_scene_delta = -1;
    }
}

const char* kVertexShaderSrc = R"GLSL(
#version 330 core
out vec2 v_texcoord;
void main() {
    vec2 pos[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0),
                           vec2(-1.0,  1.0), vec2(1.0,  1.0));
    vec2 p = pos[gl_VertexID];
    gl_Position = vec4(p, 0.0, 1.0);
    // flip vertically: row 0 of the data is y=0 (top of the sim domain),
    // but texture row 0 maps to the bottom of the screen by default.
    v_texcoord = vec2(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
}
)GLSL";

// Scalar dye density -> color. A simple dark-purple -> red -> orange ->
// pale-yellow "fire" palette, which reads well for smoke/dye density.
// Solid boundary cells (walls, sphere, TUM logo) are drawn as a flat
// neutral gray on top of that, so obstacles are visible instead of
// just showing whatever dye happens to be at that pixel. u_boundary is
// a usampler2D (an unsigned-integer sampler, see g_boundary_texture's
// GL_R8UI format below) read as a raw byte, deliberately not a
// normalized sampler2D: the boundary mask CUDA writes is 0 or 1, and a
// *normalized* GL_R8 texture would sample that 1 back as 1.0/255.0
// (about 0.004), far too small to ever pass a `> 0.5` float check, so
// obstacles would never actually draw as boundary at all.
const char* kFragmentShaderSrc = R"GLSL(
#version 330 core
in vec2 v_texcoord;
out vec4 frag_color;
uniform sampler2D u_field;
uniform usampler2D u_boundary;
uniform float u_max_value;
uniform float u_gamma;

vec3 fire_colormap(float t) {
    t = clamp(t, 0.0, 1.0);
    const vec3 c0 = vec3(0.00, 0.00, 0.05);
    const vec3 c1 = vec3(0.15, 0.00, 0.50);
    const vec3 c2 = vec3(0.80, 0.10, 0.10);
    const vec3 c3 = vec3(0.95, 0.60, 0.00);
    const vec3 c4 = vec3(1.00, 1.00, 0.85);

    if (t < 0.33) return mix(c0, c1, t / 0.33);
    if (t < 0.66) return mix(c1, c2, (t - 0.33) / 0.33);
    if (t < 1.00) return mix(c2, c3, (t - 0.66) / 0.34);
    return c4;
}

void main() {
    uint is_boundary = texture(u_boundary, v_texcoord).r;
    if (is_boundary != 0u) {
        frag_color = vec4(0.55, 0.55, 0.60, 1.0);
        return;
    }
    float density = texture(u_field, v_texcoord).r;
    float t = pow(clamp(density / u_max_value, 0.0, 1.0), u_gamma);
    frag_color = vec4(fire_colormap(t), 1.0);
}
)GLSL";

GLuint compile_shader(GLenum type, const char* src) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);

    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        fprintf(stderr, "Shader compile error: %s\n", log);
        exit(EXIT_FAILURE);
    }
    return shader;
}

GLuint link_program(GLuint vs, GLuint fs) {
    GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);

    GLint ok = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        fprintf(stderr, "Program link error: %s\n", log);
        exit(EXIT_FAILURE);
    }
    return program;
}

void glfw_error_callback(int error, const char* description) {
    fprintf(stderr, "GLFW error %d: %s\n", error, description);
}

}  // namespace

// Creates the window, GL context, shader, texture, and empty VAO.
// max_value/gamma control how dye density maps to brightness. Tune
// max_value to roughly the peak dye value the active scene injects.
bool init_live_view(int width, int height, const char* title) {
    glfwSetErrorCallback(glfw_error_callback);
    if (!glfwInit()) {
        fprintf(stderr, "Failed to initialize GLFW\n");
        return false;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    g_window = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!g_window) {
        fprintf(stderr, "Failed to create GLFW window\n");
        glfwTerminate();
        return false;
    }
    glfwMakeContextCurrent(g_window);
    glfwSwapInterval(1);  // vsync
    glfwSetKeyCallback(g_window, key_callback);

    glewExperimental = GL_TRUE;
    GLenum glew_status = glewInit();
    if (glew_status != GLEW_OK) {
        fprintf(stderr, "Failed to initialize GLEW: %s\n", glewGetErrorString(glew_status));
        return false;
    }

    GLuint vs = compile_shader(GL_VERTEX_SHADER, kVertexShaderSrc);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, kFragmentShaderSrc);
    g_program = link_program(vs, fs);
    glDeleteShader(vs);
    glDeleteShader(fs);
    g_uniform_max_value = glGetUniformLocation(g_program, "u_max_value");
    g_uniform_gamma = glGetUniformLocation(g_program, "u_gamma");
    glUseProgram(g_program);
    glUniform1i(glGetUniformLocation(g_program, "u_field"), 0);
    glUniform1i(glGetUniformLocation(g_program, "u_boundary"), 1);

    // Core profile requires a bound VAO even though the quad's vertices
    // are generated in the vertex shader from gl_VertexID.
    glGenVertexArrays(1, &g_vao);

    glGenTextures(1, &g_texture);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, g_texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, width, height, 0, GL_RED, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    // Not fatal if this fails: CUDA/GL interop isn't available on every
    // platform (WSL2 in particular), and render_dye_field falls back to
    // a host-buffer copy when g_dye_interop_available is false, so the
    // viewer still works, just without this particular speedup.
    cudaError_t interop_err = cudaGraphicsGLRegisterImage(
        &g_dye_resource, g_texture, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard);
    if (interop_err != cudaSuccess) {
        fprintf(stderr, "cudaGraphicsGLRegisterImage failed (%s), rendering will use a host-buffer copy instead.\n",
                cudaGetErrorString(interop_err));
        g_dye_resource = nullptr;
        g_dye_interop_available = false;
    } else {
        g_dye_interop_available = true;
    }

    // Boundary mask (walls, sphere, TUM logo), drawn as a flat overlay
    // color by the shader. One byte per pixel, 0 or 1. Uploaded only
    // when the boundary actually changes (scene load/reset), not every
    // frame, since it almost never changes between those events.
    // GL_R8UI (an integer format, sampled with usampler2D in the
    // shader) instead of the normalized GL_R8, so a raw byte value of
    // 1 reads back in the shader as exactly 1, not 1.0/255.0, see the
    // fragment shader's own comment for why that distinction matters
    // here specifically.
    glGenTextures(1, &g_boundary_texture);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, g_boundary_texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8UI, width, height, 0, GL_RED_INTEGER, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glViewport(0, 0, width, height);

    g_tex_width = width;
    g_tex_height = height;
    g_title_base = title;

    return true;
}

// The GLFWwindow*, for initializing an overlay (Dear ImGui) that needs
// to attach to the same window and GL context.
GLFWwindow* live_view_window() {
    return g_window;
}

// Uploads the boundary mask (host-side, row-major, width*height chars,
// 0 or nonzero) so obstacles are drawn. Call this once at startup and
// again whenever a scene switch or reset changes the boundary; it does
// not need to be called every frame.
void update_boundary_overlay(const char* h_boundary, int width, int height) {
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, g_boundary_texture);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RED_INTEGER, GL_UNSIGNED_BYTE, h_boundary);
}

// Resizes the window and both textures to a new simulation resolution.
// Call once right after resize_simulation() (scene_registry.cu) changes
// the actual grid size; the dye and boundary textures' contents are
// undefined until the next render_dye_field()/update_boundary_overlay()
// call, which the caller should do right after loading a scene at the
// new size.
void resize_live_view(int new_width, int new_height) {
    glfwSetWindowSize(g_window, new_width, new_height);

    // The CUDA/GL registration is tied to g_texture's current storage;
    // glTexImage2D below reallocates that storage, so the old
    // registration must be dropped first and a fresh one made against
    // the new storage, or the next render_dye_field's interop copy
    // would target freed/stale storage.
    if (g_dye_resource) {
        cudaGraphicsUnregisterResource(g_dye_resource);
        g_dye_resource = nullptr;
    }

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, g_texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, new_width, new_height, 0, GL_RED, GL_FLOAT, nullptr);

    // Only retry registration if it actually worked at startup: if the
    // platform doesn't support CUDA/GL interop at all (g_dye_interop_available
    // already false), it will fail again here every time, so skip the
    // repeated failing call and log spam.
    if (g_dye_interop_available) {
        cudaError_t interop_err = cudaGraphicsGLRegisterImage(
            &g_dye_resource, g_texture, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard);
        if (interop_err != cudaSuccess) {
            fprintf(stderr, "cudaGraphicsGLRegisterImage failed after resize (%s), falling back to a host-buffer copy.\n",
                    cudaGetErrorString(interop_err));
            g_dye_interop_available = false;
        }
    }

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, g_boundary_texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8UI, new_width, new_height, 0, GL_RED_INTEGER, GL_UNSIGNED_BYTE, nullptr);

    glViewport(0, 0, new_width, new_height);

    g_tex_width = new_width;
    g_tex_height = new_height;
}

bool live_view_should_close() {
    return g_window == nullptr || glfwWindowShouldClose(g_window);
}

// Runtime controls, read once per frame by main():
//   Esc            quit
//   Space          pause or resume the simulation
//   R              reset the current scene
//   B              toggle buoyancy on or off
//   T              toggle between dye and temperature view
//   1-9            switch to that scene number
bool live_view_paused() {
    return g_paused;
}

bool live_view_buoyancy_enabled() {
    return g_buoyancy_enabled;
}

bool live_view_show_temperature() {
    return g_show_temperature;
}

// Returns true exactly once per key press, then clears the request.
bool live_view_take_reset_request() {
    bool requested = g_reset_requested;
    g_reset_requested = false;
    return requested;
}

// Returns the requested scene number (1-9) once, then clears it back to
// -1 until the next number key press.
int live_view_take_scene_request() {
    int requested = g_scene_request;
    g_scene_request = -1;
    return requested;
}

// Returns +1, -1, or 0 (no request) to step to the next/previous scene,
// then clears it back to 0.
int live_view_take_scene_delta() {
    int delta = g_scene_delta;
    g_scene_delta = 0;
    return delta;
}

// Draws one frame of a scalar field (dye or temperature, whichever the
// caller passes, nothing here is dye-specific despite the name), read
// directly from device memory (a pitched width*height float array, as
// allocated by cudaMallocPitch in fields.cu) straight into the GL
// texture's own storage via CUDA/GL interop, no host buffer and no
// PCIe round trip through the CPU involved. `step` and steps/sec are
// shown in the window title, along with `status` (scene name, paused,
// buoyancy state, and so on), supplied by the caller since renderer.cu
// does not know about scenes. max_value/gamma tune the colormap; the
// defaults suit the ~100-unit dye scenes set up in simulation_types.cu,
// the caller passes different ones for the temperature view since it
// runs on a different scale (see main()'s render call).
void render_dye_field(const float* d_dye, size_t pitch_skalar, int width, int height, int step, const char* status,
                       float max_value, float gamma) {
    // Bound up front: needed as the glTexSubImage2D target in the
    // fallback branch below, and Dear ImGui's own draw calls (in
    // between frames) rebind whatever texture they need to unit 0, so
    // it needs reasserting here regardless of which branch runs.
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, g_texture);

    if (g_dye_interop_available) {
        // g_texture's storage is written directly, no host buffer and
        // no glTexSubImage2D involved.
        cudaGraphicsMapResources(1, &g_dye_resource, 0);
        cudaArray_t dye_array = nullptr;
        cudaGraphicsSubResourceGetMappedArray(&dye_array, g_dye_resource, 0, 0);
        cudaMemcpy2DToArray(dye_array, 0, 0, d_dye, pitch_skalar,
                             width * sizeof(float), height, cudaMemcpyDeviceToDevice);
        cudaGraphicsUnmapResources(1, &g_dye_resource, 0);
    } else {
        // Platforms without CUDA/GL interop (WSL2 in particular): copy
        // through a host buffer and glTexSubImage2D, the way this
        // always worked before interop was added. Reused/resized
        // lazily instead of every frame, sized to whatever the caller
        // is currently passing.
        static float* h_dye_fallback = nullptr;
        static int h_dye_fallback_count = 0;
        int needed = width * height;
        if (h_dye_fallback_count != needed) {
            delete[] h_dye_fallback;
            h_dye_fallback = new float[needed];
            h_dye_fallback_count = needed;
        }
        cudaMemcpy2D(h_dye_fallback, width * sizeof(float), d_dye, pitch_skalar,
                     width * sizeof(float), height, cudaMemcpyDeviceToHost);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RED, GL_FLOAT, h_dye_fallback);
    }

    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(g_program);
    glUniform1f(g_uniform_max_value, max_value);
    glUniform1f(g_uniform_gamma, gamma);
    glBindVertexArray(g_vao);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    // steps/sec is only recomputed twice a second, but the title itself
    // is rebuilt every frame so a pause, reset, or scene switch shows up
    // immediately instead of waiting for the next fps update.
    static double last_report_time = glfwGetTime();
    static int frames_since_report = 0;
    static double fps = 0.0;
    frames_since_report++;
    double now = glfwGetTime();
    if (now - last_report_time >= 0.5) {
        fps = frames_since_report / (now - last_report_time);
        last_report_time = now;
        frames_since_report = 0;
    }

    char title[256];
    snprintf(title, sizeof(title), "%s, step %d, %.1f steps/s, %s",
             g_title_base.c_str(), step, fps, status);
    glfwSetWindowTitle(g_window, title);
}

// Swaps buffers and polls input. Call once per frame, after
// render_dye_field() and after any overlay (Dear ImGui) has drawn on
// top of it, not from inside render_dye_field() itself, so an overlay
// gets a chance to render into the same frame first.
void present_frame() {
    glfwSwapBuffers(g_window);
    glfwPollEvents();
}

void shutdown_live_view() {
    if (g_dye_resource) {
        cudaGraphicsUnregisterResource(g_dye_resource);
        g_dye_resource = nullptr;
    }
    if (g_texture) glDeleteTextures(1, &g_texture);
    if (g_boundary_texture) glDeleteTextures(1, &g_boundary_texture);
    if (g_vao) glDeleteVertexArrays(1, &g_vao);
    if (g_program) glDeleteProgram(g_program);
    if (g_window) glfwDestroyWindow(g_window);
    glfwTerminate();
    g_window = nullptr;
}

// Live OpenGL viewer for the CUDA fluid simulation.
//
// Purpose: show the dye field directly in a window every step, instead of
// writing .dat/.bin snapshots to disk and turning them into a video with
// the Jupyter notebooks. The simulation itself (kernels.cu / helpers.cu)
// is untouched -- this file only takes a host-side float buffer each frame
// and draws it as a colormapped full-screen quad.
//
// Only compiled in when built with -DLIVE_VIEW (see README).

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

GLFWwindow* g_window = nullptr;
GLuint g_texture = 0;
GLuint g_program = 0;
GLuint g_vao = 0;
GLint  g_uniform_max_value = -1;
GLint  g_uniform_gamma = -1;
int    g_tex_width = 0;
int    g_tex_height = 0;
std::string g_title_base;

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
const char* kFragmentShaderSrc = R"GLSL(
#version 330 core
in vec2 v_texcoord;
out vec4 frag_color;
uniform sampler2D u_field;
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
// max_value/gamma control how dye density maps to brightness -- tune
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

    // Core profile requires a bound VAO even though the quad's vertices
    // are generated in the vertex shader from gl_VertexID.
    glGenVertexArrays(1, &g_vao);

    glGenTextures(1, &g_texture);
    glBindTexture(GL_TEXTURE_2D, g_texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, width, height, 0, GL_RED, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    g_tex_width = width;
    g_tex_height = height;
    g_title_base = title;

    return true;
}

bool live_view_should_close() {
    return g_window == nullptr || glfwWindowShouldClose(g_window);
}

// Uploads one frame of the dye field (host-side, row-major, width*height
// floats) and draws it. `step` and `sim_fps` are shown in the window title.
// max_value/gamma tune the colormap; defaults suit the ~100-unit dye
// scenes set up in fields.cu.
void render_dye_field(const float* h_data, int width, int height, int step,
                       float max_value = 100.0f, float gamma = 0.5f) {
    if (glfwGetKey(g_window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
        glfwSetWindowShouldClose(g_window, GLFW_TRUE);
    }

    glBindTexture(GL_TEXTURE_2D, g_texture);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RED, GL_FLOAT, h_data);

    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(g_program);
    glUniform1f(g_uniform_max_value, max_value);
    glUniform1f(g_uniform_gamma, gamma);
    glBindVertexArray(g_vao);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    // FPS/step counter in the title bar, refreshed twice a second.
    static double last_report_time = glfwGetTime();
    static int frames_since_report = 0;
    frames_since_report++;
    double now = glfwGetTime();
    if (now - last_report_time >= 0.5) {
        double fps = frames_since_report / (now - last_report_time);
        char title[256];
        snprintf(title, sizeof(title), "%s -- step %d -- %.1f steps/s",
                 g_title_base.c_str(), step, fps);
        glfwSetWindowTitle(g_window, title);
        last_report_time = now;
        frames_since_report = 0;
    }

    glfwSwapBuffers(g_window);
    glfwPollEvents();
}

void shutdown_live_view() {
    if (g_texture) glDeleteTextures(1, &g_texture);
    if (g_vao) glDeleteVertexArrays(1, &g_vao);
    if (g_program) glDeleteProgram(g_program);
    if (g_window) glfwDestroyWindow(g_window);
    glfwTerminate();
    g_window = nullptr;
}

// This project already loads OpenGL function pointers with GLEW
// (renderer.cu). Dear ImGui's OpenGL3 backend brings its own bundled
// loader by default, which would load the same functions a second
// time and can conflict with GLEW's. Including GLEW's header first and
// defining IMGUI_IMPL_OPENGL_LOADER_CUSTOM makes the backend use
// whatever loader is already active (GLEW, already initialized by the
// time this backend is used) instead of its own.
//
// The vendored imgui_impl_opengl3.cpp itself is left untouched, this
// shim just wraps it, so updating the vendored copy later does not
// require re-patching anything.
#include <GL/glew.h>
#define IMGUI_IMPL_OPENGL_LOADER_CUSTOM
#include "imgui/backends/imgui_impl_opengl3.cpp"

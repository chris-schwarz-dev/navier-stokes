#!/usr/bin/env bash
# Builds the live viewer with its parameter-control overlay.
#
# The overlay is built with Dear ImGui (vendored under third_party/imgui,
# see third_party/imgui/LICENSE.txt), which is plain C++, not CUDA, so
# it is compiled with g++ into its own object files and linked together
# with the nvcc-compiled src/simulation.cu at the end. A single nvcc
# command is no longer enough once more than one compiler is involved,
# that is what this script is for. The default (non-live) build is
# unaffected and stays a single plain nvcc command, see README.md.
#
# Run this from the repo root (it uses paths relative to it); the
# resulting ./simulation binary must also be run from the repo root,
# since it loads data/tum_logo_array.txt with a path relative to its
# own working directory, not to the binary's location.
#
# Usage: ./build_live.sh
#
# Vendored ImGui object files are cached under build/imgui/ since they
# rarely change; delete that directory to force a full rebuild (for
# example after updating the vendored ImGui version).
set -euo pipefail

SRC_DIR=src
IMGUI_DIR=third_party/imgui
BUILD_DIR=build/imgui
mkdir -p "$BUILD_DIR"

# Vendored library code: build once, cache the object file.
VENDORED_SOURCES=(
    "$IMGUI_DIR/imgui.cpp"
    "$IMGUI_DIR/imgui_draw.cpp"
    "$IMGUI_DIR/imgui_tables.cpp"
    "$IMGUI_DIR/imgui_widgets.cpp"
    "$IMGUI_DIR/backends/imgui_impl_glfw.cpp"
    "third_party/imgui_gl3_glew_shim.cpp"
)

VENDORED_OBJS=()
for src in "${VENDORED_SOURCES[@]}"; do
    obj="$BUILD_DIR/$(basename "${src%.cpp}").o"
    if [ ! -f "$obj" ]; then
        echo "compiling $src"
        g++ -O2 -c -I"$IMGUI_DIR" -I"$IMGUI_DIR/backends" "$src" -o "$obj"
    fi
    VENDORED_OBJS+=("$obj")
done

# Our own overlay code: small, always rebuild it fresh.
echo "compiling imgui_overlay.cpp"
g++ -O2 -c -I"$IMGUI_DIR" -I"$IMGUI_DIR/backends" "$SRC_DIR/imgui_overlay.cpp" -o "$BUILD_DIR/imgui_overlay.o"

echo "compiling simulation.cu (nvcc)"
nvcc -DLIVE_VIEW -I"$IMGUI_DIR" -I"$IMGUI_DIR/backends" -c "$SRC_DIR/simulation.cu" -o "$BUILD_DIR/simulation.o"

echo "linking"
nvcc -o simulation "$BUILD_DIR/simulation.o" "$BUILD_DIR/imgui_overlay.o" "${VENDORED_OBJS[@]}" -lGLEW -lglfw -lGL

echo "done: run with ./simulation"

# Build the CUDA fluid simulation.
#
#   make            headless benchmark binary  -> ./simulation
#   make live       live viewer with ImGui     -> ./simulation  (needs GLFW, GLEW, OpenGL)
#   make test       physics tests (tests/), runs them (the cavity test on the 33, 65 and 129 grids)
#   make cavity     the full lid-driven cavity study: 257 grid, iteration budget, time step (~3 min)
#   make clean
#
# Every .cu file is its own translation unit; the declarations live in the matching .cuh headers.
# Kernels are launched across files through those declarations, which needs no relocatable device
# code (-rdc): no __device__ function is called from another file.
#
# ARCH: native builds for the GPU in this machine; set e.g. ARCH=sm_86 to cross-build.

NVCC     ?= nvcc
CXX      ?= g++
ARCH     ?= native
NVFLAGS  ?= -O3 -arch=$(ARCH) -std=c++17 -lineinfo
CXXFLAGS ?= -O2

SRC      := src
BUILD    := build
IMGUI    := third_party/imgui

CORE     := skalar_fields vector_fields boundary kernels simulation_types wind_tunnel scene_registry fields helpers
CORE_OBJ := $(CORE:%=$(BUILD)/core/%.o)
HEADERS  := $(wildcard $(SRC)/*.cuh) $(SRC)/imgui_overlay.h

IMGUI_SRC := $(IMGUI)/imgui.cpp $(IMGUI)/imgui_draw.cpp $(IMGUI)/imgui_tables.cpp $(IMGUI)/imgui_widgets.cpp \
             $(IMGUI)/backends/imgui_impl_glfw.cpp third_party/imgui_gl3_glew_shim.cpp
IMGUI_OBJ := $(patsubst %.cpp,$(BUILD)/imgui/%.o,$(notdir $(IMGUI_SRC)))
IMGUI_INC := -I$(IMGUI) -I$(IMGUI)/backends

TESTS    := test_physics test_cavity
TEST_BIN := $(TESTS:%=$(BUILD)/tests/%)

.PHONY: all live test cavity clean
all: simulation

# core objects: identical for both builds
$(BUILD)/core/%.o: $(SRC)/%.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -c $< -o $@

# headless build
$(BUILD)/headless/simulation.o: $(SRC)/simulation.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -c $< -o $@

simulation: $(BUILD)/headless/simulation.o $(CORE_OBJ)
	$(NVCC) $(NVFLAGS) -o $@ $^

# live build: simulation.cu with -DLIVE_VIEW, the renderer, the overlay and vendored ImGui
$(BUILD)/live/simulation.o: $(SRC)/simulation.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -DLIVE_VIEW $(IMGUI_INC) -c $< -o $@

$(BUILD)/live/renderer.o: $(SRC)/renderer.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(BUILD)/live/imgui_overlay.o: $(SRC)/imgui_overlay.cpp $(SRC)/imgui_overlay.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(IMGUI_INC) -c $< -o $@

$(BUILD)/imgui/%.o:
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(IMGUI_INC) -c $(filter %/$*.cpp,$(IMGUI_SRC)) -o $@

live: $(BUILD)/live/simulation.o $(BUILD)/live/renderer.o $(BUILD)/live/imgui_overlay.o $(IMGUI_OBJ) $(CORE_OBJ)
	$(NVCC) $(NVFLAGS) -o simulation $^ -lGLEW -lglfw -lGL

# tests: each tests/<name>.cu is linked against the core objects (no main() from simulation.cu)
$(BUILD)/tests/%: tests/%.cu $(CORE_OBJ) $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -I$(SRC) -o $@ $< $(CORE_OBJ)

cavity: $(BUILD)/tests/test_cavity
	./$< --full

test: $(TEST_BIN)
	@for t in $(TEST_BIN); do echo "== $$t"; ./$$t || exit 1; done

clean:
	rm -rf $(BUILD) simulation

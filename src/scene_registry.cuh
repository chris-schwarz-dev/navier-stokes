// scene_registry.cuh - runtime scene switching for the live viewer and the tests.
#pragma once
#include "fields.cuh"

// The scene loaders take the whole field set; kept under its old name.
using SceneContext = Fields;

const int SCENE_COUNT = 10;

const char* scene_name(int scene_id);
void load_scene(SceneContext& c, int scene_id, int lines, float R, float2 vec);
void load_tum_logo_heat_source_scene(SceneContext& c);

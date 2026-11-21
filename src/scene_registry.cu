// Runtime scene switching for the live viewer: the scenes are the init_*_sim functions in simulation_types.cu;
// this file lets the viewer pick one at runtime (number keys). It does not touch the physics.

#include "scene_registry.cuh"
#include "simulation_types.cuh"
#include "wind_tunnel.cuh"
#include "skalar_fields.cuh"
#include "vector_fields.cuh"
#include "boundary.cuh"

const char* scene_name(int scene_id) {
    switch (scene_id) {
        case 1: return "lines around sphere in tube flow";
        case 2: return "sphere with upward force";
        case 3: return "sphere in tube flow";
        case 4: return "parallel lines in tube flow";
        case 5: return "TUM logo diffusion";
        case 6: return "TUM logo as obstacle in tube flow";
        case 7: return "TUM logo as heat source";
        case 8: return "wind tunnel: cylinder wake";
        case 9: return "wind tunnel: obstacle field";
        case 10: return "wind tunnel: NACA 2412 airfoil";
        default: return "unknown";
    }
}

void load_tum_logo_heat_source_scene(SceneContext& c);

// Resets all fields, then sets up the requested scene. lines, R, ox, oy
// and vec are the same scene parameters main() already defines; they
// are passed straight through to whichever init_*_sim function the
// scene needs.
void load_scene(SceneContext& c, int scene_id, int lines, float R, float2 vec) {
    reset_fields_to_default(c);

    int ox = -0.2 * c.width;
    int oy = 0;

    switch (scene_id) {
        case 1:
            init_lines_around_sphere_in_tube_flow_sim(c.dye, c.dye2, lines, c.u, c.u2, vec, c.boundary, R, ox, oy,
                                                        c.pitch_skalar, c.pitch_vector, c.pitch_boundary,
                                                        c.width, c.height, c.grid, c.block);
            break;
        case 2:
            init_sphere_force_sim(c.dye, c.dye2, c.f_field, 100.0f, R,
                                   c.pitch_skalar, c.pitch_vector, c.width, c.height, c.grid, c.block);
            break;
        case 3:
            init_sphere_in_tube_flow_sim(c.dye, c.dye2, c.u, c.u2, vec, R,
                                          c.pitch_skalar, c.pitch_vector, c.width, c.height, c.grid, c.block);
            break;
        case 4:
            init_lines_in_tube_flow_sim(c.dye, c.dye2, lines, c.u, c.u2, vec,
                                         c.pitch_skalar, c.pitch_vector, c.width, c.height, c.grid, c.block);
            break;
        case 5:
            init_tum_logo_diffusion_sim(c.dye, c.dye2, c.logo, c.scale,
                                         c.pitch_skalar, c.pitch_vector, c.pitch_logo, c.width, c.height, c.grid, c.block);
            break;
        case 6:
            init_tum_logo_object_sim(c.dye, c.dye2, lines, c.u, c.u2, vec, c.boundary, c.logo, c.scale,
                                      c.pitch_skalar, c.pitch_vector, c.pitch_boundary, c.pitch_logo,
                                      c.width, c.height, c.grid, c.block);
            break;
        case 7:
            load_tum_logo_heat_source_scene(c);
            break;
        case 8:
        case 9:
        case 10:
            init_tunnel_scene(scene_id, c.u, c.u2, c.boundary, vec.x,
                              c.pitch_vector, c.pitch_boundary, c.width, c.height, c.grid, c.block);
            break;
        default:
            break;
    }
}

// The TUM logo as a solid obstacle that heats the still fluid touching it (buoyant convection, no imposed flow).
// The logo outline goes into c.heat_source_boundary, separate from c.boundary (which holds the tube walls), so
// add_boundary_adjacent_heat heats only the logo. simulation_update_step re-applies it every step, which makes
// the logo a persistent source.
void load_tum_logo_heat_source_scene(SceneContext& c) {
    init_tum_logo_boundary<<<c.grid, c.block>>>(c.boundary, c.logo, c.scale, c.pitch_boundary, c.pitch_logo, c.width, c.height);
    init_tum_logo_boundary<<<c.grid, c.block>>>(c.heat_source_boundary, c.logo, c.scale, c.pitch_boundary, c.pitch_logo, c.width, c.height);
    c.heat_source_value = 300.0f;

    add_boundary_adjacent_heat<<<c.grid, c.block>>>(c.temp_field, c.heat_source_boundary, c.heat_source_value, c.pitch_skalar, c.pitch_boundary, c.width, c.height);
    // Seed some dye in the same halo too, so the buoyant plume the heat
    // drives is visible immediately rather than waiting for diffusion
    // to spread the heat itself; the temperature field can also be
    // viewed directly in the live viewer (t key), where this initial
    // dye puff is not needed to see the effect.
    add_boundary_adjacent_heat<<<c.grid, c.block>>>(c.dye, c.heat_source_boundary, 80.0f, c.pitch_skalar, c.pitch_boundary, c.width, c.height);
    add_boundary_adjacent_heat<<<c.grid, c.block>>>(c.dye2, c.heat_source_boundary, 80.0f, c.pitch_skalar, c.pitch_boundary, c.width, c.height);
}


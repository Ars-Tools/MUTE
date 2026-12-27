#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PSP_ROOM_MAX_RECEIVERS 16
#define PSP_ROOM_MAX_EMITTERS 32
#define PSP_ROOM_SCREEN_NY 5

typedef struct PSPRoom PSPRoom;
typedef struct {
    double width, length, height;       // m
    double walls, floor, ceiling;       // energy absorption
    double air;                        // dB/m
    double cardioid[PSP_ROOM_MAX_RECEIVERS]; // 0 omni .. 1 cardioid
    bool enabled;                      // enable reflected paths
} PSPRoomParams;

typedef struct {
    double position[3], direction[3];  // metres, outward axis
    double cardioid;
} PSPAcousticEmitter;

/// Optional 3D hinged reflector/occluder screen (e.g. grand or upright lid + case rim)
/// coupling instrument-nearfield geometry into geometrical room reflections and FDN ray injection.
typedef struct {
    double width_x_m;
    double length_y_m;
    double hinge_x_m;
    double hinge_y_m;
    double hinge_z_m;
    double origin_y_m;
    double open_angle_deg;      // 0 = closed .. 88 = wide open
    double reflectivity;        // 0 = transparent .. 1+ = rigid lacquered wood
    double case_rim_depth_m;    // >0 = horizontal case rim depth [m] below hinge_z_m
    double row_span_lo[PSP_ROOM_SCREEN_NY];
    double row_span_hi[PSP_ROOM_SCREEN_NY];
    int32_t hinge_axis;         // 0 = spine Y (horizontal), 1 = rear X (upright / square), 2 = front Z (upright grand)
    uint8_t enabled;            // 0 = no screen, non-zero = active
    uint8_t has_custom_planform;
    uint8_t _reserved[2];
} PSPRoomScreen;

typedef struct {
    double floor_center[3];            // m, Z up
    double speed_of_sound_m_s, air_density_kg_m3;
    double advance_seconds;             // common time origin shared with an external direct solver
    double mic_xyz_m[PSP_ROOM_MAX_RECEIVERS][3];
    double mic_axis[PSP_ROOM_MAX_RECEIVERS][3];
    PSPAcousticEmitter emitters[PSP_ROOM_MAX_EMITTERS];
    PSPRoomScreen screen;
    int32_t num_mics;
    bool include_direct;               // false when direct sound is already present
} PSPRoomGeometry;

// Counts are fixed at allocation. Only one serial producer calls prepare.
// Configure before the first render. Subsequent changes crossfade on the render thread.
PSPRoom *psp_room_create(double rate, int32_t emitter_count);
void psp_room_destroy(PSPRoom *room);
bool psp_room_prepare(PSPRoom *room, const PSPRoomParams *params, const PSPRoomGeometry *geometry);
void psp_room_reset(PSPRoom *room);
// Single consumer. Add to planar pressure [Pa] from frame-major volume acceleration [m³/s²].
// Channel stride is in doubles. Allows padded rows and variable block sizes.
void psp_room_render(PSPRoom *room, const double *acceleration, double *pressure,
                     int32_t stride, int32_t channels, int32_t frames);
#ifdef __cplusplus
}
#endif

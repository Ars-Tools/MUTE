#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PSP_ROOM_MAX_RECEIVERS 16
#define PSP_ROOM_MAX_EMITTERS 32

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

typedef struct {
    double floor_center[3];            // m, Z up
    double speed_of_sound_m_s, air_density_kg_m3;
    double advance_seconds;             // common time origin shared with an external direct solver
    double mic_xyz_m[PSP_ROOM_MAX_RECEIVERS][3];
    double mic_axis[PSP_ROOM_MAX_RECEIVERS][3];
    PSPAcousticEmitter emitters[PSP_ROOM_MAX_EMITTERS];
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

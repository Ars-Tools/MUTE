//
//  psp_screen_bem.h
//  MUTE — 3D Open-Space Complex-Frequency Helmholtz BEM & Zero-Latency Partitioned N-Mic Convolver
//
#ifndef MUTE_PSP_SCREEN_BEM_H
#define MUTE_PSP_SCREEN_BEM_H

#include <Accelerate/Accelerate.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

#define PSP_BEM_MAX_ZONES 8
#define PSP_BEM_MAX_MICS 16
#define PSP_BEM_FIR_LEN 256
#define PSP_BEM_MAX_FIR_LEN 4096
#define PSP_BEM_PART_LEN 64
#define PSP_BEM_MAX_PARTS (PSP_BEM_MAX_FIR_LEN / PSP_BEM_PART_LEN)
#define PSP_BEM_SCREEN_NX 6
#define PSP_BEM_SCREEN_NY 5
#define PSP_BEM_NUM_PANELS (PSP_BEM_SCREEN_NX * PSP_BEM_SCREEN_NY)

typedef enum {
    PSP_BEM_HINGE_SPINE_Y  = 0, ///< Horizontal grand lid hinged along spine Y at (hinge_x_m, y, hinge_z_m), opening across +X/+Z
    PSP_BEM_HINGE_REAR_X   = 1, ///< Rear X-hinged lid at (x, hinge_y_m, hinge_z_m), opening toward -Y/+Z (upright top or square table)
    PSP_BEM_HINGE_FRONT_Z  = 2, ///< Vertical wing door hinged along Z at (hinge_x_m, hinge_y_m, z), opening forward toward +X/-Y
    PSP_BEM_HINGE_LOUVER_X = 3  ///< Venetian-swell horizontal louver slats in (x, hinge_y_m, hinge_z_m + v), each tilting in-place around X
} PSPBEMHingeAxis;

/// Instrument-agnostic SI acoustic & geometric parameters for 3D open-space BEM diffraction/reflection
typedef struct {
    double screen_width_x_m;    ///< Hinged open screen width along X (or rotated X) [m]
    double screen_length_y_m;   ///< Hinged open screen length along Y (or forward depth from rear X hinge) [m]
    double hinge_z_m;           ///< Screen hinge / rim elevation z [m]
    double open_angle_deg;      ///< Opening angle [deg] (0 = closed .. 88 = wide open)

    double air_density_kg_m3;   ///< Ambient air density rho_0 [kg/m^3] (~1.204 kg/m^3)
    double speed_of_sound_m_s;  ///< Speed of sound c_0 [m/s] (~343.0 m/s)

    int32_t num_mics;                               ///< Active omnidirectional receivers [1 .. PSP_BEM_MAX_MICS]
    double mic_xyz_m[PSP_BEM_MAX_MICS][3];          ///< 3D receiver coordinates [x, y, z] [m]

    /* Real-time zero-latency controllable inner surface properties (no BEM re-solve needed) */
    double reflectivity;        ///< Inner-face specular reflection gain [0.0 = absorptive .. 1.0+ = rigid lacquer]
    double surface_brightness;  ///< Inner-face high-frequency sheen [0.0 = matte .. 1.0 = bright lacquer]

    /* Optional 3D perimeter case rim depth below hinge_z_m [m] (0.0 = open screen in free space) */
    double case_rim_depth_m;

    /* Optional 3D hinge axis, world origin offsets, soundboard baffle radius, and curved/tapered lateral spans */
    int32_t hinge_axis;                     ///< `PSPBEMHingeAxis` (0 = spine Y [default], 1 = rear X, 2 = front vertical Z)
    double hinge_x_m;                       ///< Spine hinge X coordinate [m] (default 0.0)
    double hinge_y_m;                       ///< Rear top hinge Y coordinate [m] when `hinge_axis == 1`
    double screen_origin_y_m;               ///< Front Y coordinate [m] of screen when `hinge_axis == 0` (default 0.0)
    double baffle_radius_m;                 ///< Equivalent soundboard dipole radius [m] (0.0 = derive from screen area)
    bool has_custom_planform;               ///< When true, `row_span_lo/hi` define normalized [0..1] width bounds per row
    double row_span_lo[PSP_BEM_SCREEN_NY];  ///< Lower lateral fraction [0..1] for row `0 .. PSP_BEM_SCREEN_NY-1`
    double row_span_hi[PSP_BEM_SCREEN_NY];  ///< Upper lateral fraction [0..1] for row `0 .. PSP_BEM_SCREEN_NY-1`
} PSPScreenBEMParamsSI;

/// Real-time M-zone-to-N-mic causal CQ-BEM convolver (64-tap direct head + 128-pt overlap-save FDL tail)
typedef struct {
    PSPScreenBEMParamsSI si;
    int32_t num_zones;          ///< Active acoustic source zones [1 .. PSP_BEM_MAX_ZONES]
    double fs_out;
    int32_t fir_len;            ///< Active causal FIR length (1024 @ 48k, 2048 @ 96k, 4096 @ 192k)
    int32_t num_parts;          ///< Active 64-sample partitions (fir_len / PSP_BEM_PART_LEN)

    FFTSetupD _Nullable fft_setup;
    vDSP_Length fft_log2n;
    FFTSetupD _Nullable part_fft_setup;

    double * _Nullable tail_spec;
    uint8_t * _Nullable tail_active;
    size_t tail_spec_elems;
    size_t tail_active_elems;

    /* Reversed 256-tap preview kernels [Pa / (m^3/s^2)] = [kg / m^4] for diagnostics inspection */
    double fir_direct_rev[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS][PSP_BEM_FIR_LEN] __attribute__((aligned(16)));
    double fir_refl_rev[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS][PSP_BEM_FIR_LEN] __attribute__((aligned(16)));

    /* Zero-latency 64-tap head kernels (reversed for contiguous vDSP_convD) & non-zero support */
    double head_dir_rev[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS][PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double head_refl_rev[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS][PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    int32_t dir_offset[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS];
    int32_t dir_len[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS];
    int32_t refl_offset[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS];
    int32_t refl_len[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS];

    /* Sample-boundary-invariant head histories & uniform partitioned frequency-domain delay line (FDL) */
    double head_hist_dir[PSP_BEM_MAX_ZONES][2 * PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double head_hist_refl[PSP_BEM_MAX_ZONES][2 * PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double block_prev_dir[PSP_BEM_MAX_ZONES][PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double block_cur_dir[PSP_BEM_MAX_ZONES][PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double block_prev_refl[PSP_BEM_MAX_ZONES][PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double block_cur_refl[PSP_BEM_MAX_ZONES][PSP_BEM_PART_LEN] __attribute__((aligned(16)));

    double fdl_dir_re[PSP_BEM_MAX_PARTS][PSP_BEM_MAX_ZONES][PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double fdl_dir_im[PSP_BEM_MAX_PARTS][PSP_BEM_MAX_ZONES][PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double fdl_refl_re[PSP_BEM_MAX_PARTS][PSP_BEM_MAX_ZONES][PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double fdl_refl_im[PSP_BEM_MAX_PARTS][PSP_BEM_MAX_ZONES][PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double tail_out[PSP_BEM_MAX_MICS][PSP_BEM_PART_LEN] __attribute__((aligned(16)));

    int32_t in_cursor;
    int32_t fdl_head;

    double refl_lp_state[PSP_BEM_MAX_ZONES];
    double refl_cur;
    double refl_step;
    double refl_lp_coeff;

    double dc_x[PSP_BEM_MAX_MICS];
    double dc_y[PSP_BEM_MAX_MICS];
} PSPScreenBEM;

/// Initialize 3D open-space BEM engine, allocate FFT setups, and solve initial causal FIRs via LAPACK `zgesv_`
bool psp_screen_bem_init(PSPScreenBEM *bem,
                         const PSPScreenBEMParamsSI *params,
                         int32_t num_zones,
                         const double (*zone_centers_xyz_m)[3],
                         double fs_out);

/// Load externally synthesized causal FIR pairs `(h_dir, h_refl)` of shape `[num_zones][num_mics][fir_len]`
/// (row-major: `((z * num_mics + m) * fir_len + n)`) into the zero-latency 64-tap head + 128-pt overlap-save
/// FDL partitioned convolver. `fir_len` must be a power of two in `[64, PSP_BEM_MAX_FIR_LEN]`.
bool psp_screen_bem_load_firs(PSPScreenBEM *bem,
                              int32_t num_zones,
                              int32_t num_mics,
                              int32_t fir_len,
                              double fs_out,
                              double reflectivity,
                              double brightness,
                              const double *h_dir,
                              const double *h_refl);

/// Clone a solved `PSPScreenBEM` into a second double-buffer slot with independent FFT & partition storage
bool psp_screen_bem_clone_slot(const PSPScreenBEM *src, PSPScreenBEM *dst);

/// Copy real-time FIR/FDL delay-line and filter states from `src` to `dst` before an audio-thread crossfade
void psp_screen_bem_copy_runtime_state(const PSPScreenBEM *src, PSPScreenBEM *dst);

/// Release FFT and partition spectrum resources owned by `bem`
void psp_screen_bem_destroy(PSPScreenBEM *bem);

/// Re-solve full-band phase-extracted 3D Helmholtz CQ-BEM via LAPACK `zgesv_`
bool psp_screen_bem_solve_firs(PSPScreenBEM *bem,
                               const double (*zone_centers_xyz_m)[3]);

/// Zero-latency real-time control of inner screen reflectivity & surface brightness
void psp_screen_bem_set_surface_character(PSPScreenBEM *bem,
                                          double reflectivity_0_to_1,
                                          double brightness_0_to_1,
                                          int32_t subvector_frames);

/// Clear FIR/FDL history and DC-blocking filter states
void psp_screen_bem_reset_state(PSPScreenBEM *bem);

/// Sample-boundary-invariant M-zone-to-N-mic BEM convolution (`frame_count <= 32`)
void psp_screen_bem_step_block_multich(PSPScreenBEM *bem,
                                       const double *zone_vol_accel_block,
                                       double out_pressures_Pa[_Nonnull PSP_BEM_MAX_MICS][32],
                                       int32_t num_mics,
                                       int32_t frame_count);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_SCREEN_BEM_H */

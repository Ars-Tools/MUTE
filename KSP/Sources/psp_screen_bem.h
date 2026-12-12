//
//  psp_screen_bem.h
//  MUTE — Generic 3D Phase-Extracted Open-Screen Helmholtz BEM & Arbitrary N-Mic FIR Convolver
//
#ifndef MUTE_PSP_SCREEN_BEM_H
#define MUTE_PSP_SCREEN_BEM_H

#include <Accelerate/Accelerate.h>
#include <stdbool.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

#define PSP_BEM_MAX_ZONES 8
#define PSP_BEM_MAX_MICS 16
#define PSP_BEM_FIR_LEN 256
#define PSP_BEM_SCREEN_NX 6
#define PSP_BEM_SCREEN_NY 5
#define PSP_BEM_NUM_PANELS (PSP_BEM_SCREEN_NX * PSP_BEM_SCREEN_NY)

/// Instrument-agnostic SI acoustic & geometric parameters for 3D open-screen BEM diffraction/reflection
typedef struct {
    double screen_width_x_m;    ///< Hinged open screen width along rotated X [m]
    double screen_length_y_m;   ///< Hinged open screen length along Y [m]
    double hinge_z_m;           ///< Screen hinge / rim elevation z [m]
    double open_angle_deg;      ///< Opening angle [deg] (0 = closed .. 88 = wide open)

    double air_density_kg_m3;   ///< Ambient air density rho_0 [kg/m^3] (~1.204 kg/m^3)
    double speed_of_sound_m_s;  ///< Speed of sound c_0 [m/s] (~343.0 m/s)

    int32_t num_mics;                               ///< Active omnidirectional receivers [1 .. PSP_BEM_MAX_MICS]
    double mic_xyz_m[PSP_BEM_MAX_MICS][3];          ///< 3D receiver coordinates [x, y, z] [m]

    /* Real-time zero-latency controllable inner surface properties (no BEM re-solve needed) */
    double reflectivity;        ///< Specular reflection gain [0.0 = absorptive .. 1.0+ = specular]
    double surface_brightness;  ///< High-frequency sheen [0.0 = matte .. 1.0 = bright lacquer]
} PSPScreenBEMParamsSI;

/// Real-time M-zone-to-N-mic BEM FIR convolver with Direct / Screen-Reflection decomposition
typedef struct {
    PSPScreenBEMParamsSI si;
    int32_t num_zones;          ///< Active acoustic source zones [1 .. PSP_BEM_MAX_ZONES]
    double fs_out;
    FFTSetupD _Nullable fft_setup;
    vDSP_Length fft_log2n;
    double ifft_win_scale[PSP_BEM_FIR_LEN] __attribute__((aligned(16)));

    /* Reversed FIR kernels [Pa / (m^3/s^2)] = [kg / m^4] for contiguous vDSP_convD */
    double fir_direct_rev[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS][PSP_BEM_FIR_LEN] __attribute__((aligned(16)));
    double fir_refl_rev[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS][PSP_BEM_FIR_LEN] __attribute__((aligned(16)));

    /* Contiguous sliding history buffers (length 2 * FIR_LEN) */
    double hist_direct[PSP_BEM_MAX_ZONES][2 * PSP_BEM_FIR_LEN] __attribute__((aligned(16)));
    double hist_refl_filt[PSP_BEM_MAX_ZONES][2 * PSP_BEM_FIR_LEN] __attribute__((aligned(16)));
    int32_t write_pos;

    double refl_lp_state[PSP_BEM_MAX_ZONES];
    double refl_cur;
    double refl_step;
    double refl_lp_coeff;

    double dc_x[PSP_BEM_MAX_MICS];
    double dc_y[PSP_BEM_MAX_MICS];
} PSPScreenBEM;

/// Initialize 3D open-screen BEM engine, allocate `FFTSetupD`, and solve initial transfer FIRs via LAPACK `zgesv_`
bool psp_screen_bem_init(PSPScreenBEM *bem,
                         const PSPScreenBEMParamsSI *params,
                         int32_t num_zones,
                         const double (*zone_centers_xyz_m)[3],
                         double fs_out);

/// Clone a solved `PSPScreenBEM` into a second double-buffer slot with its own independent `FFTSetupD`
bool psp_screen_bem_clone_slot(const PSPScreenBEM *src, PSPScreenBEM *dst);

/// Copy real-time FIR delay-line and filter states from `src` to `dst` before an audio-thread crossfade
void psp_screen_bem_copy_runtime_state(const PSPScreenBEM *src, PSPScreenBEM *dst);

/// Release `FFTSetupD` resources owned by `bem`
void psp_screen_bem_destroy(PSPScreenBEM *bem);

/// Re-solve full-band phase-extracted 3D Helmholtz open-screen BEM via LAPACK `zgesv_`
bool psp_screen_bem_solve_firs(PSPScreenBEM *bem,
                               const double (*zone_centers_xyz_m)[3]);

/// Zero-latency real-time control of inner screen reflectivity & surface brightness
void psp_screen_bem_set_surface_character(PSPScreenBEM *bem,
                                          double reflectivity_0_to_1,
                                          double brightness_0_to_1,
                                          int32_t subvector_frames);

/// Clear FIR history and DC-blocking filter states
void psp_screen_bem_reset_state(PSPScreenBEM *bem);

/// Block-vectorized M-zone-to-N-mic BEM FIR convolution via `vDSP_convD` (`frame_count <= 32`)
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

//
//  psp_rt_kernels.h
//  MUTE.Acoustica — Real-Time C11 Kernels for StiffString, NonlinearMembraneShellBank,
//                   VibroAcousticBody, Ambisonic Decode/Rotation, HybridRoom3D LR4,
//                   CoupledSubEnclosure & EmitterCluster
//

#ifndef MUTE_PSP_RT_KERNELS_H
#define MUTE_PSP_RT_KERNELS_H

#include <stdint.h>
#include <stdbool.h>
#include <simd/simd.h>
#include "psp_stiff_string.h"

// MARK: - 1. StiffStringVoice Block Kernel

void psp_stiff_string_step_voice_block(
    PSPModalString * __nonnull strings,
    int32_t                    unison_count,
    double         * __nonnull hammer_pos_m,
    double         * __nonnull hammer_vel_mps,
    bool           * __nonnull is_hammer_active,
    double                     hammer_mass_kg,
    double                     hammer_k_total,
    double                     hammer_p,
    double                     hammer_hysteresis,
    double                     unison_coupling,
    double                     dt,
    double         * __nonnull out_bridge_forces,
    intptr_t                   frames
);

// MARK: - 2. NonlinearMembraneShellBank (Berger Rank-1 Sherman-Morrison)

double psp_nonlinear_shell_energy(
    double const * __nonnull slab,
    intptr_t                 mode_count
);

void psp_nonlinear_shell_step_sample(
    double       * __nonnull slab,
    intptr_t                 mode_count,
    intptr_t                 port_count,
    intptr_t                 zone_count,
    intptr_t                 phi_offset,
    intptr_t                 zone_offset,
    double                   dt,
    double                   sample_rate,
    double                   sqrt_berger_alpha,
    double const * __nullable port_forces,
    double       * __nullable port_velocities,
    double       * __nullable zone_volume_accels
);

void psp_nonlinear_shell_step_block(
    double       * __nonnull slab,
    intptr_t                 mode_count,
    intptr_t                 port_count,
    intptr_t                 zone_count,
    intptr_t                 phi_offset,
    intptr_t                 zone_offset,
    double                   dt,
    double                   sample_rate,
    double                   sqrt_berger_alpha,
    double const * __nullable port_forces,
    double       * __nullable port_velocities,
    double       * __nullable zone_volume_accels,
    intptr_t                 frames
);

void psp_nonlinear_shell_prepare_contact_mobility(
    double       * __nonnull slab,
    intptr_t                 mode_count,
    intptr_t                 port_count,
    intptr_t                 phi_offset,
    intptr_t                 port_scratch_offset,
    intptr_t                 port_index,
    double                   dt,
    double                   sample_rate,
    double                   sqrt_berger_alpha,
    double const * __nullable external_forces,
    double       * __nonnull out_free_velocity,
    double       * __nonnull out_mobility_g
);

// MARK: - 3. VibroAcousticBody (Exact Schur-Complement Structural + Cavity + Modulatable Apertures)

typedef struct {
    intptr_t structural_mode_count;
    intptr_t cavity_mode_count;
    intptr_t aperture_count;
    intptr_t port_count;
    intptr_t structural_zone_count;
    double   dt;
    double   sample_rate;
    double   air_density;
    double   cavity_compliance;
    double   slew_coeff;
    intptr_t s_q_off;
    intptr_t s_v_off;
    intptr_t s_warp_sq_off;
    intptr_t s_inv_d_off;
    intptr_t s_f_scratch_off;
    intptr_t s_v0_scratch_off;
    intptr_t s_a_scratch_off;
    intptr_t c_eta_off;
    intptr_t c_pi_off;
    intptr_t c_warp_sq_off;
    intptr_t ap_xi_off;
    intptr_t ap_alpha_cur_off;
    intptr_t ap_alpha_target_off;
    intptr_t ap_area_off;
    intptr_t ap_neck_off;
    intptr_t ap_flange_off;
    intptr_t ap_base_nu_off;
    intptr_t ap_rad_coeff_off;
    intptr_t ap_res_inert_off;
    intptr_t ap_gamma_scratch_off;
    intptr_t ap_inv_d_scratch_off;
    intptr_t ap_xi0_scratch_off;
    intptr_t phi_port_off;
    intptr_t zone_area_off;
    intptr_t c_mat_off;
    intptr_t psi_hole_off;
    intptr_t s_struct_off;
    intptr_t a_cav_scratch_off;
    intptr_t r_cav_scratch_off;
    intptr_t pi_bar_scratch_off;
} PSPVibroAcousticLayout;

double psp_vibroacoustic_body_energy(
    double const * __nonnull slab,
    PSPVibroAcousticLayout const * __nonnull layout
);

void psp_vibroacoustic_body_step_sample(
    double       * __nonnull slab,
    PSPVibroAcousticLayout const * __nonnull layout,
    double const * __nullable port_forces,
    double const * __nullable aperture_ext_pressures,
    double                    internal_volume_velocity,
    double       * __nullable port_velocities,
    double       * __nullable zone_volume_accels,
    double       * __nullable aperture_volume_accels
);

void psp_vibroacoustic_body_step_block(
    double       * __nonnull slab,
    PSPVibroAcousticLayout const * __nonnull layout,
    double const * __nullable port_forces,
    double const * __nullable aperture_ext_pressures,
    double       * __nullable port_velocities,
    double       * __nullable zone_volume_accels,
    double       * __nullable aperture_volume_accels,
    intptr_t                  frames
);

// MARK: - 4. Ambisonics Planar Decode & Lock-Free Rotator Block Kernel

void psp_ambisonic_decode_planar(
    double const * __nonnull ambisonics_planar,
    intptr_t                 ambisonic_stride,
    double       * __nonnull output_planar,
    intptr_t                 output_stride,
    intptr_t                 frames,
    double const * __nonnull decoder_matrix,
    intptr_t                 receiver_count,
    intptr_t                 channel_count,
    bool                     accumulate
);

void psp_ambisonic_rotator_process(
    double       * __nonnull slab,
    intptr_t                 block_element_count,
    intptr_t                 max_degree,
    intptr_t                 channel_count,
    intptr_t                 crossfade_samples,
    intptr_t                 current_slot,
    intptr_t                 previous_slot,
    intptr_t     * __nonnull fade_remaining,
    intptr_t     * __nonnull out_released_slot, // -1 if none released
    double const * __nonnull input_planar,
    intptr_t                 input_stride,
    double       * __nonnull output_planar,
    intptr_t                 output_stride,
    intptr_t                 frames,
    bool                     transpose
);

// MARK: - 5. HybridRoom3D Division-Last LR4 Crossover, CoupledSubEnclosure & EmitterCluster

/// Division-by-`a0`-last 2-stage cascaded biquad (LR4) over interleaved `[frames × channels]` stream.
/// `state` holds `4 * channels` doubles (`[x1_a, x2_a, y1_a, y2_a]` + `[x1_b, x2_b, y1_b, y2_b]` -> `8 * channels`).
void psp_hybrid_lr4_interleaved_step(
    double const * __nonnull b_raw,   // [3]: b0, b1, b2
    double const * __nonnull a_raw,   // [3]: a0, a1, a2 (unnormalized; divides by a0 LAST!)
    double       * __nonnull state8,  // [8 * channels] DF-I state
    double const * __nonnull input_interleaved,
    double       * __nonnull output_interleaved,
    intptr_t                 channels,
    intptr_t                 frames
);

/// Offline raised-cosine tail taper + division-by-`a0`-last 2-stage LR4 lowpass on a contiguous FIR row.
void psp_hybrid_taper_and_lr4_fir(
    double const * __nonnull b_raw,   // [3]
    double const * __nonnull a_raw,   // [3]
    double       * __nonnull fir,     // [fir_len]
    intptr_t                 fir_len,
    intptr_t                 taper_start,
    intptr_t                 taper_len
);

void psp_coupled_sub_enclosure_process(
    double       * __nonnull slab,
    int32_t const * __nonnull line_lengths,
    int32_t      * __nonnull write_pos8,
    double       * __nonnull cur_opening,
    double                   last_target_opening,
    double                   step_opening,
    intptr_t     * __nonnull slew_remaining,
    intptr_t                 channel_count,
    intptr_t                 delay_capacity,
    double                   sample_rate,
    double                   closed_transmission,
    double                   closed_cutoff_hz,
    double                   open_cutoff_hz,
    double                   diffuse_bleed,
    double const * __nonnull input_interleaved,
    double       * __nonnull output_interleaved,
    intptr_t                 frames
);

void psp_emitter_cluster_project_interleaved(
    double const  * __nonnull voices_interleaved,
    double        * __nonnull anchors_interleaved,
    int32_t const * __nonnull indices,
    double const  * __nonnull weights,
    intptr_t                  voice_count,
    intptr_t                  anchor_count,
    intptr_t                  max_anchors_per_voice,
    intptr_t                  frames,
    bool                      accumulate
);

void psp_emitter_cluster_project_planar(
    double const  * __nonnull voices_planar,
    intptr_t                  voice_stride,
    double        * __nonnull anchors_interleaved,
    int32_t const * __nonnull indices,
    double const  * __nonnull weights,
    intptr_t                  voice_count,
    intptr_t                  anchor_count,
    intptr_t                  max_anchors_per_voice,
    intptr_t                  frames,
    bool                      accumulate
);

/// Jot 1-pole DC/Nyquist shelf filter on dual `(dc_impulse, hf_impulse)` sequences for offline Ambisonic IR synthesis.
void psp_jot_shelf_filter_ir(
    double const * __nonnull dc_impulse,
    double const * __nonnull hf_impulse,
    double                   pole,
    double       * __nonnull output,
    intptr_t                 frames
);

#endif /* MUTE_PSP_RT_KERNELS_H */

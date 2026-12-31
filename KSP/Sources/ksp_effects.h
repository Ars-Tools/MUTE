//
//  ksp_effects.h
//  MUTE.KSP — Reusable C11 Audio Effect Block Kernels (Dynamics, Hermite Mod-Delay, Allpass Phaser, Schroeder Reverb)
//

#ifndef MUTE_KSP_EFFECTS_H
#define MUTE_KSP_EFFECTS_H

#include <stdint.h>
#include <stdbool.h>
#include <simd/simd.h>

// MARK: - 1. 1-Pole Asymmetric Attack/Release Envelope + Soft-Knee Compressor/Expander Gain Computer

void ksp_dynamics_envelope_gain_f64(
    double const * __nonnull input_abs_or_sq,
    double       * __nonnull gain_out,
    double       * __nonnull env_state,
    intptr_t                 frames,
    double                   attack_coeff,
    double                   release_coeff,
    double                   threshold_db,
    double                   ratio,
    double                   knee_width_db,
    double                   makeup_linear,
    bool                     is_squared_input
);

void ksp_dynamics_envelope_gain_f32(
    float const * __nonnull input_abs_or_sq,
    float       * __nonnull gain_out,
    float       * __nonnull env_state,
    intptr_t                frames,
    float                   attack_coeff,
    float                   release_coeff,
    float                   threshold_db,
    float                   ratio,
    float                   knee_width_db,
    float                   makeup_linear,
    bool                    is_squared_input
);

__attribute__((overloadable, always_inline)) static inline
void ksp_dynamics_envelope_gain(
    double const * __nonnull x, double * __nonnull g, double * __nonnull env, intptr_t n,
    double att, double rel, double thr_db, double ratio, double knee_db, double makeup, bool sq
) {
    ksp_dynamics_envelope_gain_f64(x, g, env, n, att, rel, thr_db, ratio, knee_db, makeup, sq);
}

__attribute__((overloadable, always_inline)) static inline
void ksp_dynamics_envelope_gain(
    float const * __nonnull x, float * __nonnull g, float * __nonnull env, intptr_t n,
    float att, float rel, float thr_db, float ratio, float knee_db, float makeup, bool sq
) {
    ksp_dynamics_envelope_gain_f32(x, g, env, n, att, rel, thr_db, ratio, knee_db, makeup, sq);
}

// MARK: - 2. Modulated Circular Fractional-Delay Line (4-Point Cubic Hermite + Soft-Clipped Feedback)

void ksp_mod_delay_hermite_f64(
    double const * __nonnull input,
    double const * __nonnull delay_samples,
    intptr_t                 delay_stride,
    double       * __nonnull output,
    double       * __nonnull ring_buffer,
    intptr_t                 ring_length,
    intptr_t     * __nonnull write_index,
    intptr_t                 frames,
    double                   feedback,
    double                   dry_gain,
    double                   wet_gain,
    bool                     tanh_saturate_feedback
);

void ksp_mod_delay_hermite_f32(
    float const * __nonnull input,
    float const * __nonnull delay_samples,
    intptr_t                delay_stride,
    float       * __nonnull output,
    float       * __nonnull ring_buffer,
    intptr_t                ring_length,
    intptr_t    * __nonnull write_index,
    intptr_t                frames,
    float                   feedback,
    float                   dry_gain,
    float                   wet_gain,
    bool                    tanh_saturate_feedback
);

__attribute__((overloadable, always_inline)) static inline
void ksp_mod_delay_hermite(
    double const * __nonnull x, double const * __nonnull dly, intptr_t dly_inc,
    double * __nonnull y, double * __nonnull ring, intptr_t cap, intptr_t * __nonnull widx,
    intptr_t n, double fb, double dry, double wet, bool sat
) {
    ksp_mod_delay_hermite_f64(x, dly, dly_inc, y, ring, cap, widx, n, fb, dry, wet, sat);
}

__attribute__((overloadable, always_inline)) static inline
void ksp_mod_delay_hermite(
    float const * __nonnull x, float const * __nonnull dly, intptr_t dly_inc,
    float * __nonnull y, float * __nonnull ring, intptr_t cap, intptr_t * __nonnull widx,
    intptr_t n, float fb, float dry, float wet, bool sat
) {
    ksp_mod_delay_hermite_f32(x, dly, dly_inc, y, ring, cap, widx, n, fb, dry, wet, sat);
}

// MARK: - 3. N-Stage 1st-Order Allpass Phaser with 1-Sample Outer Feedback (Strict Division-by-`a0`-Last!)
// Per-stage recurrence: `y_s = (b0 * u + b1 * x1_s - a1 * y1_s) / a0` (`b0 = a1_raw`, `b1 = a0_raw`).

void ksp_phaser_allpass_1fb_f64(
    double const * __nonnull input,
    double const * __nonnull a0_per_frame, // stride `a_stride` (0 for block-constant, 1 for audio-rate)
    double const * __nonnull a1_per_frame, // stride `a_stride`
    intptr_t                 a_stride,
    double       * __nonnull output,
    simd_double2 * __nonnull stage_states, // [num_stages] `{x1, y1}`
    double       * __nonnull feedback_state,
    intptr_t                 num_stages,
    intptr_t                 frames,
    double                   feedback,
    double                   dry_gain,
    double                   wet_gain
);

void ksp_phaser_allpass_1fb_f32(
    float const * __nonnull input,
    float const * __nonnull a0_per_frame,
    float const * __nonnull a1_per_frame,
    intptr_t                a_stride,
    float       * __nonnull output,
    simd_float2 * __nonnull stage_states,
    float       * __nonnull feedback_state,
    intptr_t                num_stages,
    intptr_t                frames,
    float                   feedback,
    float                   dry_gain,
    float                   wet_gain
);

__attribute__((overloadable, always_inline)) static inline
void ksp_phaser_allpass_1fb(
    double const * __nonnull x, double const * __nonnull a0, double const * __nonnull a1, intptr_t a_inc,
    double * __nonnull y, simd_double2 * __nonnull st, double * __nonnull fb_st,
    intptr_t stages, intptr_t n, double fb, double dry, double wet
) {
    ksp_phaser_allpass_1fb_f64(x, a0, a1, a_inc, y, st, fb_st, stages, n, fb, dry, wet);
}

__attribute__((overloadable, always_inline)) static inline
void ksp_phaser_allpass_1fb(
    float const * __nonnull x, float const * __nonnull a0, float const * __nonnull a1, intptr_t a_inc,
    float * __nonnull y, simd_float2 * __nonnull st, float * __nonnull fb_st,
    intptr_t stages, intptr_t n, float fb, float dry, float wet
) {
    ksp_phaser_allpass_1fb_f32(x, a0, a1, a_inc, y, st, fb_st, stages, n, fb, dry, wet);
}

// MARK: - 4. Moorer Parallel Damped-Comb + True Schroeder Allpass Reverb Tank
// Schroeder allpass exact difference equation: `w_in = x + g * buf_out; y = -g * w_in + buf_out`.

void ksp_schroeder_reverb_tank_f64(
    double const * __nonnull input,
    double       * __nonnull output,
    double       * __nonnull comb_buffers,    // [num_combs * comb_stride]
    intptr_t                 comb_stride,
    intptr_t const * __nonnull comb_lengths,  // [num_combs]
    intptr_t     * __nonnull comb_indices,    // [num_combs]
    double       * __nonnull comb_lp_states,  // [num_combs]
    intptr_t                 num_combs,
    double                   comb_feedback,
    double                   comb_damp,
    double       * __nonnull ap_buffers,      // [num_allpass * ap_stride]
    intptr_t                 ap_stride,
    intptr_t const * __nonnull ap_lengths,    // [num_allpass]
    intptr_t     * __nonnull ap_indices,      // [num_allpass]
    intptr_t                 num_allpass,
    double                   ap_gain,
    intptr_t                 frames
);

void ksp_schroeder_reverb_tank_f32(
    float const * __nonnull input,
    float       * __nonnull output,
    float       * __nonnull comb_buffers,
    intptr_t                comb_stride,
    intptr_t const * __nonnull comb_lengths,
    intptr_t    * __nonnull comb_indices,
    float       * __nonnull comb_lp_states,
    intptr_t                num_combs,
    float                   comb_feedback,
    float                   comb_damp,
    float       * __nonnull ap_buffers,
    intptr_t                ap_stride,
    intptr_t const * __nonnull ap_lengths,
    intptr_t    * __nonnull ap_indices,
    intptr_t                num_allpass,
    float                   ap_gain,
    intptr_t                frames
);

#endif /* MUTE_KSP_EFFECTS_H */

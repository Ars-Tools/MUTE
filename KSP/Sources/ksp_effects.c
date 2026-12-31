//
//  ksp_effects.c
//  MUTE.KSP — Reusable C11 Audio Effect Block Kernels
//

#include "module.h"
#include "ksp_effects.h"
#include <math.h>

static inline double ksp_flush_subnormal_f64(double x) {
    return fabs(x) < 1.0e-30 ? 0.0 : x;
}

static inline float ksp_flush_subnormal_f32(float x) {
    return fabsf(x) < 1.0e-20f ? 0.0f : x;
}

// MARK: - 1. Dynamics Envelope + Soft-Knee Gain Computer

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
) {
    if (frames <= 0) return;
    double env = *env_state;
    double const slope = (ratio > 0.0) ? (1.0 / ratio - 1.0) : -1.0;
    double const half_knee = 0.5 * fmax(0.0, knee_width_db);
    double const inv_2knee = (knee_width_db > 1.0e-9) ? (1.0 / (2.0 * knee_width_db)) : 0.0;
    double const db_scale = is_squared_input ? (10.0 / M_LN10) : (20.0 / M_LN10);
    double const lin_scale = M_LN10 * 0.05;
    double const floor_val = is_squared_input ? 1.0e-24 : 1.0e-12;

    for (intptr_t i = 0; i < frames; ++i) {
        double const x = fmax(0.0, input_abs_or_sq[i]);
        double const c = (x > env) ? attack_coeff : release_coeff;
        env = ksp_flush_subnormal_f64(c * env + (1.0 - c) * x);
        double const level_db = db_scale * log(fmax(floor_val, env));
        double const over = level_db - threshold_db;
        double gain_db = 0.0;
        if (half_knee > 0.0 && fabs(over) < half_knee) {
            double const u = over + half_knee;
            gain_db = slope * (u * u) * inv_2knee;
        } else if (over >= half_knee) {
            gain_db = slope * over;
        }
        gain_out[i] = makeup_linear * exp(lin_scale * gain_db);
    }
    *env_state = env;
}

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
) {
    if (frames <= 0) return;
    float env = *env_state;
    float const slope = (ratio > 0.0f) ? (1.0f / ratio - 1.0f) : -1.0f;
    float const half_knee = 0.5f * fmaxf(0.0f, knee_width_db);
    float const inv_2knee = (knee_width_db > 1.0e-6f) ? (1.0f / (2.0f * knee_width_db)) : 0.0f;
    float const db_scale = is_squared_input ? (float)(10.0 / M_LN10) : (float)(20.0 / M_LN10);
    float const lin_scale = (float)(M_LN10 * 0.05);
    float const floor_val = is_squared_input ? 1.0e-20f : 1.0e-10f;

    for (intptr_t i = 0; i < frames; ++i) {
        float const x = fmaxf(0.0f, input_abs_or_sq[i]);
        float const c = (x > env) ? attack_coeff : release_coeff;
        env = ksp_flush_subnormal_f32(c * env + (1.0f - c) * x);
        float const level_db = db_scale * logf(fmaxf(floor_val, env));
        float const over = level_db - threshold_db;
        float gain_db = 0.0f;
        if (half_knee > 0.0f && fabsf(over) < half_knee) {
            float const u = over + half_knee;
            gain_db = slope * (u * u) * inv_2knee;
        } else if (over >= half_knee) {
            gain_db = slope * over;
        }
        gain_out[i] = makeup_linear * expf(lin_scale * gain_db);
    }
    *env_state = env;
}

// MARK: - 2. Modulated Circular Fractional-Delay Line (4-Point Cubic Hermite)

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
) {
    if (frames <= 0 || ring_length < 4) return;
    intptr_t w = ((*write_index % ring_length) + ring_length) % ring_length;
    double const max_delay = (double)(ring_length - 3);

    for (intptr_t i = 0; i < frames; ++i) {
        double d = delay_samples[i * delay_stride];
        if (d < 1.0) d = 1.0;
        if (d > max_delay) d = max_delay;
        intptr_t const id = (intptr_t)floor(d);
        double const frac = d - (double)id;

        intptr_t const i0 = (w - id + 1 + 2 * ring_length) % ring_length;
        intptr_t const i1 = (w - id     + 2 * ring_length) % ring_length;
        intptr_t const i2 = (w - id - 1 + 2 * ring_length) % ring_length;
        intptr_t const i3 = (w - id - 2 + 2 * ring_length) % ring_length;

        double const ym1 = ring_buffer[i0];
        double const y0  = ring_buffer[i1];
        double const y1  = ring_buffer[i2];
        double const y2  = ring_buffer[i3];

        double const c0 = y0;
        double const c1 = 0.5 * (y1 - ym1);
        double const c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        double const c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        double const delayed = fma(frac, fma(frac, fma(frac, c3, c2), c1), c0);

        double const xin = input[i];
        double fb_sig = fma(feedback, delayed, xin);
        if (tanh_saturate_feedback) fb_sig = tanh(fb_sig);
        ring_buffer[w] = ksp_flush_subnormal_f64(fb_sig);
        output[i] = fma(dry_gain, xin, wet_gain * delayed);
        if (++w == ring_length) w = 0;
    }
    *write_index = w;
}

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
) {
    if (frames <= 0 || ring_length < 4) return;
    intptr_t w = ((*write_index % ring_length) + ring_length) % ring_length;
    float const max_delay = (float)(ring_length - 3);

    for (intptr_t i = 0; i < frames; ++i) {
        float d = delay_samples[i * delay_stride];
        if (d < 1.0f) d = 1.0f;
        if (d > max_delay) d = max_delay;
        intptr_t const id = (intptr_t)floorf(d);
        float const frac = d - (float)id;

        intptr_t const i0 = (w - id + 1 + 2 * ring_length) % ring_length;
        intptr_t const i1 = (w - id     + 2 * ring_length) % ring_length;
        intptr_t const i2 = (w - id - 1 + 2 * ring_length) % ring_length;
        intptr_t const i3 = (w - id - 2 + 2 * ring_length) % ring_length;

        float const ym1 = ring_buffer[i0];
        float const y0  = ring_buffer[i1];
        float const y1  = ring_buffer[i2];
        float const y2  = ring_buffer[i3];

        float const c0 = y0;
        float const c1 = 0.5f * (y1 - ym1);
        float const c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
        float const c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
        float const delayed = fmaf(frac, fmaf(frac, fmaf(frac, c3, c2), c1), c0);

        float const xin = input[i];
        float fb_sig = fmaf(feedback, delayed, xin);
        if (tanh_saturate_feedback) fb_sig = tanhf(fb_sig);
        ring_buffer[w] = ksp_flush_subnormal_f32(fb_sig);
        output[i] = fmaf(dry_gain, xin, wet_gain * delayed);
        if (++w == ring_length) w = 0;
    }
    *write_index = w;
}

// MARK: - 3. N-Stage 1st-Order Allpass Phaser with 1-Sample Outer Feedback (Division-by-`a0`-Last!)

void ksp_phaser_allpass_1fb_f64(
    double const * __nonnull input,
    double const * __nonnull a0_per_frame,
    double const * __nonnull a1_per_frame,
    intptr_t                 a_stride,
    double       * __nonnull output,
    simd_double2 * __nonnull stage_states,
    double       * __nonnull feedback_state,
    intptr_t                 num_stages,
    intptr_t                 frames,
    double                   feedback,
    double                   dry_gain,
    double                   wet_gain
) {
    if (frames <= 0 || num_stages <= 0) return;
    double fb_prev = *feedback_state;

    for (intptr_t i = 0; i < frames; ++i) {
        double const xin = input[i];
        double const a0 = a0_per_frame[i * a_stride];
        double const a1 = a1_per_frame[i * a_stride];
        // 1st-order allpass H(z) = (a1 + a0 z^-1) / (a0 + a1 z^-1) -> b0 = a1, b1 = a0, divide by a0 LAST!
        double u = fma(feedback, fb_prev, xin);
        for (intptr_t s = 0; s < num_stages; ++s) {
            simd_double2 const z = stage_states[s];
            double const y = (fma(a1, u, a0 * z.x) - a1 * z.y) / a0;
            stage_states[s] = simd_make_double2(u, ksp_flush_subnormal_f64(y));
            u = y;
        }
        fb_prev = ksp_flush_subnormal_f64(u);
        output[i] = fma(dry_gain, xin, wet_gain * u);
    }
    *feedback_state = fb_prev;
}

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
) {
    if (frames <= 0 || num_stages <= 0) return;
    float fb_prev = *feedback_state;

    for (intptr_t i = 0; i < frames; ++i) {
        float const xin = input[i];
        float const a0 = a0_per_frame[i * a_stride];
        float const a1 = a1_per_frame[i * a_stride];
        float u = fmaf(feedback, fb_prev, xin);
        for (intptr_t s = 0; s < num_stages; ++s) {
            simd_float2 const z = stage_states[s];
            float const y = (fmaf(a1, u, a0 * z.x) - a1 * z.y) / a0;
            stage_states[s] = simd_make_float2(u, ksp_flush_subnormal_f32(y));
            u = y;
        }
        fb_prev = ksp_flush_subnormal_f32(u);
        output[i] = fmaf(dry_gain, xin, wet_gain * u);
    }
    *feedback_state = fb_prev;
}

// MARK: - 4. Moorer Parallel Damped-Comb + True Schroeder Allpass Reverb Tank

void ksp_schroeder_reverb_tank_f64(
    double const * __nonnull input,
    double       * __nonnull output,
    double       * __nonnull comb_buffers,
    intptr_t                 comb_stride,
    intptr_t const * __nonnull comb_lengths,
    intptr_t     * __nonnull comb_indices,
    double       * __nonnull comb_lp_states,
    intptr_t                 num_combs,
    double                   comb_feedback,
    double                   comb_damp,
    double       * __nonnull ap_buffers,
    intptr_t                 ap_stride,
    intptr_t const * __nonnull ap_lengths,
    intptr_t     * __nonnull ap_indices,
    intptr_t                 num_allpass,
    double                   ap_gain,
    intptr_t                 frames
) {
    if (frames <= 0) return;
    double const damp1 = comb_damp;
    double const damp2 = 1.0 - comb_damp;
    double const norm_comb = (num_combs > 0) ? (1.0 / sqrt((double)num_combs)) : 1.0;

    for (intptr_t i = 0; i < frames; ++i) {
        double const xin = input[i];
        double sum = 0.0;
        for (intptr_t c = 0; c < num_combs; ++c) {
            intptr_t const len = comb_lengths[c];
            intptr_t idx = comb_indices[c];
            double * const buf = comb_buffers + c * comb_stride;
            double const rd = buf[idx];
            double const lp = ksp_flush_subnormal_f64(fma(damp2, rd, damp1 * comb_lp_states[c]));
            comb_lp_states[c] = lp;
            buf[idx] = ksp_flush_subnormal_f64(fma(comb_feedback, lp, xin));
            if (++idx >= len) idx = 0;
            comb_indices[c] = idx;
            sum += rd;
        }
        double u = sum * norm_comb;
        for (intptr_t a = 0; a < num_allpass; ++a) {
            intptr_t const len = ap_lengths[a];
            intptr_t idx = ap_indices[a];
            double * const buf = ap_buffers + a * ap_stride;
            double const buf_out = buf[idx];
            double const w_in = fma(ap_gain, buf_out, u);
            buf[idx] = ksp_flush_subnormal_f64(w_in);
            u = fma(-ap_gain, w_in, buf_out);
            if (++idx >= len) idx = 0;
            ap_indices[a] = idx;
        }
        output[i] = u;
    }
}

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
) {
    if (frames <= 0) return;
    float const damp1 = comb_damp;
    float const damp2 = 1.0f - comb_damp;
    float const norm_comb = (num_combs > 0) ? (1.0f / sqrtf((float)num_combs)) : 1.0f;

    for (intptr_t i = 0; i < frames; ++i) {
        float const xin = input[i];
        float sum = 0.0f;
        for (intptr_t c = 0; c < num_combs; ++c) {
            intptr_t const len = comb_lengths[c];
            intptr_t idx = comb_indices[c];
            float * const buf = comb_buffers + c * comb_stride;
            float const rd = buf[idx];
            float const lp = ksp_flush_subnormal_f32(fmaf(damp2, rd, damp1 * comb_lp_states[c]));
            comb_lp_states[c] = lp;
            buf[idx] = ksp_flush_subnormal_f32(fmaf(comb_feedback, lp, xin));
            if (++idx >= len) idx = 0;
            comb_indices[c] = idx;
            sum += rd;
        }
        float u = sum * norm_comb;
        for (intptr_t a = 0; a < num_allpass; ++a) {
            intptr_t const len = ap_lengths[a];
            intptr_t idx = ap_indices[a];
            float * const buf = ap_buffers + a * ap_stride;
            float const buf_out = buf[idx];
            float const w_in = fmaf(ap_gain, buf_out, u);
            buf[idx] = ksp_flush_subnormal_f32(w_in);
            u = fmaf(-ap_gain, w_in, buf_out);
            if (++idx >= len) idx = 0;
            ap_indices[a] = idx;
        }
        output[i] = u;
    }
}

//
//  generator_waveshape.h
//  MUTE — C11 Inline Overloaded Generator & Waveshaper Vector Kernels (`float` & `double`)
//
#ifndef MUTE_KSP_GENERATOR_WAVESHAPE_H
#define MUTE_KSP_GENERATOR_WAVESHAPE_H

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <simd/simd.h>

// MARK: - Phasor & Pulse

__attribute__((overloadable, always_inline)) static inline
void phasor_kr(double * __nonnull const phase_io,
               double const increment,
               double * __nonnull const y,
               intptr_t const length) {
    double ph = *phase_io;
    for (intptr_t i = 0; i < length; ++i) {
        double w = ph - floor(ph);
        if (w >= 1.0 || w < 0.0) w = 0.0;
        y[i] = w;
        ph += increment;
    }
    double rem = ph - floor(ph);
    *phase_io = (rem >= 1.0 || rem < 0.0) ? 0.0 : rem;
}

__attribute__((overloadable, always_inline)) static inline
void phasor_kr(double * __nonnull const phase_io,
               double const increment,
               float  * __nonnull const y,
               intptr_t const length) {
    double ph = *phase_io;
    for (intptr_t i = 0; i < length; ++i) {
        double w = ph - floor(ph);
        float wf = (float)w;
        if (wf >= 1.0f || wf < 0.0f) wf = 0.0f;
        y[i] = wf;
        ph += increment;
    }
    double rem = ph - floor(ph);
    *phase_io = (rem >= 1.0 || rem < 0.0) ? 0.0 : rem;
}

__attribute__((overloadable, always_inline)) static inline
void phasor_ar(double * __nonnull const phase_io,
               double const inv_sr,
               double const * __nonnull const freqs,
               double       * __nonnull const y,
               intptr_t const length) {
    double ph = *phase_io;
    for (intptr_t i = 0; i < length; ++i) {
        double const f = freqs[i];
        double w = ph - floor(ph);
        if (w >= 1.0 || w < 0.0) w = 0.0;
        y[i] = w;
        ph = fma(f, inv_sr, ph);
    }
    double rem = ph - floor(ph);
    *phase_io = (rem >= 1.0 || rem < 0.0) ? 0.0 : rem;
}

__attribute__((overloadable, always_inline)) static inline
void phasor_ar(double * __nonnull const phase_io,
               double const inv_sr,
               float const * __nonnull const freqs,
               float       * __nonnull const y,
               intptr_t const length) {
    double ph = *phase_io;
    for (intptr_t i = 0; i < length; ++i) {
        double const f = (double)freqs[i];
        double w = ph - floor(ph);
        float wf = (float)w;
        if (wf >= 1.0f || wf < 0.0f) wf = 0.0f;
        y[i] = wf;
        ph = fma(f, inv_sr, ph);
    }
    double rem = ph - floor(ph);
    *phase_io = (rem >= 1.0 || rem < 0.0) ? 0.0 : rem;
}

__attribute__((overloadable, always_inline)) static inline
void pulse_from_phasor(double * __nonnull const prev_io,
                       double const * __nonnull const phase,
                       double       * __nonnull const y,
                       intptr_t const length) {
    double prev = *prev_io;
    for (intptr_t i = 0; i < length; ++i) {
        double const cur = phase[i];
        y[i] = (cur < prev) ? 1.0 : 0.0;
        prev = cur;
    }
    *prev_io = prev;
}

__attribute__((overloadable, always_inline)) static inline
void pulse_from_phasor(double * __nonnull const prev_io,
                       float const * __nonnull const phase,
                       float       * __nonnull const y,
                       intptr_t const length) {
    double prev = *prev_io;
    for (intptr_t i = 0; i < length; ++i) {
        double const cur = (double)phase[i];
        y[i] = (cur < prev) ? 1.0f : 0.0f;
        prev = cur;
    }
    *prev_io = prev;
}

// MARK: - Variable-Symmetry Triangle (`tri_wave`) & Rectangular (`rec_wave`)

__attribute__((overloadable, always_inline)) static inline
void tri_wave(double const * __nonnull const p, intptr_t const incp,
              double const * __nonnull const r, intptr_t const incr,
              double       * __nonnull const y,
              intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        double pw = p[i * incp];
        pw -= floor(pw);
        if (pw >= 1.0 || pw < 0.0) pw = 0.0;
        double const rc = simd_clamp(r[i * incr], 1e-9, 1.0 - 1e-9);
        y[i] = (pw < rc) ? fma(2.0, pw / rc, -1.0) : fma(-2.0, (pw - rc) / (1.0 - rc), 1.0);
    }
}

__attribute__((overloadable, always_inline)) static inline
void tri_wave(float const * __nonnull const p, intptr_t const incp,
              float const * __nonnull const r, intptr_t const incr,
              float       * __nonnull const y,
              intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        double pw = (double)p[i * incp];
        pw -= floor(pw);
        if (pw >= 1.0 || pw < 0.0) pw = 0.0;
        double const rc = simd_clamp((double)r[i * incr], 1e-9, 1.0 - 1e-9);
        y[i] = (float)((pw < rc) ? fma(2.0, pw / rc, -1.0) : fma(-2.0, (pw - rc) / (1.0 - rc), 1.0));
    }
}

__attribute__((overloadable, always_inline)) static inline
void rec_wave(double const * __nonnull const p, intptr_t const incp,
              double const * __nonnull const r, intptr_t const incr,
              double       * __nonnull const y,
              intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        double pw = p[i * incp];
        pw -= floor(pw);
        if (pw >= 1.0 || pw < 0.0) pw = 0.0;
        y[i] = (pw < r[i * incr]) ? 1.0 : -1.0;
    }
}

__attribute__((overloadable, always_inline)) static inline
void rec_wave(float const * __nonnull const p, intptr_t const incp,
              float const * __nonnull const r, intptr_t const incr,
              float       * __nonnull const y,
              intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        double pw = (double)p[i * incp];
        pw -= floor(pw);
        if (pw >= 1.0 || pw < 0.0) pw = 0.0;
        y[i] = (pw < (double)r[i * incr]) ? 1.0f : -1.0f;
    }
}

// MARK: - NaN/Inf Sanitization, Inverted Clip, Unit Wrap, Copysign & Atan2 Scalar Broadcasts

__attribute__((overloadable, always_inline)) static inline
void clip_fix_nan(double const * __nonnull const x,
                  double       * __nonnull const y,
                  intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        double const v = x[i];
        y[i] = isfinite(v) ? v : 0.0;
    }
}

__attribute__((overloadable, always_inline)) static inline
void clip_fix_nan(float const * __nonnull const x,
                  float       * __nonnull const y,
                  intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        float const v = x[i];
        y[i] = isfinite(v) ? v : 0.0f;
    }
}

__attribute__((overloadable, always_inline)) static inline
void clip_inverted(double const * __nonnull const x,
                   double const lo,
                   double const hi,
                   double       * __nonnull const y,
                   intptr_t const length) {
    if (length <= 0) return;
    if (lo == -hi && lo <= 0.0) {
        vDSP_viclipD(x, 1, &lo, &hi, y, 1, (vDSP_Length)length);
    } else {
        double const mid = 0.5 * (lo + hi);
        for (intptr_t i = 0; i < length; ++i) {
            double const v = x[i];
            if (v > lo && v < hi) {
                y[i] = (v < mid) ? lo : hi;
            } else {
                y[i] = v;
            }
        }
    }
}

__attribute__((overloadable, always_inline)) static inline
void clip_inverted(float const * __nonnull const x,
                   float const lo,
                   float const hi,
                   float       * __nonnull const y,
                   intptr_t const length) {
    if (length <= 0) return;
    if (lo == -hi && lo <= 0.0f) {
        vDSP_viclip(x, 1, &lo, &hi, y, 1, (vDSP_Length)length);
    } else {
        float const mid = 0.5f * (lo + hi);
        for (intptr_t i = 0; i < length; ++i) {
            float const v = x[i];
            if (v > lo && v < hi) {
                y[i] = (v < mid) ? lo : hi;
            } else {
                y[i] = v;
            }
        }
    }
}

__attribute__((overloadable, always_inline)) static inline
void wrap_unit(double const * __nonnull const x,
               double       * __nonnull const y,
               intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        double const v = x[i];
        y[i] = v - floor(v);
    }
}

__attribute__((overloadable, always_inline)) static inline
void wrap_unit(float const * __nonnull const x,
               float       * __nonnull const y,
               intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        float const v = x[i];
        y[i] = v - floorf(v);
    }
}

__attribute__((overloadable, always_inline)) static inline
void copysign_sv(double const mag,
                 double const * __nonnull const signs,
                 double       * __nonnull const y,
                 intptr_t const length) {
    double const m = fabs(mag);
    for (intptr_t i = 0; i < length; ++i) {
        y[i] = copysign(m, signs[i]);
    }
}

__attribute__((overloadable, always_inline)) static inline
void copysign_sv(float const mag,
                 float const * __nonnull const signs,
                 float       * __nonnull const y,
                 intptr_t const length) {
    float const m = fabsf(mag);
    for (intptr_t i = 0; i < length; ++i) {
        y[i] = copysignf(m, signs[i]);
    }
}

__attribute__((overloadable, always_inline)) static inline
void atan2_vs(double const * __nonnull const y_vec,
              double const x_scalar,
              double       * __nonnull const out,
              intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        out[i] = atan2(y_vec[i], x_scalar);
    }
}

__attribute__((overloadable, always_inline)) static inline
void atan2_vs(float const * __nonnull const y_vec,
              float const x_scalar,
              float       * __nonnull const out,
              intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        out[i] = atan2f(y_vec[i], x_scalar);
    }
}

__attribute__((overloadable, always_inline)) static inline
void atan2_sv(double const y_scalar,
              double const * __nonnull const x_vec,
              double       * __nonnull const out,
              intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        out[i] = atan2(y_scalar, x_vec[i]);
    }
}

__attribute__((overloadable, always_inline)) static inline
void atan2_sv(float const y_scalar,
              float const * __nonnull const x_vec,
              float       * __nonnull const out,
              intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        out[i] = atan2f(y_scalar, x_vec[i]);
    }
}

#endif /* MUTE_KSP_GENERATOR_WAVESHAPE_H */

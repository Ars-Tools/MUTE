//
//  resample.h
//  MUTE — C11 Inline Overloaded Multi-Rate Decimation, Sinc Window, & Gather Kernels (`float` & `double`)
//
#ifndef MUTE_KSP_RESAMPLE_H
#define MUTE_KSP_RESAMPLE_H

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>

__attribute__((always_inline)) static inline
void oversample_sinc_taps(double * __nonnull const out,
                          intptr_t const length,
                          double const factor) {
    if (length <= 0) return;
    double const mid = (double)(length - 1) * 0.5;
    double sum = 0.0;
    for (intptr_t i = 0; i < length; ++i) {
        double const u = ((double)i - mid) * factor;
        double const v = (fabs(u) < 1e-12) ? 1.0 : (__sinpi(u) / (M_PI * u));
        out[i] = v;
        sum += v;
    }
    double const inv_sum = 1.0 / ((sum > 1e-12) ? sum : 1e-12);
    vDSP_vsmulD(out, 1, &inv_sum, out, 1, (vDSP_Length)length);
}

__attribute__((overloadable, always_inline)) static inline
void polyphase_decimate(double const * __nonnull const x,
                        intptr_t const factor,
                        double const * __nonnull const taps,
                        double       * __nonnull const y,
                        intptr_t const out_length,
                        intptr_t const tap_length) {
    if (out_length > 0 && tap_length > 0) {
        vDSP_desampD(x, (vDSP_Stride)factor, taps, y, (vDSP_Length)out_length, (vDSP_Length)tap_length);
    }
}

__attribute__((overloadable, always_inline)) static inline
void polyphase_decimate(float const * __nonnull const x,
                        intptr_t const factor,
                        float const * __nonnull const taps,
                        float       * __nonnull const y,
                        intptr_t const out_length,
                        intptr_t const tap_length) {
    if (out_length > 0 && tap_length > 0) {
        vDSP_desamp(x, (vDSP_Stride)factor, taps, y, (vDSP_Length)out_length, (vDSP_Length)tap_length);
    }
}

__attribute__((overloadable, always_inline)) static inline
void undersample_nearest(double const * __nonnull const table,
                         double const * __nonnull const indices,
                         double       * __nonnull const y,
                         intptr_t const length) {
    if (length > 0) {
        vDSP_vindexD(table, indices, 1, y, 1, (vDSP_Length)length);
    }
}

__attribute__((overloadable, always_inline)) static inline
void undersample_nearest(float const * __nonnull const table,
                         float const * __nonnull const indices,
                         float       * __nonnull const y,
                         intptr_t const length) {
    if (length > 0) {
        vDSP_vindex(table, indices, 1, y, 1, (vDSP_Length)length);
    }
}

#endif /* MUTE_KSP_RESAMPLE_H */

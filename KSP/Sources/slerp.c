//
//  slerp.c
//  MUTE
//
//  Created by Kota on 9/2/R7.
//
#include"module.h"
#include"slerp.h"

__attribute__((overloadable))
void slerp_shortest(simd_quatd const q0, simd_quatd const q1,
                    double const * __nonnull const x,
                    double * __nonnull const y0,
                    double * __nonnull const y1,
                    double * __nonnull const y2,
                    double * __nonnull const y3,
                    intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        simd_double4 const v = simd_slerp(q0, q1, x[i]).vector;
        y0[i] = v.w;
        y1[i] = v.x;
        y2[i] = v.y;
        y3[i] = v.z;
    }
}
__attribute__((overloadable))
void slerp_shortest(simd_quatd const q0, simd_quatd const q1,
                    double const * __nonnull const x,
                    double       * __nonnull const y, intptr_t const ldy,
                    intptr_t const length) {
    slerp_shortest(q0, q1, x, y + 0 * ldy, y + 1 * ldy, y + 2 * ldy, y + 3 * ldy, length);
}

__attribute__((overloadable))
void slerp_longest(simd_quatd const q0, simd_quatd const q1,
                   double const * __nonnull const x,
                   double * __nonnull const y0,
                   double * __nonnull const y1,
                   double * __nonnull const y2,
                   double * __nonnull const y3,
                   intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        simd_double4 const v = simd_slerp_longest(q0, q1, x[i]).vector;
        y0[i] = v.w;
        y1[i] = v.x;
        y2[i] = v.y;
        y3[i] = v.z;
    }
}
__attribute__((overloadable))
void slerp_longest(simd_quatd const q0, simd_quatd const q1,
                   double const * __nonnull const x,
                   double       * __nonnull const y, intptr_t const ldy,
                   intptr_t const length) {
    slerp_longest(q0, q1, x, y + 0 * ldy, y + 1 * ldy, y + 2 * ldy, y + 3 * ldy, length);
}

__attribute__((overloadable))
void slerp_shortest(simd_quatf const q0, simd_quatf const q1,
                    float const * __nonnull const x,
                    float * __nonnull const y0,
                    float * __nonnull const y1,
                    float * __nonnull const y2,
                    float * __nonnull const y3,
                    intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        simd_float4 const v = simd_slerp(q0, q1, x[i]).vector;
        y0[i] = v.w;
        y1[i] = v.x;
        y2[i] = v.y;
        y3[i] = v.z;
    }
}
__attribute__((overloadable))
void slerp_shortest(simd_quatf const q0, simd_quatf const q1,
                    float const * __nonnull const x,
                    float       * __nonnull const y, intptr_t const ldy,
                    intptr_t const length) {
    slerp_shortest(q0, q1, x, y + 0 * ldy, y + 1 * ldy, y + 2 * ldy, y + 3 * ldy, length);
}

__attribute__((overloadable))
void slerp_longest(simd_quatf const q0, simd_quatf const q1,
                   float const * __nonnull const x,
                   float * __nonnull const y0,
                   float * __nonnull const y1,
                   float * __nonnull const y2,
                   float * __nonnull const y3,
                   intptr_t const length) {
    for (intptr_t i = 0; i < length; ++i) {
        simd_float4 const v = simd_slerp_longest(q0, q1, x[i]).vector;
        y0[i] = v.w;
        y1[i] = v.x;
        y2[i] = v.y;
        y3[i] = v.z;
    }
}
__attribute__((overloadable))
void slerp_longest(simd_quatf const q0, simd_quatf const q1,
                   float const * __nonnull const x,
                   float       * __nonnull const y, intptr_t const ldy,
                   intptr_t const length) {
    slerp_longest(q0, q1, x, y + 0 * ldy, y + 1 * ldy, y + 2 * ldy, y + 3 * ldy, length);
}

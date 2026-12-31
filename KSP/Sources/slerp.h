//
//  slerp.h
//  MUTE
//
//  Created by Kota on 9/2/R7.
//
#include<stdint.h>
#include<simd/simd.h>

__attribute__((overloadable))
void slerp_shortest(simd_quatd const q0, simd_quatd const q1,
                    double const * __nonnull const x,
                    double       * __nonnull const Y, intptr_t const ldY,
                    intptr_t const length);
__attribute__((overloadable))
void slerp_shortest(simd_quatd const q0, simd_quatd const q1,
                    double const * __nonnull const x,
                    double * __nonnull const y0,
                    double * __nonnull const y1,
                    double * __nonnull const y2,
                    double * __nonnull const y3,
                    intptr_t const length);
__attribute__((overloadable))
void slerp_longest(simd_quatd const q0, simd_quatd const q1,
                   double const * __nonnull const x,
                   double       * __nonnull const Y, intptr_t const ldY,
                   intptr_t const length);
__attribute__((overloadable))
void slerp_longest(simd_quatd const q0, simd_quatd const q1,
                   double const * __nonnull const x,
                   double * __nonnull const y0,
                   double * __nonnull const y1,
                   double * __nonnull const y2,
                   double * __nonnull const y3,
                   intptr_t const length);

__attribute__((overloadable))
void slerp_shortest(simd_quatf const q0, simd_quatf const q1,
                    float const * __nonnull const x,
                    float       * __nonnull const Y, intptr_t const ldY,
                    intptr_t const length);
__attribute__((overloadable))
void slerp_shortest(simd_quatf const q0, simd_quatf const q1,
                    float const * __nonnull const x,
                    float * __nonnull const y0,
                    float * __nonnull const y1,
                    float * __nonnull const y2,
                    float * __nonnull const y3,
                    intptr_t const length);
__attribute__((overloadable))
void slerp_longest(simd_quatf const q0, simd_quatf const q1,
                   float const * __nonnull const x,
                   float       * __nonnull const Y, intptr_t const ldY,
                   intptr_t const length);
__attribute__((overloadable))
void slerp_longest(simd_quatf const q0, simd_quatf const q1,
                   float const * __nonnull const x,
                   float * __nonnull const y0,
                   float * __nonnull const y1,
                   float * __nonnull const y2,
                   float * __nonnull const y3,
                   intptr_t const length);

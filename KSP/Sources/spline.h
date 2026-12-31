//
//  spline.h
//  MUTE
//
//  Created by Kota on 11/19/R6.
//
#include<stdint.h>
#include<simd/simd.h>

typedef struct {
    simd_double4 x;
    simd_double4 y;
} spline_anchor_t;

typedef struct {
    simd_float4 x;
    simd_float4 y;
} spline_anchor_f32_t;

__attribute__((overloadable))
void spline_interpolation(double const * __nonnull const X,
                          double       * __nonnull const Y,
                          spline_anchor_t const * __nonnull const A,
                          intptr_t const anchor, intptr_t const length);

__attribute__((overloadable))
void spline_interpolation(float const * __nonnull const X,
                          float       * __nonnull const Y,
                          spline_anchor_f32_t const * __nonnull const A,
                          intptr_t const anchor, intptr_t const length);

//
//  spline.c
//  MUTE
//
//  Created by Kota on 11/19/R6.
//
#include"module.h"
#include"spline.h"

__attribute__((overloadable))
void spline_interpolation(register double const * __nonnull x,
                          register double       * __nonnull y,
                          spline_anchor_t const * __nonnull const a,
                          intptr_t const anchor, intptr_t const length) {
    if (length <= 0) return;
    if (anchor <= 0) {
        memset(y, 0, (size_t)length * sizeof(double));
        return;
    }
    intptr_t const last = anchor - 1;
    double const x_min = a[0].x.x;
    double const x_max = a[last].x.y;
    for ( register double const * __nonnull const end = y + length ; y < end ; ++ x, ++ y ) {
        register double const xv = *x;
        if (xv <= x_min) {
            *y = a[0].y.x;
            continue;
        }
        if (xv >= x_max) {
            *y = a[last].y.y;
            continue;
        }
        register intptr_t lower = 0;
        register intptr_t upper = last;
        register spline_anchor_t s = a[0];
        while ( lower <= upper ) {
            register intptr_t const split = lower + ( upper - lower ) / 2;
            register simd_long2 const range = xv < simd_make_double2(a[split].x);
            if (range.x)
                upper = split - 1;
            else if (range.y) {
                s = a[split];
                break;
            } else
                lower = split + 1;
        }
        register double const t = fma(xv, s.x.z, s.x.w);
        register simd_double2 const w = simd_mix((simd_double2 const) {s.y.z, s.y.x}, (simd_double2 const) {s.y.w, s.y.y}, t);
        *y = fma(fma(-t, t, t), w.x, w.y);
    }
}

__attribute__((overloadable))
void spline_interpolation(register float const * __nonnull x,
                          register float       * __nonnull y,
                          spline_anchor_f32_t const * __nonnull const a,
                          intptr_t const anchor, intptr_t const length) {
    if (length <= 0) return;
    if (anchor <= 0) {
        memset(y, 0, (size_t)length * sizeof(float));
        return;
    }
    intptr_t const last = anchor - 1;
    float const x_min = a[0].x.x;
    float const x_max = a[last].x.y;
    for ( register float const * __nonnull const end = y + length ; y < end ; ++ x, ++ y ) {
        register float const xv = *x;
        if (xv <= x_min) {
            *y = a[0].y.x;
            continue;
        }
        if (xv >= x_max) {
            *y = a[last].y.y;
            continue;
        }
        register intptr_t lower = 0;
        register intptr_t upper = last;
        register spline_anchor_f32_t s = a[0];
        while ( lower <= upper ) {
            register intptr_t const split = lower + ( upper - lower ) / 2;
            register simd_int2 const range = xv < simd_make_float2(a[split].x);
            if (range.x)
                upper = split - 1;
            else if (range.y) {
                s = a[split];
                break;
            } else
                lower = split + 1;
        }
        register float const t = fmaf(xv, s.x.z, s.x.w);
        register simd_float2 const w = simd_mix((simd_float2 const) {s.y.z, s.y.x}, (simd_float2 const) {s.y.w, s.y.y}, t);
        *y = fmaf(fmaf(-t, t, t), w.x, w.y);
    }
}

//
//  folding.c
//  MUTE
//
//  Created by Kota on 11/22/R6.
//
#include"module.h"
#include"folding.h"

__attribute__((overloadable))
void folding_sup(register double const * __nonnull x, register intptr_t const incx,
                 register double       * __nonnull y,
                 register double const * __nonnull z, register intptr_t const incz,
                 intptr_t const length) {
    for ( register double const * __nonnull const w = y + length ; y < w ; x += incx, ++ y, z += incz )
        *y = simd_min(*x, *z) - simd_max(*x - *z, 0.0);
}
__attribute__((overloadable))
void folding_sup(double const * __nonnull x,
                 double       * __nonnull y,
                 double const * __nonnull z, intptr_t const incz,
                 intptr_t const length) {
    folding_sup(x, 1, y, z, incz, length);
}
__attribute__((overloadable))
void folding_sup(register float const * __nonnull x, register intptr_t const incx,
                 register float       * __nonnull y,
                 register float const * __nonnull z, register intptr_t const incz,
                 intptr_t const length) {
    for ( register float const * __nonnull const w = y + length ; y < w ; x += incx, ++ y, z += incz )
        *y = simd_min(*x, *z) - simd_max(*x - *z, 0.0f);
}
__attribute__((overloadable))
void folding_sup(float const * __nonnull x,
                 float       * __nonnull y,
                 float const * __nonnull z, intptr_t const incz,
                 intptr_t const length) {
    folding_sup(x, 1, y, z, incz, length);
}

__attribute__((overloadable))
void folding_inf(register double const * __nonnull x, register intptr_t const incx,
                 register double       * __nonnull y,
                 register double const * __nonnull z, register intptr_t const incz,
                 intptr_t const length) {
    for ( register double const * __nonnull const w = y + length ; y < w ; x += incx, ++ y, z += incz )
        *y = simd_max(*x, *z) - simd_min(*x - *z, 0.0);
}
__attribute__((overloadable))
void folding_inf(double const * __nonnull x,
                 double       * __nonnull y,
                 double const * __nonnull z, intptr_t const incz,
                 intptr_t const length) {
    folding_inf(x, 1, y, z, incz, length);
}
__attribute__((overloadable))
void folding_inf(register float const * __nonnull x, register intptr_t const incx,
                 register float       * __nonnull y,
                 register float const * __nonnull z, register intptr_t const incz,
                 intptr_t const length) {
    for ( register float const * __nonnull const w = y + length ; y < w ; x += incx, ++ y, z += incz )
        *y = simd_max(*x, *z) - simd_min(*x - *z, 0.0f);
}
__attribute__((overloadable))
void folding_inf(float const * __nonnull x,
                 float       * __nonnull y,
                 float const * __nonnull z, intptr_t const incz,
                 intptr_t const length) {
    folding_inf(x, 1, y, z, incz, length);
}

__attribute__((overloadable))
void folding_bounds(register double const * __nonnull x, register intptr_t const incx,
                    register double       * __nonnull y,
                    register double const * __nonnull z, register intptr_t const incz,
                    intptr_t const length) {
    for ( register double const * __nonnull const w = y + length ; y < w ; x += incx, ++ y, z += incz ) {
        register double const u = *x;
        register double const v = fabs(*z);
        if (v <= 1e-12) {
            *y = 0.0;
            continue;
        }
        register double const s = v + fabs(u);
        register double const t = v * 2.0;
        *y = simd_sign(u) * (fmod(s, t) - v) * fma(fmod(floor(s / t), 2.0), -2.0, 1.0);
    }
}
__attribute__((overloadable))
void folding_bounds(double const * __nonnull x,
                    double       * __nonnull y,
                    double const * __nonnull z, intptr_t const incz,
                    intptr_t const length) {
    folding_bounds(x, 1, y, z, incz, length);
}
__attribute__((overloadable))
void folding_bounds(register float const * __nonnull x, register intptr_t const incx,
                    register float       * __nonnull y,
                    register float const * __nonnull z, register intptr_t const incz,
                    intptr_t const length) {
    for ( register float const * __nonnull const w = y + length ; y < w ; x += incx, ++ y, z += incz ) {
        register float const u = *x;
        register float const v = fabsf(*z);
        if (v <= 1e-12f) {
            *y = 0.0f;
            continue;
        }
        register float const s = v + fabsf(u);
        register float const t = v * 2.0f;
        *y = simd_sign(u) * (fmodf(s, t) - v) * fmaf(fmodf(floorf(s / t), 2.0f), -2.0f, 1.0f);
    }
}
__attribute__((overloadable))
void folding_bounds(float const * __nonnull x,
                    float       * __nonnull y,
                    float const * __nonnull z, intptr_t const incz,
                    intptr_t const length) {
    folding_bounds(x, 1, y, z, incz, length);
}

//
//  gl_quadrature.h
//  MUTE — Vectorized 1D/2D Gauss-Legendre & Johnston Sinh-Transformed Quadrature
//
//  Created by Kota on 6/16/26.
//
#ifndef MUTE_GL_QUADRATURE_H
#define MUTE_GL_QUADRATURE_H

#include <CoreFoundation/CoreFoundation.h>
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <stdint.h>

typedef struct {
    intptr_t const length;
    double const factor[1];
} gl_quadrature_t;

gl_quadrature_t const * _Nullable gl_quadrature_create(intptr_t const count);
void gl_quadrature_destroy(gl_quadrature_t const * _Nonnull const object);

/* 1D Real Quadrature on [lower, upper] */
__attribute__((__overloadable__))
double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                               double const lower, double const upper,
                               double (^ __attribute__((noescape)) _Nonnull const integrand)(double const));

__attribute__((__overloadable__))
double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                               double const lower, double const upper,
                               void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                   double const * _Nonnull const,
                                   double * _Nonnull const,
                                   intptr_t const));

/* 2D Real Quadrature on [lower.x, upper.x] x [lower.y, upper.y] */
__attribute__((__overloadable__))
double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                               simd_double2 const lower, simd_double2 const upper,
                               void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                   simd_double2 const * _Nonnull const pts,
                                   double * _Nonnull const vals,
                                   intptr_t const count_2d));

__attribute__((__overloadable__))
double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                               simd_double2 const lower, simd_double2 const upper,
                               double (^ __attribute__((noescape)) _Nonnull const integrand)(simd_double2 const pt));

#if !defined(__STDC_NO_COMPLEX__)
/* 1D Complex Quadrature on [lower, upper] */
__attribute__((__overloadable__))
__complex double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                                         double const lower, double const upper,
                                         __complex double (^ __attribute__((noescape)) _Nonnull const integrand)(double const));

__attribute__((__overloadable__))
__complex double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                                         double const lower, double const upper,
                                         void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                             double const * _Nonnull const,
                                             __complex double * _Nonnull const,
                                             intptr_t const));

/* 2D Complex Quadrature on [lower.x, upper.x] x [lower.y, upper.y] */
__attribute__((__overloadable__))
__complex double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                                         simd_double2 const lower, simd_double2 const upper,
                                         __complex double (^ __attribute__((noescape)) _Nonnull const integrand)(simd_double2 const));

__attribute__((__overloadable__))
__complex double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                                         simd_double2 const lower, simd_double2 const upper,
                                         void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                             simd_double2 const * _Nonnull const pts,
                                             __complex double * _Nonnull const vals,
                                             intptr_t const count_2d));

/* 2D Near-Singular Sinh-Transformed Complex Quadrature (Johnston & Elliott transformation):
 * Clusters GL nodes around projection `proj` with standoff distance `standoff > 0` to
 * analytically regularize 1/R, 1/R^2, and 1/R^3 boundary-layer integrals in 3D BEM. */
__attribute__((__overloadable__))
__complex double gl_quadrature_integrate_sinh(gl_quadrature_t const * _Nonnull const object,
                                              simd_double2 const lower, simd_double2 const upper,
                                              simd_double2 const proj, double const standoff,
                                              void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                                  simd_double2 const * _Nonnull const pts,
                                                  __complex double * _Nonnull const vals,
                                                  intptr_t const count_2d));
#endif

#endif /* MUTE_GL_QUADRATURE_H */

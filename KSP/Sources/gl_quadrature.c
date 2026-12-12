//
//  gl_quadrature.c
//  MUTE — Vectorized 1D/2D Gauss-Legendre & Johnston Sinh-Transformed Quadrature
//
//  Created by Kota on 6/16/26.
//
#include <complex.h>
#include "module.h"
#include "gl_quadrature.h"
#include <math.h>
#include <string.h>

#define GL_MAX_STACK_N 16
#define GL_MAX_STACK_N2 (GL_MAX_STACK_N * GL_MAX_STACK_N)

#if defined(ACCELERATE_NEW_LAPACK)
typedef __LAPACK_int gl_lapack_int;
#elif defined(ACCELERATE_LAPACK_ILP64) || defined(__LP64__)
typedef long gl_lapack_int;
#else
typedef int gl_lapack_int;
#endif

static gl_lapack_int const kGLStride1 = 1;
static gl_lapack_int const kGLStride2 = 2;

__attribute__((always_inline)) static inline
simd_double2 legendre(intptr_t const n, double const x) {
    simd_double2 z = {x, 1.0};
    for (intptr_t k = 1; k < n; ++k) {
        z = (simd_double2){
            fma(-(double const)k, z.y, z.x * fma((double const)k, 2.0, 1.0) * x) / (double const)(k + 1),
            z.x
        };
    }
    return (simd_double2 const){
        z.x,
        (double)n * fma(-x, z.x, z.y) / fma(-x, x, 1.0)
    };
}

__attribute__((always_inline)) static inline
double ulp_d(double const x) {
    return nextafter(fabs(x), INFINITY) - fabs(x);
}

gl_quadrature_t const * _Nullable gl_quadrature_create(intptr_t const count) {
    if (count <= 0) return NULL;
    size_t const bytes = sizeof(intptr_t) + (size_t)(2 * count) * sizeof(double);
    gl_quadrature_t * const object = (gl_quadrature_t *)CFAllocatorAllocate(kCFAllocatorDefault, (CFIndex)bytes, 0);
    if (!object) return NULL;

    *(intptr_t *)&object->length = count;
    double * const anchor = (double *)object->factor + 0 * count;
    double * const weight = (double *)object->factor + 1 * count;

    switch (count) {
        case 1:
            anchor[0] = 0.0;
            weight[0] = 2.0;
            break;
        case 2:
            anchor[0] = -(anchor[1] = simd_precise_rsqrt(3.0));
            weight[0] =  (weight[1] = 1.0);
            break;
        case 3:
            anchor[1] = 0.0;
            weight[1] = 8.0 / 9.0;
            anchor[0] = -(anchor[2] = sqrt(0.6));
            weight[0] =  (weight[2] = 5.0 / 9.0);
            break;
        default:
            if (count % 2) {
                double const z = legendre(count, 0.0).y;
                anchor[count / 2] = 0.0;
                weight[count / 2] = 2.0 / (z * z);
            }
            for (intptr_t k = 0, K = count / 2; k < K; ++k) {
                double x = __cospi(fma((double)k, 4.0, 3.0) / fma((double)count, 4.0, 2.0));
                for (double dx; 2.0 * ulp_d(x) < fabs(dx = (legendre(count, x).x / legendre(count, x).y)); x -= dx);
                double const z = legendre(count, x).y;
                double const w = -2.0 / fma(x, x, -1.0) / (z * z);
                anchor[k] = -(anchor[count - k - 1] = x);
                weight[k] =  (weight[count - k - 1] = w);
            }
            break;
    }
    return object;
}

void gl_quadrature_destroy(gl_quadrature_t const * _Nonnull const object) {
    CFAllocatorDeallocate(kCFAllocatorDefault, (void *)object);
}

/* 1D Real Quadrature */
__attribute__((__overloadable__))
double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                               double const lower, double const upper,
                               void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                   double const * _Nonnull const,
                                   double * _Nonnull const,
                                   intptr_t const)) {
    intptr_t const N = object->length;
    gl_lapack_int const N_lp = (gl_lapack_int)N;
    double stack_mem[2 * GL_MAX_STACK_N];
    double * const memory = (N <= GL_MAX_STACK_N)
        ? stack_mem
        : (double *)CFAllocatorAllocate(kCFAllocatorDefault, (CFIndex)(2 * N * sizeof(double)), 0);
    if (!memory) return 0.0;

    double const alpha = 0.5 * (upper - lower);
    double const mid   = alpha + lower;
    vDSP_vsmsaD(object->factor, 1, &alpha, &mid, memory + N, 1, (vDSP_Length)N);
    integrand(memory + N, memory, N);

    double const res = alpha * ddot_(&N_lp, memory, &kGLStride1, object->factor + N, &kGLStride1);
    if (memory != stack_mem) CFAllocatorDeallocate(kCFAllocatorDefault, memory);
    return res;
}

__attribute__((__overloadable__))
double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                               double const lower, double const upper,
                               double (^ __attribute__((noescape)) _Nonnull const integrand)(double const)) {
    return gl_quadrature_integrate(object, lower, upper, ^(double const * _Nonnull x, double * _Nonnull y, intptr_t const len) {
        for (intptr_t k = 0; k < len; ++k) y[k] = integrand(x[k]);
    });
}

/* 2D Real Quadrature: Flattened N^2 grid + BLAS outer-product weights + single ddot_ */
__attribute__((__overloadable__))
double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                               simd_double2 const lower, simd_double2 const upper,
                               void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                   simd_double2 const * _Nonnull const,
                                   double * _Nonnull const,
                                   intptr_t const)) {
    intptr_t const N = object->length;
    intptr_t const N2 = N * N;
    gl_lapack_int const N_lp = (gl_lapack_int)N;
    gl_lapack_int const N2_lp = (gl_lapack_int)N2;

    if (N <= GL_MAX_STACK_N) {
        simd_double2 stack_pts[GL_MAX_STACK_N2] __attribute__((aligned(16)));
        double stack_w2d[GL_MAX_STACK_N2];
        double stack_vals[GL_MAX_STACK_N2];
        double u[GL_MAX_STACK_N], v[GL_MAX_STACK_N];

        simd_double2 const j = 0.5 * (upper - lower);
        double const jx = j.x, mx = j.x + lower.x;
        double const jy = j.y, my = j.y + lower.y;
        vDSP_vsmsaD(object->factor, 1, &jx, &mx, u, 1, (vDSP_Length)N);
        vDSP_vsmsaD(object->factor, 1, &jy, &my, v, 1, (vDSP_Length)N);

        double const * const w1d = object->factor + N;
        memset(stack_w2d, 0, (size_t)N2 * sizeof(double));
        cblas_dger(CblasRowMajor, N_lp, N_lp, j.x * j.y, w1d, 1, w1d, 1, stack_w2d, N_lp);

        for (intptr_t ix = 0; ix < N; ++ix) {
            double const ux = u[ix];
            for (intptr_t iy = 0; iy < N; ++iy) {
                stack_pts[ix * N + iy] = (simd_double2){ux, v[iy]};
            }
        }
        integrand(stack_pts, stack_vals, N2);
        return ddot_(&N2_lp, stack_vals, &kGLStride1, stack_w2d, &kGLStride1);
    }

    __block double result = 0.0;
    simd_double2 const j = 0.5 * (upper - lower);
    __with_memory__((size_t)(5 * N) * sizeof(double), ^(void * _Nonnull const memory) {
        double * const a = (double *)memory;
        double * const u = a + N;
        double * const v = u + N;
        double * const p = v + N;
        double const jx = j.x, mx = j.x + lower.x;
        double const jy = j.y, my = j.y + lower.y;
        vDSP_vsmsaD(object->factor, 1, &jx, &mx, u, 1, (vDSP_Length)N);
        vDSP_vsmsaD(object->factor, 1, &jy, &my, v, 1, (vDSP_Length)N);
        double const * const w1d = object->factor + N;
        for (intptr_t k = 0; k < N; ++k) {
            __fill__(u[k], p, 2, N);
            __copy__(v, 1, p + 1, 2, N);
            integrand((simd_double2 const *)p, a, N);
            result += w1d[k] * ddot_(&N_lp, a, &kGLStride1, w1d, &kGLStride1);
        }
    });
    return j.x * j.y * result;
}

__attribute__((__overloadable__))
double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                               simd_double2 const lower, simd_double2 const upper,
                               double (^ __attribute__((noescape)) _Nonnull const integrand)(simd_double2 const)) {
    return gl_quadrature_integrate(object, lower, upper, ^(simd_double2 const * _Nonnull pts, double * _Nonnull vals, intptr_t const n2) {
        for (intptr_t k = 0; k < n2; ++k) vals[k] = integrand(pts[k]);
    });
}

/* 1D Complex Quadrature */
__attribute__((__overloadable__))
__complex double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                                         double const lower, double const upper,
                                         void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                             double const * _Nonnull const,
                                             __complex double * _Nonnull const,
                                             intptr_t const)) {
    intptr_t const N = object->length;
    gl_lapack_int const N_lp = (gl_lapack_int)N;
    double stack_mem[3 * GL_MAX_STACK_N] __attribute__((aligned(16)));
    double * const memory = (N <= GL_MAX_STACK_N)
        ? stack_mem
        : (double *)CFAllocatorAllocate(kCFAllocatorDefault, (CFIndex)(3 * N * sizeof(double)), 0);
    if (!memory) return 0.0;

    __complex double result = 0.0;
    double const alpha = 0.5 * (upper - lower);
    double const mid   = alpha + lower;
    double const zero  = 0.0;
    vDSP_vsmsaD(object->factor, 1, &alpha, &mid, memory + 2 * N, 1, (vDSP_Length)N);
    integrand(memory + 2 * N, (__complex double *)memory, N);
    dgemv_("N", &kGLStride2, &N_lp, &alpha,
           memory, &kGLStride2,
           object->factor + N, &kGLStride1,
           &zero, (double *)&result, &kGLStride1);
    if (memory != stack_mem) CFAllocatorDeallocate(kCFAllocatorDefault, memory);
    return result;
}

__attribute__((__overloadable__))
__complex double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                                         double const lower, double const upper,
                                         __complex double (^ __attribute__((noescape)) _Nonnull const integrand)(double const)) {
    return gl_quadrature_integrate(object, lower, upper, ^(double const * _Nonnull x, __complex double * _Nonnull y, intptr_t const len) {
        for (intptr_t k = 0; k < len; ++k) y[k] = integrand(x[k]);
    });
}

/* 2D Complex Quadrature: Flattened N^2 grid + BLAS outer-product weights + single dgemv_ */
__attribute__((__overloadable__))
__complex double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                                         simd_double2 const lower, simd_double2 const upper,
                                         void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                             simd_double2 const * _Nonnull const,
                                             __complex double * _Nonnull const,
                                             intptr_t const)) {
    intptr_t const N = object->length;
    intptr_t const N2 = N * N;
    gl_lapack_int const N_lp = (gl_lapack_int)N;
    gl_lapack_int const N2_lp = (gl_lapack_int)N2;

    if (N <= GL_MAX_STACK_N) {
        simd_double2 stack_pts[GL_MAX_STACK_N2] __attribute__((aligned(16)));
        double stack_w2d[GL_MAX_STACK_N2];
        __complex double stack_vals[GL_MAX_STACK_N2] __attribute__((aligned(16)));
        double u[GL_MAX_STACK_N], v[GL_MAX_STACK_N];

        simd_double2 const j = 0.5 * (upper - lower);
        double const jx = j.x, mx = j.x + lower.x;
        double const jy = j.y, my = j.y + lower.y;
        vDSP_vsmsaD(object->factor, 1, &jx, &mx, u, 1, (vDSP_Length)N);
        vDSP_vsmsaD(object->factor, 1, &jy, &my, v, 1, (vDSP_Length)N);

        double const * const w1d = object->factor + N;
        memset(stack_w2d, 0, (size_t)N2 * sizeof(double));
        cblas_dger(CblasRowMajor, N_lp, N_lp, j.x * j.y, w1d, 1, w1d, 1, stack_w2d, N_lp);

        for (intptr_t ix = 0; ix < N; ++ix) {
            double const ux = u[ix];
            for (intptr_t iy = 0; iy < N; ++iy) {
                stack_pts[ix * N + iy] = (simd_double2){ux, v[iy]};
            }
        }

        integrand(stack_pts, stack_vals, N2);

        __complex double result = 0.0;
        double const one = 1.0, zero = 0.0;
        dgemv_("N", &kGLStride2, &N2_lp, &one,
               (double const *)stack_vals, &kGLStride2,
               stack_w2d, &kGLStride1,
               &zero, (double *)&result, &kGLStride1);
        return result;
    }

    __block __complex double result = 0.0;
    simd_double2 const j = 0.5 * (upper - lower);
    __with_memory__((size_t)(6 * N) * sizeof(double), ^(void * _Nonnull const memory) {
        double * const a = (double *)memory;
        double * const u = a + 2 * N;
        double * const v = u + N;
        double * const p = v + N;
        double const jx = j.x, mx = j.x + lower.x;
        double const jy = j.y, my = j.y + lower.y;
        double const one = 1.0;
        vDSP_vsmsaD(object->factor, 1, &jx, &mx, u, 1, (vDSP_Length)N);
        vDSP_vsmsaD(object->factor, 1, &jy, &my, v, 1, (vDSP_Length)N);
        for (intptr_t k = 0; k < N; ++k) {
            __fill__(u[k], p, 2, N);
            __copy__(v, 1, p + 1, 2, N);
            integrand((simd_double2 const *)p, (__complex double *)a, N);
            dgemv_("N", &kGLStride2, &N_lp,
                   object->factor + N + k,
                   a, &kGLStride2,
                   object->factor + N, &kGLStride1,
                   &one, (double *)&result, &kGLStride1);
        }
    });
    return j.x * j.y * result;
}

__attribute__((__overloadable__))
__complex double gl_quadrature_integrate(gl_quadrature_t const * _Nonnull const object,
                                         simd_double2 const lower, simd_double2 const upper,
                                         __complex double (^ __attribute__((noescape)) _Nonnull const integrand)(simd_double2 const)) {
    return gl_quadrature_integrate(object, lower, upper, ^(simd_double2 const * _Nonnull pts, __complex double * _Nonnull vals, intptr_t const n2) {
        for (intptr_t k = 0; k < n2; ++k) vals[k] = integrand(pts[k]);
    });
}

/* Helper: 1D Johnston Sinh-transformation mapping canonical GL [-1, +1] -> [lo, hi]
 * clustered around target projection `u0` at standoff height `b` */
static void map_sinh_1d(double const * _Nonnull const gl_t,
                        double const * _Nonnull const gl_w,
                        intptr_t const N,
                        double const lo, double const hi,
                        double const u0, double const b_raw,
                        double * _Nonnull const out_u,
                        double * _Nonnull const out_w) {
    double const b = fmax(1.0e-3, b_raw);
    double const eta_lo = asinh((lo - u0) / b);
    double const eta_hi = asinh((hi - u0) / b);
    double const mu  = 0.5 * (eta_hi - eta_lo);
    double const mid = 0.5 * (eta_hi + eta_lo);

    double tau[GL_MAX_STACK_N];
    double sh[GL_MAX_STACK_N];
    double ch[GL_MAX_STACK_N];
    int const n_i = (int)N;

    vDSP_vsmsaD(gl_t, 1, &mu, &mid, tau, 1, (vDSP_Length)N);
    vvsinh(sh, tau, &n_i);
    vvcosh(ch, tau, &n_i);

    vDSP_vsmsaD(sh, 1, &b, &u0, out_u, 1, (vDSP_Length)N);
    double const jac_scale = b * mu;
    vDSP_vmulD(gl_w, 1, ch, 1, out_w, 1, (vDSP_Length)N);
    vDSP_vsmulD(out_w, 1, &jac_scale, out_w, 1, (vDSP_Length)N);
}

__attribute__((__overloadable__))
__complex double gl_quadrature_integrate_sinh(gl_quadrature_t const * _Nonnull const object,
                                              simd_double2 const lower, simd_double2 const upper,
                                              simd_double2 const proj, double const standoff,
                                              void (^ __attribute__((noescape)) _Nonnull const integrand)(
                                                  simd_double2 const * _Nonnull const,
                                                  __complex double * _Nonnull const,
                                                  intptr_t const)) {
    intptr_t const N = object->length;
    intptr_t const N2 = N * N;
    gl_lapack_int const N_lp = (gl_lapack_int)N;
    gl_lapack_int const N2_lp = (gl_lapack_int)N2;
    if (N > GL_MAX_STACK_N) return 0.0;

    double u[GL_MAX_STACK_N], wu[GL_MAX_STACK_N];
    double v[GL_MAX_STACK_N], wv[GL_MAX_STACK_N];
    double const * const gl_t = object->factor;
    double const * const gl_w = object->factor + N;

    map_sinh_1d(gl_t, gl_w, N, lower.x, upper.x, proj.x, standoff, u, wu);
    map_sinh_1d(gl_t, gl_w, N, lower.y, upper.y, proj.y, standoff, v, wv);

    double stack_w2d[GL_MAX_STACK_N2];
    memset(stack_w2d, 0, (size_t)N2 * sizeof(double));
    cblas_dger(CblasRowMajor, N_lp, N_lp, 1.0, wu, 1, wv, 1, stack_w2d, N_lp);

    simd_double2 stack_pts[GL_MAX_STACK_N2] __attribute__((aligned(16)));
    __complex double stack_vals[GL_MAX_STACK_N2] __attribute__((aligned(16)));

    for (intptr_t ix = 0; ix < N; ++ix) {
        double const ux = u[ix];
        for (intptr_t iy = 0; iy < N; ++iy) {
            stack_pts[ix * N + iy] = (simd_double2){ux, v[iy]};
        }
    }

    integrand(stack_pts, stack_vals, N2);

    __complex double result = 0.0;
    double const one = 1.0, zero = 0.0;
    dgemv_("N", &kGLStride2, &N2_lp, &one,
           (double const *)stack_vals, &kGLStride2,
           stack_w2d, &kGLStride1,
           &zero, (double *)&result, &kGLStride1);
    return result;
}

//
//  psp_direct_bem.c
//  MUTE — Matrix-Free 2D & 3D Direct Helmholtz BEM Kernels
//         (Kirchhoff-Helmholtz, Burton-Miller, Tolerance-Driven Adaptive Quadrature, Hybrid Near-Field CSR)
//
#include "psp_direct_bem.h"
#include <complex.h>
#include <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define PSP_INV_2PI  0.15915494309189533576888376337251436
#define PSP_INV_4PI  0.07957747154594766788444188168625718
#define PSP_EPS_F32  1.1920928955078125e-7
#define PSP_EULER    0.57721566490153286060651209008240243

/* ========================================================================= *
 *  Complex Arithmetic Helpers
 * ========================================================================= */

static inline PSPDirectBEMComplex c_make(double re, double im) {
    PSPDirectBEMComplex z = { re, im };
    return z;
}

static inline PSPDirectBEMComplex c_zero(void) {
    return c_make(0.0, 0.0);
}

static inline bool c_is_zero(PSPDirectBEMComplex a) {
    return a.re == 0.0 && a.im == 0.0;
}

static inline PSPDirectBEMComplex c_add(PSPDirectBEMComplex a, PSPDirectBEMComplex b) {
    return c_make(a.re + b.re, a.im + b.im);
}

static inline PSPDirectBEMComplex c_sub(PSPDirectBEMComplex a, PSPDirectBEMComplex b) {
    return c_make(a.re - b.re, a.im - b.im);
}

static inline PSPDirectBEMComplex c_neg(PSPDirectBEMComplex a) {
    return c_make(-a.re, -a.im);
}

static inline PSPDirectBEMComplex c_conj(PSPDirectBEMComplex a) {
    return c_make(a.re, -a.im);
}

static inline PSPDirectBEMComplex c_scale(PSPDirectBEMComplex a, double s) {
    return c_make(a.re * s, a.im * s);
}

static inline PSPDirectBEMComplex c_mul(PSPDirectBEMComplex a, PSPDirectBEMComplex b) {
    return c_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

static inline PSPDirectBEMComplex c_fma(PSPDirectBEMComplex a, PSPDirectBEMComplex b, PSPDirectBEMComplex acc) {
    return c_make(fma(a.re, b.re, fma(-a.im, b.im, acc.re)),
                  fma(a.re, b.im, fma(a.im, b.re, acc.im)));
}

static inline double c_abs2(PSPDirectBEMComplex a) {
    return a.re * a.re + a.im * a.im;
}

static inline double c_abs(PSPDirectBEMComplex a) {
    return hypot(a.re, a.im);
}

static inline PSPDirectBEMComplex c_div(PSPDirectBEMComplex a, PSPDirectBEMComplex b) {
    double ar = fabs(b.re), ai = fabs(b.im);
    if (ar >= ai) {
        double r = b.im / b.re;
        double d = b.re + b.im * r;
        return c_make((a.re + a.im * r) / d, (a.im - a.re * r) / d);
    } else {
        double r = b.re / b.im;
        double d = b.im + b.re * r;
        return c_make((a.re * r + a.im) / d, (a.im * r - a.re) / d);
    }
}

/* exp(i * z) = exp(-z.im) * (cos(z.re) + i * sin(z.re)) */
static inline PSPDirectBEMComplex c_exp_iz(PSPDirectBEMComplex z) {
    double damp = (z.im == 0.0) ? 1.0 : exp(-z.im);
    return c_make(damp * cos(z.re), damp * sin(z.re));
}

/* ========================================================================= *
 *  Static Gauss-Legendre Rules on [-1, 1] & Dunavant Triangle Rules
 * ========================================================================= */

static const double GL4_X[4] = {
    -0.86113631159405257522, -0.33998104358485626480,
     0.33998104358485626480,  0.86113631159405257522
};
static const double GL4_W[4] = {
     0.34785484513745385737,  0.65214515486254614263,
     0.65214515486254614263,  0.34785484513745385737
};

static const double GL8_X[8] = {
    -0.96028985649753623168, -0.79666647741362673959,
    -0.52553240991632898582, -0.18343464249564980494,
     0.18343464249564980494,  0.52553240991632898582,
     0.79666647741362673959,  0.96028985649753623168
};
static const double GL8_W[8] = {
     0.10122853629037625915,  0.22238103445337447054,
     0.31370664587788728734,  0.36268378337836198297,
     0.36268378337836198297,  0.31370664587788728734,
     0.22238103445337447054,  0.10122853629037625915
};

static const double GL12_X[12] = {
    -0.98156063424671925069, -0.90411725637047485668,
    -0.76990267419430468704, -0.58731795428661744730,
    -0.36783149899818019375, -0.12523340851146891547,
     0.12523340851146891547,  0.36783149899818019375,
     0.58731795428661744730,  0.76990267419430468704,
     0.90411725637047485668,  0.98156063424671925069
};
static const double GL12_W[12] = {
     0.04717533638651182719,  0.10693932599531843096,
     0.16007832854334622633,  0.20316742672306592175,
     0.23349253653835480876,  0.24914704581340278500,
     0.24914704581340278500,  0.23349253653835480876,
     0.20316742672306592175,  0.16007832854334622633,
     0.10693932599531843096,  0.04717533638651182719
};

/* Dunavant 7-point degree-5 symmetric rule on reference triangle (weights sum to 1). */
#define DUN7_A1 0.79742698535308732240  /* (9 + 2*sqrt(15)) / 21 */
#define DUN7_B1 0.10128650732345633880  /* (6 -   sqrt(15)) / 21 */
#define DUN7_A2 0.05971587178976982046  /* (9 - 2*sqrt(15)) / 21 */
#define DUN7_B2 0.47014206410511508977  /* (6 +   sqrt(15)) / 21 */
#define DUN7_W0 0.22500000000000000000  /* 9 / 40 */
#define DUN7_W1 0.12593918054482715260  /* (155 - sqrt(15)) / 1200 */
#define DUN7_W2 0.13239415278850618074  /* (155 + sqrt(15)) / 1200 */

static const double TRI7_U[7] = {
    1.0 / 3.0,
    DUN7_A1, DUN7_B1, DUN7_B1,
    DUN7_A2, DUN7_B2, DUN7_B2
};
static const double TRI7_V[7] = {
    1.0 / 3.0,
    DUN7_B1, DUN7_A1, DUN7_B1,
    DUN7_B2, DUN7_A2, DUN7_B2
};
static const double TRI7_W[7] = {
    DUN7_W0,
    DUN7_W1, DUN7_W1, DUN7_W1,
    DUN7_W2, DUN7_W2, DUN7_W2
};

typedef struct {
    PSPDirectBEMComplex V;
    PSPDirectBEMComplex K;
    PSPDirectBEMComplex Kp;
    PSPDirectBEMComplex H;
} LayerQuad;

static inline LayerQuad layer_zero(void) {
    LayerQuad q = { c_zero(), c_zero(), c_zero(), c_zero() };
    return q;
}

static inline LayerQuad layer_add(LayerQuad a, LayerQuad b) {
    LayerQuad q = {
        c_add(a.V,  b.V),
        c_add(a.K,  b.K),
        c_add(a.Kp, b.Kp),
        c_add(a.H,  b.H)
    };
    return q;
}

static inline bool layer_converged(const LayerQuad *coarse, const LayerQuad *fine,
                                   bool need_V, bool need_K, bool need_Kp, bool need_H,
                                   double tol) {
    const double tol2 = tol * tol;
    const double abs_floor2 = 1e-26;
    if (need_V) {
        double d2 = c_abs2(c_sub(fine->V, coarse->V));
        double n2 = c_abs2(fine->V);
        if (d2 > tol2 * n2 + abs_floor2) return false;
    }
    if (need_K) {
        double d2 = c_abs2(c_sub(fine->K, coarse->K));
        double n2 = c_abs2(fine->K);
        if (d2 > tol2 * n2 + abs_floor2) return false;
    }
    if (need_Kp) {
        double d2 = c_abs2(c_sub(fine->Kp, coarse->Kp));
        double n2 = c_abs2(fine->Kp);
        if (d2 > tol2 * n2 + abs_floor2) return false;
    }
    if (need_H) {
        double d2 = c_abs2(c_sub(fine->H, coarse->H));
        double n2 = c_abs2(fine->H);
        if (d2 > tol2 * n2 + abs_floor2) return false;
    }
    return true;
}

static inline int singularity_order_for(uint8_t bc_kind, bool use_beta) {
    if (use_beta && bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET) return 3; /* H */
    if (bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET || use_beta) return 2; /* K or K' */
    return 1; /* V */
}

/* Complex Hankel functions H_0^(1)(z) and H_1^(1)(z) for Re(z) >= 0, Im(z) >= 0, |z| > 0.
 * - Real axis (z.im == 0): direct libm j0/y0/j1/y1.
 * - |z| <= 4: ascending power series (machine precision, zero cancellation).
 * - |z| > 4: steepest-descent quadrature along cosh(t) = 1 + i u^2 / z (pure exp(-u^2) decay). */
static void c_hankel01(PSPDirectBEMComplex z_in,
                       bool need_H0, bool need_H1,
                       PSPDirectBEMComplex *H0_out,
                       PSPDirectBEMComplex *H1_out) {
    if (z_in.im == 0.0) {
        if (need_H0) *H0_out = c_make(j0(z_in.re), y0(z_in.re));
        if (need_H1) *H1_out = c_make(j1(z_in.re), y1(z_in.re));
        return;
    }

    double az = c_abs(z_in);
    double complex z = z_in.re + z_in.im * I;

    if (az <= 4.0) {
        double complex half_z = 0.5 * z;
        double complex neg_hz2 = -(half_z * half_z);
        double complex log_term = clog(half_z) + PSP_EULER;

        double complex j0_s = 1.0;
        double complex y0_s = 0.0;
        double complex j1_s = half_z;
        double complex y1_s = -half_z; /* m = 0 term: -half_z * (H_0 + H_1) = -half_z * (0 + 1) */

        double complex term0 = 1.0;
        double harmonic = 0.0;
        for (int m = 1; m <= 24; ++m) {
            double inv_m = 1.0 / (double)m;
            term0 *= neg_hz2 * (inv_m * inv_m);
            harmonic += inv_m;
            j0_s += term0;
            y0_s += term0 * harmonic;
            if (need_H1) {
                double complex term1 = term0 * half_z / (double)(m + 1);
                j1_s += term1;
                y1_s += term1 * (harmonic + harmonic + 1.0 / (double)(m + 1));
            }
            if (cabs(term0) < 1e-17 * cabs(j0_s)) break;
        }
        const double two_over_pi = 2.0 / M_PI;
        if (need_H0) {
            double complex y0_v = two_over_pi * (log_term * j0_s - y0_s);
            double complex h0 = j0_s + I * y0_v;
            *H0_out = c_make(creal(h0), cimag(h0));
        }
        if (need_H1) {
            double complex y1_v = two_over_pi * (log_term * j1_s - 1.0 / z - 0.5 * y1_s);
            double complex h1 = j1_s + I * y1_v;
            *H1_out = c_make(creal(h1), cimag(h1));
        }
        return;
    }

    /* Steepest-descent contour quadrature on u in [0, 2.5] U [2.5, 6.5] (24 GL points) */
    const double seg_a[2] = { 0.0, 2.5 };
    const double seg_b[2] = { 2.5, 6.5 };
    double complex int0 = 0.0;
    double complex int1 = 0.0;
    double complex inv_z = 1.0 / z;

    for (int seg = 0; seg < 2; ++seg) {
        double mid = 0.5 * (seg_a[seg] + seg_b[seg]);
        double half = 0.5 * (seg_b[seg] - seg_a[seg]);
        for (int q = 0; q < 12; ++q) {
            double u = mid + half * GL12_X[q];
            double u2 = u * u;
            double w = half * GL12_W[q] * exp(-u2);
            double complex s_over_z = (I * u2) * inv_z;
            double complex inv_sq = 1.0 / csqrt(1.0 + 0.5 * s_over_z);
            if (need_H0) int0 += w * inv_sq;
            if (need_H1) int1 += w * (1.0 + s_over_z) * inv_sq;
        }
    }

    const double two_over_sqrt_pi = 1.12837916709551257390;
    double complex pref = csqrt((2.0 / M_PI) * inv_z) * two_over_sqrt_pi;
    double complex exp_iz = cexp(I * z);
    if (need_H0) {
        double complex h0 = pref * exp_iz * (0.70710678118654752440 - 0.70710678118654752440 * I) * int0;
        *H0_out = c_make(creal(h0), cimag(h0));
    }
    if (need_H1) {
        double complex h1 = pref * exp_iz * (-0.70710678118654752440 - 0.70710678118654752440 * I) * int1;
        *H1_out = c_make(creal(h1), cimag(h1));
    }
}

/* ========================================================================= *
 *  2D Helmholtz Fundamental Solution & Adaptive Layer Integrals
 * ========================================================================= */

void psp_direct_bem_2d_prepare(PSPDirectBEMElement2D *elements,
                               intptr_t count,
                               const PSPDirectBEMParams *params) {
    const bool use_beta = !c_is_zero(params->beta);
    const double k_mag = c_abs(params->wavenumber);
    const double tol = fmax(params->quad_tol, 1e-12);

    for (intptr_t j = 0; j < count; ++j) {
        double L = elements[j].length;
        if (params->quad_mode == PSP_DIRECT_BEM_QUAD_FIXED) {
            elements[j].r_safe_far = params->far_ratio * L;
            elements[j].r_safe_mid = params->near_ratio * L;
            continue;
        }
        int m = singularity_order_for(elements[j].bc_kind, use_beta);
        double Cm = (m == 1) ? (1.0 / 12.0) : (m == 2) ? 0.25 : 0.5;
        double kL = k_mag * L;
        /* 1-pt centroid oscillation error ~ (|k|*L)^2 / 24 */
        double osc1 = (kL * kL) / 24.0;
        if (osc1 >= tol) {
            elements[j].r_safe_far = DBL_MAX; /* always use >= 4-pt GL */
        } else {
            double rem = fmax(tol - osc1, 0.25 * tol);
            double r_geom = 0.5 * L * sqrt(Cm / rem);
            elements[j].r_safe_far = fmax(r_geom, 2.0 * L);
        }
        /* 4-pt GL (degree 7 -> (L/(2r))^8): safe when L/(2r) <= (tol/Cm)^(1/8) */
        double rho_mid = pow(fmin(tol / Cm, 0.5), 1.0 / 8.0);
        double r_mid = 0.5 * L / fmax(rho_mid, 0.1);
        elements[j].r_safe_mid = fmin(fmax(r_mid, 1.1 * L), 4.0 * L);
    }
}

static inline PSPDirectBEMComplex kernel2d_G(PSPDirectBEMComplex k, simd_double2 x, simd_double2 y) {
    simd_double2 d = x - y;
    double r = simd_length(d);
    if (r <= 1e-15) return c_zero();
    PSPDirectBEMComplex z = c_scale(k, r);
    PSPDirectBEMComplex H0 = c_zero(), H1 = c_zero();
    c_hankel01(z, true, false, &H0, &H1);
    return c_make(-0.25 * H0.im, 0.25 * H0.re);
}

static inline void kernel2d_point(PSPDirectBEMComplex k,
                                  simd_double2 x, simd_double2 nx,
                                  simd_double2 y, simd_double2 ny,
                                  bool need_V, bool need_K, bool need_Kp, bool need_H,
                                  double weight,
                                  LayerQuad *acc) {
    simd_double2 d = x - y;
    double r2 = simd_length_squared(d);
    if (r2 <= 1e-30) return;
    double r = sqrt(r2);
    double inv_r = 1.0 / r;
    double inv_r2 = 1.0 / r2;
    PSPDirectBEMComplex z = c_scale(k, r);

    bool need_H0 = need_V || need_H;
    bool need_H1 = need_K || need_Kp || need_H;

    PSPDirectBEMComplex H0 = c_zero(), H1 = c_zero();
    c_hankel01(z, need_H0, need_H1, &H0, &H1);
    PSPDirectBEMComplex iH0_4 = c_make(-0.25 * H0.im, 0.25 * H0.re);
    PSPDirectBEMComplex iH1_4 = c_make(-0.25 * H1.im, 0.25 * H1.re);

    if (need_V) {
        acc->V = c_add(acc->V, c_scale(iH0_4, weight));
    }

    double d_ny = (need_K || need_H) ? simd_dot(d, ny) : 0.0;
    double d_nx = (need_Kp || need_H) ? simd_dot(d, nx) : 0.0;
    PSPDirectBEMComplex k_w_inv_r = c_scale(k, weight * inv_r);

    if (need_K) {
        acc->K = c_add(acc->K, c_scale(c_mul(k_w_inv_r, iH1_4), d_ny));
    }
    if (need_Kp) {
        acc->Kp = c_add(acc->Kp, c_scale(c_mul(k_w_inv_r, iH1_4), -d_nx));
    }
    if (need_H) {
        double nx_ny = simd_dot(nx, ny);
        double geom = (d_nx * d_ny) * inv_r2;
        PSPDirectBEMComplex term1 = c_scale(iH1_4, nx_ny);
        PSPDirectBEMComplex zH0_minus_2H1 = c_sub(c_mul(z, iH0_4), c_scale(iH1_4, 2.0));
        PSPDirectBEMComplex term2 = c_scale(zH0_minus_2H1, geom);
        PSPDirectBEMComplex hval = c_mul(k_w_inv_r, c_add(term1, term2));
        acc->H = c_add(acc->H, hval);
    }
}

/* Exact/singularity-subtracted 2D self-element integrals on flat segment of length L (complex k). */
static void self_integrals_2d(PSPDirectBEMComplex k, double L,
                              bool need_V, bool need_H,
                              PSPDirectBEMComplex *V_out,
                              PSPDirectBEMComplex *H_out) {
    *V_out = c_zero();
    *H_out = c_zero();
    if (L <= 0.0) return;

    const double halfL = 0.5 * L;
    const double mid = 0.5 * halfL;
    const PSPDirectBEMComplex k2 = c_mul(k, k);

    if (need_V) {
        PSPDirectBEMComplex smooth = c_zero();
        for (int q = 0; q < 12; ++q) {
            double r = mid * (1.0 + GL12_X[q]);
            double w = 2.0 * mid * GL12_W[q];
            PSPDirectBEMComplex z = c_scale(k, r);
            PSPDirectBEMComplex H0 = c_zero(), H1 = c_zero();
            c_hankel01(z, true, false, &H0, &H1);
            PSPDirectBEMComplex iH0_4 = c_make(-0.25 * H0.im, 0.25 * H0.re);
            smooth.re += w * (iH0_4.re + PSP_INV_2PI * log(r));
            smooth.im += w * iH0_4.im;
        }
        double analytic = -L * PSP_INV_2PI * (log(halfL) - 1.0);
        *V_out = c_make(smooth.re + analytic, smooth.im);
    }

    if (need_H) {
        PSPDirectBEMComplex smooth = c_zero();
        for (int q = 0; q < 12; ++q) {
            double r = mid * (1.0 + GL12_X[q]);
            double w = 2.0 * mid * GL12_W[q];
            double inv_r = 1.0 / r;
            PSPDirectBEMComplex z = c_scale(k, r);
            PSPDirectBEMComplex H0 = c_zero(), H1 = c_zero();
            c_hankel01(z, false, true, &H0, &H1);
            PSPDirectBEMComplex iH1_4 = c_make(-0.25 * H1.im, 0.25 * H1.re);
            PSPDirectBEMComplex kiH1_r = c_scale(c_mul(k, iH1_4), inv_r);
            double log_coeff = 0.5 * PSP_INV_2PI * log(r);
            smooth.re += w * (kiH1_r.re - PSP_INV_2PI * (inv_r * inv_r) + k2.re * log_coeff);
            smooth.im += w * (kiH1_r.im + k2.im * log_coeff);
        }
        double analytic_fp = -2.0 / (M_PI * L);
        double log_scale = -0.5 * L * PSP_INV_2PI * (log(halfL) - 1.0);
        *H_out = c_make(smooth.re + analytic_fp + k2.re * log_scale,
                        smooth.im + k2.im * log_scale);
    }
}

static inline LayerQuad seg_gl4_2d(PSPDirectBEMComplex k,
                                   simd_double2 x, simd_double2 nx,
                                   simd_double2 a, simd_double2 b, simd_double2 ny,
                                   bool need_V, bool need_K, bool need_Kp, bool need_H) {
    LayerQuad q = layer_zero();
    simd_double2 c = 0.5 * (a + b);
    simd_double2 h = 0.5 * (b - a);
    double half_L = simd_length(h);
    for (int g = 0; g < 4; ++g) {
        simd_double2 y = c + h * GL4_X[g];
        kernel2d_point(k, x, nx, y, ny, need_V, need_K, need_Kp, need_H, half_L * GL4_W[g], &q);
    }
    return q;
}

static LayerQuad seg_adaptive_2d(PSPDirectBEMComplex k,
                                 simd_double2 x, simd_double2 nx,
                                 simd_double2 a, simd_double2 b, simd_double2 ny,
                                 bool need_V, bool need_K, bool need_Kp, bool need_H,
                                 double tol, int depth, int max_depth,
                                 LayerQuad coarse) {
    simd_double2 m = 0.5 * (a + b);
    LayerQuad left  = seg_gl4_2d(k, x, nx, a, m, ny, need_V, need_K, need_Kp, need_H);
    LayerQuad right = seg_gl4_2d(k, x, nx, m, b, ny, need_V, need_K, need_Kp, need_H);
    LayerQuad fine  = layer_add(left, right);

    if (depth >= max_depth || layer_converged(&coarse, &fine, need_V, need_K, need_Kp, need_H, tol)) {
        return fine;
    }

    double sub_tol = 0.7071067811865475 * tol;
    LayerQuad r_left  = seg_adaptive_2d(k, x, nx, a, m, ny, need_V, need_K, need_Kp, need_H, sub_tol, depth + 1, max_depth, left);
    LayerQuad r_right = seg_adaptive_2d(k, x, nx, m, b, ny, need_V, need_K, need_Kp, need_H, sub_tol, depth + 1, max_depth, right);
    return layer_add(r_left, r_right);
}

static LayerQuad integrate_segment_2d(const PSPDirectBEMParams *params,
                                      simd_double2 x, simd_double2 nx,
                                      const PSPDirectBEMElement2D *src,
                                      bool need_V, bool need_K, bool need_Kp, bool need_H) {
    LayerQuad q = layer_zero();
    double L = src->length;
    if (L <= 0.0) return q;

    const PSPDirectBEMComplex k = params->wavenumber;
    const double rc = simd_distance(x, src->centroid);

    if (rc > src->r_safe_far) {
        kernel2d_point(k, x, nx, src->centroid, src->normal,
                       need_V, need_K, need_Kp, need_H, L, &q);
        return q;
    }

    if (rc > src->r_safe_mid) {
        return seg_gl4_2d(k, x, nx, src->p0, src->p1, src->normal, need_V, need_K, need_Kp, need_H);
    }

    if (params->quad_mode == PSP_DIRECT_BEM_QUAD_FIXED || params->quad_max_depth <= 0) {
        simd_double2 half_vec = 0.5 * (src->p1 - src->p0);
        double half_L = 0.5 * L;
        for (int g = 0; g < 8; ++g) {
            simd_double2 y = src->centroid + half_vec * GL8_X[g];
            kernel2d_point(k, x, nx, y, src->normal,
                           need_V, need_K, need_Kp, need_H, half_L * GL8_W[g], &q);
        }
        return q;
    }

    LayerQuad coarse = seg_gl4_2d(k, x, nx, src->p0, src->p1, src->normal, need_V, need_K, need_Kp, need_H);
    return seg_adaptive_2d(k, x, nx, src->p0, src->p1, src->normal,
                           need_V, need_K, need_Kp, need_H,
                           params->quad_tol, 1, params->quad_max_depth, coarse);
}

static inline PSPDirectBEMComplex combine_column_entry(const LayerQuad *L,
                                                       uint8_t bc_kind,
                                                       PSPDirectBEMComplex bc_alpha,
                                                       PSPDirectBEMComplex beta,
                                                       bool is_diag) {
    const double half = is_diag ? 0.5 : 0.0;
    const bool use_beta = !c_is_zero(beta);

    if (bc_kind == PSP_DIRECT_BEM_BC_NEUMANN) {
        PSPDirectBEMComplex res = c_make(L->K.re + half, L->K.im);
        if (use_beta) {
            res = c_fma(beta, L->H, res);
        }
        return res;
    } else if (bc_kind == PSP_DIRECT_BEM_BC_DIRICHLET) {
        PSPDirectBEMComplex res = c_neg(L->V);
        if (use_beta) {
            PSPDirectBEMComplex term = c_make(half - L->Kp.re, -L->Kp.im);
            res = c_fma(beta, term, res);
        }
        return res;
    } else {
        PSPDirectBEMComplex Ap = c_make(L->K.re + half, L->K.im);
        PSPDirectBEMComplex Aq = c_neg(L->V);
        if (use_beta) {
            Ap = c_fma(beta, L->H, Ap);
            PSPDirectBEMComplex term = c_make(half - L->Kp.re, -L->Kp.im);
            Aq = c_fma(beta, term, Aq);
        }
        return c_fma(bc_alpha, Aq, Ap);
    }
}

static inline PSPDirectBEMComplex entry_2d(const PSPDirectBEMElement2D *elements,
                                           const PSPDirectBEMComplex *diag,
                                           intptr_t row, intptr_t col,
                                           const PSPDirectBEMParams *params) {
    if (row == col) return diag[row];

    const PSPDirectBEMElement2D *target = &elements[row];
    const PSPDirectBEMElement2D *source = &elements[col];
    const bool use_beta = !c_is_zero(params->beta);

    bool need_V  = (source->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_K  = (source->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);
    bool need_Kp = use_beta && need_V;
    bool need_H  = use_beta && need_K;

    LayerQuad L = integrate_segment_2d(params,
                                       target->centroid, target->normal,
                                       source,
                                       need_V, need_K, need_Kp, need_H);
    return combine_column_entry(&L, source->bc_kind, source->bc_alpha, params->beta, false);
}

/* ========================================================================= *
 *  2D Public Entry Points
 * ========================================================================= */

typedef struct {
    const PSPDirectBEMElement2D *elements;
    const PSPDirectBEMComplex *diag;
    intptr_t count;
    const PSPDirectBEMParams *params;
    bool accumulate;
    enum CBLAS_TRANSPOSE trans;
    intptr_t nrhs;
    const PSPDirectBEMComplex *X;
    intptr_t ldX;
    PSPDirectBEMComplex *Y;
    intptr_t ldY;
} Matvec2DContext;

static void diag_2d_worker(void *ctx_ptr, size_t idx) {
    Matvec2DContext *ctx = (Matvec2DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    const PSPDirectBEMElement2D *el = &ctx->elements[i];
    const bool use_beta = !c_is_zero(ctx->params->beta);

    bool need_V = (el->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_H = use_beta && (el->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);

    LayerQuad L = layer_zero();
    self_integrals_2d(ctx->params->wavenumber, el->length, need_V, need_H, &L.V, &L.H);
    ctx->Y[i] = combine_column_entry(&L, el->bc_kind, el->bc_alpha, ctx->params->beta, true);
}

void psp_direct_bem_2d_diagonal(const PSPDirectBEMElement2D *elements,
                                intptr_t count,
                                const PSPDirectBEMParams *params,
                                PSPDirectBEMComplex *diag_out) {
    if (count <= 0) return;
    Matvec2DContext ctx = { elements, NULL, count, params, false, CblasNoTrans, 1, NULL, 0, diag_out, count };
    if (count >= 64) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, diag_2d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) diag_2d_worker(&ctx, (size_t)i);
    }
}

static void matvec_2d_worker(void *ctx_ptr, size_t idx) {
    Matvec2DContext *ctx = (Matvec2DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t n = ctx->count;
    intptr_t nrhs = ctx->nrhs;

    if (nrhs == 1) {
        PSPDirectBEMComplex sum = ctx->accumulate ? ctx->Y[i] : c_zero();
        if (ctx->trans == CblasNoTrans) {
            for (intptr_t j = 0; j < n; ++j) {
                PSPDirectBEMComplex a = entry_2d(ctx->elements, ctx->diag, i, j, ctx->params);
                sum = c_fma(a, ctx->X[j], sum);
            }
        } else if (ctx->trans == CblasTrans) {
            for (intptr_t j = 0; j < n; ++j) {
                PSPDirectBEMComplex a = entry_2d(ctx->elements, ctx->diag, j, i, ctx->params);
                sum = c_fma(a, ctx->X[j], sum);
            }
        } else {
            for (intptr_t j = 0; j < n; ++j) {
                PSPDirectBEMComplex a = c_conj(entry_2d(ctx->elements, ctx->diag, j, i, ctx->params));
                sum = c_fma(a, ctx->X[j], sum);
            }
        }
        ctx->Y[i] = sum;
        return;
    }

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < nrhs; ++c) {
            ctx->Y[i + c * ctx->ldY] = c_zero();
        }
    }
    for (intptr_t j = 0; j < n; ++j) {
        PSPDirectBEMComplex a;
        if (ctx->trans == CblasNoTrans) {
            a = entry_2d(ctx->elements, ctx->diag, i, j, ctx->params);
        } else if (ctx->trans == CblasTrans) {
            a = entry_2d(ctx->elements, ctx->diag, j, i, ctx->params);
        } else {
            a = c_conj(entry_2d(ctx->elements, ctx->diag, j, i, ctx->params));
        }
        for (intptr_t c = 0; c < nrhs; ++c) {
            ctx->Y[i + c * ctx->ldY] = c_fma(a, ctx->X[j + c * ctx->ldX], ctx->Y[i + c * ctx->ldY]);
        }
    }
}

void psp_direct_bem_2d_matvec(const PSPDirectBEMElement2D *elements,
                              const PSPDirectBEMComplex *diag,
                              intptr_t count,
                              const PSPDirectBEMParams *params,
                              bool accumulate,
                              enum CBLAS_TRANSPOSE trans,
                              intptr_t nrhs,
                              const PSPDirectBEMComplex *X,
                              intptr_t ldX,
                              PSPDirectBEMComplex *Y,
                              intptr_t ldY) {
    if (count <= 0 || nrhs <= 0) return;
    Matvec2DContext ctx = { elements, diag, count, params, accumulate, trans, nrhs, X, ldX, Y, ldY };
    if (count >= 32) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, matvec_2d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) matvec_2d_worker(&ctx, (size_t)i);
    }
}

static void bc_rhs_2d_worker(void *ctx_ptr, size_t idx) {
    Matvec2DContext *ctx = (Matvec2DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t n = ctx->count;
    const PSPDirectBEMElement2D *target = &ctx->elements[i];
    const bool use_beta = !c_is_zero(ctx->params->beta);

    PSPDirectBEMComplex sum = c_zero();
    for (intptr_t j = 0; j < n; ++j) {
        const PSPDirectBEMElement2D *source = &ctx->elements[j];
        if (c_is_zero(source->bc_value)) continue;

        LayerQuad L = layer_zero();
        if (source->bc_kind == PSP_DIRECT_BEM_BC_DIRICHLET) {
            if (i == j) {
                self_integrals_2d(ctx->params->wavenumber, source->length, false, use_beta, &L.V, &L.H);
                PSPDirectBEMComplex coeff = c_make(0.5, 0.0);
                if (use_beta) coeff = c_fma(ctx->params->beta, L.H, coeff);
                sum = c_sub(sum, c_mul(coeff, source->bc_value));
            } else {
                L = integrate_segment_2d(ctx->params,
                                         target->centroid, target->normal,
                                         source,
                                         false, true, false, use_beta);
                PSPDirectBEMComplex coeff = L.K;
                if (use_beta) coeff = c_fma(ctx->params->beta, L.H, coeff);
                sum = c_sub(sum, c_mul(coeff, source->bc_value));
            }
        } else {
            if (i == j) {
                self_integrals_2d(ctx->params->wavenumber, source->length, true, false, &L.V, &L.H);
                PSPDirectBEMComplex coeff = L.V;
                if (use_beta) coeff = c_sub(coeff, c_scale(ctx->params->beta, 0.5));
                sum = c_fma(coeff, source->bc_value, sum);
            } else {
                L = integrate_segment_2d(ctx->params,
                                         target->centroid, target->normal,
                                         source,
                                         true, false, use_beta, false);
                PSPDirectBEMComplex coeff = L.V;
                if (use_beta) coeff = c_fma(ctx->params->beta, L.Kp, coeff);
                sum = c_fma(coeff, source->bc_value, sum);
            }
        }
    }

    for (intptr_t c = 0; c < ctx->nrhs; ++c) {
        ctx->Y[i + c * ctx->ldY] = c_add(ctx->Y[i + c * ctx->ldY], sum);
    }
}

void psp_direct_bem_2d_add_bc_rhs(const PSPDirectBEMElement2D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params,
                                  intptr_t nrhs,
                                  PSPDirectBEMComplex *B,
                                  intptr_t ldB) {
    if (count <= 0 || nrhs <= 0) return;
    bool any_nonzero = false;
    for (intptr_t j = 0; j < count; ++j) {
        if (!c_is_zero(elements[j].bc_value)) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) return;

    Matvec2DContext ctx = { elements, NULL, count, params, true, CblasNoTrans, nrhs, NULL, 0, B, ldB };
    if (count >= 32) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, bc_rhs_2d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) bc_rhs_2d_worker(&ctx, (size_t)i);
    }
}

void psp_direct_bem_2d_incident_monopoles(const PSPDirectBEMElement2D *elements,
                                          intptr_t count,
                                          const PSPDirectBEMParams *params,
                                          const simd_double2 *sources,
                                          intptr_t ns,
                                          PSPDirectBEMComplex *B,
                                          intptr_t ldB) {
    const PSPDirectBEMComplex k = params->wavenumber;
    const PSPDirectBEMComplex beta = params->beta;
    const bool use_beta = !c_is_zero(beta);

    for (intptr_t s = 0; s < ns; ++s) {
        simd_double2 xs = sources[s];
        for (intptr_t i = 0; i < count; ++i) {
            simd_double2 d = elements[i].centroid - xs;
            double r = simd_length(d);
            if (r <= 1e-15) {
                B[i + s * ldB] = c_zero();
                continue;
            }
            PSPDirectBEMComplex z = c_scale(k, r);
            PSPDirectBEMComplex H0 = c_zero(), H1 = c_zero();
            c_hankel01(z, true, use_beta, &H0, &H1);
            PSPDirectBEMComplex p_inc = c_make(-0.25 * H0.im, 0.25 * H0.re);
            if (use_beta) {
                double d_nx = simd_dot(d, elements[i].normal);
                PSPDirectBEMComplex iH1_4 = c_make(-0.25 * H1.im, 0.25 * H1.re);
                PSPDirectBEMComplex dp_dn = c_scale(c_mul(k, iH1_4), -d_nx / r);
                p_inc = c_fma(beta, dp_dn, p_inc);
            }
            B[i + s * ldB] = p_inc;
        }
    }
}

void psp_direct_bem_2d_monopole_field(PSPDirectBEMComplex wavenumber,
                                      const simd_double2 *sources,
                                      intptr_t ns,
                                      const simd_double2 *receivers,
                                      intptr_t nr,
                                      PSPDirectBEMComplex *out,
                                      intptr_t ldOut) {
    for (intptr_t s = 0; s < ns; ++s) {
        simd_double2 xs = sources[s];
        for (intptr_t r = 0; r < nr; ++r) {
            out[r + s * ldOut] = kernel2d_G(wavenumber, receivers[r], xs);
        }
    }
}

typedef struct {
    const PSPDirectBEMElement2D *elements;
    intptr_t count;
    const PSPDirectBEMParams *params;
    const PSPDirectBEMComplex *p;
    intptr_t ldP;
    const PSPDirectBEMComplex *q;
    intptr_t ldQ;
    intptr_t nrhs;
    const simd_double2 *receivers;
    intptr_t nr;
    bool accumulate;
    PSPDirectBEMComplex *out;
    intptr_t ldOut;
} Eval2DContext;

static void eval_2d_worker(void *ctx_ptr, size_t idx) {
    Eval2DContext *ctx = (Eval2DContext *)ctx_ptr;
    intptr_t r = (intptr_t)idx;
    simd_double2 xr = ctx->receivers[r];
    simd_double2 dummy_n = simd_make_double2(0.0, 0.0);

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < ctx->nrhs; ++c) {
            ctx->out[r + c * ctx->ldOut] = c_zero();
        }
    }

    for (intptr_t j = 0; j < ctx->count; ++j) {
        LayerQuad L = integrate_segment_2d(ctx->params,
                                           xr, dummy_n,
                                           &ctx->elements[j],
                                           true, true, false, false);
        for (intptr_t c = 0; c < ctx->nrhs; ++c) {
            PSPDirectBEMComplex pj = ctx->p[j + c * ctx->ldP];
            PSPDirectBEMComplex qj = ctx->q[j + c * ctx->ldQ];
            PSPDirectBEMComplex acc = ctx->out[r + c * ctx->ldOut];
            acc = c_fma(L.V, qj, acc);
            acc = c_fma(c_neg(L.K), pj, acc);
            ctx->out[r + c * ctx->ldOut] = acc;
        }
    }
}

void psp_direct_bem_2d_evaluate_field(const PSPDirectBEMElement2D *elements,
                                      intptr_t count,
                                      const PSPDirectBEMParams *params,
                                      const PSPDirectBEMComplex *p,
                                      intptr_t ldP,
                                      const PSPDirectBEMComplex *q,
                                      intptr_t ldQ,
                                      intptr_t nrhs,
                                      const simd_double2 *receivers,
                                      intptr_t nr,
                                      bool accumulate,
                                      PSPDirectBEMComplex *out,
                                      intptr_t ldOut) {
    if (count <= 0 || nr <= 0 || nrhs <= 0) return;
    Eval2DContext ctx = { elements, count, params, p, ldP, q, ldQ, nrhs, receivers, nr, accumulate, out, ldOut };
    if (nr >= 16) {
        dispatch_apply_f((size_t)nr, DISPATCH_APPLY_AUTO, &ctx, eval_2d_worker);
    } else {
        for (intptr_t r = 0; r < nr; ++r) eval_2d_worker(&ctx, (size_t)r);
    }
}

/* ========================================================================= *
 *  3D Helmholtz Fundamental Solution & Adaptive Layer Integrals
 * ========================================================================= */

int32_t psp_direct_bem_3d_prepare(PSPDirectBEMElement3D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params) {
    const bool use_beta = !c_is_zero(params->beta);
    const double k = c_abs(params->wavenumber);
    const double tol = fmax(params->quad_tol, 1e-12);
    const double mesh_scale = fmax(params->mesh_scale, 1e-6);

    /* Determine whether 1-pt GPU far rule satisfies wave oscillation bound across mesh;
     * if any element has (k * D)^2 / 24 > tol, upgrade GPU far rule to 3-pt degree-2. */
    int32_t far_rule = 1;
    if (params->quad_mode == PSP_DIRECT_BEM_QUAD_ADAPTIVE) {
        for (intptr_t j = 0; j < count; ++j) {
            double kD = k * elements[j].diameter;
            if ((kD * kD) / 24.0 > tol) {
                far_rule = 3;
                break;
            }
        }
    }

    for (intptr_t j = 0; j < count; ++j) {
        double D = elements[j].diameter;
        if (params->quad_mode == PSP_DIRECT_BEM_QUAD_FIXED) {
            elements[j].r_safe_far = params->far_ratio * D;
            elements[j].r_safe_mid = params->near_ratio * D;
            double rh = params->near_ratio * D;
            elements[j].r_hybrid_sq_f32 = (float)(rh * rh);
            continue;
        }

        int m = singularity_order_for(elements[j].bc_kind, use_beta);
        double Cm = (m == 1) ? (1.0 / 12.0) : (m == 2) ? 0.25 : 0.5;
        double kD = k * D;

        /* 1-pt centroid safe radius for CPU far zone */
        double osc1 = (kD * kD) / 24.0;
        if (osc1 >= tol) {
            elements[j].r_safe_far = DBL_MAX;
        } else {
            double rem = fmax(tol - osc1, 0.25 * tol);
            double r_geom1 = 0.5 * D * sqrt(Cm / rem);
            elements[j].r_safe_far = fmax(r_geom1, 2.0 * D);
        }

        /* 7-pt Dunavant (degree 5 -> (D/(2r))^6) safe radius for CPU mid zone */
        double rho_mid = pow(fmin(tol / Cm, 0.5), 1.0 / 6.0);
        double r_mid = 0.5 * D / fmax(rho_mid, 0.25);
        elements[j].r_safe_mid = fmin(fmax(r_mid, 0.85 * D), 1.6 * D);

        /* Hybrid CPU-fp64 / Metal-fp32 split radius:
         * Must exceed BOTH the GPU rule's geometric error bound AND fp32 coordinate subtraction bound. */
        double r_gpu_geom;
        if (far_rule == 1) {
            r_gpu_geom = 0.5 * D * sqrt(Cm / fmax(tol, 1e-5));
        } else {
            /* 3-pt degree-2 rule: error ~ Cm * (D / (2r))^3 */
            double rho3 = pow(fmin(tol / Cm, 0.5), 1.0 / 3.0);
            r_gpu_geom = 0.5 * D / fmax(rho3, 0.20);
        }
        /* Coordinate cancellation in fp32 after centroid shift: rel_err ~ m * eps_f32 * L_mesh / r */
        double r_fp32 = ((double)m * PSP_EPS_F32 * mesh_scale) / fmax(tol, 1e-4);
        r_fp32 = fmin(r_fp32, 0.20 * mesh_scale);

        double r_hybrid = fmax(fmax(r_gpu_geom, r_fp32), 1.05 * D);
        /* Cap hybrid radius so GPU handles the far bulk while CPU handles true near-singularities. */
        r_hybrid = fmin(r_hybrid, fmax(2.0 * D, 0.20 * mesh_scale));
        elements[j].r_hybrid_sq_f32 = (float)(r_hybrid * r_hybrid);
    }
    return far_rule;
}

static inline PSPDirectBEMComplex kernel3d_G(PSPDirectBEMComplex k, simd_double3 x, simd_double3 y) {
    simd_double3 d = x - y;
    double r = simd_length(d);
    if (r <= 1e-15) return c_zero();
    PSPDirectBEMComplex eiz = c_exp_iz(c_scale(k, r));
    return c_scale(eiz, PSP_INV_4PI / r);
}

static inline void kernel3d_point(PSPDirectBEMComplex k,
                                  simd_double3 x, simd_double3 nx,
                                  simd_double3 y, simd_double3 ny,
                                  bool need_V, bool need_K, bool need_Kp, bool need_H,
                                  double weight,
                                  LayerQuad *acc) {
    simd_double3 d = x - y;
    double r2 = simd_length_squared(d);
    if (r2 <= 1e-30) return;
    double inv_r2 = 1.0 / r2;
    double r = sqrt(r2);
    double inv_r = 1.0 / r;
    PSPDirectBEMComplex z = c_scale(k, r);
    PSPDirectBEMComplex eiz = c_exp_iz(z);
    double w_4pi_r = weight * PSP_INV_4PI * inv_r;
    PSPDirectBEMComplex G = c_scale(eiz, w_4pi_r);

    if (need_V) {
        acc->V = c_add(acc->V, G);
    }

    if (!(need_K || need_Kp || need_H)) return;

    /* 1 - i*z = (1 + z.im) - i*z.re */
    PSPDirectBEMComplex one_minus_iz = c_make(1.0 + z.im, -z.re);
    PSPDirectBEMComplex F = c_scale(c_mul(G, one_minus_iz), inv_r2);

    double d_ny = (need_K || need_H) ? simd_dot(d, ny) : 0.0;
    double d_nx = (need_Kp || need_H) ? simd_dot(d, nx) : 0.0;

    if (need_K) {
        acc->K = c_add(acc->K, c_scale(F, d_ny));
    }
    if (need_Kp) {
        acc->Kp = c_add(acc->Kp, c_scale(F, -d_nx));
    }
    if (need_H) {
        double nx_ny = simd_dot(nx, ny);
        double geom = (d_nx * d_ny) * inv_r2;
        PSPDirectBEMComplex c1 = c_scale(one_minus_iz, nx_ny);
        /* 3 - 3*i*z - z^2 */
        PSPDirectBEMComplex z2 = c_mul(z, z);
        PSPDirectBEMComplex poly = c_make(3.0 + 3.0 * z.im - z2.re, -3.0 * z.re - z2.im);
        PSPDirectBEMComplex c2 = c_scale(poly, geom);
        PSPDirectBEMComplex bracket = c_sub(c1, c2);
        PSPDirectBEMComplex hval = c_scale(c_mul(G, bracket), inv_r2);
        acc->H = c_add(acc->H, hval);
    }
}

/* Exact analytic radial + 1D polar 12-point GL self-element integrals on flat 3D triangle (complex k). */
static void self_integrals_3d(PSPDirectBEMComplex k,
                              const PSPDirectBEMElement3D *el,
                              bool need_V, bool need_H,
                              PSPDirectBEMComplex *V_out,
                              PSPDirectBEMComplex *H_out) {
    *V_out = c_zero();
    *H_out = c_zero();
    if (el->area <= 0.0) return;

    const simd_double3 verts[3] = { el->v0, el->v1, el->v2 };
    const simd_double3 c = el->centroid;
    const PSPDirectBEMComplex ik = c_make(-k.im, k.re);

    PSPDirectBEMComplex Vsum = c_zero();
    PSPDirectBEMComplex Hsum = c_zero();

    for (int e = 0; e < 3; ++e) {
        simd_double3 a = verts[e];
        simd_double3 b = verts[(e + 1) % 3];
        simd_double3 edge = b - a;
        double edge_len = simd_length(edge);
        if (edge_len <= 1e-15) continue;
        simd_double3 t_hat = edge / edge_len;

        simd_double3 pa = a - c;
        double s1 = simd_dot(pa, t_hat);
        double s2 = s1 + edge_len;
        simd_double3 perp = pa - s1 * t_hat;
        double h = simd_length(perp);
        if (h <= 1e-15) continue;

        double th1 = atan2(s1, h);
        double th2 = atan2(s2, h);
        double th_mid = 0.5 * (th1 + th2);
        double th_half = 0.5 * (th2 - th1);

        for (int q = 0; q < 12; ++q) {
            double th = th_mid + th_half * GL12_X[q];
            double w = th_half * GL12_W[q] * PSP_INV_4PI;
            double R = h / cos(th);
            PSPDirectBEMComplex z = c_scale(k, R);
            double az = c_abs(z);

            if (need_V) {
                PSPDirectBEMComplex v_rad;
                if (az < 1e-4) {
                    /* R * (1 + i*z/2 - z^2/6 - i*z^3/24) */
                    PSPDirectBEMComplex iz = c_make(-z.im, z.re);
                    PSPDirectBEMComplex iz2 = c_mul(iz, iz);
                    PSPDirectBEMComplex iz3 = c_mul(iz2, iz);
                    v_rad = c_scale(c_add(c_make(1.0, 0.0),
                                          c_add(c_scale(iz, 0.5),
                                                c_add(c_scale(iz2, 1.0 / 6.0),
                                                      c_scale(iz3, 1.0 / 24.0)))), R);
                } else {
                    PSPDirectBEMComplex eiz_m1 = c_sub(c_exp_iz(z), c_make(1.0, 0.0));
                    v_rad = c_div(eiz_m1, ik);
                }
                Vsum = c_add(Vsum, c_scale(v_rad, w));
            }

            if (need_H) {
                double inv_R = 1.0 / R;
                PSPDirectBEMComplex h_rad;
                if (az < 1e-4) {
                    /* -1/R + k*z/2 + i*k*z^2/6 - k*z^3/24 */
                    PSPDirectBEMComplex iz = c_make(-z.im, z.re);
                    PSPDirectBEMComplex kz = c_mul(k, z);
                    PSPDirectBEMComplex term = c_mul(kz, c_add(c_make(0.5, 0.0),
                                                               c_add(c_scale(iz, 1.0 / 6.0),
                                                                     c_scale(c_mul(iz, iz), 1.0 / 24.0))));
                    h_rad = c_add(c_make(-inv_R, 0.0), term);
                } else {
                    /* i*k - exp(i*z) / R */
                    h_rad = c_sub(ik, c_scale(c_exp_iz(z), inv_R));
                }
                Hsum = c_add(Hsum, c_scale(h_rad, w));
            }
        }
    }

    *V_out = Vsum;
    *H_out = Hsum;
}

static inline LayerQuad tri_dun7_3d(PSPDirectBEMComplex k,
                                    simd_double3 x, simd_double3 nx,
                                    simd_double3 v0, simd_double3 v1, simd_double3 v2,
                                    simd_double3 ny, double area,
                                    bool need_V, bool need_K, bool need_Kp, bool need_H) {
    LayerQuad q = layer_zero();
    simd_double3 e1 = v1 - v0;
    simd_double3 e2 = v2 - v0;
    for (int g = 0; g < 7; ++g) {
        simd_double3 y = v0 + e1 * TRI7_U[g] + e2 * TRI7_V[g];
        kernel3d_point(k, x, nx, y, ny,
                       need_V, need_K, need_Kp, need_H,
                       area * TRI7_W[g], &q);
    }
    return q;
}

static inline double tri_diameter_3d(simd_double3 v0, simd_double3 v1, simd_double3 v2) {
    simd_double3 c = (v0 + v1 + v2) / 3.0;
    double r0 = simd_distance_squared(v0, c);
    double r1 = simd_distance_squared(v1, c);
    double r2 = simd_distance_squared(v2, c);
    return 2.0 * sqrt(fmax(r0, fmax(r1, r2)));
}

static LayerQuad tri_adaptive_3d(PSPDirectBEMComplex k,
                                 simd_double3 x, simd_double3 nx,
                                 simd_double3 v0, simd_double3 v1, simd_double3 v2,
                                 simd_double3 ny, double area,
                                 bool need_V, bool need_K, bool need_Kp, bool need_H,
                                 double tol, int depth, int max_depth,
                                 LayerQuad coarse) {
    simd_double3 m01 = 0.5 * (v0 + v1);
    simd_double3 m12 = 0.5 * (v1 + v2);
    simd_double3 m20 = 0.5 * (v2 + v0);
    double sub_area = 0.25 * area;

    LayerQuad c0 = tri_dun7_3d(k, x, nx, v0,  m01, m20, ny, sub_area, need_V, need_K, need_Kp, need_H);
    LayerQuad c1 = tri_dun7_3d(k, x, nx, m01, v1,  m12, ny, sub_area, need_V, need_K, need_Kp, need_H);
    LayerQuad c2 = tri_dun7_3d(k, x, nx, m20, m12, v2,  ny, sub_area, need_V, need_K, need_Kp, need_H);
    LayerQuad c3 = tri_dun7_3d(k, x, nx, m01, m12, m20, ny, sub_area, need_V, need_K, need_Kp, need_H);

    LayerQuad fine = layer_add(layer_add(c0, c1), layer_add(c2, c3));
    if (depth >= max_depth || layer_converged(&coarse, &fine, need_V, need_K, need_Kp, need_H, tol)) {
        return fine;
    }

    /* Localized adaptive refinement: only recurse on child sub-triangles close to target x. */
    double sub_tol = 0.5 * tol;
    double sub_d = 0.5 * tri_diameter_3d(v0, v1, v2);
    double thresh2 = (1.35 * sub_d) * (1.35 * sub_d);

    simd_double3 s0 = (v0  + m01 + m20) / 3.0;
    simd_double3 s1 = (m01 + v1  + m12) / 3.0;
    simd_double3 s2 = (m20 + m12 + v2 ) / 3.0;
    simd_double3 s3 = (m01 + m12 + m20) / 3.0;

    LayerQuad r0 = (simd_distance_squared(x, s0) < thresh2)
        ? tri_adaptive_3d(k, x, nx, v0,  m01, m20, ny, sub_area, need_V, need_K, need_Kp, need_H, sub_tol, depth + 1, max_depth, c0) : c0;
    LayerQuad r1 = (simd_distance_squared(x, s1) < thresh2)
        ? tri_adaptive_3d(k, x, nx, m01, v1,  m12, ny, sub_area, need_V, need_K, need_Kp, need_H, sub_tol, depth + 1, max_depth, c1) : c1;
    LayerQuad r2 = (simd_distance_squared(x, s2) < thresh2)
        ? tri_adaptive_3d(k, x, nx, m20, m12, v2,  ny, sub_area, need_V, need_K, need_Kp, need_H, sub_tol, depth + 1, max_depth, c2) : c2;
    LayerQuad r3 = (simd_distance_squared(x, s3) < thresh2)
        ? tri_adaptive_3d(k, x, nx, m01, m12, m20, ny, sub_area, need_V, need_K, need_Kp, need_H, sub_tol, depth + 1, max_depth, c3) : c3;
    return layer_add(layer_add(r0, r1), layer_add(r2, r3));
}

static LayerQuad integrate_triangle_3d(const PSPDirectBEMParams *params,
                                       simd_double3 x, simd_double3 nx,
                                       const PSPDirectBEMElement3D *src,
                                       bool need_V, bool need_K, bool need_Kp, bool need_H) {
    LayerQuad q = layer_zero();
    if (src->area <= 0.0) return q;

    const PSPDirectBEMComplex k = params->wavenumber;
    const double rc = simd_distance(x, src->centroid);

    if (rc > src->r_safe_far) {
        kernel3d_point(k, x, nx, src->centroid, src->normal,
                       need_V, need_K, need_Kp, need_H,
                       src->area, &q);
        return q;
    }

    if (rc > src->r_safe_mid) {
        return tri_dun7_3d(k, x, nx, src->v0, src->v1, src->v2,
                           src->normal, src->area,
                           need_V, need_K, need_Kp, need_H);
    }

    if (params->quad_mode == PSP_DIRECT_BEM_QUAD_FIXED || params->quad_max_depth <= 0) {
        simd_double3 m01 = 0.5 * (src->v0 + src->v1);
        simd_double3 m12 = 0.5 * (src->v1 + src->v2);
        simd_double3 m20 = 0.5 * (src->v2 + src->v0);
        double sub_area = 0.25 * src->area;
        LayerQuad c0 = tri_dun7_3d(k, x, nx, src->v0, m01, m20, src->normal, sub_area, need_V, need_K, need_Kp, need_H);
        LayerQuad c1 = tri_dun7_3d(k, x, nx, m01, src->v1, m12, src->normal, sub_area, need_V, need_K, need_Kp, need_H);
        LayerQuad c2 = tri_dun7_3d(k, x, nx, m20, m12, src->v2, src->normal, sub_area, need_V, need_K, need_Kp, need_H);
        LayerQuad c3 = tri_dun7_3d(k, x, nx, m01, m12, m20, src->normal, sub_area, need_V, need_K, need_Kp, need_H);
        return layer_add(layer_add(c0, c1), layer_add(c2, c3));
    }

    LayerQuad coarse = tri_dun7_3d(k, x, nx, src->v0, src->v1, src->v2,
                                   src->normal, src->area,
                                   need_V, need_K, need_Kp, need_H);
    return tri_adaptive_3d(k, x, nx, src->v0, src->v1, src->v2,
                           src->normal, src->area,
                           need_V, need_K, need_Kp, need_H,
                           params->quad_tol, 1, params->quad_max_depth, coarse);
}

static inline PSPDirectBEMComplex entry_3d(const PSPDirectBEMElement3D *elements,
                                           const PSPDirectBEMComplex *diag,
                                           intptr_t row, intptr_t col,
                                           const PSPDirectBEMParams *params) {
    if (row == col) return diag[row];

    const PSPDirectBEMElement3D *target = &elements[row];
    const PSPDirectBEMElement3D *source = &elements[col];
    const bool use_beta = !c_is_zero(params->beta);

    bool need_V  = (source->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_K  = (source->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);
    bool need_Kp = use_beta && need_V;
    bool need_H  = use_beta && need_K;

    LayerQuad L = integrate_triangle_3d(params,
                                        target->centroid, target->normal,
                                        source,
                                        need_V, need_K, need_Kp, need_H);
    return combine_column_entry(&L, source->bc_kind, source->bc_alpha, params->beta, false);
}

/* ========================================================================= *
 *  3D Public Entry Points & Hybrid CSR Near-Field
 * ========================================================================= */

typedef struct {
    const PSPDirectBEMElement3D *elements;
    const PSPDirectBEMComplex *diag;
    intptr_t count;
    const PSPDirectBEMParams *params;
    bool accumulate;
    enum CBLAS_TRANSPOSE trans;
    intptr_t nrhs;
    const PSPDirectBEMComplex *X;
    intptr_t ldX;
    PSPDirectBEMComplex *Y;
    intptr_t ldY;
    const intptr_t *row_starts;
    const int32_t *col_indices;
} Matvec3DContext;

static void diag_3d_worker(void *ctx_ptr, size_t idx) {
    Matvec3DContext *ctx = (Matvec3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    const PSPDirectBEMElement3D *el = &ctx->elements[i];
    const bool use_beta = !c_is_zero(ctx->params->beta);

    bool need_V = (el->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_H = use_beta && (el->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);

    LayerQuad L = layer_zero();
    self_integrals_3d(ctx->params->wavenumber, el, need_V, need_H, &L.V, &L.H);
    ctx->Y[i] = combine_column_entry(&L, el->bc_kind, el->bc_alpha, ctx->params->beta, true);
}

void psp_direct_bem_3d_diagonal(const PSPDirectBEMElement3D *elements,
                                intptr_t count,
                                const PSPDirectBEMParams *params,
                                PSPDirectBEMComplex *diag_out) {
    if (count <= 0) return;
    Matvec3DContext ctx = { elements, NULL, count, params, false, CblasNoTrans, 1, NULL, 0, diag_out, count, NULL, NULL };
    if (count >= 64) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, diag_3d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) diag_3d_worker(&ctx, (size_t)i);
    }
}

static void matvec_3d_worker(void *ctx_ptr, size_t idx) {
    Matvec3DContext *ctx = (Matvec3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t n = ctx->count;
    intptr_t nrhs = ctx->nrhs;

    if (nrhs == 1) {
        PSPDirectBEMComplex sum = ctx->accumulate ? ctx->Y[i] : c_zero();
        if (ctx->trans == CblasNoTrans) {
            for (intptr_t j = 0; j < n; ++j) {
                PSPDirectBEMComplex a = entry_3d(ctx->elements, ctx->diag, i, j, ctx->params);
                sum = c_fma(a, ctx->X[j], sum);
            }
        } else if (ctx->trans == CblasTrans) {
            for (intptr_t j = 0; j < n; ++j) {
                PSPDirectBEMComplex a = entry_3d(ctx->elements, ctx->diag, j, i, ctx->params);
                sum = c_fma(a, ctx->X[j], sum);
            }
        } else {
            for (intptr_t j = 0; j < n; ++j) {
                PSPDirectBEMComplex a = c_conj(entry_3d(ctx->elements, ctx->diag, j, i, ctx->params));
                sum = c_fma(a, ctx->X[j], sum);
            }
        }
        ctx->Y[i] = sum;
        return;
    }

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < nrhs; ++c) {
            ctx->Y[i + c * ctx->ldY] = c_zero();
        }
    }
    for (intptr_t j = 0; j < n; ++j) {
        PSPDirectBEMComplex a;
        if (ctx->trans == CblasNoTrans) {
            a = entry_3d(ctx->elements, ctx->diag, i, j, ctx->params);
        } else if (ctx->trans == CblasTrans) {
            a = entry_3d(ctx->elements, ctx->diag, j, i, ctx->params);
        } else {
            a = c_conj(entry_3d(ctx->elements, ctx->diag, j, i, ctx->params));
        }
        for (intptr_t c = 0; c < nrhs; ++c) {
            ctx->Y[i + c * ctx->ldY] = c_fma(a, ctx->X[j + c * ctx->ldX], ctx->Y[i + c * ctx->ldY]);
        }
    }
}

void psp_direct_bem_3d_matvec(const PSPDirectBEMElement3D *elements,
                              const PSPDirectBEMComplex *diag,
                              intptr_t count,
                              const PSPDirectBEMParams *params,
                              bool accumulate,
                              enum CBLAS_TRANSPOSE trans,
                              intptr_t nrhs,
                              const PSPDirectBEMComplex *X,
                              intptr_t ldX,
                              PSPDirectBEMComplex *Y,
                              intptr_t ldY) {
    if (count <= 0 || nrhs <= 0) return;
    Matvec3DContext ctx = { elements, diag, count, params, accumulate, trans, nrhs, X, ldX, Y, ldY, NULL, NULL };
    if (count >= 16) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, matvec_3d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) matvec_3d_worker(&ctx, (size_t)i);
    }
}

typedef struct {
    const simd_float3 *pos_f32;
    const float *r_sq_f32;
    intptr_t count;
    intptr_t *row_counts;
    const intptr_t *row_starts;
    int32_t *col_indices;
} NearBuildContext;

static void near_count_worker(void *ctx_ptr, size_t idx) {
    NearBuildContext *ctx = (NearBuildContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    simd_float3 ci = ctx->pos_f32[i];
    intptr_t c = 0;
    for (intptr_t j = 0; j < ctx->count; ++j) {
        if (i == j) continue;
        simd_float3 d = ci - ctx->pos_f32[j];
        float d2 = d.x * d.x + d.y * d.y + d.z * d.z;
        if (d2 <= ctx->r_sq_f32[j]) ++c;
    }
    ctx->row_counts[i] = c;
}

static void near_fill_worker(void *ctx_ptr, size_t idx) {
    NearBuildContext *ctx = (NearBuildContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    simd_float3 ci = ctx->pos_f32[i];
    intptr_t cursor = ctx->row_starts[i];
    for (intptr_t j = 0; j < ctx->count; ++j) {
        if (i == j) continue;
        simd_float3 d = ci - ctx->pos_f32[j];
        float d2 = d.x * d.x + d.y * d.y + d.z * d.z;
        if (d2 <= ctx->r_sq_f32[j]) {
            ctx->col_indices[cursor++] = (int32_t)j;
        }
    }
}

intptr_t psp_direct_bem_3d_build_near_csr(const PSPDirectBEMElement3D *elements,
                                          intptr_t count,
                                          const PSPDirectBEMParams *params,
                                          intptr_t *row_starts_out,
                                          int32_t * _Nullable * _Nonnull col_indices_out) {
    *col_indices_out = NULL;
    if (count <= 0) {
        row_starts_out[0] = 0;
        return 0;
    }

    simd_float3 *pos_f32 = (simd_float3 *)malloc((size_t)count * sizeof(simd_float3));
    float *r_sq_f32 = (float *)malloc((size_t)count * sizeof(float));
    intptr_t *row_counts = (intptr_t *)calloc((size_t)count, sizeof(intptr_t));
    if (!pos_f32 || !r_sq_f32 || !row_counts) {
        free(pos_f32);
        free(r_sq_f32);
        free(row_counts);
        row_starts_out[0] = 0;
        return 0;
    }

    const simd_double3 center = params->mesh_center;
    for (intptr_t i = 0; i < count; ++i) {
        simd_double3 rel = elements[i].centroid - center;
        pos_f32[i] = simd_make_float3((float)rel.x, (float)rel.y, (float)rel.z);
        r_sq_f32[i] = elements[i].r_hybrid_sq_f32;
    }

    NearBuildContext ctx = { pos_f32, r_sq_f32, count, row_counts, NULL, NULL };
    if (count >= 64) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, near_count_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) near_count_worker(&ctx, (size_t)i);
    }

    intptr_t total = 0;
    row_starts_out[0] = 0;
    for (intptr_t i = 0; i < count; ++i) {
        total += row_counts[i];
        row_starts_out[i + 1] = total;
    }

    int32_t *cols = NULL;
    if (total > 0) {
        cols = (int32_t *)malloc((size_t)total * sizeof(int32_t));
        if (cols) {
            ctx.row_starts = row_starts_out;
            ctx.col_indices = cols;
            if (count >= 64) {
                dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, near_fill_worker);
            } else {
                for (intptr_t i = 0; i < count; ++i) near_fill_worker(&ctx, (size_t)i);
            }
        } else {
            total = 0;
        }
    }

    free(pos_f32);
    free(r_sq_f32);
    free(row_counts);
    *col_indices_out = cols;
    return total;
}

static void matvec_3d_near_csr_worker(void *ctx_ptr, size_t idx) {
    Matvec3DContext *ctx = (Matvec3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t nrhs = ctx->nrhs;
    intptr_t start = ctx->row_starts[i];
    intptr_t end = ctx->row_starts[i + 1];

    if (nrhs == 1) {
        PSPDirectBEMComplex sum = ctx->accumulate ? ctx->Y[i] : c_zero();
        /* Self diagonal */
        sum = c_fma(ctx->diag[i], ctx->X[i], sum);
        /* Near off-diagonal entries */
        if (ctx->col_indices) {
            for (intptr_t p = start; p < end; ++p) {
                intptr_t j = (intptr_t)ctx->col_indices[p];
                PSPDirectBEMComplex a = entry_3d(ctx->elements, ctx->diag, i, j, ctx->params);
                sum = c_fma(a, ctx->X[j], sum);
            }
        }
        ctx->Y[i] = sum;
        return;
    }

    for (intptr_t c = 0; c < nrhs; ++c) {
        PSPDirectBEMComplex base = ctx->accumulate ? ctx->Y[i + c * ctx->ldY] : c_zero();
        ctx->Y[i + c * ctx->ldY] = c_fma(ctx->diag[i], ctx->X[i + c * ctx->ldX], base);
    }
    if (ctx->col_indices) {
        for (intptr_t p = start; p < end; ++p) {
            intptr_t j = (intptr_t)ctx->col_indices[p];
            PSPDirectBEMComplex a = entry_3d(ctx->elements, ctx->diag, i, j, ctx->params);
            for (intptr_t c = 0; c < nrhs; ++c) {
                ctx->Y[i + c * ctx->ldY] = c_fma(a, ctx->X[j + c * ctx->ldX], ctx->Y[i + c * ctx->ldY]);
            }
        }
    }
}

void psp_direct_bem_3d_matvec_near_csr(const PSPDirectBEMElement3D *elements,
                                       const PSPDirectBEMComplex *diag,
                                       intptr_t count,
                                       const PSPDirectBEMParams *params,
                                       const intptr_t *row_starts,
                                       const int32_t * _Nullable col_indices,
                                       bool accumulate,
                                       intptr_t nrhs,
                                       const PSPDirectBEMComplex *X,
                                       intptr_t ldX,
                                       PSPDirectBEMComplex *Y,
                                       intptr_t ldY) {
    if (count <= 0 || nrhs <= 0) return;
    Matvec3DContext ctx = { elements, diag, count, params, accumulate, CblasNoTrans, nrhs, X, ldX, Y, ldY, row_starts, col_indices };
    if (count >= 16) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, matvec_3d_near_csr_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) matvec_3d_near_csr_worker(&ctx, (size_t)i);
    }
}

static void bc_rhs_3d_worker(void *ctx_ptr, size_t idx) {
    Matvec3DContext *ctx = (Matvec3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t n = ctx->count;
    const PSPDirectBEMElement3D *target = &ctx->elements[i];
    const bool use_beta = !c_is_zero(ctx->params->beta);

    PSPDirectBEMComplex sum = c_zero();
    for (intptr_t j = 0; j < n; ++j) {
        const PSPDirectBEMElement3D *source = &ctx->elements[j];
        if (c_is_zero(source->bc_value)) continue;

        LayerQuad L = layer_zero();
        if (source->bc_kind == PSP_DIRECT_BEM_BC_DIRICHLET) {
            if (i == j) {
                self_integrals_3d(ctx->params->wavenumber, source, false, use_beta, &L.V, &L.H);
                PSPDirectBEMComplex coeff = c_make(0.5, 0.0);
                if (use_beta) coeff = c_fma(ctx->params->beta, L.H, coeff);
                sum = c_sub(sum, c_mul(coeff, source->bc_value));
            } else {
                L = integrate_triangle_3d(ctx->params,
                                          target->centroid, target->normal,
                                          source,
                                          false, true, false, use_beta);
                PSPDirectBEMComplex coeff = L.K;
                if (use_beta) coeff = c_fma(ctx->params->beta, L.H, coeff);
                sum = c_sub(sum, c_mul(coeff, source->bc_value));
            }
        } else {
            if (i == j) {
                self_integrals_3d(ctx->params->wavenumber, source, true, false, &L.V, &L.H);
                PSPDirectBEMComplex coeff = L.V;
                if (use_beta) coeff = c_sub(coeff, c_scale(ctx->params->beta, 0.5));
                sum = c_fma(coeff, source->bc_value, sum);
            } else {
                L = integrate_triangle_3d(ctx->params,
                                          target->centroid, target->normal,
                                          source,
                                          true, false, use_beta, false);
                PSPDirectBEMComplex coeff = L.V;
                if (use_beta) coeff = c_fma(ctx->params->beta, L.Kp, coeff);
                sum = c_fma(coeff, source->bc_value, sum);
            }
        }
    }

    for (intptr_t c = 0; c < ctx->nrhs; ++c) {
        ctx->Y[i + c * ctx->ldY] = c_add(ctx->Y[i + c * ctx->ldY], sum);
    }
}

void psp_direct_bem_3d_add_bc_rhs(const PSPDirectBEMElement3D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params,
                                  intptr_t nrhs,
                                  PSPDirectBEMComplex *B,
                                  intptr_t ldB) {
    if (count <= 0 || nrhs <= 0) return;
    bool any_nonzero = false;
    for (intptr_t j = 0; j < count; ++j) {
        if (!c_is_zero(elements[j].bc_value)) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) return;

    Matvec3DContext ctx = { elements, NULL, count, params, true, CblasNoTrans, nrhs, NULL, 0, B, ldB, NULL, NULL };
    if (count >= 16) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, bc_rhs_3d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) bc_rhs_3d_worker(&ctx, (size_t)i);
    }
}

void psp_direct_bem_3d_incident_monopoles(const PSPDirectBEMElement3D *elements,
                                          intptr_t count,
                                          const PSPDirectBEMParams *params,
                                          const simd_double3 *sources,
                                          intptr_t ns,
                                          PSPDirectBEMComplex *B,
                                          intptr_t ldB) {
    const PSPDirectBEMComplex k = params->wavenumber;
    const PSPDirectBEMComplex beta = params->beta;
    const bool use_beta = !c_is_zero(beta);

    for (intptr_t s = 0; s < ns; ++s) {
        simd_double3 xs = sources[s];
        for (intptr_t i = 0; i < count; ++i) {
            simd_double3 d = elements[i].centroid - xs;
            double r2 = simd_length_squared(d);
            if (r2 <= 1e-30) {
                B[i + s * ldB] = c_zero();
                continue;
            }
            double r = sqrt(r2);
            PSPDirectBEMComplex z = c_scale(k, r);
            PSPDirectBEMComplex p_inc = c_scale(c_exp_iz(z), PSP_INV_4PI / r);
            if (use_beta) {
                double d_nx = simd_dot(d, elements[i].normal);
                PSPDirectBEMComplex one_minus_iz = c_make(1.0 + z.im, -z.re);
                PSPDirectBEMComplex dp_dn = c_scale(c_mul(p_inc, one_minus_iz), -d_nx / r2);
                p_inc = c_fma(beta, dp_dn, p_inc);
            }
            B[i + s * ldB] = p_inc;
        }
    }
}

void psp_direct_bem_3d_monopole_field(PSPDirectBEMComplex wavenumber,
                                      const simd_double3 *sources,
                                      intptr_t ns,
                                      const simd_double3 *receivers,
                                      intptr_t nr,
                                      PSPDirectBEMComplex *out,
                                      intptr_t ldOut) {
    for (intptr_t s = 0; s < ns; ++s) {
        simd_double3 xs = sources[s];
        for (intptr_t r = 0; r < nr; ++r) {
            out[r + s * ldOut] = kernel3d_G(wavenumber, receivers[r], xs);
        }
    }
}

typedef struct {
    const PSPDirectBEMElement3D *elements;
    intptr_t count;
    const PSPDirectBEMParams *params;
    const PSPDirectBEMComplex *p;
    intptr_t ldP;
    const PSPDirectBEMComplex *q;
    intptr_t ldQ;
    intptr_t nrhs;
    const simd_double3 *receivers;
    intptr_t nr;
    bool accumulate;
    PSPDirectBEMComplex *out;
    intptr_t ldOut;
} Eval3DContext;

static void eval_3d_worker(void *ctx_ptr, size_t idx) {
    Eval3DContext *ctx = (Eval3DContext *)ctx_ptr;
    intptr_t r = (intptr_t)idx;
    simd_double3 xr = ctx->receivers[r];
    simd_double3 dummy_n = simd_make_double3(0.0, 0.0, 0.0);

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < ctx->nrhs; ++c) {
            ctx->out[r + c * ctx->ldOut] = c_zero();
        }
    }

    for (intptr_t j = 0; j < ctx->count; ++j) {
        LayerQuad L = integrate_triangle_3d(ctx->params,
                                            xr, dummy_n,
                                            &ctx->elements[j],
                                            true, true, false, false);
        for (intptr_t c = 0; c < ctx->nrhs; ++c) {
            PSPDirectBEMComplex pj = ctx->p[j + c * ctx->ldP];
            PSPDirectBEMComplex qj = ctx->q[j + c * ctx->ldQ];
            PSPDirectBEMComplex acc = ctx->out[r + c * ctx->ldOut];
            acc = c_fma(L.V, qj, acc);
            acc = c_fma(c_neg(L.K), pj, acc);
            ctx->out[r + c * ctx->ldOut] = acc;
        }
    }
}

void psp_direct_bem_3d_evaluate_field(const PSPDirectBEMElement3D *elements,
                                      intptr_t count,
                                      const PSPDirectBEMParams *params,
                                      const PSPDirectBEMComplex *p,
                                      intptr_t ldP,
                                      const PSPDirectBEMComplex *q,
                                      intptr_t ldQ,
                                      intptr_t nrhs,
                                      const simd_double3 *receivers,
                                      intptr_t nr,
                                      bool accumulate,
                                      PSPDirectBEMComplex *out,
                                      intptr_t ldOut) {
    if (count <= 0 || nr <= 0 || nrhs <= 0) return;
    Eval3DContext ctx = { elements, count, params, p, ldP, q, ldQ, nrhs, receivers, nr, accumulate, out, ldOut };
    if (nr >= 16) {
        dispatch_apply_f((size_t)nr, DISPATCH_APPLY_AUTO, &ctx, eval_3d_worker);
    } else {
        for (intptr_t r = 0; r < nr; ++r) eval_3d_worker(&ctx, (size_t)r);
    }
}

/* ========================================================================= *
 *  Direct BEM Dense Assembly (for CPU LAPACK LU Solver)
 * ========================================================================= */

typedef struct {
    const PSPDirectBEMElement2D *elements;
    const PSPDirectBEMComplex *diag;
    intptr_t count;
    const PSPDirectBEMParams *params;
    PSPDirectBEMComplex *A;
    intptr_t ldA;
} Dense2DContext;

static void dense_direct_2d_worker(void *ctx_ptr, size_t idx) {
    Dense2DContext *ctx = (Dense2DContext *)ctx_ptr;
    intptr_t col = (intptr_t)idx;
    PSPDirectBEMComplex *colPtr = ctx->A + col * ctx->ldA;
    for (intptr_t row = 0; row < ctx->count; ++row) {
        colPtr[row] = entry_2d(ctx->elements, ctx->diag, row, col, ctx->params);
    }
}

void psp_direct_bem_2d_assemble_dense(const PSPDirectBEMElement2D *elements,
                                      const PSPDirectBEMComplex *diag,
                                      intptr_t count,
                                      const PSPDirectBEMParams *params,
                                      PSPDirectBEMComplex *A_out,
                                      intptr_t ldA) {
    if (count <= 0) return;
    Dense2DContext ctx = { elements, diag, count, params, A_out, ldA };
    if (count >= 16) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, dense_direct_2d_worker);
    } else {
        for (intptr_t c = 0; c < count; ++c) dense_direct_2d_worker(&ctx, (size_t)c);
    }
}

typedef struct {
    const PSPDirectBEMElement3D *elements;
    const PSPDirectBEMComplex *diag;
    intptr_t count;
    const PSPDirectBEMParams *params;
    PSPDirectBEMComplex *A;
    intptr_t ldA;
} Dense3DContext;

static void dense_direct_3d_worker(void *ctx_ptr, size_t idx) {
    Dense3DContext *ctx = (Dense3DContext *)ctx_ptr;
    intptr_t col = (intptr_t)idx;
    PSPDirectBEMComplex *colPtr = ctx->A + col * ctx->ldA;
    for (intptr_t row = 0; row < ctx->count; ++row) {
        colPtr[row] = entry_3d(ctx->elements, ctx->diag, row, col, ctx->params);
    }
}

void psp_direct_bem_3d_assemble_dense(const PSPDirectBEMElement3D *elements,
                                      const PSPDirectBEMComplex *diag,
                                      intptr_t count,
                                      const PSPDirectBEMParams *params,
                                      PSPDirectBEMComplex *A_out,
                                      intptr_t ldA) {
    if (count <= 0) return;
    Dense3DContext ctx = { elements, diag, count, params, A_out, ldA };
    if (count >= 8) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, dense_direct_3d_worker);
    } else {
        for (intptr_t c = 0; c < count; ++c) dense_direct_3d_worker(&ctx, (size_t)c);
    }
}

/* ========================================================================= *
 *  Indirect BEM Shared Row Combiner (2D & 3D)
 * ========================================================================= */

static inline PSPDirectBEMComplex combine_indirect_row_entry(const LayerQuad *L,
                                                             uint8_t row_bc_kind,
                                                             PSPDirectBEMComplex row_bc_alpha,
                                                             const PSPIndirectBEMAnsatz *ansatz,
                                                             bool is_diag) {
    const double half = is_diag ? 0.5 : 0.0;
    const bool use_V = !c_is_zero(ansatz->c_V);
    const bool use_K = !c_is_zero(ansatz->c_K);

    if (row_bc_kind == PSP_DIRECT_BEM_BC_DIRICHLET) {
        PSPDirectBEMComplex res = c_zero();
        if (use_V) res = c_fma(ansatz->c_V, L->V, res);
        if (use_K) res = c_fma(ansatz->c_K, c_make(L->K.re - half, L->K.im), res);
        return res;
    } else if (row_bc_kind == PSP_DIRECT_BEM_BC_NEUMANN) {
        PSPDirectBEMComplex res = c_zero();
        if (use_V) res = c_fma(ansatz->c_V, c_make(L->Kp.re + half, L->Kp.im), res);
        if (use_K) res = c_fma(ansatz->c_K, L->H, res);
        return res;
    } else {
        /* Robin: dp_scat/dn - alpha * p_scat */
        PSPDirectBEMComplex p_part = c_zero();
        PSPDirectBEMComplex q_part = c_zero();
        if (use_V) {
            p_part = c_fma(ansatz->c_V, L->V, p_part);
            q_part = c_fma(ansatz->c_V, c_make(L->Kp.re + half, L->Kp.im), q_part);
        }
        if (use_K) {
            p_part = c_fma(ansatz->c_K, c_make(L->K.re - half, L->K.im), p_part);
            q_part = c_fma(ansatz->c_K, L->H, q_part);
        }
        return c_sub(q_part, c_mul(row_bc_alpha, p_part));
    }
}

/* ========================================================================= *
 *  2D Indirect BEM Kernels
 * ========================================================================= */

static inline PSPDirectBEMComplex indirect_entry_2d(const PSPDirectBEMElement2D *elements,
                                                    const PSPDirectBEMComplex *diag,
                                                    intptr_t row, intptr_t col,
                                                    const PSPDirectBEMParams *params,
                                                    const PSPIndirectBEMAnsatz *ansatz) {
    if (row == col) return diag[row];

    const PSPDirectBEMElement2D *target = &elements[row];
    const PSPDirectBEMElement2D *source = &elements[col];
    const bool use_V = !c_is_zero(ansatz->c_V);
    const bool use_K = !c_is_zero(ansatz->c_K);

    bool need_p = (target->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_q = (target->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);

    LayerQuad L = integrate_segment_2d(params,
                                       target->centroid, target->normal,
                                       source,
                                       use_V && need_p,
                                       use_K && need_p,
                                       use_V && need_q,
                                       use_K && need_q);
    return combine_indirect_row_entry(&L, target->bc_kind, target->bc_alpha, ansatz, false);
}

typedef struct {
    const PSPDirectBEMElement2D *elements;
    const PSPDirectBEMComplex *diag;
    intptr_t count;
    const PSPDirectBEMParams *params;
    const PSPIndirectBEMAnsatz *ansatz;
    bool accumulate;
    enum CBLAS_TRANSPOSE trans;
    intptr_t nrhs;
    const PSPDirectBEMComplex *X;
    intptr_t ldX;
    PSPDirectBEMComplex *Y;
    intptr_t ldY;
} Indirect2DContext;

static void indirect_diag_2d_worker(void *ctx_ptr, size_t idx) {
    Indirect2DContext *ctx = (Indirect2DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    const PSPDirectBEMElement2D *el = &ctx->elements[i];
    const bool use_V = !c_is_zero(ctx->ansatz->c_V);
    const bool use_K = !c_is_zero(ctx->ansatz->c_K);
    bool need_V = use_V && (el->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_H = use_K && (el->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);

    LayerQuad L = layer_zero();
    self_integrals_2d(ctx->params->wavenumber, el->length, need_V, need_H, &L.V, &L.H);
    ctx->Y[i] = combine_indirect_row_entry(&L, el->bc_kind, el->bc_alpha, ctx->ansatz, true);
}

void psp_indirect_bem_2d_diagonal(const PSPDirectBEMElement2D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params,
                                  const PSPIndirectBEMAnsatz *ansatz,
                                  PSPDirectBEMComplex *diag_out) {
    if (count <= 0) return;
    Indirect2DContext ctx = { elements, NULL, count, params, ansatz, false, CblasNoTrans, 1, NULL, 0, diag_out, count };
    if (count >= 64) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, indirect_diag_2d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) indirect_diag_2d_worker(&ctx, (size_t)i);
    }
}

static void indirect_matvec_2d_worker(void *ctx_ptr, size_t idx) {
    Indirect2DContext *ctx = (Indirect2DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t n = ctx->count;
    intptr_t nrhs = ctx->nrhs;

    if (nrhs == 1) {
        PSPDirectBEMComplex sum = ctx->accumulate ? ctx->Y[i] : c_zero();
        for (intptr_t j = 0; j < n; ++j) {
            PSPDirectBEMComplex a;
            if (ctx->trans == CblasNoTrans) {
                a = indirect_entry_2d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
            } else if (ctx->trans == CblasTrans) {
                a = indirect_entry_2d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz);
            } else {
                a = c_conj(indirect_entry_2d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz));
            }
            sum = c_fma(a, ctx->X[j], sum);
        }
        ctx->Y[i] = sum;
        return;
    }

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < nrhs; ++c) ctx->Y[i + c * ctx->ldY] = c_zero();
    }
    for (intptr_t j = 0; j < n; ++j) {
        PSPDirectBEMComplex a;
        if (ctx->trans == CblasNoTrans) {
            a = indirect_entry_2d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
        } else if (ctx->trans == CblasTrans) {
            a = indirect_entry_2d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz);
        } else {
            a = c_conj(indirect_entry_2d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz));
        }
        for (intptr_t c = 0; c < nrhs; ++c) {
            ctx->Y[i + c * ctx->ldY] = c_fma(a, ctx->X[j + c * ctx->ldX], ctx->Y[i + c * ctx->ldY]);
        }
    }
}

void psp_indirect_bem_2d_matvec(const PSPDirectBEMElement2D *elements,
                                const PSPDirectBEMComplex *diag,
                                intptr_t count,
                                const PSPDirectBEMParams *params,
                                const PSPIndirectBEMAnsatz *ansatz,
                                bool accumulate,
                                enum CBLAS_TRANSPOSE trans,
                                intptr_t nrhs,
                                const PSPDirectBEMComplex *X,
                                intptr_t ldX,
                                PSPDirectBEMComplex *Y,
                                intptr_t ldY) {
    if (count <= 0 || nrhs <= 0) return;
    Indirect2DContext ctx = { elements, diag, count, params, ansatz, accumulate, trans, nrhs, X, ldX, Y, ldY };
    if (count >= 32) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, indirect_matvec_2d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) indirect_matvec_2d_worker(&ctx, (size_t)i);
    }
}

static void dense_indirect_2d_worker(void *ctx_ptr, size_t idx) {
    Indirect2DContext *ctx = (Indirect2DContext *)ctx_ptr;
    intptr_t col = (intptr_t)idx;
    PSPDirectBEMComplex *colPtr = ctx->Y + col * ctx->ldY;
    for (intptr_t row = 0; row < ctx->count; ++row) {
        colPtr[row] = indirect_entry_2d(ctx->elements, ctx->diag, row, col, ctx->params, ctx->ansatz);
    }
}

void psp_indirect_bem_2d_assemble_dense(const PSPDirectBEMElement2D *elements,
                                        const PSPDirectBEMComplex *diag,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        PSPDirectBEMComplex *A_out,
                                        intptr_t ldA) {
    if (count <= 0) return;
    Indirect2DContext ctx = { elements, diag, count, params, ansatz, false, CblasNoTrans, 1, NULL, 0, A_out, ldA };
    if (count >= 16) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, dense_indirect_2d_worker);
    } else {
        for (intptr_t c = 0; c < count; ++c) dense_indirect_2d_worker(&ctx, (size_t)c);
    }
}

typedef struct {
    const PSPDirectBEMElement2D *elements;
    intptr_t count;
    const PSPDirectBEMParams *params;
    const PSPIndirectBEMAnsatz *ansatz;
    const PSPDirectBEMComplex *density;
    intptr_t ldD;
    intptr_t nrhs;
    const simd_double2 *receivers;
    intptr_t nr;
    bool accumulate;
    PSPDirectBEMComplex *out;
    intptr_t ldOut;
} IndirectEval2DContext;

static void indirect_eval_2d_worker(void *ctx_ptr, size_t idx) {
    IndirectEval2DContext *ctx = (IndirectEval2DContext *)ctx_ptr;
    intptr_t r = (intptr_t)idx;
    simd_double2 xr = ctx->receivers[r];
    simd_double2 dummy_n = simd_make_double2(0.0, 0.0);
    const bool use_V = !c_is_zero(ctx->ansatz->c_V);
    const bool use_K = !c_is_zero(ctx->ansatz->c_K);

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < ctx->nrhs; ++c) ctx->out[r + c * ctx->ldOut] = c_zero();
    }

    for (intptr_t j = 0; j < ctx->count; ++j) {
        LayerQuad L = integrate_segment_2d(ctx->params, xr, dummy_n, &ctx->elements[j],
                                           use_V, use_K, false, false);
        PSPDirectBEMComplex w = c_zero();
        if (use_V) w = c_fma(ctx->ansatz->c_V, L.V, w);
        if (use_K) w = c_fma(ctx->ansatz->c_K, L.K, w);
        for (intptr_t c = 0; c < ctx->nrhs; ++c) {
            ctx->out[r + c * ctx->ldOut] = c_fma(w, ctx->density[j + c * ctx->ldD], ctx->out[r + c * ctx->ldOut]);
        }
    }
}

void psp_indirect_bem_2d_evaluate_field(const PSPDirectBEMElement2D *elements,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        const PSPDirectBEMComplex *density,
                                        intptr_t ldD,
                                        intptr_t nrhs,
                                        const simd_double2 *receivers,
                                        intptr_t nr,
                                        bool accumulate,
                                        PSPDirectBEMComplex *out,
                                        intptr_t ldOut) {
    if (count <= 0 || nr <= 0 || nrhs <= 0) return;
    IndirectEval2DContext ctx = { elements, count, params, ansatz, density, ldD, nrhs, receivers, nr, accumulate, out, ldOut };
    if (nr >= 16) {
        dispatch_apply_f((size_t)nr, DISPATCH_APPLY_AUTO, &ctx, indirect_eval_2d_worker);
    } else {
        for (intptr_t r = 0; r < nr; ++r) indirect_eval_2d_worker(&ctx, (size_t)r);
    }
}

/* ========================================================================= *
 *  3D Indirect BEM Kernels
 * ========================================================================= */

static inline PSPDirectBEMComplex indirect_entry_3d(const PSPDirectBEMElement3D *elements,
                                                    const PSPDirectBEMComplex *diag,
                                                    intptr_t row, intptr_t col,
                                                    const PSPDirectBEMParams *params,
                                                    const PSPIndirectBEMAnsatz *ansatz) {
    if (row == col) return diag[row];

    const PSPDirectBEMElement3D *target = &elements[row];
    const PSPDirectBEMElement3D *source = &elements[col];
    const bool use_V = !c_is_zero(ansatz->c_V);
    const bool use_K = !c_is_zero(ansatz->c_K);

    bool need_p = (target->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_q = (target->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);

    LayerQuad L = integrate_triangle_3d(params,
                                        target->centroid, target->normal,
                                        source,
                                        use_V && need_p,
                                        use_K && need_p,
                                        use_V && need_q,
                                        use_K && need_q);
    return combine_indirect_row_entry(&L, target->bc_kind, target->bc_alpha, ansatz, false);
}

typedef struct {
    const PSPDirectBEMElement3D *elements;
    const PSPDirectBEMComplex *diag;
    intptr_t count;
    const PSPDirectBEMParams *params;
    const PSPIndirectBEMAnsatz *ansatz;
    bool accumulate;
    enum CBLAS_TRANSPOSE trans;
    intptr_t nrhs;
    const PSPDirectBEMComplex *X;
    intptr_t ldX;
    PSPDirectBEMComplex *Y;
    intptr_t ldY;
    const intptr_t *row_starts;
    const int32_t *col_indices;
} Indirect3DContext;

static void indirect_diag_3d_worker(void *ctx_ptr, size_t idx) {
    Indirect3DContext *ctx = (Indirect3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    const PSPDirectBEMElement3D *el = &ctx->elements[i];
    const bool use_V = !c_is_zero(ctx->ansatz->c_V);
    const bool use_K = !c_is_zero(ctx->ansatz->c_K);
    bool need_V = use_V && (el->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_H = use_K && (el->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);

    LayerQuad L = layer_zero();
    self_integrals_3d(ctx->params->wavenumber, el, need_V, need_H, &L.V, &L.H);
    ctx->Y[i] = combine_indirect_row_entry(&L, el->bc_kind, el->bc_alpha, ctx->ansatz, true);
}

void psp_indirect_bem_3d_diagonal(const PSPDirectBEMElement3D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params,
                                  const PSPIndirectBEMAnsatz *ansatz,
                                  PSPDirectBEMComplex *diag_out) {
    if (count <= 0) return;
    Indirect3DContext ctx = { elements, NULL, count, params, ansatz, false, CblasNoTrans, 1, NULL, 0, diag_out, count, NULL, NULL };
    if (count >= 64) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, indirect_diag_3d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) indirect_diag_3d_worker(&ctx, (size_t)i);
    }
}

static void indirect_matvec_3d_worker(void *ctx_ptr, size_t idx) {
    Indirect3DContext *ctx = (Indirect3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t n = ctx->count;
    intptr_t nrhs = ctx->nrhs;

    if (nrhs == 1) {
        PSPDirectBEMComplex sum = ctx->accumulate ? ctx->Y[i] : c_zero();
        for (intptr_t j = 0; j < n; ++j) {
            PSPDirectBEMComplex a;
            if (ctx->trans == CblasNoTrans) {
                a = indirect_entry_3d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
            } else if (ctx->trans == CblasTrans) {
                a = indirect_entry_3d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz);
            } else {
                a = c_conj(indirect_entry_3d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz));
            }
            sum = c_fma(a, ctx->X[j], sum);
        }
        ctx->Y[i] = sum;
        return;
    }

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < nrhs; ++c) ctx->Y[i + c * ctx->ldY] = c_zero();
    }
    for (intptr_t j = 0; j < n; ++j) {
        PSPDirectBEMComplex a;
        if (ctx->trans == CblasNoTrans) {
            a = indirect_entry_3d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
        } else if (ctx->trans == CblasTrans) {
            a = indirect_entry_3d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz);
        } else {
            a = c_conj(indirect_entry_3d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz));
        }
        for (intptr_t c = 0; c < nrhs; ++c) {
            ctx->Y[i + c * ctx->ldY] = c_fma(a, ctx->X[j + c * ctx->ldX], ctx->Y[i + c * ctx->ldY]);
        }
    }
}

void psp_indirect_bem_3d_matvec(const PSPDirectBEMElement3D *elements,
                                const PSPDirectBEMComplex *diag,
                                intptr_t count,
                                const PSPDirectBEMParams *params,
                                const PSPIndirectBEMAnsatz *ansatz,
                                bool accumulate,
                                enum CBLAS_TRANSPOSE trans,
                                intptr_t nrhs,
                                const PSPDirectBEMComplex *X,
                                intptr_t ldX,
                                PSPDirectBEMComplex *Y,
                                intptr_t ldY) {
    if (count <= 0 || nrhs <= 0) return;
    Indirect3DContext ctx = { elements, diag, count, params, ansatz, accumulate, trans, nrhs, X, ldX, Y, ldY, NULL, NULL };
    if (count >= 16) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, indirect_matvec_3d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) indirect_matvec_3d_worker(&ctx, (size_t)i);
    }
}

static void indirect_matvec_3d_near_csr_worker(void *ctx_ptr, size_t idx) {
    Indirect3DContext *ctx = (Indirect3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t nrhs = ctx->nrhs;
    intptr_t start = ctx->row_starts[i];
    intptr_t end = ctx->row_starts[i + 1];

    if (nrhs == 1) {
        PSPDirectBEMComplex sum = ctx->accumulate ? ctx->Y[i] : c_zero();
        sum = c_fma(ctx->diag[i], ctx->X[i], sum);
        if (ctx->col_indices) {
            for (intptr_t p = start; p < end; ++p) {
                intptr_t j = (intptr_t)ctx->col_indices[p];
                PSPDirectBEMComplex a = indirect_entry_3d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
                sum = c_fma(a, ctx->X[j], sum);
            }
        }
        ctx->Y[i] = sum;
        return;
    }

    for (intptr_t c = 0; c < nrhs; ++c) {
        PSPDirectBEMComplex base = ctx->accumulate ? ctx->Y[i + c * ctx->ldY] : c_zero();
        ctx->Y[i + c * ctx->ldY] = c_fma(ctx->diag[i], ctx->X[i + c * ctx->ldX], base);
    }
    if (ctx->col_indices) {
        for (intptr_t p = start; p < end; ++p) {
            intptr_t j = (intptr_t)ctx->col_indices[p];
            PSPDirectBEMComplex a = indirect_entry_3d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
            for (intptr_t c = 0; c < nrhs; ++c) {
                ctx->Y[i + c * ctx->ldY] = c_fma(a, ctx->X[j + c * ctx->ldX], ctx->Y[i + c * ctx->ldY]);
            }
        }
    }
}

void psp_indirect_bem_3d_matvec_near_csr(const PSPDirectBEMElement3D *elements,
                                         const PSPDirectBEMComplex *diag,
                                         intptr_t count,
                                         const PSPDirectBEMParams *params,
                                         const PSPIndirectBEMAnsatz *ansatz,
                                         const intptr_t *row_starts,
                                         const int32_t * _Nullable col_indices,
                                         bool accumulate,
                                         intptr_t nrhs,
                                         const PSPDirectBEMComplex *X,
                                         intptr_t ldX,
                                         PSPDirectBEMComplex *Y,
                                         intptr_t ldY) {
    if (count <= 0 || nrhs <= 0) return;
    Indirect3DContext ctx = { elements, diag, count, params, ansatz, accumulate, CblasNoTrans, nrhs, X, ldX, Y, ldY, row_starts, col_indices };
    if (count >= 16) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, indirect_matvec_3d_near_csr_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) indirect_matvec_3d_near_csr_worker(&ctx, (size_t)i);
    }
}

static void dense_indirect_3d_worker(void *ctx_ptr, size_t idx) {
    Indirect3DContext *ctx = (Indirect3DContext *)ctx_ptr;
    intptr_t col = (intptr_t)idx;
    PSPDirectBEMComplex *colPtr = ctx->Y + col * ctx->ldY;
    for (intptr_t row = 0; row < ctx->count; ++row) {
        colPtr[row] = indirect_entry_3d(ctx->elements, ctx->diag, row, col, ctx->params, ctx->ansatz);
    }
}

void psp_indirect_bem_3d_assemble_dense(const PSPDirectBEMElement3D *elements,
                                        const PSPDirectBEMComplex *diag,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        PSPDirectBEMComplex *A_out,
                                        intptr_t ldA) {
    if (count <= 0) return;
    Indirect3DContext ctx = { elements, diag, count, params, ansatz, false, CblasNoTrans, 1, NULL, 0, A_out, ldA, NULL, NULL };
    if (count >= 8) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, dense_indirect_3d_worker);
    } else {
        for (intptr_t c = 0; c < count; ++c) dense_indirect_3d_worker(&ctx, (size_t)c);
    }
}

typedef struct {
    const PSPDirectBEMElement3D *elements;
    intptr_t count;
    const PSPDirectBEMParams *params;
    const PSPIndirectBEMAnsatz *ansatz;
    const PSPDirectBEMComplex *density;
    intptr_t ldD;
    intptr_t nrhs;
    const simd_double3 *receivers;
    intptr_t nr;
    bool accumulate;
    PSPDirectBEMComplex *out;
    intptr_t ldOut;
} IndirectEval3DContext;

static void indirect_eval_3d_worker(void *ctx_ptr, size_t idx) {
    IndirectEval3DContext *ctx = (IndirectEval3DContext *)ctx_ptr;
    intptr_t r = (intptr_t)idx;
    simd_double3 xr = ctx->receivers[r];
    simd_double3 dummy_n = simd_make_double3(0.0, 0.0, 0.0);
    const bool use_V = !c_is_zero(ctx->ansatz->c_V);
    const bool use_K = !c_is_zero(ctx->ansatz->c_K);

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < ctx->nrhs; ++c) ctx->out[r + c * ctx->ldOut] = c_zero();
    }

    for (intptr_t j = 0; j < ctx->count; ++j) {
        LayerQuad L = integrate_triangle_3d(ctx->params, xr, dummy_n, &ctx->elements[j],
                                            use_V, use_K, false, false);
        PSPDirectBEMComplex w = c_zero();
        if (use_V) w = c_fma(ctx->ansatz->c_V, L.V, w);
        if (use_K) w = c_fma(ctx->ansatz->c_K, L.K, w);
        for (intptr_t c = 0; c < ctx->nrhs; ++c) {
            ctx->out[r + c * ctx->ldOut] = c_fma(w, ctx->density[j + c * ctx->ldD], ctx->out[r + c * ctx->ldOut]);
        }
    }
}

void psp_indirect_bem_3d_evaluate_field(const PSPDirectBEMElement3D *elements,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        const PSPDirectBEMComplex *density,
                                        intptr_t ldD,
                                        intptr_t nrhs,
                                        const simd_double3 *receivers,
                                        intptr_t nr,
                                        bool accumulate,
                                        PSPDirectBEMComplex *out,
                                        intptr_t ldOut) {
    if (count <= 0 || nr <= 0 || nrhs <= 0) return;
    IndirectEval3DContext ctx = { elements, count, params, ansatz, density, ldD, nrhs, receivers, nr, accumulate, out, ldOut };
    if (nr >= 16) {
        dispatch_apply_f((size_t)nr, DISPATCH_APPLY_AUTO, &ctx, indirect_eval_3d_worker);
    } else {
        for (intptr_t r = 0; r < nr; ++r) indirect_eval_3d_worker(&ctx, (size_t)r);
    }
}

/* ========================================================================= *
 *  3D Oriented Acoustic Dipole Sources & SIMD Split Scattered Evaluation
 * ========================================================================= */

static inline PSPDirectBEMComplex c3_dot_real(PSPDirectBEMComplex3 m, simd_double3 v) {
    return c_make(fma(m.x.re, v.x, fma(m.y.re, v.y, m.z.re * v.z)),
                  fma(m.x.im, v.x, fma(m.y.im, v.y, m.z.im * v.z)));
}

static inline void eval_dipole_3d_point(PSPDirectBEMComplex k,
                                        simd_double3 x,
                                        simd_double3 nx,
                                        bool need_dpdn,
                                        simd_double3 xd,
                                        PSPDirectBEMComplex3 md,
                                        PSPDirectBEMComplex *out_p,
                                        PSPDirectBEMComplex *out_dpdn) {
    simd_double3 const d = x - xd;
    double const r2 = simd_length_squared(d);
    if (r2 <= 1.0e-30) {
        *out_p = c_zero();
        *out_dpdn = c_zero();
        return;
    }

    double const inv_r2 = 1.0 / r2;
    double const r = sqrt(r2);
    PSPDirectBEMComplex const z = c_scale(k, r);
    PSPDirectBEMComplex const G = c_scale(c_exp_iz(z), PSP_INV_4PI / r);
    PSPDirectBEMComplex const one_minus_iz = c_make(1.0 + z.im, -z.re);
    PSPDirectBEMComplex const m_dot_d = c3_dot_real(md, d);
    PSPDirectBEMComplex const G_inv_r2 = c_scale(G, inv_r2);

    /* p_inc(x) = -m_d · grad_x G_k(x, x_d) = (m_d · d) * (1 - i k r) / r^2 * G_k(r) */
    *out_p = c_mul(m_dot_d, c_mul(one_minus_iz, G_inv_r2));

    if (!need_dpdn) {
        *out_dpdn = c_zero();
        return;
    }

    /* dp_inc/dn_x = (G / r^2) * [(1 - i z)(m_d · n_x) - (3 - 3 i z - z^2)((m_d · d)(d · n_x) / r^2)] */
    PSPDirectBEMComplex const m_dot_nx = c3_dot_real(md, nx);
    double const d_dot_nx = simd_dot(d, nx);
    PSPDirectBEMComplex const z2 = c_mul(z, z);
    PSPDirectBEMComplex const poly = c_make(3.0 + 3.0 * z.im - z2.re, -3.0 * z.re - z2.im);
    PSPDirectBEMComplex const term1 = c_mul(one_minus_iz, m_dot_nx);
    PSPDirectBEMComplex const term2 = c_mul(poly, c_scale(m_dot_d, d_dot_nx * inv_r2));
    *out_dpdn = c_mul(G_inv_r2, c_sub(term1, term2));
}

void psp_direct_bem_3d_incident_dipoles(const PSPDirectBEMElement3D *elements,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const simd_double3 *positions,
                                        const PSPDirectBEMComplex3 *moments,
                                        intptr_t nd,
                                        PSPDirectBEMComplex *B,
                                        intptr_t ldB) {
    if (count <= 0 || nd <= 0) return;
    const PSPDirectBEMComplex k = params->wavenumber;
    const PSPDirectBEMComplex beta = params->beta;
    const bool use_beta = !c_is_zero(beta);

    for (intptr_t d = 0; d < nd; ++d) {
        const simd_double3 xd = positions[d];
        const PSPDirectBEMComplex3 md = moments[d];
        PSPDirectBEMComplex *col = B + d * ldB;
        for (intptr_t i = 0; i < count; ++i) {
            PSPDirectBEMComplex p_inc = c_zero(), dpdn = c_zero();
            eval_dipole_3d_point(k, elements[i].centroid, elements[i].normal,
                                 use_beta, xd, md, &p_inc, &dpdn);
            if (use_beta) {
                p_inc = c_fma(beta, dpdn, p_inc);
            }
            col[i] = p_inc;
        }
    }
}

void psp_indirect_bem_3d_incident_dipoles(const PSPDirectBEMElement3D *elements,
                                          intptr_t count,
                                          const PSPDirectBEMParams *params,
                                          const simd_double3 *positions,
                                          const PSPDirectBEMComplex3 *moments,
                                          intptr_t nd,
                                          PSPDirectBEMComplex *B,
                                          intptr_t ldB) {
    if (count <= 0 || nd <= 0) return;
    const PSPDirectBEMComplex k = params->wavenumber;

    for (intptr_t d = 0; d < nd; ++d) {
        const simd_double3 xd = positions[d];
        const PSPDirectBEMComplex3 md = moments[d];
        PSPDirectBEMComplex *col = B + d * ldB;
        for (intptr_t i = 0; i < count; ++i) {
            const PSPDirectBEMElement3D *el = &elements[i];
            const bool need_dpdn = (el->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);
            PSPDirectBEMComplex p_inc = c_zero(), dpdn = c_zero();
            eval_dipole_3d_point(k, el->centroid, el->normal, need_dpdn, xd, md, &p_inc, &dpdn);

            if (el->bc_kind == PSP_DIRECT_BEM_BC_DIRICHLET) {
                col[i] = c_sub(el->bc_value, p_inc);
            } else if (el->bc_kind == PSP_DIRECT_BEM_BC_NEUMANN) {
                col[i] = c_sub(el->bc_value, dpdn);
            } else {
                /* Robin: bc_value - (dp_inc/dn - bc_alpha * p_inc) */
                PSPDirectBEMComplex comb = c_sub(dpdn, c_mul(el->bc_alpha, p_inc));
                col[i] = c_sub(el->bc_value, comb);
            }
        }
    }
}

void psp_direct_bem_3d_dipole_field(PSPDirectBEMComplex wavenumber,
                                    const simd_double3 *positions,
                                    const PSPDirectBEMComplex3 *moments,
                                    intptr_t nd,
                                    const simd_double3 *receivers,
                                    intptr_t nr,
                                    PSPDirectBEMComplex *out,
                                    intptr_t ldOut) {
    if (nd <= 0 || nr <= 0) return;
    const simd_double3 zero_n = simd_make_double3(0.0, 0.0, 0.0);
    for (intptr_t d = 0; d < nd; ++d) {
        const simd_double3 xd = positions[d];
        const PSPDirectBEMComplex3 md = moments[d];
        PSPDirectBEMComplex *col = out + d * ldOut;
        for (intptr_t r = 0; r < nr; ++r) {
            PSPDirectBEMComplex p_inc = c_zero(), dummy = c_zero();
            eval_dipole_3d_point(wavenumber, receivers[r], zero_n, false, xd, md, &p_inc, &dummy);
            col[r] = p_inc;
        }
    }
}

/* 1-ULP call-free NEON Estrin sincos(x) & exp(x) on simd_double4 */
static inline __attribute__((__always_inline__)) void bem_simd_sincos_d4(simd_double4 x,
                                                                         simd_double4 * restrict out_sin,
                                                                         simd_double4 * restrict out_cos) {
    if (__builtin_expect(!simd_all(simd_abs(x) < 1.0e6), 0)) {
        *out_sin = simd_make_double4(sin(x[0]), sin(x[1]), sin(x[2]), sin(x[3]));
        *out_cos = simd_make_double4(cos(x[0]), cos(x[1]), cos(x[2]), cos(x[3]));
        return;
    }
    const double inv_pio2 = 0x1.45f306dc9c883p-1;
    const double pio2_1   = 0x1.921fb50000000p+0;
    const double pio2_2   = 0x1.110b460000000p-26;
    const double pio2_3   = 0x1.1a62633145c07p-54;

    simd_double4 const kd = rint(x * inv_pio2);
    simd_long4 const ki = simd_long(kd);
    simd_double4 const r = fma(-kd, pio2_3, fma(-kd, pio2_2, fma(-kd, pio2_1, x)));
    simd_double4 const r2 = r * r;
    simd_double4 const r4 = r2 * r2;

    simd_double4 const s01 = fma(r4, fma(r2,  1.0 / 362880.0,     -1.0 / 5040.0),
                                     fma(r2,  1.0 / 120.0,        -1.0 / 6.0));
    simd_double4 const s23 = fma(r4, -1.0 / 1307674368000.0,
                                     fma(r2,  1.0 / 6227020800.0, -1.0 / 39916800.0));
    simd_double4 const sr = fma(r * r2, fma(r4 * r4, s23, s01), r);

    simd_double4 const c01 = fma(r4, fma(r2,  1.0 / 40320.0,      -1.0 / 720.0),
                                     fma(r2,  1.0 / 24.0,         -0.5));
    simd_double4 const c23 = fma(r4, fma(r2,  1.0 / 20922789888000.0, -1.0 / 87178291200.0),
                                     fma(r2,  1.0 / 479001600.0,      -1.0 / 3628800.0));
    simd_double4 const cr = fma(r2, fma(r4 * r4, c23, c01), 1.0);

    simd_long4 const swap_m = ((ki & 1L) != 0L);
    simd_double4 const sn0 = simd_select(sr, cr, swap_m);
    simd_double4 const cs0 = simd_select(cr, sr, swap_m);

    *out_sin = simd_select(sn0, -sn0, ((ki & 2L) != 0L));
    *out_cos = simd_select(cs0, -cs0, (((ki + 1L) & 2L) != 0L));
}

static inline __attribute__((__always_inline__)) simd_double4 bem_simd_exp_d4(simd_double4 x) {
    const double inv_ln2 = 0x1.71547652b82fep+0;
    const double ln2_hi  = 0x1.62e42fefa39efp-1;
    const double ln2_lo  = 0x1.abc9e3b39803fp-56;

    simd_double4 const xc = simd_clamp(x, -708.0, 708.0);
    simd_double4 const kd = rint(xc * inv_ln2);
    simd_long4 const ki = simd_long(kd);
    simd_double4 const r = fma(-kd, ln2_lo, fma(-kd, ln2_hi, xc));
    simd_double4 const r2 = r * r;
    simd_double4 const r4 = r2 * r2;

    /* Degree-12 Estrin polynomial on |r| <= ln(2)/2 (~0.3466): error < 1.7e-16 */
    simd_double4 const p01 = fma(r2, fma(r, 1.0 / 120.0,      1.0 / 24.0),
                                     fma(r, 1.0 / 6.0,        0.5));
    simd_double4 const p23 = fma(r2, fma(r, 1.0 / 362880.0,   1.0 / 40320.0),
                                     fma(r, 1.0 / 5040.0,     1.0 / 720.0));
    simd_double4 const p45 = fma(r2, 1.0 / 479001600.0,
                                     fma(r, 1.0 / 39916800.0, 1.0 / 3628800.0));
    simd_double4 const tail = fma(r4 * r4, p45, fma(r4, p23, p01));
    simd_double4 const er = fma(r2, tail, r + 1.0);

    simd_long4 const pow2_bits = (ki + 1023L) << 52;
    simd_double4 scale;
    memcpy(&scale, &pow2_bits, sizeof(scale));
    return simd_select((simd_double4)0.0, er * scale, x > -708.0);
}

typedef struct {
    const PSPDirectBEMElement3D *elements;
    intptr_t count;
    PSPDirectBEMComplex wavenumber;
    const PSPDirectBEMComplex *density;
    intptr_t nrhs;
    const simd_double3 *receivers;
    intptr_t nr;
    const double *w_inner;
    PSPDirectBEMComplex *p_scat_dir;
    PSPDirectBEMComplex *p_scat_refl;
} SplitEval3DContext;

static void split_eval_3d_worker(void *ctx_ptr, size_t idx) {
    const SplitEval3DContext *ctx = (const SplitEval3DContext *)ctx_ptr;
    const intptr_t r = (intptr_t)idx;
    const intptr_t count = ctx->count;
    const intptr_t nrhs = ctx->nrhs;
    const intptr_t nr = ctx->nr;
    const simd_double3 xm = ctx->receivers[r];
    const PSPDirectBEMComplex k = ctx->wavenumber;
    const bool has_damp = (k.im != 0.0);

    /* 7-point Dunavant padded to 2 x simd_double4 (lane 7 weight = 0) */
    const simd_double4 u_lo = { TRI7_U[0], TRI7_U[1], TRI7_U[2], TRI7_U[3] };
    const simd_double4 u_hi = { TRI7_U[4], TRI7_U[5], TRI7_U[6], 1.0 / 3.0 };
    const simd_double4 v_lo = { TRI7_V[0], TRI7_V[1], TRI7_V[2], TRI7_V[3] };
    const simd_double4 v_hi = { TRI7_V[4], TRI7_V[5], TRI7_V[6], 1.0 / 3.0 };
    const simd_double4 w_lo = { TRI7_W[0] * PSP_INV_4PI, TRI7_W[1] * PSP_INV_4PI,
                                TRI7_W[2] * PSP_INV_4PI, TRI7_W[3] * PSP_INV_4PI };
    const simd_double4 w_hi = { TRI7_W[4] * PSP_INV_4PI, TRI7_W[5] * PSP_INV_4PI,
                                TRI7_W[6] * PSP_INV_4PI, 0.0 };

    for (intptr_t z = 0; z < nrhs; ++z) {
        ctx->p_scat_dir[z * nr + r]  = c_zero();
        ctx->p_scat_refl[z * nr + r] = c_zero();
    }

    for (intptr_t j = 0; j < count; ++j) {
        const PSPDirectBEMElement3D *el = &ctx->elements[j];
        if (el->area <= 0.0) continue;

        const simd_double3 v0 = el->v0;
        const simd_double3 e1 = el->v1 - v0;
        const simd_double3 e2 = el->v2 - v0;
        const simd_double3 ny = el->normal;
        const double area = el->area;
        const simd_double3 d0 = xm - v0;

        /* Tile 0 (g = 0..3) */
        simd_double4 const dx0 = d0.x - fma(e1.x, u_lo, e2.x * v_lo);
        simd_double4 const dy0 = d0.y - fma(e1.y, u_lo, e2.y * v_lo);
        simd_double4 const dz0 = d0.z - fma(e1.z, u_lo, e2.z * v_lo);
        simd_double4 const r2_0 = fma(dx0, dx0, fma(dy0, dy0, dz0 * dz0));
        simd_long4   const val0 = (r2_0 > 1.0e-24);
        simd_double4 const r2s0 = simd_select((simd_double4)1.0, r2_0, val0);
        simd_double4 const r0   = sqrt(r2s0);
        simd_double4 const ir0  = 1.0 / r0;
        simd_double4 const ir2_0 = 1.0 / r2s0;
        simd_double4 const dny0 = fma(dx0, ny.x, fma(dy0, ny.y, dz0 * ny.z));
        simd_double4 const zre0 = k.re * r0;
        simd_double4 const zim0 = k.im * r0;
        simd_double4 sin0, cos0;
        bem_simd_sincos_d4(zre0, &sin0, &cos0);
        simd_double4 const dmp0 = has_damp ? bem_simd_exp_d4(-zim0) : (simd_double4)1.0;
        simd_double4 const amp0 = simd_select((simd_double4)0.0,
                                              (area * w_lo) * dmp0 * ir0 * (dny0 * ir2_0), val0);
        simd_double4 const omz0 = 1.0 + zim0;
        simd_double4 const kre0 = amp0 * fma(omz0, cos0, zre0 * sin0);
        simd_double4 const kim0 = amp0 * fma(omz0, sin0, -zre0 * cos0);

        /* Tile 1 (g = 4..6, lane 7 masked out by w_hi[3] == 0) */
        simd_double4 const dx1 = d0.x - fma(e1.x, u_hi, e2.x * v_hi);
        simd_double4 const dy1 = d0.y - fma(e1.y, u_hi, e2.y * v_hi);
        simd_double4 const dz1 = d0.z - fma(e1.z, u_hi, e2.z * v_hi);
        simd_double4 const r2_1 = fma(dx1, dx1, fma(dy1, dy1, dz1 * dz1));
        simd_long4   const val1 = (r2_1 > 1.0e-24);
        simd_double4 const r2s1 = simd_select((simd_double4)1.0, r2_1, val1);
        simd_double4 const r1   = sqrt(r2s1);
        simd_double4 const ir1  = 1.0 / r1;
        simd_double4 const ir2_1 = 1.0 / r2s1;
        simd_double4 const dny1 = fma(dx1, ny.x, fma(dy1, ny.y, dz1 * ny.z));
        simd_double4 const zre1 = k.re * r1;
        simd_double4 const zim1 = k.im * r1;
        simd_double4 sin1, cos1;
        bem_simd_sincos_d4(zre1, &sin1, &cos1);
        simd_double4 const dmp1 = has_damp ? bem_simd_exp_d4(-zim1) : (simd_double4)1.0;
        simd_double4 const amp1 = simd_select((simd_double4)0.0,
                                              (area * w_hi) * dmp1 * ir1 * (dny1 * ir2_1), val1);
        simd_double4 const omz1 = 1.0 + zim1;
        simd_double4 const kre1 = amp1 * fma(omz1, cos1, zre1 * sin1);
        simd_double4 const kim1 = amp1 * fma(omz1, sin1, -zre1 * cos1);

        const PSPDirectBEMComplex K_rj = c_make(simd_reduce_add(kre0 + kre1),
                                                simd_reduce_add(kim0 + kim1));

        for (intptr_t z = 0; z < nrhs; ++z) {
            const double wi = ctx->w_inner[(z * nr + r) * count + j];
            const double wd = 1.0 - wi;
            const PSPDirectBEMComplex contrib = c_mul(K_rj, ctx->density[z * count + j]);
            const intptr_t out_idx = z * nr + r;
            if (wd != 0.0) {
                ctx->p_scat_dir[out_idx] = c_add(ctx->p_scat_dir[out_idx], c_scale(contrib, wd));
            }
            if (wi != 0.0) {
                ctx->p_scat_refl[out_idx] = c_add(ctx->p_scat_refl[out_idx], c_scale(contrib, wi));
            }
        }
    }
}

void psp_indirect_bem_3d_evaluate_split_3d(const PSPDirectBEMElement3D *elements,
                                           intptr_t count,
                                           PSPDirectBEMComplex wavenumber,
                                           const PSPDirectBEMComplex *density,
                                           intptr_t nrhs,
                                           const simd_double3 *receivers,
                                           intptr_t nr,
                                           const double *w_inner,
                                           PSPDirectBEMComplex *p_scat_dir,
                                           PSPDirectBEMComplex *p_scat_refl) {
    if (nr <= 0 || nrhs <= 0) return;
    if (count <= 0) {
        memset(p_scat_dir,  0, (size_t)(nr * nrhs) * sizeof(PSPDirectBEMComplex));
        memset(p_scat_refl, 0, (size_t)(nr * nrhs) * sizeof(PSPDirectBEMComplex));
        return;
    }

    SplitEval3DContext ctx = {
        elements, count, wavenumber, density, nrhs, receivers, nr, w_inner, p_scat_dir, p_scat_refl
    };
    if (nr >= 4 && nr * count >= 256) {
        dispatch_apply_f((size_t)nr, DISPATCH_APPLY_AUTO, &ctx, split_eval_3d_worker);
    } else {
        for (intptr_t r = 0; r < nr; ++r) split_eval_3d_worker(&ctx, (size_t)r);
    }
}

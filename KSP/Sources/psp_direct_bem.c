//
//  psp_direct_bem.c
//  MUTE — Matrix-Free 2D Direct & Indirect Helmholtz BEM Kernels
//
#include "psp_direct_bem_priv.h"

/* Complex Hankel functions H_0^(1)(z) and H_1^(1)(z) for Re(z) >= 0, Im(z) >= 0, |z| > 0. */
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
        double complex y1_s = -half_z;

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
        double osc1 = (kL * kL) / 24.0;
        if (osc1 >= tol) {
            elements[j].r_safe_far = DBL_MAX;
        } else {
            double rem = fmax(tol - osc1, 0.25 * tol);
            double r_geom = 0.5 * L * sqrt(Cm / rem);
            elements[j].r_safe_far = fmax(r_geom, 2.0 * L);
        }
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
 *  2D Direct Public Entry Points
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
        switch (ctx->trans) {
            case CblasNoTrans:
                for (intptr_t j = 0; j < n; ++j) {
                    PSPDirectBEMComplex a = entry_2d(ctx->elements, ctx->diag, i, j, ctx->params);
                    sum = c_fma(a, ctx->X[j], sum);
                }
                break;
            case CblasTrans:
                for (intptr_t j = 0; j < n; ++j) {
                    PSPDirectBEMComplex a = entry_2d(ctx->elements, ctx->diag, j, i, ctx->params);
                    sum = c_fma(a, ctx->X[j], sum);
                }
                break;
            default:
                for (intptr_t j = 0; j < n; ++j) {
                    PSPDirectBEMComplex a = c_conj(entry_2d(ctx->elements, ctx->diag, j, i, ctx->params));
                    sum = c_fma(a, ctx->X[j], sum);
                }
                break;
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
        switch (ctx->trans) {
            case CblasNoTrans:
                a = entry_2d(ctx->elements, ctx->diag, i, j, ctx->params);
                break;
            case CblasTrans:
                a = entry_2d(ctx->elements, ctx->diag, j, i, ctx->params);
                break;
            default:
                a = c_conj(entry_2d(ctx->elements, ctx->diag, j, i, ctx->params));
                break;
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
            switch (ctx->trans) {
                case CblasNoTrans:
                    a = indirect_entry_2d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
                    break;
                case CblasTrans:
                    a = indirect_entry_2d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz);
                    break;
                default:
                    a = c_conj(indirect_entry_2d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz));
                    break;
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
        switch (ctx->trans) {
            case CblasNoTrans:
                a = indirect_entry_2d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
                break;
            case CblasTrans:
                a = indirect_entry_2d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz);
                break;
            default:
                a = c_conj(indirect_entry_2d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz));
                break;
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

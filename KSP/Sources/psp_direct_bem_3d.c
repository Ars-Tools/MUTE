//
//  psp_direct_bem_3d.c
//  MUTE — Matrix-Free 3D Direct Helmholtz BEM Kernels & Adaptive Triangle Quadrature
//
#include "psp_direct_bem_priv.h"

int32_t psp_direct_bem_3d_prepare(PSPDirectBEMElement3D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params) {
    const bool use_beta = !c_is_zero(params->beta);
    const double k = c_abs(params->wavenumber);
    const double tol = fmax(params->quad_tol, 1e-12);
    const double mesh_scale = fmax(params->mesh_scale, 1e-6);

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

        double osc1 = (kD * kD) / 24.0;
        if (osc1 >= tol) {
            elements[j].r_safe_far = DBL_MAX;
        } else {
            double rem = fmax(tol - osc1, 0.25 * tol);
            double r_geom1 = 0.5 * D * sqrt(Cm / rem);
            elements[j].r_safe_far = fmax(r_geom1, 2.0 * D);
        }

        double rho_mid = pow(fmin(tol / Cm, 0.5), 1.0 / 6.0);
        double r_mid = 0.5 * D / fmax(rho_mid, 0.25);
        elements[j].r_safe_mid = fmin(fmax(r_mid, 0.85 * D), 1.6 * D);

        double r_gpu_geom;
        if (far_rule == 1) {
            r_gpu_geom = 0.5 * D * sqrt(Cm / fmax(tol, 1e-5));
        } else {
            double rho3 = pow(fmin(tol / Cm, 0.5), 1.0 / 3.0);
            r_gpu_geom = 0.5 * D / fmax(rho3, 0.20);
        }
        double r_fp32 = ((double)m * PSP_EPS_F32 * mesh_scale) / fmax(tol, 1e-4);
        r_fp32 = fmin(r_fp32, 0.20 * mesh_scale);

        double r_hybrid = fmax(fmax(r_gpu_geom, r_fp32), 1.05 * D);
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
        PSPDirectBEMComplex z2 = c_mul(z, z);
        PSPDirectBEMComplex poly = c_make(3.0 + 3.0 * z.im - z2.re, -3.0 * z.re - z2.im);
        PSPDirectBEMComplex c2 = c_scale(poly, geom);
        PSPDirectBEMComplex bracket = c_sub(c1, c2);
        PSPDirectBEMComplex hval = c_scale(c_mul(G, bracket), inv_r2);
        acc->H = c_add(acc->H, hval);
    }
}

__attribute__((visibility("hidden")))
void psp_bem_self_integrals_3d(PSPDirectBEMComplex k,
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
                    PSPDirectBEMComplex iz = c_make(-z.im, z.re);
                    PSPDirectBEMComplex kz = c_mul(k, z);
                    PSPDirectBEMComplex term = c_mul(kz, c_add(c_make(0.5, 0.0),
                                                               c_add(c_scale(iz, 1.0 / 6.0),
                                                                     c_scale(c_mul(iz, iz), 1.0 / 24.0))));
                    h_rad = c_add(c_make(-inv_R, 0.0), term);
                } else {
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

__attribute__((visibility("hidden")))
LayerQuad psp_bem_integrate_triangle_3d(const PSPDirectBEMParams *params,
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

    LayerQuad L = psp_bem_integrate_triangle_3d(params,
                                                target->centroid, target->normal,
                                                source,
                                                need_V, need_K, need_Kp, need_H);
    return combine_column_entry(&L, source->bc_kind, source->bc_alpha, params->beta, false);
}

/* ========================================================================= *
 *  3D Direct Public Entry Points & Hybrid CSR Near-Field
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
    psp_bem_self_integrals_3d(ctx->params->wavenumber, el, need_V, need_H, &L.V, &L.H);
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
        switch (ctx->trans) {
            case CblasNoTrans:
                for (intptr_t j = 0; j < n; ++j) {
                    PSPDirectBEMComplex a = entry_3d(ctx->elements, ctx->diag, i, j, ctx->params);
                    sum = c_fma(a, ctx->X[j], sum);
                }
                break;
            case CblasTrans:
                for (intptr_t j = 0; j < n; ++j) {
                    PSPDirectBEMComplex a = entry_3d(ctx->elements, ctx->diag, j, i, ctx->params);
                    sum = c_fma(a, ctx->X[j], sum);
                }
                break;
            default:
                for (intptr_t j = 0; j < n; ++j) {
                    PSPDirectBEMComplex a = c_conj(entry_3d(ctx->elements, ctx->diag, j, i, ctx->params));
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
                a = entry_3d(ctx->elements, ctx->diag, i, j, ctx->params);
                break;
            case CblasTrans:
                a = entry_3d(ctx->elements, ctx->diag, j, i, ctx->params);
                break;
            default:
                a = c_conj(entry_3d(ctx->elements, ctx->diag, j, i, ctx->params));
                break;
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
        sum = c_fma(ctx->diag[i], ctx->X[i], sum);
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
                psp_bem_self_integrals_3d(ctx->params->wavenumber, source, false, use_beta, &L.V, &L.H);
                PSPDirectBEMComplex coeff = c_make(0.5, 0.0);
                if (use_beta) coeff = c_fma(ctx->params->beta, L.H, coeff);
                sum = c_sub(sum, c_mul(coeff, source->bc_value));
            } else {
                L = psp_bem_integrate_triangle_3d(ctx->params,
                                                  target->centroid, target->normal,
                                                  source,
                                                  false, true, false, use_beta);
                PSPDirectBEMComplex coeff = L.K;
                if (use_beta) coeff = c_fma(ctx->params->beta, L.H, coeff);
                sum = c_sub(sum, c_mul(coeff, source->bc_value));
            }
        } else {
            if (i == j) {
                psp_bem_self_integrals_3d(ctx->params->wavenumber, source, true, false, &L.V, &L.H);
                PSPDirectBEMComplex coeff = L.V;
                if (use_beta) coeff = c_sub(coeff, c_scale(ctx->params->beta, 0.5));
                sum = c_fma(coeff, source->bc_value, sum);
            } else {
                L = psp_bem_integrate_triangle_3d(ctx->params,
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
        LayerQuad L = psp_bem_integrate_triangle_3d(ctx->params,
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
    const simd_double3 *directions;
    intptr_t nr;
    bool accumulate;
    PSPDirectBEMComplex *out;
    intptr_t ldOut;
    PSPDirectBEMComplex *grad_out;
    intptr_t ldGrad;
} Eval3DGradContext;

static void eval_3d_grad_worker(void *ctx_ptr, size_t idx) {
    Eval3DGradContext *ctx = (Eval3DGradContext *)ctx_ptr;
    intptr_t r = (intptr_t)idx;
    simd_double3 xr = ctx->receivers[r];
    simd_double3 dr = ctx->directions ? ctx->directions[r] : simd_make_double3(0.0, 0.0, 0.0);
    bool want_grad = (ctx->grad_out != NULL) && (ctx->directions != NULL) && (simd_length_squared(dr) > 1e-24);
    bool has_q = (ctx->q != NULL);

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < ctx->nrhs; ++c) {
            ctx->out[r + c * ctx->ldOut] = c_zero();
            if (ctx->grad_out) {
                ctx->grad_out[r + c * ctx->ldGrad] = c_zero();
            }
        }
    }

    for (intptr_t j = 0; j < ctx->count; ++j) {
        LayerQuad L = psp_bem_integrate_triangle_3d(ctx->params,
                                                    xr, dr,
                                                    &ctx->elements[j],
                                                    has_q, true,
                                                    want_grad && has_q, want_grad);
        PSPDirectBEMComplex negK = c_neg(L.K);
        PSPDirectBEMComplex negH = c_neg(L.H);
        for (intptr_t c = 0; c < ctx->nrhs; ++c) {
            PSPDirectBEMComplex pj = ctx->p[j + c * ctx->ldP];
            PSPDirectBEMComplex accP = ctx->out[r + c * ctx->ldOut];
            accP = c_fma(negK, pj, accP);
            if (has_q) {
                PSPDirectBEMComplex qj = ctx->q[j + c * ctx->ldQ];
                accP = c_fma(L.V, qj, accP);
                if (want_grad) {
                    PSPDirectBEMComplex accG = ctx->grad_out[r + c * ctx->ldGrad];
                    accG = c_fma(negH, pj, accG);
                    accG = c_fma(L.Kp, qj, accG);
                    ctx->grad_out[r + c * ctx->ldGrad] = accG;
                }
            } else if (want_grad) {
                PSPDirectBEMComplex accG = ctx->grad_out[r + c * ctx->ldGrad];
                accG = c_fma(negH, pj, accG);
                ctx->grad_out[r + c * ctx->ldGrad] = accG;
            }
            ctx->out[r + c * ctx->ldOut] = accP;
        }
    }
}

void psp_direct_bem_3d_evaluate_field_and_gradient(const PSPDirectBEMElement3D *elements,
                                                   intptr_t count,
                                                   const PSPDirectBEMParams *params,
                                                   const PSPDirectBEMComplex *p,
                                                   intptr_t ldP,
                                                   const PSPDirectBEMComplex * _Nullable q,
                                                   intptr_t ldQ,
                                                   intptr_t nrhs,
                                                   const simd_double3 *receivers,
                                                   const simd_double3 * _Nullable directions,
                                                   intptr_t nr,
                                                   bool accumulate,
                                                   PSPDirectBEMComplex *out,
                                                   intptr_t ldOut,
                                                   PSPDirectBEMComplex * _Nullable grad_out,
                                                   intptr_t ldGrad) {
    if (count <= 0 || nr <= 0 || nrhs <= 0) return;
    Eval3DGradContext ctx = {
        elements, count, params, p, ldP, q, ldQ, nrhs,
        receivers, directions, nr, accumulate, out, ldOut, grad_out, ldGrad
    };
    if (nr >= 16) {
        dispatch_apply_f((size_t)nr, DISPATCH_APPLY_AUTO, &ctx, eval_3d_grad_worker);
    } else {
        for (intptr_t r = 0; r < nr; ++r) eval_3d_grad_worker(&ctx, (size_t)r);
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

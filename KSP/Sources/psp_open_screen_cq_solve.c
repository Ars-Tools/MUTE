//
//  psp_open_screen_cq_solve.c
//  MUTE — Parallel CPU `zgesv_` Solver, Exact Matrix/Residual Evaluator,
//         Tolerance-Driven Radiation Quadrature, and Causal CQ-IFFT Synthesis
//
#include "psp_open_screen_cq_priv.h"
#include <dispatch/dispatch.h>
#include <unistd.h>

typedef struct {
    double _Complex *A_zone;
    double _Complex *rhs;
    double _Complex *epos_pz;
    double _Complex *eneg_pz;
    __LAPACK_int *ipiv;
    double *sin_pz;
    double *cos_pz;
} OSCQWorkerScratch;

static bool oscq_scratch_init(const PSPOpenScreenCQPlan *p, OSCQWorkerScratch *s) {
    memset(s, 0, sizeof(*s));
    int32_t const N = p->panel_count;
    int32_t const N_PAD = p->panel_pad;
    s->A_zone  = (double _Complex *)calloc((size_t)N * (size_t)N, sizeof(double _Complex));
    s->rhs     = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->epos_pz = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->eneg_pz = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->ipiv    = (__LAPACK_int *)calloc((size_t)N, sizeof(__LAPACK_int));
    s->sin_pz  = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    s->cos_pz  = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    return (s->A_zone && s->rhs && s->epos_pz && s->eneg_pz && s->ipiv && s->sin_pz && s->cos_pz);
}

static void oscq_scratch_free(OSCQWorkerScratch *s) {
    free(s->A_zone); free(s->rhs);
    free(s->epos_pz); free(s->eneg_pz);
    free(s->ipiv);
    free(s->sin_pz); free(s->cos_pz);
}

static void oscq_assemble_bin_zone(
    const PSPOpenScreenCQPlan *p,
    int32_t z,
    double k_real,
    double k_imag_neg,
    OSCQWorkerScratch *wk
) {
    int32_t const N = p->panel_count;
    int32_t const N_VEC4 = p->panel_vec4;
    int32_t const N_PAD  = p->panel_pad;
    int32_t const mask_words = p->mask_words;
    simd_double4 const kr_v = (simd_double4)k_real;

    size_t const z_pad = (size_t)z * (size_t)N_PAD;
    const simd_double4 *rpz_v = (const simd_double4 *)(p->R_pz + z_pad);
    for (int32_t b = 0; b < N_VEC4; ++b) {
        oscq_sincos_d4(kr_v * rpz_v[b], (simd_double4 *)wk->sin_pz + b, (simd_double4 *)wk->cos_pz + b);
    }
    double const dki = k_imag_neg - p->k_imag_neg;
    bool const has_dki = (fabs(dki) > 1.0e-15);
    for (int32_t e = 0; e < N; ++e) {
        double const edki = has_dki ? exp(dki * p->R_pz[z_pad + e]) : 1.0;
        wk->epos_pz[e] = (p->exp_pos_ki_pz[z_pad + e] * edki) * (wk->cos_pz[e] + I * wk->sin_pz[e]);
        wk->eneg_pz[e] = (p->exp_neg_ki_pz[z_pad + e] / edki) * (wk->cos_pz[e] - I * wk->sin_pz[e]);
    }

    for (int32_t col = 0; col < N; ++col) {
        double const gx_c = p->g_inc_x[z_pad + col];
        double const gy_c = p->g_inc_y[z_pad + col];
        double _Complex const eneg_col = wk->eneg_pz[col];

        wk->A_zone[(size_t)col * (size_t)N + (size_t)col] = oscq_eval_diag_patch_zone(
            p, col, k_real, k_imag_neg, gx_c, gy_c
        );

        const OSCQPatch3D *pc = &p->patches[col];
        uint32_t const col_word = (uint32_t)col >> 5u;
        uint32_t const col_bit  = 1u << ((uint32_t)col & 31u);
        for (int32_t row = 0; row < N; ++row) {
            if ((p->near_mask_u32[(size_t)row * (size_t)mask_words + col_word] & col_bit) != 0u) {
                continue;
            }
            double _Complex const a_raw = oscq_eval_smooth_pair_raw(
                &p->patches[row], pc, p->gl_nodes, p->gl_weights,
                p->neg_ln_tol, k_real, k_imag_neg, gx_c, gy_c
            );
            wk->A_zone[(size_t)col * (size_t)N + (size_t)row] = a_raw * (wk->epos_pz[row] * eneg_col);
        }

        wk->rhs[col] = oscq_eval_rhs_patch_zone(p, z, col, k_real, k_imag_neg);
    }

    int32_t const tot_near = p->total_near;
    for (int32_t idx = 0; idx < tot_near; ++idx) {
        const OSCQNearPairMeta *np = &p->near_pairs[idx];
        int32_t const row = np->row;
        int32_t const col = np->col;
        double _Complex const a_raw = oscq_eval_near_pair_raw(
            p, np, k_real, k_imag_neg,
            p->g_inc_x[z_pad + col], p->g_inc_y[z_pad + col]
        );
        wk->A_zone[(size_t)col * (size_t)N + (size_t)row] = a_raw * (wk->epos_pz[row] * wk->eneg_pz[col]);
    }
}

bool psp_open_screen_cq_evaluate_patch_system(
    const PSPOpenScreenPatch3D *patches,
    int32_t patch_count,
    simd_double3 source_pos,
    double air_density_kg_m3,
    DSPDoubleComplex wavenumber_kc,
    double quadrature_tolerance,
    DSPDoubleComplex *out_matrix_col_major,
    DSPDoubleComplex * _Nullable out_rhs
) {
    if (patch_count < 1 || !patches || !out_matrix_col_major) return false;
    double const k_real     = fmax(0.0, wavenumber_kc.real);
    double const k_imag_neg = fmax(0.0, -wavenumber_kc.imag);
    double const quad_tol   = (isfinite(quadrature_tolerance) && quadrature_tolerance > 0.0)
        ? oscq_clampd(quadrature_tolerance, 1.0e-12, 1.0e-1)
        : PSP_OPEN_SCREEN_CQ_DEFAULT_QUAD_TOL;

    PSPOpenScreenCQPlan *p = (PSPOpenScreenCQPlan *)calloc(1, sizeof(PSPOpenScreenCQPlan));
    if (!p) return false;

    int32_t const N = patch_count;
    int32_t const N_VEC4 = (N + 3) / 4;
    int32_t const N_PAD  = N_VEC4 * 4;
    p->rho0          = (isfinite(air_density_kg_m3) && air_density_kg_m3 > 0.0) ? air_density_kg_m3 : 1.204;
    p->k_imag_neg    = k_imag_neg;
    p->k_max_real    = k_real;
    p->quad_tol      = quad_tol;
    p->neg_ln_tol    = -log(quad_tol);
    p->panel_count   = N;
    p->panel_vec4    = N_VEC4;
    p->panel_pad     = N_PAD;
    p->mask_words    = (N + 31) / 32;
    p->source_count  = 1;

    p->sources        = (simd_double3 *)calloc(1, sizeof(simd_double3));
    p->patches        = (OSCQPatch3D *)calloc((size_t)N, sizeof(OSCQPatch3D));
    p->R_pz           = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    p->exp_pos_ki_pz  = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    p->exp_neg_ki_pz  = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    p->g_inc_x        = (double *)calloc((size_t)N_PAD, sizeof(double));
    p->g_inc_y        = (double *)calloc((size_t)N_PAD, sizeof(double));

    if (!p->sources || !p->patches || !p->R_pz || !p->exp_pos_ki_pz || !p->exp_neg_ki_pz ||
        !p->g_inc_x || !p->g_inc_y || !oscq_populate_gl_cache(p->gl_nodes, p->gl_weights)) {
        psp_open_screen_cq_plan_destroy(p);
        return false;
    }
    p->sources[0] = source_pos;

    for (int32_t e = 0; e < N; ++e) {
        if (!oscq_init_patch(&patches[e], &p->patches[e])) {
            psp_open_screen_cq_plan_destroy(p);
            return false;
        }
        const OSCQPatch3D *pan = &p->patches[e];
        simd_double3 const d = pan->pos - source_pos;
        double const r_c = fmax(1.0e-6, simd_length(d));
        double const e_pos = exp(k_imag_neg * r_c);
        p->R_pz[e]          = r_c;
        p->exp_pos_ki_pz[e] = e_pos;
        p->exp_neg_ki_pz[e] = 1.0 / e_pos;
        p->g_inc_x[e]       = simd_dot(d, pan->tx) / r_c;
        p->g_inc_y[e]       = simd_dot(d, pan->ty) / r_c;
    }

    if (!oscq_build_diag_pools(p) || !oscq_build_rhs_and_near_pools(p)) {
        psp_open_screen_cq_plan_destroy(p);
        return false;
    }

    OSCQWorkerScratch wk;
    if (!oscq_scratch_init(p, &wk)) {
        oscq_scratch_free(&wk);
        psp_open_screen_cq_plan_destroy(p);
        return false;
    }

    oscq_assemble_bin_zone(p, 0, k_real, k_imag_neg, &wk);

    memcpy(out_matrix_col_major, wk.A_zone, (size_t)N * (size_t)N * sizeof(DSPDoubleComplex));
    if (out_rhs) {
        memcpy(out_rhs, wk.rhs, (size_t)N * sizeof(DSPDoubleComplex));
    }

    oscq_scratch_free(&wk);
    psp_open_screen_cq_plan_destroy(p);
    return true;
}

bool psp_open_screen_cq_plan_solve_bin_cpu(
    const PSPOpenScreenCQPlan *p,
    int32_t active_index,
    DSPDoubleComplex *out_mu_tilde
) {
    if (!p || !out_mu_tilde || active_index < 0 || active_index >= p->active_bin_count) return false;
    int32_t const N = p->panel_count;
    int32_t const Z = p->source_count;
    if (N == 0) return true;

    OSCQWorkerScratch wk;
    if (!oscq_scratch_init(p, &wk)) {
        oscq_scratch_free(&wk);
        return false;
    }

    double const k_real = p->active_k_real[active_index];
    double const k_imag_bin = p->active_k_imag_neg ? p->active_k_imag_neg[active_index] : p->k_imag_neg;

    bool ok = true;
    __LAPACK_int n_lp = (__LAPACK_int)N;
    __LAPACK_int nrhs = 1;
    for (int32_t z = 0; z < Z; ++z) {
        oscq_assemble_bin_zone(p, z, k_real, k_imag_bin, &wk);
        __LAPACK_int info = 0;
        zgesv_(&n_lp, &nrhs,
               (__LAPACK_double_complex *)wk.A_zone, &n_lp, wk.ipiv,
               (__LAPACK_double_complex *)wk.rhs, &n_lp, &info);
        if (info != 0) {
            memset(out_mu_tilde + (size_t)z * (size_t)N, 0, (size_t)N * sizeof(DSPDoubleComplex));
            ok = false;
        } else {
            memcpy(out_mu_tilde + (size_t)z * (size_t)N, wk.rhs, (size_t)N * sizeof(DSPDoubleComplex));
        }
    }
    oscq_scratch_free(&wk);
    return ok;
}

double psp_open_screen_cq_plan_verify_bin_residual(
    const PSPOpenScreenCQPlan *p,
    int32_t active_index,
    const DSPDoubleComplex *mu_tilde
) {
    if (!p || !mu_tilde || active_index < 0 || active_index >= p->active_bin_count) return INFINITY;
    int32_t const N = p->panel_count;
    int32_t const Z = p->source_count;
    if (N == 0) return 0.0;

    OSCQWorkerScratch wk;
    if (!oscq_scratch_init(p, &wk)) {
        oscq_scratch_free(&wk);
        return INFINITY;
    }

    double const k_real = p->active_k_real[active_index];
    double const k_imag_bin = p->active_k_imag_neg ? p->active_k_imag_neg[active_index] : p->k_imag_neg;

    double max_rel = 0.0;
    double _Complex const one = 1.0, neg_one = -1.0;
    for (int32_t z = 0; z < Z; ++z) {
        oscq_assemble_bin_zone(p, z, k_real, k_imag_bin, &wk);
        double const b_norm = cblas_dznrm2(N, wk.rhs, 1);
        if (b_norm <= 1.0e-30) continue;
        const double _Complex *x_z = (const double _Complex *)(mu_tilde + (size_t)z * (size_t)N);
        cblas_zgemv(CblasColMajor, CblasNoTrans, N, N, &neg_one, wk.A_zone, N, x_z, 1, &one, wk.rhs, 1);
        double const r_norm = cblas_dznrm2(N, wk.rhs, 1);
        double const rel = r_norm / b_norm;
        if (!isfinite(rel)) { max_rel = INFINITY; break; }
        if (rel > max_rel) max_rel = rel;
    }
    oscq_scratch_free(&wk);
    return max_rel;
}

void oscq_gmres_space_free(OSCQAssembledGMRESSpace *sp) {
    free(sp->A); free(sp->x); free(sp->r); free(sp->w);
    free(sp->V); free(sp->Z_basis); free(sp->H); free(sp->dh);
    free(sp->g); free(sp->sn); free(sp->cs); free(sp->ipiv);
    memset(sp, 0, sizeof(*sp));
}

bool oscq_gmres_space_init(OSCQAssembledGMRESSpace *sp, int32_t N, int32_t m) {
    memset(sp, 0, sizeof(*sp));
    sp->A       = (double _Complex *)oscq_aligned_calloc32((size_t)N * (size_t)N, sizeof(double _Complex));
    sp->x       = (double _Complex *)oscq_aligned_calloc32((size_t)N, sizeof(double _Complex));
    sp->r       = (double _Complex *)oscq_aligned_calloc32((size_t)N, sizeof(double _Complex));
    sp->w       = (double _Complex *)oscq_aligned_calloc32((size_t)N, sizeof(double _Complex));
    sp->V       = (double _Complex *)oscq_aligned_calloc32((size_t)N * (size_t)(m + 1), sizeof(double _Complex));
    sp->Z_basis = (double _Complex *)oscq_aligned_calloc32((size_t)N * (size_t)m, sizeof(double _Complex));
    sp->H       = (double _Complex *)oscq_aligned_calloc32((size_t)(m + 1) * (size_t)m, sizeof(double _Complex));
    sp->dh      = (double _Complex *)oscq_aligned_calloc32((size_t)(m + 1), sizeof(double _Complex));
    sp->g       = (double _Complex *)oscq_aligned_calloc32((size_t)(m + 1), sizeof(double _Complex));
    sp->sn      = (double _Complex *)oscq_aligned_calloc32((size_t)m, sizeof(double _Complex));
    sp->cs      = (double *)oscq_aligned_calloc32((size_t)m, sizeof(double));
    sp->ipiv    = (__LAPACK_int *)calloc((size_t)N, sizeof(__LAPACK_int));
    return (sp->A && sp->x && sp->r && sp->w && sp->V && sp->Z_basis &&
            sp->H && sp->dh && sp->g && sp->sn && sp->cs && sp->ipiv);
}

static bool oscq_solve_dense_gmres_or_lu(
    OSCQAssembledGMRESSpace *sp,
    int32_t N,
    int32_t m,
    int32_t max_iter,
    double rtol,
    const DSPDoubleComplex *inv_d,
    const DSPDoubleComplex *b_in
) {
    const double _Complex one     = 1.0;
    const double _Complex neg_one = -1.0;
    const double _Complex zero    = 0.0;
    int32_t const ldH = m + 1;

    memset(sp->x, 0, (size_t)N * sizeof(double _Complex));
    memcpy(sp->r, b_in, (size_t)N * sizeof(double _Complex));

    double const b_norm = cblas_dznrm2(N, sp->r, 1);
    if (!(b_norm > 0.0)) return true;
    if (!isfinite(b_norm)) return false;

    double const tol = rtol * b_norm;
    double r_norm = b_norm;
    int32_t total_iter = 0;
    bool converged = false;

    while (total_iter < max_iter) {
        double const inv_rn = 1.0 / r_norm;
        for (int32_t row = 0; row < N; ++row) {
            sp->V[row] = sp->r[row] * inv_rn;
        }
        memset(sp->g, 0, (size_t)(m + 1) * sizeof(double _Complex));
        sp->g[0] = r_norm;

        int32_t depth = 0;
        for (int32_t j = 0; j < m && total_iter < max_iter; ++j) {
            total_iter++;
            depth = j + 1;

            const double _Complex *vj = sp->V + (size_t)j * (size_t)N;
            double _Complex *zj = sp->Z_basis + (size_t)j * (size_t)N;
            for (int32_t row = 0; row < N; ++row) {
                double _Complex const id = inv_d[row].real + I * inv_d[row].imag;
                zj[row] = id * vj[row];
            }

            cblas_zgemv(CblasColMajor, CblasNoTrans, N, N, &one, sp->A, N, zj, 1, &zero, sp->w, 1);

            double _Complex *h_col = sp->H + (size_t)j * (size_t)ldH;
            cblas_zgemv(CblasColMajor, CblasConjTrans, N, j + 1, &one, sp->V, N, sp->w, 1, &zero, h_col, 1);
            cblas_zgemv(CblasColMajor, CblasNoTrans,   N, j + 1, &neg_one, sp->V, N, h_col, 1, &one, sp->w, 1);

            // DGKS 2nd pass re-orthogonalization
            cblas_zgemv(CblasColMajor, CblasConjTrans, N, j + 1, &one, sp->V, N, sp->w, 1, &zero, sp->dh, 1);
            cblas_zgemv(CblasColMajor, CblasNoTrans,   N, j + 1, &neg_one, sp->V, N, sp->dh, 1, &one, sp->w, 1);
            for (int32_t k = 0; k <= j; ++k) {
                h_col[k] += sp->dh[k];
            }

            double const h_next = cblas_dznrm2(N, sp->w, 1);
            h_col[j + 1] = h_next;
            if (h_next > 1.0e-300) {
                double const inv_hn = 1.0 / h_next;
                double _Complex *vj1 = sp->V + (size_t)(j + 1) * (size_t)N;
                for (int32_t row = 0; row < N; ++row) {
                    vj1[row] = sp->w[row] * inv_hn;
                }
            } else {
                memset(sp->V + (size_t)(j + 1) * (size_t)N, 0, (size_t)N * sizeof(double _Complex));
            }

            for (int32_t i = 0; i < j; ++i) {
                double _Complex const hi  = h_col[i];
                double _Complex const hi1 = h_col[i + 1];
                h_col[i]     = sp->cs[i] * hi + conj(sp->sn[i]) * hi1;
                h_col[i + 1] = -sp->sn[i] * hi + sp->cs[i] * hi1;
            }

            double _Complex const a_val = h_col[j];
            double const abs_a = cabs(a_val);
            double const abs_b = h_next;
            double const r_hyp = hypot(abs_a, abs_b);
            if (r_hyp <= 1.0e-300) {
                sp->cs[j] = 1.0;
                sp->sn[j] = 0.0;
            } else if (abs_a == 0.0) {
                sp->cs[j]    = 0.0;
                sp->sn[j]    = 1.0;
                h_col[j]     = abs_b;
                h_col[j + 1] = 0.0;
            } else {
                double _Complex const sign_a = a_val / abs_a;
                sp->cs[j]    = abs_a / r_hyp;
                sp->sn[j]    = conj(sign_a) * (abs_b / r_hyp);
                h_col[j]     = sign_a * r_hyp;
                h_col[j + 1] = 0.0;
            }

            sp->g[j + 1] = -sp->sn[j] * sp->g[j];
            sp->g[j]     =  sp->cs[j] * sp->g[j];

            if (cabs(sp->g[j + 1]) <= tol) {
                break;
            }
        }

        if (depth > 0) {
            cblas_ztrsv(CblasColMajor, CblasUpper, CblasNoTrans, CblasNonUnit, depth, sp->H, ldH, sp->g, 1);
            cblas_zgemv(CblasColMajor, CblasNoTrans, N, depth, &one, sp->Z_basis, N, sp->g, 1, &one, sp->x, 1);
        }

        memcpy(sp->r, b_in, (size_t)N * sizeof(double _Complex));
        cblas_zgemv(CblasColMajor, CblasNoTrans, N, N, &neg_one, sp->A, N, sp->x, 1, &one, sp->r, 1);
        r_norm = cblas_dznrm2(N, sp->r, 1);
        if (isfinite(r_norm) && r_norm <= tol * 1.25) {
            converged = true;
            break;
        }
        if (!isfinite(r_norm)) break;
    }

    if (!converged) {
        memcpy(sp->x, b_in, (size_t)N * sizeof(double _Complex));
        __LAPACK_int n_lp = (__LAPACK_int)N;
        __LAPACK_int nrhs = 1;
        __LAPACK_int info = 0;
        zgesv_(&n_lp, &nrhs,
               (__LAPACK_double_complex *)sp->A, &n_lp, sp->ipiv,
               (__LAPACK_double_complex *)sp->x, &n_lp, &info);
        if (info != 0) return false;
    }
    return true;
}

bool psp_open_screen_cq_solve_assembled_batch(
    const PSPOpenScreenCQPlan *p,
    const PSPOpenScreenCQBatchWorkspace * _Nullable ws,
    int32_t batch_bin_count,
    const float * _Nullable gpu_far_col_major_f32,
    const DSPDoubleComplex *diag_batch,
    const DSPDoubleComplex *inv_diag_batch,
    const DSPDoubleComplex *hat_rhs_batch,
    const DSPDoubleComplex *epos_batch,
    int32_t gmres_restart,
    int32_t gmres_max_iter,
    double gmres_rtol,
    DSPDoubleComplex *out_all_mu_chunk
) {
    if (!p || batch_bin_count <= 0 || !out_all_mu_chunk) return false;
    int32_t const N = p->panel_count;
    int32_t const Z = p->source_count;
    if (N <= 0 || Z <= 0) return true;

    int32_t const sys_cnt = batch_bin_count * Z;
    int32_t const tot_near = p->total_near;
    bool const has_near = (ws != NULL && ws->near_hat_values != NULL && tot_near > 0 && p->near_pairs != NULL);
    int32_t const m_val = (gmres_restart < 1) ? N : ((gmres_restart < N) ? gmres_restart : N);
    int32_t const max_it = (gmres_max_iter < 1) ? (2 * N) : gmres_max_iter;
    double const rtol = (isfinite(gmres_rtol) && gmres_rtol > 0.0) ? gmres_rtol : 1.0e-6;
    size_t const mat_elems = (size_t)N * (size_t)N;
    vDSP_Length const scalar_mat_len = (vDSP_Length)(2u * mat_elems);

    int32_t const max_w = (ws != NULL && ws->worker_count > 0)
        ? ws->worker_count
        : oscq_active_worker_count((int32_t)OSCQ_MAX_WORKERS);
    int32_t const workers = (sys_cnt < max_w) ? sys_cnt : max_w;
    int32_t const chunk_sz = (sys_cnt + workers - 1) / workers;
    __block volatile int32_t any_failed = 0;

    dispatch_apply((size_t)workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w_idx) {
        int32_t const s_beg = (int32_t)w_idx * chunk_sz;
        int32_t const s_end = (s_beg + chunk_sz < sys_cnt) ? (s_beg + chunk_sz) : sys_cnt;
        if (s_beg >= s_end) return;

        enum BLAS_THREADING const prev_blas = BLASGetThreading();
        (void)BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);

        bool const reuse_ws = (ws != NULL && (int32_t)w_idx < ws->worker_count && ws->max_gmres_m >= m_val && ws->gmres_workers[w_idx].A != NULL);
        OSCQAssembledGMRESSpace sp;
        if (reuse_ws) {
            sp = ws->gmres_workers[w_idx];
        } else if (!oscq_gmres_space_init(&sp, N, m_val)) {
            oscq_gmres_space_free(&sp);
            (void)BLASSetThreading(prev_blas);
            any_failed = 1;
            return;
        }

        double _Complex *A_buf = sp.A;
        double _Complex *x_buf = sp.x;

        for (int32_t sys = s_beg; sys < s_end; ++sys) {
            if (gpu_far_col_major_f32 != NULL) {
                const float *src_f32 = gpu_far_col_major_f32 + (size_t)sys * (2u * mat_elems);
                vDSP_vspdp(src_f32, 1, (double *)A_buf, 1, scalar_mat_len);
            } else {
                memset(A_buf, 0, mat_elems * sizeof(double _Complex));
            }

            size_t const vec_base = (size_t)sys * (size_t)N;
            const DSPDoubleComplex *d_s   = diag_batch + vec_base;
            const DSPDoubleComplex *inv_s = inv_diag_batch + vec_base;
            const DSPDoubleComplex *rhs_s = hat_rhs_batch + vec_base;
            const DSPDoubleComplex *ep_s  = epos_batch + vec_base;

            for (int32_t col = 0; col < N; ++col) {
                A_buf[(size_t)col * (size_t)N + (size_t)col] = d_s[col].real + I * d_s[col].imag;
            }
            if (has_near) {
                const DSPDoubleComplex *a_near = ws->near_hat_values + (size_t)sys * (size_t)tot_near;
                for (int32_t idx = 0; idx < tot_near; ++idx) {
                    const OSCQNearPairMeta *np = &p->near_pairs[idx];
                    A_buf[(size_t)np->col * (size_t)N + (size_t)np->row] = a_near[idx].real + I * a_near[idx].imag;
                }
            }

            if (!oscq_solve_dense_gmres_or_lu(&sp, N, m_val, max_it, rtol, inv_s, rhs_s)) {
                any_failed = 1;
                break;
            }

            DSPDoubleComplex *dst_mu = out_all_mu_chunk + vec_base;
            const double *x_re_im = (const double *)x_buf;
            for (int32_t col = 0; col < N; ++col) {
                double const epr = ep_s[col].real,      epi = ep_s[col].imag;
                double const xr  = x_re_im[2 * col],    xi  = x_re_im[2 * col + 1];
                double const mr  = fma(epr, xr, -epi * xi);
                double const mi  = fma(epr, xi,  epi * xr);
                if (!isfinite(mr) || !isfinite(mi)) {
                    any_failed = 1;
                    break;
                }
                dst_mu[col] = (DSPDoubleComplex){mr, mi};
            }
            if (any_failed) break;
        }

        if (!reuse_ws) {
            oscq_gmres_space_free(&sp);
        }
        (void)BLASSetThreading(prev_blas);
    });

    return (any_failed == 0);
}

bool psp_open_screen_cq_synthesize_from_densities(
    const PSPOpenScreenCQPlan *p,
    const DSPDoubleComplex * _Nullable all_mu_tilde,
    double *out_h_direct,
    double *out_h_reflect
) {
    if (!p || !out_h_direct || !out_h_reflect) return false;
    int32_t const N = p->panel_count;
    if (N > 0 && !all_mu_tilde) return false;

    int32_t const Z = p->source_count;
    int32_t const M = p->receiver_count;
    int32_t const N_FFT = p->fir_len;
    int32_t const N_BINS = p->n_bins;
    int32_t const act_cnt = p->active_bin_count;
    double const fs = p->fs;
    double const c0 = p->c0;
    double const sigma_lap = p->sigma_lap;
    double const k_imag_neg = p->k_imag_neg;
    double const t_pre_offset = p->advance_sec;

    FFTSetupD const fft_setup = vDSP_create_fftsetupD(p->fft_log2n, kFFTRadix2);
    size_t const spec_elems = (size_t)Z * (size_t)M * (size_t)N_BINS;
    double _Complex *H_dir  = (double _Complex *)calloc(spec_elems, sizeof(double _Complex));
    double _Complex *H_refl = (double _Complex *)calloc(spec_elems, sizeof(double _Complex));
    double *fir_work     = (double *)malloc((size_t)N_FFT * sizeof(double));
    double *split_buf    = (double *)malloc((size_t)N_FFT * sizeof(double));
    double *unweight_buf = (double *)malloc((size_t)N_FFT * sizeof(double));

    if (!fft_setup || !H_dir || !H_refl || !fir_work || !split_buf || !unweight_buf) {
        if (fft_setup) vDSP_destroy_fftsetupD(fft_setup);
        free(H_dir); free(H_refl); free(fir_work); free(split_buf); free(unweight_buf);
        return false;
    }

    if (act_cnt > 0) {
        dispatch_apply((size_t)act_cnt, DISPATCH_APPLY_AUTO, ^(size_t a_idx_u) {
            int32_t const a_idx = (int32_t)a_idx_u;
            int32_t const bin = p->active_bins[a_idx];
            double const k_real = p->active_k_real[a_idx];
            double const k_imag_bin = p->active_k_imag_neg ? p->active_k_imag_neg[a_idx] : k_imag_neg;
            double const dki = k_imag_bin - k_imag_neg;
            bool const has_dki = (fabs(dki) > 1.0e-15);
            simd_double4 const dki_v = (simd_double4)dki;
            simd_double4 const neg_dki_v = (simd_double4)(-dki);
            DSPDoubleComplex const aa_c = p->active_aa_win[a_idx];
            double _Complex const aa_win = aa_c.real + I * aa_c.imag;
            double const omega = k_real * c0;
            double const sigma_bin = k_imag_bin * c0;
            double _Complex const s_lap = sigma_bin + I * omega;
            double _Complex const k_c = k_real - I * k_imag_bin;
            double _Complex const baffle_tf = (p->baffle_cutoff_rad_s > 0.0)
                ? (s_lap / (s_lap + p->baffle_cutoff_rad_s))
                : 1.0;
            double _Complex const enc_tf = (p->enclosure_closed_w > 1.0e-5)
                ? ((1.0 - p->enclosure_closed_w) +
                   p->enclosure_closed_w * (p->enclosure_lp_scale * p->enclosure_cutoff_rad_s / (s_lap + p->enclosure_cutoff_rad_s)))
                : 1.0;
            double _Complex const phase_advance = aa_win * baffle_tf * enc_tf * cexp(s_lap * t_pre_offset);

            simd_double4 const kr_v  = (simd_double4)k_real;
            simd_double4 const nkr_v = (simd_double4)(-k_real);

            for (int32_t z = 0; z < Z; ++z) {
                size_t const z_pad = (size_t)z * (size_t)p->panel_pad;
                const double _Complex *mu_z = (N > 0)
                    ? (const double _Complex *)(all_mu_tilde + ((size_t)a_idx * (size_t)Z + (size_t)z) * (size_t)N)
                    : NULL;

                for (int32_t ch = 0; ch < M; ++ch) {
                    size_t const zm_idx = (size_t)z * (size_t)M + (size_t)ch;
                    double _Complex p_scat_dir = 0.0;
                    double _Complex p_scat_refl = 0.0;

                    if (N > 0 && mu_z != NULL && p->rad_slices != NULL) {
                        const OSCQRadSlice *sl_base = p->rad_slices + zm_idx * (size_t)N;
                        for (int32_t e = 0; e < N; ++e) {
                            double _Complex const mu_tilde = mu_z[e];
                            const OSCQRadSlice *sl = &sl_base[e];
                            int32_t const off = sl->offset;
                            int32_t const v4  = sl->vec4_count;

                            const simd_double4 *rt_v = p->rad_r_tot_v       + off;
                            const simd_double4 *rm_v = p->rad_r_mic_v       + off;
                            const simd_double4 *re_v = p->rad_rm_re_v       + off;
                            const simd_double4 *gx_v = p->rad_gx_sub_v      + off;
                            const simd_double4 *gy_v = p->rad_gy_sub_v      + off;
                            const simd_double4 *bd_v = p->rad_base_damped_v + off;

                            simd_double4 acc_re = 0.0, acc_im = 0.0;
                            for (int32_t b = 0; b < v4; ++b) {
                                simd_double4 const sinc_2d = oscq_sinc2_d4(kr_v * gx_v[b], kr_v * gy_v[b]);
                                simd_double4 const bd_b = has_dki
                                    ? (bd_v[b] * oscq_exp_d4(neg_dki_v * rt_v[b]))
                                    : bd_v[b];
                                simd_double4 const sc = sinc_2d * bd_b;
                                simd_double4 sin_v, cos_v;
                                oscq_sincos_d4(nkr_v * rt_v[b], &sin_v, &cos_v);
                                simd_double4 const ikrm_re = has_dki ? fma(dki_v, rm_v[b], re_v[b]) : re_v[b];
                                simd_double4 const ikrm_im = kr_v * rm_v[b];
                                acc_re = fma(sc, fma(ikrm_re, cos_v, -ikrm_im * sin_v), acc_re);
                                acc_im = fma(sc, fma(ikrm_re, sin_v,  ikrm_im * cos_v), acc_im);
                            }
                            double _Complex const panel_int = simd_reduce_add(acc_re) + I * simd_reduce_add(acc_im);
                            double _Complex const p_pan = mu_tilde * panel_int;
                            double const w_in = sl->inner_weight;
                            p_scat_dir  += (1.0 - w_in) * p_pan;
                            p_scat_refl += w_in * p_pan;
                        }
                    }

                    double const R_dir = p->R_dir_zm[zm_idx];
                    double const detour = p->dR_rim[zm_idx];
                    double const free_dki = has_dki ? exp(-dki * R_dir) : 1.0;
                    double s_dir, c_dir;
                    sincos(-k_real * R_dir, &s_dir, &c_dir);
                    double _Complex rim_diff = 1.0;
                    if (detour > 1.0e-5) {
                        double s_rim, c_rim;
                        sincos(-k_real * detour, &s_rim, &c_rim);
                        double const rim_dki = has_dki ? exp(-dki * detour) : 1.0;
                        rim_diff = ((p->rim_damp_zm[zm_idx] * rim_dki) * (c_rim + I * s_rim))
                                 / csqrt(1.0 + (2.0 / M_PI) * I * k_c * detour);
                    }
                    double _Complex const p_free_raw = ((p->p_free_amp_zm[zm_idx] * free_dki) * (c_dir + I * s_dir)) * rim_diff;
                    double const g_dir = (p->rx_dir_gain_zm != NULL) ? p->rx_dir_gain_zm[zm_idx] : 1.0;
                    double _Complex const p_free = (p->rx_dir_gain_zm != NULL) ? (g_dir * p_free_raw) : p_free_raw;
                    double _Complex p_dir_tot = p_free + p_scat_dir;

                    if (p->shadow_zm != NULL && p->shadow_zm[zm_idx].omega_cross > 0.0) {
                        const OSCQDirectShadowZM *sh = &p->shadow_zm[zm_idx];
                        double const wx = sh->omega_cross;
                        double const wx2 = wx * wx;
                        double _Complex const s2 = s_lap * s_lap;
                        double _Complex const b2 = s2 + (1.4142135623730950488 * wx) * s_lap + wx2;
                        double _Complex const inv_b4 = 1.0 / (b2 * b2);
                        double _Complex const w_lp = (wx2 * wx2) * inv_b4;
                        double _Complex const w_hp = (s2 * s2) * inv_b4;
                        double _Complex const t_mass = (sh->omega_mass > 0.0)
                            ? (sh->omega_mass / (s_lap + sh->omega_mass))
                            : 0.0;
                        double _Complex d_edge = 0.0;
                        if (sh->spread_ratio > 0.0) {
                            double s_edg = 0.0, c_edg = 1.0;
                            if (sh->detour_m > 0.0) {
                                sincos(-k_real * sh->detour_m, &s_edg, &c_edg);
                            }
                            double const edg_dki = (has_dki && sh->detour_m > 0.0) ? exp(-dki * sh->detour_m) : 1.0;
                            double _Complex const pi_s_dr = M_PI * I * k_c * sh->detour_m;
                            double _Complex const denom_erfc = csqrt(pi_s_dr) + csqrt(pi_s_dr + 4.0);
                            d_edge = ((sh->detour_damp * edg_dki * sh->spread_ratio) * (c_edg + I * s_edg)) / denom_erfc;
                        }
                        double _Complex const p_occ = (p->rx_dir_gain_zm != NULL)
                            ? (p_free_raw * (g_dir * t_mass + sh->rim_rx_gain * d_edge))
                            : (p_free * (t_mass + d_edge));
                        double _Complex const p_asymp = (1.0 - sh->shadow_blend) * p_free + sh->shadow_blend * p_occ;
                        p_dir_tot = w_lp * p_dir_tot + w_hp * p_asymp;
                    }

                    size_t const out_idx = zm_idx * (size_t)N_BINS + (size_t)bin;
                    H_dir[out_idx]  = p_dir_tot * phase_advance;
                    H_refl[out_idx] = p_scat_refl * phase_advance;
                }
            }
        });
    }

    for (int32_t z = 0; z < Z; ++z) {
        for (int32_t ch = 0; ch < M; ++ch) {
            size_t const base = ((size_t)z * (size_t)M + (size_t)ch) * (size_t)N_BINS;
            H_dir[base + 0]  = creal(H_dir[base + 0]);
            H_refl[base + 0] = creal(H_refl[base + 0]);
            H_dir[base + (size_t)(N_BINS - 1)]  = 0.0;
            H_refl[base + (size_t)(N_BINS - 1)] = 0.0;
        }
    }

    // Exact Lubich CQ radius recovery: divide out `rho^n` via `unweight_buf[n] = rho^{-n} / N_FFT`
    double const inv_nfft = 1.0 / (double)N_FFT;
    double const neg_ln_rho = (p->cq_rho > 0.0 && p->cq_rho < 1.0) ? (-log(p->cq_rho)) : (sigma_lap / fs);
    int const n_fft_i = (int)N_FFT;
    vDSP_vrampD(&(double const){0.0}, &neg_ln_rho, unweight_buf, 1, (vDSP_Length)N_FFT);
    vvexp(unweight_buf, unweight_buf, &n_fft_i);
    vDSP_vsmulD(unweight_buf, 1, &inv_nfft, unweight_buf, 1, (vDSP_Length)N_FFT);

    vDSP_Length const half_n = (vDSP_Length)(N_FFT / 2);
    DSPDoubleSplitComplex split = {split_buf, split_buf + half_n};
    int32_t const end_taper_len = (N_FFT >= 64) ? 16 : 4;
    int32_t const end_taper_start = N_FFT - end_taper_len;

    for (int32_t z = 0; z < Z; ++z) {
        for (int32_t ch = 0; ch < M; ++ch) {
            size_t const zm_idx = (size_t)z * (size_t)M + (size_t)ch;
            double const r_first = simd_distance(p->sources[z], p->receivers[ch]) + p->dR_rim[zm_idx];
            double const n_arrival = ((r_first / c0) - t_pre_offset) * fs;
            int32_t const n_guard_end = (int32_t)floor(fmax(0.0, n_arrival - 2.0));

            const double _Complex *specs[2] = {
                H_dir  + zm_idx * (size_t)N_BINS,
                H_refl + zm_idx * (size_t)N_BINS
            };
            double *outs[2] = {
                out_h_direct  + zm_idx * (size_t)N_FFT,
                out_h_reflect + zm_idx * (size_t)N_FFT
            };

            for (int kind = 0; kind < 2; ++kind) {
                const double _Complex *hs = specs[kind];
                split.realp[0] = creal(hs[0]);
                split.imagp[0] = creal(hs[N_BINS - 1]);
                DSPDoubleSplitComplex tail_split = {split.realp + 1, split.imagp + 1};
                vDSP_ctozD((const DSPDoubleComplex *)(hs + 1), 2, &tail_split, 1, half_n - 1);

                vDSP_fft_zripD(fft_setup, &split, 1, p->fft_log2n, kFFTDirection_Inverse);
                vDSP_ztocD(&split, 1, (DSPDoubleComplex *)fir_work, 2, half_n);
                vDSP_vmulD(fir_work, 1, unweight_buf, 1, fir_work, 1, (vDSP_Length)N_FFT);

                if (n_guard_end > 0) {
                    int32_t const fade_start = (n_guard_end > 2) ? (n_guard_end - 2) : 0;
                    if (fade_start > 0) {
                        vDSP_vclrD(fir_work, 1, (vDSP_Length)(fade_start < N_FFT ? fade_start : N_FFT));
                    }
                    int32_t const fade_len = n_guard_end - fade_start;
                    for (int32_t k = 0; k < fade_len && (fade_start + k) < N_FFT; ++k) {
                        fir_work[fade_start + k] *= 0.5 * (1.0 - cospi((double)k / (double)fade_len));
                    }
                }

                for (int32_t k = 0; k < end_taper_len; ++k) {
                    double const u = (double)(k + 1) / (double)end_taper_len;
                    fir_work[end_taper_start + k] *= 0.5 * (1.0 + cospi(u));
                }

                double peak_abs = 0.0;
                vDSP_maxmgvD(fir_work, 1, &peak_abs, (vDSP_Length)N_FFT);
                double const eps_floor = 1.0e-15 * fmax(1.0, peak_abs);
                for (int32_t n = 0; n < N_FFT; ++n) {
                    if (fabs(fir_work[n]) < eps_floor) fir_work[n] = 0.0;
                }
                memcpy(outs[kind], fir_work, (size_t)N_FFT * sizeof(double));
            }
        }
    }

    vDSP_destroy_fftsetupD(fft_setup);
    free(H_dir); free(H_refl); free(fir_work); free(split_buf); free(unweight_buf);
    return true;
}

bool psp_open_screen_cq_plan_solve_all_cpu(
    const PSPOpenScreenCQPlan *plan,
    DSPDoubleComplex *out_all_mu_tilde
) {
    if (!plan || !out_all_mu_tilde) return false;
    int32_t const N = plan->panel_count;
    int32_t const Z = plan->source_count;
    int32_t const act_cnt = plan->active_bin_count;
    if (N <= 0 || act_cnt <= 0) return true;

    size_t const mu_elems = (size_t)act_cnt * (size_t)Z * (size_t)N;
    memset(out_all_mu_tilde, 0, mu_elems * sizeof(DSPDoubleComplex));

    size_t const workers = (size_t)oscq_active_worker_count(act_cnt);
    OSCQWorkerScratch *scratches = (OSCQWorkerScratch *)calloc(workers, sizeof(OSCQWorkerScratch));
    bool scratch_ok = (scratches != NULL);
    for (size_t w = 0; w < workers && scratch_ok; ++w) {
        scratch_ok = oscq_scratch_init(plan, &scratches[w]);
    }
    if (!scratch_ok) {
        if (scratches) {
            for (size_t w = 0; w < workers; ++w) oscq_scratch_free(&scratches[w]);
            free(scratches);
        }
        return false;
    }

    dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t worker) {
        enum BLAS_THREADING const prev_blas = BLASGetThreading();
        (void)BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        OSCQWorkerScratch *wk = &scratches[worker];
        __LAPACK_int n_lp = (__LAPACK_int)N;
        __LAPACK_int nrhs = 1;
        for (int32_t a_idx = (int32_t)worker; a_idx < act_cnt; a_idx += (int32_t)workers) {
            double const k_real = plan->active_k_real[a_idx];
            double const k_imag_bin = plan->active_k_imag_neg ? plan->active_k_imag_neg[a_idx] : plan->k_imag_neg;
            for (int32_t z = 0; z < Z; ++z) {
                oscq_assemble_bin_zone(plan, z, k_real, k_imag_bin, wk);
                __LAPACK_int info = 0;
                zgesv_(&n_lp, &nrhs,
                       (__LAPACK_double_complex *)wk->A_zone, &n_lp, wk->ipiv,
                       (__LAPACK_double_complex *)wk->rhs, &n_lp, &info);
                if (info == 0) {
                    DSPDoubleComplex *dst = out_all_mu_tilde + ((size_t)a_idx * (size_t)Z + (size_t)z) * (size_t)N;
                    memcpy(dst, wk->rhs, (size_t)N * sizeof(DSPDoubleComplex));
                }
            }
        }
        (void)BLASSetThreading(prev_blas);
    });

    for (size_t w = 0; w < workers; ++w) oscq_scratch_free(&scratches[w]);
    free(scratches);
    return true;
}

bool psp_open_screen_cq_patch_solve(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m,
    double *out_h_direct,
    double *out_h_reflect,
    double * _Nullable out_advance_seconds
) {
    PSPOpenScreenCQPlan *plan = psp_open_screen_cq_patch_plan_create(
        config, patches, patch_count, quadrature_tolerance,
        sources, source_count, receivers, receiver_count, rim_detour_m
    );
    if (!plan) return false;
    if (out_advance_seconds) *out_advance_seconds = plan->advance_sec;

    int32_t const N = plan->panel_count;
    int32_t const Z = plan->source_count;
    int32_t const act_cnt = plan->active_bin_count;

    DSPDoubleComplex *all_mu = NULL;
    if (N > 0 && act_cnt > 0) {
        size_t const mu_elems = (size_t)act_cnt * (size_t)Z * (size_t)N;
        all_mu = (DSPDoubleComplex *)calloc(mu_elems, sizeof(DSPDoubleComplex));
        if (!all_mu || !psp_open_screen_cq_plan_solve_all_cpu(plan, all_mu)) {
            free(all_mu);
            psp_open_screen_cq_plan_destroy(plan);
            return false;
        }
    }

    bool const ok = psp_open_screen_cq_synthesize_from_densities(plan, all_mu, out_h_direct, out_h_reflect);
    free(all_mu);
    psp_open_screen_cq_plan_destroy(plan);
    return ok;
}

bool psp_open_screen_cq_solve(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m,
    double *out_h_direct,
    double *out_h_reflect,
    double * _Nullable out_advance_seconds
) {
    PSPOpenScreenCQPlan *plan = psp_open_screen_cq_plan_create(
        config, panels, panel_count, sources, source_count, receivers, receiver_count, rim_detour_m
    );
    if (!plan) return false;
    if (out_advance_seconds) *out_advance_seconds = plan->advance_sec;

    int32_t const N = plan->panel_count;
    int32_t const Z = plan->source_count;
    int32_t const act_cnt = plan->active_bin_count;

    DSPDoubleComplex *all_mu = NULL;
    if (N > 0 && act_cnt > 0) {
        size_t const mu_elems = (size_t)act_cnt * (size_t)Z * (size_t)N;
        all_mu = (DSPDoubleComplex *)calloc(mu_elems, sizeof(DSPDoubleComplex));
        if (!all_mu || !psp_open_screen_cq_plan_solve_all_cpu(plan, all_mu)) {
            free(all_mu);
            psp_open_screen_cq_plan_destroy(plan);
            return false;
        }
    }

    bool const ok = psp_open_screen_cq_synthesize_from_densities(plan, all_mu, out_h_direct, out_h_reflect);
    free(all_mu);
    psp_open_screen_cq_plan_destroy(plan);
    return ok;
}

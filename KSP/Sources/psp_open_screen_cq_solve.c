//
//  psp_open_screen_cq_solve.c
//  MUTE — Parallel CPU `zgesv_` Solver, Residual Verifier, Johnston `sinh` Radiation,
//         and Causal CQ-IFFT Synthesis for Phase-Extracted 3D Panel CQ-BEM
//
#include "psp_open_screen_cq_priv.h"
#include <dispatch/dispatch.h>
#include <unistd.h>

static void oscq_assemble_bin_base(
    const PSPOpenScreenCQPlan *p,
    double k_real,
    simd_double4 *diag_w_re,
    simd_double4 *diag_w_im,
    double _Complex *diag_exp_a,
    double _Complex *A_base,
    simd_double4 *near_k_re,
    simd_double4 *near_k_im,
    double *a_re_s,
    double *a_im_s
) {
    int32_t const N = p->panel_count;
    int32_t const N_VEC4 = p->panel_vec4;
    double const k_imag_neg = p->k_imag_neg;
    simd_double4 const kr_v  = (simd_double4)k_real;
    simd_double4 const nkr_v = (simd_double4)(-k_real);
    simd_double4 const ki_v  = (simd_double4)k_imag_neg;
    simd_double4 const kc2_re_v = (simd_double4)(k_real * k_real - k_imag_neg * k_imag_neg);
    simd_double4 const kc2_im_v = (simd_double4)(-2.0 * k_real * k_imag_neg);

    for (int32_t col = 0; col < N; ++col) {
        double const a_eq = p->panels[col].a_eq;
        double sa_a, ca_a;
        sincos(-k_real * a_eq, &sa_a, &ca_a);
        diag_exp_a[col] = p->diag_exp_neg_kia[col] * (ca_a + I * sa_a);

        const simd_double4 *dr_v = (const simd_double4 *)(p->diag_r + (size_t)col * OSCQ_DIAG_GL_ORDER);
        const simd_double4 *dw_v = p->diag_w_damp_v + (size_t)col * OSCQ_DIAG_VEC4;
        for (int b = 0; b < OSCQ_DIAG_VEC4; ++b) {
            simd_double4 sv, cv;
            oscq_sincos_d4(nkr_v * dr_v[b], &sv, &cv);
            diag_w_re[(size_t)col * OSCQ_DIAG_VEC4 + b] = dw_v[b] * cv;
            diag_w_im[(size_t)col * OSCQ_DIAG_VEC4 + b] = dw_v[b] * sv;
        }

        size_t const v_off = (size_t)col * (size_t)N_VEC4;
        for (int b = 0; b < N_VEC4; ++b) {
            simd_double4 const R_v = p->base_R_v[v_off + b];
            simd_double4 const R2_v = R_v * R_v;
            simd_double4 const ikr_re = 1.0 + ki_v * R_v;
            simd_double4 const ikr_im = kr_v * R_v;
            simd_double4 const c0_v = p->base_c0_v[v_off + b];
            simd_double4 const rn_r2 = p->base_rn_v[v_off + b] * R2_v;
            simd_double4 const ten_re = c0_v * ikr_re + rn_r2 * kc2_re_v;
            simd_double4 const ten_im = c0_v * ikr_im + rn_r2 * kc2_im_v;

            simd_double4 sv, cv;
            oscq_sincos_d4(nkr_v * R_v, &sv, &cv);
            simd_double4 const ws = p->base_w_stat_v[v_off + b];
            ((simd_double4 *)a_re_s)[b] = ws * (ten_re * cv - ten_im * sv);
            ((simd_double4 *)a_im_s)[b] = ws * (ten_re * sv + ten_im * cv);
        }
        for (int32_t row = 0; row < N; ++row) {
            A_base[(size_t)col * (size_t)N + (size_t)row] = (row == col) ? 0.0 : (a_re_s[row] + I * a_im_s[row]);
        }
    }

    for (int32_t idx = 0; idx < p->total_near; ++idx) {
        const OSCQNearPairSIMD *np = &p->near_pairs[idx];
        for (int b = 0; b < OSCQ_SUB_VEC4; ++b) {
            simd_double4 const r_v = np->r_v[b];
            simd_double4 const r2_v = r_v * r_v;
            simd_double4 const ikr_re = 1.0 + ki_v * r_v;
            simd_double4 const ikr_im = kr_v * r_v;
            simd_double4 const c0_v = np->c0_v[b];
            simd_double4 const rn_r2 = np->rn_v[b] * r2_v;
            simd_double4 const ten_re = c0_v * ikr_re + rn_r2 * kc2_re_v;
            simd_double4 const ten_im = c0_v * ikr_im + rn_r2 * kc2_im_v;

            simd_double4 sv, cv;
            oscq_sincos_d4(nkr_v * r_v, &sv, &cv);
            simd_double4 const ws = np->w_static_v[b];
            near_k_re[(size_t)idx * OSCQ_SUB_VEC4 + b] = ws * (ten_re * cv - ten_im * sv);
            near_k_im[(size_t)idx * OSCQ_SUB_VEC4 + b] = ws * (ten_re * sv + ten_im * cv);
        }
    }
}

static void oscq_assemble_bin_zone(
    const PSPOpenScreenCQPlan *p,
    int32_t z,
    double k_real,
    const simd_double4 *diag_w_re,
    const simd_double4 *diag_w_im,
    const double _Complex *diag_exp_a,
    const double _Complex *A_base,
    const simd_double4 *near_k_re,
    const simd_double4 *near_k_im,
    double *sin_pz,
    double *cos_pz,
    double *ws_far,
    double _Complex *epos_pz,
    double _Complex *eneg_pz,
    double _Complex *A_zone,
    double _Complex *rhs
) {
    int32_t const N = p->panel_count;
    int32_t const N_VEC4 = p->panel_vec4;
    int32_t const N_PAD  = p->panel_pad;
    double const k_imag_neg = p->k_imag_neg;
    double _Complex const k_c = k_real - I * k_imag_neg;
    simd_double4 const kr_v  = (simd_double4)k_real;
    simd_double4 const nkr_v = (simd_double4)(-k_real);
    double const rho_4pi = p->rho0 * (1.0 / (4.0 * M_PI));

    size_t const z_pad = (size_t)z * (size_t)N_PAD;
    const simd_double4 *rpz_v = (const simd_double4 *)(p->R_pz + z_pad);
    for (int b = 0; b < N_VEC4; ++b) {
        oscq_sincos_d4(kr_v * rpz_v[b], (simd_double4 *)sin_pz + b, (simd_double4 *)cos_pz + b);
    }
    for (int32_t e = 0; e < N; ++e) {
        epos_pz[e] = p->exp_pos_ki_pz[z_pad + e] * (cos_pz[e] + I * sin_pz[e]);
        eneg_pz[e] = p->exp_neg_ki_pz[z_pad + e] * (cos_pz[e] - I * sin_pz[e]);
    }

    for (int32_t col = 0; col < N; ++col) {
        const OSCQPanel3D *pan_c = &p->panels[col];
        double const r_col = p->R_pz[z_pad + col];
        double const gx_c  = p->g_inc_x[z_pad + col];
        double const gy_c  = p->g_inc_y[z_pad + col];
        double _Complex const eneg_col = eneg_pz[col];

        A_zone[(size_t)col * (size_t)N + (size_t)col] =
            oscq_exact_oblique_disk_diag(
                k_c, k_real, p->sin_inc[z_pad + col], pan_c->a_eq,
                diag_exp_a[col], p->diag_r + (size_t)col * OSCQ_DIAG_GL_ORDER,
                diag_w_re + (size_t)col * OSCQ_DIAG_VEC4,
                diag_w_im + (size_t)col * OSCQ_DIAG_VEC4
            ) - pan_c->compliance;

        int32_t const fcnt = p->far_count[col];
        if (fcnt > 0) {
            int32_t const fvec = (fcnt + 3) >> 2;
            simd_double4 const hax_gxc_v = (simd_double4)(0.5 * pan_c->ax * gx_c);
            simd_double4 const hay_gyc_v = (simd_double4)(0.5 * pan_c->ay * gy_c);
            size_t const v_off = (size_t)col * (size_t)N_VEC4;
            for (int32_t b = 0; b < fvec; ++b) {
                simd_double4 const sx = kr_v * (hax_gxc_v + p->far_hax_gxr_v[v_off + b]);
                simd_double4 const sy = kr_v * (hay_gyc_v + p->far_hay_gyr_v[v_off + b]);
                ((simd_double4 *)ws_far)[b] = oscq_sinc2_d4(sx, sy);
            }
            const int32_t *far_row_col = p->far_rows + (size_t)col * (size_t)N_PAD;
            for (int32_t fi = 0; fi < fcnt; ++fi) {
                int32_t const row = far_row_col[fi];
                A_zone[(size_t)col * (size_t)N + (size_t)row] =
                    A_base[(size_t)col * (size_t)N + (size_t)row] * (epos_pz[row] * eneg_col) * ws_far[fi];
            }
        }

        int32_t const ncnt = p->near_count[col];
        if (ncnt > 0) {
            simd_double4 const gxc_v = (simd_double4)gx_c;
            simd_double4 const gyc_v = (simd_double4)gy_c;
            simd_double4 const hax_sub_gxc_v = (simd_double4)((0.5 * pan_c->ax / (double)OSCQ_SUB_NX) * gx_c);
            simd_double4 const hay_sub_gyc_v = (simd_double4)((0.5 * pan_c->ay / (double)OSCQ_SUB_NY) * gy_c);
            simd_double4 inc_sin_v[OSCQ_SUB_VEC4];
            simd_double4 inc_cos_v[OSCQ_SUB_VEC4];
            const simd_double4 *sub_u = p->col_sub_u_v + (size_t)col * OSCQ_SUB_VEC4;
            const simd_double4 *sub_v = p->col_sub_v_v + (size_t)col * OSCQ_SUB_VEC4;
            for (int b = 0; b < OSCQ_SUB_VEC4; ++b) {
                oscq_sincos_d4(nkr_v * (sub_u[b] * gxc_v + sub_v[b] * gyc_v), &inc_sin_v[b], &inc_cos_v[b]);
            }

            int32_t const nstart = p->near_start[col];
            for (int32_t ni = 0; ni < ncnt; ++ni) {
                int32_t const np_idx = nstart + ni;
                const OSCQNearPairSIMD *np = &p->near_pairs[np_idx];
                simd_double4 sum_re = 0.0, sum_im = 0.0;
                for (int b = 0; b < OSCQ_SUB_VEC4; ++b) {
                    simd_double4 const sx = kr_v * (hax_sub_gxc_v + np->hax_gxr_v[b]);
                    simd_double4 const sy = kr_v * (hay_sub_gyc_v + np->hay_gyr_v[b]);
                    simd_double4 const ws = oscq_sinc2_d4(sx, sy);
                    simd_double4 const kre = near_k_re[(size_t)np_idx * OSCQ_SUB_VEC4 + b];
                    simd_double4 const kim = near_k_im[(size_t)np_idx * OSCQ_SUB_VEC4 + b];
                    sum_re = fma(ws, fma(kre, inc_cos_v[b], -kim * inc_sin_v[b]), sum_re);
                    sum_im = fma(ws, fma(kre, inc_sin_v[b],  kim * inc_cos_v[b]), sum_im);
                }
                double _Complex const sub_sum = simd_reduce_add(sum_re) + I * simd_reduce_add(sum_im);
                int32_t const row = np->row;
                A_zone[(size_t)col * (size_t)N + (size_t)row] = sub_sum * (epos_pz[row] * eneg_col);
            }
        }

        rhs[col] = rho_4pi * (p->rn_pz[z_pad + col] / (r_col * r_col * r_col)) * (1.0 + I * k_c * r_col);
    }
}

typedef struct {
    simd_double4 *diag_w_re;
    simd_double4 *diag_w_im;
    double _Complex *diag_exp_a;
    double _Complex *A_base;
    double _Complex *A_zone;
    double _Complex *rhs;
    double _Complex *epos_pz;
    double _Complex *eneg_pz;
    __LAPACK_int *ipiv;
    simd_double4 *near_k_re;
    simd_double4 *near_k_im;
    double *a_re_s;
    double *a_im_s;
    double *sin_pz;
    double *cos_pz;
    double *ws_far;
} OSCQWorkerScratch;

static bool oscq_scratch_init(OSCQWorkerScratch *s, int32_t N, int32_t N_PAD, int32_t total_near) {
    memset(s, 0, sizeof(*s));
    size_t const n_near = (size_t)(total_near > 0 ? total_near : 1) * OSCQ_SUB_VEC4;
    s->diag_w_re  = (simd_double4 *)oscq_aligned_calloc32((size_t)N * OSCQ_DIAG_VEC4, sizeof(simd_double4));
    s->diag_w_im  = (simd_double4 *)oscq_aligned_calloc32((size_t)N * OSCQ_DIAG_VEC4, sizeof(simd_double4));
    s->diag_exp_a = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->A_base     = (double _Complex *)calloc((size_t)N * (size_t)N, sizeof(double _Complex));
    s->A_zone     = (double _Complex *)calloc((size_t)N * (size_t)N, sizeof(double _Complex));
    s->rhs        = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->epos_pz    = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->eneg_pz    = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->ipiv       = (__LAPACK_int *)calloc((size_t)N, sizeof(__LAPACK_int));
    s->near_k_re  = (simd_double4 *)oscq_aligned_calloc32(n_near, sizeof(simd_double4));
    s->near_k_im  = (simd_double4 *)oscq_aligned_calloc32(n_near, sizeof(simd_double4));
    s->a_re_s     = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    s->a_im_s     = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    s->sin_pz     = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    s->cos_pz     = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    s->ws_far     = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    return (s->diag_w_re && s->diag_w_im && s->diag_exp_a && s->A_base && s->A_zone &&
            s->rhs && s->epos_pz && s->eneg_pz && s->ipiv && s->near_k_re && s->near_k_im &&
            s->a_re_s && s->a_im_s && s->sin_pz && s->cos_pz && s->ws_far);
}

static void oscq_scratch_free(OSCQWorkerScratch *s) {
    free(s->diag_w_re); free(s->diag_w_im); free(s->diag_exp_a);
    free(s->A_base); free(s->A_zone); free(s->rhs);
    free(s->epos_pz); free(s->eneg_pz); free(s->ipiv);
    free(s->near_k_re); free(s->near_k_im);
    free(s->a_re_s); free(s->a_im_s); free(s->sin_pz); free(s->cos_pz); free(s->ws_far);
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
    if (!oscq_scratch_init(&wk, N, p->panel_pad, p->total_near)) {
        oscq_scratch_free(&wk);
        return false;
    }

    double const k_real = p->active_k_real[active_index];
    oscq_assemble_bin_base(p, k_real, wk.diag_w_re, wk.diag_w_im, wk.diag_exp_a,
                           wk.A_base, wk.near_k_re, wk.near_k_im, wk.a_re_s, wk.a_im_s);

    bool ok = true;
    __LAPACK_int n_lp = (__LAPACK_int)N;
    __LAPACK_int nrhs = 1;
    for (int32_t z = 0; z < Z; ++z) {
        oscq_assemble_bin_zone(p, z, k_real, wk.diag_w_re, wk.diag_w_im, wk.diag_exp_a,
                               wk.A_base, wk.near_k_re, wk.near_k_im,
                               wk.sin_pz, wk.cos_pz, wk.ws_far,
                               wk.epos_pz, wk.eneg_pz, wk.A_zone, wk.rhs);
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
    if (!oscq_scratch_init(&wk, N, p->panel_pad, p->total_near)) {
        oscq_scratch_free(&wk);
        return INFINITY;
    }

    double const k_real = p->active_k_real[active_index];
    oscq_assemble_bin_base(p, k_real, wk.diag_w_re, wk.diag_w_im, wk.diag_exp_a,
                           wk.A_base, wk.near_k_re, wk.near_k_im, wk.a_re_s, wk.a_im_s);

    double max_rel = 0.0;
    double _Complex const one = 1.0, neg_one = -1.0;
    for (int32_t z = 0; z < Z; ++z) {
        oscq_assemble_bin_zone(p, z, k_real, wk.diag_w_re, wk.diag_w_im, wk.diag_exp_a,
                               wk.A_base, wk.near_k_re, wk.near_k_im,
                               wk.sin_pz, wk.cos_pz, wk.ws_far,
                               wk.epos_pz, wk.eneg_pz, wk.A_zone, wk.rhs);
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
        long const ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        long const usable = ncpu - 2L;
        size_t const workers = (size_t)(usable < 1L ? 1L : (usable > OSCQ_MAX_WORKERS ? OSCQ_MAX_WORKERS : usable));

        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t worker) {
            for (int32_t a_idx = (int32_t)worker; a_idx < act_cnt; a_idx += (int32_t)workers) {
                int32_t const bin = p->active_bins[a_idx];
                double const k_real = p->active_k_real[a_idx];
                double const aa_win = p->active_aa_win[a_idx];
                double const omega = k_real * c0;
                double _Complex const s_lap = sigma_lap + I * omega;
                double _Complex const k_c = k_real - I * k_imag_neg;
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
                    const double _Complex *mu_z = (N > 0)
                        ? (const double _Complex *)(all_mu_tilde + ((size_t)a_idx * (size_t)Z + (size_t)z) * (size_t)N)
                        : NULL;

                    for (int32_t ch = 0; ch < M; ++ch) {
                        size_t const zm_idx = (size_t)z * (size_t)M + (size_t)ch;
                        double _Complex p_scat_dir = 0.0;
                        double _Complex p_scat_refl = 0.0;

                        if (N > 0 && mu_z != NULL) {
                            const OSCQRadQuad *rq_base = p->rad_quad + zm_idx * (size_t)N;
                            for (int32_t e = 0; e < N; ++e) {
                                double _Complex const mu_tilde = mu_z[e];
                                const OSCQRadQuad *rq = &rq_base[e];
                                simd_double4 acc_re = 0.0, acc_im = 0.0;
                                for (int b = 0; b < OSCQ_GL2D_VEC4; ++b) {
                                    simd_double4 const sinc_2d = oscq_sinc2_d4(kr_v * rq->gx_sub_v[b], kr_v * rq->gy_sub_v[b]);
                                    simd_double4 const sc = sinc_2d * rq->base_damped_v[b];
                                    simd_double4 sin_v, cos_v;
                                    oscq_sincos_d4(nkr_v * rq->r_tot_v[b], &sin_v, &cos_v);
                                    simd_double4 const ikrm_re = rq->rm_re_v[b];
                                    simd_double4 const ikrm_im = kr_v * rq->r_mic_v[b];
                                    acc_re = fma(sc, fma(ikrm_re, cos_v, -ikrm_im * sin_v), acc_re);
                                    acc_im = fma(sc, fma(ikrm_re, sin_v,  ikrm_im * cos_v), acc_im);
                                }
                                double _Complex const panel_int = simd_reduce_add(acc_re) + I * simd_reduce_add(acc_im);
                                double _Complex const p_pan = mu_tilde * panel_int;
                                double const w_in = rq->inner_weight;
                                p_scat_dir  += (1.0 - w_in) * p_pan;
                                p_scat_refl += w_in * p_pan;
                            }
                        }

                        double const R_dir = p->R_dir_zm[zm_idx];
                        double const detour = p->dR_rim[zm_idx];
                        double s_dir, c_dir;
                        sincos(-k_real * R_dir, &s_dir, &c_dir);
                        double _Complex rim_diff = 1.0;
                        if (detour > 1.0e-5) {
                            double s_rim, c_rim;
                            sincos(-k_real * detour, &s_rim, &c_rim);
                            rim_diff = (p->rim_damp_zm[zm_idx] * (c_rim + I * s_rim))
                                     / csqrt(1.0 + (2.0 / M_PI) * I * k_c * detour);
                        }
                        double _Complex const p_free = (p->p_free_amp_zm[zm_idx] * (c_dir + I * s_dir)) * rim_diff;

                        size_t const out_idx = zm_idx * (size_t)N_BINS + (size_t)bin;
                        H_dir[out_idx]  = (p_free + p_scat_dir) * phase_advance;
                        H_refl[out_idx] = p_scat_refl * phase_advance;
                    }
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

    double const inv_nfft = 1.0 / (double)N_FFT;
    double const step_s = sigma_lap / fs;
    int const n_fft_i = (int)N_FFT;
    vDSP_vrampD(&(double const){0.0}, &step_s, unweight_buf, 1, (vDSP_Length)N_FFT);
    vvexp(unweight_buf, unweight_buf, &n_fft_i);
    vDSP_vsmulD(unweight_buf, 1, &inv_nfft, unweight_buf, 1, (vDSP_Length)N_FFT);

    vDSP_Length const half_n = (vDSP_Length)(N_FFT / 2);
    DSPDoubleSplitComplex split = {split_buf, split_buf + half_n};

    for (int32_t z = 0; z < Z; ++z) {
        for (int32_t ch = 0; ch < M; ++ch) {
            size_t const zm_idx = (size_t)z * (size_t)M + (size_t)ch;
            double const r_first = simd_distance(p->sources[z], p->receivers[ch]) + p->dR_rim[zm_idx];
            double const n_arrival = ((r_first / c0) - t_pre_offset) * fs;
            int32_t const n_guard_end = (int32_t)floor(fmax(0.0, n_arrival - 6.0));

            double const n_last_scat = ((p->max_r_lid[zm_idx] / c0) - t_pre_offset) * fs;
            int32_t tail_start = (int32_t)ceil(n_last_scat + 0.0045 * fs);
            int32_t tail_end   = tail_start + (int32_t)ceil(0.0030 * fs);
            if (tail_end > N_FFT) tail_end = N_FFT;
            if (tail_start > tail_end - 8) tail_start = (tail_end > 8) ? (tail_end - 8) : 0;
            if (tail_start < n_guard_end + 8 && n_guard_end + 8 <= N_FFT) tail_start = n_guard_end + 8;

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
                    int32_t const fade_start = (n_guard_end > 3) ? (n_guard_end - 3) : 0;
                    if (fade_start > 0) {
                        vDSP_vclrD(fir_work, 1, (vDSP_Length)(fade_start < N_FFT ? fade_start : N_FFT));
                    }
                    int32_t const fade_len = n_guard_end - fade_start;
                    for (int32_t k = 0; k < fade_len && (fade_start + k) < N_FFT; ++k) {
                        fir_work[fade_start + k] *= 0.5 * (1.0 - cospi((double)k / (double)fade_len));
                    }
                }

                if (tail_start < N_FFT) {
                    int32_t const fade_out_len = (tail_end - tail_start > 1) ? (tail_end - tail_start) : 1;
                    for (int32_t n = tail_start; n < tail_end && n < N_FFT; ++n) {
                        double const u = (double)(n - tail_start) / (double)fade_out_len;
                        fir_work[n] *= 0.5 * (1.0 + cospi(u));
                    }
                    if (tail_end < N_FFT) {
                        vDSP_vclrD(fir_work + tail_end, 1, (vDSP_Length)(N_FFT - tail_end));
                    }
                }

                double peak_abs = 0.0;
                vDSP_maxmgvD(fir_work, 1, &peak_abs, (vDSP_Length)N_FFT);
                double const eps_floor = fmax(1.0e-15, peak_abs * 1.0e-8);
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
        if (!all_mu) {
            psp_open_screen_cq_plan_destroy(plan);
            return false;
        }

        long const ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        long const usable = ncpu - 2L;
        size_t const workers = (size_t)(usable < 1L ? 1L : (usable > OSCQ_MAX_WORKERS ? OSCQ_MAX_WORKERS : usable));
        OSCQWorkerScratch *scratches = (OSCQWorkerScratch *)calloc(workers, sizeof(OSCQWorkerScratch));
        bool scratch_ok = (scratches != NULL);
        for (size_t w = 0; w < workers && scratch_ok; ++w) {
            scratch_ok = oscq_scratch_init(&scratches[w], N, plan->panel_pad, plan->total_near);
        }
        if (!scratch_ok) {
            if (scratches) {
                for (size_t w = 0; w < workers; ++w) oscq_scratch_free(&scratches[w]);
                free(scratches);
            }
            free(all_mu);
            psp_open_screen_cq_plan_destroy(plan);
            return false;
        }

        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t worker) {
            OSCQWorkerScratch *wk = &scratches[worker];
            __LAPACK_int n_lp = (__LAPACK_int)N;
            __LAPACK_int nrhs = 1;
            for (int32_t a_idx = (int32_t)worker; a_idx < act_cnt; a_idx += (int32_t)workers) {
                double const k_real = plan->active_k_real[a_idx];
                oscq_assemble_bin_base(plan, k_real, wk->diag_w_re, wk->diag_w_im, wk->diag_exp_a,
                                       wk->A_base, wk->near_k_re, wk->near_k_im, wk->a_re_s, wk->a_im_s);
                for (int32_t z = 0; z < Z; ++z) {
                    oscq_assemble_bin_zone(plan, z, k_real, wk->diag_w_re, wk->diag_w_im, wk->diag_exp_a,
                                           wk->A_base, wk->near_k_re, wk->near_k_im,
                                           wk->sin_pz, wk->cos_pz, wk->ws_far,
                                           wk->epos_pz, wk->eneg_pz, wk->A_zone, wk->rhs);
                    __LAPACK_int info = 0;
                    zgesv_(&n_lp, &nrhs,
                           (__LAPACK_double_complex *)wk->A_zone, &n_lp, wk->ipiv,
                           (__LAPACK_double_complex *)wk->rhs, &n_lp, &info);
                    if (info == 0) {
                        DSPDoubleComplex *dst = all_mu + ((size_t)a_idx * (size_t)Z + (size_t)z) * (size_t)N;
                        memcpy(dst, wk->rhs, (size_t)N * sizeof(DSPDoubleComplex));
                    }
                }
            }
        });

        for (size_t w = 0; w < workers; ++w) oscq_scratch_free(&scratches[w]);
        free(scratches);
    }

    bool const ok = psp_open_screen_cq_synthesize_from_densities(plan, all_mu, out_h_direct, out_h_reflect);
    free(all_mu);
    psp_open_screen_cq_plan_destroy(plan);
    return ok;
}

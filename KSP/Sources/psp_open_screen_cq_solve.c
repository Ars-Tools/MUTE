//
//  psp_open_screen_cq_solve.c
//  MUTE — Parallel CPU `zgesv_` Solver, Exact Matrix/Residual Evaluator,
//         Tolerance-Driven Radiation Quadrature, and Causal CQ-IFFT Synthesis
//
#include "psp_open_screen_cq_priv.h"
#include <dispatch/dispatch.h>
#include <unistd.h>

typedef struct {
    int32_t max_diag_v4;
    simd_double4 *f1_re_all;
    simd_double4 *f1_im_all;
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
    int32_t max_dv4 = 1;
    for (int32_t col = 0; col < N; ++col) {
        if (p->diag_vec4 && p->diag_vec4[col] > max_dv4) max_dv4 = p->diag_vec4[col];
    }
    s->max_diag_v4 = max_dv4;
    s->f1_re_all = (simd_double4 *)oscq_aligned_calloc32((size_t)N * (size_t)max_dv4, sizeof(simd_double4));
    s->f1_im_all = (simd_double4 *)oscq_aligned_calloc32((size_t)N * (size_t)max_dv4, sizeof(simd_double4));
    s->A_zone    = (double _Complex *)calloc((size_t)N * (size_t)N, sizeof(double _Complex));
    s->rhs       = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->epos_pz   = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->eneg_pz   = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
    s->ipiv      = (__LAPACK_int *)calloc((size_t)N, sizeof(__LAPACK_int));
    s->sin_pz    = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    s->cos_pz    = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    return (s->f1_re_all && s->f1_im_all && s->A_zone && s->rhs &&
            s->epos_pz && s->eneg_pz && s->ipiv && s->sin_pz && s->cos_pz);
}

static void oscq_scratch_free(OSCQWorkerScratch *s) {
    free(s->f1_re_all); free(s->f1_im_all);
    free(s->A_zone); free(s->rhs);
    free(s->epos_pz); free(s->eneg_pz);
    free(s->ipiv);
    free(s->sin_pz); free(s->cos_pz);
}

static void oscq_prepare_bin_shared(
    const PSPOpenScreenCQPlan *p,
    double k_real,
    OSCQWorkerScratch *wk
) {
    int32_t const N = p->panel_count;
    int32_t const stride = wk->max_diag_v4;
    for (int32_t col = 0; col < N; ++col) {
        oscq_prepare_diag_bin_radial(
            p, col, k_real,
            wk->f1_re_all + (size_t)col * (size_t)stride,
            wk->f1_im_all + (size_t)col * (size_t)stride
        );
    }
}

static void oscq_assemble_bin_zone(
    const PSPOpenScreenCQPlan *p,
    int32_t z,
    double k_real,
    OSCQWorkerScratch *wk
) {
    int32_t const N = p->panel_count;
    int32_t const N_VEC4 = p->panel_vec4;
    int32_t const N_PAD  = p->panel_pad;
    int32_t const mask_words = p->mask_words;
    int32_t const d_stride = wk->max_diag_v4;
    double const k_imag_neg = p->k_imag_neg;
    simd_double4 const kr_v = (simd_double4)k_real;

    size_t const z_pad = (size_t)z * (size_t)N_PAD;
    const simd_double4 *rpz_v = (const simd_double4 *)(p->R_pz + z_pad);
    for (int32_t b = 0; b < N_VEC4; ++b) {
        oscq_sincos_d4(kr_v * rpz_v[b], (simd_double4 *)wk->sin_pz + b, (simd_double4 *)wk->cos_pz + b);
    }
    for (int32_t e = 0; e < N; ++e) {
        wk->epos_pz[e] = p->exp_pos_ki_pz[z_pad + e] * (wk->cos_pz[e] + I * wk->sin_pz[e]);
        wk->eneg_pz[e] = p->exp_neg_ki_pz[z_pad + e] * (wk->cos_pz[e] - I * wk->sin_pz[e]);
    }

    for (int32_t col = 0; col < N; ++col) {
        double const gx_c = p->g_inc_x[z_pad + col];
        double const gy_c = p->g_inc_y[z_pad + col];
        double _Complex const eneg_col = wk->eneg_pz[col];

        wk->A_zone[(size_t)col * (size_t)N + (size_t)col] = oscq_eval_diag_patch_zone(
            p, col, k_real, gx_c, gy_c,
            wk->f1_re_all + (size_t)col * (size_t)d_stride,
            wk->f1_im_all + (size_t)col * (size_t)d_stride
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

    oscq_prepare_bin_shared(p, k_real, &wk);
    oscq_assemble_bin_zone(p, 0, k_real, &wk);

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
    oscq_prepare_bin_shared(p, k_real, &wk);

    bool ok = true;
    __LAPACK_int n_lp = (__LAPACK_int)N;
    __LAPACK_int nrhs = 1;
    for (int32_t z = 0; z < Z; ++z) {
        oscq_assemble_bin_zone(p, z, k_real, &wk);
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
    oscq_prepare_bin_shared(p, k_real, &wk);

    double max_rel = 0.0;
    double _Complex const one = 1.0, neg_one = -1.0;
    for (int32_t z = 0; z < Z; ++z) {
        oscq_assemble_bin_zone(p, z, k_real, &wk);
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
        dispatch_apply((size_t)act_cnt, DISPATCH_APPLY_AUTO, ^(size_t a_idx_u) {
            int32_t const a_idx = (int32_t)a_idx_u;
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
                                simd_double4 const sc = sinc_2d * bd_v[b];
                                simd_double4 sin_v, cos_v;
                                oscq_sincos_d4(nkr_v * rt_v[b], &sin_v, &cos_v);
                                simd_double4 const ikrm_re = re_v[b];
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

    long const ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    long const usable = ncpu - 2L;
    size_t const workers = (size_t)(usable < 1L ? 1L : (usable > OSCQ_MAX_WORKERS ? OSCQ_MAX_WORKERS : usable));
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
        OSCQWorkerScratch *wk = &scratches[worker];
        __LAPACK_int n_lp = (__LAPACK_int)N;
        __LAPACK_int nrhs = 1;
        for (int32_t a_idx = (int32_t)worker; a_idx < act_cnt; a_idx += (int32_t)workers) {
            double const k_real = plan->active_k_real[a_idx];
            oscq_prepare_bin_shared(plan, k_real, wk);
            for (int32_t z = 0; z < Z; ++z) {
                oscq_assemble_bin_zone(plan, z, k_real, wk);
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

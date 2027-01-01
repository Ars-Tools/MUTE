//
//  psp_open_screen_cq.c
//  MUTE — Plan Construction, GPU Table Export, and Hybrid Scaled Batch Workspace
//         for Tolerance-Driven 3D Patch Phase-Extracted CQ-BEM
//
#include "psp_open_screen_cq_priv.h"
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <float.h>
#include <stdatomic.h>

static _Atomic(PSPGaussLegendreRuleHook) g_oscq_gl_hook = NULL;
static _Atomic(PSPJohnstonSinh1DMapHook) g_oscq_sinh_hook = NULL;

void psp_open_screen_cq_register_quadrature_hooks(
    PSPGaussLegendreRuleHook _Nullable gl_hook,
    PSPJohnstonSinh1DMapHook _Nullable sinh_hook
) {
    atomic_store_explicit(&g_oscq_gl_hook, gl_hook, memory_order_release);
    atomic_store_explicit(&g_oscq_sinh_hook, sinh_hook, memory_order_release);
}

PSPGaussLegendreRuleHook _Nullable oscq_resolve_gl_hook(void) {
    PSPGaussLegendreRuleHook hook = atomic_load_explicit(&g_oscq_gl_hook, memory_order_acquire);
    if (hook) return hook;
    hook = (PSPGaussLegendreRuleHook)dlsym(RTLD_DEFAULT, "psp_mute_integrate_gauss_legendre");
    if (hook) {
        atomic_store_explicit(&g_oscq_gl_hook, hook, memory_order_release);
    }
    return hook;
}

PSPJohnstonSinh1DMapHook _Nullable oscq_resolve_sinh_hook(void) {
    PSPJohnstonSinh1DMapHook hook = atomic_load_explicit(&g_oscq_sinh_hook, memory_order_acquire);
    if (hook) return hook;
    hook = (PSPJohnstonSinh1DMapHook)dlsym(RTLD_DEFAULT, "psp_mute_integrate_johnston_sinh_1d");
    if (hook) {
        atomic_store_explicit(&g_oscq_sinh_hook, hook, memory_order_release);
    }
    return hook;
}

bool psp_ksp_gauss_legendre_rule(
    int32_t order,
    double * _Nullable out_nodes,
    double * _Nullable out_weights
) {
    if (order < 1 || !out_nodes || !out_weights) return false;
    PSPGaussLegendreRuleHook const hook = oscq_resolve_gl_hook();
    return hook ? hook(order, out_nodes, out_weights) : false;
}

int32_t psp_open_screen_cq_recommended_fir_length(double sample_rate_hz) {
    double const fs = (isfinite(sample_rate_hz) && sample_rate_hz > 0.0) ? sample_rate_hz : 48000.0;
    if (fs <= 52000.0) return 1024;
    if (fs <= 104000.0) return 2048;
    return 4096;
}

void psp_open_screen_cq_plan_destroy(PSPOpenScreenCQPlan *p) {
    if (!p) return;
    free(p->patches); free(p->sources); free(p->receivers);
    free(p->receiver_dirs); free(p->receiver_polars); free(p->rx_dir_gain_zm);
    free(p->active_bins); free(p->active_k_real); free(p->active_k_imag_neg); free(p->active_aa_win);
    free(p->R_pz); free(p->exp_pos_ki_pz); free(p->exp_neg_ki_pz);
    free(p->g_inc_x); free(p->g_inc_y);
    free(p->dR_rim); free(p->R_dir_zm); free(p->p_free_amp_zm);
    free(p->rim_damp_zm); free(p->max_r_lid); free(p->shadow_zm);

    free(p->diag_offset); free(p->diag_vec4);
    free(p->diag_ux_v); free(p->diag_uy_v);
    free(p->diag_r_v);  free(p->diag_w_v);
    free(p->diag_exp_neg_ki_v);

    free(p->rhs_offset); free(p->rhs_vec4);
    free(p->rhs_r_v); free(p->rhs_w_damp_v);

    free(p->near_mask_u32); free(p->near_row_start); free(p->near_pairs);
    free(p->near_r_v); free(p->near_w_stat_v); free(p->near_c0_v); free(p->near_rn_r2_v);
    free(p->near_du_v); free(p->near_dv_v); free(p->near_hdu_v); free(p->near_hdv_v);
    free(p->near_gxr_v); free(p->near_gyr_v);

    free(p->rad_slices);
    free(p->rad_r_tot_v); free(p->rad_r_mic_v); free(p->rad_rm_re_v);
    free(p->rad_gx_sub_v); free(p->rad_gy_sub_v); free(p->rad_base_damped_v);
    free(p);
}

static PSPOpenScreenCQPlan * _Nullable oscq_patch_plan_create_internal(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPatch3D * _Nullable patches_in,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 * _Nullable receivers,
    const PSPOpenScreenReceiver3D * _Nullable dir_receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m,
    bool build_operator,
    bool build_radiation
) {
    if (!cfg || !sources || source_count < 1 || patch_count < 0) {
        return NULL;
    }
    if (build_radiation && ((!receivers && !dir_receivers) || receiver_count < 1)) return NULL;
    if (patch_count > 0 && !patches_in) return NULL;

    double const fs = (isfinite(cfg->sample_rate_hz) && cfg->sample_rate_hz > 0.0) ? cfg->sample_rate_hz : 48000.0;
    int32_t const fir_len = (cfg->fir_length <= 0)
        ? psp_open_screen_cq_recommended_fir_length(fs)
        : cfg->fir_length;
    if (fir_len < 64 || fir_len > 65536 || (fir_len & (fir_len - 1)) != 0) return NULL;

    vDSP_Length log2n = 0;
    while ((1 << log2n) < fir_len) log2n++;

    double const c0   = (isfinite(cfg->speed_of_sound_m_s) && cfg->speed_of_sound_m_s > 0.0) ? cfg->speed_of_sound_m_s : 343.0;
    double const rho0 = (isfinite(cfg->air_density_kg_m3) && cfg->air_density_kg_m3 > 0.0) ? cfg->air_density_kg_m3 : 1.204;
    double const quad_tol = (isfinite(quadrature_tolerance) && quadrature_tolerance > 0.0)
        ? oscq_clampd(quadrature_tolerance, 1.0e-12, 1.0e-1)
        : PSP_OPEN_SCREEN_CQ_DEFAULT_QUAD_TOL;
    double const t_fft = (double)fir_len / fs;
    // Lubich CQ contour radius `rho = eps_cq^{1 / (2 * N_FFT)}`:
    // balances wrap-around suppression `O(rho^{N_FFT}) = sqrt(eps_cq)` against IFFT unweighting `O(eps_eval * rho^{-N_FFT})`,
    // reaching `rho^{N_FFT} = 1e-7` (-140 dB) when `quad_tol = 1e-14`.
    double const eps_cq = oscq_clampd(quad_tol, 1.0e-15, 1.0e-2);
    double const sigma_lap = (isfinite(cfg->laplace_damping_s_inv) && cfg->laplace_damping_s_inv > 0.0)
        ? cfg->laplace_damping_s_inv
        : (-0.5 * log(eps_cq) / t_fft);
    double const cq_rho = exp(-sigma_lap / fs);
    int32_t bdf2_K = 1;
    if (cfg->cq_bdf2_oversample != 1) {
        int32_t const base_K = (cfg->cq_bdf2_oversample >= 2) ? cfg->cq_bdf2_oversample : 32;
        int32_t const sr_mul = (int32_t)ceil(fmax(1.0, fs / 48000.0));
        int32_t const disp_K = (int32_t)ceil(sqrt(256.0 * (double)fir_len));
        int64_t const scaled = (int64_t)base_K * (int64_t)sr_mul;
        int64_t const chosen = (scaled > (int64_t)disp_K) ? scaled : (int64_t)disp_K;
        bdf2_K = (chosen > 65536) ? 65536 : (int32_t)chosen;
    }
    double const fs_sub = fs * (double)bdf2_K;
    double const neg_ln_rho_sub = sigma_lap / fs_sub;
    double const rho_sub = exp(-neg_ln_rho_sub);
    double const one_minus_rho_sub = -expm1(-neg_ln_rho_sub);
    // Genuine Lubich BDF2 operational symbol `s(zeta) = fs_sub * u * (1 + 0.5 * u)` (`u = 1 - zeta`) at DC (`m = 0`)
    double const sigma_base = fs_sub * (one_minus_rho_sub * (1.0 + 0.5 * one_minus_rho_sub));
    double const k_imag_neg = sigma_base / c0;

    PSPOpenScreenCQPlan *p = (PSPOpenScreenCQPlan *)calloc(1, sizeof(PSPOpenScreenCQPlan));
    if (!p) return NULL;

    int32_t const N = patch_count;
    int32_t const Z = source_count;
    int32_t const M = build_radiation ? receiver_count : 0;
    int32_t const N_VEC4 = (N + 3) / 4;
    int32_t const N_PAD  = N_VEC4 * 4;
    int32_t const mask_words = (N > 0) ? ((N + 31) / 32) : 1;
    int32_t const n_bins = fir_len / 2 + 1;

    p->fs = fs;
    p->fir_len = fir_len;
    p->n_bins = n_bins;
    p->fft_log2n = log2n;
    p->c0 = c0;
    p->rho0 = rho0;
    p->sigma_lap = sigma_lap;
    p->cq_rho = cq_rho;
    p->k_imag_neg = k_imag_neg;
    p->k_near_build = (isfinite(cfg->max_near_wavenumber) && cfg->max_near_wavenumber > 0.0)
        ? cfg->max_near_wavenumber
        : 0.0;
    p->quad_tol = quad_tol;
    p->neg_ln_tol = -log(quad_tol);
    p->baffle_cutoff_rad_s = (isfinite(cfg->baffle_cutoff_rad_s) && cfg->baffle_cutoff_rad_s > 0.0) ? cfg->baffle_cutoff_rad_s : 0.0;
    p->enclosure_closed_w = isfinite(cfg->enclosure_closed_weight) ? oscq_clampd(cfg->enclosure_closed_weight, 0.0, 1.0) : 0.0;
    p->enclosure_cutoff_rad_s = (isfinite(cfg->enclosure_cutoff_rad_s) && cfg->enclosure_cutoff_rad_s > 0.0)
        ? cfg->enclosure_cutoff_rad_s
        : (2.0 * M_PI * 520.0);
    p->enclosure_lp_scale = (isfinite(cfg->enclosure_lp_scale) && cfg->enclosure_lp_scale > 0.0) ? cfg->enclosure_lp_scale : 0.52;
    p->rad_quad_order = (cfg->radiation_quad_order >= 2 && cfg->radiation_quad_order <= OSCQ_MAX_SINH_ORDER)
        ? cfg->radiation_quad_order
        : 5;
    p->cq_bdf2_oversample = bdf2_K;
    p->panel_count = N;
    p->panel_vec4 = N_VEC4;
    p->panel_pad = N_PAD;
    p->mask_words = mask_words;
    p->source_count = Z;
    p->receiver_count = M;

    if (N > 0 && !oscq_populate_gl_cache(p->gl_nodes, p->gl_weights)) {
        psp_open_screen_cq_plan_destroy(p);
        return NULL;
    }

    p->sources           = (simd_double3 *)calloc((size_t)Z, sizeof(simd_double3));
    p->active_bins       = (int32_t *)calloc((size_t)n_bins, sizeof(int32_t));
    p->active_k_real     = (double *)calloc((size_t)n_bins, sizeof(double));
    p->active_k_imag_neg = (double *)calloc((size_t)n_bins, sizeof(double));
    p->active_aa_win     = (DSPDoubleComplex *)calloc((size_t)n_bins, sizeof(DSPDoubleComplex));
    if (!p->sources || !p->active_bins || !p->active_k_real || !p->active_k_imag_neg || !p->active_aa_win) {
        psp_open_screen_cq_plan_destroy(p);
        return NULL;
    }
    memcpy(p->sources, sources, (size_t)Z * sizeof(simd_double3));

    size_t const zm_cnt = (size_t)Z * (size_t)M;
    if (build_radiation) {
        p->receivers     = (simd_double3 *)calloc((size_t)M, sizeof(simd_double3));
        p->dR_rim        = (double *)calloc(zm_cnt, sizeof(double));
        p->R_dir_zm      = (double *)calloc(zm_cnt, sizeof(double));
        p->p_free_amp_zm = (double *)calloc(zm_cnt, sizeof(double));
        p->rim_damp_zm   = (double *)calloc(zm_cnt, sizeof(double));
        p->max_r_lid     = (double *)calloc(zm_cnt, sizeof(double));
        p->shadow_zm     = (OSCQDirectShadowZM *)calloc(zm_cnt, sizeof(OSCQDirectShadowZM));
        if (!p->receivers || !p->dR_rim || !p->R_dir_zm || !p->p_free_amp_zm ||
            !p->rim_damp_zm || !p->max_r_lid || !p->shadow_zm) {
            psp_open_screen_cq_plan_destroy(p);
            return NULL;
        }
        if (dir_receivers != NULL) {
            bool any_polar = false;
            for (int32_t ch = 0; ch < M; ++ch) {
                p->receivers[ch] = dir_receivers[ch].position;
                double const pol = isfinite(dir_receivers[ch].polar_pattern)
                    ? oscq_clampd(dir_receivers[ch].polar_pattern, 0.0, 1.0)
                    : 0.0;
                if (pol > 1.0e-12) any_polar = true;
            }
            if (any_polar) {
                p->receiver_dirs   = (simd_double3 *)calloc((size_t)M, sizeof(simd_double3));
                p->receiver_polars = (double *)calloc((size_t)M, sizeof(double));
                p->rx_dir_gain_zm  = (double *)calloc(zm_cnt, sizeof(double));
                if (!p->receiver_dirs || !p->receiver_polars || !p->rx_dir_gain_zm) {
                    psp_open_screen_cq_plan_destroy(p);
                    return NULL;
                }
                for (int32_t ch = 0; ch < M; ++ch) {
                    double const pol = isfinite(dir_receivers[ch].polar_pattern)
                        ? oscq_clampd(dir_receivers[ch].polar_pattern, 0.0, 1.0)
                        : 0.0;
                    p->receiver_polars[ch] = pol;
                    simd_double3 const raw_d = dir_receivers[ch].direction;
                    double const d2 = simd_length_squared(raw_d);
                    p->receiver_dirs[ch] = (d2 > 1.0e-24 && isfinite(d2)) ? (raw_d / sqrt(d2)) : (simd_double3){0.0, 0.0, 0.0};
                }
            }
        } else {
            memcpy(p->receivers, receivers, (size_t)M * sizeof(simd_double3));
        }
    }

    double const f_nyq = 0.5 * fs;
    double const f_max = (isfinite(cfg->max_frequency_hz) && cfg->max_frequency_hz > 0.0)
        ? fmin(cfg->max_frequency_hz, f_nyq)
        : f_nyq;
    double const f_aa_lo = 0.88 * f_max;

    // Kolmogorov real-cepstrum minimum-phase anti-aliasing filter `W_min(zeta_m)` evaluated on `|zeta| = cq_rho`:
    // strictly holomorphic & zero-free inside `|zeta| <= 1`, eliminating all non-causal zero-phase wrap-around precursors!
    DSPDoubleComplex *w_min_bins = (DSPDoubleComplex *)calloc((size_t)n_bins, sizeof(DSPDoubleComplex));
    {
        FFTSetupD const cep_fft = vDSP_create_fftsetupD(log2n, kFFTRadix2);
        double *cep_time  = (double *)calloc((size_t)fir_len, sizeof(double));
        double *cep_split = (double *)calloc((size_t)fir_len, sizeof(double));
        if (!w_min_bins || !cep_fft || !cep_time || !cep_split) {
            if (cep_fft) vDSP_destroy_fftsetupD(cep_fft);
            free(w_min_bins); free(cep_time); free(cep_split);
            psp_open_screen_cq_plan_destroy(p);
            return NULL;
        }
        vDSP_Length const half_n = (vDSP_Length)(fir_len / 2);
        DSPDoubleSplitComplex sp = { cep_split, cep_split + half_n };
        double const min_aa_mag = 1.0e-6;
        for (int32_t bin = 0; bin < n_bins; ++bin) {
            double const freq = ((double)bin * fs) / (double)fir_len;
            double mag = 1.0;
            if (bin == n_bins - 1 || freq >= f_max) {
                mag = min_aa_mag;
            } else if (freq > f_aa_lo) {
                double const u = oscq_clampd((freq - f_aa_lo) / fmax(1.0e-9, f_max - f_aa_lo), 0.0, 1.0);
                double const s5 = 1.0 - (u * u * u) * (10.0 - 15.0 * u + 6.0 * u * u);
                mag = fmax(min_aa_mag, s5);
            }
            double const ln_m = log(mag);
            if (bin == 0) {
                sp.realp[0] = ln_m;
            } else if (bin == n_bins - 1) {
                sp.imagp[0] = ln_m;
            } else {
                sp.realp[bin] = ln_m;
                sp.imagp[bin] = 0.0;
            }
        }
        vDSP_fft_zripD(cep_fft, &sp, 1, log2n, kFFTDirection_Inverse);
        vDSP_ztocD(&sp, 1, (DSPDoubleComplex *)cep_time, 2, half_n);
        double const inv_nfft = 1.0 / (double)fir_len;
        vDSP_vsmulD(cep_time, 1, &inv_nfft, cep_time, 1, (vDSP_Length)fir_len);

        double rho_pow = cq_rho;
        for (int32_t n = 1; n < (int32_t)half_n; ++n) {
            cep_time[n] *= 2.0 * rho_pow;
            rho_pow *= cq_rho;
        }
        cep_time[half_n] *= rho_pow;
        if ((int32_t)half_n + 1 < fir_len) {
            vDSP_vclrD(cep_time + half_n + 1, 1, (vDSP_Length)(fir_len - (int32_t)half_n - 1));
        }

        vDSP_ctozD((const DSPDoubleComplex *)cep_time, 2, &sp, 1, half_n);
        vDSP_fft_zripD(cep_fft, &sp, 1, log2n, kFFTDirection_Forward);
        double const half_scale = 0.5;
        vDSP_vsmulD(cep_split, 1, &half_scale, cep_split, 1, (vDSP_Length)fir_len);

        w_min_bins[0] = (DSPDoubleComplex){ exp(sp.realp[0]), 0.0 };
        w_min_bins[n_bins - 1] = (DSPDoubleComplex){ exp(sp.imagp[0]), 0.0 };
        for (int32_t bin = 1; bin < n_bins - 1; ++bin) {
            double const amp = exp(sp.realp[bin]);
            double sn, cs;
            sincos(sp.imagp[bin], &sn, &cs);
            w_min_bins[bin] = (DSPDoubleComplex){ amp * cs, amp * sn };
        }

        vDSP_destroy_fftsetupD(cep_fft);
        free(cep_time);
        free(cep_split);
    }

    int32_t act_cnt = 0;
    double max_kr = 0.0;
    for (int32_t bin = 0; bin < n_bins; ++bin) {
        double const freq = ((double)bin * fs) / (double)fir_len;
        if (bin == n_bins - 1 || freq >= f_max) continue;

        // Cancellation-free Lubich BDF2 polynomial `gamma(zeta) = u * (1 + 0.5 * u)`, `u = 1 - zeta`
        double const turns_sub = (2.0 * (double)bin) / ((double)bdf2_K * (double)fir_len);
        double const s_half = sinpi(0.5 * turns_sub);
        double const s_full = sinpi(turns_sub);
        double const u_re = fma(2.0 * rho_sub, s_half * s_half, one_minus_rho_sub);
        double const u_im = rho_sub * s_full;
        double const gamma_re = u_re + 0.5 * (u_re * u_re - u_im * u_im);
        double const gamma_im = u_im * (1.0 + u_re);
        double const kr = fmax(0.0, (fs_sub * gamma_im) / c0);
        double const ki_bin = fmax(k_imag_neg, (fs_sub * gamma_re) / c0);

        p->active_bins[act_cnt] = bin;
        p->active_k_real[act_cnt] = kr;
        p->active_k_imag_neg[act_cnt] = ki_bin;
        p->active_aa_win[act_cnt] = w_min_bins[bin];
        if (kr > max_kr) max_kr = kr;
        act_cnt++;
    }
    free(w_min_bins);
    p->active_bin_count = act_cnt;
    p->k_max_real = max_kr;

    if (build_radiation) {
        double min_dist = DBL_MAX;
        for (int32_t z = 0; z < Z; ++z) {
            for (int32_t ch = 0; ch < M; ++ch) {
                size_t const idx = (size_t)z * (size_t)M + (size_t)ch;
                double const det = (rim_detour_m != NULL && isfinite(rim_detour_m[idx])) ? fmax(0.0, rim_detour_m[idx]) : 0.0;
                simd_double3 const arrival = sources[z] - p->receivers[ch];
                double const d = simd_length(arrival);
                if (d < min_dist) min_dist = d;
                double const r_dir = fmax(OSCQ_MIN_FIELD_DIST_M, d);
                p->dR_rim[idx] = det;
                p->R_dir_zm[idx] = r_dir;
                p->p_free_amp_zm[idx] = (rho0 / (4.0 * M_PI * r_dir)) * exp(-k_imag_neg * r_dir);
                p->rim_damp_zm[idx] = exp(-k_imag_neg * det);
                p->max_r_lid[idx] = d + det;
                if (p->rx_dir_gain_zm != NULL) {
                    simd_double3 const rx_d = p->receiver_dirs[ch];
                    bool const has_d = simd_length_squared(rx_d) > 0.5;
                    p->rx_dir_gain_zm[idx] = oscq_receiver_polar_gain(rx_d, p->receiver_polars[ch], has_d, arrival);
                }
            }
        }
        if (isfinite(cfg->advance_seconds) && cfg->advance_seconds >= 0.0) {
            p->advance_sec = cfg->advance_seconds;
        } else {
            p->advance_sec = fmax(0.0, (min_dist / c0) - (8.0 / fs));
        }
    }

    if (N == 0) {
        return p;
    }

    size_t const zn_pad = (size_t)Z * (size_t)N_PAD;
    p->patches        = (OSCQPatch3D *)calloc((size_t)N, sizeof(OSCQPatch3D));
    p->R_pz           = (double *)oscq_aligned_calloc32(zn_pad, sizeof(double));
    p->exp_pos_ki_pz  = (double *)oscq_aligned_calloc32(zn_pad, sizeof(double));
    p->exp_neg_ki_pz  = (double *)oscq_aligned_calloc32(zn_pad, sizeof(double));
    p->g_inc_x        = (double *)calloc(zn_pad, sizeof(double));
    p->g_inc_y        = (double *)calloc(zn_pad, sizeof(double));
    if (!p->patches || !p->R_pz || !p->exp_pos_ki_pz || !p->exp_neg_ki_pz || !p->g_inc_x || !p->g_inc_y) {
        psp_open_screen_cq_plan_destroy(p);
        return NULL;
    }

    for (int32_t e = 0; e < N; ++e) {
        if (!oscq_init_patch(&patches_in[e], &p->patches[e])) {
            psp_open_screen_cq_plan_destroy(p);
            return NULL;
        }
    }

    for (int32_t z = 0; z < Z; ++z) {
        simd_double3 const vz = sources[z];
        size_t const z_base = (size_t)z * (size_t)N_PAD;
        for (int32_t e = 0; e < N; ++e) {
            const OSCQPatch3D *pan = &p->patches[e];
            simd_double3 const d = pan->pos - vz;
            double const r_c = fmax(1.0e-6, simd_length(d));
            double const e_pos = exp(k_imag_neg * r_c);
            p->R_pz[z_base + e] = r_c;
            p->exp_pos_ki_pz[z_base + e] = e_pos;
            p->exp_neg_ki_pz[z_base + e] = 1.0 / e_pos;
            p->g_inc_x[z_base + e] = simd_dot(d, pan->tx) / r_c;
            p->g_inc_y[z_base + e] = simd_dot(d, pan->ty) / r_c;
        }
    }

    if (build_radiation && !oscq_build_radiation_pools(p)) {
        psp_open_screen_cq_plan_destroy(p);
        return NULL;
    }

    if (build_operator) {
        if (!oscq_build_diag_pools(p) || !oscq_build_rhs_and_near_pools(p)) {
            psp_open_screen_cq_plan_destroy(p);
            return NULL;
        }
    }

    return p;
}

static PSPOpenScreenPatch3D * _Nullable oscq_convert_panels_temp(
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count
) {
    if (panel_count <= 0 || !panels) return NULL;
    PSPOpenScreenPatch3D *patches = (PSPOpenScreenPatch3D *)calloc((size_t)panel_count, sizeof(PSPOpenScreenPatch3D));
    if (!patches) return NULL;
    for (int32_t i = 0; i < panel_count; ++i) {
        patches[i] = psp_open_screen_patch_from_panel(&panels[i]);
    }
    return patches;
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_patch_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
) {
    return oscq_patch_plan_create_internal(
        cfg, patches, patch_count, quadrature_tolerance,
        sources, source_count, receivers, NULL, receiver_count, rim_detour_m, true, true
    );
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_patch_operator_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count
) {
    return oscq_patch_plan_create_internal(
        cfg, patches, patch_count, quadrature_tolerance,
        sources, source_count, NULL, NULL, 0, NULL, true, false
    );
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_patch_radiation_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
) {
    return oscq_patch_plan_create_internal(
        cfg, patches, patch_count, quadrature_tolerance,
        sources, source_count, receivers, NULL, receiver_count, rim_detour_m, false, true
    );
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_patch_directional_radiation_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count,
    const PSPOpenScreenReceiver3D *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
) {
    return oscq_patch_plan_create_internal(
        cfg, patches, patch_count, quadrature_tolerance,
        sources, source_count, NULL, receivers, receiver_count, rim_detour_m, false, true
    );
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
) {
    PSPOpenScreenPatch3D *tmp = oscq_convert_panels_temp(panels, panel_count);
    if (panel_count > 0 && !tmp) return NULL;
    PSPOpenScreenCQPlan *plan = oscq_patch_plan_create_internal(
        cfg, tmp, panel_count, PSP_OPEN_SCREEN_CQ_DEFAULT_QUAD_TOL,
        sources, source_count, receivers, NULL, receiver_count, rim_detour_m, true, true
    );
    free(tmp);
    return plan;
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_operator_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count
) {
    PSPOpenScreenPatch3D *tmp = oscq_convert_panels_temp(panels, panel_count);
    if (panel_count > 0 && !tmp) return NULL;
    PSPOpenScreenCQPlan *plan = oscq_patch_plan_create_internal(
        cfg, tmp, panel_count, PSP_OPEN_SCREEN_CQ_DEFAULT_QUAD_TOL,
        sources, source_count, NULL, NULL, 0, NULL, true, false
    );
    free(tmp);
    return plan;
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_radiation_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
) {
    PSPOpenScreenPatch3D *tmp = oscq_convert_panels_temp(panels, panel_count);
    if (panel_count > 0 && !tmp) return NULL;
    PSPOpenScreenCQPlan *plan = oscq_patch_plan_create_internal(
        cfg, tmp, panel_count, PSP_OPEN_SCREEN_CQ_DEFAULT_QUAD_TOL,
        sources, source_count, receivers, NULL, receiver_count, rim_detour_m, false, true
    );
    free(tmp);
    return plan;
}

int32_t psp_open_screen_cq_plan_fir_length(const PSPOpenScreenCQPlan *p)          { return p ? p->fir_len : 0; }
int32_t psp_open_screen_cq_plan_panel_count(const PSPOpenScreenCQPlan *p)         { return p ? p->panel_count : 0; }
int32_t psp_open_screen_cq_plan_source_count(const PSPOpenScreenCQPlan *p)        { return p ? p->source_count : 0; }
int32_t psp_open_screen_cq_plan_receiver_count(const PSPOpenScreenCQPlan *p)      { return p ? p->receiver_count : 0; }
int32_t psp_open_screen_cq_plan_active_bin_count(const PSPOpenScreenCQPlan *p)    { return p ? p->active_bin_count : 0; }
int32_t psp_open_screen_cq_plan_mask_words_per_row(const PSPOpenScreenCQPlan *p)  { return p ? p->mask_words : 0; }
int32_t psp_open_screen_cq_plan_near_pair_count(const PSPOpenScreenCQPlan *p)     { return p ? p->total_near : 0; }
int32_t psp_open_screen_cq_plan_far_pair_count(const PSPOpenScreenCQPlan *p)      { return p ? p->far_pair_count : 0; }
double  psp_open_screen_cq_plan_quadrature_tolerance(const PSPOpenScreenCQPlan *p){ return p ? p->quad_tol : PSP_OPEN_SCREEN_CQ_DEFAULT_QUAD_TOL; }
double  psp_open_screen_cq_plan_advance_seconds(const PSPOpenScreenCQPlan *p)     { return p ? p->advance_sec : 0.0; }
double  psp_open_screen_cq_plan_laplace_damping(const PSPOpenScreenCQPlan *p)     { return p ? p->sigma_lap : 0.0; }
double  psp_open_screen_cq_plan_k_imag_neg(const PSPOpenScreenCQPlan *p)          { return p ? p->k_imag_neg : 0.0; }
const double *psp_open_screen_cq_plan_active_k_real(const PSPOpenScreenCQPlan *p) { return p->active_k_real; }
const double *psp_open_screen_cq_plan_active_k_imag_neg(const PSPOpenScreenCQPlan *p) { return p->active_k_imag_neg; }

void psp_open_screen_cq_plan_export_gpu_tables(
    const PSPOpenScreenCQPlan *p,
    float *out_patches_f32,
    float *out_source_inc_f32,
    uint32_t *out_near_mask_u32,
    float *out_gl_table_f32
) {
    if (!p || p->panel_count <= 0) return;
    int32_t const N = p->panel_count;
    int32_t const Z = p->source_count;
    int32_t const N_PAD = p->panel_pad;

    for (int32_t e = 0; e < N; ++e) {
        const OSCQPatch3D *pan = &p->patches[e];
        float *dst = out_patches_f32 + (size_t)e * 24u;
        float const shape_code = pan->is_rect ? 1.0f : ((pan->vertex_count == 3) ? -1.0f : 0.0f);

        dst[0]  = (float)pan->pos.x; dst[1]  = (float)pan->pos.y; dst[2]  = (float)pan->pos.z; dst[3]  = (float)pan->lu;
        dst[4]  = (float)pan->tx.x;  dst[5]  = (float)pan->tx.y;  dst[6]  = (float)pan->tx.z;  dst[7]  = (float)pan->lv;
        dst[8]  = (float)pan->ty.x;  dst[9]  = (float)pan->ty.y;  dst[10] = (float)pan->ty.z; dst[11] = (float)pan->area;
        dst[12] = (float)pan->n.x;   dst[13] = (float)pan->n.y;   dst[14] = (float)pan->n.z;  dst[15] = shape_code;
        dst[16] = (float)pan->bx[0]; dst[17] = (float)pan->bx[1]; dst[18] = (float)pan->bx[2]; dst[19] = (float)pan->bx[3];
        dst[20] = (float)pan->by[0]; dst[21] = (float)pan->by[1]; dst[22] = (float)pan->by[2]; dst[23] = (float)pan->by[3];
    }

    for (int32_t z = 0; z < Z; ++z) {
        size_t const z_pad = (size_t)z * (size_t)N_PAD;
        float *dst_z = out_source_inc_f32 + (size_t)z * (size_t)N * 2u;
        for (int32_t e = 0; e < N; ++e) {
            dst_z[2 * e + 0] = (float)p->g_inc_x[z_pad + e];
            dst_z[2 * e + 1] = (float)p->g_inc_y[z_pad + e];
        }
    }

    size_t const mask_elems = (size_t)N * (size_t)p->mask_words;
    if (p->near_mask_u32) {
        memcpy(out_near_mask_u32, p->near_mask_u32, mask_elems * sizeof(uint32_t));
    } else {
        memset(out_near_mask_u32, 0, mask_elems * sizeof(uint32_t));
    }

    for (int32_t i = 0; i < OSCQ_GPU_GL_TABLE_LEN; ++i) {
        out_gl_table_f32[2 * i + 0] = (float)p->gl_nodes[i];
        out_gl_table_f32[2 * i + 1] = (float)p->gl_weights[i];
    }
}

void psp_open_screen_cq_plan_export_pair_meta(
    const PSPOpenScreenCQPlan *p,
    PSPOpenScreenPairMetaGPU *out_pair_meta
) {
    if (!p || !out_pair_meta || p->panel_count <= 0) return;
    int32_t const N = p->panel_count;
    int32_t const mask_words = p->mask_words;
    double const neg_ln_tol = p->neg_ln_tol;

    for (int32_t col = 0; col < N; ++col) {
        const OSCQPatch3D *pc = &p->patches[col];
        uint32_t const col_word = (uint32_t)col >> 5u;
        uint32_t const col_bit  = 1u << ((uint32_t)col & 31u);
        size_t const col_off    = (size_t)col * (size_t)N;

        for (int32_t row = 0; row < N; ++row) {
            bool const masked = (row == col)
                || (p->near_mask_u32 != NULL
                    && (p->near_mask_u32[(size_t)row * (size_t)mask_words + col_word] & col_bit) != 0u);
            if (masked) {
                out_pair_meta[col_off + (size_t)row] = (PSPOpenScreenPairMetaGPU){
                    .d = 0.0f,
                    .n_bern_u = 1u,
                    .n_bern_v = 1u,
                    .skip = 1u,
                    ._pad = 0u
                };
                continue;
            }
            double const d = oscq_patch_point_distance(pc, p->patches[row].pos, NULL, NULL);
            int32_t const nb_u = oscq_select_gl_axis_order(d, pc->lu, neg_ln_tol, 0.0);
            int32_t const nb_v = oscq_select_gl_axis_order(d, pc->lv, neg_ln_tol, 0.0);
            out_pair_meta[col_off + (size_t)row] = (PSPOpenScreenPairMetaGPU){
                .d = (float)d,
                .n_bern_u = (uint8_t)nb_u,
                .n_bern_v = (uint8_t)nb_v,
                .skip = 0u,
                ._pad = 0u
            };
        }
    }
}

PSPOpenScreenCQBatchWorkspace * _Nullable psp_open_screen_cq_batch_workspace_create(
    const PSPOpenScreenCQPlan *p,
    int32_t max_batch_bins
) {
    if (!p || max_batch_bins <= 0 || p->panel_count <= 0 || p->source_count <= 0) return NULL;
    PSPOpenScreenCQBatchWorkspace *ws = (PSPOpenScreenCQBatchWorkspace *)calloc(1, sizeof(PSPOpenScreenCQBatchWorkspace));
    if (!ws) return NULL;
    ws->max_batch_bins = max_batch_bins;
    ws->source_count   = p->source_count;
    ws->panel_count    = p->panel_count;
    ws->panel_pad      = p->panel_pad;
    ws->total_near     = p->total_near;
    ws->worker_count   = oscq_active_worker_count((int32_t)OSCQ_MAX_WORKERS);

    ws->worker_sin_pz = (double *)oscq_aligned_calloc32((size_t)ws->worker_count * (size_t)p->panel_pad, sizeof(double));
    ws->worker_cos_pz = (double *)oscq_aligned_calloc32((size_t)ws->worker_count * (size_t)p->panel_pad, sizeof(double));
    if (!ws->worker_sin_pz || !ws->worker_cos_pz) {
        psp_open_screen_cq_batch_workspace_destroy(ws);
        return NULL;
    }

    if (p->panel_count <= 256) {
        ws->max_gmres_m = p->panel_count;
        for (int32_t w = 0; w < ws->worker_count; ++w) {
            if (!oscq_gmres_space_init(&ws->gmres_workers[w], p->panel_count, p->panel_count)) {
                psp_open_screen_cq_batch_workspace_destroy(ws);
                return NULL;
            }
        }
    }

    if (p->total_near > 0) {
        size_t const cap = (size_t)max_batch_bins * (size_t)p->source_count * (size_t)p->total_near;
        ws->near_hat_values = (DSPDoubleComplex *)oscq_aligned_calloc32(cap, sizeof(DSPDoubleComplex));
        if (!ws->near_hat_values) {
            psp_open_screen_cq_batch_workspace_destroy(ws);
            return NULL;
        }
        ws->near_cap = cap;
    }
    return ws;
}

bool psp_open_screen_cq_batch_workspace_rebind(
    PSPOpenScreenCQBatchWorkspace *ws,
    const PSPOpenScreenCQPlan *p
) {
    if (!ws || !p) return false;
    if (p->panel_count != ws->panel_count || p->source_count != ws->source_count) return false;
    ws->total_near = p->total_near;
    if (p->total_near <= 0) return true;
    size_t const needed = (size_t)ws->max_batch_bins * (size_t)ws->source_count * (size_t)p->total_near;
    if (needed <= ws->near_cap && ws->near_hat_values != NULL) return true;
    size_t const grown = needed + (needed >> 2u) + 64u;
    DSPDoubleComplex *buf = (DSPDoubleComplex *)oscq_aligned_calloc32(grown, sizeof(DSPDoubleComplex));
    if (!buf) return false;
    free(ws->near_hat_values);
    ws->near_hat_values = buf;
    ws->near_cap = grown;
    return true;
}

void psp_open_screen_cq_batch_workspace_destroy(PSPOpenScreenCQBatchWorkspace * _Nullable ws) {
    if (!ws) return;
    int32_t const wc = (ws->worker_count > 0 && ws->worker_count <= (int32_t)OSCQ_MAX_WORKERS)
        ? ws->worker_count
        : (int32_t)OSCQ_MAX_WORKERS;
    for (int32_t w = 0; w < wc; ++w) {
        oscq_gmres_space_free(&ws->gmres_workers[w]);
    }
    free(ws->worker_sin_pz);
    free(ws->worker_cos_pz);
    free(ws->near_hat_values);
    free(ws);
}

void psp_open_screen_cq_plan_prepare_scaled_batch_ws(
    const PSPOpenScreenCQPlan *p,
    PSPOpenScreenCQBatchWorkspace * _Nullable ws,
    int32_t active_offset,
    int32_t batch_bin_count,
    DSPDoubleComplex *out_diag,
    DSPDoubleComplex *out_inv_diag,
    DSPDoubleComplex *out_hat_rhs,
    DSPDoubleComplex *out_epos
) {
    if (!p || p->panel_count <= 0 || batch_bin_count <= 0) return;
    int32_t const N = p->panel_count;
    int32_t const N_VEC4 = p->panel_vec4;
    int32_t const N_PAD  = p->panel_pad;
    int32_t const Z = p->source_count;
    int32_t const tot_near = p->total_near;
    bool const store_near = (ws != NULL && ws->near_hat_values != NULL && tot_near > 0 && batch_bin_count <= ws->max_batch_bins);

    int32_t const max_w = (ws != NULL && ws->worker_count > 0)
        ? ws->worker_count
        : oscq_active_worker_count((int32_t)OSCQ_MAX_WORKERS);
    int32_t const workers = (batch_bin_count < max_w) ? batch_bin_count : max_w;
    int32_t const chunk_sz = (batch_bin_count + workers - 1) / workers;

    dispatch_apply((size_t)workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w_idx) {
        int32_t const b_beg = (int32_t)w_idx * chunk_sz;
        int32_t const b_end = (b_beg + chunk_sz < batch_bin_count) ? (b_beg + chunk_sz) : batch_bin_count;
        if (b_beg >= b_end) return;

        bool const own_trig = (ws == NULL || ws->worker_sin_pz == NULL || ws->worker_cos_pz == NULL || (int32_t)w_idx >= ws->worker_count);
        double *sin_pz = own_trig
            ? (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double))
            : (ws->worker_sin_pz + w_idx * (size_t)N_PAD);
        double *cos_pz = own_trig
            ? (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double))
            : (ws->worker_cos_pz + w_idx * (size_t)N_PAD);
        if (!sin_pz || !cos_pz) {
            if (own_trig) { free(sin_pz); free(cos_pz); }
            return;
        }

        for (int32_t b_loc = b_beg; b_loc < b_end; ++b_loc) {
            int32_t const a_idx = active_offset + b_loc;
            if (a_idx < 0 || a_idx >= p->active_bin_count) continue;
            double const k_real = p->active_k_real[a_idx];
            double const k_imag_bin = p->active_k_imag_neg ? p->active_k_imag_neg[a_idx] : p->k_imag_neg;
            double const dki = k_imag_bin - p->k_imag_neg;
            bool const has_dki = (fabs(dki) > 1.0e-15);
            simd_double4 const kr_v = (simd_double4)k_real;

            for (int32_t z = 0; z < Z; ++z) {
                size_t const z_pad = (size_t)z * (size_t)N_PAD;
                const simd_double4 *rpz_v = (const simd_double4 *)(p->R_pz + z_pad);
                for (int b = 0; b < N_VEC4; ++b) {
                    oscq_sincos_d4(kr_v * rpz_v[b], (simd_double4 *)sin_pz + b, (simd_double4 *)cos_pz + b);
                }

                size_t const sys = (size_t)b_loc * (size_t)Z + (size_t)z;
                size_t const sys_base = sys * (size_t)N;
                for (int32_t col = 0; col < N; ++col) {
                    double const sp = sin_pz[col], cp = cos_pz[col];
                    double const edki = has_dki ? exp(dki * p->R_pz[z_pad + col]) : 1.0;
                    double const e_pos_s = p->exp_pos_ki_pz[z_pad + col] * edki;
                    double const e_neg_s = p->exp_neg_ki_pz[z_pad + col] / edki;
                    double const epos_re = e_pos_s * cp,  epos_im =  e_pos_s * sp;
                    double const eneg_re = e_neg_s * cp,  eneg_im = -e_neg_s * sp;

                    double _Complex const diag = oscq_eval_diag_patch_zone(
                        p, col, k_real, k_imag_bin,
                        p->g_inc_x[z_pad + col], p->g_inc_y[z_pad + col]
                    );
                    double const dr = creal(diag), di = cimag(diag);
                    double const inv_d2 = 1.0 / fma(dr, dr, di * di);

                    double _Complex const rhs = oscq_eval_rhs_patch_zone(p, z, col, k_real, k_imag_bin);
                    double const rr = creal(rhs), ri = cimag(rhs);

                    out_diag[sys_base + col]     = (DSPDoubleComplex){dr, di};
                    out_inv_diag[sys_base + col] = (DSPDoubleComplex){dr * inv_d2, -di * inv_d2};
                    out_hat_rhs[sys_base + col]  = (DSPDoubleComplex){
                        fma(eneg_re, rr, -eneg_im * ri),
                        fma(eneg_re, ri,  eneg_im * rr)
                    };
                    out_epos[sys_base + col]     = (DSPDoubleComplex){epos_re, epos_im};
                }

                if (store_near) {
                    DSPDoubleComplex *near_dst = ws->near_hat_values + sys * (size_t)tot_near;
                    for (int32_t idx = 0; idx < tot_near; ++idx) {
                        const OSCQNearPairMeta *np = &p->near_pairs[idx];
                        int32_t const col = np->col;
                        double _Complex const a_raw = oscq_eval_near_pair_raw(
                            p, np, k_real, k_imag_bin,
                            p->g_inc_x[z_pad + col], p->g_inc_y[z_pad + col]
                        );
                        near_dst[idx] = (DSPDoubleComplex){creal(a_raw), cimag(a_raw)};
                    }
                }
            }
        }

        if (own_trig) {
            free(sin_pz); free(cos_pz);
        }
    });
}

void psp_open_screen_cq_plan_prepare_scaled_batch(
    const PSPOpenScreenCQPlan *p,
    int32_t active_offset,
    int32_t batch_bin_count,
    DSPDoubleComplex *out_diag,
    DSPDoubleComplex *out_inv_diag,
    DSPDoubleComplex *out_hat_rhs,
    DSPDoubleComplex *out_epos
) {
    psp_open_screen_cq_plan_prepare_scaled_batch_ws(
        p, NULL, active_offset, batch_bin_count, out_diag, out_inv_diag, out_hat_rhs, out_epos
    );
}

void psp_open_screen_cq_batch_workspace_eval_diag_and_near(
    const PSPOpenScreenCQPlan *p,
    const PSPOpenScreenCQBatchWorkspace * _Nullable ws,
    int32_t batch_bin_count,
    const bool *active_sys_mask,
    const DSPDoubleComplex *diag_batch,
    const DSPDoubleComplex *x_in,
    DSPDoubleComplex *y_out
) {
    if (!p || batch_bin_count <= 0 || p->panel_count <= 0) return;
    int32_t const N = p->panel_count;
    int32_t const sys_cnt = batch_bin_count * p->source_count;
    int32_t const tot_near = p->total_near;
    bool const has_near = (ws != NULL && ws->near_hat_values != NULL && tot_near > 0 && p->near_row_start != NULL);

    for (int32_t sys = 0; sys < sys_cnt; ++sys) {
        size_t const base = (size_t)sys * (size_t)N;
        if (!active_sys_mask[sys]) {
            memset(y_out + base, 0, (size_t)N * sizeof(DSPDoubleComplex));
            continue;
        }
        const DSPDoubleComplex *x_s = x_in + base;
        const DSPDoubleComplex *d_s = diag_batch + base;
        DSPDoubleComplex *y_s = y_out + base;

        if (!has_near) {
            for (int32_t row = 0; row < N; ++row) {
                double const dr = d_s[row].real, di = d_s[row].imag;
                double const xr = x_s[row].real, xi = x_s[row].imag;
                y_s[row] = (DSPDoubleComplex){
                    fma(dr, xr, -di * xi),
                    fma(dr, xi,  di * xr)
                };
            }
            continue;
        }

        const DSPDoubleComplex *a_near = ws->near_hat_values + (size_t)sys * (size_t)tot_near;
        for (int32_t row = 0; row < N; ++row) {
            double acc_re = fma(d_s[row].real, x_s[row].real, -d_s[row].imag * x_s[row].imag);
            double acc_im = fma(d_s[row].real, x_s[row].imag,  d_s[row].imag * x_s[row].real);
            int32_t const beg = p->near_row_start[row];
            int32_t const end = p->near_row_start[row + 1];
            for (int32_t idx = beg; idx < end; ++idx) {
                int32_t const col = p->near_pairs[idx].col;
                double const ar = a_near[idx].real, ai = a_near[idx].imag;
                double const xr = x_s[col].real,    xi = x_s[col].imag;
                acc_re = fma(ar, xr, fma(-ai, xi, acc_re));
                acc_im = fma(ar, xi, fma( ai, xr, acc_im));
            }
            y_s[row] = (DSPDoubleComplex){acc_re, acc_im};
        }
    }
}

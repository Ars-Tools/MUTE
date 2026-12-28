//
//  psp_open_screen_cq.c
//  MUTE — Plan Construction, Johnston `sinh` Radiation Precomputation, GPU Geometry Export,
//         and Scaled Diagonal/RHS Batch Preparation for Phase-Extracted 3D Panel CQ-BEM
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

static PSPGaussLegendreRuleHook _Nullable oscq_resolve_gl_hook(void) {
    PSPGaussLegendreRuleHook hook = atomic_load_explicit(&g_oscq_gl_hook, memory_order_acquire);
    if (hook) return hook;
    hook = (PSPGaussLegendreRuleHook)dlsym(RTLD_DEFAULT, "psp_mute_integrate_gauss_legendre");
    if (hook) {
        atomic_store_explicit(&g_oscq_gl_hook, hook, memory_order_release);
    }
    return hook;
}

static PSPJohnstonSinh1DMapHook _Nullable oscq_resolve_sinh_hook(void) {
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

static void oscq_build_sinh_2d_gl5(const double gl_t[OSCQ_GL2D_ORDER],
                                   const double gl_w[OSCQ_GL2D_ORDER],
                                   PSPJohnstonSinh1DMapHook sinh_map,
                                   double ax, double ay,
                                   simd_double2 proj, double standoff,
                                   simd_double2 out_pts[OSCQ_GL2D_PTS],
                                   double out_w2d[OSCQ_GL2D_PTS],
                                   double out_du[OSCQ_GL2D_PTS],
                                   double out_dv[OSCQ_GL2D_PTS]) {
    double u[OSCQ_GL2D_ORDER], wu[OSCQ_GL2D_ORDER];
    double v[OSCQ_GL2D_ORDER], wv[OSCQ_GL2D_ORDER];

    double const px = oscq_clampd(proj.x, -0.65 * ax, +0.65 * ax);
    double const py = oscq_clampd(proj.y, -0.65 * ay, +0.65 * ay);

    sinh_map(gl_t, gl_w, OSCQ_GL2D_ORDER, -0.5 * ax, +0.5 * ax, px, standoff, 1.0e-3, u, wu);
    sinh_map(gl_t, gl_w, OSCQ_GL2D_ORDER, -0.5 * ay, +0.5 * ay, py, standoff, 1.0e-3, v, wv);

    for (int ix = 0; ix < OSCQ_GL2D_ORDER; ix++) {
        for (int iy = 0; iy < OSCQ_GL2D_ORDER; iy++) {
            int const q = ix * OSCQ_GL2D_ORDER + iy;
            out_pts[q] = (simd_double2){u[ix], v[iy]};
            out_w2d[q] = wu[ix] * wv[iy];
            out_du[q]  = wu[ix];
            out_dv[q]  = wv[iy];
        }
    }
}

int32_t psp_open_screen_cq_recommended_fir_length(double sample_rate_hz) {
    double const fs = (isfinite(sample_rate_hz) && sample_rate_hz > 0.0) ? sample_rate_hz : 48000.0;
    if (fs <= 52000.0) return 1024;
    if (fs <= 104000.0) return 2048;
    return 4096;
}

void psp_open_screen_cq_plan_destroy(PSPOpenScreenCQPlan *p) {
    if (!p) return;
    free(p->panels); free(p->sources); free(p->receivers);
    free(p->active_bins); free(p->active_k_real); free(p->active_aa_win);
    free(p->R_pz); free(p->exp_pos_ki_pz); free(p->exp_neg_ki_pz);
    free(p->rn_pz); free(p->g_inc_x); free(p->g_inc_y); free(p->sin_inc);
    free(p->dR_rim); free(p->R_dir_zm); free(p->p_free_amp_zm);
    free(p->rim_damp_zm); free(p->max_r_lid);
    free(p->rad_quad);
    free(p->diag_r); free(p->diag_w_damp_v); free(p->diag_exp_neg_kia);
    free(p->near_pairs); free(p->near_start); free(p->near_count);
    free(p->far_count); free(p->far_rows);
    free(p->far_hax_gxr_v); free(p->far_hay_gyr_v);
    free(p->col_sub_u_v); free(p->col_sub_v_v);
    free(p->base_R_v); free(p->base_w_stat_v); free(p->base_c0_v); free(p->base_rn_v);
    free(p);
}

static PSPOpenScreenCQPlan * _Nullable oscq_plan_create_internal(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPanel3D * _Nullable panels_in,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 * _Nullable receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m,
    bool build_operator,
    bool build_radiation
) {
    if (!cfg || !sources || source_count < 1 || panel_count < 0) {
        return NULL;
    }
    if (build_radiation && (!receivers || receiver_count < 1)) return NULL;
    if (panel_count > 0 && !panels_in) return NULL;

    double const fs = (isfinite(cfg->sample_rate_hz) && cfg->sample_rate_hz > 0.0) ? cfg->sample_rate_hz : 48000.0;
    int32_t const fir_len = (cfg->fir_length <= 0)
        ? psp_open_screen_cq_recommended_fir_length(fs)
        : cfg->fir_length;
    if (fir_len < 64 || fir_len > 65536 || (fir_len & (fir_len - 1)) != 0) return NULL;

    vDSP_Length log2n = 0;
    while ((1 << log2n) < fir_len) log2n++;

    double const c0   = (isfinite(cfg->speed_of_sound_m_s) && cfg->speed_of_sound_m_s > 0.0) ? cfg->speed_of_sound_m_s : 343.0;
    double const rho0 = (isfinite(cfg->air_density_kg_m3) && cfg->air_density_kg_m3 > 0.0) ? cfg->air_density_kg_m3 : 1.204;
    double const t_fft = (double)fir_len / fs;
    double const sigma_lap = (isfinite(cfg->laplace_damping_s_inv) && cfg->laplace_damping_s_inv > 0.0)
        ? cfg->laplace_damping_s_inv
        : (1.5 / t_fft);
    double const k_imag_neg = sigma_lap / c0;

    PSPOpenScreenCQPlan *p = (PSPOpenScreenCQPlan *)calloc(1, sizeof(PSPOpenScreenCQPlan));
    if (!p) return NULL;

    int32_t const N = panel_count;
    int32_t const Z = source_count;
    int32_t const M = build_radiation ? receiver_count : 0;
    int32_t const N_VEC4 = (N + 3) / 4;
    int32_t const N_PAD  = N_VEC4 * 4;
    int32_t const n_bins = fir_len / 2 + 1;

    p->fs = fs;
    p->fir_len = fir_len;
    p->n_bins = n_bins;
    p->fft_log2n = log2n;
    p->c0 = c0;
    p->rho0 = rho0;
    p->sigma_lap = sigma_lap;
    p->k_imag_neg = k_imag_neg;
    p->baffle_cutoff_rad_s = (isfinite(cfg->baffle_cutoff_rad_s) && cfg->baffle_cutoff_rad_s > 0.0) ? cfg->baffle_cutoff_rad_s : 0.0;
    p->enclosure_closed_w = isfinite(cfg->enclosure_closed_weight) ? oscq_clampd(cfg->enclosure_closed_weight, 0.0, 1.0) : 0.0;
    p->enclosure_cutoff_rad_s = (isfinite(cfg->enclosure_cutoff_rad_s) && cfg->enclosure_cutoff_rad_s > 0.0)
        ? cfg->enclosure_cutoff_rad_s
        : (2.0 * M_PI * 520.0);
    p->enclosure_lp_scale = (isfinite(cfg->enclosure_lp_scale) && cfg->enclosure_lp_scale > 0.0) ? cfg->enclosure_lp_scale : 0.52;
    p->panel_count = N;
    p->panel_vec4 = N_VEC4;
    p->panel_pad = N_PAD;
    p->source_count = Z;
    p->receiver_count = M;

    p->sources       = (simd_double3 *)calloc((size_t)Z, sizeof(simd_double3));
    p->active_bins   = (int32_t *)calloc((size_t)n_bins, sizeof(int32_t));
    p->active_k_real = (double *)calloc((size_t)n_bins, sizeof(double));
    p->active_aa_win = (double *)calloc((size_t)n_bins, sizeof(double));
    if (!p->sources || !p->active_bins || !p->active_k_real || !p->active_aa_win) {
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
        if (!p->receivers || !p->dR_rim || !p->R_dir_zm || !p->p_free_amp_zm || !p->rim_damp_zm || !p->max_r_lid) {
            psp_open_screen_cq_plan_destroy(p);
            return NULL;
        }
        memcpy(p->receivers, receivers, (size_t)M * sizeof(simd_double3));
    }

    double const f_nyq = 0.5 * fs;
    double const f_max = (isfinite(cfg->max_frequency_hz) && cfg->max_frequency_hz > 0.0)
        ? fmin(cfg->max_frequency_hz, f_nyq)
        : f_nyq;
    double const f_aa_lo = 0.85 * f_max;
    int32_t act_cnt = 0;
    for (int32_t bin = 0; bin < n_bins; ++bin) {
        double const freq = ((double)bin * fs) / (double)fir_len;
        double aa_win = 1.0;
        if (bin == n_bins - 1 || freq >= f_max) {
            aa_win = 0.0;
        } else if (freq > f_aa_lo) {
            aa_win = 0.5 * (1.0 + cospi((freq - f_aa_lo) / fmax(1.0e-9, f_max - f_aa_lo)));
        }
        if (aa_win <= 0.0) continue;
        p->active_bins[act_cnt] = bin;
        p->active_k_real[act_cnt] = (2.0 * M_PI * freq) / c0;
        p->active_aa_win[act_cnt] = aa_win;
        act_cnt++;
    }
    p->active_bin_count = act_cnt;

    if (build_radiation) {
        double min_dist = DBL_MAX;
        for (int32_t z = 0; z < Z; ++z) {
            for (int32_t ch = 0; ch < M; ++ch) {
                size_t const idx = (size_t)z * (size_t)M + (size_t)ch;
                double const det = (rim_detour_m != NULL && isfinite(rim_detour_m[idx])) ? fmax(0.0, rim_detour_m[idx]) : 0.0;
                double const d = simd_distance(sources[z], receivers[ch]);
                if (d < min_dist) min_dist = d;
                double const r_dir = fmax(0.05, d);
                p->dR_rim[idx] = det;
                p->R_dir_zm[idx] = r_dir;
                p->p_free_amp_zm[idx] = (rho0 / (4.0 * M_PI * r_dir)) * exp(-k_imag_neg * r_dir);
                p->rim_damp_zm[idx] = exp(-k_imag_neg * det);
                p->max_r_lid[idx] = d + det;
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
    p->panels = (OSCQPanel3D *)calloc((size_t)N, sizeof(OSCQPanel3D));
    p->R_pz   = (double *)oscq_aligned_calloc32(zn_pad, sizeof(double));
    if (!p->panels || !p->R_pz) {
        psp_open_screen_cq_plan_destroy(p);
        return NULL;
    }

    if (build_radiation) {
        p->rad_quad = (OSCQRadQuad *)oscq_aligned_calloc32(zm_cnt * (size_t)N, sizeof(OSCQRadQuad));
        if (!p->rad_quad) {
            psp_open_screen_cq_plan_destroy(p);
            return NULL;
        }
    }

    if (build_operator) {
        p->exp_pos_ki_pz    = (double *)oscq_aligned_calloc32(zn_pad, sizeof(double));
        p->exp_neg_ki_pz    = (double *)oscq_aligned_calloc32(zn_pad, sizeof(double));
        p->rn_pz            = (double *)calloc(zn_pad, sizeof(double));
        p->g_inc_x          = (double *)calloc(zn_pad, sizeof(double));
        p->g_inc_y          = (double *)calloc(zn_pad, sizeof(double));
        p->sin_inc          = (double *)calloc(zn_pad, sizeof(double));
        p->diag_r           = (double *)oscq_aligned_calloc32((size_t)N * OSCQ_DIAG_GL_ORDER, sizeof(double));
        p->diag_w_damp_v    = (simd_double4 *)oscq_aligned_calloc32((size_t)N * OSCQ_DIAG_VEC4, sizeof(simd_double4));
        p->diag_exp_neg_kia = (double *)calloc((size_t)N, sizeof(double));
        p->near_start       = (int32_t *)calloc((size_t)N, sizeof(int32_t));
        p->near_count       = (int32_t *)calloc((size_t)N, sizeof(int32_t));
        p->far_count        = (int32_t *)calloc((size_t)N, sizeof(int32_t));
        p->far_rows         = (int32_t *)calloc((size_t)N * (size_t)N_PAD, sizeof(int32_t));
        p->far_hax_gxr_v    = (simd_double4 *)oscq_aligned_calloc32((size_t)N * (size_t)N_VEC4, sizeof(simd_double4));
        p->far_hay_gyr_v    = (simd_double4 *)oscq_aligned_calloc32((size_t)N * (size_t)N_VEC4, sizeof(simd_double4));
        p->col_sub_u_v      = (simd_double4 *)oscq_aligned_calloc32((size_t)N * OSCQ_SUB_VEC4, sizeof(simd_double4));
        p->col_sub_v_v      = (simd_double4 *)oscq_aligned_calloc32((size_t)N * OSCQ_SUB_VEC4, sizeof(simd_double4));
        p->base_R_v         = (simd_double4 *)oscq_aligned_calloc32((size_t)N * (size_t)N_VEC4, sizeof(simd_double4));
        p->base_w_stat_v    = (simd_double4 *)oscq_aligned_calloc32((size_t)N * (size_t)N_VEC4, sizeof(simd_double4));
        p->base_c0_v        = (simd_double4 *)oscq_aligned_calloc32((size_t)N * (size_t)N_VEC4, sizeof(simd_double4));
        p->base_rn_v        = (simd_double4 *)oscq_aligned_calloc32((size_t)N * (size_t)N_VEC4, sizeof(simd_double4));

        if (!p->exp_pos_ki_pz || !p->exp_neg_ki_pz || !p->rn_pz ||
            !p->g_inc_x || !p->g_inc_y || !p->sin_inc || !p->diag_r ||
            !p->diag_w_damp_v || !p->diag_exp_neg_kia || !p->near_start || !p->near_count ||
            !p->far_count || !p->far_rows || !p->far_hax_gxr_v || !p->far_hay_gyr_v ||
            !p->col_sub_u_v || !p->col_sub_v_v || !p->base_R_v || !p->base_w_stat_v ||
            !p->base_c0_v || !p->base_rn_v) {
            psp_open_screen_cq_plan_destroy(p);
            return NULL;
        }
    }

    for (int32_t e = 0; e < N; ++e) {
        const PSPOpenScreenPanel3D *src_p = &panels_in[e];
        double const n_len2 = simd_length_squared(src_p->normal);
        simd_double3 const n = (n_len2 > 1.0e-24) ? (src_p->normal / sqrt(n_len2)) : (simd_double3){0.0, 0.0, 1.0};
        simd_double3 tx_raw = src_p->tangent_x - simd_dot(src_p->tangent_x, n) * n;
        if (simd_length_squared(tx_raw) <= 1.0e-18) {
            simd_double3 const ref = (fabs(n.z) < 0.9) ? (simd_double3){0.0, 0.0, 1.0} : (simd_double3){1.0, 0.0, 0.0};
            tx_raw = simd_cross(ref, n);
        }
        simd_double3 const tx = simd_normalize(tx_raw);
        simd_double3 ty_raw = src_p->tangent_y - simd_dot(src_p->tangent_y, n) * n - simd_dot(src_p->tangent_y, tx) * tx;
        simd_double3 const ty = (simd_length_squared(ty_raw) > 1.0e-18) ? simd_normalize(ty_raw) : simd_cross(n, tx);

        double const ax = fmax(1.0e-3, src_p->span_x);
        double const ay = fmax(1.0e-3, src_p->span_y);
        double const area = ax * ay;
        double const aspect_scale = sqrt((2.0 * ax * ay) / (ax * ax + ay * ay));
        double const a_eq = sqrt(area / M_PI) * aspect_scale;
        double const max_side = fmax(ax, ay);
        double const min_side = fmax(1.0e-4, fmin(ax, ay));
        bool const high_aspect = (max_side > 1.35 * min_side);

        p->panels[e] = (OSCQPanel3D){
            .pos = src_p->center,
            .tx = tx,
            .ty = ty,
            .n = n,
            .ax = ax,
            .ay = ay,
            .area = area,
            .a_eq = a_eq,
            .compliance = isfinite(src_p->compliance) ? fmax(0.0, src_p->compliance) : 0.0,
            .inner_gate = isfinite(src_p->inner_gate) ? oscq_clampd(src_p->inner_gate, 0.0, 1.0) : 1.0,
            .near_thresh = high_aspect ? (2.2 * max_side) : -1.0
        };
    }

    for (int32_t z = 0; z < Z; ++z) {
        simd_double3 const vz = sources[z];
        size_t const z_base = (size_t)z * (size_t)N_PAD;
        for (int32_t e = 0; e < N; ++e) {
            const OSCQPanel3D *pan = &p->panels[e];
            simd_double3 const d = pan->pos - vz;
            double const r_c = fmax(1.0e-3, simd_length(d));
            p->R_pz[z_base + e] = r_c;
            if (build_operator) {
                double const e_pos = exp(k_imag_neg * r_c);
                p->exp_pos_ki_pz[z_base + e] = e_pos;
                p->exp_neg_ki_pz[z_base + e] = 1.0 / e_pos;
                p->rn_pz[z_base + e] = simd_dot(d, pan->n);
                double const gx = simd_dot(d, pan->tx) / r_c;
                double const gy = simd_dot(d, pan->ty) / r_c;
                p->g_inc_x[z_base + e] = gx;
                p->g_inc_y[z_base + e] = gy;
                p->sin_inc[z_base + e] = fmin(hypot(gx, gy), 0x1.fd6efe4c9b8a5p-1);
            }
        }
    }

    if (build_radiation) {
        double gl5_t[OSCQ_GL2D_ORDER], gl5_w[OSCQ_GL2D_ORDER];
        PSPJohnstonSinh1DMapHook const sinh_hook = oscq_resolve_sinh_hook();
        if (!sinh_hook || !psp_ksp_gauss_legendre_rule(OSCQ_GL2D_ORDER, gl5_t, gl5_w)) {
            psp_open_screen_cq_plan_destroy(p);
            return NULL;
        }
        simd_double2 pts_2d[OSCQ_GL2D_PTS];
        double w_2d[OSCQ_GL2D_PTS], du_2d[OSCQ_GL2D_PTS], dv_2d[OSCQ_GL2D_PTS];

        for (int32_t z = 0; z < Z; ++z) {
            simd_double3 const vz = sources[z];
            size_t const z_base = (size_t)z * (size_t)N_PAD;
            for (int32_t ch = 0; ch < M; ++ch) {
                simd_double3 const vm = receivers[ch];
                size_t const zm_idx = (size_t)z * (size_t)M + (size_t)ch;
                double max_path = p->max_r_lid[zm_idx];

                for (int32_t e = 0; e < N; ++e) {
                    const OSCQPanel3D *pan = &p->panels[e];
                    double const r_c = p->R_pz[z_base + e];
                    simd_double3 const rel_m = vm - pan->pos;
                    simd_double3 const rel_s = vz - pan->pos;
                    double const h_m = fmax(0.02, fabs(simd_dot(rel_m, pan->n)));
                    double const h_s = fmax(0.02, fabs(simd_dot(rel_s, pan->n)));

                    simd_double2 const p_s = {simd_dot(rel_s, pan->tx), simd_dot(rel_s, pan->ty)};
                    simd_double2 const p_m = {simd_dot(rel_m, pan->tx), simd_dot(rel_m, pan->ty)};
                    simd_double2 const proj = (h_m * p_s + h_s * p_m) / (h_s + h_m);
                    double const h_eff = fmax(0.02, (h_s * h_m) / (h_s + h_m));

                    oscq_build_sinh_2d_gl5(gl5_t, gl5_w, sinh_hook, pan->ax, pan->ay, proj, h_eff, pts_2d, w_2d, du_2d, dv_2d);

                    OSCQRadQuad *rq = &p->rad_quad[zm_idx * (size_t)N + (size_t)e];
                    double w_in = 0.0;
                    double const cos_m = simd_dot(rel_m, pan->n) / fmax(1.0e-3, simd_length(rel_m));
                    double const cos_s = simd_dot(rel_s, pan->n) / fmax(1.0e-3, simd_length(rel_s));
                    if (cos_m < 0.0 && cos_s < 0.0 && pan->inner_gate > 0.0) {
                        w_in = pan->inner_gate * oscq_smoothstep(0.005, 0.08, (-cos_m) * (-cos_s));
                    }
                    rq->inner_weight = w_in;

                    double r_tot_s[OSCQ_GL2D_VEC4 * 4] __attribute__((aligned(32))) = {0};
                    double r_mic_s[OSCQ_GL2D_VEC4 * 4] __attribute__((aligned(32))) = {0};
                    double rm_re_s[OSCQ_GL2D_VEC4 * 4] __attribute__((aligned(32))) = {0};
                    double gx_s[OSCQ_GL2D_VEC4 * 4]    __attribute__((aligned(32))) = {0};
                    double gy_s[OSCQ_GL2D_VEC4 * 4]    __attribute__((aligned(32))) = {0};
                    double bd_s[OSCQ_GL2D_VEC4 * 4]    __attribute__((aligned(32))) = {0};
                    double neg_ki_s[OSCQ_GL2D_PTS];
                    double damp_s[OSCQ_GL2D_PTS];

                    double pan_max_r = 0.0;
                    for (int q = 0; q < OSCQ_GL2D_PTS; ++q) {
                        simd_double3 const v_sp = pan->pos + pts_2d[q].x * pan->tx + pts_2d[q].y * pan->ty;
                        simd_double3 const d_src = v_sp - vz;
                        simd_double3 const d_mic = vm - v_sp;
                        double const R_s = fmax(0.01, simd_length(d_src));
                        double const R_m2 = fmax(1.0e-4, simd_length_squared(d_mic));
                        double const R_m = sqrt(R_m2);
                        double const tot_gx = simd_dot(d_src, pan->tx) / R_s - simd_dot(d_mic, pan->tx) / R_m;
                        double const tot_gy = simd_dot(d_src, pan->ty) / R_s - simd_dot(d_mic, pan->ty) / R_m;
                        double const r_tot = R_s + R_m;
                        if (r_tot > pan_max_r) pan_max_r = r_tot;

                        double const sph_shape = r_c / R_s;
                        r_tot_s[q] = r_tot;
                        r_mic_s[q] = R_m;
                        rm_re_s[q] = 1.0 + k_imag_neg * R_m;
                        gx_s[q]    = 0.5 * tot_gx * du_2d[q];
                        gy_s[q]    = 0.5 * tot_gy * dv_2d[q];
                        bd_s[q]    = sph_shape * w_2d[q] * simd_dot(d_mic, pan->n) / (4.0 * M_PI * R_m2 * R_m);
                        neg_ki_s[q]= -k_imag_neg * r_tot;
                    }
                    int const n_gl = OSCQ_GL2D_PTS;
                    vvexp(damp_s, neg_ki_s, &n_gl);
                    vDSP_vmulD(bd_s, 1, damp_s, 1, bd_s, 1, OSCQ_GL2D_PTS);

                    memcpy(rq->r_tot_v,       r_tot_s, sizeof(r_tot_s));
                    memcpy(rq->r_mic_v,       r_mic_s, sizeof(r_mic_s));
                    memcpy(rq->rm_re_v,       rm_re_s, sizeof(rm_re_s));
                    memcpy(rq->gx_sub_v,      gx_s,    sizeof(gx_s));
                    memcpy(rq->gy_sub_v,      gy_s,    sizeof(gy_s));
                    memcpy(rq->base_damped_v, bd_s,    sizeof(bd_s));
                    rq->max_r_tot = pan_max_r;
                    if (pan_max_r > max_path) max_path = pan_max_r;
                }
                p->max_r_lid[zm_idx] = max_path;
            }
        }
    }

    if (!build_operator) {
        return p;
    }

    double gl12_t[OSCQ_DIAG_GL_ORDER], gl12_w[OSCQ_DIAG_GL_ORDER];
    if (!psp_ksp_gauss_legendre_rule(OSCQ_DIAG_GL_ORDER, gl12_t, gl12_w)) {
        psp_open_screen_cq_plan_destroy(p);
        return NULL;
    }

    for (int32_t col = 0; col < N; ++col) {
        double const a_eq = p->panels[col].a_eq;
        double const half_a = 0.5 * a_eq;
        p->diag_exp_neg_kia[col] = exp(-k_imag_neg * a_eq);
        double wd_s[OSCQ_DIAG_GL_ORDER] __attribute__((aligned(32)));
        double neg_kir[OSCQ_DIAG_GL_ORDER];
        double *dr_row = p->diag_r + (size_t)col * OSCQ_DIAG_GL_ORDER;
        for (int q = 0; q < OSCQ_DIAG_GL_ORDER; ++q) {
            double const r = half_a * (gl12_t[q] + 1.0);
            dr_row[q] = r;
            neg_kir[q] = -k_imag_neg * r;
        }
        int const n_dgl = OSCQ_DIAG_GL_ORDER;
        vvexp(wd_s, neg_kir, &n_dgl);
        for (int q = 0; q < OSCQ_DIAG_GL_ORDER; ++q) {
            wd_s[q] *= half_a * gl12_w[q];
        }
        memcpy(p->diag_w_damp_v + (size_t)col * OSCQ_DIAG_VEC4, wd_s, sizeof(wd_s));
    }

    int32_t near_cap = 0;
    for (int32_t col = 0; col < N; ++col) {
        double const thresh = p->panels[col].near_thresh;
        if (thresh <= 0.0) continue;
        simd_double3 const pc_pos = p->panels[col].pos;
        for (int32_t row = 0; row < N; ++row) {
            if (row == col) continue;
            if (fmax(1.0e-3, simd_distance(p->panels[row].pos, pc_pos)) < thresh) near_cap++;
        }
    }
    if (near_cap > 0) {
        p->near_pairs = (OSCQNearPairSIMD *)oscq_aligned_calloc32((size_t)near_cap, sizeof(OSCQNearPairSIMD));
        if (!p->near_pairs) {
            psp_open_screen_cq_plan_destroy(p);
            return NULL;
        }
    }

    double *R_col_s      = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    double *w_stat_col_s = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    double *c0_col_s     = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    double *rn_col_s     = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    double *fgx_s        = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    double *fgy_s        = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
    if (!R_col_s || !w_stat_col_s || !c0_col_s || !rn_col_s || !fgx_s || !fgy_s) {
        free(R_col_s); free(w_stat_col_s); free(c0_col_s); free(rn_col_s); free(fgx_s); free(fgy_s);
        psp_open_screen_cq_plan_destroy(p);
        return NULL;
    }

    int32_t total_near = 0;
    for (int32_t col = 0; col < N; ++col) {
        const OSCQPanel3D *pc = &p->panels[col];
        double const thresh = pc->near_thresh;
        double const sub_ax = pc->ax / (double)OSCQ_SUB_NX;
        double const sub_ay = pc->ay / (double)OSCQ_SUB_NY;
        double const sub_area = pc->area / (double)OSCQ_SUB_PTS;

        double u_s[OSCQ_SUB_VEC4 * 4] __attribute__((aligned(32))) = {0};
        double v_s[OSCQ_SUB_VEC4 * 4] __attribute__((aligned(32))) = {0};
        for (int ix = 0, q = 0; ix < OSCQ_SUB_NX; ++ix) {
            double const u = ((double)ix - 1.0) * sub_ax;
            for (int iy = 0; iy < OSCQ_SUB_NY; ++iy, ++q) {
                u_s[q] = u;
                v_s[q] = ((double)iy - 1.0) * sub_ay;
            }
        }
        memcpy(p->col_sub_u_v + (size_t)col * OSCQ_SUB_VEC4, u_s, sizeof(u_s));
        memcpy(p->col_sub_v_v + (size_t)col * OSCQ_SUB_VEC4, v_s, sizeof(v_s));

        memset(R_col_s,      0, (size_t)N_PAD * sizeof(double));
        memset(w_stat_col_s, 0, (size_t)N_PAD * sizeof(double));
        memset(c0_col_s,     0, (size_t)N_PAD * sizeof(double));
        memset(rn_col_s,     0, (size_t)N_PAD * sizeof(double));
        memset(fgx_s,        0, (size_t)N_PAD * sizeof(double));
        memset(fgy_s,        0, (size_t)N_PAD * sizeof(double));

        p->near_start[col] = total_near;
        int32_t fcnt = 0;
        int32_t *far_row_col = p->far_rows + (size_t)col * (size_t)N_PAD;

        for (int32_t row = 0; row < N; ++row) {
            if (row == col) continue;
            const OSCQPanel3D *pr = &p->panels[row];
            simd_double3 const r_vec = pr->pos - pc->pos;
            double const R = fmax(1.0e-3, simd_length(r_vec));
            double const inv_R = simd_recip(R);
            simd_double3 const r_hat = r_vec * inv_R;
            double const ndot = simd_dot(pr->n, pc->n);
            double const rn_prod = simd_dot(r_hat, pr->n) * simd_dot(r_hat, pc->n);
            simd_double3 const dp = -r_vec;
            double const gxr = simd_dot(dp, pc->tx) * inv_R;
            double const gyr = simd_dot(dp, pc->ty) * inv_R;

            R_col_s[row]      = R;
            w_stat_col_s[row] = -k_imag_neg * R;
            c0_col_s[row]     = fma(-3.0, rn_prod, ndot);
            rn_col_s[row]     = rn_prod;

            if (thresh > 0.0 && R < thresh) {
                OSCQNearPairSIMD *np = &p->near_pairs[total_near++];
                np->row = row;
                double rq_s[OSCQ_SUB_VEC4 * 4]  __attribute__((aligned(32))) = {0};
                double ws_s[OSCQ_SUB_VEC4 * 4]  __attribute__((aligned(32))) = {0};
                double c0_s[OSCQ_SUB_VEC4 * 4]  __attribute__((aligned(32))) = {0};
                double rn_s[OSCQ_SUB_VEC4 * 4]  __attribute__((aligned(32))) = {0};
                double hgx_s[OSCQ_SUB_VEC4 * 4] __attribute__((aligned(32))) = {0};
                double hgy_s[OSCQ_SUB_VEC4 * 4] __attribute__((aligned(32))) = {0};

                for (int q = 0; q < OSCQ_SUB_PTS; ++q) {
                    simd_double3 const y_pt = pc->pos + u_s[q] * pc->tx + v_s[q] * pc->ty;
                    simd_double3 const rv = pr->pos - y_pt;
                    double const rq = fmax(1.0e-3, simd_length(rv));
                    double const inv_rq = simd_recip(rq);
                    simd_double3 const rh = rv * inv_rq;
                    simd_double3 const dpq = -rv;
                    double const rnq = simd_dot(rh, pr->n) * simd_dot(rh, pc->n);
                    rq_s[q]  = rq;
                    ws_s[q]  = -k_imag_neg * rq;
                    c0_s[q]  = fma(-3.0, rnq, ndot);
                    rn_s[q]  = rnq;
                    hgx_s[q] = 0.5 * sub_ax * (simd_dot(dpq, pc->tx) * inv_rq);
                    hgy_s[q] = 0.5 * sub_ay * (simd_dot(dpq, pc->ty) * inv_rq);
                }
                int const n_sub = OSCQ_SUB_PTS;
                vvexp(ws_s, ws_s, &n_sub);
                for (int q = 0; q < OSCQ_SUB_PTS; ++q) {
                    double const inv_rq = simd_recip(rq_s[q]);
                    ws_s[q] *= (sub_area * (1.0 / (4.0 * M_PI))) * (inv_rq * inv_rq * inv_rq);
                }
                memcpy(np->r_v,        rq_s,  sizeof(rq_s));
                memcpy(np->w_static_v, ws_s,  sizeof(ws_s));
                memcpy(np->c0_v,       c0_s,  sizeof(c0_s));
                memcpy(np->rn_v,       rn_s,  sizeof(rn_s));
                memcpy(np->hax_gxr_v,  hgx_s, sizeof(hgx_s));
                memcpy(np->hay_gyr_v,  hgy_s, sizeof(hgy_s));
            } else {
                far_row_col[fcnt] = row;
                fgx_s[fcnt] = 0.5 * pc->ax * gxr;
                fgy_s[fcnt] = 0.5 * pc->ay * gyr;
                fcnt++;
            }
        }

        int const n_pan_i = N;
        vvexp(w_stat_col_s, w_stat_col_s, &n_pan_i);
        w_stat_col_s[col] = 0.0;
        double const area_4pi = pc->area * (1.0 / (4.0 * M_PI));
        for (int32_t row = 0; row < N; ++row) {
            if (row == col) continue;
            double const inv_R = simd_recip(R_col_s[row]);
            w_stat_col_s[row] *= area_4pi * (inv_R * inv_R * inv_R);
        }

        p->near_count[col] = total_near - p->near_start[col];
        p->far_count[col]  = fcnt;
        size_t const v_off = (size_t)col * (size_t)N_VEC4;
        size_t const v_bytes = (size_t)N_VEC4 * sizeof(simd_double4);
        memcpy(p->far_hax_gxr_v + v_off, fgx_s,        v_bytes);
        memcpy(p->far_hay_gyr_v + v_off, fgy_s,        v_bytes);
        memcpy(p->base_R_v      + v_off, R_col_s,      v_bytes);
        memcpy(p->base_w_stat_v + v_off, w_stat_col_s, v_bytes);
        memcpy(p->base_c0_v     + v_off, c0_col_s,     v_bytes);
        memcpy(p->base_rn_v     + v_off, rn_col_s,     v_bytes);
    }

    free(R_col_s); free(w_stat_col_s); free(c0_col_s); free(rn_col_s); free(fgx_s); free(fgy_s);
    p->total_near = total_near;
    return p;
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPanel3D * _Nullable panels_in,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
) {
    return oscq_plan_create_internal(
        cfg, panels_in, panel_count, sources, source_count,
        receivers, receiver_count, rim_detour_m, true, true
    );
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_operator_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPanel3D * _Nullable panels_in,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count
) {
    return oscq_plan_create_internal(
        cfg, panels_in, panel_count, sources, source_count,
        NULL, 0, NULL, true, false
    );
}

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_radiation_plan_create(
    const PSPOpenScreenCQConfig *cfg,
    const PSPOpenScreenPanel3D * _Nullable panels_in,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
) {
    return oscq_plan_create_internal(
        cfg, panels_in, panel_count, sources, source_count,
        receivers, receiver_count, rim_detour_m, false, true
    );
}

int32_t psp_open_screen_cq_plan_fir_length(const PSPOpenScreenCQPlan *p)       { return p ? p->fir_len : 0; }
int32_t psp_open_screen_cq_plan_panel_count(const PSPOpenScreenCQPlan *p)      { return p ? p->panel_count : 0; }
int32_t psp_open_screen_cq_plan_source_count(const PSPOpenScreenCQPlan *p)     { return p ? p->source_count : 0; }
int32_t psp_open_screen_cq_plan_receiver_count(const PSPOpenScreenCQPlan *p)   { return p ? p->receiver_count : 0; }
int32_t psp_open_screen_cq_plan_active_bin_count(const PSPOpenScreenCQPlan *p) { return p ? p->active_bin_count : 0; }
double  psp_open_screen_cq_plan_advance_seconds(const PSPOpenScreenCQPlan *p)  { return p ? p->advance_sec : 0.0; }
double  psp_open_screen_cq_plan_laplace_damping(const PSPOpenScreenCQPlan *p)  { return p ? p->sigma_lap : 0.0; }
double  psp_open_screen_cq_plan_k_imag_neg(const PSPOpenScreenCQPlan *p)       { return p ? p->k_imag_neg : 0.0; }
const double *psp_open_screen_cq_plan_active_k_real(const PSPOpenScreenCQPlan *p) { return p->active_k_real; }

void psp_open_screen_cq_plan_export_gpu_geometry(
    const PSPOpenScreenCQPlan *p,
    float *out_panels_f32,
    float *out_source_inc_f32
) {
    if (!p || p->panel_count <= 0) return;
    int32_t const N = p->panel_count;
    int32_t const Z = p->source_count;
    int32_t const N_PAD = p->panel_pad;
    for (int32_t e = 0; e < N; ++e) {
        const OSCQPanel3D *pan = &p->panels[e];
        float *dst = out_panels_f32 + (size_t)e * 16u;
        dst[0]  = (float)pan->pos.x;  dst[1]  = (float)pan->pos.y;  dst[2]  = (float)pan->pos.z;  dst[3]  = (float)pan->ax;
        dst[4]  = (float)pan->tx.x;   dst[5]  = (float)pan->tx.y;   dst[6]  = (float)pan->tx.z;   dst[7]  = (float)pan->ay;
        dst[8]  = (float)pan->ty.x;   dst[9]  = (float)pan->ty.y;   dst[10] = (float)pan->ty.z;   dst[11] = (float)pan->area;
        dst[12] = (float)pan->n.x;    dst[13] = (float)pan->n.y;    dst[14] = (float)pan->n.z;    dst[15] = (float)pan->near_thresh;
    }
    for (int32_t z = 0; z < Z; ++z) {
        size_t const z_pad = (size_t)z * (size_t)N_PAD;
        float *dst_z = out_source_inc_f32 + (size_t)z * (size_t)N * 2u;
        for (int32_t e = 0; e < N; ++e) {
            dst_z[2 * e + 0] = (float)p->g_inc_x[z_pad + e];
            dst_z[2 * e + 1] = (float)p->g_inc_y[z_pad + e];
        }
    }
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
    if (!p || p->panel_count <= 0 || batch_bin_count <= 0) return;
    int32_t const N = p->panel_count;
    int32_t const N_VEC4 = p->panel_vec4;
    int32_t const N_PAD  = p->panel_pad;
    int32_t const Z = p->source_count;
    double const k_imag_neg = p->k_imag_neg;
    double const rho_4pi = p->rho0 * (1.0 / (4.0 * M_PI));

    dispatch_apply((size_t)batch_bin_count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b_loc) {
        int32_t const a_idx = active_offset + (int32_t)b_loc;
        if (a_idx < 0 || a_idx >= p->active_bin_count) return;
        double const k_real = p->active_k_real[a_idx];
        double _Complex const k_c = k_real - I * k_imag_neg;
        simd_double4 const kr_v  = (simd_double4)k_real;
        simd_double4 const nkr_v = (simd_double4)(-k_real);

        simd_double4 *diag_w_re = (simd_double4 *)oscq_aligned_calloc32((size_t)N * OSCQ_DIAG_VEC4, sizeof(simd_double4));
        simd_double4 *diag_w_im = (simd_double4 *)oscq_aligned_calloc32((size_t)N * OSCQ_DIAG_VEC4, sizeof(simd_double4));
        double _Complex *diag_exp_a = (double _Complex *)calloc((size_t)N, sizeof(double _Complex));
        double *sin_pz = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
        double *cos_pz = (double *)oscq_aligned_calloc32((size_t)N_PAD, sizeof(double));
        if (!diag_w_re || !diag_w_im || !diag_exp_a || !sin_pz || !cos_pz) {
            free(diag_w_re); free(diag_w_im); free(diag_exp_a); free(sin_pz); free(cos_pz);
            return;
        }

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
        }

        for (int32_t z = 0; z < Z; ++z) {
            size_t const z_pad = (size_t)z * (size_t)N_PAD;
            const simd_double4 *rpz_v = (const simd_double4 *)(p->R_pz + z_pad);
            for (int b = 0; b < N_VEC4; ++b) {
                oscq_sincos_d4(kr_v * rpz_v[b], (simd_double4 *)sin_pz + b, (simd_double4 *)cos_pz + b);
            }

            size_t const sys_base = ((size_t)b_loc * (size_t)Z + (size_t)z) * (size_t)N;
            for (int32_t col = 0; col < N; ++col) {
                const OSCQPanel3D *pan = &p->panels[col];
                double _Complex const epos = p->exp_pos_ki_pz[z_pad + col] * (cos_pz[col] + I * sin_pz[col]);
                double _Complex const eneg = p->exp_neg_ki_pz[z_pad + col] * (cos_pz[col] - I * sin_pz[col]);
                double _Complex const diag = oscq_exact_oblique_disk_diag(
                    k_c, k_real, p->sin_inc[z_pad + col], pan->a_eq,
                    diag_exp_a[col], p->diag_r + (size_t)col * OSCQ_DIAG_GL_ORDER,
                    diag_w_re + (size_t)col * OSCQ_DIAG_VEC4,
                    diag_w_im + (size_t)col * OSCQ_DIAG_VEC4
                ) - pan->compliance;
                double _Complex const inv_d = 1.0 / diag;

                double const r_col = p->R_pz[z_pad + col];
                double _Complex const rhs = rho_4pi * (p->rn_pz[z_pad + col] / (r_col * r_col * r_col))
                                          * (1.0 + I * k_c * r_col);
                double _Complex const hat_rhs = eneg * rhs;

                out_diag[sys_base + col]     = (DSPDoubleComplex){creal(diag),    cimag(diag)};
                out_inv_diag[sys_base + col] = (DSPDoubleComplex){creal(inv_d),   cimag(inv_d)};
                out_hat_rhs[sys_base + col]  = (DSPDoubleComplex){creal(hat_rhs), cimag(hat_rhs)};
                out_epos[sys_base + col]     = (DSPDoubleComplex){creal(epos),    cimag(epos)};
            }
        }

        free(diag_w_re); free(diag_w_im); free(diag_exp_a); free(sin_pz); free(cos_pz);
    });
}

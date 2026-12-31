//
//  psp_open_screen_cq_quad.c
//  MUTE — Patch-Averaged Incident RHS, Row-Grouped CSR Near-Singular Pools,
//         Generalized Radiation Pools, and Aliasing-Free GL <-> Filon-Midpoint Evaluators
//
#include "psp_open_screen_cq_priv.h"
#include <float.h>

bool oscq_build_rhs_and_near_pools(PSPOpenScreenCQPlan *p) {
    int32_t const N = p->panel_count;
    int32_t const Z = p->source_count;
    if (N <= 0) return true;

    PSPJohnstonSinh1DMapHook const sinh_hook = oscq_resolve_sinh_hook();
    if (!sinh_hook) return false;

    double const neg_ln_tol = p->neg_ln_tol;
    double const k_max = p->k_max_real;
    double const ki = p->k_imag_neg;
    double const rho_4pi = p->rho0 / (4.0 * M_PI);

    // 1) Patch-Averaged Incident RHS Envelope Pool (`Z * N` slices; spherical incident phase extracted)
    int32_t const zn_cnt = Z * N;
    p->rhs_offset = (int32_t *)calloc((size_t)zn_cnt, sizeof(int32_t));
    p->rhs_vec4   = (int32_t *)calloc((size_t)zn_cnt, sizeof(int32_t));
    if (!p->rhs_offset || !p->rhs_vec4) return false;

    int32_t rhs_tot_v4 = 0;
    for (int32_t z = 0; z < Z; ++z) {
        simd_double3 const vz = p->sources[z];
        for (int32_t col = 0; col < N; ++col) {
            const OSCQPatch3D *pan = &p->patches[col];
            double xi0 = 0.0, eta0 = 0.0;
            double const d = oscq_patch_point_distance(pan, vz, &xi0, &eta0);
            int32_t const nu = oscq_build_1d_windowed_rule(sinh_hook, p->gl_nodes, p->gl_weights, -1.0, 1.0, d, pan->lu, xi0,  neg_ln_tol, 0.0, 12, NULL, NULL);
            int32_t const nv = oscq_build_1d_windowed_rule(sinh_hook, p->gl_nodes, p->gl_weights, -1.0, 1.0, d, pan->lv, eta0, neg_ln_tol, 0.0, 12, NULL, NULL);
            int32_t const v4 = (nu * nv + 3) / 4;
            int32_t const idx = z * N + col;
            p->rhs_offset[idx] = rhs_tot_v4;
            p->rhs_vec4[idx]   = v4;
            rhs_tot_v4 += v4;
        }
    }

    p->rhs_total_vec4 = rhs_tot_v4;
    if (rhs_tot_v4 > 0) {
        p->rhs_r_v      = (simd_double4 *)oscq_aligned_calloc32((size_t)rhs_tot_v4, sizeof(simd_double4));
        p->rhs_w_damp_v = (simd_double4 *)oscq_aligned_calloc32((size_t)rhs_tot_v4, sizeof(simd_double4));
        if (!p->rhs_r_v || !p->rhs_w_damp_v) return false;

        for (int32_t z = 0; z < Z; ++z) {
            simd_double3 const vz = p->sources[z];
            size_t const z_pad = (size_t)z * (size_t)p->panel_pad;
            for (int32_t col = 0; col < N; ++col) {
                const OSCQPatch3D *pan = &p->patches[col];
                double const r_c = p->R_pz[z_pad + col];

                double xi0 = 0.0, eta0 = 0.0;
                double const d = oscq_patch_point_distance(pan, vz, &xi0, &eta0);
                double u_n[OSCQ_MAX_1D_PTS], u_w[OSCQ_MAX_1D_PTS];
                double v_n[OSCQ_MAX_1D_PTS], v_w[OSCQ_MAX_1D_PTS];
                int32_t const nu = oscq_build_1d_windowed_rule(sinh_hook, p->gl_nodes, p->gl_weights, -1.0, 1.0, d, pan->lu, xi0,  neg_ln_tol, 0.0, 12, u_n, u_w);
                int32_t const nv = oscq_build_1d_windowed_rule(sinh_hook, p->gl_nodes, p->gl_weights, -1.0, 1.0, d, pan->lv, eta0, neg_ln_tol, 0.0, 12, v_n, v_w);

                int32_t const idx  = z * N + col;
                int32_t const off4 = p->rhs_offset[idx];
                int32_t const cap  = p->rhs_vec4[idx] * 4;
                double *r_s  = (double *)(p->rhs_r_v      + off4);
                double *wd_s = (double *)(p->rhs_w_damp_v + off4);

                double const inv_area = 1.0 / pan->area;
                int32_t q = 0;
                for (int32_t iu = 0; iu < nu; ++iu) {
                    for (int32_t iv = 0; iv < nv; ++iv) {
                        double u_loc, v_loc, jac;
                        simd_double3 du_xi, dv_eta;
                        oscq_patch_eval_bilinear(pan, u_n[iu], v_n[iv], &u_loc, &v_loc, &jac, &du_xi, &dv_eta);
                        simd_double3 const y_pt = pan->pos + u_loc * pan->tx + v_loc * pan->ty;
                        simd_double3 const dv   = y_pt - vz;
                        double const rq = fmax(1.0e-9, simd_length(dv));
                        double const w_area = (u_w[iu] * v_w[iv] * jac) * inv_area;
                        r_s[q]  = rq;
                        wd_s[q] = rho_4pi * w_area * (simd_dot(dv, pan->n) / (rq * rq * rq)) * exp(-ki * (rq - r_c));
                        q++;
                    }
                }
                for (int32_t k = q; k < cap; ++k) {
                    r_s[k]  = 1.0;
                    wd_s[k] = 0.0;
                }
            }
        }
    }

    // 2) Row-Grouped CSR Near-Singular Pair Pool (`d < OSCQ_NEAR_RATIO_GATE * max(lu, lv)`) & GPU Bitmask
    int32_t const mask_words = p->mask_words;
    p->near_mask_u32  = (uint32_t *)calloc((size_t)N * (size_t)mask_words, sizeof(uint32_t));
    p->near_row_start = (int32_t *)calloc((size_t)(N + 1), sizeof(int32_t));
    if (!p->near_mask_u32 || !p->near_row_start) return false;

    double *max_gx = (double *)calloc((size_t)N, sizeof(double));
    double *max_gy = (double *)calloc((size_t)N, sizeof(double));
    if (!max_gx || !max_gy) { free(max_gx); free(max_gy); return false; }
    for (int32_t z = 0; z < Z; ++z) {
        size_t const z_pad = (size_t)z * (size_t)p->panel_pad;
        for (int32_t e = 0; e < N; ++e) {
            double const ax = fabs(p->g_inc_x[z_pad + e]);
            double const ay = fabs(p->g_inc_y[z_pad + e]);
            if (ax > max_gx[e]) max_gx[e] = ax;
            if (ay > max_gy[e]) max_gy[e] = ay;
        }
    }

    int32_t near_cnt = 0;
    int32_t far_cnt  = 0;
    for (int32_t row = 0; row < N; ++row) {
        p->near_mask_u32[(size_t)row * (size_t)mask_words + ((uint32_t)row >> 5u)] |= (1u << ((uint32_t)row & 31u));
        p->near_row_start[row] = near_cnt;
        simd_double3 const x_row = p->patches[row].pos;
        for (int32_t col = 0; col < N; ++col) {
            if (col == row) continue;
            const OSCQPatch3D *pc = &p->patches[col];
            double const d = oscq_patch_point_distance(pc, x_row, NULL, NULL);
            if (d < OSCQ_NEAR_RATIO_GATE * fmax(pc->lu, pc->lv)) {
                p->near_mask_u32[(size_t)row * (size_t)mask_words + ((uint32_t)col >> 5u)] |= (1u << ((uint32_t)col & 31u));
                near_cnt++;
            } else {
                far_cnt++;
            }
        }
    }
    p->near_row_start[N] = near_cnt;
    p->total_near        = near_cnt;
    p->far_pair_count    = far_cnt;

    if (near_cnt == 0) {
        free(max_gx); free(max_gy);
        return true;
    }

    p->near_pairs = (OSCQNearPairMeta *)calloc((size_t)near_cnt, sizeof(OSCQNearPairMeta));
    if (!p->near_pairs) { free(max_gx); free(max_gy); return false; }

    double const k_build = (p->k_near_build > 0.0) ? fmin(k_max, p->k_near_build) : k_max;
    int32_t near_tot_v4 = 0;
    int32_t p_idx = 0;
    for (int32_t row = 0; row < N; ++row) {
        simd_double3 const x_row = p->patches[row].pos;
        for (int32_t col = 0; col < N; ++col) {
            if (col == row) continue;
            const OSCQPatch3D *pc = &p->patches[col];
            double xi0 = 0.0, eta0 = 0.0;
            double const d = oscq_patch_point_distance(pc, x_row, &xi0, &eta0);
            if (d >= OSCQ_NEAR_RATIO_GATE * fmax(pc->lu, pc->lv)) continue;

            simd_double3 const rc_vec = x_row - pc->pos;
            double const rc_len = fmax(1.0e-6, simd_length(rc_vec));
            double const gamma_u = fmin(2.0, fabs(simd_dot(rc_vec, pc->tx)) / rc_len + max_gx[col] + 0.5 * pc->lu / fmax(d, 0.25 * pc->lu));
            double const gamma_v = fmin(2.0, fabs(simd_dot(rc_vec, pc->ty)) / rc_len + max_gy[col] + 0.5 * pc->lv / fmax(d, 0.25 * pc->lv));

            int32_t const nu = oscq_build_1d_windowed_rule(sinh_hook, p->gl_nodes, p->gl_weights, -1.0, 1.0, d, pc->lu, xi0,  neg_ln_tol, gamma_u * k_build, 16, NULL, NULL);
            int32_t const nv = oscq_build_1d_windowed_rule(sinh_hook, p->gl_nodes, p->gl_weights, -1.0, 1.0, d, pc->lv, eta0, neg_ln_tol, gamma_v * k_build, 16, NULL, NULL);
            int32_t const v4 = (nu * nv + 3) / 4;

            double const kr_u = (nu > 1) ? ((1.35 * (double)(nu - 1)) / fmax(1.0e-6, gamma_u * pc->lu)) : 1.0e9;
            double const kr_v = (nv > 1) ? ((1.35 * (double)(nv - 1)) / fmax(1.0e-6, gamma_v * pc->lv)) : 1.0e9;

            p->near_pairs[p_idx] = (OSCQNearPairMeta){
                .row = row,
                .col = col,
                .offset = near_tot_v4,
                .vec4_count = v4,
                .filon_offset = near_tot_v4 + v4,
                .k_res = fmin(kr_u, kr_v)
            };
            near_tot_v4 += v4 + 4;
            p_idx++;
        }
    }

    p->near_total_vec4 = near_tot_v4;
    p->near_r_v      = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));
    p->near_w_stat_v = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));
    p->near_c0_v     = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));
    p->near_rn_r2_v  = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));
    p->near_du_v     = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));
    p->near_dv_v     = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));
    p->near_hdu_v    = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));
    p->near_hdv_v    = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));
    p->near_gxr_v    = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));
    p->near_gyr_v    = (simd_double4 *)oscq_aligned_calloc32((size_t)near_tot_v4, sizeof(simd_double4));

    if (!p->near_r_v || !p->near_w_stat_v || !p->near_c0_v || !p->near_rn_r2_v ||
        !p->near_du_v || !p->near_dv_v || !p->near_hdu_v || !p->near_hdv_v ||
        !p->near_gxr_v || !p->near_gyr_v) {
        free(max_gx); free(max_gy);
        return false;
    }

    double const inv_4pi = 1.0 / (4.0 * M_PI);
    for (int32_t idx = 0; idx < near_cnt; ++idx) {
        const OSCQNearPairMeta *np = &p->near_pairs[idx];
        const OSCQPatch3D *pr = &p->patches[np->row];
        const OSCQPatch3D *pc = &p->patches[np->col];

        double xi0 = 0.0, eta0 = 0.0;
        double const d = oscq_patch_point_distance(pc, pr->pos, &xi0, &eta0);
        simd_double3 const rc_vec = pr->pos - pc->pos;
        double const rc_len = fmax(1.0e-6, simd_length(rc_vec));
        double const gamma_u = fmin(2.0, fabs(simd_dot(rc_vec, pc->tx)) / rc_len + max_gx[np->col] + 0.5 * pc->lu / fmax(d, 0.25 * pc->lu));
        double const gamma_v = fmin(2.0, fabs(simd_dot(rc_vec, pc->ty)) / rc_len + max_gy[np->col] + 0.5 * pc->lv / fmax(d, 0.25 * pc->lv));

        double u_n[OSCQ_MAX_1D_PTS], u_w[OSCQ_MAX_1D_PTS];
        double v_n[OSCQ_MAX_1D_PTS], v_w[OSCQ_MAX_1D_PTS];
        int32_t const nu = oscq_build_1d_windowed_rule(sinh_hook, p->gl_nodes, p->gl_weights, -1.0, 1.0, d, pc->lu, xi0,  neg_ln_tol, gamma_u * k_build, 16, u_n, u_w);
        int32_t const nv = oscq_build_1d_windowed_rule(sinh_hook, p->gl_nodes, p->gl_weights, -1.0, 1.0, d, pc->lv, eta0, neg_ln_tol, gamma_v * k_build, 16, v_n, v_w);

        double const ndot = simd_dot(pr->n, pc->n);

        // (a) Populate 3-window `[GL + JohnstonSinh + GL]` lanes
        {
            int32_t const off4 = np->offset;
            int32_t const cap  = np->vec4_count * 4;
            double *r_s   = (double *)(p->near_r_v      + off4);
            double *ws_s  = (double *)(p->near_w_stat_v + off4);
            double *c0_s  = (double *)(p->near_c0_v     + off4);
            double *rn2_s = (double *)(p->near_rn_r2_v  + off4);
            double *du_s  = (double *)(p->near_du_v     + off4);
            double *dv_s  = (double *)(p->near_dv_v     + off4);

            int32_t q = 0;
            for (int32_t iu = 0; iu < nu; ++iu) {
                for (int32_t iv = 0; iv < nv; ++iv) {
                    double u_loc, v_loc, jac;
                    simd_double3 du_xi, dv_eta;
                    oscq_patch_eval_bilinear(pc, u_n[iu], v_n[iv], &u_loc, &v_loc, &jac, &du_xi, &dv_eta);
                    simd_double3 const y_pt = pc->pos + u_loc * pc->tx + v_loc * pc->ty;
                    simd_double3 const rv   = pr->pos - y_pt;
                    double const rq = fmax(1.0e-9, simd_length(rv));
                    double const inv_rq = 1.0 / rq;
                    simd_double3 const rh = rv * inv_rq;
                    double const rnq = simd_dot(rh, pr->n) * simd_dot(rh, pc->n);
                    double const area_q = u_w[iu] * v_w[iv] * jac;

                    r_s[q]   = rq;
                    ws_s[q]  = (area_q * inv_4pi) * (inv_rq * inv_rq * inv_rq) * exp(-ki * rq);
                    c0_s[q]  = fma(-3.0, rnq, ndot);
                    rn2_s[q] = rnq * (rq * rq);
                    du_s[q]  = u_loc;
                    dv_s[q]  = v_loc;
                    q++;
                }
            }
            for (int32_t k = q; k < cap; ++k) {
                r_s[k]  = 1.0;
                ws_s[k] = 0.0;
            }
        }

        // (b) Populate contiguous 4x4 Filon-Midpoint lanes (`filon_offset`, 16 points = 4 vec4s)
        {
            int32_t const foff = np->filon_offset;
            double *r_s   = (double *)(p->near_r_v      + foff);
            double *ws_s  = (double *)(p->near_w_stat_v + foff);
            double *c0_s  = (double *)(p->near_c0_v     + foff);
            double *rn2_s = (double *)(p->near_rn_r2_v  + foff);
            double *du_s  = (double *)(p->near_du_v     + foff);
            double *dv_s  = (double *)(p->near_dv_v     + foff);
            double *hdu_s = (double *)(p->near_hdu_v    + foff);
            double *hdv_s = (double *)(p->near_hdv_v    + foff);
            double *gxr_s = (double *)(p->near_gxr_v    + foff);
            double *gyr_s = (double *)(p->near_gyr_v    + foff);

            int32_t q = 0;
            double const w_mid = 0.5;
            for (int32_t iu = 0; iu < 4; ++iu) {
                double const xi = -1.0 + 0.25 * (2.0 * (double)iu + 1.0);
                for (int32_t iv = 0; iv < 4; ++iv) {
                    double const eta = -1.0 + 0.25 * (2.0 * (double)iv + 1.0);
                    double u_loc, v_loc, jac;
                    simd_double3 du_xi, dv_eta;
                    oscq_patch_eval_bilinear(pc, xi, eta, &u_loc, &v_loc, &jac, &du_xi, &dv_eta);
                    simd_double3 const y_pt = pc->pos + u_loc * pc->tx + v_loc * pc->ty;
                    simd_double3 const rv   = pr->pos - y_pt;
                    double const rq = fmax(1.0e-9, simd_length(rv));
                    double const inv_rq = 1.0 / rq;
                    simd_double3 const rh = rv * inv_rq;
                    double const rnq = simd_dot(rh, pr->n) * simd_dot(rh, pc->n);
                    double const area_q = (w_mid * w_mid) * jac;

                    r_s[q]   = rq;
                    ws_s[q]  = (area_q * inv_4pi) * (inv_rq * inv_rq * inv_rq) * exp(-ki * rq);
                    c0_s[q]  = fma(-3.0, rnq, ndot);
                    rn2_s[q] = rnq * (rq * rq);
                    du_s[q]  = u_loc;
                    dv_s[q]  = v_loc;
                    hdu_s[q] = 0.5 * w_mid * simd_length(du_xi);
                    hdv_s[q] = 0.5 * w_mid * simd_length(dv_eta);
                    gxr_s[q] = -simd_dot(rh, pc->tx);
                    gyr_s[q] = -simd_dot(rh, pc->ty);
                    q++;
                }
            }
        }
    }

    free(max_gx);
    free(max_gy);
    return true;
}

bool oscq_build_radiation_pools(PSPOpenScreenCQPlan *p) {
    int32_t const N = p->panel_count;
    int32_t const Z = p->source_count;
    int32_t const M = p->receiver_count;
    if (N <= 0 || M <= 0) return true;

    PSPJohnstonSinh1DMapHook const sinh_hook = oscq_resolve_sinh_hook();
    if (!sinh_hook) return false;

    size_t const slice_cnt = (size_t)Z * (size_t)M * (size_t)N;
    p->rad_slices = (OSCQRadSlice *)calloc(slice_cnt, sizeof(OSCQRadSlice));
    if (!p->rad_slices) return false;

    double const ki = p->k_imag_neg;
    double const inv_4pi = 1.0 / (4.0 * M_PI);

    int32_t const rad_ord = (p->rad_quad_order >= 2 && p->rad_quad_order <= OSCQ_MAX_SINH_ORDER)
        ? p->rad_quad_order
        : 5;
    int32_t const nu = rad_ord, nv = rad_ord;
    int32_t const v4_per_slice = (nu * nv + 3) / 4;
    int32_t const rad_tot_v4 = (int32_t)slice_cnt * v4_per_slice;

    p->rad_total_vec4    = rad_tot_v4;
    p->rad_r_tot_v       = (simd_double4 *)oscq_aligned_calloc32((size_t)rad_tot_v4, sizeof(simd_double4));
    p->rad_r_mic_v       = (simd_double4 *)oscq_aligned_calloc32((size_t)rad_tot_v4, sizeof(simd_double4));
    p->rad_rm_re_v       = (simd_double4 *)oscq_aligned_calloc32((size_t)rad_tot_v4, sizeof(simd_double4));
    p->rad_gx_sub_v      = (simd_double4 *)oscq_aligned_calloc32((size_t)rad_tot_v4, sizeof(simd_double4));
    p->rad_gy_sub_v      = (simd_double4 *)oscq_aligned_calloc32((size_t)rad_tot_v4, sizeof(simd_double4));
    p->rad_base_damped_v = (simd_double4 *)oscq_aligned_calloc32((size_t)rad_tot_v4, sizeof(simd_double4));
    if (!p->rad_r_tot_v || !p->rad_r_mic_v || !p->rad_rm_re_v ||
        !p->rad_gx_sub_v || !p->rad_gy_sub_v || !p->rad_base_damped_v) {
        return false;
    }

    const double *gl_rad_t = p->gl_nodes   + (rad_ord * (rad_ord - 1)) / 2;
    const double *gl_rad_w = p->gl_weights + (rad_ord * (rad_ord - 1)) / 2;
    const double *gl6_t = p->gl_nodes   + (6 * 5) / 2;
    const double *gl6_w = p->gl_weights + (6 * 5) / 2;

    double *inv_eta_zn = (double *)calloc((size_t)Z * (size_t)N, sizeof(double));
    if (!inv_eta_zn) return false;
    for (int32_t z = 0; z < Z; ++z) {
        simd_double3 const vz = p->sources[z];
        for (int32_t e = 0; e < N; ++e) {
            const OSCQPatch3D *pan = &p->patches[e];
            simd_double3 const dc = pan->pos - vz;
            double const r_c = fmax(1.0e-6, simd_length(dc));
            double const cos_c = simd_dot(dc, pan->n) / r_c;
            double const inv_area = 1.0 / pan->area;

            double avg_shape = 0.0;
            double avg_scos  = 0.0;
            for (int32_t iu = 0; iu < 6; ++iu) {
                for (int32_t iv = 0; iv < 6; ++iv) {
                    double u_loc, v_loc, jac;
                    simd_double3 du_xi, dv_eta;
                    oscq_patch_eval_bilinear(pan, gl6_t[iu], gl6_t[iv], &u_loc, &v_loc, &jac, &du_xi, &dv_eta);
                    simd_double3 const dv = (pan->pos + u_loc * pan->tx + v_loc * pan->ty) - vz;
                    double const rq = fmax(1.0e-6, simd_length(dv));
                    double const w_a = (gl6_w[iu] * gl6_w[iv] * jac) * inv_area;
                    double const sh  = r_c / rq;
                    avg_shape += w_a * sh;
                    avg_scos  += w_a * sh * (simd_dot(dv, pan->n) / rq);
                }
            }
            double const blend = oscq_smoothstep(0.03, 0.12, fabs(cos_c));
            double const ratio_cos = (fabs(cos_c) > 0.03) ? (avg_scos / cos_c) : avg_shape;
            double const eta = oscq_clampd((1.0 - blend) * avg_shape + blend * ratio_cos, 0.55, 1.25);
            inv_eta_zn[z * N + e] = 1.0 / eta;
        }
    }

    for (int32_t z = 0; z < Z; ++z) {
        simd_double3 const vz = p->sources[z];
        size_t const z_pad = (size_t)z * (size_t)p->panel_pad;
        for (int32_t ch = 0; ch < M; ++ch) {
            simd_double3 const vm = p->receivers[ch];
            size_t const zm_idx = (size_t)z * (size_t)M + (size_t)ch;
            double max_path = p->max_r_lid[zm_idx];

            for (int32_t e = 0; e < N; ++e) {
                const OSCQPatch3D *pan = &p->patches[e];
                double const r_c = p->R_pz[z_pad + e];
                double const inv_eta = inv_eta_zn[z * N + e];
                simd_double3 const rel_m = vm - pan->pos;
                simd_double3 const rel_s = vz - pan->pos;

                double const h_m = fmax(0.02, fabs(simd_dot(rel_m, pan->n)));
                double const h_s = fmax(0.02, fabs(simd_dot(rel_s, pan->n)));
                double const h_eff = fmax(0.02, (h_s * h_m) / (h_s + h_m));

                double const w_s = h_m / (h_s + h_m);
                simd_double3 const rel_fermat = w_s * rel_s + (1.0 - w_s) * rel_m;
                double xi0 = 0.0, eta0 = 0.0;
                if (pan->is_rect) {
                    xi0  = oscq_clampd((2.0 * simd_dot(rel_fermat, pan->tx)) / pan->lu, -1.3, 1.3);
                    eta0 = oscq_clampd((2.0 * simd_dot(rel_fermat, pan->ty)) / pan->lv, -1.3, 1.3);
                } else {
                    (void)oscq_patch_point_distance(pan, pan->pos + rel_fermat, &xi0, &eta0);
                }

                double u_n[OSCQ_MAX_SINH_ORDER], u_w[OSCQ_MAX_SINH_ORDER];
                double v_n[OSCQ_MAX_SINH_ORDER], v_w[OSCQ_MAX_SINH_ORDER];
                sinh_hook(gl_rad_t, gl_rad_w, rad_ord, -1.0, 1.0, xi0,  fmax(2.0e-3, (2.0 * h_eff) / pan->lu), 1.0e-3, u_n, u_w);
                sinh_hook(gl_rad_t, gl_rad_w, rad_ord, -1.0, 1.0, eta0, fmax(2.0e-3, (2.0 * h_eff) / pan->lv), 1.0e-3, v_n, v_w);

                size_t const sl_idx = zm_idx * (size_t)N + (size_t)e;
                OSCQRadSlice *sl = &p->rad_slices[sl_idx];
                int32_t const off4 = (int32_t)sl_idx * v4_per_slice;
                sl->offset     = off4;
                sl->vec4_count = v4_per_slice;
                sl->kcap_u     = 1.0;
                sl->kcap_v     = 1.0;

                double w_in = 0.0;
                double const cos_m = simd_dot(rel_m, pan->n) / fmax(1.0e-3, simd_length(rel_m));
                double const cos_s = simd_dot(rel_s, pan->n) / fmax(1.0e-3, simd_length(rel_s));
                if (cos_m < 0.0 && cos_s < 0.0 && pan->inner_gate > 0.0) {
                    w_in = pan->inner_gate * oscq_smoothstep(0.005, 0.08, (-cos_m) * (-cos_s));
                }
                sl->inner_weight = w_in;

                int32_t const cap = v4_per_slice * 4;
                double *rt_s = (double *)(p->rad_r_tot_v       + off4);
                double *rm_s = (double *)(p->rad_r_mic_v       + off4);
                double *re_s = (double *)(p->rad_rm_re_v       + off4);
                double *gx_s = (double *)(p->rad_gx_sub_v      + off4);
                double *gy_s = (double *)(p->rad_gy_sub_v      + off4);
                double *bd_s = (double *)(p->rad_base_damped_v + off4);

                double pan_max_r = 0.0;
                int32_t q = 0;
                for (int32_t iu = 0; iu < nu; ++iu) {
                    for (int32_t iv = 0; iv < nv; ++iv) {
                        double u_loc, v_loc, jac;
                        simd_double3 du_xi, dv_eta;
                        oscq_patch_eval_bilinear(pan, u_n[iu], v_n[iv], &u_loc, &v_loc, &jac, &du_xi, &dv_eta);
                        simd_double3 const v_sp  = pan->pos + u_loc * pan->tx + v_loc * pan->ty;
                        simd_double3 const d_src = v_sp - vz;
                        simd_double3 const d_mic = vm - v_sp;
                        double const R_s  = fmax(OSCQ_MIN_FIELD_DIST_M, simd_length(d_src));
                        double const R_m2 = fmax(OSCQ_MIN_FIELD_DIST_M * OSCQ_MIN_FIELD_DIST_M, simd_length_squared(d_mic));
                        double const R_m  = sqrt(R_m2);
                        simd_double3 const grad_tot = (d_src / R_s) - (d_mic / R_m);
                        double const r_tot = R_s + R_m;
                        if (r_tot > pan_max_r) pan_max_r = r_tot;

                        double const area_q = u_w[iu] * v_w[iv] * jac;
                        double const sph_shape = (r_c / R_s) * inv_eta;
                        rt_s[q] = r_tot;
                        rm_s[q] = R_m;
                        re_s[q] = 1.0 + ki * R_m;
                        gx_s[q] = 0.5 * u_w[iu] * simd_dot(grad_tot, du_xi);
                        gy_s[q] = 0.5 * v_w[iv] * simd_dot(grad_tot, dv_eta);
                        bd_s[q] = sph_shape * area_q * inv_4pi * (simd_dot(d_mic, pan->n) / (R_m2 * R_m)) * exp(-ki * r_tot);
                        q++;
                    }
                }
                for (int32_t k = q; k < cap; ++k) {
                    rt_s[k] = 0.0;
                    rm_s[k] = 1.0;
                    re_s[k] = 1.0;
                    gx_s[k] = 0.0;
                    gy_s[k] = 0.0;
                    bd_s[k] = 0.0;
                }
                sl->max_r_tot = pan_max_r;
                if (pan_max_r > max_path) max_path = pan_max_r;
            }
            p->max_r_lid[zm_idx] = max_path;
        }
    }
    free(inv_eta_zn);
    return true;
}

double _Complex oscq_eval_smooth_pair_raw(
    const OSCQPatch3D *pr,
    const OSCQPatch3D *pc,
    const double gl_nodes[OSCQ_GL_TABLE_LEN],
    const double gl_weights[OSCQ_GL_TABLE_LEN],
    double neg_ln_tol,
    double k_real,
    double k_imag_neg,
    double gx_c,
    double gy_c
) {
    double const d = oscq_patch_point_distance(pc, pr->pos, NULL, NULL);
    simd_double3 const rc_vec = pr->pos - pc->pos;
    double const R_c = fmax(1.0e-6, simd_length(rc_vec));
    double const inv_Rc = 1.0 / R_c;
    simd_double3 const r_hat_c = rc_vec * inv_Rc;
    double const gxr_c = -simd_dot(r_hat_c, pc->tx);
    double const gyr_c = -simd_dot(r_hat_c, pc->ty);
    double const ndot  = simd_dot(pr->n, pc->n);

    double const k_eff_u = k_real * fmin(2.0, fabs(gx_c + gxr_c) + 0.5 * pc->lu / fmax(R_c, 0.5 * pc->lu));
    double const k_eff_v = k_real * fmin(2.0, fabs(gy_c + gyr_c) + 0.5 * pc->lv / fmax(R_c, 0.5 * pc->lv));
    double const kl_max  = fmax(k_eff_u * pc->lu, k_eff_v * pc->lv);
    double const w_filon = oscq_smoothstep(12.0, 16.0, kl_max);

    double const kc2_re = k_real * k_real - k_imag_neg * k_imag_neg;
    double const kc2_im = -2.0 * k_real * k_imag_neg;
    double const inv_4pi = 1.0 / (4.0 * M_PI);

    double _Complex val_gl = 0.0;
    if (w_filon < 1.0) {
        int32_t const nu = oscq_select_gl_axis_order(d, pc->lu, neg_ln_tol, k_eff_u);
        int32_t const nv = oscq_select_gl_axis_order(d, pc->lv, neg_ln_tol, k_eff_v);
        const double *u_n = gl_nodes   + (nu * (nu - 1)) / 2;
        const double *u_w = gl_weights + (nu * (nu - 1)) / 2;
        const double *v_n = gl_nodes   + (nv * (nv - 1)) / 2;
        const double *v_w = gl_weights + (nv * (nv - 1)) / 2;

        double sum_re = 0.0, sum_im = 0.0;
        for (int32_t iu = 0; iu < nu; ++iu) {
            for (int32_t iv = 0; iv < nv; ++iv) {
                double u_loc, v_loc, jac;
                simd_double3 du_xi, dv_eta;
                oscq_patch_eval_bilinear(pc, u_n[iu], v_n[iv], &u_loc, &v_loc, &jac, &du_xi, &dv_eta);
                simd_double3 const rv = rc_vec - u_loc * pc->tx - v_loc * pc->ty;
                double const rq = fmax(1.0e-9, simd_length(rv));
                double const inv_rq = 1.0 / rq;
                simd_double3 const rh = rv * inv_rq;
                double const rnq = simd_dot(rh, pr->n) * simd_dot(rh, pc->n);
                double const c0q = fma(-3.0, rnq, ndot);
                double const rn_r2 = rnq * (rq * rq);
                double const ten_re = fma(c0q, 1.0 + k_imag_neg * rq, rn_r2 * kc2_re);
                double const ten_im = fma(c0q, k_real * rq,           rn_r2 * kc2_im);
                double const ws = (u_w[iu] * v_w[iv] * jac * inv_4pi) * (inv_rq * inv_rq * inv_rq) * exp(-k_imag_neg * rq);

                double sv, cv;
                sincos(-k_real * (rq + gx_c * u_loc + gy_c * v_loc), &sv, &cv);
                sum_re = fma(ws, fma(ten_re, cv, -ten_im * sv), sum_re);
                sum_im = fma(ws, fma(ten_re, sv,  ten_im * cv), sum_im);
            }
        }
        val_gl = sum_re + I * sum_im;
        if (w_filon <= 0.0) return val_gl;
    }

    int32_t const nb_u = oscq_select_gl_axis_order(d, pc->lu, neg_ln_tol, 0.0);
    int32_t const nb_v = oscq_select_gl_axis_order(d, pc->lv, neg_ln_tol, 0.0);
    int32_t const mu = (nb_u > 3) ? 3 : nb_u;
    int32_t const mv = (nb_v > 3) ? 3 : nb_v;
    double const wu_mid = 2.0 / (double)mu;
    double const wv_mid = 2.0 / (double)mv;

    double f_re = 0.0, f_im = 0.0;
    for (int32_t iu = 0; iu < mu; ++iu) {
        double const xi = -1.0 + 0.5 * wu_mid * (2.0 * (double)iu + 1.0);
        for (int32_t iv = 0; iv < mv; ++iv) {
            double const eta = -1.0 + 0.5 * wv_mid * (2.0 * (double)iv + 1.0);
            double u_loc, v_loc, jac;
            simd_double3 du_xi, dv_eta;
            oscq_patch_eval_bilinear(pc, xi, eta, &u_loc, &v_loc, &jac, &du_xi, &dv_eta);
            simd_double3 const rv = rc_vec - u_loc * pc->tx - v_loc * pc->ty;
            double const rq = fmax(1.0e-9, simd_length(rv));
            double const inv_rq = 1.0 / rq;
            simd_double3 const rh = rv * inv_rq;
            double const rnq = simd_dot(rh, pr->n) * simd_dot(rh, pc->n);
            double const c0q = fma(-3.0, rnq, ndot);
            double const rn_r2 = rnq * (rq * rq);
            double const ten_re = fma(c0q, 1.0 + k_imag_neg * rq, rn_r2 * kc2_re);
            double const ten_im = fma(c0q, k_real * rq,           rn_r2 * kc2_im);

            double const gxr_q = -simd_dot(rh, pc->tx);
            double const gyr_q = -simd_dot(rh, pc->ty);
            double const sx = 0.5 * k_real * wu_mid * simd_length(du_xi)  * (gx_c + gxr_q);
            double const sy = 0.5 * k_real * wv_mid * simd_length(dv_eta) * (gy_c + gyr_q);
            double const sinc_x = (fabs(sx) > 1.0e-8) ? (sin(sx) / sx) : fma(sx * sx, -1.0 / 6.0, 1.0);
            double const sinc_y = (fabs(sy) > 1.0e-8) ? (sin(sy) / sy) : fma(sy * sy, -1.0 / 6.0, 1.0);
            double const ws = (wu_mid * wv_mid * jac * inv_4pi) * (inv_rq * inv_rq * inv_rq)
                            * exp(-k_imag_neg * rq) * sinc_x * sinc_y;

            double sv, cv;
            sincos(-k_real * (rq + gx_c * u_loc + gy_c * v_loc), &sv, &cv);
            f_re = fma(ws, fma(ten_re, cv, -ten_im * sv), f_re);
            f_im = fma(ws, fma(ten_re, sv,  ten_im * cv), f_im);
        }
    }
    double _Complex const val_filon = f_re + I * f_im;
    if (w_filon >= 1.0) return val_filon;
    return (1.0 - w_filon) * val_gl + w_filon * val_filon;
}

double _Complex oscq_eval_near_pair_raw(
    const PSPOpenScreenCQPlan *p,
    const OSCQNearPairMeta *np,
    double k_real,
    double k_imag_neg,
    double gx_c,
    double gy_c
) {
    int32_t const v4 = np->vec4_count;
    if (v4 <= 0) return 0.0;

    double const w_filon = oscq_smoothstep(0.80 * np->k_res, 1.15 * np->k_res, k_real);
    double const dki = k_imag_neg - p->k_imag_neg;
    bool const has_dki = (fabs(dki) > 1.0e-15);
    simd_double4 const neg_dki_v = (simd_double4)(-dki);

    simd_double4 const kr_v  = (simd_double4)k_real;
    simd_double4 const nkr_v = (simd_double4)(-k_real);
    simd_double4 const ki_v  = (simd_double4)k_imag_neg;
    simd_double4 const gxc_v = (simd_double4)gx_c;
    simd_double4 const gyc_v = (simd_double4)gy_c;
    simd_double4 const kc2_re_v = (simd_double4)(k_real * k_real - k_imag_neg * k_imag_neg);
    simd_double4 const kc2_im_v = (simd_double4)(-2.0 * k_real * k_imag_neg);

    double _Complex val_sinh = 0.0;
    if (w_filon < 1.0) {
        int32_t const off = np->offset;
        const simd_double4 *r_v   = p->near_r_v      + off;
        const simd_double4 *ws_v  = p->near_w_stat_v + off;
        const simd_double4 *c0_v  = p->near_c0_v     + off;
        const simd_double4 *rn2_v = p->near_rn_r2_v  + off;
        const simd_double4 *du_v  = p->near_du_v     + off;
        const simd_double4 *dv_v  = p->near_dv_v     + off;

        simd_double4 sum_re = 0.0, sum_im = 0.0;
        for (int32_t b = 0; b < v4; ++b) {
            simd_double4 const rv = r_v[b];
            simd_double4 const ten_re = fma(c0_v[b], 1.0 + ki_v * rv, rn2_v[b] * kc2_re_v);
            simd_double4 const ten_im = fma(c0_v[b], kr_v * rv,       rn2_v[b] * kc2_im_v);
            simd_double4 sv, cv;
            oscq_sincos_d4(nkr_v * (rv + fma(gxc_v, du_v[b], gyc_v * dv_v[b])), &sv, &cv);
            simd_double4 const ws = has_dki ? (ws_v[b] * oscq_exp_d4(neg_dki_v * rv)) : ws_v[b];
            sum_re = fma(ws, fma(ten_re, cv, -ten_im * sv), sum_re);
            sum_im = fma(ws, fma(ten_re, sv,  ten_im * cv), sum_im);
        }
        val_sinh = simd_reduce_add(sum_re) + I * simd_reduce_add(sum_im);
        if (w_filon <= 0.0) return val_sinh;
    }

    int32_t const foff = np->filon_offset;
    const simd_double4 *r_v   = p->near_r_v      + foff;
    const simd_double4 *ws_v  = p->near_w_stat_v + foff;
    const simd_double4 *c0_v  = p->near_c0_v     + foff;
    const simd_double4 *rn2_v = p->near_rn_r2_v  + foff;
    const simd_double4 *du_v  = p->near_du_v     + foff;
    const simd_double4 *dv_v  = p->near_dv_v     + foff;
    const simd_double4 *hdu_v = p->near_hdu_v    + foff;
    const simd_double4 *hdv_v = p->near_hdv_v    + foff;
    const simd_double4 *gxr_v = p->near_gxr_v    + foff;
    const simd_double4 *gyr_v = p->near_gyr_v    + foff;

    simd_double4 f_re = 0.0, f_im = 0.0;
    for (int32_t b = 0; b < 4; ++b) {
        simd_double4 const rv = r_v[b];
        simd_double4 const ten_re = fma(c0_v[b], 1.0 + ki_v * rv, rn2_v[b] * kc2_re_v);
        simd_double4 const ten_im = fma(c0_v[b], kr_v * rv,       rn2_v[b] * kc2_im_v);
        simd_double4 sv, cv;
        oscq_sincos_d4(nkr_v * (rv + fma(gxc_v, du_v[b], gyc_v * dv_v[b])), &sv, &cv);
        simd_double4 const ws_base = has_dki ? (ws_v[b] * oscq_exp_d4(neg_dki_v * rv)) : ws_v[b];
        simd_double4 const ws = ws_base * oscq_sinc2_d4(
            kr_v * hdu_v[b] * (gxc_v + gxr_v[b]),
            kr_v * hdv_v[b] * (gyc_v + gyr_v[b])
        );
        f_re = fma(ws, fma(ten_re, cv, -ten_im * sv), f_re);
        f_im = fma(ws, fma(ten_re, sv,  ten_im * cv), f_im);
    }
    double _Complex const val_filon = simd_reduce_add(f_re) + I * simd_reduce_add(f_im);
    if (w_filon >= 1.0) return val_filon;
    return (1.0 - w_filon) * val_sinh + w_filon * val_filon;
}

double _Complex oscq_eval_rhs_patch_zone(
    const PSPOpenScreenCQPlan *p,
    int32_t z,
    int32_t col,
    double k_real,
    double k_imag_neg
) {
    int32_t const idx = z * p->panel_count + col;
    int32_t const v4  = p->rhs_vec4[idx];
    if (v4 <= 0) return 0.0;

    int32_t const off = p->rhs_offset[idx];
    const simd_double4 *r_v  = p->rhs_r_v      + off;
    const simd_double4 *wd_v = p->rhs_w_damp_v + off;

    double const dki = k_imag_neg - p->k_imag_neg;
    bool const has_dki = (fabs(dki) > 1.0e-15);
    simd_double4 const neg_dki_v = (simd_double4)(-dki);
    simd_double4 const rc_v = (simd_double4)p->R_pz[(size_t)z * (size_t)p->panel_pad + (size_t)col];
    simd_double4 const kr_v = (simd_double4)k_real;
    simd_double4 const ki_v = (simd_double4)k_imag_neg;

    simd_double4 sum_re = 0.0, sum_im = 0.0;
    for (int32_t b = 0; b < v4; ++b) {
        simd_double4 const rv = r_v[b];
        simd_double4 const w  = has_dki ? (wd_v[b] * oscq_exp_d4(neg_dki_v * (rv - rc_v))) : wd_v[b];
        sum_re = fma(w, 1.0 + ki_v * rv, sum_re);
        sum_im = fma(w, kr_v * rv,       sum_im);
    }
    return simd_reduce_add(sum_re) + I * simd_reduce_add(sum_im);
}

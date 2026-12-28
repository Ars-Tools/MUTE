//
//  psp_open_screen_cq_geom.c
//  MUTE — Planar 3/4-Vertex Patch Geometry, 3-Window [GL + JohnstonSinh + GL] Rules,
//         and Exact Hadamard + Duffy-Sinh Hypersingular Diagonal Self-Terms
//
#include "psp_open_screen_cq_priv.h"
#include <float.h>

PSPOpenScreenPatch3D psp_open_screen_patch_from_panel(const PSPOpenScreenPanel3D *panel) {
    double const n_len2 = simd_length_squared(panel->normal);
    simd_double3 const n = (n_len2 > 1.0e-24)
        ? (panel->normal / sqrt(n_len2))
        : (simd_double3){0.0, 0.0, 1.0};
    simd_double3 tx_raw = panel->tangent_x - simd_dot(panel->tangent_x, n) * n;
    if (simd_length_squared(tx_raw) <= 1.0e-18) {
        simd_double3 const ref = (fabs(n.z) < 0.9)
            ? (simd_double3){0.0, 0.0, 1.0}
            : (simd_double3){1.0, 0.0, 0.0};
        tx_raw = simd_cross(ref, n);
    }
    simd_double3 const tx = simd_normalize(tx_raw);
    simd_double3 ty_raw = panel->tangent_y
        - simd_dot(panel->tangent_y, n) * n
        - simd_dot(panel->tangent_y, tx) * tx;
    simd_double3 const ty = (simd_length_squared(ty_raw) > 1.0e-18)
        ? simd_normalize(ty_raw)
        : simd_cross(n, tx);
    simd_double3 const ty_rh = (simd_dot(simd_cross(tx, ty), n) >= 0.0) ? ty : -ty;

    double const hx = 0.5 * fmax(1.0e-6, panel->span_x);
    double const hy = 0.5 * fmax(1.0e-6, panel->span_y);
    simd_double3 const c = panel->center;

    return (PSPOpenScreenPatch3D){
        .v0 = c - hx * tx - hy * ty_rh,
        .v1 = c + hx * tx - hy * ty_rh,
        .v2 = c + hx * tx + hy * ty_rh,
        .v3 = c - hx * tx + hy * ty_rh,
        .normal = n,
        .vertex_count = 4,
        .compliance = panel->compliance,
        .inner_gate = panel->inner_gate
    };
}

bool oscq_populate_gl_cache(double gl_nodes[OSCQ_GL_TABLE_LEN],
                            double gl_weights[OSCQ_GL_TABLE_LEN]) {
    int32_t offset = 0;
    for (int32_t order = 1; order <= OSCQ_MAX_GL_ORDER; ++order) {
        if (!psp_ksp_gauss_legendre_rule(order, gl_nodes + offset, gl_weights + offset)) {
            return false;
        }
        offset += order;
    }
    return true;
}

bool oscq_init_patch(const PSPOpenScreenPatch3D *src, OSCQPatch3D *out_patch) {
    if (!src || !out_patch) return false;
    memset(out_patch, 0, sizeof(*out_patch));

    int32_t const vc = (src->vertex_count == 3) ? 3 : 4;
    simd_double3 v[4] = { src->v0, src->v1, src->v2, (vc == 3) ? src->v2 : src->v3 };

    simd_double3 cr = simd_cross(v[1] - v[0], v[2] - v[0]);
    if (vc == 4) {
        cr += simd_cross(v[2] - v[0], v[3] - v[0]);
    }
    double const cr_len2 = simd_length_squared(cr);
    if (cr_len2 <= 1.0e-30) return false;
    simd_double3 n = cr / sqrt(cr_len2);

    if (simd_length_squared(src->normal) > 1.0e-24 && simd_dot(n, src->normal) < 0.0) {
        n = -n;
        switch (vc) {
        case 3: {
            simd_double3 const tmp = v[1]; v[1] = v[2]; v[2] = tmp; v[3] = v[2];
            break;
        }
        default: {
            simd_double3 const tmp = v[1]; v[1] = v[3]; v[3] = tmp;
            break;
        }
        }
    }

    simd_double3 q[4];
    for (int32_t m = 0; m < vc; ++m) {
        simd_double3 const d = v[m] - v[0];
        q[m] = d - simd_dot(d, n) * n;
    }

    double area = 0.0;
    simd_double3 cent_rel = (simd_double3){0.0, 0.0, 0.0};
    switch (vc) {
    case 3:
        area = 0.5 * simd_dot(simd_cross(q[1], q[2]), n);
        cent_rel = (q[0] + q[1] + q[2]) / 3.0;
        break;
    default: {
        double const a0 = 0.5 * simd_dot(simd_cross(q[1], q[2]), n);
        double const a1 = 0.5 * simd_dot(simd_cross(q[2], q[3]), n);
        area = a0 + a1;
        if (area > 1.0e-18) {
            cent_rel = (a0 * (q[0] + q[1] + q[2]) + a1 * (q[0] + q[2] + q[3])) / (3.0 * area);
        }
        break;
    }
    }
    if (!(area > 1.0e-18)) return false;

    simd_double3 const pos = v[0] + cent_rel;
    simd_double3 p[4];
    for (int32_t m = 0; m < vc; ++m) {
        p[m] = q[m] - cent_rel;
        p[m] -= simd_dot(p[m], n) * n;
    }

    if (vc == 3) {
        double const l01 = simd_length_squared(p[1] - p[0]);
        double const l12 = simd_length_squared(p[2] - p[1]);
        double const l20 = simd_length_squared(p[0] - p[2]);
        int32_t longest = 0;
        if (l12 > l01 && l12 >= l20) longest = 1;
        if (l20 > l01 && l20 > l12)  longest = 2;
        switch (longest) {
        case 1: {
            simd_double3 const t0 = p[0]; p[0] = p[1]; p[1] = p[2]; p[2] = t0;
            break;
        }
        case 2: {
            simd_double3 const t2 = p[2]; p[2] = p[1]; p[1] = p[0]; p[0] = t2;
            break;
        }
        default:
            break;
        }
        p[3] = p[2];
    }

    simd_double3 eu = (vc == 3) ? (p[1] - p[0]) : (0.5 * ((p[1] - p[0]) + (p[2] - p[3])));
    eu -= simd_dot(eu, n) * n;
    double const eu_len2 = simd_length_squared(eu);
    if (eu_len2 <= 1.0e-24) {
        simd_double3 const ref = (fabs(n.z) < 0.9) ? (simd_double3){0.0, 0.0, 1.0} : (simd_double3){1.0, 0.0, 0.0};
        eu = simd_cross(ref, n);
    }
    simd_double3 const tx = simd_normalize(eu);
    simd_double3 const ty = simd_cross(n, tx);

    double lu = 0.0, lv = 0.0;
    switch (vc) {
    case 3:
        lu = fmax(1.0e-6, simd_length(p[1] - p[0]));
        lv = fmax(1.0e-6, (2.0 * area) / lu);
        break;
    default:
        lu = fmax(1.0e-6, fmax(simd_length(p[1] - p[0]), simd_length(p[2] - p[3])));
        lv = fmax(1.0e-6, fmax(simd_length(p[3] - p[0]), simd_length(p[2] - p[1])));
        break;
    }

    for (int32_t m = 0; m < 4; ++m) {
        out_patch->bx[m] = simd_dot(p[m], tx);
        out_patch->by[m] = simd_dot(p[m], ty);
        out_patch->poly_v[m] = pos + p[m];
    }

    bool is_rect = false;
    if (vc == 4) {
        double const hx = 0.5 * lu, hy = 0.5 * lv;
        double const err = fabs(out_patch->bx[0] + hx) + fabs(out_patch->by[0] + hy)
                         + fabs(out_patch->bx[1] - hx) + fabs(out_patch->by[1] + hy)
                         + fabs(out_patch->bx[2] - hx) + fabs(out_patch->by[2] - hy)
                         + fabs(out_patch->bx[3] + hx) + fabs(out_patch->by[3] - hy);
        is_rect = (err <= 1.0e-6 * fmax(lu, lv));
    }

    double edge_sum = 0.0;
    for (int32_t m = 0; m < vc; ++m) {
        int32_t const m1 = (m + 1) % vc;
        double const x0 = out_patch->bx[m],  y0 = out_patch->by[m];
        double const x1 = out_patch->bx[m1], y1 = out_patch->by[m1];
        double const ex = x1 - x0, ey = y1 - y0;
        double const len = hypot(ex, ey);
        if (len <= 1.0e-15) continue;
        double const tx_e = ex / len, ty_e = ey / len;
        double const h_m = (x0 * y1 - y0 * x1) / len;
        if (h_m <= 1.0e-15) continue;
        double const r0 = hypot(x0, y0), r1 = hypot(x1, y1);
        if (r0 <= 1.0e-15 || r1 <= 1.0e-15) continue;
        double const sin1 = (x0 * tx_e + y0 * ty_e) / r0;
        double const sin2 = (x1 * tx_e + y1 * ty_e) / r1;
        edge_sum += (sin2 - sin1) / h_m;
    }

    out_patch->pos          = pos;
    out_patch->tx           = tx;
    out_patch->ty           = ty;
    out_patch->n            = n;
    out_patch->lu           = lu;
    out_patch->lv           = lv;
    out_patch->area         = area;
    out_patch->compliance   = isfinite(src->compliance) ? fmax(0.0, src->compliance) : 0.0;
    out_patch->inner_gate   = isfinite(src->inner_gate) ? oscq_clampd(src->inner_gate, 0.0, 1.0) : 1.0;
    out_patch->stat_diag    = -edge_sum / (4.0 * M_PI);
    out_patch->lin_cx       = 0.0;
    out_patch->lin_cy       = 0.0;
    out_patch->vertex_count = vc;
    out_patch->is_rect      = is_rect;
    return true;
}

double oscq_patch_point_distance(
    const OSCQPatch3D *pan,
    simd_double3 pt,
    double * _Nullable out_xi0,
    double * _Nullable out_eta0
) {
    simd_double3 const rel = pt - pan->pos;
    double const pz = simd_dot(rel, pan->n);
    double const px = simd_dot(rel, pan->tx);
    double const py = simd_dot(rel, pan->ty);
    int32_t const vc = pan->vertex_count;

    bool inside = true;
    for (int32_t m = 0; m < vc; ++m) {
        int32_t const m1 = (m + 1) % vc;
        double const ex = pan->bx[m1] - pan->bx[m];
        double const ey = pan->by[m1] - pan->by[m];
        if (ex * (py - pan->by[m]) - ey * (px - pan->bx[m]) < -1.0e-14) {
            inside = false;
            break;
        }
    }

    double qx = px, qy = py;
    double d2_plane = 0.0;
    if (!inside) {
        d2_plane = DBL_MAX;
        for (int32_t m = 0; m < vc; ++m) {
            int32_t const m1 = (m + 1) % vc;
            double const x0 = pan->bx[m], y0 = pan->by[m];
            double const ex = pan->bx[m1] - x0, ey = pan->by[m1] - y0;
            double const len2 = ex * ex + ey * ey;
            double const t = (len2 > 1.0e-24)
                ? oscq_clampd(((px - x0) * ex + (py - y0) * ey) / len2, 0.0, 1.0)
                : 0.0;
            double const cx = x0 + t * ex, cy = y0 + t * ey;
            double const dx = px - cx, dy = py - cy;
            double const d2 = dx * dx + dy * dy;
            if (d2 < d2_plane) {
                d2_plane = d2;
                qx = cx;
                qy = cy;
            }
        }
    }

    if (out_xi0 || out_eta0) {
        double xi = 0.0, eta = 0.0;
        switch (vc) {
        case 3: {
            double const x0 = pan->bx[0], y0 = pan->by[0];
            double const x1 = pan->bx[1], y1 = pan->by[1];
            double const x2 = pan->bx[2], y2 = pan->by[2];
            double const det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            if (fabs(det) > 1.0e-24) {
                double const inv_det = 1.0 / det;
                double const l1 = oscq_clampd(((qx - x0) * (y2 - y0) - (x2 - x0) * (qy - y0)) * inv_det, 0.0, 1.0);
                double const l2 = oscq_clampd(((x1 - x0) * (qy - y0) - (qx - x0) * (y1 - y0)) * inv_det, 0.0, 1.0);
                double const l0 = fmax(0.0, 1.0 - l1 - l2);
                eta = oscq_clampd(2.0 * l2 - 1.0, -1.0, 1.0);
                double const base_s = l0 + l1;
                xi = (base_s > 1.0e-12) ? oscq_clampd((l1 - l0) / base_s, -1.0, 1.0) : 0.0;
            }
            break;
        }
        default: {
            xi  = oscq_clampd((2.0 * qx) / pan->lu, -1.0, 1.0);
            eta = oscq_clampd((2.0 * qy) / pan->lv, -1.0, 1.0);
            if (!pan->is_rect) {
                for (int iter = 0; iter < 4; ++iter) {
                    double const mx = 0.5 * (1.0 - xi), px_n = 0.5 * (1.0 + xi);
                    double const my = 0.5 * (1.0 - eta), py_n = 0.5 * (1.0 + eta);
                    double const ux = mx * my * pan->bx[0] + px_n * my * pan->bx[1]
                                    + px_n * py_n * pan->bx[2] + mx * py_n * pan->bx[3];
                    double const uy = mx * my * pan->by[0] + px_n * my * pan->by[1]
                                    + px_n * py_n * pan->by[2] + mx * py_n * pan->by[3];
                    double const rx = ux - qx, ry = uy - qy;
                    if (rx * rx + ry * ry <= 1.0e-26) break;
                    double const dux = 0.5 * (my * (pan->bx[1] - pan->bx[0]) + py_n * (pan->bx[2] - pan->bx[3]));
                    double const dvx = 0.5 * (my * (pan->by[1] - pan->by[0]) + py_n * (pan->by[2] - pan->by[3]));
                    double const duy = 0.5 * (mx * (pan->bx[3] - pan->bx[0]) + px_n * (pan->bx[2] - pan->bx[1]));
                    double const dvy = 0.5 * (mx * (pan->by[3] - pan->by[0]) + px_n * (pan->by[2] - pan->by[1]));
                    double const j = dux * dvy - duy * dvx;
                    if (fabs(j) <= 1.0e-24) break;
                    xi  = oscq_clampd(xi  - ( dvy * rx - duy * ry) / j, -1.0, 1.0);
                    eta = oscq_clampd(eta - (-dvx * rx + dux * ry) / j, -1.0, 1.0);
                }
            }
            break;
        }
        }
        if (out_xi0)  *out_xi0  = xi;
        if (out_eta0) *out_eta0 = eta;
    }

    return sqrt(pz * pz + d2_plane);
}

int32_t oscq_build_1d_windowed_rule(
    PSPJohnstonSinh1DMapHook _Nullable sinh_hook,
    double a_lo,
    double a_hi,
    double phys_dist,
    double phys_span,
    double center_ref,
    double neg_ln_tol,
    double k_eff,
    int32_t max_wing_gl,
    double * _Nullable out_nodes,
    double * _Nullable out_weights
) {
    double const len_ref   = fmax(1.0e-12, a_hi - a_lo);
    double const safe_span = fmax(1.0e-6, phys_span);
    double const safe_dist = fmax(0.0, phys_dist);

    if (safe_dist < 0.5 * safe_span && sinh_hook != NULL) {
        double const b_ratio = fmax(1.0e-4, safe_dist / safe_span);
        double const b_ref   = b_ratio * len_ref;
        double const c_clamped = oscq_clampd(center_ref, a_lo, a_hi);
        double const w_half  = 2.5 * b_ref;
        double const c_lo    = fmax(a_lo, c_clamped - w_half);
        double const c_hi    = fmin(a_hi, c_clamped + w_half);

        int32_t const n_center = 12;
        int32_t n_left = 0, n_right = 0;
        if (c_lo - a_lo > 1.0e-9 * len_ref) {
            double const span_l = safe_span * ((c_lo - a_lo) / len_ref);
            double const d_wing = fmax(safe_dist, 2.5 * b_ratio * safe_span);
            int32_t nl = oscq_select_gl_axis_order(d_wing, span_l, neg_ln_tol, k_eff);
            int32_t const nl_osc = (int32_t)ceil(0.6795704571147613 * fmax(0.0, k_eff) * span_l + 2.0);
            if (nl_osc > nl) nl = nl_osc;
            if (nl < 6) nl = 6;
            if (nl > max_wing_gl) nl = max_wing_gl;
            n_left = nl;
        }
        if (a_hi - c_hi > 1.0e-9 * len_ref) {
            double const span_r = safe_span * ((a_hi - c_hi) / len_ref);
            double const d_wing = fmax(safe_dist, 2.5 * b_ratio * safe_span);
            int32_t nr = oscq_select_gl_axis_order(d_wing, span_r, neg_ln_tol, k_eff);
            int32_t const nr_osc = (int32_t)ceil(0.6795704571147613 * fmax(0.0, k_eff) * span_r + 2.0);
            if (nr_osc > nr) nr = nr_osc;
            if (nr < 6) nr = 6;
            if (nr > max_wing_gl) nr = max_wing_gl;
            n_right = nr;
        }

        int32_t const total = n_left + n_center + n_right;
        if (!out_nodes || !out_weights) return total;

        double gl_t[32], gl_w[32];
        int32_t pos = 0;
        if (n_left > 0) {
            if (!psp_ksp_gauss_legendre_rule(n_left, gl_t, gl_w)) return 0;
            double const mid = 0.5 * (a_lo + c_lo), half = 0.5 * (c_lo - a_lo);
            for (int32_t i = 0; i < n_left; ++i) {
                out_nodes[pos + i]   = mid + half * gl_t[i];
                out_weights[pos + i] = half * gl_w[i];
            }
            pos += n_left;
        }
        {
            if (!psp_ksp_gauss_legendre_rule(n_center, gl_t, gl_w)) return 0;
            sinh_hook(gl_t, gl_w, n_center, c_lo, c_hi,
                      oscq_clampd(c_clamped, c_lo, c_hi),
                      b_ref, 1.0e-5 * len_ref,
                      out_nodes + pos, out_weights + pos);
            pos += n_center;
        }
        if (n_right > 0) {
            if (!psp_ksp_gauss_legendre_rule(n_right, gl_t, gl_w)) return 0;
            double const mid = 0.5 * (c_hi + a_hi), half = 0.5 * (a_hi - c_hi);
            for (int32_t i = 0; i < n_right; ++i) {
                out_nodes[pos + i]   = mid + half * gl_t[i];
                out_weights[pos + i] = half * gl_w[i];
            }
            pos += n_right;
        }
        return pos;
    }

    int32_t n = oscq_select_gl_axis_order(fmax(1.0e-6, safe_dist), safe_span, neg_ln_tol, k_eff);
    int32_t const n_osc = (int32_t)ceil(0.6795704571147613 * fmax(0.0, k_eff) * safe_span + 1.0);
    if (n_osc > n) n = n_osc;
    if (n < 1) n = 1;
    if (n > max_wing_gl) n = max_wing_gl;
    if (!out_nodes || !out_weights) return n;

    double gl_t[32], gl_w[32];
    if (!psp_ksp_gauss_legendre_rule(n, gl_t, gl_w)) return 0;
    double const mid = 0.5 * (a_lo + a_hi), half = 0.5 * (a_hi - a_lo);
    for (int32_t i = 0; i < n; ++i) {
        out_nodes[i]   = mid + half * gl_t[i];
        out_weights[i] = half * gl_w[i];
    }
    return n;
}

bool oscq_build_diag_pools(PSPOpenScreenCQPlan *p) {
    int32_t const N = p->panel_count;
    if (N <= 0) return true;

    PSPJohnstonSinh1DMapHook const sinh_hook = oscq_resolve_sinh_hook();
    if (!sinh_hook) return false;

    p->diag_offset = (int32_t *)calloc((size_t)N, sizeof(int32_t));
    p->diag_vec4   = (int32_t *)calloc((size_t)N, sizeof(int32_t));
    if (!p->diag_offset || !p->diag_vec4) return false;

    double const diag_neg_ln = fmax(p->neg_ln_tol + 4.6, 18.4);
    double const k_max = p->k_max_real;

    // Pass 1: count exact `simd_double4` blocks per patch
    int32_t total_vec4 = 0;
    for (int32_t col = 0; col < N; ++col) {
        const OSCQPatch3D *pan = &p->patches[col];
        int32_t const vc = pan->vertex_count;
        int32_t pts = 0;
        for (int32_t m = 0; m < vc; ++m) {
            int32_t const m1 = (m + 1) % vc;
            double const x0 = pan->bx[m],  y0 = pan->by[m];
            double const x1 = pan->bx[m1], y1 = pan->by[m1];
            double const ex = x1 - x0, ey = y1 - y0;
            double const len = hypot(ex, ey);
            double const h_m = (len > 1.0e-15) ? ((x0 * y1 - y0 * x1) / len) : 0.0;
            if (len <= 1.0e-15 || h_m <= 1.0e-15) continue;

            double const s0 = oscq_clampd(-(x0 * ex + y0 * ey) / (len * len), 0.0, 1.0);
            int32_t nv = oscq_build_1d_windowed_rule(sinh_hook, 0.0, 1.0, h_m, len, s0, diag_neg_ln, k_max, 16, NULL, NULL);
            if (nv < 8) nv = 8;

            double const r_max = fmax(hypot(x0, y0), hypot(x1, y1));
            int32_t const nu_tot = (int32_t)ceil(0.6795704571147613 * k_max * r_max + 2.0);
            int32_t const su = (nu_tot > 24) ? 2 : 1;
            int32_t const nu = (nu_tot > 8) ? (nu_tot > 16 ? 16 : nu_tot) : 8;
            pts += (su * nu) * nv;
        }
        int32_t const v4 = (pts + 3) / 4;
        p->diag_offset[col] = total_vec4;
        p->diag_vec4[col]   = v4;
        total_vec4 += v4;
    }

    p->diag_total_vec4 = total_vec4;
    if (total_vec4 <= 0) return true;

    p->diag_dx_v         = (simd_double4 *)oscq_aligned_calloc32((size_t)total_vec4, sizeof(simd_double4));
    p->diag_dy_v         = (simd_double4 *)oscq_aligned_calloc32((size_t)total_vec4, sizeof(simd_double4));
    p->diag_ux_v         = (simd_double4 *)oscq_aligned_calloc32((size_t)total_vec4, sizeof(simd_double4));
    p->diag_uy_v         = (simd_double4 *)oscq_aligned_calloc32((size_t)total_vec4, sizeof(simd_double4));
    p->diag_r_v          = (simd_double4 *)oscq_aligned_calloc32((size_t)total_vec4, sizeof(simd_double4));
    p->diag_w_v          = (simd_double4 *)oscq_aligned_calloc32((size_t)total_vec4, sizeof(simd_double4));
    p->diag_exp_neg_ki_v = (simd_double4 *)oscq_aligned_calloc32((size_t)total_vec4, sizeof(simd_double4));
    if (!p->diag_dx_v || !p->diag_dy_v || !p->diag_ux_v || !p->diag_uy_v ||
        !p->diag_r_v || !p->diag_w_v || !p->diag_exp_neg_ki_v) {
        return false;
    }

    double const inv_4pi = 1.0 / (4.0 * M_PI);
    for (int32_t col = 0; col < N; ++col) {
        OSCQPatch3D *pan = &p->patches[col];
        int32_t const vc = pan->vertex_count;
        int32_t const off4 = p->diag_offset[col];
        double *dx_s = (double *)(p->diag_dx_v + off4);
        double *dy_s = (double *)(p->diag_dy_v + off4);
        double *ux_s = (double *)(p->diag_ux_v + off4);
        double *uy_s = (double *)(p->diag_uy_v + off4);
        double *r_s  = (double *)(p->diag_r_v  + off4);
        double *w_s  = (double *)(p->diag_w_v  + off4);
        double *ek_s = (double *)(p->diag_exp_neg_ki_v + off4);

        double lin_cx = 0.0, lin_cy = 0.0;
        int32_t q = 0;

        for (int32_t m = 0; m < vc; ++m) {
            int32_t const m1 = (m + 1) % vc;
            double const x0 = pan->bx[m],  y0 = pan->by[m];
            double const x1 = pan->bx[m1], y1 = pan->by[m1];
            double const ex = x1 - x0, ey = y1 - y0;
            double const len = hypot(ex, ey);
            double const h_m = (len > 1.0e-15) ? ((x0 * y1 - y0 * x1) / len) : 0.0;
            if (len <= 1.0e-15 || h_m <= 1.0e-15) continue;

            double const two_am = len * h_m;
            double const s0 = oscq_clampd(-(x0 * ex + y0 * ey) / (len * len), 0.0, 1.0);
            double v_pts[OSCQ_MAX_1D_PTS], v_wts[OSCQ_MAX_1D_PTS];
            int32_t nv = oscq_build_1d_windowed_rule(sinh_hook, 0.0, 1.0, h_m, len, s0, diag_neg_ln, k_max, 16, v_pts, v_wts);
            if (nv <= 0) return false;
            if (nv < 8) {
                double gl8_t[8], gl8_w[8];
                if (!psp_ksp_gauss_legendre_rule(8, gl8_t, gl8_w)) return false;
                for (int32_t i = 0; i < 8; ++i) {
                    v_pts[i] = 0.5 * (gl8_t[i] + 1.0);
                    v_wts[i] = 0.5 * gl8_w[i];
                }
                nv = 8;
            }

            double const r_max = fmax(hypot(x0, y0), hypot(x1, y1));
            int32_t const nu_tot = (int32_t)ceil(0.6795704571147613 * k_max * r_max + 2.0);
            int32_t const su = (nu_tot > 24) ? 2 : 1;
            int32_t const nu = (nu_tot > 8) ? (nu_tot > 16 ? 16 : nu_tot) : 8;
            double gl_ut[16], gl_uw[16];
            if (!psp_ksp_gauss_legendre_rule(nu, gl_ut, gl_uw)) return false;

            for (int32_t iv = 0; iv < nv; ++iv) {
                double const v = v_pts[iv];
                double const bx_v = x0 + v * ex;
                double const by_v = y0 + v * ey;
                double const ell = hypot(bx_v, by_v);
                if (ell <= 1.0e-15) continue;
                double const inv_ell = 1.0 / ell;
                double const ux = bx_v * inv_ell;
                double const uy = by_v * inv_ell;

                double const cpv_w = -inv_4pi * two_am * v_wts[iv] * (log(ell) * inv_ell * inv_ell * inv_ell);
                lin_cx += cpv_w * bx_v;
                lin_cy += cpv_w * by_v;

                double const w_v_base = inv_4pi * two_am * v_wts[iv] * inv_ell;
                double const du_seg = 1.0 / (double)su;
                for (int32_t s = 0; s < su; ++s) {
                    double const u_lo = (double)s * du_seg;
                    for (int32_t iu = 0; iu < nu; ++iu) {
                        double const u = u_lo + 0.5 * du_seg * (gl_ut[iu] + 1.0);
                        double const wu = 0.5 * du_seg * gl_uw[iu];
                        double const rq = u * ell;
                        dx_s[q] = u * bx_v;
                        dy_s[q] = u * by_v;
                        ux_s[q] = ux;
                        uy_s[q] = uy;
                        r_s[q]  = rq;
                        w_s[q]  = w_v_base * wu;
                        ek_s[q] = -p->k_imag_neg * rq;
                        q++;
                    }
                }
            }
        }

        int32_t const cap = p->diag_vec4[col] * 4;
        for (int32_t k = q; k < cap; ++k) {
            r_s[k]  = 1.0;
            w_s[k]  = 0.0;
            ek_s[k] = 0.0;
        }
        int const n_exp = cap;
        vvexp(ek_s, ek_s, &n_exp);
        pan->lin_cx = lin_cx;
        pan->lin_cy = lin_cy;
    }
    return true;
}

void oscq_prepare_diag_bin_radial(
    const PSPOpenScreenCQPlan *p,
    int32_t col,
    double k_real,
    simd_double4 *out_f1_re_v,
    simd_double4 *out_f1_im_v
) {
    int32_t const v4 = p->diag_vec4[col];
    if (v4 <= 0) return;

    int32_t const off = p->diag_offset[col];
    const simd_double4 *r_v  = p->diag_r_v + off;
    const simd_double4 *w_v  = p->diag_w_v + off;
    const simd_double4 *ek_v = p->diag_exp_neg_ki_v + off;

    double const ki = p->k_imag_neg;
    double const kc_abs = hypot(k_real, ki);
    double const kc2_re = k_real * k_real - ki * ki;
    double const kc2_im = -2.0 * k_real * ki;

    simd_double4 const kr_v     = (simd_double4)k_real;
    simd_double4 const nkr_v    = (simd_double4)(-k_real);
    simd_double4 const ki_v     = (simd_double4)ki;
    simd_double4 const kc_abs_v = (simd_double4)kc_abs;
    simd_double4 const kc2_re_v = (simd_double4)kc2_re;
    simd_double4 const kc2_im_v = (simd_double4)kc2_im;

    for (int32_t b = 0; b < v4; ++b) {
        simd_double4 const rv = r_v[b];
        simd_double4 const wv = w_v[b];

        simd_double4 sv, cv;
        oscq_sincos_d4(nkr_v * rv, &sv, &cv);
        simd_double4 const ek = ek_v[b];
        simd_double4 const e_re = ek * cv;
        simd_double4 const e_im = ek * sv;
        simd_double4 const ikr_re = 1.0 + ki_v * rv;
        simd_double4 const ikr_im = kr_v * rv;
        simd_double4 const inv_r2 = 1.0 / (rv * rv);
        simd_double4 const dir_re = (fma(ikr_re, e_re, -ikr_im * e_im) - 1.0) * inv_r2;
        simd_double4 const dir_im =  fma(ikr_re, e_im,  ikr_im * e_re) * inv_r2;

        simd_double4 const zr = kr_v * rv;
        simd_double4 const zi = -ki_v * rv;
        simd_double4 pr = 0.0, pi_acc = (simd_double4)(-1.0 / 840.0);
        simd_double4 tr = fma(pr, zr, -pi_acc * zi) + (1.0 / 144.0);
        simd_double4 ti = fma(pr, zi,  pi_acc * zr);
        pr = tr; pi_acc = ti;
        tr = fma(pr, zr, -pi_acc * zi);
        ti = fma(pr, zi,  pi_acc * zr) + (1.0 / 30.0);
        pr = tr; pi_acc = ti;
        tr = fma(pr, zr, -pi_acc * zi) - (1.0 / 8.0);
        ti = fma(pr, zi,  pi_acc * zr);
        pr = tr; pi_acc = ti;
        tr = fma(pr, zr, -pi_acc * zi);
        ti = fma(pr, zi,  pi_acc * zr) - (1.0 / 3.0);
        pr = tr; pi_acc = ti;
        tr = fma(pr, zr, -pi_acc * zi) + 0.5;
        ti = fma(pr, zi,  pi_acc * zr);

        simd_double4 const ser_re = fma(kc2_re_v, tr, -kc2_im_v * ti);
        simd_double4 const ser_im = fma(kc2_re_v, ti,  kc2_im_v * tr);

        simd_long4 const small_m = ((kc_abs_v * rv) < 0.08);
        out_f1_re_v[b] = wv * simd_select(dir_re, ser_re, small_m);
        out_f1_im_v[b] = wv * simd_select(dir_im, ser_im, small_m);
    }
}

double _Complex oscq_eval_diag_patch_zone(
    const PSPOpenScreenCQPlan *p,
    int32_t col,
    double k_real,
    double gx,
    double gy,
    const simd_double4 *f1_re_v,
    const simd_double4 *f1_im_v
) {
    const OSCQPatch3D *pan = &p->patches[col];
    double const base_re = pan->stat_diag - pan->compliance;
    double const base_im = k_real * (gx * pan->lin_cx + gy * pan->lin_cy);
    int32_t const v4 = p->diag_vec4[col];
    if (v4 <= 0) {
        return base_re + I * base_im;
    }

    int32_t const off = p->diag_offset[col];
    const simd_double4 *ux_v = p->diag_ux_v + off;
    const simd_double4 *uy_v = p->diag_uy_v + off;
    const simd_double4 *r_v  = p->diag_r_v  + off;
    const simd_double4 *w_v  = p->diag_w_v  + off;

    simd_double4 const nkr_gx = (simd_double4)(-k_real * gx);
    simd_double4 const nkr_gy = (simd_double4)(-k_real * gy);

    simd_double4 acc_re = 0.0, acc_im = 0.0;
    for (int32_t b = 0; b < v4; ++b) {
        simd_double4 const beta  = fma(nkr_gx, ux_v[b], nkr_gy * uy_v[b]);
        simd_double4 const alpha = beta * r_v[b];

        simd_double4 sa, ca;
        oscq_sincos_d4(alpha, &sa, &ca);

        simd_double4 const f1r = f1_re_v[b];
        simd_double4 const f1i = f1_im_v[b];
        simd_double4 const t1_re = fma(ca, f1r, -sa * f1i);
        simd_double4 const t1_im = fma(ca, f1i,  sa * f1r);

        simd_double4 const shalf = oscq_sinc1_d4(0.5 * alpha);
        simd_double4 const g2_re = -0.5 * (shalf * shalf);

        simd_double4 const a2 = alpha * alpha;
        simd_double4 const ser_im = -alpha * fma(a2, fma(a2, 1.0 / 5040.0, -1.0 / 120.0), 1.0 / 6.0);
        simd_long4 const nz_m = (simd_abs(alpha) > 0.05);
        simd_double4 const dir_im = (sa - alpha) / simd_select((simd_double4)1.0, a2, nz_m);
        simd_double4 const g2_im = simd_select(ser_im, dir_im, nz_m);

        simd_double4 const wb2 = w_v[b] * (beta * beta);
        acc_re += fma(wb2, g2_re, t1_re);
        acc_im += fma(wb2, g2_im, t1_im);
    }

    return (base_re + simd_reduce_add(acc_re)) + I * (base_im + simd_reduce_add(acc_im));
}

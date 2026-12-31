//
//  psp_plate_general_geom.c
//  MUTE — Sparse Eigs Hook, Oblique Boundary Normal, Orthotropic Stiffness,
//         CSC Compression, 1D Stiffener Assembly & Rayleigh Radiation Integrals
//
#include "psp_plate_general_priv.h"
#include <dlfcn.h>
#include <stdatomic.h>

static _Atomic(PSPSparseEigsLowestHook) g_psp_plate_eigs_hook = NULL;

void psp_general_plate_register_eigs_hook(PSPSparseEigsLowestHook _Nullable hook) {
    atomic_store_explicit(&g_psp_plate_eigs_hook, hook, memory_order_release);
}

static PSPSparseEigsLowestHook _Nullable gp_resolve_eigs_hook(void) {
    PSPSparseEigsLowestHook hook = atomic_load_explicit(&g_psp_plate_eigs_hook, memory_order_acquire);
    if (hook) return hook;
    hook = (PSPSparseEigsLowestHook)dlsym(RTLD_DEFAULT, "psp_mute_linalg_eigs_lowest");
    if (hook) {
        atomic_store_explicit(&g_psp_plate_eigs_hook, hook, memory_order_release);
    }
    return hook;
}

int32_t psp_general_plate_solve_eigs(
    int32_t n,
    const long * _Nullable column_starts,
    const int * _Nullable row_indices,
    const double * _Nullable stiffness,
    const double * _Nullable mass,
    int32_t max_count,
    double max_eigenvalue,
    double shift,
    double ritz_tol,
    double certificate_tol,
    double * _Nullable out_eigenvalues,
    double * _Nullable out_eigenvectors,
    double * _Nullable out_residuals,
    PSPSparseEigsStatus * _Nullable out_status
) {
    if (n < 1 || max_count < 1 || !column_starts || !row_indices || !stiffness || !mass ||
        !out_eigenvalues || !out_eigenvectors || !isfinite(shift) || shift < 0.0 ||
        isnan(max_eigenvalue) || !(isfinite(ritz_tol) && ritz_tol > 0.0) ||
        !(isfinite(certificate_tol) && certificate_tol > 0.0)) {
        if (out_status) *out_status = PSP_EIGS_INVALID_ARGUMENT;
        return 0;
    }
    PSPSparseEigsLowestHook const hook = gp_resolve_eigs_hook();
    if (!hook) {
        if (out_status) *out_status = PSP_EIGS_NOT_CONVERGED;
        return 0;
    }
    int32_t const ret = hook(
        n, column_starts, row_indices, stiffness, mass,
        max_count, max_eigenvalue, shift, ritz_tol, certificate_tol,
        out_eigenvalues, out_eigenvectors, out_residuals
    );
    if (ret >= 0) {
        if (out_status) *out_status = PSP_EIGS_OK;
        return ret;
    }
    if (out_status) *out_status = (PSPSparseEigsStatus)(-ret);
    return 0;
}

void gp_estimate_boundary_normal(const PSPGeneralPlateConfig *cfg, double x, double y,
                                 double ax, double ay,
                                 double *out_nx, double *out_ny) {
    const double h_diag = hypot(ax, ay);
    if (!(h_diag > 1.0e-15)) {
        *out_nx = 0.0;
        *out_ny = 1.0;
        return;
    }

    double sx = 0.0, sy = 0.0;
    for (int m = 0; m < 4; ++m) {
        const double r_m = (0.25 + 0.30 * (double)m) * h_diag;
        const double inv_r = 1.0 / r_m;
        for (int k = 0; k < 64; ++k) {
            const double ang = (2.0 * M_PI * (double)k) / 64.0;
            const double ca = cos(ang), sa = sin(ang);
            if (!gp_domain_contains(cfg, x + r_m * ca, y + r_m * sa)) {
                sx += ca * inv_r;
                sy += sa * inv_r;
            }
        }
    }

    const double len0 = hypot(sx, sy);
    if (len0 <= 1.0e-12) {
        *out_nx = 0.0;
        *out_ny = 1.0;
        return;
    }
    const double n0x = sx / len0;
    const double n0y = sy / len0;
    const double t0x = -n0y;
    const double t0y =  n0x;

    const double delta = 0.05 * fmin(ax, ay);
    const double t_span = 1.25 * h_diag;
    const double dt_scan = (2.0 * t_span) / 64.0;

    bool found[2] = { false, false };
    double bx[2] = { 0.0, 0.0 };
    double by[2] = { 0.0, 0.0 };

    for (int si = 0; si < 2; ++si) {
        const double side = (si == 0) ? -1.0 : 1.0;
        const double qx = x + side * delta * t0x;
        const double qy = y + side * delta * t0y;

        double prev_t = -t_span;
        bool prev_in = gp_domain_contains(cfg, qx + prev_t * n0x, qy + prev_t * n0y);
        double best_abs = INFINITY;
        double best_t_in = 0.0, best_t_out = 0.0;

        for (int s = 1; s <= 64; ++s) {
            const double cur_t = -t_span + (double)s * dt_scan;
            const bool cur_in = gp_domain_contains(cfg, qx + cur_t * n0x, qy + cur_t * n0y);
            if (prev_in && !cur_in) {
                const double mid_abs = fabs(0.5 * (prev_t + cur_t));
                if (mid_abs < best_abs) {
                    best_abs = mid_abs;
                    best_t_in = prev_t;
                    best_t_out = cur_t;
                    found[si] = true;
                }
            }
            prev_t = cur_t;
            prev_in = cur_in;
        }

        if (found[si]) {
            double t_in = best_t_in, t_out = best_t_out;
            for (int it = 0; it < 28; ++it) {
                const double tm = 0.5 * (t_in + t_out);
                if (gp_domain_contains(cfg, qx + tm * n0x, qy + tm * n0y)) {
                    t_in = tm;
                } else {
                    t_out = tm;
                }
            }
            const double t_star = 0.5 * (t_in + t_out);
            bx[si] = qx + t_star * n0x;
            by[si] = qy + t_star * n0y;
        }
    }

    if (found[0] && found[1]) {
        const double dx = bx[1] - bx[0];
        const double dy = by[1] - by[0];
        double nx = dy;
        double ny = -dx;
        if (nx * n0x + ny * n0y < 0.0) {
            nx = -nx;
            ny = -ny;
        }
        const double nlen = hypot(nx, ny);
        if (nlen > 1.0e-12) {
            *out_nx = nx / nlen;
            *out_ny = ny / nlen;
            return;
        }
    }

    *out_nx = n0x;
    *out_ny = n0y;
}

void gp_rotated_Q(const PSPPlateParamsSI *si, double theta_rad, double Q[3][3]) {
    const double nu_xy = gp_clampd(si->poisson_xy, 0.0, 0.49);
    const double nu_yx = nu_xy * (si->Ey_Pa / fmax(1.0e5, si->Ex_Pa));
    const double denom = fmax(0.1, 1.0 - nu_xy * nu_yx);
    const double Q11 = si->Ex_Pa / denom;
    const double Q22 = si->Ey_Pa / denom;
    const double Q12 = nu_xy * si->Ey_Pa / denom;
    const double Q66 = si->Gxy_Pa;

    const double c = cos(theta_rad), s = sin(theta_rad);
    const double c2 = c * c, s2 = s * s, cs = c * s;
    const double c4 = c2 * c2, s4 = s2 * s2, c2s2 = c2 * s2;

    Q[0][0] = Q11 * c4 + 2.0 * (Q12 + 2.0 * Q66) * c2s2 + Q22 * s4;
    Q[1][1] = Q11 * s4 + 2.0 * (Q12 + 2.0 * Q66) * c2s2 + Q22 * c4;
    Q[0][1] = Q[1][0] = (Q11 + Q22 - 4.0 * Q66) * c2s2 + Q12 * (c4 + s4);
    Q[0][2] = Q[2][0] = (Q11 - Q12 - 2.0 * Q66) * c2 * cs + (Q12 - Q22 + 2.0 * Q66) * s2 * cs;
    Q[1][2] = Q[2][1] = (Q11 - Q12 - 2.0 * Q66) * s2 * cs + (Q12 - Q22 + 2.0 * Q66) * c2 * cs;
    Q[2][2] = (Q11 + Q22 - 2.0 * Q12 - 2.0 * Q66) * c2s2 + Q66 * (c4 + s4);
}

bool gp_trip_push(GPTripletVec *vec, int32_t r, int32_t c, double kv, double mv) {
    if (kv == 0.0 && mv == 0.0) return true;
    if (vec->count == vec->cap) {
        size_t next = (vec->cap == 0) ? 4096 : (vec->cap * 2);
        GPTriplet *buf = (GPTriplet *)realloc(vec->data, next * sizeof(GPTriplet));
        if (!buf) return false;
        vec->data = buf;
        vec->cap = next;
    }
    int32_t row = (r >= c) ? r : c;
    int32_t col = (r >= c) ? c : r;
    vec->data[vec->count++] = (GPTriplet){ row, col, kv, mv };
    return true;
}

bool gp_compress_csc(GPTripletVec *vec, int32_t n_free,
                     long * _Nullable * _Nonnull out_col_starts,
                     int * _Nullable * _Nonnull out_row_indices,
                     double * _Nullable * _Nonnull out_k_vals,
                     double * _Nullable * _Nonnull out_m_vals) {
    *out_col_starts = NULL; *out_row_indices = NULL;
    *out_k_vals = NULL; *out_m_vals = NULL;
    if (vec->count == 0 || n_free <= 0 || !vec->data) return false;

    const size_t n_trips = vec->count;
    size_t *counts = (size_t *)calloc((size_t)(n_free + 1), sizeof(size_t));
    size_t *cursor = (size_t *)calloc((size_t)(n_free + 1), sizeof(size_t));
    GPTriplet *sorted = (GPTriplet *)malloc(n_trips * sizeof(GPTriplet));
    if (!counts || !cursor || !sorted) {
        free(counts); free(cursor); free(sorted);
        return false;
    }

    for (size_t i = 0; i < n_trips; ++i) cursor[vec->data[i].row + 1]++;
    for (int32_t r = 0; r < n_free; ++r) cursor[r + 1] += cursor[r];
    for (size_t i = 0; i < n_trips; ++i) sorted[cursor[vec->data[i].row]++] = vec->data[i];

    for (size_t i = 0; i < n_trips; ++i) counts[sorted[i].col + 1]++;
    for (int32_t c = 0; c < n_free; ++c) counts[c + 1] += counts[c];
    memcpy(cursor, counts, (size_t)n_free * sizeof(size_t));
    for (size_t i = 0; i < n_trips; ++i) vec->data[cursor[sorted[i].col]++] = sorted[i];
    free(cursor);
    free(sorted);
    sorted = vec->data;

    long *col_starts = (long *)calloc((size_t)(n_free + 1), sizeof(long));
    if (!col_starts) { free(counts); return false; }

    size_t nnz = 0;
    for (int32_t c = 0; c < n_free; ++c) {
        col_starts[c] = (long)nnz;
        const size_t s = counts[c], e = counts[c + 1];
        if (s >= e) continue;
        sorted[nnz++] = sorted[s];
        for (size_t i = s + 1; i < e; ++i) {
            if (sorted[nnz - 1].row == sorted[i].row) {
                sorted[nnz - 1].k_val += sorted[i].k_val;
                sorted[nnz - 1].m_val += sorted[i].m_val;
            } else {
                sorted[nnz++] = sorted[i];
            }
        }
    }
    col_starts[n_free] = (long)nnz;
    free(counts);

    int *row_indices = (int *)malloc(nnz * sizeof(int));
    double *k_vals = (double *)malloc(nnz * sizeof(double));
    double *m_vals = (double *)malloc(nnz * sizeof(double));
    if (!row_indices || !k_vals || !m_vals) {
        free(col_starts); free(row_indices); free(k_vals); free(m_vals);
        return false;
    }
    for (size_t i = 0; i < nnz; ++i) {
        row_indices[i] = sorted[i].row;
        k_vals[i] = sorted[i].k_val;
        m_vals[i] = sorted[i].m_val;
    }
    *out_col_starts = col_starts;
    *out_row_indices = row_indices;
    *out_k_vals = k_vals;
    *out_m_vals = m_vals;
    return true;
}

bool gp_assemble_beam_pt(double x, double y, double tx, double ty, double ds,
                         double EI, double GJ, double mu, double I_rot,
                         int32_t NX, int32_t NY, double ax, double ay,
                         const bool *elem_active, const int32_t *dof_map,
                         const double *node_nx, const double *node_ny,
                         GPTripletVec *trips) {
    const int32_t ex = (int32_t)floor(x / ax);
    const int32_t ey = (int32_t)floor(y / ay);
    if (ex < 0 || ex >= NX || ey < 0 || ey >= NY) return true;
    if (!elem_active[ey * NX + ex]) return true;

    const int32_t nodes_x = NX + 1;
    const int32_t ix_map[4] = {0, 2, 0, 2};
    const int32_t iy_map[4] = {0, 0, 2, 2};
    const double sx = (x - (double)ex * ax) / ax;
    const double sy = (y - (double)ey * ay) / ay;
    double Hx[4], dHx[4], d2Hx[4], Hy[4], dHy[4], d2Hy[4];
    gp_hermite_1d(sx, ax, Hx, dHx, d2Hx);
    gp_hermite_1d(sy, ay, Hy, dHy, d2Hy);

    const int32_t corners[4] = {
        ey * nodes_x + ex, ey * nodes_x + (ex + 1),
        (ey + 1) * nodes_x + ex, (ey + 1) * nodes_x + (ex + 1)
    };
    int32_t gd[16];
    double Nw[16], Nss[16], Ntn[16], Nn[16];
    const double tx2 = tx * tx, ty2 = ty * ty, txy = tx * ty, txy2 = 2.0 * txy, tx2_m_ty2 = tx2 - ty2;

    for (int c = 0; c < 4; ++c) {
        const int hx0 = ix_map[c], hy0 = iy_map[c], b = c * 4;
        for (int d = 0; d < 4; ++d) gd[b + d] = dof_map[corners[c] * 4 + d];

        const double nw0 = Hx[hx0] * Hy[hy0],       nw1 = Hx[hx0 + 1] * Hy[hy0];
        const double nw2 = Hx[hx0] * Hy[hy0 + 1],   nw3 = Hx[hx0 + 1] * Hy[hy0 + 1];
        const double nwx0 = dHx[hx0] * Hy[hy0],     nwx1 = dHx[hx0 + 1] * Hy[hy0];
        const double nwx2 = dHx[hx0] * Hy[hy0 + 1], nwx3 = dHx[hx0 + 1] * Hy[hy0 + 1];
        const double nwy0 = Hx[hx0] * dHy[hy0],     nwy1 = Hx[hx0 + 1] * dHy[hy0];
        const double nwy2 = Hx[hx0] * dHy[hy0 + 1], nwy3 = Hx[hx0 + 1] * dHy[hy0 + 1];
        const double nxx0 = d2Hx[hx0] * Hy[hy0],     nxx1 = d2Hx[hx0 + 1] * Hy[hy0];
        const double nxx2 = d2Hx[hx0] * Hy[hy0 + 1], nxx3 = d2Hx[hx0 + 1] * Hy[hy0 + 1];
        const double nyy0 = Hx[hx0] * d2Hy[hy0],     nyy1 = Hx[hx0 + 1] * d2Hy[hy0];
        const double nyy2 = Hx[hx0] * d2Hy[hy0 + 1], nyy3 = Hx[hx0 + 1] * d2Hy[hy0 + 1];
        const double nxy0 = dHx[hx0] * dHy[hy0],     nxy1 = dHx[hx0 + 1] * dHy[hy0];
        const double nxy2 = dHx[hx0] * dHy[hy0 + 1], nxy3 = dHx[hx0 + 1] * dHy[hy0 + 1];

        Nw[b + 0] = nw0; Nw[b + 1] = nw1; Nw[b + 2] = nw2; Nw[b + 3] = nw3;
        Nss[b + 0] = tx2 * nxx0 + txy2 * nxy0 + ty2 * nyy0;
        Nss[b + 1] = tx2 * nxx1 + txy2 * nxy1 + ty2 * nyy1;
        Nss[b + 2] = tx2 * nxx2 + txy2 * nxy2 + ty2 * nyy2;
        Nss[b + 3] = tx2 * nxx3 + txy2 * nxy3 + ty2 * nyy3;
        Ntn[b + 0] = -txy * (nxx0 - nyy0) + tx2_m_ty2 * nxy0;
        Ntn[b + 1] = -txy * (nxx1 - nyy1) + tx2_m_ty2 * nxy1;
        Ntn[b + 2] = -txy * (nxx2 - nyy2) + tx2_m_ty2 * nxy2;
        Ntn[b + 3] = -txy * (nxx3 - nyy3) + tx2_m_ty2 * nxy3;
        Nn[b + 0] = -ty * nwx0 + tx * nwy0;
        Nn[b + 1] = -ty * nwx1 + tx * nwy1;
        Nn[b + 2] = -ty * nwx2 + tx * nwy2;
        Nn[b + 3] = -ty * nwx3 + tx * nwy3;

        if (gd[b + 2] == -2) {
            const double nx = node_nx[corners[c]], ny = node_ny[corners[c]];
            gp_fold_oblique(&Nw[b], nx, ny);
            gp_fold_oblique(&Nss[b], nx, ny);
            gp_fold_oblique(&Ntn[b], nx, ny);
            gp_fold_oblique(&Nn[b], nx, ny);
        }
    }

    for (int i = 0; i < 16; ++i) {
        if (gd[i] < 0) continue;
        for (int j = i; j < 16; ++j) {
            if (gd[j] < 0) continue;
            const double kv = (EI * Nss[i] * Nss[j] + GJ * Ntn[i] * Ntn[j]) * ds;
            const double mv = (mu * Nw[i] * Nw[j] + I_rot * Nn[i] * Nn[j]) * ds;
            if (!gp_trip_push(trips, gd[i], gd[j], kv, mv)) return false;
        }
    }
    return true;
}

void gp_build_stencil(double x, double y, bool is_slope, double sx_dir, double sy_dir,
                      int32_t NX, int32_t NY, double ax, double ay,
                      const bool *elem_active, const int32_t *dof_map,
                      const double *node_nx, const double *node_ny,
                      GPStencil *out) {
    out->count = 0;
    int32_t ex = (int32_t)floor(gp_clampd(x, 0.0, (double)NX * ax - 1e-9) / ax);
    int32_t ey = (int32_t)floor(gp_clampd(y, 0.0, (double)NY * ay - 1e-9) / ay);
    if (ex < 0) ex = 0;
    if (ex >= NX) ex = NX - 1;
    if (ey < 0) ey = 0;
    if (ey >= NY) ey = NY - 1;

    if (!elem_active[ey * NX + ex]) {
        double best_d2 = INFINITY;
        int32_t bx = -1, by = -1;
        for (int32_t j = 0; j < NY; ++j) {
            for (int32_t i = 0; i < NX; ++i) {
                if (!elem_active[j * NX + i]) continue;
                double cx = ((double)i + 0.5) * ax, cy = ((double)j + 0.5) * ay;
                double d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
                if (d2 < best_d2) { best_d2 = d2; bx = i; by = j; }
            }
        }
        if (bx < 0) return;
        ex = bx; ey = by;
    }

    const double sx = gp_clampd((x - (double)ex * ax) / ax, 0.0, 1.0);
    const double sy = gp_clampd((y - (double)ey * ay) / ay, 0.0, 1.0);
    double Hx[4], dHx[4], d2Hx[4], Hy[4], dHy[4], d2Hy[4];
    gp_hermite_1d(sx, ax, Hx, dHx, d2Hx);
    gp_hermite_1d(sy, ay, Hy, dHy, d2Hy);

    const int32_t nodes_x = NX + 1;
    const int32_t corners[4] = {
        ey * nodes_x + ex, ey * nodes_x + (ex + 1),
        (ey + 1) * nodes_x + ex, (ey + 1) * nodes_x + (ex + 1)
    };
    const int32_t ix_map[4] = {0, 2, 0, 2};
    const int32_t iy_map[4] = {0, 0, 2, 2};

    for (int c = 0; c < 4; ++c) {
        const int hx0 = ix_map[c], hy0 = iy_map[c];
        int32_t gd[4];
        for (int d = 0; d < 4; ++d) gd[d] = dof_map[corners[c] * 4 + d];
        double w[4];
        if (!is_slope) {
            w[0] = Hx[hx0]     * Hy[hy0];
            w[1] = Hx[hx0 + 1] * Hy[hy0];
            w[2] = Hx[hx0]     * Hy[hy0 + 1];
            w[3] = Hx[hx0 + 1] * Hy[hy0 + 1];
        } else {
            w[0] = sx_dir * (dHx[hx0]     * Hy[hy0])     + sy_dir * (Hx[hx0]     * dHy[hy0]);
            w[1] = sx_dir * (dHx[hx0 + 1] * Hy[hy0])     + sy_dir * (Hx[hx0 + 1] * dHy[hy0]);
            w[2] = sx_dir * (dHx[hx0]     * Hy[hy0 + 1]) + sy_dir * (Hx[hx0]     * dHy[hy0 + 1]);
            w[3] = sx_dir * (dHx[hx0 + 1] * Hy[hy0 + 1]) + sy_dir * (Hx[hx0 + 1] * dHy[hy0 + 1]);
        }
        if (gd[2] == -2) {
            gp_fold_oblique(w, node_nx[corners[c]], node_ny[corners[c]]);
        }
        for (int d = 0; d < 4; ++d) {
            if (gd[d] >= 0 && fabs(w[d]) > 1e-18) {
                out->dof[out->count] = gd[d];
                out->weight[out->count] = w[d];
                out->count++;
            }
        }
    }
}

static void gp_sinc_and_slope(int32_t n, const double *x, double *s, double *ds, double *sn, double *cs) {
    if (n <= 0) return;
    int ni = (int)n;
    vvsincos(sn, cs, x, &ni);
    for (int32_t i = 0; i < n; ++i) {
        const double xi = x[i];
        const double si = (xi > 1e-8) ? (sn[i] / xi) : fma(xi * xi, -1.0 / 6.0, 1.0);
        s[i] = si;
        if (xi <= 0.1) {
            const double x2 = xi * xi;
            ds[i] = xi * fma(x2, fma(x2, fma(x2, 1.0 / 45360.0, -1.0 / 840.0), 1.0 / 30.0), -1.0 / 3.0);
        } else {
            ds[i] = (cs[i] - si) / xi;
        }
    }
}

double gp_rayleigh_s2(int32_t P, double k_wave, double k_baffle,
                      const double *dist_mat, const double *hx, const double *hy,
                      const double *psi, double *out_ds2_dk) {
    *out_ds2_dk = 0.0;
    if (P <= 0 || !(k_wave > 0.0)) return 0.0;
    double *buf = (double *)malloc((size_t)P * 11 * sizeof(double));
    if (!buf) return 0.0;
    double *arg = buf, *sx = buf + P, *dsx = buf + 2*P, *sy = buf + 3*P, *dsy = buf + 4*P;
    double *sn = buf + 5*P, *cs = buf + 6*P, *w = buf + 7*P, *dw = buf + 8*P;
    double *spq = buf + 9*P, *dspq = buf + 10*P;

    for (int32_t p = 0; p < P; ++p) arg[p] = k_wave * hx[p];
    gp_sinc_and_slope(P, arg, sx, dsx, sn, cs);
    for (int32_t p = 0; p < P; ++p) arg[p] = k_wave * hy[p];
    gp_sinc_and_slope(P, arg, sy, dsy, sn, cs);

    double q_sum = 0.0, dq_sum = 0.0;
    for (int32_t p = 0; p < P; ++p) {
        w[p] = psi[p] * (sx[p] * sy[p]);
        dw[p] = psi[p] * fma(hx[p] * dsx[p], sy[p], hy[p] * sx[p] * dsy[p]);
        q_sum = fma(w[p], w[p], q_sum);
        dq_sum = fma(2.0 * w[p], dw[p], dq_sum);
    }
    for (int32_t p = 0; p + 1 < P; ++p) {
        const double wp = w[p], dwp = dw[p];
        if (wp == 0.0 && dwp == 0.0) continue;
        const int32_t rem = P - p - 1;
        const double *d_row = dist_mat + (size_t)p * (size_t)P + (size_t)(p + 1);
        for (int32_t j = 0; j < rem; ++j) arg[j] = k_wave * d_row[j];
        gp_sinc_and_slope(rem, arg, spq, dspq, sn, cs);
        double ws = 0.0, dws = 0.0, wds = 0.0;
        for (int32_t j = 0; j < rem; ++j) {
            const int32_t q = p + 1 + j;
            ws = fma(w[q], spq[j], ws);
            dws = fma(dw[q], spq[j], dws);
            wds = fma(w[q] * d_row[j], dspq[j], wds);
        }
        q_sum = fma(2.0 * wp, ws, q_sum);
        dq_sum += 2.0 * (fma(dwp, ws, wp * dws) + wp * wds);
    }
    free(buf);

    if (!(q_sum > 0.0)) return 0.0;
    const double k2 = k_wave * k_wave, kb2 = k_baffle * k_baffle;
    const double den = k2 + kb2;
    const double g2 = k2 / den;
    const double dg2 = (2.0 * k_wave * kb2) / (den * den);
    *out_ds2_dk = fma(dq_sum, g2, q_sum * dg2);
    return q_sum * g2;
}

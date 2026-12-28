//
//  psp_plate_general.c
//  MUTE — Instrument-Agnostic 2D Arbitrary-Planform Orthotropic C1 Hermite Plate FEM
//         + Passive 2-Port Foster Above-Band Continuum Completion
//
#include "psp_plate_general.h"
#include "gl_quadrature.h"
#include <Accelerate/Accelerate.h>
#include <dlfcn.h>
#include <simd/simd.h>
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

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

static void gp_compute_mode_residuals(int32_t n,
                                      long *col_starts,
                                      int *row_indices,
                                      double *k_vals,
                                      double *m_vals,
                                      int32_t count,
                                      const double *lam,
                                      double *modes,
                                      double *out_res) {
    if (count <= 0 || n <= 0) return;
    double *kx = (double *)calloc((size_t)n * (size_t)count, sizeof(double));
    double *mx = (double *)calloc((size_t)n * (size_t)count, sizeof(double));
    if (!kx || !mx) { free(kx); free(mx); return; }

    SparseAttributes_t sym_lo = {0};
    sym_lo.triangle = SparseLowerTriangle;
    sym_lo.kind = SparseSymmetric;
    SparseMatrixStructure st = {
        .rowCount = n,
        .columnCount = n,
        .columnStarts = col_starts,
        .rowIndices = row_indices,
        .attributes = sym_lo,
        .blockSize = 1
    };
    SparseMatrix_Double K_sp = { .structure = st, .data = k_vals };
    SparseMatrix_Double M_sp = { .structure = st, .data = m_vals };
    DenseMatrix_Double X_dm  = { .rowCount = n, .columnCount = count, .columnStride = n, .attributes = {0}, .data = modes };
    DenseMatrix_Double KX_dm = { .rowCount = n, .columnCount = count, .columnStride = n, .attributes = {0}, .data = kx };
    DenseMatrix_Double MX_dm = { .rowCount = n, .columnCount = count, .columnStride = n, .attributes = {0}, .data = mx };
    SparseMultiply(K_sp, X_dm, KX_dm);
    SparseMultiply(M_sp, X_dm, MX_dm);

    for (int32_t m = 0; m < count; ++m) {
        double *kc = kx + (size_t)m * (size_t)n;
        const double *mc = mx + (size_t)m * (size_t)n;
        double const lm = lam[m];
        double const kn = cblas_dnrm2(n, kc, 1);
        double const mn = cblas_dnrm2(n, mc, 1);
        cblas_daxpy(n, -lm, mc, 1, kc, 1);
        double const rn = cblas_dnrm2(n, kc, 1);
        out_res[m] = rn / fmax(1.0e-30, kn + fabs(lm) * mn);
    }
    free(kx);
    free(mx);
}

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double gp_clampd(double x, double lo, double hi) {
    return simd_clamp(x, lo, hi);
}

static inline int32_t gp_clampi(int32_t x, int32_t lo, int32_t hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline double gp_sinc1(double x) {
    return (fabs(x) > 1.0e-8) ? (sin(x) / x) : fma(x * x, -1.0 / 6.0, 1.0);
}

static inline void gp_hermite_1d(double s, double a, double H[4], double dH[4], double d2H[4]) {
    const double s2 = s * s, s3 = s2 * s;
    const double inv_a = 1.0 / a, inv_a2 = inv_a * inv_a;
    H[0] = 1.0 - 3.0 * s2 + 2.0 * s3;
    H[1] = a * (s - 2.0 * s2 + s3);
    H[2] = 3.0 * s2 - 2.0 * s3;
    H[3] = a * (-s2 + s3);

    dH[0] = (-6.0 * s + 6.0 * s2) * inv_a;
    dH[1] = 1.0 - 4.0 * s + 3.0 * s2;
    dH[2] = (6.0 * s - 6.0 * s2) * inv_a;
    dH[3] = -2.0 * s + 3.0 * s2;

    d2H[0] = (-6.0 + 12.0 * s) * inv_a2;
    d2H[1] = (-4.0 + 6.0 * s) * inv_a;
    d2H[2] = (6.0 - 12.0 * s) * inv_a2;
    d2H[3] = (-2.0 + 6.0 * s) * inv_a;
}

/* Fold oblique boundary corner DOFs: w_x = n_x * w_n, w_y = n_y * w_n (tangential slope = 0). */
static inline void gp_fold_oblique(double B[4], double nx, double ny) {
    B[1] = nx * B[1] + ny * B[2];
    B[2] = 0.0;
}

static inline bool gp_domain_contains(const PSPGeneralPlateConfig *cfg, double x, double y) {
    const double lx = cfg->base.width_x_m;
    const double ly = cfg->base.length_y_m;
    if (x < -1e-12 || x > lx + 1e-12 || y < -1e-12 || y > ly + 1e-12) return false;
    if (cfg->contains_fn) {
        return cfg->contains_fn(x, y, cfg->contains_ctx);
    }
    return (x > 0.0 && x < lx && y > 0.0 && y < ly);
}

static inline double gp_thickness_at(const PSPGeneralPlateConfig *cfg, double x, double y) {
    if (cfg->thickness_fn) {
        return fmax(1.0e-4, cfg->thickness_fn(x, y, cfg->thickness_ctx));
    }
    const double nx = 2.0 * (x / cfg->base.width_x_m) - 1.0;
    const double ny = 2.0 * (y / cfg->base.length_y_m) - 1.0;
    const double r2 = gp_clampd(0.5 * (nx * nx + ny * ny), 0.0, 1.0);
    return fmax(1.0e-4, fma(cfg->base.edge_thickness_m - cfg->base.center_thickness_m, r2, cfg->base.center_thickness_m));
}

/* Estimate outward boundary unit normal at a boundary node via 4-ring 64-angle bracketing
 * followed by 28-step bisection along two offset parallel rays (< 1e-6 rad accuracy). */
static void gp_estimate_boundary_normal(const PSPGeneralPlateConfig *cfg, double x, double y,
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

/* Rotated plane-stress orthotropic stiffness matrix Q(theta) in Voigt order (xx, yy, xy) [Pa]. */
static void gp_rotated_Q(const PSPPlateParamsSI *si, double theta_rad, double Q[3][3]) {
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

typedef struct {
    int32_t row, col;
    double k_val, m_val;
} GPTriplet;

typedef struct {
    GPTriplet *data;
    size_t count;
    size_t cap;
} GPTripletVec;

static bool gp_trip_push(GPTripletVec *vec, int32_t r, int32_t c, double kv, double mv) {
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

static bool gp_compress_csc(GPTripletVec *vec, int32_t n_free,
                            long **out_col_starts, int **out_row_indices,
                            double **out_k_vals, double **out_m_vals) {
    *out_col_starts = NULL; *out_row_indices = NULL;
    *out_k_vals = NULL; *out_m_vals = NULL;
    if (vec->count == 0 || n_free <= 0) return false;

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

/* Assemble one integration point of a 1D stiffener (rib or curved/torsional bridge) onto C1 Hermite DOFs. */
static bool gp_assemble_beam_pt(double x, double y, double tx, double ty, double ds,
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

typedef struct {
    int32_t count;
    int32_t dof[16];
    double weight[16];
} GPStencil;

static void gp_build_stencil(double x, double y, bool is_slope, double sx_dir, double sy_dir,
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

    /* If point lies just outside an active element, snap to nearest active element */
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

/* Rayleigh sinc(x) = sin(x)/x and exact derivative without small-x cancellation. */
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

static double gp_rayleigh_s2(int32_t P, double k_wave, double k_baffle,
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

struct PSPGeneralPlate {
    PSPPlateParamsSI si;
    double grain_angle_rad;
    double dt;
    double area_m2;
    double baffle_radius_m;
    double max_cert_residual;
    double air_density;
    double sound_speed;
    int32_t num_pins;
    int32_t num_zones;
    int32_t num_modes;
    int32_t num_dofs;
    int32_t vis_nx;
    int32_t vis_ny;

    /* Per-mode arrays [num_modes] */
    double *mode_freq_hz;
    double *omega_vac;
    double *omega;
    double *sigma;
    double *rot_cos;
    double *rot_sin;
    double *u;
    double *v;
    double *air_mass_per_rho;
    double *air_alpha_cur;
    double *rayleigh_s2_ref;
    double *rayleigh_k_ref;
    double *rayleigh_ds2_dk;

    /* Coupling matrices */
    double *phi_to_mode;        /* [num_pins * num_modes] */
    double *slope_to_mode;      /* [num_pins * num_modes] */
    double *mode_to_zone_area;  /* [num_zones * num_modes] */
    double *zone_centers_xyz;   /* [num_zones * 3] */
    double *pin_xy;             /* [num_pins * 2] */
    double *pin_thickness_m;    /* [num_pins] */
    double *pin_y_span_m;       /* [num_pins] */
    int32_t *pin_zone;          /* [num_pins] */
    double *gram_phi_sq;        /* [num_pins] */
    double *gram_slope_sq;      /* [num_pins] */
    double *gram_cross;         /* [num_pins] */
    float  *vis_phi;            /* [vis_nx * vis_ny * num_modes] or NULL */

    /* RT-safe scratch buffers (allocated once at init, never in step) */
    double *scratch_modal_f;    /* [32 * num_modes] */
    double *scratch_modal_a;    /* [32 * num_modes] */
};

void psp_general_plate_destroy(PSPGeneralPlate *p) {
    if (!p) return;
    free(p->mode_freq_hz); free(p->omega_vac); free(p->omega); free(p->sigma);
    free(p->rot_cos); free(p->rot_sin); free(p->u); free(p->v);
    free(p->air_mass_per_rho); free(p->air_alpha_cur);
    free(p->rayleigh_s2_ref); free(p->rayleigh_k_ref); free(p->rayleigh_ds2_dk);
    free(p->phi_to_mode); free(p->slope_to_mode); free(p->mode_to_zone_area);
    free(p->zone_centers_xyz); free(p->pin_xy); free(p->pin_thickness_m); free(p->pin_y_span_m); free(p->pin_zone);
    free(p->gram_phi_sq); free(p->gram_slope_sq); free(p->gram_cross);
    free(p->vis_phi);
    free(p->scratch_modal_f); free(p->scratch_modal_a);
    free(p);
}

void psp_general_plate_reset(PSPGeneralPlate *p) {
    if (!p || p->num_modes <= 0) return;
    memset(p->u, 0, (size_t)p->num_modes * sizeof(double));
    memset(p->v, 0, (size_t)p->num_modes * sizeof(double));
}

static void gp_recompute_gram(PSPGeneralPlate *p) {
    const int32_t P = p->num_pins, M = p->num_modes;
    for (int32_t k = 0; k < P; ++k) {
        const double *phi = p->phi_to_mode + (size_t)k * (size_t)M;
        const double *slp = p->slope_to_mode + (size_t)k * (size_t)M;
        double g0 = 0.0, g1 = 0.0, gx = 0.0;
        for (int32_t m = 0; m < M; ++m) {
            g0 = fma(phi[m], phi[m], g0);
            g1 = fma(slp[m], slp[m], g1);
            gx = fma(phi[m], slp[m], gx);
        }
        p->gram_phi_sq[k] = g0;
        p->gram_slope_sq[k] = g1;
        p->gram_cross[k] = gx;
    }
}

void psp_general_plate_update_damping_air(PSPGeneralPlate *p,
                                          double loss_factor,
                                          double air_density_kg_m3,
                                          double speed_of_sound_m_s) {
    if (!p || p->num_modes <= 0) return;
    const double eta = gp_clampd(loss_factor, 1.0e-5, 0.5);
    const double rho = (isfinite(air_density_kg_m3) && air_density_kg_m3 >= 0.0) ? air_density_kg_m3 : 1.204;
    const double c0  = (isfinite(speed_of_sound_m_s) && speed_of_sound_m_s > 50.0) ? speed_of_sound_m_s : 343.0;
    p->si.wood_loss_factor = eta;
    p->air_density = rho;
    p->sound_speed = c0;

    const int32_t M = p->num_modes;
    const int32_t P = p->num_pins;
    const int32_t Z = p->num_zones;
    const double dt = p->dt;

    for (int32_t m = 0; m < M; ++m) {
        const double new_alpha = (rho > 0.0) ? (1.0 / sqrt(fma(rho, p->air_mass_per_rho[m], 1.0))) : 1.0;
        const double old_alpha = (p->air_alpha_cur[m] > 0.0) ? p->air_alpha_cur[m] : 1.0;
        const double ratio = new_alpha / old_alpha;
        if (fabs(ratio - 1.0) > 1.0e-12) {
            for (int32_t k = 0; k < P; ++k) {
                p->phi_to_mode[(size_t)k * M + m] *= ratio;
                p->slope_to_mode[(size_t)k * M + m] *= ratio;
            }
            for (int32_t z = 0; z < Z; ++z) {
                p->mode_to_zone_area[(size_t)z * M + m] *= ratio;
            }
            p->air_alpha_cur[m] = new_alpha;
        }
        const double om = p->omega_vac[m] * new_alpha;
        p->omega[m] = om;
        p->mode_freq_hz[m] = om / (2.0 * M_PI);

        double sig_rad = 0.0;
        if (rho > 0.0) {
            const double k_cur = om / c0;
            const double s2 = fmax(0.0, fma(k_cur - p->rayleigh_k_ref[m], p->rayleigh_ds2_dk[m], p->rayleigh_s2_ref[m]));
            /* Radiation damping sigma_rad = (rho * omega^2 / (8 pi c0)) * S_rad^2(k) * alpha^2 */
            sig_rad = (rho * om * om / (8.0 * M_PI * c0)) * s2 * (new_alpha * new_alpha);
        }
        const double sig = 0.5 * eta * om + sig_rad;
        p->sigma[m] = sig;
        const double r = exp(-sig * dt);
        p->rot_cos[m] = r * cos(om * dt);
        p->rot_sin[m] = r * sin(om * dt);
    }
    gp_recompute_gram(p);
}

PSPGeneralPlate * _Nullable psp_general_plate_create(
    const PSPGeneralPlateConfig *cfg,
    const PSPPlateStiffener1D * _Nullable stiffeners,
    int32_t num_stiffeners,
    const PSPPlatePinSpec *pins,
    int32_t num_pins,
    const PSPPlateZoneBounds * _Nullable zones,
    int32_t num_zones,
    double default_plane_z_m,
    PSPSparseEigsStatus * _Nullable out_status) {
    if (out_status) *out_status = PSP_EIGS_INVALID_ARGUMENT;
    if (!cfg || !pins || num_pins < 1 ||
        !(cfg->base.width_x_m > 0.0 && cfg->base.length_y_m > 0.0 &&
          cfg->base.density_kg_m3 > 0.0 && cfg->base.Ex_Pa > 0.0 && cfg->base.Ey_Pa > 0.0 && cfg->base.Gxy_Pa > 0.0 &&
          isfinite(cfg->base.crown_arch_stiffness) && isfinite(cfg->base.rim_rot_stiffness))) {
        return NULL;
    }

    const int32_t NX = (cfg->nx >= 2 && cfg->nx <= 64) ? cfg->nx : 16;
    const int32_t NY = (cfg->ny >= 2 && cfg->ny <= 64) ? cfg->ny : 14;
    const int32_t ZONES = (num_zones >= 1) ? num_zones : 4;
    const double lx = cfg->base.width_x_m;
    const double ly = cfg->base.length_y_m;
    const double ax = lx / (double)NX;
    const double ay = ly / (double)NY;
    const double fs = (cfg->sample_rate_hz > 8000.0) ? cfg->sample_rate_hz : 48000.0;
    const double dt = 1.0 / fs;

    const int32_t nodes_x = NX + 1;
    const int32_t nodes_y = NY + 1;
    const int32_t num_nodes = nodes_x * nodes_y;
    const int32_t num_elems = NX * NY;

    bool *elem_active = (bool *)calloc((size_t)num_elems, sizeof(bool));
    uint8_t *node_touched = (uint8_t *)calloc((size_t)num_nodes, sizeof(uint8_t));
    uint8_t *node_is_bdy = (uint8_t *)calloc((size_t)num_nodes, sizeof(uint8_t));
    int32_t *dof_map = (int32_t *)malloc((size_t)num_nodes * 4 * sizeof(int32_t));
    double *node_nx = (double *)calloc((size_t)num_nodes, sizeof(double));
    double *node_ny = (double *)calloc((size_t)num_nodes, sizeof(double));
    if (!elem_active || !node_touched || !node_is_bdy || !dof_map || !node_nx || !node_ny) {
        free(elem_active); free(node_touched); free(node_is_bdy);
        free(dof_map); free(node_nx); free(node_ny);
        return NULL;
    }

    int32_t active_elems = 0;
    for (int32_t ey = 0; ey < NY; ++ey) {
        for (int32_t ex = 0; ex < NX; ++ex) {
            const double cx = ((double)ex + 0.5) * ax;
            const double cy = ((double)ey + 0.5) * ay;
            if (gp_domain_contains(cfg, cx, cy)) {
                elem_active[ey * NX + ex] = true;
                active_elems++;
                node_touched[ey * nodes_x + ex] = 1;
                node_touched[ey * nodes_x + ex + 1] = 1;
                node_touched[(ey + 1) * nodes_x + ex] = 1;
                node_touched[(ey + 1) * nodes_x + ex + 1] = 1;
            }
        }
    }
    if (active_elems == 0) {
        free(elem_active); free(node_touched); free(node_is_bdy);
        free(dof_map); free(node_nx); free(node_ny);
        return NULL;
    }

    /* Classify boundary nodes: any touched node touching < 4 active elements (or on outer box edge). */
    for (int32_t ny_i = 0; ny_i < nodes_y; ++ny_i) {
        for (int32_t nx_i = 0; nx_i < nodes_x; ++nx_i) {
            const int32_t nid = ny_i * nodes_x + nx_i;
            if (!node_touched[nid]) continue;
            int adj = 0;
            for (int dy = -1; dy <= 0; ++dy) {
                for (int dx = -1; dx <= 0; ++dx) {
                    int ex = nx_i + dx, ey = ny_i + dy;
                    if (ex >= 0 && ex < NX && ey >= 0 && ey < NY && elem_active[ey * NX + ex]) adj++;
                }
            }
            if (adj < 4) {
                node_is_bdy[nid] = 1;
                gp_estimate_boundary_normal(cfg, (double)nx_i * ax, (double)ny_i * ay,
                                            ax, ay, &node_nx[nid], &node_ny[nid]);
            }
        }
    }

    /* Assign free DOFs (Bogner-Fox-Schmit C1 Hermite):
     * - Interior nodes: 4 free DOFs (w, wx, wy, wxy)
     * - Boundary nodes: w=0, tangential slope=0, normal slope free (or folded onto slot 1 with slot 2 = -2 on interior
     *   oblique staircase corners), and mixed cross-derivative wxy = d_s w_n (slot 3) ALWAYS free to prevent C1 locking! */
    int32_t n_free = 0;
    for (int32_t i = 0; i < num_nodes * 4; ++i) dof_map[i] = -1;
    for (int32_t ny_i = 0; ny_i < nodes_y; ++ny_i) {
        for (int32_t nx_i = 0; nx_i < nodes_x; ++nx_i) {
            const int32_t nid = ny_i * nodes_x + nx_i;
            if (!node_touched[nid]) continue;
            if (!node_is_bdy[nid]) {
                dof_map[nid * 4 + 0] = n_free++;
                dof_map[nid * 4 + 1] = n_free++;
                dof_map[nid * 4 + 2] = n_free++;
                dof_map[nid * 4 + 3] = n_free++;
            } else {
                const bool sw = (nx_i > 0  && ny_i > 0  && elem_active[(ny_i - 1) * NX + (nx_i - 1)]);
                const bool se = (nx_i < NX && ny_i > 0  && elem_active[(ny_i - 1) * NX + nx_i]);
                const bool nw = (nx_i > 0  && ny_i < NY && elem_active[ny_i * NX + (nx_i - 1)]);
                const bool ne = (nx_i < NX && ny_i < NY && elem_active[ny_i * NX + nx_i]);
                const bool on_vert_rim = (nx_i == 0 || nx_i == NX);
                const bool on_horz_rim = (ny_i == 0 || ny_i == NY);
                const bool has_horz_rim = (nw != sw) || (ne != se);
                const bool has_vert_rim = (sw != se) || (nw != ne);
                if (has_horz_rim && has_vert_rim) {
                    if (!(on_vert_rim || on_horz_rim)) {
                        dof_map[nid * 4 + 1] = n_free++;
                        dof_map[nid * 4 + 2] = -2;
                    }
                } else {
                    if (!has_horz_rim) dof_map[nid * 4 + 1] = n_free++;
                    if (!has_vert_rim) dof_map[nid * 4 + 2] = n_free++;
                }
                dof_map[nid * 4 + 3] = n_free++;
            }
        }
    }
    if (n_free < 1) {
        free(elem_active); free(node_touched); free(node_is_bdy);
        free(dof_map); free(node_nx); free(node_ny);
        return NULL;
    }

    /* Setup radiation zone bounds */
    PSPPlateZoneBounds *zbounds = (PSPPlateZoneBounds *)calloc((size_t)ZONES, sizeof(PSPPlateZoneBounds));
    if (!zbounds) {
        free(elem_active); free(node_touched); free(node_is_bdy);
        free(dof_map); free(node_nx); free(node_ny);
        return NULL;
    }
    if (zones && num_zones >= 1) {
        memcpy(zbounds, zones, (size_t)ZONES * sizeof(PSPPlateZoneBounds));
    } else if (ZONES == 4) {
        zbounds[0] = (PSPPlateZoneBounds){0.0, 0.5*lx, 0.0, 0.5*ly, default_plane_z_m};
        zbounds[1] = (PSPPlateZoneBounds){0.0, 0.5*lx, 0.5*ly, ly,  default_plane_z_m};
        zbounds[2] = (PSPPlateZoneBounds){0.5*lx, lx,  0.0, 0.5*ly, default_plane_z_m};
        zbounds[3] = (PSPPlateZoneBounds){0.5*lx, lx,  0.5*ly, ly,  default_plane_z_m};
    } else {
        const double dxz = lx / (double)ZONES;
        for (int32_t z = 0; z < ZONES; ++z) {
            zbounds[z] = (PSPPlateZoneBounds){ (double)z * dxz, (double)(z + 1) * dxz, 0.0, ly, default_plane_z_m };
        }
    }

    /* Precompute 5-point Gauss-Legendre on [0, 1] (exact up to degree 9) */
    static const double GL5_T[5] = {
        0.04691007703066800360,
        0.23076534494715845448,
        0.50000000000000000000,
        0.76923465505284154552,
        0.95308992296933199640
    };
    static const double GL5_W[5] = {
        0.11846344252809454376,
        0.23931433524968323402,
        0.28444444444444444444,
        0.23931433524968323402,
        0.11846344252809454376
    };

    double Qrot[3][3];
    gp_rotated_Q(&cfg->base, cfg->grain_angle_rad, Qrot);
    const double rho_plate = cfg->base.density_kg_m3;
    const double k_arch = cfg->base.crown_arch_stiffness;
    const double k_rim  = cfg->base.rim_rot_stiffness;

    /* If no explicit 1D stiffeners were provided, apply smeared rib factor to Q22 & mass ratio as in PSPPlateParamsSI. */
    const double smeared_rib_stiff = (num_stiffeners == 0) ? fmax(0.0, cfg->base.rib_stiffness_factor) : 0.0;
    const double smeared_rib_mass  = (num_stiffeners == 0) ? fmax(0.0, cfg->base.rib_mass_ratio) : 0.0;
    if (smeared_rib_stiff > 0.0) {
        /* Add smeared cross-grain rib stiffening rotated by grain_angle_rad */
        PSPPlateParamsSI rib_si = cfg->base;
        rib_si.Ex_Pa = 0.0;
        rib_si.Ey_Pa = cfg->base.Ey_Pa * smeared_rib_stiff;
        rib_si.Gxy_Pa = 0.0;
        rib_si.poisson_xy = 0.0;
        double Qrib[3][3];
        gp_rotated_Q(&rib_si, cfg->grain_angle_rad, Qrib);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                Qrot[a][b] += Qrib[a][b];
    }

    /* Zone area projection matrix [ZONES * n_free] and Rayleigh radiation patches (<= 16 x 13) */
    const int32_t RAD_NX = (NX < 16) ? NX : 16;
    const int32_t RAD_NY = (NY < 13) ? NY : 13;
    const int32_t RAD_P  = RAD_NX * RAD_NY;

    double *zone_nodal  = (double *)calloc((size_t)ZONES * (size_t)n_free, sizeof(double));
    double *zone_area   = (double *)calloc((size_t)ZONES, sizeof(double));
    double *zone_cx_sum = (double *)calloc((size_t)ZONES, sizeof(double));
    double *zone_cy_sum = (double *)calloc((size_t)ZONES, sizeof(double));
    double *patch_nodal = (double *)calloc((size_t)RAD_P * (size_t)n_free, sizeof(double));
    double *patch_area  = (double *)calloc((size_t)RAD_P, sizeof(double));
    double *patch_cx    = (double *)calloc((size_t)RAD_P, sizeof(double));
    double *patch_cy    = (double *)calloc((size_t)RAD_P, sizeof(double));

    GPTripletVec trips = { NULL, 0, 0 };
    bool alloc_ok = (zone_nodal && zone_area && zone_cx_sum && zone_cy_sum &&
                     patch_nodal && patch_area && patch_cx && patch_cy);

    const int32_t ix_map[4] = {0, 2, 0, 2};
    const int32_t iy_map[4] = {0, 0, 2, 2};
    double total_area = 0.0;

    /* Pre-evaluate 1D Hermite basis at 5 GL points and element endpoints s in {0, 1} */
    double Hx_g[5][4], dHx_g[5][4], d2Hx_g[5][4];
    double Hy_g[5][4], dHy_g[5][4], d2Hy_g[5][4];
    for (int g = 0; g < 5; ++g) {
        gp_hermite_1d(GL5_T[g], ax, Hx_g[g], dHx_g[g], d2Hx_g[g]);
        gp_hermite_1d(GL5_T[g], ay, Hy_g[g], dHy_g[g], d2Hy_g[g]);
    }
    double HxE[2][4], dHxE[2][4], d2HxE_unused[4];
    double HyE[2][4], dHyE[2][4], d2HyE_unused[4];
    gp_hermite_1d(0.0, ax, HxE[0], dHxE[0], d2HxE_unused);
    gp_hermite_1d(1.0, ax, HxE[1], dHxE[1], d2HxE_unused);
    gp_hermite_1d(0.0, ay, HyE[0], dHyE[0], d2HyE_unused);
    gp_hermite_1d(1.0, ay, HyE[1], dHyE[1], d2HyE_unused);

    for (int32_t ey = 0; ey < NY && alloc_ok; ++ey) {
        for (int32_t ex = 0; ex < NX && alloc_ok; ++ex) {
            if (!elem_active[ey * NX + ex]) continue;
            const int32_t corners[4] = {
                ey * nodes_x + ex, ey * nodes_x + (ex + 1),
                (ey + 1) * nodes_x + ex, (ey + 1) * nodes_x + (ex + 1)
            };
            int32_t gd[16];
            for (int c = 0; c < 4; ++c)
                for (int d = 0; d < 4; ++d)
                    gd[c * 4 + d] = dof_map[corners[c] * 4 + d];

            double Ke[16][16];
            double Me[16][16];
            memset(Ke, 0, sizeof(Ke));
            memset(Me, 0, sizeof(Me));

            const double x0 = (double)ex * ax;
            const double y0 = (double)ey * ay;

            for (int gy = 0; gy < 5; ++gy) {
                const double y = y0 + GL5_T[gy] * ay;
                for (int gx = 0; gx < 5; ++gx) {
                    const double x = x0 + GL5_T[gx] * ax;
                    const double dA = ax * ay * GL5_W[gx] * GL5_W[gy];
                    total_area += dA;

                    const double h = gp_thickness_at(cfg, x, y);
                    const double I_h = (h * h * h) / 12.0;
                    const double m_area = rho_plate * h * (1.0 + smeared_rib_mass);

                    double D[3][3];
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b)
                            D[a][b] = I_h * Qrot[a][b];

                    double Nw[16], Bxx[16], Byy[16], Bxy[16];
                    for (int c = 0; c < 4; ++c) {
                        const int hx0 = ix_map[c], hy0 = iy_map[c], b = c * 4;
                        Nw[b + 0] = Hx_g[gx][hx0]     * Hy_g[gy][hy0];
                        Nw[b + 1] = Hx_g[gx][hx0 + 1] * Hy_g[gy][hy0];
                        Nw[b + 2] = Hx_g[gx][hx0]     * Hy_g[gy][hy0 + 1];
                        Nw[b + 3] = Hx_g[gx][hx0 + 1] * Hy_g[gy][hy0 + 1];

                        Bxx[b + 0] = d2Hx_g[gx][hx0]     * Hy_g[gy][hy0];
                        Bxx[b + 1] = d2Hx_g[gx][hx0 + 1] * Hy_g[gy][hy0];
                        Bxx[b + 2] = d2Hx_g[gx][hx0]     * Hy_g[gy][hy0 + 1];
                        Bxx[b + 3] = d2Hx_g[gx][hx0 + 1] * Hy_g[gy][hy0 + 1];

                        Byy[b + 0] = Hx_g[gx][hx0]     * d2Hy_g[gy][hy0];
                        Byy[b + 1] = Hx_g[gx][hx0 + 1] * d2Hy_g[gy][hy0];
                        Byy[b + 2] = Hx_g[gx][hx0]     * d2Hy_g[gy][hy0 + 1];
                        Byy[b + 3] = Hx_g[gx][hx0 + 1] * d2Hy_g[gy][hy0 + 1];

                        /* Voigt engineering twist curvature: 2 * w_xy */
                        Bxy[b + 0] = 2.0 * dHx_g[gx][hx0]     * dHy_g[gy][hy0];
                        Bxy[b + 1] = 2.0 * dHx_g[gx][hx0 + 1] * dHy_g[gy][hy0];
                        Bxy[b + 2] = 2.0 * dHx_g[gx][hx0]     * dHy_g[gy][hy0 + 1];
                        Bxy[b + 3] = 2.0 * dHx_g[gx][hx0 + 1] * dHy_g[gy][hy0 + 1];

                        if (gd[b + 2] == -2) {
                            const double nx = node_nx[corners[c]], ny = node_ny[corners[c]];
                            gp_fold_oblique(&Nw[b], nx, ny);
                            gp_fold_oblique(&Bxx[b], nx, ny);
                            gp_fold_oblique(&Byy[b], nx, ny);
                            gp_fold_oblique(&Bxy[b], nx, ny);
                        }
                    }

                    for (int i = 0; i < 16; ++i) {
                        if (gd[i] < 0) continue;
                        const double d0 = D[0][0]*Bxx[i] + D[0][1]*Byy[i] + D[0][2]*Bxy[i];
                        const double d1 = D[1][0]*Bxx[i] + D[1][1]*Byy[i] + D[1][2]*Bxy[i];
                        const double d2 = D[2][0]*Bxx[i] + D[2][1]*Byy[i] + D[2][2]*Bxy[i];
                        const double arch_i = k_arch * Nw[i];
                        const double m_i = m_area * Nw[i];
                        for (int j = i; j < 16; ++j) {
                            if (gd[j] < 0) continue;
                            Ke[i][j] += (d0 * Bxx[j] + d1 * Byy[j] + d2 * Bxy[j] + arch_i * Nw[j]) * dA;
                            Me[i][j] += (m_i * Nw[j]) * dA;
                        }
                    }

                    /* Accumulate radiation zone & Rayleigh patch area integrals */
                    int32_t best_z = 0;
                    if (cfg->zone_fn != NULL) {
                        best_z = gp_clampi(cfg->zone_fn(x, y, cfg->zone_ctx), 0, ZONES - 1);
                    } else {
                        double best_zd2 = INFINITY;
                        for (int32_t z = 0; z < ZONES; ++z) {
                            if (x >= zbounds[z].x0_m && x <= zbounds[z].x1_m &&
                                y >= zbounds[z].y0_m && y <= zbounds[z].y1_m) {
                                best_z = z;
                                best_zd2 = -1.0;
                                break;
                            }
                            double zcx = 0.5 * (zbounds[z].x0_m + zbounds[z].x1_m);
                            double zcy = 0.5 * (zbounds[z].y0_m + zbounds[z].y1_m);
                            double zd2 = (x - zcx)*(x - zcx) + (y - zcy)*(y - zcy);
                            if (zd2 < best_zd2) { best_zd2 = zd2; best_z = z; }
                        }
                    }
                    zone_area[best_z] += dA;
                    zone_cx_sum[best_z] += x * dA;
                    zone_cy_sum[best_z] += y * dA;
                    double *zn_row = zone_nodal + (size_t)best_z * (size_t)n_free;

                    int32_t px = (int32_t)floor((x / lx) * (double)RAD_NX);
                    int32_t py = (int32_t)floor((y / ly) * (double)RAD_NY);
                    if (px >= RAD_NX) px = RAD_NX - 1;
                    if (py >= RAD_NY) py = RAD_NY - 1;
                    const int32_t pid = py * RAD_NX + px;
                    patch_area[pid] += dA;
                    patch_cx[pid] += x * dA;
                    patch_cy[pid] += y * dA;
                    double *pn_row = patch_nodal + (size_t)pid * (size_t)n_free;

                    for (int i = 0; i < 16; ++i) {
                        if (gd[i] >= 0) {
                            zn_row[gd[i]] += Nw[i] * dA;
                            pn_row[gd[i]] += Nw[i] * dA;
                        }
                    }
                }
            }

            /* Consistent 5-point GL perimeter rotational clamping stiffness k_rim along exposed element edges */
            if (k_rim != 0.0) {
                const bool vert_rim[2] = {
                    (ex == 0)      || !elem_active[ey * NX + (ex - 1)],
                    (ex == NX - 1) || !elem_active[ey * NX + (ex + 1)]
                };
                const bool horiz_rim[2] = {
                    (ey == 0)      || !elem_active[(ey - 1) * NX + ex],
                    (ey == NY - 1) || !elem_active[(ey + 1) * NX + ex]
                };
                for (int side = 0; side < 2; ++side) {
                    if (vert_rim[side]) {
                        for (int gy = 0; gy < 5; ++gy) {
                            const double ds_y = GL5_W[gy] * ay;
                            double N_wx[16];
                            for (int c = 0; c < 4; ++c) {
                                const int hx0 = ix_map[c], hy0 = iy_map[c], b = c * 4;
                                N_wx[b + 0] = dHxE[side][hx0]     * Hy_g[gy][hy0];
                                N_wx[b + 1] = dHxE[side][hx0 + 1] * Hy_g[gy][hy0];
                                N_wx[b + 2] = dHxE[side][hx0]     * Hy_g[gy][hy0 + 1];
                                N_wx[b + 3] = dHxE[side][hx0 + 1] * Hy_g[gy][hy0 + 1];
                                if (gd[b + 2] == -2) {
                                    gp_fold_oblique(&N_wx[b], node_nx[corners[c]], node_ny[corners[c]]);
                                }
                            }
                            for (int i = 0; i < 16; ++i) {
                                if (gd[i] < 0) continue;
                                const double kw_i = k_rim * N_wx[i] * ds_y;
                                if (kw_i == 0.0) continue;
                                for (int j = i; j < 16; ++j) {
                                    if (gd[j] < 0) continue;
                                    Ke[i][j] += kw_i * N_wx[j];
                                }
                            }
                        }
                    }
                    if (horiz_rim[side]) {
                        for (int gx = 0; gx < 5; ++gx) {
                            const double ds_x = GL5_W[gx] * ax;
                            double N_wy[16];
                            for (int c = 0; c < 4; ++c) {
                                const int hx0 = ix_map[c], hy0 = iy_map[c], b = c * 4;
                                N_wy[b + 0] = Hx_g[gx][hx0]     * dHyE[side][hy0];
                                N_wy[b + 1] = Hx_g[gx][hx0 + 1] * dHyE[side][hy0];
                                N_wy[b + 2] = Hx_g[gx][hx0]     * dHyE[side][hy0 + 1];
                                N_wy[b + 3] = Hx_g[gx][hx0 + 1] * dHyE[side][hy0 + 1];
                                if (gd[b + 2] == -2) {
                                    gp_fold_oblique(&N_wy[b], node_nx[corners[c]], node_ny[corners[c]]);
                                }
                            }
                            for (int i = 0; i < 16; ++i) {
                                if (gd[i] < 0) continue;
                                const double kw_i = k_rim * N_wy[i] * ds_x;
                                if (kw_i == 0.0) continue;
                                for (int j = i; j < 16; ++j) {
                                    if (gd[j] < 0) continue;
                                    Ke[i][j] += kw_i * N_wy[j];
                                }
                            }
                        }
                    }
                }
            }

            for (int i = 0; i < 16 && alloc_ok; ++i) {
                if (gd[i] < 0) continue;
                for (int j = i; j < 16 && alloc_ok; ++j) {
                    if (gd[j] < 0) continue;
                    alloc_ok = gp_trip_push(&trips, gd[i], gd[j], Ke[i][j], Me[i][j]);
                }
            }
        }
    }

    /* Assemble discrete 1D stiffeners (scalloped ribs & curved/torsional bridges) */
    if (stiffeners && num_stiffeners > 0 && alloc_ok) {
        for (int32_t s = 0; s < num_stiffeners && alloc_ok; ++s) {
            const PSPPlateStiffener1D *st = &stiffeners[s];
            if (st->num_points < 2 || !st->x_m || !st->y_m) continue;
            for (int32_t seg = 0; seg + 1 < st->num_points && alloc_ok; ++seg) {
                const double x0 = st->x_m[seg], y0 = st->y_m[seg];
                const double x1 = st->x_m[seg + 1], y1 = st->y_m[seg + 1];
                const double seg_len = hypot(x1 - x0, y1 - y0);
                if (seg_len < 1.0e-9) continue;
                const double tx = (x1 - x0) / seg_len;
                const double ty = (y1 - y0) / seg_len;
                const int32_t nsub = (int32_t)ceil(seg_len / fmin(0.25 * ax, 0.25 * ay));
                const int32_t ns = (nsub < 4) ? 4 : ((nsub > 64) ? 64 : nsub);
                const double ds = seg_len / (double)ns;

                const double ei0 = st->EI_Nm2     ? st->EI_Nm2[seg]     : st->uniform_EI_Nm2;
                const double ei1 = st->EI_Nm2     ? st->EI_Nm2[seg + 1] : st->uniform_EI_Nm2;
                const double gj0 = st->GJ_Nm2     ? st->GJ_Nm2[seg]     : st->uniform_GJ_Nm2;
                const double gj1 = st->GJ_Nm2     ? st->GJ_Nm2[seg + 1] : st->uniform_GJ_Nm2;
                const double mu0 = st->mu_kg_m    ? st->mu_kg_m[seg]    : st->uniform_mu_kg_m;
                const double mu1 = st->mu_kg_m    ? st->mu_kg_m[seg + 1]: st->uniform_mu_kg_m;
                const double ir0 = st->I_rot_kg_m ? st->I_rot_kg_m[seg] : st->uniform_I_rot_kg_m;
                const double ir1 = st->I_rot_kg_m ? st->I_rot_kg_m[seg + 1]: st->uniform_I_rot_kg_m;

                for (int32_t q = 0; q < ns && alloc_ok; ++q) {
                    const double t = ((double)q + 0.5) / (double)ns;
                    const double px = x0 + t * (x1 - x0);
                    const double py = y0 + t * (y1 - y0);
                    alloc_ok = gp_assemble_beam_pt(
                        px, py, tx, ty, ds,
                        ei0 + t * (ei1 - ei0),
                        gj0 + t * (gj1 - gj0),
                        mu0 + t * (mu1 - mu0),
                        ir0 + t * (ir1 - ir0),
                        NX, NY, ax, ay, elem_active, dof_map, node_nx, node_ny, &trips
                    );
                }
            }
        }
    }

    long *col_starts = NULL;
    int *row_indices = NULL;
    double *k_vals = NULL;
    double *m_vals = NULL;
    if (alloc_ok) {
        alloc_ok = gp_compress_csc(&trips, n_free, &col_starts, &row_indices, &k_vals, &m_vals);
    }
    free(trips.data);
    if (!alloc_ok) {
        free(col_starts); free(row_indices); free(k_vals); free(m_vals);
        free(elem_active); free(node_touched); free(node_is_bdy);
        free(dof_map); free(node_nx); free(node_ny); free(zbounds);
        free(zone_nodal); free(zone_area); free(zone_cx_sum); free(zone_cy_sum);
        free(patch_nodal); free(patch_area); free(patch_cx); free(patch_cy);
        return NULL;
    }

    /* Solve lowest eigenpairs via registered MUSE.LinAlg.eigs hook */
    const int32_t want_modes = (cfg->max_modes > 0 && cfg->max_modes < n_free) ? cfg->max_modes : n_free;
    const double om_nyq = (1.0 - 1.0e-9) * M_PI * fs;
    const bool has_freq_cap = (isfinite(cfg->max_modal_freq_hz) && cfg->max_modal_freq_hz > 0.0);
    const double om_user_cut = has_freq_cap ? (2.0 * M_PI * cfg->max_modal_freq_hz) : INFINITY;
    const double om_cut = has_freq_cap ? fmin(om_user_cut, om_nyq) : om_nyq;
    const double lam_max = has_freq_cap ? (om_cut * om_cut) : INFINITY;

    double *lam = (double *)calloc((size_t)want_modes, sizeof(double));
    double *modes = (double *)calloc((size_t)n_free * (size_t)want_modes, sizeof(double));
    double *res = (double *)calloc((size_t)want_modes, sizeof(double));
    PSPSparseEigsStatus eigs_status = PSP_EIGS_NOT_CONVERGED;

    int32_t solved = 0;
    PSPSparseEigsLowestHook const eigs_hook = gp_resolve_eigs_hook();
    if (lam && modes && res && eigs_hook) {
        int32_t ret = eigs_hook(n_free, col_starts, row_indices, k_vals, m_vals,
                                want_modes, lam_max, lam, modes);
        if (ret >= 0) {
            eigs_status = PSP_EIGS_OK;
            solved = ret;
        } else {
            eigs_status = (PSPSparseEigsStatus)(-ret);
            solved = 0;
        }
        if (solved == 0 && eigs_status == PSP_EIGS_OK && isfinite(lam_max)) {
            ret = eigs_hook(n_free, col_starts, row_indices, k_vals, m_vals,
                            1, INFINITY, lam, modes);
            if (ret >= 0) {
                eigs_status = PSP_EIGS_OK;
                solved = ret;
            } else {
                eigs_status = (PSPSparseEigsStatus)(-ret);
                solved = 0;
            }
        }
        if (solved > 0 && eigs_status == PSP_EIGS_OK) {
            gp_compute_mode_residuals(n_free, col_starts, row_indices, k_vals, m_vals,
                                      solved, lam, modes, res);
            for (int32_t m = 0; m < solved; ++m) {
                if (!(isfinite(res[m]) && res[m] <= 1.0e-5)) {
                    eigs_status = PSP_EIGS_VERIFICATION_FAILED;
                    solved = 0;
                    break;
                }
            }
        }
    }
    free(col_starts); free(row_indices); free(k_vals); free(m_vals);
    if (out_status) *out_status = eigs_status;

    if (solved <= 0 || eigs_status != PSP_EIGS_OK) {
        free(lam); free(modes); free(res);
        free(elem_active); free(node_touched); free(node_is_bdy);
        free(dof_map); free(node_nx); free(node_ny); free(zbounds);
        free(zone_nodal); free(zone_area); free(zone_cx_sum); free(zone_cy_sum);
        free(patch_nodal); free(patch_area); free(patch_cx); free(patch_cy);
        return NULL;
    }

    /* Count physically valid modes below Nyquist up to max_modal_freq_hz (retaining at least mode 0 if below Nyquist) */
    int32_t M = 0;
    double max_res = 0.0;
    for (int32_t m = 0; m < solved; ++m) {
        if (lam[m] > 0.0) {
            const double om = sqrt(lam[m]);
            if (om * dt < M_PI && (om <= om_user_cut || M == 0)) {
                M++;
                if (res[m] > max_res) max_res = res[m];
            }
        }
    }
    if (M <= 0) {
        free(lam); free(modes); free(res);
        free(elem_active); free(node_touched); free(node_is_bdy);
        free(dof_map); free(node_nx); free(node_ny); free(zbounds);
        free(zone_nodal); free(zone_area); free(zone_cx_sum); free(zone_cy_sum);
        free(patch_nodal); free(patch_area); free(patch_cx); free(patch_cy);
        return NULL;
    }

    PSPGeneralPlate *p = (PSPGeneralPlate *)calloc(1, sizeof(PSPGeneralPlate));
    if (!p) {
        free(lam); free(modes); free(res);
        free(elem_active); free(node_touched); free(node_is_bdy);
        free(dof_map); free(node_nx); free(node_ny); free(zbounds);
        free(zone_nodal); free(zone_area); free(zone_cx_sum); free(zone_cy_sum);
        free(patch_nodal); free(patch_area); free(patch_cx); free(patch_cy);
        return NULL;
    }

    p->si = cfg->base;
    p->grain_angle_rad = cfg->grain_angle_rad;
    p->dt = dt;
    p->area_m2 = total_area;
    p->baffle_radius_m = sqrt(fmax(2.5e-3, total_area) / M_PI);
    p->max_cert_residual = max_res;
    p->num_pins = num_pins;
    p->num_zones = ZONES;
    p->num_modes = M;
    p->num_dofs = n_free;
    p->vis_nx = (cfg->vis_nx > 0 && cfg->vis_ny > 0) ? cfg->vis_nx : 0;
    p->vis_ny = (cfg->vis_nx > 0 && cfg->vis_ny > 0) ? cfg->vis_ny : 0;

    p->mode_freq_hz     = (double *)calloc((size_t)M, sizeof(double));
    p->omega_vac        = (double *)calloc((size_t)M, sizeof(double));
    p->omega            = (double *)calloc((size_t)M, sizeof(double));
    p->sigma            = (double *)calloc((size_t)M, sizeof(double));
    p->rot_cos          = (double *)calloc((size_t)M, sizeof(double));
    p->rot_sin          = (double *)calloc((size_t)M, sizeof(double));
    p->u                = (double *)calloc((size_t)M, sizeof(double));
    p->v                = (double *)calloc((size_t)M, sizeof(double));
    p->air_mass_per_rho = (double *)calloc((size_t)M, sizeof(double));
    p->air_alpha_cur    = (double *)calloc((size_t)M, sizeof(double));
    p->rayleigh_s2_ref  = (double *)calloc((size_t)M, sizeof(double));
    p->rayleigh_k_ref   = (double *)calloc((size_t)M, sizeof(double));
    p->rayleigh_ds2_dk  = (double *)calloc((size_t)M, sizeof(double));

    p->phi_to_mode       = (double *)calloc((size_t)num_pins * (size_t)M, sizeof(double));
    p->slope_to_mode     = (double *)calloc((size_t)num_pins * (size_t)M, sizeof(double));
    p->mode_to_zone_area = (double *)calloc((size_t)ZONES * (size_t)M, sizeof(double));
    p->zone_centers_xyz  = (double *)calloc((size_t)ZONES * 3, sizeof(double));
    p->pin_xy            = (double *)calloc((size_t)num_pins * 2, sizeof(double));
    p->pin_thickness_m   = (double *)calloc((size_t)num_pins, sizeof(double));
    p->pin_y_span_m      = (double *)calloc((size_t)num_pins, sizeof(double));
    p->pin_zone          = (int32_t *)calloc((size_t)num_pins, sizeof(int32_t));
    p->gram_phi_sq       = (double *)calloc((size_t)num_pins, sizeof(double));
    p->gram_slope_sq     = (double *)calloc((size_t)num_pins, sizeof(double));
    p->gram_cross        = (double *)calloc((size_t)num_pins, sizeof(double));
    p->scratch_modal_f   = (double *)calloc(32 * (size_t)M, sizeof(double));
    p->scratch_modal_a   = (double *)calloc(32 * (size_t)M, sizeof(double));
    if (p->vis_nx > 0 && p->vis_ny > 0) {
        p->vis_phi = (float *)calloc((size_t)p->vis_nx * (size_t)p->vis_ny * (size_t)M, sizeof(float));
    }

    /* Populate zone centers */
    for (int32_t z = 0; z < ZONES; ++z) {
        if (zone_area[z] > 1e-12) {
            p->zone_centers_xyz[z * 3 + 0] = zone_cx_sum[z] / zone_area[z];
            p->zone_centers_xyz[z * 3 + 1] = zone_cy_sum[z] / zone_area[z];
        } else {
            p->zone_centers_xyz[z * 3 + 0] = 0.5 * (zbounds[z].x0_m + zbounds[z].x1_m);
            p->zone_centers_xyz[z * 3 + 1] = 0.5 * (zbounds[z].y0_m + zbounds[z].y1_m);
        }
        p->zone_centers_xyz[z * 3 + 2] = zbounds[z].z_m;
    }

    /* Build 2-port pin stencils (phi and directional slope d_s phi) */
    GPStencil *st_phi = (GPStencil *)calloc((size_t)num_pins, sizeof(GPStencil));
    GPStencil *st_slp = (GPStencil *)calloc((size_t)num_pins, sizeof(GPStencil));
    for (int32_t k = 0; k < num_pins; ++k) {
        p->pin_xy[k * 2 + 0] = pins[k].x_m;
        p->pin_xy[k * 2 + 1] = pins[k].y_m;
        p->pin_thickness_m[k] = gp_thickness_at(cfg, pins[k].x_m, pins[k].y_m);
        if (cfg->contains_fn == NULL) {
            p->pin_y_span_m[k] = ly;
        } else {
            int32_t active_y_cnt = 0;
            const double px_k = gp_clampd(pins[k].x_m, 1.0e-6 * lx, (1.0 - 1.0e-6) * lx);
            for (int32_t s = 0; s < 256; ++s) {
                const double y_s = (((double)s + 0.5) / 256.0) * ly;
                if (gp_domain_contains(cfg, px_k, y_s)) active_y_cnt++;
            }
            p->pin_y_span_m[k] = fmax(0.15 * ly, (double)active_y_cnt * (ly / 256.0));
        }
        double dlen = hypot(pins[k].dir_x, pins[k].dir_y);
        double sx = (dlen > 1e-12) ? (pins[k].dir_x / dlen) : 0.0;
        double sy = (dlen > 1e-12) ? (pins[k].dir_y / dlen) : 1.0;
        gp_build_stencil(pins[k].x_m, pins[k].y_m, false, sx, sy, NX, NY, ax, ay, elem_active, dof_map, node_nx, node_ny, &st_phi[k]);
        gp_build_stencil(pins[k].x_m, pins[k].y_m, true,  sx, sy, NX, NY, ax, ay, elem_active, dof_map, node_nx, node_ny, &st_slp[k]);

        /* Assign pin to custom zone callback or containing/nearest radiation zone */
        if (cfg->zone_fn != NULL) {
            p->pin_zone[k] = gp_clampi(cfg->zone_fn(pins[k].x_m, pins[k].y_m, cfg->zone_ctx), 0, ZONES - 1);
        } else {
            int32_t bz = 0; double bd2 = INFINITY;
            for (int32_t z = 0; z < ZONES; ++z) {
                if (pins[k].x_m >= zbounds[z].x0_m && pins[k].x_m <= zbounds[z].x1_m &&
                    pins[k].y_m >= zbounds[z].y0_m && pins[k].y_m <= zbounds[z].y1_m) {
                    bz = z;
                    break;
                }
                double zcx = p->zone_centers_xyz[z * 3 + 0];
                double zcy = p->zone_centers_xyz[z * 3 + 1];
                double d2 = (pins[k].x_m - zcx)*(pins[k].x_m - zcx) + (pins[k].y_m - zcy)*(pins[k].y_m - zcy);
                if (d2 < bd2) { bd2 = d2; bz = z; }
            }
            p->pin_zone[k] = bz;
        }
    }

    /* Pack valid modes */
    double *X_valid = (double *)malloc((size_t)M * (size_t)n_free * sizeof(double));
    int32_t kept = 0;
    for (int32_t m = 0; m < solved && kept < M; ++m) {
        if (!(lam[m] > 0.0)) continue;
        const double om = sqrt(lam[m]);
        if (!(om * dt < M_PI && (om <= om_user_cut || kept == 0))) continue;
        const double *phi_col = modes + (size_t)m * (size_t)n_free;
        memcpy(X_valid + (size_t)kept * (size_t)n_free, phi_col, (size_t)n_free * sizeof(double));
        p->omega_vac[kept] = om;
        p->air_alpha_cur[kept] = 1.0;

        for (int32_t k = 0; k < num_pins; ++k) {
            double v0 = 0.0, v1 = 0.0;
            for (int a = 0; a < st_phi[k].count; ++a) v0 = fma(st_phi[k].weight[a], phi_col[st_phi[k].dof[a]], v0);
            for (int a = 0; a < st_slp[k].count; ++a) v1 = fma(st_slp[k].weight[a], phi_col[st_slp[k].dof[a]], v1);
            p->phi_to_mode[(size_t)k * M + kept] = v0;
            p->slope_to_mode[(size_t)k * M + kept] = v1;
        }
        kept++;
    }

    /* Project zone areas: mode_to_zone_area [ZONES x M] = zone_nodal [ZONES x n_free] * X_valid^T [n_free x M] */
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                ZONES, M, n_free,
                1.0, zone_nodal, n_free,
                X_valid, n_free,
                0.0, p->mode_to_zone_area, M);

    /* Rayleigh radiation resistance & potential-flow air added mass per mode */
    int32_t P_act = 0;
    int32_t *p_map = (int32_t *)malloc((size_t)RAD_P * sizeof(int32_t));
    for (int32_t i = 0; i < RAD_P; ++i) {
        if (patch_area[i] > 1.0e-8) p_map[P_act++] = i;
    }
    if (P_act > 0) {
        double *compact_pn = (double *)calloc((size_t)P_act * (size_t)n_free, sizeof(double));
        double *psi_mp = (double *)calloc((size_t)M * (size_t)P_act, sizeof(double));
        double *G_mass = (double *)calloc((size_t)P_act * (size_t)P_act, sizeof(double));
        double *dist_mat = (double *)calloc((size_t)P_act * (size_t)P_act, sizeof(double));
        double *pcx = (double *)calloc((size_t)P_act, sizeof(double));
        double *pcy = (double *)calloc((size_t)P_act, sizeof(double));
        double *phx = (double *)calloc((size_t)P_act, sizeof(double));
        double *phy = (double *)calloc((size_t)P_act, sizeof(double));
        double *g_psi = (double *)calloc((size_t)P_act, sizeof(double));

        const double dx_p = lx / (double)RAD_NX;
        const double dy_p = ly / (double)RAD_NY;
        const double aspect_f = sqrt((2.0 * dx_p * dy_p) / (dx_p * dx_p + dy_p * dy_p));

        for (int32_t i = 0; i < P_act; ++i) {
            const int32_t src = p_map[i];
            const double ar = patch_area[src];
            pcx[i] = patch_cx[src] / ar;
            pcy[i] = patch_cy[src] / ar;
            const double fill = sqrt(gp_clampd(ar / (dx_p * dy_p), 0.1, 1.0));
            phx[i] = 0.5 * fill * dx_p;
            phy[i] = 0.5 * fill * dy_p;
            memcpy(compact_pn + (size_t)i * (size_t)n_free,
                   patch_nodal + (size_t)src * (size_t)n_free,
                   (size_t)n_free * sizeof(double));
        }

        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    M, P_act, n_free, 1.0, X_valid, n_free, compact_pn, n_free, 0.0, psi_mp, P_act);

        for (int32_t i = 0; i < P_act; ++i) {
            const double ar = patch_area[p_map[i]];
            G_mass[(size_t)i * P_act + i] = (4.0 / (3.0 * M_PI * sqrt(M_PI * ar))) * aspect_f;
            for (int32_t j = i + 1; j < P_act; ++j) {
                const double r = fmax(1.0e-3, hypot(pcx[i] - pcx[j], pcy[i] - pcy[j]));
                dist_mat[(size_t)i * P_act + j] = r;
                dist_mat[(size_t)j * P_act + i] = r;
                const double gm = 1.0 / (4.0 * M_PI * r);
                G_mass[(size_t)i * P_act + j] = gm;
                G_mass[(size_t)j * P_act + i] = gm;
            }
        }

        const double k_baffle = 1.0 / (0.40 * p->baffle_radius_m);
        const double rho_ref = (cfg->air_density_kg_m3 > 0.0) ? cfg->air_density_kg_m3 : 1.204;
        const double c_ref   = (cfg->speed_of_sound_m_s > 50.0) ? cfg->speed_of_sound_m_s : 343.0;

        for (int32_t m = 0; m < M; ++m) {
            const double *psi_row = psi_mp + (size_t)m * (size_t)P_act;
            cblas_dsymv(CblasRowMajor, CblasUpper, P_act, 1.0, G_mass, P_act, psi_row, 1, 0.0, g_psi, 1);
            double mu_per_rho = 0.0;
            vDSP_dotprD(psi_row, 1, g_psi, 1, &mu_per_rho, (vDSP_Length)P_act);
            p->air_mass_per_rho[m] = fmax(0.0, mu_per_rho);

            const double alpha0 = 1.0 / sqrt(fma(rho_ref, p->air_mass_per_rho[m], 1.0));
            const double k0 = (p->omega_vac[m] * alpha0) / c_ref;
            double ds2 = 0.0;
            p->rayleigh_k_ref[m] = k0;
            p->rayleigh_s2_ref[m] = gp_rayleigh_s2(P_act, k0, k_baffle, dist_mat, phx, phy, psi_row, &ds2);
            p->rayleigh_ds2_dk[m] = ds2;
        }

        free(compact_pn); free(psi_mp); free(G_mass); free(dist_mat);
        free(pcx); free(pcy); free(phx); free(phy); free(g_psi);
    }
    free(p_map);

    /* Apply fluid loading & damping (updates omega, phi_to_mode, slope_to_mode, mode_to_zone_area, gram) */
    psp_general_plate_update_damping_air(p, cfg->base.wood_loss_factor,
                                         cfg->air_density_kg_m3,
                                         cfg->speed_of_sound_m_s);

    /* Optional 2D surface mode-shape grid sampling for real-time GPU visualization (endpoint-inclusive [0, 1]^2) */
    if (p->vis_phi && p->vis_nx > 0 && p->vis_ny > 0) {
        const int32_t cells = p->vis_nx * p->vis_ny;
        for (int32_t cy = 0; cy < p->vis_ny; ++cy) {
            const double y = (p->vis_ny > 1 ? (double)cy / (double)(p->vis_ny - 1) : 0.5) * ly;
            for (int32_t cx = 0; cx < p->vis_nx; ++cx) {
                const double x = (p->vis_nx > 1 ? (double)cx / (double)(p->vis_nx - 1) : 0.5) * lx;
                const int32_t cid = cy * p->vis_nx + cx;
                if (!gp_domain_contains(cfg, x, y)) continue;
                GPStencil vst;
                gp_build_stencil(x, y, false, 0.0, 1.0, NX, NY, ax, ay, elem_active, dof_map, node_nx, node_ny, &vst);
                for (int32_t m = 0; m < M; ++m) {
                    const double *phi_col = X_valid + (size_t)m * (size_t)n_free;
                    double val = 0.0;
                    for (int a = 0; a < vst.count; ++a) val = fma(vst.weight[a], phi_col[vst.dof[a]], val);
                    p->vis_phi[(size_t)cid * M + m] = (float)(val * p->air_alpha_cur[m]);
                }
            }
        }
        (void)cells;
    }

    free(X_valid); free(st_phi); free(st_slp);
    free(lam); free(modes); free(res);
    free(elem_active); free(node_touched); free(node_is_bdy);
    free(dof_map); free(node_nx); free(node_ny); free(zbounds);
    free(zone_nodal); free(zone_area); free(zone_cx_sum); free(zone_cy_sum);
    free(patch_nodal); free(patch_area); free(patch_cx); free(patch_cy);
    return p;
}

int32_t psp_general_plate_num_pins(const PSPGeneralPlate *p)  { return p ? p->num_pins  : 0; }
int32_t psp_general_plate_num_zones(const PSPGeneralPlate *p) { return p ? p->num_zones : 0; }
int32_t psp_general_plate_num_modes(const PSPGeneralPlate *p) { return p ? p->num_modes : 0; }
int32_t psp_general_plate_num_dofs(const PSPGeneralPlate *p)  { return p ? p->num_dofs  : 0; }
double  psp_general_plate_area_m2(const PSPGeneralPlate *p)   { return p ? p->area_m2   : 0.0; }
double  psp_general_plate_baffle_radius_m(const PSPGeneralPlate *p) { return p ? p->baffle_radius_m : 0.0; }
double  psp_general_plate_max_cert_residual(const PSPGeneralPlate *p) { return p ? p->max_cert_residual : INFINITY; }

const double *psp_general_plate_eigenfrequencies_hz(const PSPGeneralPlate *p) { return p->mode_freq_hz; }
const double *psp_general_plate_omega(const PSPGeneralPlate *p)               { return p->omega; }
const double *psp_general_plate_sigma(const PSPGeneralPlate *p)               { return p->sigma; }
const double *psp_general_plate_phi_to_mode(const PSPGeneralPlate *p)         { return p->phi_to_mode; }
const double *psp_general_plate_slope_to_mode(const PSPGeneralPlate *p)       { return p->slope_to_mode; }
const double *psp_general_plate_mode_to_zone_area(const PSPGeneralPlate *p)   { return p->mode_to_zone_area; }
const double *psp_general_plate_zone_centers_xyz(const PSPGeneralPlate *p)    { return p->zone_centers_xyz; }
const double *psp_general_plate_gram_phi_sq(const PSPGeneralPlate *p)         { return p->gram_phi_sq; }
const double *psp_general_plate_gram_slope_sq(const PSPGeneralPlate *p)       { return p->gram_slope_sq; }
const double *psp_general_plate_gram_cross(const PSPGeneralPlate *p)          { return p->gram_cross; }
const double *psp_general_plate_rayleigh_s2(const PSPGeneralPlate *p)         { return p->rayleigh_s2_ref; }
const double *psp_general_plate_air_mass_per_rho(const PSPGeneralPlate *p)    { return p->air_mass_per_rho; }

const float * _Nullable psp_general_plate_vis_phi(const PSPGeneralPlate *p,
                                                  int32_t * _Nullable out_nx,
                                                  int32_t * _Nullable out_ny) {
    if (out_nx) *out_nx = p ? p->vis_nx : 0;
    if (out_ny) *out_ny = p ? p->vis_ny : 0;
    return p ? p->vis_phi : NULL;
}

double psp_general_plate_energy_J(const PSPGeneralPlate *p) {
    if (!p || p->num_modes <= 0) return 0.0;
    double e = 0.0;
    for (int32_t m = 0; m < p->num_modes; ++m) {
        const double w_u = p->omega[m] * p->u[m];
        const double vm = p->v[m];
        e = fma(0.5, w_u * w_u + vm * vm, e);
    }
    return e;
}

void psp_general_plate_export_fem(const PSPGeneralPlate *src,
                                  PSPPlateFEM *dst,
                                  double * _Nullable out_slope_to_mode,
                                  int32_t max_modes_stride,
                                  float * _Nullable out_vis_phi,
                                  int32_t vis_cells) {
    if (!dst) return;
    memset(dst, 0, sizeof(*dst));
    if (!src) return;

    const int32_t P = gp_clampi(src->num_pins, 0, PSP_PLATE_MAX_PINS);
    const int32_t Z = gp_clampi(src->num_zones, 0, PSP_PLATE_MAX_ZONES);
    const int32_t stride_cap = (max_modes_stride > 0 && max_modes_stride < PSP_PLATE_MAX_MODES)
        ? max_modes_stride
        : PSP_PLATE_MAX_MODES;
    const int32_t M = gp_clampi(src->num_modes, 0, stride_cap);

    dst->si = src->si;
    dst->dt = src->dt;
    dst->num_pins = P;
    dst->num_zones = Z;
    dst->num_modes = M;
    dst->num_dofs = src->num_dofs;
    dst->baffle_radius_m = src->baffle_radius_m;

    if (M > 0) {
        const size_t m_bytes = (size_t)M * sizeof(double);
        memcpy(dst->mode_freq_hz,     src->mode_freq_hz,     m_bytes);
        memcpy(dst->omega,            src->omega,            m_bytes);
        memcpy(dst->omega_vac,        src->omega_vac,        m_bytes);
        memcpy(dst->air_alpha_cur,    src->air_alpha_cur,    m_bytes);
        memcpy(dst->air_mass_per_rho, src->air_mass_per_rho, m_bytes);
        memcpy(dst->rayleigh_k_ref,   src->rayleigh_k_ref,   m_bytes);
        memcpy(dst->rayleigh_s2_ref,  src->rayleigh_s2_ref,  m_bytes);
        memcpy(dst->rayleigh_ds2_dk,  src->rayleigh_ds2_dk,  m_bytes);
        memcpy(dst->sigma,            src->sigma,            m_bytes);
        memcpy(dst->rot_cos,          src->rot_cos,          m_bytes);
        memcpy(dst->rot_sin,          src->rot_sin,          m_bytes);

        for (int32_t p = 0; p < P; ++p) {
            memcpy(dst->pin_to_mode + (size_t)p * PSP_PLATE_MAX_MODES,
                   src->phi_to_mode + (size_t)p * (size_t)src->num_modes,
                   m_bytes);
        }
        for (int32_t z = 0; z < Z; ++z) {
            memcpy(dst->mode_to_zone_area + (size_t)z * PSP_PLATE_MAX_MODES,
                   src->mode_to_zone_area + (size_t)z * (size_t)src->num_modes,
                   m_bytes);
        }
    }

    for (int32_t z = 0; z < Z; ++z) {
        dst->zone_center_xyz_m[z][0] = src->zone_centers_xyz[z * 3 + 0];
        dst->zone_center_xyz_m[z][1] = src->zone_centers_xyz[z * 3 + 1];
        dst->zone_center_xyz_m[z][2] = src->zone_centers_xyz[z * 3 + 2];
    }
    if (Z > 0) {
        for (int32_t p = 0; p < P; ++p) {
            const int32_t pz = gp_clampi(src->pin_zone[p], 0, Z - 1);
            dst->hf_pin_weights[pz * PSP_PLATE_MAX_PINS + p] = 1.0;
        }
    }

    if (out_slope_to_mode != NULL && max_modes_stride > 0) {
        for (int32_t p = 0; p < P; ++p) {
            double *dst_row = out_slope_to_mode + (size_t)p * (size_t)max_modes_stride;
            memset(dst_row, 0, (size_t)max_modes_stride * sizeof(double));
            if (M > 0) {
                memcpy(dst_row,
                       src->slope_to_mode + (size_t)p * (size_t)src->num_modes,
                       (size_t)M * sizeof(double));
            }
        }
    }

    if (out_vis_phi != NULL && vis_cells > 0 && max_modes_stride > 0) {
        memset(out_vis_phi, 0, (size_t)vis_cells * (size_t)max_modes_stride * sizeof(float));
        if (src->vis_phi != NULL && M > 0) {
            const int32_t src_cells = src->vis_nx * src->vis_ny;
            const int32_t copy_cells = (vis_cells < src_cells) ? vis_cells : src_cells;
            for (int32_t c = 0; c < copy_cells; ++c) {
                memcpy(out_vis_phi + (size_t)c * (size_t)max_modes_stride,
                       src->vis_phi + (size_t)c * (size_t)src->num_modes,
                       (size_t)M * sizeof(float));
            }
        }
    }
}

void psp_general_plate_step_block(PSPGeneralPlate *p,
                                  const double *pin_forces,
                                  double *zone_vol_accel,
                                  int32_t frames) {
    if (!p || !pin_forces || !zone_vol_accel || frames <= 0) return;
    const int32_t M = p->num_modes;
    const int32_t P = p->num_pins;
    const int32_t Z = p->num_zones;
    const double dt = p->dt;

    int32_t done = 0;
    while (done < frames) {
        const int32_t chunk = (frames - done > 32) ? 32 : (frames - done);
        const double *f_in = pin_forces + (size_t)done * (size_t)P;
        double *z_out = zone_vol_accel + (size_t)done * (size_t)Z;

        /* modal_f [chunk x M] = f_in [chunk x P] * phi_to_mode [P x M] */
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    chunk, M, P, 1.0, f_in, P, p->phi_to_mode, M, 0.0, p->scratch_modal_f, M);

        for (int32_t t = 0; t < chunk; ++t) {
            const double *mf = p->scratch_modal_f + (size_t)t * (size_t)M;
            double *ma = p->scratch_modal_a + (size_t)t * (size_t)M;
            for (int32_t m = 0; m < M; ++m) {
                const double om = p->omega[m];
                const double rc = p->rot_cos[m], rs = p->rot_sin[m];
                const double um = p->u[m];
                const double vm = p->v[m] + mf[m] * dt;
                const double w_u = om * um;
                const double next_w_u = rc * w_u + rs * vm;
                const double next_v   = -rs * w_u + rc * vm;
                p->u[m] = next_w_u / om;
                p->v[m] = next_v;
                ma[m] = (next_v - (vm - mf[m] * dt)) / dt;
            }
        }

        /* z_out [chunk x Z] = modal_a [chunk x M] * mode_to_zone_area^T [M x Z] */
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    chunk, Z, M, 1.0, p->scratch_modal_a, M, p->mode_to_zone_area, M, 0.0, z_out, Z);
        done += chunk;
    }
}

void psp_general_plate_step_ports_sample(PSPGeneralPlate *p,
                                         const double *port_forces,
                                         double * _Nullable out_port_vel,
                                         double * _Nullable out_zone_vol_accel) {
    if (!p || !port_forces || p->num_modes <= 0) return;
    const int32_t M = p->num_modes;
    const int32_t P = p->num_pins;
    const int32_t Z = p->num_zones;
    const double dt = p->dt;
    double *mf = p->scratch_modal_f;
    double *ma = p->scratch_modal_a;

    memset(mf, 0, (size_t)M * sizeof(double));
    for (int32_t k = 0; k < P; ++k) {
        const double f0 = port_forces[2 * k + 0];
        const double f1 = port_forces[2 * k + 1];
        if (f0 != 0.0) {
            cblas_daxpy(M, f0, p->phi_to_mode + (size_t)k * M, 1, mf, 1);
        }
        if (f1 != 0.0) {
            cblas_daxpy(M, f1, p->slope_to_mode + (size_t)k * M, 1, mf, 1);
        }
    }

    for (int32_t m = 0; m < M; ++m) {
        const double om = p->omega[m];
        const double rc = p->rot_cos[m], rs = p->rot_sin[m];
        const double v_prev = p->v[m];
        const double v_imp = v_prev + mf[m] * dt;
        const double w_u = om * p->u[m];
        const double next_w_u = rc * w_u + rs * v_imp;
        const double next_v   = -rs * w_u + rc * v_imp;
        p->u[m] = next_w_u / om;
        p->v[m] = next_v;
        ma[m] = (next_v - v_prev) / dt;
    }

    if (out_port_vel) {
        for (int32_t k = 0; k < P; ++k) {
            out_port_vel[2 * k + 0] = cblas_ddot(M, p->phi_to_mode + (size_t)k * M, 1, p->v, 1);
            out_port_vel[2 * k + 1] = cblas_ddot(M, p->slope_to_mode + (size_t)k * M, 1, p->v, 1);
        }
    }
    if (out_zone_vol_accel) {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, Z, M, 1.0, p->mode_to_zone_area, M, ma, 1, 0.0, out_zone_vol_accel, 1);
    }
}

/* ========================================================================= *
 *  Passive 2-Port Foster Above-Band Continuum Completion (Arbitrary P, Z, L)
 * ========================================================================= */

struct PSPPlateContinuum {
    int32_t num_pins;
    int32_t num_zones;
    int32_t num_poles;
    double dt;
    double f_cut_hz;
    double f_max_hz;

    int32_t *pin_zone;          /* [P] */
    double *omega;              /* [P * L] */
    double *sigma;              /* [P * L] */
    double *rot_cos;            /* [P * L] */
    double *rot_sin;            /* [P * L] */
    double *b0;                 /* [P * L] */
    double *bslp;               /* [P * L] */
    double *zone_area;          /* [P * L] */
    double *gram_b0_sq;         /* [P] */
    double *gram_bslp_sq;       /* [P] */
    double *c_res_port0;        /* [P] */
    double *c_res_slope;        /* [P] */

    double *u0;                 /* [P * L] */
    double *v0;                 /* [P * L] */
    double *u1;                 /* [P * L] */
    double *v1;                 /* [P * L] */
};

void psp_plate_continuum_destroy(PSPPlateContinuum *c) {
    if (!c) return;
    free(c->pin_zone); free(c->omega); free(c->sigma);
    free(c->rot_cos); free(c->rot_sin);
    free(c->b0); free(c->bslp); free(c->zone_area);
    free(c->gram_b0_sq); free(c->gram_bslp_sq);
    free(c->c_res_port0); free(c->c_res_slope);
    free(c->u0); free(c->v0); free(c->u1); free(c->v1);
    free(c);
}

void psp_plate_continuum_reset(PSPPlateContinuum *c) {
    if (!c) return;
    const size_t n = (size_t)c->num_pins * (size_t)c->num_poles;
    if (n == 0) return;
    memset(c->u0, 0, n * sizeof(double));
    memset(c->v0, 0, n * sizeof(double));
    memset(c->u1, 0, n * sizeof(double));
    memset(c->v1, 0, n * sizeof(double));
}

PSPPlateContinuum * _Nullable psp_plate_continuum_create(
    const PSPGeneralPlate *plate,
    const PSPPlateContinuumConfig *cfg,
    const double * _Nullable pin_end_dist_m) {
    if (!plate || !cfg || plate->num_pins < 1 || plate->dt <= 0.0) return NULL;

    const int32_t P = plate->num_pins;
    const int32_t Z = plate->num_zones;
    const int32_t L = (cfg->num_poles >= 2 && cfg->num_poles <= 32) ? cfg->num_poles : 8;
    const double dt = plate->dt;
    const double fs = 1.0 / dt;

    double f_cut = cfg->f_cut_hz;
    if (!(f_cut > 0.0)) {
        if (plate->num_modes >= 2) {
            const int32_t ml = plate->num_modes - 1;
            const int32_t span = (ml >= 8) ? 8 : ml;
            const double df_mean = plate->mode_freq_hz[ml] / (double)plate->num_modes;
            const double df_loc  = (plate->mode_freq_hz[ml] - plate->mode_freq_hz[ml - span]) / (double)span;
            f_cut = fmax(50.0, plate->mode_freq_hz[ml] + 0.5 * fmax(0.5 * df_mean, df_loc));
        } else if (plate->num_modes == 1) {
            f_cut = fmax(50.0, 1.5 * plate->mode_freq_hz[0]);
        } else {
            f_cut = 500.0;
        }
    }
    const double f_hi = (cfg->f_max_hz > 0.0) ? fmin(cfg->f_max_hz, 0.47 * fs) : fmin(0.47 * fs, 16000.0);

    PSPPlateContinuum *c = (PSPPlateContinuum *)calloc(1, sizeof(PSPPlateContinuum));
    if (!c) return NULL;
    c->num_pins = P;
    c->num_zones = Z;
    c->num_poles = (f_hi > f_cut * 1.02) ? L : 0;
    c->dt = dt;
    c->f_cut_hz = f_cut;
    c->f_max_hz = fmax(f_cut, f_hi);

    const size_t PL = (size_t)P * (size_t)(c->num_poles > 0 ? c->num_poles : 1);
    c->pin_zone     = (int32_t *)calloc((size_t)P, sizeof(int32_t));
    c->omega        = (double *)calloc(PL, sizeof(double));
    c->sigma        = (double *)calloc(PL, sizeof(double));
    c->rot_cos      = (double *)calloc(PL, sizeof(double));
    c->rot_sin      = (double *)calloc(PL, sizeof(double));
    c->b0           = (double *)calloc(PL, sizeof(double));
    c->bslp         = (double *)calloc(PL, sizeof(double));
    c->zone_area    = (double *)calloc(PL, sizeof(double));
    c->gram_b0_sq   = (double *)calloc((size_t)P, sizeof(double));
    c->gram_bslp_sq = (double *)calloc((size_t)P, sizeof(double));
    c->c_res_port0  = (double *)calloc((size_t)P, sizeof(double));
    c->c_res_slope  = (double *)calloc((size_t)P, sizeof(double));
    c->u0           = (double *)calloc(PL, sizeof(double));
    c->v0           = (double *)calloc(PL, sizeof(double));
    c->u1           = (double *)calloc(PL, sizeof(double));
    c->v1           = (double *)calloc(PL, sizeof(double));
    memcpy(c->pin_zone, plate->pin_zone, (size_t)P * sizeof(int32_t));

    if (c->num_poles == 0) return c;

    const PSPPlateParamsSI *si = &plate->si;
    const double nu_xy = gp_clampd(si->poisson_xy, 0.0, 0.49);
    const double nu_yx = nu_xy * (si->Ey_Pa / fmax(1.0e5, si->Ex_Pa));
    const double denom = fmax(0.1, 1.0 - nu_xy * nu_yx);
    const double Q11 = si->Ex_Pa / denom;
    const double Q22 = si->Ey_Pa / denom;
    const double Q12 = nu_xy * si->Ey_Pa / denom;
    const double Q66 = si->Gxy_Pa;

    const double h_mean = 0.5 * (si->center_thickness_m + si->edge_thickness_m);
    const double rib_EI_sp = (cfg->rib_EI_per_spacing > 0.0)
        ? cfg->rib_EI_per_spacing
        : ((si->Ey_Pa * fmax(0.0, si->rib_stiffness_factor) * h_mean * h_mean * h_mean) / (12.0 * denom));
    const double eta = gp_clampd(si->wood_loss_factor, 1.0e-4, 0.5);
    const double rho_air = (cfg->air_density_kg_m3 > 0.0) ? cfg->air_density_kg_m3 : 1.204;
    const double c_air   = (cfg->speed_of_sound_m_s > 50.0) ? cfg->speed_of_sound_m_s : 343.0;

    const bool has_flex = (cfg->beam_EI_Nm2 > 0.0 && cfg->beam_mu_kg_m > 0.0);
    const double kB_unit = has_flex ? pow(cfg->beam_mu_kg_m / cfg->beam_EI_Nm2, 0.25) : 0.0;
    const double Zb_unit = has_flex ? pow(cfg->beam_mu_kg_m * cfg->beam_mu_kg_m * cfg->beam_mu_kg_m * cfg->beam_EI_Nm2, 0.25) : 0.0;
    const bool has_tors = (cfg->beam_GJ_Nm2 > 0.0 && cfg->beam_I_rot_kg_m > 0.0);
    const double cT = has_tors ? fmax(1.0, sqrt(cfg->beam_GJ_Nm2 / cfg->beam_I_rot_kg_m)) : 1.0;
    const double Zt_unit = has_tors ? sqrt(cfg->beam_GJ_Nm2 * cfg->beam_I_rot_kg_m) : 0.0;

    const double w_cut = 2.0 * M_PI * f_cut;
    const double w_hi  = 2.0 * M_PI * f_hi;
    const double log_step = log(w_hi / w_cut) / (double)L;

    for (int32_t k = 0; k < P; ++k) {
        const double h_k = fmax(1.0e-4, plate->pin_thickness_m[k]);
        const double I_k = (h_k * h_k * h_k) / 12.0;

        const double pin_span_y = (plate->pin_y_span_m != NULL && plate->pin_y_span_m[k] > 0.0)
            ? plate->pin_y_span_m[k]
            : si->length_y_m;
        double A_zone, L_zx, L_zy;
        if (Z >= 8) {
            L_zx = fmax(0.05, 0.25 * si->width_x_m);
            L_zy = fmax(0.05, 0.5 * pin_span_y);
            A_zone = L_zx * L_zy;
        } else if (Z == 4) {
            L_zx = fmax(0.05, 0.5 * si->width_x_m);
            L_zy = fmax(0.05, 0.5 * pin_span_y);
            A_zone = L_zx * L_zy;
        } else {
            A_zone = fmax(1.0e-4, plate->area_m2 / (double)Z);
            L_zx = sqrt(A_zone);
            L_zy = L_zx;
        }

        const double D1 = I_k * Q11;
        const double D2 = I_k * Q22 + rib_EI_sp;
        const double D12_eff = I_k * (Q12 + 2.0 * Q66);
        const double m_eff = si->density_kg_m3 * h_k * (1.0 + fmax(0.0, si->rib_mass_ratio) * (h_mean / h_k));
        const double M_plate = fmax(0.5, fma(m_eff, plate->area_m2, fmax(0.0, cfg->total_beam_mass_kg)));

        /* Angular average over [0, pi) for Cremer-Heckl orthotropic plate mobility & 2D directional wavenumber */
        double sum_inv_sqrt_D = 0.0, sum_inv_D = 0.0;
        double kx_u[64], ky_u[64];
        for (int a = 0; a < 64; ++a) {
            const double ang = (((double)a + 0.5) / 64.0) * M_PI;
            const double ca = cos(ang), sa = sin(ang);
            const double c2 = ca * ca, s2 = sa * sa;
            const double D_ang = fmax(1.0e-6, D1 * c2 * c2 + 2.0 * D12_eff * c2 * s2 + D2 * s2 * s2);
            sum_inv_sqrt_D += 1.0 / sqrt(D_ang);
            sum_inv_D += 1.0 / D_ang;
            const double kb_fourth = pow(m_eff / D_ang, 0.25);
            kx_u[a] = 0.5 * kb_fourth * L_zx * fabs(ca);
            ky_u[a] = 0.5 * kb_fourth * L_zy * fabs(sa);
        }
        sum_inv_sqrt_D /= 64.0;
        sum_inv_D /= 64.0;

        const double G_plate = sum_inv_sqrt_D / (8.0 * sqrt(m_eff));
        const double Z_plate = 1.0 / fmax(1.0e-9, G_plate);
        const double d_end = (pin_end_dist_m != NULL) ? fmax(0.0, pin_end_dist_m[k]) : 0.5;

        double b0_sq_sum = 0.0, bslp_sq_sum = 0.0, cr0 = 0.0, cr1 = 0.0;
        double area_cap[32], target_mag[32];
        const size_t base = (size_t)k * (size_t)L;

        for (int32_t l = 0; l < L; ++l) {
            const double w0 = w_cut * exp((double)l * log_step);
            const double w1 = w_cut * exp((double)(l + 1) * log_step);
            const double om = sqrt(w0 * w1);
            const double dw = w1 - w0;
            const double sqrt_om = sqrt(om);

            /* 1. Transverse conductance Re Y_00(om) >= 0 */
            double G0 = G_plate;
            if (has_flex) {
                const double kB = kB_unit * sqrt_om;
                const double end_s = 2.0 / (1.0 + 3.0 * exp(-2.0 * kB * d_end));
                const double Zb = end_s * Zb_unit * sqrt_om;
                const double Zr = Z_plate + Zb;
                G0 = Zr / (Zr * Zr + Zb * Zb);
            }
            const double b0 = sqrt((2.0 / M_PI) * G0 * dw);

            /* 2. Rotational slope conductance Re Y_11(om) >= 0 */
            const double G_rot = (om * sum_inv_D) / 16.0;
            double G1 = G_rot;
            if (has_tors) {
                const double Z_rot = 1.0 / fmax(1.0e-9, G_rot);
                const double kT = om / cT;
                const double end_s = 2.0 / (1.0 + exp(-2.0 * kT * d_end));
                G1 = 1.0 / (Z_rot + end_s * Zt_unit);
            }
            const double b1 = sqrt((2.0 / M_PI) * G1 * dw);

            /* 3. Passive 64-angle 2D orthotropic SEA radiation area */
            double area2_ang = 0.0;
            for (int a = 0; a < 64; ++a) {
                const double sxy = gp_sinc1(sqrt_om * kx_u[a]) * gp_sinc1(sqrt_om * ky_u[a]);
                area2_ang = fma(sxy, sxy, area2_ang);
            }
            area2_ang *= (1.0 / 64.0);

            const double A2_phys = (A_zone * A_zone / M_plate) * area2_ang;
            const double sig_rad = (rho_air * om * om / (8.0 * M_PI * c_air)) * A2_phys;
            const double sig_phys = 0.5 * eta * om + sig_rad;
            const double sig_band = fmax(0.5 * dw, sig_phys);
            const double area_incoh = sqrt((sig_band / fmax(1.0e-6, sig_phys)) * A2_phys);
            area_cap[l] = area_incoh;
            target_mag[l] = sqrt((G0 * om * om * A2_phys) / fmax(1.0e-9, 2.0 * sig_phys));

            c->omega[base + l] = om;
            c->sigma[base + l] = sig_band;
            const double r = exp(-sig_band * dt);
            c->rot_cos[base + l] = r * cos(om * dt);
            c->rot_sin[base + l] = r * sin(om * dt);
            c->b0[base + l] = b0;
            c->bslp[base + l] = b1;
            c->zone_area[base + l] = area_incoh;

            b0_sq_sum += b0 * b0;
            bslp_sq_sum += b1 * b1;
            cr0 += (b0 * b0) / (om * om);
            cr1 += (b1 * b1) / (om * om);
        }

        /* 2-iteration multi-pole SEA overlap normalization */
        for (int iter = 0; iter < 2; ++iter) {
            double next_area[32];
            for (int32_t l = 0; l < L; ++l) {
                const double w = c->omega[base + l], w2 = w * w;
                double h_re = 0.0, h_im = 0.0;
                for (int32_t j = 0; j < L; ++j) {
                    const double omj = c->omega[base + j], sigj = c->sigma[base + j];
                    const double dr = omj * omj + sigj * sigj - w2;
                    const double di = -2.0 * sigj * w;
                    const double den = fmax(1.0e-18, dr * dr + di * di);
                    const double sc = (-w2 * c->b0[base + j] * c->zone_area[base + j]) / den;
                    h_re = fma(dr, sc, h_re);
                    h_im = fma(di, sc, h_im);
                }
                const double mag = hypot(h_re, h_im);
                const double a_new = (mag > 1.0e-18) ? (c->zone_area[base + l] * (target_mag[l] / mag)) : c->zone_area[base + l];
                next_area[l] = gp_clampd(a_new, 0.20 * area_cap[l], area_cap[l]);
            }
            memcpy(&c->zone_area[base], next_area, (size_t)L * sizeof(double));
        }

        c->gram_b0_sq[k] = b0_sq_sum;
        c->gram_bslp_sq[k] = bslp_sq_sum;
        c->c_res_port0[k] = cr0;
        c->c_res_slope[k] = cr1;
    }

    return c;
}

int32_t psp_plate_continuum_num_pins(const PSPPlateContinuum *c)  { return c ? c->num_pins : 0; }
int32_t psp_plate_continuum_num_poles(const PSPPlateContinuum *c) { return c ? c->num_poles : 0; }
double  psp_plate_continuum_f_cut_hz(const PSPPlateContinuum *c)  { return c ? c->f_cut_hz : 0.0; }
double  psp_plate_continuum_f_max_hz(const PSPPlateContinuum *c)  { return c ? c->f_max_hz : 0.0; }
const double *psp_plate_continuum_gram_b0_sq(const PSPPlateContinuum *c)   { return c->gram_b0_sq; }
const double *psp_plate_continuum_gram_bslp_sq(const PSPPlateContinuum *c) { return c->gram_bslp_sq; }
const double *psp_plate_continuum_c_res_port0(const PSPPlateContinuum *c)  { return c->c_res_port0; }
const double *psp_plate_continuum_c_res_slope(const PSPPlateContinuum *c)  { return c->c_res_slope; }
const int32_t *psp_plate_continuum_pin_zone(const PSPPlateContinuum *c)    { return c->pin_zone; }
const double *psp_plate_continuum_omega(const PSPPlateContinuum *c)        { return c->omega; }
const double *psp_plate_continuum_sigma(const PSPPlateContinuum *c)        { return c->sigma; }
const double *psp_plate_continuum_rot_cos(const PSPPlateContinuum *c)      { return c->rot_cos; }
const double *psp_plate_continuum_rot_sin(const PSPPlateContinuum *c)      { return c->rot_sin; }
const double *psp_plate_continuum_b0(const PSPPlateContinuum *c)           { return c->b0; }
const double *psp_plate_continuum_bslp(const PSPPlateContinuum *c)         { return c->bslp; }
const double *psp_plate_continuum_zone_area(const PSPPlateContinuum *c)    { return c->zone_area; }

void psp_plate_continuum_admittance_real(const PSPPlateContinuum *c,
                                         int32_t pin_index,
                                         double omega_rad_s,
                                         double *out_re_y00,
                                         double *out_re_y11) {
    *out_re_y00 = 0.0;
    *out_re_y11 = 0.0;
    if (!c || pin_index < 0 || pin_index >= c->num_pins || c->num_poles <= 0) return;
    const size_t base = (size_t)pin_index * (size_t)c->num_poles;
    const double w = omega_rad_s;
    const double w2 = w * w;
    double y0 = 0.0, y1 = 0.0;
    for (int32_t l = 0; l < c->num_poles; ++l) {
        /* For a damped oscillator H_v(i w) = (i w * b^2) / ((om^2 + sig^2 - w^2) + i * 2 sig w):
         * Re H_v(i w) = (2 * sig * w^2 * b^2) / ((om^2 + sig^2 - w^2)^2 + (2 sig w)^2) >= 0. */
        const double om = c->omega[base + l];
        const double sig = c->sigma[base + l];
        const double dr = om * om + sig * sig - w2;
        const double di = 2.0 * sig * w;
        const double ker = (2.0 * sig * w2) / fmax(1.0e-30, dr * dr + di * di);
        const double b0 = c->b0[base + l];
        const double b1 = c->bslp[base + l];
        y0 = fma(b0 * b0, ker, y0);
        y1 = fma(b1 * b1, ker, y1);
    }
    *out_re_y00 = y0;
    *out_re_y11 = y1;
}

void psp_plate_continuum_step_ports_sample(PSPPlateContinuum *c,
                                           const double *port_forces,
                                           double * _Nullable io_port_vel,
                                           double * _Nullable io_zone_vol_accel) {
    if (!c || !port_forces || c->num_poles <= 0) return;
    const int32_t P = c->num_pins;
    const int32_t L = c->num_poles;
    const double dt = c->dt;
    const double inv_dt = 1.0 / dt;

    for (int32_t k = 0; k < P; ++k) {
        const double f0 = port_forces[2 * k + 0];
        const double f1 = port_forces[2 * k + 1];
        const size_t base = (size_t)k * (size_t)L;
        const int32_t z = c->pin_zone[k];

        double v0_sum = 0.0, v1_sum = 0.0, a_zone = 0.0;
        for (int32_t l = 0; l < L; ++l) {
            const double om = c->omega[base + l];
            const double rc = c->rot_cos[base + l];
            const double rs = c->rot_sin[base + l];
            const double b0 = c->b0[base + l];
            const double b1 = c->bslp[base + l];

            /* Port 0 (transverse) */
            const double vp0 = c->v0[base + l];
            const double vi0 = vp0 + (b0 * f0) * dt;
            const double wu0 = om * c->u0[base + l];
            const double nwu0 = rc * wu0 + rs * vi0;
            const double nv0  = -rs * wu0 + rc * vi0;
            c->u0[base + l] = nwu0 / om;
            c->v0[base + l] = nv0;
            v0_sum = fma(b0, nv0, v0_sum);
            a_zone = fma(c->zone_area[base + l], (nv0 - vp0) * inv_dt, a_zone);

            /* Port 1 (slope) */
            const double vp1 = c->v1[base + l];
            const double vi1 = vp1 + (b1 * f1) * dt;
            const double wu1 = om * c->u1[base + l];
            const double nwu1 = rc * wu1 + rs * vi1;
            const double nv1  = -rs * wu1 + rc * vi1;
            c->u1[base + l] = nwu1 / om;
            c->v1[base + l] = nv1;
            v1_sum = fma(b1, nv1, v1_sum);
        }
        if (io_port_vel) {
            io_port_vel[2 * k + 0] += v0_sum;
            io_port_vel[2 * k + 1] += v1_sum;
        }
        if (io_zone_vol_accel && z >= 0 && z < c->num_zones) {
            io_zone_vol_accel[z] += a_zone;
        }
    }
}

void psp_plate_continuum_step_block(PSPPlateContinuum *c,
                                    const double *pin_forces,
                                    double *io_zone_vol_accel,
                                    int32_t frames) {
    if (!c || !pin_forces || !io_zone_vol_accel || frames <= 0 || c->num_poles <= 0) return;
    const int32_t P = c->num_pins;
    const int32_t Z = c->num_zones;
    const int32_t L = c->num_poles;
    const double dt = c->dt;
    const double inv_dt = 1.0 / dt;

    for (int32_t t = 0; t < frames; ++t) {
        const double *f_row = pin_forces + (size_t)t * (size_t)P;
        double *z_row = io_zone_vol_accel + (size_t)t * (size_t)Z;
        for (int32_t k = 0; k < P; ++k) {
            const double f0 = f_row[k];
            const size_t base = (size_t)k * (size_t)L;
            const int32_t z = c->pin_zone[k];
            double a_zone = 0.0;
            for (int32_t l = 0; l < L; ++l) {
                const double om = c->omega[base + l];
                const double rc = c->rot_cos[base + l];
                const double rs = c->rot_sin[base + l];
                const double vp0 = c->v0[base + l];
                const double vi0 = vp0 + (c->b0[base + l] * f0) * dt;
                const double wu0 = om * c->u0[base + l];
                const double nwu0 = rc * wu0 + rs * vi0;
                const double nv0  = -rs * wu0 + rc * vi0;
                c->u0[base + l] = nwu0 / om;
                c->v0[base + l] = nv0;
                a_zone = fma(c->zone_area[base + l], (nv0 - vp0) * inv_dt, a_zone);
            }
            if (z >= 0 && z < Z) z_row[z] += a_zone;
        }
    }
}

double psp_plate_continuum_energy_J(const PSPPlateContinuum *c) {
    if (!c || c->num_poles <= 0) return 0.0;
    const size_t n = (size_t)c->num_pins * (size_t)c->num_poles;
    double e = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double om = c->omega[i];
        const double wu0 = om * c->u0[i], v0 = c->v0[i];
        const double wu1 = om * c->u1[i], v1 = c->v1[i];
        e = fma(0.5, wu0 * wu0 + v0 * v0 + wu1 * wu1 + v1 * v1, e);
    }
    return e;
}

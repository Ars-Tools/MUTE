//
//  psp_plate_fem.c
//  MUTE — Generic 2D Orthotropic C1 Hermite Plate FEM Modal Resonator (Accelerate LAPACK & AMX BLAS)
//
#include "psp_plate_fem.h"
#include "gl_quadrature.h"
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double clampd(double x, double lo, double hi) {
    return simd_clamp(x, lo, hi);
}

static void hermite_1d(double s, double a,
                       double H[4], double dH_dx[4], double d2H_dx2[4]) {
    double s2 = s * s;
    double s3 = s2 * s;
    double inv_a = 1.0 / a;
    double inv_a2 = inv_a * inv_a;

    H[0] = 1.0 - 3.0 * s2 + 2.0 * s3;
    H[1] = a * (s - 2.0 * s2 + s3);
    H[2] = 3.0 * s2 - 2.0 * s3;
    H[3] = a * (-s2 + s3);

    dH_dx[0] = (-6.0 * s + 6.0 * s2) * inv_a;
    dH_dx[1] = 1.0 - 4.0 * s + 3.0 * s2;
    dH_dx[2] = (6.0 * s - 6.0 * s2) * inv_a;
    dH_dx[3] = -2.0 * s + 3.0 * s2;

    d2H_dx2[0] = (-6.0 + 12.0 * s) * inv_a2;
    d2H_dx2[1] = (-4.0 + 6.0 * s) * inv_a;
    d2H_dx2[2] = (6.0 - 12.0 * s) * inv_a2;
    d2H_dx2[3] = (-2.0 + 6.0 * s) * inv_a;
}

static double plate_thickness_at(const PSPPlateParamsSI *si, double x, double y) {
    double nx = 2.0 * (x / si->width_x_m) - 1.0;
    double ny = 2.0 * (y / si->length_y_m) - 1.0;
    double r2 = clampd(0.5 * (nx * nx + ny * ny), 0.0, 1.0);
    return si->center_thickness_m + (si->edge_thickness_m - si->center_thickness_m) * r2;
}

static double eval_fem_field(int32_t nx, int32_t ny, double lx, double ly,
                             const double *full_dof_vec, double x, double y) {
    double ax = lx / (double)nx;
    double ay = ly / (double)ny;
    double cx = clampd(x, 0.0, lx - 1.0e-9);
    double cy = clampd(y, 0.0, ly - 1.0e-9);

    int32_t ex = (int32_t)floor(cx / ax);
    int32_t ey = (int32_t)floor(cy / ay);
    if (ex >= nx) ex = nx - 1;
    if (ey >= ny) ey = ny - 1;

    double sx = (cx - (double)ex * ax) / ax;
    double sy = (cy - (double)ey * ay) / ay;

    double Hx[4], dHx[4], d2Hx[4];
    double Hy[4], dHy[4], d2Hy[4];
    hermite_1d(sx, ax, Hx, dHx, d2Hx);
    hermite_1d(sy, ay, Hy, dHy, d2Hy);

    int32_t nodes_x = nx + 1;
    int32_t corner_nodes[4] = {
        ey * nodes_x + ex,
        ey * nodes_x + (ex + 1),
        (ey + 1) * nodes_x + ex,
        (ey + 1) * nodes_x + (ex + 1)
    };
    int32_t ix_map[4] = {0, 2, 0, 2};
    int32_t iy_map[4] = {0, 0, 2, 2};

    double val = 0.0;
    for (int c = 0; c < 4; c++) {
        int32_t base = corner_nodes[c] * 4;
        int hx0 = ix_map[c];
        int hy0 = iy_map[c];
        val += full_dof_vec[base + 0] * (Hx[hx0]     * Hy[hy0]);
        val += full_dof_vec[base + 1] * (Hx[hx0 + 1] * Hy[hy0]);
        val += full_dof_vec[base + 2] * (Hx[hx0]     * Hy[hy0 + 1]);
        val += full_dof_vec[base + 3] * (Hx[hx0 + 1] * Hy[hy0 + 1]);
    }
    return val;
}

static void build_default_zone_bounds(int32_t num_zones,
                                      double lx,
                                      double ly,
                                      double z_m,
                                      PSPPlateZoneBounds out_bounds[PSP_PLATE_MAX_ZONES]) {
    if (num_zones == 4) {
        /* Canonical 2x2 quadrant partition (Bass-LL, MidLow-UL, MidHigh-LR, Treble-UR) */
        out_bounds[0] = (PSPPlateZoneBounds){0.0,      0.5 * lx, 0.0,      0.5 * ly, z_m};
        out_bounds[1] = (PSPPlateZoneBounds){0.0,      0.5 * lx, 0.5 * ly, ly,       z_m};
        out_bounds[2] = (PSPPlateZoneBounds){0.5 * lx, lx,       0.0,      0.5 * ly, z_m};
        out_bounds[3] = (PSPPlateZoneBounds){0.5 * lx, lx,       0.5 * ly, ly,       z_m};
        return;
    }
    double const dx = lx / (double)num_zones;
    for (int32_t z = 0; z < num_zones; z++) {
        out_bounds[z] = (PSPPlateZoneBounds){
            (double)z * dx,
            (double)(z + 1) * dx,
            0.0,
            ly,
            z_m
        };
    }
}

bool psp_plate_fem_init(PSPPlateFEM *plate,
                        const PSPPlateParamsSI *params,
                        int32_t nx_in,
                        int32_t ny_in,
                        int32_t num_pins_in,
                        const double * _Nullable pin_norm_x,
                        const double * _Nullable pin_norm_y,
                        int32_t num_zones_in,
                        const PSPPlateZoneBounds * _Nullable custom_zones,
                        double default_plane_z_m,
                        double max_modal_freq_hz,
                        double fs_sim) {
    if (!plate || !params) return false;
    memset(plate, 0, sizeof(PSPPlateFEM));
    plate->si = *params;
    plate->dt = (fs_sim > 8000.0) ? (1.0 / fs_sim) : (1.0 / 96000.0);

    const int32_t NX = (nx_in >= 2 && nx_in <= 20) ? nx_in : PSP_PLATE_DEFAULT_NX;
    const int32_t NY = (ny_in >= 2 && ny_in <= 20) ? ny_in : PSP_PLATE_DEFAULT_NY;
    const int32_t PINS = (num_pins_in < 1) ? 1 : ((num_pins_in > PSP_PLATE_MAX_PINS) ? PSP_PLATE_MAX_PINS : num_pins_in);
    const int32_t ZONES = (num_zones_in < 1) ? 1 : ((num_zones_in > PSP_PLATE_MAX_ZONES) ? PSP_PLATE_MAX_ZONES : num_zones_in);
    plate->num_pins = PINS;
    plate->num_zones = ZONES;

    // The broadband path interpolates by pin index, independent of the FEM
    // shape functions. Unused entries are zero from the plate initialization.
    if (ZONES > 1) {
        const double denom = PINS > 1 ? (double)(PINS - 1) : 1.0;
        for (int32_t k = 0; k < PINS; ++k) {
            const double zp = ((double)k / denom) * (double)(ZONES - 1);
            int32_t z0 = (int32_t)zp;
            if (z0 > ZONES - 2) z0 = ZONES - 2;
            const double zf = zp - (double)z0;
            plate->hf_pin_weights[z0 * PSP_PLATE_MAX_PINS + k] = 1.0 - zf;
            plate->hf_pin_weights[(z0 + 1) * PSP_PLATE_MAX_PINS + k] = zf;
        }
    }

    const int32_t nodes_x = NX + 1;
    const int32_t nodes_y = NY + 1;
    const int32_t num_nodes = nodes_x * nodes_y;
    const int32_t total_raw_dofs = num_nodes * 4;

    const double lx = fmax(0.05, plate->si.width_x_m);
    const double ly = fmax(0.05, plate->si.length_y_m);
    const double ax = lx / (double)NX;
    const double ay = ly / (double)NY;

    int32_t *dof_map = (int32_t *)malloc((size_t)total_raw_dofs * sizeof(int32_t));
    if (!dof_map) return false;

    int32_t n_free = 0;
    for (int32_t iy = 0; iy < nodes_y; iy++) {
        for (int32_t ix = 0; ix < nodes_x; ix++) {
            int32_t node = iy * nodes_x + ix;
            bool on_x_edge = (ix == 0 || ix == NX);
            bool on_y_edge = (iy == 0 || iy == NY);

            dof_map[node * 4 + 0] = (on_x_edge || on_y_edge) ? -1 : n_free++;
            dof_map[node * 4 + 1] = on_y_edge ? -1 : n_free++;
            dof_map[node * 4 + 2] = on_x_edge ? -1 : n_free++;
            dof_map[node * 4 + 3] = n_free++;
        }
    }
    plate->num_dofs = n_free;

    double *K_mat = (double *)calloc((size_t)n_free * (size_t)n_free, sizeof(double));
    double *M_mat = (double *)calloc((size_t)n_free * (size_t)n_free, sizeof(double));
    if (!K_mat || !M_mat) {
        free(dof_map); free(K_mat); free(M_mat);
        return false;
    }

    gl_quadrature_t const * const gl5 = gl_quadrature_create(5);
    gl_quadrature_t const * const gl8 = gl_quadrature_create(8);
    if (!gl5 || !gl8) {
        if (gl5) gl_quadrature_destroy(gl5);
        if (gl8) gl_quadrature_destroy(gl8);
        free(dof_map); free(K_mat); free(M_mat);
        return false;
    }

    double gp[5], gw[5];
    for (int q = 0; q < 5; q++) {
        gp[q] = 0.5 * (gl5->factor[q] + 1.0);
        gw[q] = 0.5 * gl5->factor[5 + q];
    }

    const double nu_xy = plate->si.poisson_xy;
    const double nu_yx = nu_xy * (plate->si.Ey_Pa / fmax(1.0e5, plate->si.Ex_Pa));
    const double ortho_denom = fmax(0.1, 1.0 - nu_xy * nu_yx);

    for (int32_t ey = 0; ey < NY; ey++) {
        for (int32_t ex = 0; ex < NX; ex++) {
            int32_t corner_nodes[4] = {
                ey * nodes_x + ex,
                ey * nodes_x + (ex + 1),
                (ey + 1) * nodes_x + ex,
                (ey + 1) * nodes_x + (ex + 1)
            };
            int32_t ix_map[4] = {0, 2, 0, 2};
            int32_t iy_map[4] = {0, 0, 2, 2};

            int32_t elem_global_dofs[16];
            for (int c = 0; c < 4; c++) {
                for (int d = 0; d < 4; d++) {
                    elem_global_dofs[c * 4 + d] = dof_map[corner_nodes[c] * 4 + d];
                }
            }

            double Ke[16][16];
            double Me[16][16];
            memset(Ke, 0, sizeof(Ke));
            memset(Me, 0, sizeof(Me));

            for (int qy = 0; qy < 5; qy++) {
                double sy = gp[qy];
                double y_phys = ((double)ey + sy) * ay;
                double Hy[4], dHy[4], d2Hy[4];
                hermite_1d(sy, ay, Hy, dHy, d2Hy);

                for (int qx = 0; qx < 5; qx++) {
                    double sx = gp[qx];
                    double x_phys = ((double)ex + sx) * ax;
                    double Hx[4], dHx[4], d2Hx[4];
                    hermite_1d(sx, ax, Hx, dHx, d2Hx);

                    double dA = gw[qx] * gw[qy] * ax * ay;
                    double h = plate_thickness_at(&plate->si, x_phys, y_phys);
                    double h3 = h * h * h;

                    double Dx = (plate->si.Ex_Pa * h3) / (12.0 * ortho_denom);
                    double Dy = ((plate->si.Ey_Pa + plate->si.Ex_Pa * plate->si.rib_stiffness_factor) * h3) / (12.0 * ortho_denom);
                    double D1 = nu_xy * (plate->si.Ey_Pa * h3) / (12.0 * ortho_denom);
                    double Dxy = (plate->si.Gxy_Pa * h3) / 12.0;
                    double mass_per_area = plate->si.density_kg_m3 * h * (1.0 + plate->si.rib_mass_ratio);

                    double N_w[16], N_xx[16], N_yy[16], N_xy[16];
                    for (int c = 0; c < 4; c++) {
                        int hx0 = ix_map[c];
                        int hy0 = iy_map[c];
                        int b = c * 4;

                        N_w[b + 0]  = Hx[hx0]     * Hy[hy0];
                        N_w[b + 1]  = Hx[hx0 + 1] * Hy[hy0];
                        N_w[b + 2]  = Hx[hx0]     * Hy[hy0 + 1];
                        N_w[b + 3]  = Hx[hx0 + 1] * Hy[hy0 + 1];

                        N_xx[b + 0] = d2Hx[hx0]     * Hy[hy0];
                        N_xx[b + 1] = d2Hx[hx0 + 1] * Hy[hy0];
                        N_xx[b + 2] = d2Hx[hx0]     * Hy[hy0 + 1];
                        N_xx[b + 3] = d2Hx[hx0 + 1] * Hy[hy0 + 1];

                        N_yy[b + 0] = Hx[hx0]     * d2Hy[hy0];
                        N_yy[b + 1] = Hx[hx0 + 1] * d2Hy[hy0];
                        N_yy[b + 2] = Hx[hx0]     * d2Hy[hy0 + 1];
                        N_yy[b + 3] = Hx[hx0 + 1] * d2Hy[hy0 + 1];

                        N_xy[b + 0] = dHx[hx0]     * dHy[hy0];
                        N_xy[b + 1] = dHx[hx0 + 1] * dHy[hy0];
                        N_xy[b + 2] = dHx[hx0]     * dHy[hy0 + 1];
                        N_xy[b + 3] = dHx[hx0 + 1] * dHy[hy0 + 1];
                    }

                    for (int i = 0; i < 16; i++) {
                        for (int j = i; j < 16; j++) {
                            double k_ij = Dx * N_xx[i] * N_xx[j]
                                        + D1 * (N_xx[i] * N_yy[j] + N_yy[i] * N_xx[j])
                                        + Dy * N_yy[i] * N_yy[j]
                                        + 4.0 * Dxy * N_xy[i] * N_xy[j]
                                        + plate->si.crown_arch_stiffness * N_w[i] * N_w[j];
                            double m_ij = mass_per_area * N_w[i] * N_w[j];
                            Ke[i][j] += k_ij * dA;
                            Me[i][j] += m_ij * dA;
                        }
                    }
                }

                if (ex == 0 || ex == NX - 1) {
                    double sx_edge = (ex == 0) ? 0.0 : 1.0;
                    double Hx[4], dHx[4], d2Hx[4];
                    hermite_1d(sx_edge, ax, Hx, dHx, d2Hx);
                    double ds_y = gw[qy] * ay;
                    double N_wx[16];
                    for (int c = 0; c < 4; c++) {
                        int hx0 = ix_map[c], hy0 = iy_map[c], b = c * 4;
                        N_wx[b + 0] = dHx[hx0]     * Hy[hy0];
                        N_wx[b + 1] = dHx[hx0 + 1] * Hy[hy0];
                        N_wx[b + 2] = dHx[hx0]     * Hy[hy0 + 1];
                        N_wx[b + 3] = dHx[hx0 + 1] * Hy[hy0 + 1];
                    }
                    for (int i = 0; i < 16; i++) {
                        for (int j = i; j < 16; j++) {
                            Ke[i][j] += plate->si.rim_rot_stiffness * N_wx[i] * N_wx[j] * ds_y;
                        }
                    }
                }
            }

            if (ey == 0 || ey == NY - 1) {
                for (int qx = 0; qx < 5; qx++) {
                    double sx = gp[qx];
                    double sy_edge = (ey == 0) ? 0.0 : 1.0;
                    double Hx[4], dHx[4], d2Hx[4], Hy[4], dHy[4], d2Hy[4];
                    hermite_1d(sx, ax, Hx, dHx, d2Hx);
                    hermite_1d(sy_edge, ay, Hy, dHy, d2Hy);
                    double ds_x = gw[qx] * ax;
                    double N_wy[16];
                    for (int c = 0; c < 4; c++) {
                        int hx0 = ix_map[c], hy0 = iy_map[c], b = c * 4;
                        N_wy[b + 0] = Hx[hx0]     * dHy[hy0];
                        N_wy[b + 1] = Hx[hx0 + 1] * dHy[hy0];
                        N_wy[b + 2] = Hx[hx0]     * dHy[hy0 + 1];
                        N_wy[b + 3] = Hx[hx0 + 1] * dHy[hy0 + 1];
                    }
                    for (int i = 0; i < 16; i++) {
                        for (int j = i; j < 16; j++) {
                            Ke[i][j] += plate->si.rim_rot_stiffness * N_wy[i] * N_wy[j] * ds_x;
                        }
                    }
                }
            }

            for (int i = 0; i < 16; i++) {
                int32_t gi = elem_global_dofs[i];
                if (gi < 0) continue;
                for (int j = i; j < 16; j++) {
                    int32_t gj = elem_global_dofs[j];
                    if (gj < 0) continue;
                    double kv = Ke[i][j];
                    double mv = Me[i][j];
                    K_mat[(size_t)gj * (size_t)n_free + (size_t)gi] += kv;
                    M_mat[(size_t)gj * (size_t)n_free + (size_t)gi] += mv;
                    if (gi != gj) {
                        K_mat[(size_t)gi * (size_t)n_free + (size_t)gj] += kv;
                        M_mat[(size_t)gi * (size_t)n_free + (size_t)gj] += mv;
                    }
                }
            }
        }
    }

    /* Add lumped bridge mass along the drive pin coordinates */
    if (pin_norm_x && pin_norm_y && plate->si.bridge_mass_kg_m > 0.0) {
        double bridge_seg_len = (0.75 * simd_length((simd_double2 const){lx, ly})) / (double)PINS;
        double m_pin = plate->si.bridge_mass_kg_m * bridge_seg_len;

        for (int32_t k = 0; k < PINS; k++) {
            double bx = clampd(pin_norm_x[k], 0.05, 0.95) * lx;
            double by = clampd(pin_norm_y[k], 0.05, 0.95) * ly;
            int32_t ex = (int32_t)floor(bx / ax);
            int32_t ey = (int32_t)floor(by / ay);
            if (ex >= NX) ex = NX - 1;
            if (ey >= NY) ey = NY - 1;
            double sx = (bx - (double)ex * ax) / ax;
            double sy = (by - (double)ey * ay) / ay;

            double Hx[4], dHx[4], d2Hx[4], Hy[4], dHy[4], d2Hy[4];
            hermite_1d(sx, ax, Hx, dHx, d2Hx);
            hermite_1d(sy, ay, Hy, dHy, d2Hy);

            int32_t corner_nodes[4] = {
                ey * nodes_x + ex, ey * nodes_x + (ex + 1),
                (ey + 1) * nodes_x + ex, (ey + 1) * nodes_x + (ex + 1)
            };
            int32_t ix_map[4] = {0, 2, 0, 2};
            int32_t iy_map[4] = {0, 0, 2, 2};

            double Nw[16];
            int32_t gdof[16];
            for (int c = 0; c < 4; c++) {
                int hx0 = ix_map[c], hy0 = iy_map[c], b = c * 4;
                Nw[b + 0] = Hx[hx0]     * Hy[hy0];
                Nw[b + 1] = Hx[hx0 + 1] * Hy[hy0];
                Nw[b + 2] = Hx[hx0]     * Hy[hy0 + 1];
                Nw[b + 3] = Hx[hx0 + 1] * Hy[hy0 + 1];
                for (int d = 0; d < 4; d++) {
                    gdof[b + d] = dof_map[corner_nodes[c] * 4 + d];
                }
            }
            for (int i = 0; i < 16; i++) {
                if (gdof[i] < 0) continue;
                for (int j = 0; j < 16; j++) {
                    if (gdof[j] < 0) continue;
                    M_mat[(size_t)gdof[j] * (size_t)n_free + (size_t)gdof[i]] += m_pin * Nw[i] * Nw[j];
                }
            }
        }
    }

    __LAPACK_int itype = 1;
    char jobz = 'V';
    char uplo = 'U';
    __LAPACK_int N_lapack = (__LAPACK_int)n_free;
    __LAPACK_int lda = N_lapack;
    __LAPACK_int ldb = N_lapack;
    double *eig_vals = (double *)calloc((size_t)n_free, sizeof(double));

    double work_query = 0.0;
    __LAPACK_int iwork_query = 0;
    __LAPACK_int lwork = -1;
    __LAPACK_int liwork = -1;
    __LAPACK_int info = 0;

    dsygvd_(&itype, &jobz, &uplo, &N_lapack, K_mat, &lda, M_mat, &ldb,
            eig_vals, &work_query, &lwork, &iwork_query, &liwork, &info);

    lwork = (__LAPACK_int)ceil(work_query) + 64;
    liwork = iwork_query + 32;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    __LAPACK_int *iwork = (__LAPACK_int *)malloc((size_t)liwork * sizeof(__LAPACK_int));

    dsygvd_(&itype, &jobz, &uplo, &N_lapack, K_mat, &lda, M_mat, &ldb,
            eig_vals, work, &lwork, iwork, &liwork, &info);

    free(work);
    free(iwork);

    if (info != 0) {
        gl_quadrature_destroy(gl5);
        gl_quadrature_destroy(gl8);
        free(eig_vals); free(K_mat); free(M_mat); free(dof_map);
        return false;
    }

    PSPPlateZoneBounds z_bounds[PSP_PLATE_MAX_ZONES];
    if (custom_zones) {
        memcpy(z_bounds, custom_zones, (size_t)ZONES * sizeof(PSPPlateZoneBounds));
    } else {
        build_default_zone_bounds(ZONES, lx, ly, default_plane_z_m, z_bounds);
    }

    for (int32_t z = 0; z < ZONES; z++) {
        plate->zone_center_xyz_m[z][0] = 0.5 * (z_bounds[z].x0_m + z_bounds[z].x1_m);
        plate->zone_center_xyz_m[z][1] = 0.5 * (z_bounds[z].y0_m + z_bounds[z].y1_m);
        plate->zone_center_xyz_m[z][2] = z_bounds[z].z_m;
    }

    double *full_mode = (double *)calloc((size_t)total_raw_dofs, sizeof(double));
    int32_t kept = 0;
    const double cutoff_hz = (max_modal_freq_hz > 200.0) ? max_modal_freq_hz : 3400.0;

    for (int32_t m_idx = 0; m_idx < n_free && kept < PSP_PLATE_MAX_MODES; m_idx++) {
        double lambda = eig_vals[m_idx];
        if (lambda <= 100.0) continue;
        double omega = sqrt(lambda);
        double freq_hz = omega / (2.0 * M_PI);
        if (freq_hz > cutoff_hz) break;

        const double *eig_col = &K_mat[(size_t)m_idx * (size_t)n_free];
        memset(full_mode, 0, (size_t)total_raw_dofs * sizeof(double));
        for (int32_t r = 0; r < total_raw_dofs; r++) {
            int32_t gd = dof_map[r];
            if (gd >= 0) full_mode[r] = eig_col[gd];
        }

        plate->omega[kept] = omega;
        plate->mode_freq_hz[kept] = freq_hz;

        for (int32_t k = 0; k < PINS; k++) {
            double bx = (pin_norm_x ? clampd(pin_norm_x[k], 0.05, 0.95) : 0.5) * lx;
            double by = (pin_norm_y ? clampd(pin_norm_y[k], 0.05, 0.95) : 0.5) * ly;
            plate->pin_to_mode[k * PSP_PLATE_MAX_MODES + kept] =
                eval_fem_field(NX, NY, lx, ly, full_mode, bx, by);
        }

        for (int32_t z = 0; z < ZONES; z++) {
            simd_double2 const lower = {z_bounds[z].x0_m, z_bounds[z].y0_m};
            simd_double2 const upper = {z_bounds[z].x1_m, z_bounds[z].y1_m};
            double const area_int = gl_quadrature_integrate(gl8, lower, upper, ^double(simd_double2 const pt) {
                return eval_fem_field(NX, NY, lx, ly, full_mode, pt.x, pt.y);
            });
            plate->mode_to_zone_area[z * PSP_PLATE_MAX_MODES + kept] = area_int;
        }

        kept++;
    }

    plate->num_modes = kept;
    psp_plate_fem_update_damping(plate, plate->si.wood_loss_factor);

    gl_quadrature_destroy(gl5);
    gl_quadrature_destroy(gl8);
    free(full_mode);
    free(eig_vals);
    free(K_mat);
    free(M_mat);
    free(dof_map);
    return (kept > 0);
}

void psp_plate_fem_reset_state(PSPPlateFEM *plate) {
    if (!plate) return;
    memset(plate->u, 0, sizeof(plate->u));
    memset(plate->v, 0, sizeof(plate->v));
    memset(plate->hf_accel_lp, 0, sizeof(plate->hf_accel_lp));
    memset(plate->hf_prev_force, 0, sizeof(plate->hf_prev_force));
}

void psp_plate_fem_update_damping(PSPPlateFEM *plate, double loss_factor) {
    if (!plate || plate->num_modes <= 0) return;
    plate->si.wood_loss_factor = clampd(loss_factor, 0.003, 0.15);

    double neg_sig_dt[PSP_PLATE_MAX_MODES];
    double ang_vec[PSP_PLATE_MAX_MODES];
    double r_vec[PSP_PLATE_MAX_MODES];
    double s_vec[PSP_PLATE_MAX_MODES];
    double c_vec[PSP_PLATE_MAX_MODES];

    int n = (int)plate->num_modes;
    for (int i = 0; i < n; i++) {
        double sig = 0.5 * plate->si.wood_loss_factor * plate->omega[i] + 7.5;
        plate->sigma[i] = sig;
        neg_sig_dt[i] = -sig * plate->dt;
        ang_vec[i] = clampd(plate->omega[i] * plate->dt, 0.0, 2.95);
    }

    vvexp(r_vec, neg_sig_dt, &n);
    vvsincos(s_vec, c_vec, ang_vec, &n);
    vDSP_vmulD(r_vec, 1, c_vec, 1, plate->rot_cos, 1, (vDSP_Length)n);
    vDSP_vmulD(r_vec, 1, s_vec, 1, plate->rot_sin, 1, (vDSP_Length)n);
    if ((n & 1) && n < PSP_PLATE_MAX_MODES) {
        plate->u[n] = 0.0;
        plate->v[n] = 0.0;
        plate->omega[n] = 0.0;
        plate->sigma[n] = 0.0;
        plate->rot_cos[n] = 0.0;
        plate->rot_sin[n] = 0.0;
    }
}

static inline __attribute__((always_inline))
void step_frames(PSPPlateFEM *plate, const double *pin_forces_block,
                 double *out_zone_vol_accel_block, int32_t frame_count,
                 double *f_modal_block, double *modal_accel_block) {
    const int32_t M = plate->num_modes;
    const int32_t PINS = (plate->num_pins > 0) ? plate->num_pins : 1;
    const int32_t ZONES = (plate->num_zones > 0) ? plate->num_zones : 1;
    const int32_t M2 = (M + 1) >> 1;
    const double dt = plate->dt;

    double max_force = 0.0;
    vDSP_maxmgvD(pin_forces_block, 1, &max_force, (vDSP_Length)(frame_count * PINS));
    if (max_force > 0.0) {
        if (frame_count == 1) {
            cblas_dgemv(CblasRowMajor, CblasTrans, PINS, M, 1, plate->pin_to_mode,
                        PSP_PLATE_MAX_MODES, pin_forces_block, 1, 0, f_modal_block, 1);
        } else {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (__LAPACK_int)frame_count,
                        (__LAPACK_int)M,
                        (__LAPACK_int)PINS,
                        1.0,
                        pin_forces_block,    (__LAPACK_int)PINS,
                        plate->pin_to_mode,  (__LAPACK_int)PSP_PLATE_MAX_MODES,
                        0.0,
                        f_modal_block,       (__LAPACK_int)PSP_PLATE_MAX_MODES);
        }
        if ((M & 1) && M < PSP_PLATE_MAX_MODES) {
            for (int32_t t = 0; t < frame_count; t++) {
                f_modal_block[t * PSP_PLATE_MAX_MODES + M] = 0.0;
            }
        }
    } else {
        memset(f_modal_block, 0, (size_t)frame_count * PSP_PLATE_MAX_MODES * sizeof(double));
    }

#if defined(__OPTIMIZE__)
    simd_double2 *u2 = (simd_double2 *)plate->u;
    simd_double2 *v2 = (simd_double2 *)plate->v;
    const simd_double2 *rc2 = (const simd_double2 *)plate->rot_cos;
    const simd_double2 *rs2 = (const simd_double2 *)plate->rot_sin;
    const simd_double2 *om2 = (const simd_double2 *)plate->omega;
    const simd_double2 *sg2 = (const simd_double2 *)plate->sigma;

    for (int32_t t = 0; t < frame_count; t++) {
        const simd_double2 *fn2 = (const simd_double2 *)&f_modal_block[t * PSP_PLATE_MAX_MODES];
        simd_double2 *acc2 = (simd_double2 *)&modal_accel_block[t * PSP_PLATE_MAX_MODES];
        for (int32_t m = 0; m < M2; m++) {
            simd_double2 um = u2[m];
            simd_double2 vm = v2[m] + fn2[m] * dt;
            simd_double2 c  = rc2[m];
            simd_double2 sn = rs2[m];
            simd_double2 un = c * um + sn * vm;
            simd_double2 vn = c * vm - sn * um;
            u2[m] = un;
            v2[m] = vn;
            acc2[m] = -om2[m] * un - 2.0 * sg2[m] * vn;
        }
    }
#else
    (void)M2;
    const vDSP_Length M_v = (vDSP_Length)M;
    double tmp_rs_u[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double tmp_term2[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    const double neg_one = -1.0;
    const double neg_two = -2.0;

    for (int32_t t = 0; t < frame_count; t++) {
        const double *fn_row = &f_modal_block[t * PSP_PLATE_MAX_MODES];
        double *acc_row = &modal_accel_block[t * PSP_PLATE_MAX_MODES];
        if (max_force > 0.0) {
            vDSP_vsmaD(fn_row, 1, &dt, plate->v, 1, plate->v, 1, M_v);
        }
        vDSP_vmulD(plate->rot_sin, 1, plate->u, 1, tmp_rs_u, 1, M_v);
        vDSP_vmulD(plate->rot_cos, 1, plate->u, 1, plate->u, 1, M_v);
        vDSP_vmaD(plate->rot_sin, 1, plate->v, 1, plate->u, 1, plate->u, 1, M_v);
        vDSP_vmsbD(plate->rot_cos, 1, plate->v, 1, tmp_rs_u, 1, plate->v, 1, M_v);

        vDSP_vmulD(plate->omega, 1, plate->u, 1, acc_row, 1, M_v);
        vDSP_vsmulD(acc_row, 1, &neg_one, acc_row, 1, M_v);
        vDSP_vmulD(plate->sigma, 1, plate->v, 1, tmp_term2, 1, M_v);
        vDSP_vsmaD(tmp_term2, 1, &neg_two, acc_row, 1, acc_row, 1, M_v);
    }
#endif

    if (frame_count == 1) {
        for (int z = 0; z < ZONES; ++z)
            vDSP_dotprD(plate->mode_to_zone_area + z * PSP_PLATE_MAX_MODES, 1,
                        modal_accel_block, 1, out_zone_vol_accel_block + z, M);
    } else {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (__LAPACK_int)frame_count,
                    (__LAPACK_int)ZONES,
                    (__LAPACK_int)M,
                    1.0,
                    modal_accel_block,       (__LAPACK_int)PSP_PLATE_MAX_MODES,
                    plate->mode_to_zone_area,(__LAPACK_int)PSP_PLATE_MAX_MODES,
                    0.0,
                    out_zone_vol_accel_block,(__LAPACK_int)ZONES);
    }

    const double lp_coeff = 1.0 - exp(-2.0 * M_PI * 2400.0 * dt);
    const double eff_rad_factor = (1.6e-4 / dt) * 0.015;

    for (int32_t t = 0; t < frame_count; t++) {
        const double *bf = &pin_forces_block[t * PINS];
        double *za = &out_zone_vol_accel_block[t * ZONES];
        double zone_force[PSP_PLATE_MAX_ZONES] = {0.0};

        if (max_force > 0.0) {
            if (ZONES == 1) {
                vDSP_sveD(bf, 1, &zone_force[0], (vDSP_Length)PINS);
            } else {
                for (int32_t z = 0; z < ZONES; ++z)
                    zone_force[z] = cblas_ddot(PINS, plate->hf_pin_weights + z * PSP_PLATE_MAX_PINS, 1, bf, 1);
            }
        }

        for (int32_t z = 0; z < ZONES; z++) {
            double df = zone_force[z] - plate->hf_prev_force[z];
            plate->hf_prev_force[z] = zone_force[z] * 0.92 + plate->hf_prev_force[z] * 0.08;
            plate->hf_accel_lp[z] += lp_coeff * (df * eff_rad_factor - plate->hf_accel_lp[z]);
            za[z] += plate->hf_accel_lp[z];
        }
    }
}

void psp_plate_fem_step_block(PSPPlateFEM *plate, const double *pin_forces_block,
                              double *out_zone_vol_accel_block, int32_t frame_count) {
    if (!plate || !pin_forces_block || !out_zone_vol_accel_block || frame_count <= 0) return;
    double forces[32 * PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double accel[32 * PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    while (frame_count > 0) {
        int n = frame_count > 32 ? 32 : frame_count;
        step_frames(plate, pin_forces_block, out_zone_vol_accel_block, n, forces, accel);
        pin_forces_block += n * plate->num_pins;
        out_zone_vol_accel_block += n * plate->num_zones;
        frame_count -= n;
    }
}

// Feedback instruments need a new plate velocity before the next sample.
// Keep only one frame of scratch here, independent of the block capacity.
void psp_plate_fem_step_sample(PSPPlateFEM *plate, const double *pin_forces_N,
                               double *out_zone_vol_accel_m3_s2) {
    if (!plate || !pin_forces_N || !out_zone_vol_accel_m3_s2) return;
    double forces[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double accel[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    step_frames(plate, pin_forces_N, out_zone_vol_accel_m3_s2, 1, forces, accel);
}

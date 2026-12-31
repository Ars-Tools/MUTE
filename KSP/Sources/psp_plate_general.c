//
//  psp_plate_general.c
//  MUTE — Instrument-Agnostic 2D Arbitrary-Planform Orthotropic C1 Hermite Plate FEM
//         Modal Assembly, Fluid-Loading Damping & 2nd-Order Passive Strang Time-Stepping
//
#include "psp_plate_general_priv.h"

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
    free(p->scratch_modal_f); free(p->scratch_modal_v); free(p->scratch_modal_a);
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
    const double eta = gp_clampd(loss_factor, 0.0, 0.5);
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

    const int32_t NX = (cfg->nx >= 2 && cfg->nx <= PSP_GENERAL_PLATE_MAX_GRID) ? cfg->nx : 16;
    const int32_t NY = (cfg->ny >= 2 && cfg->ny <= PSP_GENERAL_PLATE_MAX_GRID) ? cfg->ny : 14;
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

    static const double GL5_T[5] = {
        0.04691007703066800360, 0.23076534494715845448, 0.50000000000000000000,
        0.76923465505284154552, 0.95308992296933199640
    };
    static const double GL5_W[5] = {
        0.11846344252809454376, 0.23931433524968323402, 0.28444444444444444444,
        0.23931433524968323402, 0.11846344252809454376
    };

    double Qrot[3][3];
    gp_rotated_Q(&cfg->base, cfg->grain_angle_rad, Qrot);
    const double rho_plate = cfg->base.density_kg_m3;
    const double k_arch = cfg->base.crown_arch_stiffness;
    const double k_rim  = cfg->base.rim_rot_stiffness;

    const double smeared_rib_stiff = (num_stiffeners == 0) ? fmax(0.0, cfg->base.rib_stiffness_factor) : 0.0;
    const double smeared_rib_mass  = (num_stiffeners == 0) ? fmax(0.0, cfg->base.rib_mass_ratio) : 0.0;
    if (smeared_rib_stiff > 0.0) {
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
                        Nw[b + 0]  = Hx_g[gx][hx0]     * Hy_g[gy][hy0];
                        Nw[b + 1]  = Hx_g[gx][hx0 + 1] * Hy_g[gy][hy0];
                        Nw[b + 2]  = Hx_g[gx][hx0]     * Hy_g[gy][hy0 + 1];
                        Nw[b + 3]  = Hx_g[gx][hx0 + 1] * Hy_g[gy][hy0 + 1];

                        Bxx[b + 0] = d2Hx_g[gx][hx0]     * Hy_g[gy][hy0];
                        Bxx[b + 1] = d2Hx_g[gx][hx0 + 1] * Hy_g[gy][hy0];
                        Bxx[b + 2] = d2Hx_g[gx][hx0]     * Hy_g[gy][hy0 + 1];
                        Bxx[b + 3] = d2Hx_g[gx][hx0 + 1] * Hy_g[gy][hy0 + 1];

                        Byy[b + 0] = Hx_g[gx][hx0]     * d2Hy_g[gy][hy0];
                        Byy[b + 1] = Hx_g[gx][hx0 + 1] * d2Hy_g[gy][hy0];
                        Byy[b + 2] = Hx_g[gx][hx0]     * d2Hy_g[gy][hy0 + 1];
                        Byy[b + 3] = Hx_g[gx][hx0 + 1] * d2Hy_g[gy][hy0 + 1];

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
    if (lam && modes && res) {
        solved = psp_general_plate_solve_eigs(
            n_free, col_starts, row_indices, k_vals, m_vals,
            want_modes, lam_max, 0.0, 1.0e-9, 1.0e-5,
            lam, modes, res, &eigs_status
        );
        if (solved == 0 && eigs_status == PSP_EIGS_OK && isfinite(lam_max)) {
            solved = psp_general_plate_solve_eigs(
                n_free, col_starts, row_indices, k_vals, m_vals,
                1, INFINITY, 0.0, 1.0e-9, 1.0e-5,
                lam, modes, res, &eigs_status
            );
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
    p->scratch_modal_v   = (double *)calloc((size_t)M, sizeof(double));
    p->scratch_modal_a   = (double *)calloc(32 * (size_t)M, sizeof(double));
    if (p->vis_nx > 0 && p->vis_ny > 0) {
        p->vis_phi = (float *)calloc((size_t)p->vis_nx * (size_t)p->vis_ny * (size_t)M, sizeof(float));
    }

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

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                ZONES, M, n_free,
                1.0, zone_nodal, n_free,
                X_valid, n_free,
                0.0, p->mode_to_zone_area, M);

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

    psp_general_plate_update_damping_air(p, cfg->base.wood_loss_factor,
                                         cfg->air_density_kg_m3,
                                         cfg->speed_of_sound_m_s);

    if (p->vis_phi && p->vis_nx > 0 && p->vis_ny > 0) {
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

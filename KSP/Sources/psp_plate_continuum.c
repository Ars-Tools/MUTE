//
//  psp_plate_continuum.c
//  MUTE — Passive 2-Port Foster Above-Band Continuum Completion (2nd-Order Strang Splitting)
//
#include "psp_plate_general_priv.h"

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
    if (!c->pin_zone || !c->omega || !c->sigma || !c->rot_cos || !c->rot_sin ||
        !c->b0 || !c->bslp || !c->zone_area || !c->gram_b0_sq || !c->gram_bslp_sq ||
        !c->c_res_port0 || !c->c_res_slope || !c->u0 || !c->v0 || !c->u1 || !c->v1) {
        psp_plate_continuum_destroy(c);
        return NULL;
    }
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

            double G0 = G_plate;
            if (has_flex) {
                const double kB = kB_unit * sqrt_om;
                const double end_s = 2.0 / (1.0 + 3.0 * exp(-2.0 * kB * d_end));
                const double Zb = end_s * Zb_unit * sqrt_om;
                const double Zr = Z_plate + Zb;
                G0 = Zr / (Zr * Zr + Zb * Zb);
            }
            const double b0 = sqrt((2.0 / M_PI) * G0 * dw);

            const double G_rot = (om * sum_inv_D) / 16.0;
            double G1 = G_rot;
            if (has_tors) {
                const double Z_rot = 1.0 / fmax(1.0e-9, G_rot);
                const double kT = om / cT;
                const double end_s = 2.0 / (1.0 + exp(-2.0 * kT * d_end));
                G1 = 1.0 / (Z_rot + end_s * Zt_unit);
            }
            const double b1 = sqrt((2.0 / M_PI) * G1 * dw);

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
    const double half_dt = 0.5 * c->dt;
    const double inv_dt = 1.0 / c->dt;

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

            /* Port 0 (transverse): 2nd-order symmetric passive Strang splitting */
            const double vp0 = c->v0[base + l];
            const double kick0 = (b0 * f0) * half_dt;
            const double vh0 = vp0 + kick0;
            const double wu0 = om * c->u0[base + l];
            const double nwu0 = fma(rc, wu0, rs * vh0);
            const double vm0  = fma(-rs, wu0, rc * vh0);
            const double nv0  = vm0 + kick0;
            c->u0[base + l] = nwu0 / om;
            c->v0[base + l] = nv0;
            v0_sum = fma(b0, 0.25 * ((vp0 + vh0) + (vm0 + nv0)), v0_sum);
            a_zone = fma(c->zone_area[base + l], (nv0 - vp0) * inv_dt, a_zone);

            /* Port 1 (slope): 2nd-order symmetric passive Strang splitting */
            const double vp1 = c->v1[base + l];
            const double kick1 = (b1 * f1) * half_dt;
            const double vh1 = vp1 + kick1;
            const double wu1 = om * c->u1[base + l];
            const double nwu1 = fma(rc, wu1, rs * vh1);
            const double vm1  = fma(-rs, wu1, rc * vh1);
            const double nv1  = vm1 + kick1;
            c->u1[base + l] = nwu1 / om;
            c->v1[base + l] = nv1;
            v1_sum = fma(b1, 0.25 * ((vp1 + vh1) + (vm1 + nv1)), v1_sum);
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
    const double half_dt = 0.5 * c->dt;
    const double inv_dt = 1.0 / c->dt;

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
                const double kick0 = (c->b0[base + l] * f0) * half_dt;
                const double vh0 = vp0 + kick0;
                const double wu0 = om * c->u0[base + l];
                const double nwu0 = fma(rc, wu0, rs * vh0);
                const double vm0  = fma(-rs, wu0, rc * vh0);
                const double nv0  = vm0 + kick0;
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
    const double half_dt = 0.5 * p->dt;
    const double inv_dt = 1.0 / p->dt;

    int32_t done = 0;
    while (done < frames) {
        const int32_t chunk = (frames - done > 32) ? 32 : (frames - done);
        const double *f_in = pin_forces + (size_t)done * (size_t)P;
        double *z_out = zone_vol_accel + (size_t)done * (size_t)Z;

        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    chunk, M, P, 1.0, f_in, P, p->phi_to_mode, M, 0.0, p->scratch_modal_f, M);

        for (int32_t t = 0; t < chunk; ++t) {
            const double *mf = p->scratch_modal_f + (size_t)t * (size_t)M;
            double *ma = p->scratch_modal_a + (size_t)t * (size_t)M;
            for (int32_t m = 0; m < M; ++m) {
                const double om = p->omega[m];
                const double rc = p->rot_cos[m], rs = p->rot_sin[m];
                const double v0 = p->v[m];
                const double kick = half_dt * mf[m];
                const double vp = v0 + kick;
                const double w_u = om * p->u[m];
                const double next_w_u = fma(rc, w_u, rs * vp);
                const double vm       = fma(-rs, w_u, rc * vp);
                const double next_v   = vm + kick;
                p->u[m] = next_w_u / om;
                p->v[m] = next_v;
                ma[m] = (next_v - v0) * inv_dt;
            }
        }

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
    const double half_dt = 0.5 * p->dt;
    const double inv_dt = 1.0 / p->dt;
    double *mf = p->scratch_modal_f;
    double *mv = p->scratch_modal_v;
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
        const double v0 = p->v[m];
        const double kick = half_dt * mf[m];
        const double vp = v0 + kick;
        const double w_u = om * p->u[m];
        const double next_w_u = fma(rc, w_u, rs * vp);
        const double vm       = fma(-rs, w_u, rc * vp);
        const double next_v   = vm + kick;
        p->u[m] = next_w_u / om;
        p->v[m] = next_v;
        mv[m] = 0.25 * ((v0 + vp) + (vm + next_v));
        ma[m] = (next_v - v0) * inv_dt;
    }

    if (out_port_vel) {
        for (int32_t k = 0; k < P; ++k) {
            out_port_vel[2 * k + 0] = cblas_ddot(M, p->phi_to_mode + (size_t)k * M, 1, mv, 1);
            out_port_vel[2 * k + 1] = cblas_ddot(M, p->slope_to_mode + (size_t)k * M, 1, mv, 1);
        }
    }
    if (out_zone_vol_accel) {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, Z, M, 1.0, p->mode_to_zone_area, M, ma, 1, 0.0, out_zone_vol_accel, 1);
    }
}

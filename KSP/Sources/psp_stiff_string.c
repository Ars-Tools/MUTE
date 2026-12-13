//
//  psp_stiff_string.c
//  MUTE — Generic 1D Dispersive Stiff String & Hunt-Crossley Viscoelastic Contact Exciter (Accelerate vForce/vDSP)
//
#include "psp_stiff_string.h"
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double clampd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

double psp_stiff_string_inharmonicity_B(const PSPStringParamsSI *p) {
    if (!p) return 0.0;
    double const L = clampd(p->length_m, 0.03, 3.5);
    double const d = clampd(p->core_diameter_m, 1.0e-4, 0.01);
    double const T = clampd(p->tension_N, 10.0, 5000.0);
    double const I_core = (M_PI * d * d * d * d) / 64.0;
    return (M_PI * M_PI * p->youngs_modulus_Pa * I_core) / (T * L * L);
}

double psp_stiff_string_fundamental_hz(const PSPStringParamsSI *p) {
    if (!p) return 0.0;
    double const L = clampd(p->length_m, 0.03, 3.5);
    double const mu = clampd(p->linear_density_kg_m, 1.0e-4, 0.5);
    double const T = clampd(p->tension_N, 10.0, 5000.0);
    double const f0_ideal = sqrt(T / mu) / (2.0 * L);
    double const B = psp_stiff_string_inharmonicity_B(p);
    return f0_ideal * sqrt(1.0 + B);
}

double psp_stiff_string_tension_for_hz(const PSPStringParamsSI *p, double target_f0_hz) {
    if (!p) return 100.0;
    double const f_t = clampd(target_f0_hz, 15.0, 8000.0);
    double const L = clampd(p->length_m, 0.03, 3.5);
    double const mu = clampd(p->linear_density_kg_m, 1.0e-4, 0.5);
    double const d = clampd(p->core_diameter_m, 1.0e-4, 0.01);
    double const I_core = (M_PI * d * d * d * d) / 64.0;
    return 4.0 * mu * L * L * f_t * f_t - (M_PI * M_PI * p->youngs_modulus_Pa * I_core) / (L * L);
}

int32_t psp_stiff_string_recommended_modes(const PSPStringParamsSI *p, double fs_out) {
    if (!p || fs_out <= 0.0) return 8;
    double const f_est = sqrt(fmax(10.0, p->tension_N) / fmax(1.0e-5, p->linear_density_kg_m))
                       / (2.0 * fmax(0.03, p->length_m));
    int32_t m = (int32_t)floor((0.47 * fs_out) / fmax(15.0, f_est));
    if (m > PSP_MAX_MODES_PER_STRING) m = PSP_MAX_MODES_PER_STRING;
    if (m < 4) m = 4;
    return m;
}

void psp_hammer_derive_felt_contact_law(const PSPHammerParamsSI *h,
                                        double density_offset_kg_m3,
                                        double *out_K,
                                        double *out_p) {
    if (!h || !out_K || !out_p) return;
    double const rho = clampd(h->felt_density_kg_m3 + density_offset_kg_m3, 180.0, 1500.0);
    double const norm = (rho - 270.0) / 180.0;
    double const p = clampd(2.20 + 0.52 * norm, 2.05, 3.30);

    double const width_scale = h->contact_width_m / 0.005;
    double const thick_scale = 0.009 / clampd(h->felt_thickness_m, 0.001, 0.020);
    double const K = 2.1e8 * pow(rho / 275.0, 4.9) * width_scale * pow(thick_scale, 0.65);

    *out_K = K;
    *out_p = p;
}

void psp_stiff_string_update_modes_vforce(PSPModalString *s,
                                          double dt,
                                          double fs_out,
                                          double damper_R_Ns_m,
                                          double damper_pos_ratio,
                                          double bridge_characteristic_Z,
                                          bool refresh_geometry) {
    if (!s) return;
    const PSPStringParamsSI *p = &s->cur_si;
    const int32_t M = s->num_modes;
    if (M <= 0) return;

    const double L = clampd(p->length_m, 0.03, 3.5);
    const double d = clampd(p->core_diameter_m, 1.0e-4, 0.01);
    const double mu = clampd(p->linear_density_kg_m, 1.0e-4, 0.5);
    const double T = clampd(p->tension_N, 10.0, 5000.0);
    const double E = p->youngs_modulus_Pa;

    const double I_core = (M_PI * d * d * d * d) / 64.0;
    const double EI = E * I_core;
    const double B = (M_PI * M_PI * EI) / (T * L * L);

    const double c = sqrt(T / mu);
    const double f0_ideal = c / (2.0 * L);
    const double M_modal = 0.5 * mu * L;
    s->inv_sqrt_M = 1.0 / sqrt(M_modal);

    const double Z0 = sqrt(T * mu);
    const double Z_brg = (bridge_characteristic_Z > 10.0) ? bridge_characteristic_Z : 1100.0;
    const double base_bridge_sigma = (2.0 * f0_ideal) * (Z0 / Z_brg);
    const double damper_scale = damper_R_Ns_m / (2.0 * M_modal);
    const double dmp_ratio = (damper_pos_ratio > 0.005 && damper_pos_ratio < 0.5) ? damper_pos_ratio : 0.092;

    const double f_nyquist = 0.47 * fs_out;
    const double f_fade_start = 0.41 * fs_out;

    double stiff_arg[PSP_MAX_MODES_PER_STRING];
    double stiff_sqrt[PSP_MAX_MODES_PER_STRING];
    double neg_sigma_dt[PSP_MAX_MODES_PER_STRING];
    double decay_r[PSP_MAX_MODES_PER_STRING];
    double angle_vec[PSP_MAX_MODES_PER_STRING];
    double sin_vec[PSP_MAX_MODES_PER_STRING];
    double cos_vec[PSP_MAX_MODES_PER_STRING];

    for (int32_t i = 0; i < M; i++) {
        double m_d = (double)(i + 1);
        stiff_arg[i] = 1.0 + B * m_d * m_d;
        if (refresh_geometry) {
            double sd = sin(m_d * M_PI * dmp_ratio);
            s->damper_sin2[i] = sd * sd;
        }
    }

    int n_modes = (int)M;
    vvsqrt(stiff_sqrt, stiff_arg, &n_modes);

    for (int32_t i = 0; i < M; i++) {
        double m_d = (double)(i + 1);
        double f_m = m_d * f0_ideal * stiff_sqrt[i];
        double omega_m = 2.0 * M_PI * f_m;
        s->omega[i] = omega_m;
        s->inv_sqrt_K[i] = s->inv_sqrt_M / omega_m;

        double sigma_int = p->loss_b1_inv_s + p->loss_b3_s * omega_m * omega_m;
        double sigma_dmp = damper_scale * s->damper_sin2[i];
        double sigma_brg = base_bridge_sigma * (1.0 + 0.16 * m_d + 0.008 * m_d * m_d);
        double sigma_tot = sigma_int + sigma_dmp + sigma_brg;

        double ang = omega_m * dt;
        if (ang > 2.95) {
            ang = 2.95;
            sigma_tot += 800.0;
        }
        angle_vec[i] = ang;
        neg_sigma_dt[i] = -sigma_tot * dt;

        double nyq_w = 1.0;
        if (f_m >= f_nyquist) {
            nyq_w = 0.0;
        } else if (f_m > f_fade_start) {
            double t = (f_m - f_fade_start) / (f_nyquist - f_fade_start);
            nyq_w = 0.5 * (1.0 + cos(M_PI * t));
        }

        double sign = ((i + 1) & 1) ? 1.0 : -1.0;
        s->bridge_force_coeff[i] = sign * ((m_d * M_PI * T / L) * s->inv_sqrt_K[i]) * nyq_w;
        s->bridge_vel_cpl[i] = sign * sqrt(2.0 * sigma_brg);
    }

    vvexp(decay_r, neg_sigma_dt, &n_modes);
    vvsincos(sin_vec, cos_vec, angle_vec, &n_modes);

    vDSP_vmulD(decay_r, 1, cos_vec, 1, s->rot_cos, 1, (vDSP_Length)M);
    vDSP_vmulD(decay_r, 1, sin_vec, 1, s->rot_sin, 1, (vDSP_Length)M);

    double quarter = 0.25;
    double neg_sig_sub[PSP_MAX_MODES_PER_STRING];
    double ang_sub[PSP_MAX_MODES_PER_STRING];
    double r_sub[PSP_MAX_MODES_PER_STRING];
    vDSP_vsmulD(neg_sigma_dt, 1, &quarter, neg_sig_sub, 1, (vDSP_Length)M);
    vDSP_vsmulD(angle_vec, 1, &quarter, ang_sub, 1, (vDSP_Length)M);
    vvexp(r_sub, neg_sig_sub, &n_modes);
    vvsincos(sin_vec, cos_vec, ang_sub, &n_modes);
    vDSP_vmulD(r_sub, 1, cos_vec, 1, s->rot_cos_sub, 1, (vDSP_Length)M);
    vDSP_vmulD(r_sub, 1, sin_vec, 1, s->rot_sin_sub, 1, (vDSP_Length)M);

    if ((M & 1) && M < PSP_MAX_MODES_PER_STRING) {
        s->u[M] = 0.0;
        s->v[M] = 0.0;
        s->inv_sqrt_K[M] = 0.0;
        s->rot_cos[M] = 0.0;
        s->rot_sin[M] = 0.0;
        s->rot_cos_sub[M] = 0.0;
        s->rot_sin_sub[M] = 0.0;
        s->hammer_weight[M] = 0.0;
        s->bridge_force_coeff[M] = 0.0;
        s->bridge_vel_cpl[M] = 0.0;
    }
}

void psp_stiff_string_update_strike_weights(PSPModalString *s,
                                            double strike_ratio,
                                            double contact_width_m) {
    if (!s || s->num_modes <= 0) return;
    double const L = fmax(0.03, s->cur_si.length_m);
    double const alpha = clampd(strike_ratio, 0.01, 0.49);
    double const w_h = fmax(1.0e-4, contact_width_m);

    for (int32_t i = 0; i < s->num_modes; i++) {
        double m_d = (double)(i + 1);
        double sin_x0 = sin(m_d * M_PI * alpha);
        double theta = (m_d * M_PI * w_h) / (2.0 * L);
        double win = 0.0;
        if (fabs(theta - M_PI) < 1.0e-5) {
            win = 0.5;
        } else if (theta < 2.5 * M_PI) {
            win = _simd_sinc(theta) / (1.0 - (theta / M_PI) * (theta / M_PI));
        }
        s->hammer_weight[i] = sin_x0 * win;
    }
    if ((s->num_modes & 1) && s->num_modes < PSP_MAX_MODES_PER_STRING) {
        s->hammer_weight[s->num_modes] = 0.0;
    }
}

double psp_stiff_string_displacement_at_strike(const PSPModalString *s) {
    if (!s || s->num_modes <= 0) return 0.0;
    double q_vec[PSP_MAX_MODES_PER_STRING];
    vDSP_vmulD(s->u, 1, s->inv_sqrt_K, 1, q_vec, 1, (vDSP_Length)s->num_modes);
    double y_x0 = 0.0;
    vDSP_dotprD(s->hammer_weight, 1, q_vec, 1, &y_x0, (vDSP_Length)s->num_modes);
    return y_x0;
}

static inline __attribute__((always_inline))
double step_contact(PSPModalString *strings,
                    int32_t num_strings,
                    const double * _Nullable string_hit_scales,
                    double *io_hammer_pos_m,
                    double *io_hammer_vel_m_s,
                    bool *io_hammer_active,
                    double hammer_mass_kg,
                    double K_per_string,
                    double hammer_p,
                    double hysteresis_s_m,
                    double dt, bool endpoint) {
    if (!strings || num_strings <= 0) return 0.0;
    int32_t const S = (num_strings > PSP_MAX_COUPLED_STRINGS) ? PSP_MAX_COUPLED_STRINGS : num_strings;
    double const dt_sub = 0.25 * dt;
    double const inv_mass = 1.0 / fmax(1.0e-5, hammer_mass_kg);
    double f_pin_acc = 0.0;

    // Each wire sees the same hammer at the start of a substep. Project
    // once before contact, then project the next state as we rotate it.
    double y[PSP_MAX_COUPLED_STRINGS], vy[PSP_MAX_COUPLED_STRINGS];
    for (int32_t s = 0; s < S; ++s) {
        const PSPModalString *ms = &strings[s];
        simd_double2 disp = 0, speed = 0;
        const simd_double2 *u = (const simd_double2 *)ms->u;
        const simd_double2 *v = (const simd_double2 *)ms->v;
        const simd_double2 *hw = (const simd_double2 *)ms->hammer_weight;
        const simd_double2 *ik = (const simd_double2 *)ms->inv_sqrt_K;
        for (int m = 0; m < (ms->num_modes + 1) / 2; ++m) {
            disp += hw[m] * (u[m] * ik[m]);
            speed += hw[m] * v[m];
        }
        y[s] = simd_reduce_add(disp);
        vy[s] = simd_reduce_add(speed) * ms->inv_sqrt_M;
    }
    for (int sub = 0; sub < 4; ++sub) {
        double total = 0;
        for (int32_t s = 0; s < S; ++s) {
            PSPModalString *ms = &strings[s];
            const double scale = string_hit_scales ? string_hit_scales[s] : 1;
            double force = 0;
            double delta = *io_hammer_pos_m - y[s];
            if (*io_hammer_active && scale > 0 && delta > 0) {
                double hyst = clampd(1 + hysteresis_s_m * (*io_hammer_vel_m_s - vy[s]), 0.0, 2.8);
                double power = endpoint && hammer_p == 2.5 ? delta * delta * sqrt(delta) : pow(delta, hammer_p);
                force = scale * K_per_string * power * hyst;
                if (force > 1200.0) force = 1200.0;
                total += force;
            }
            const double impulse = force * ms->inv_sqrt_M * dt_sub;
            simd_double2 *u = (simd_double2 *)ms->u, *v = (simd_double2 *)ms->v;
            const simd_double2 *rc = (const simd_double2 *)ms->rot_cos_sub;
            const simd_double2 *rs = (const simd_double2 *)ms->rot_sin_sub;
            const simd_double2 *hw = (const simd_double2 *)ms->hammer_weight;
            const simd_double2 *ik = (const simd_double2 *)ms->inv_sqrt_K;
            const simd_double2 *bf = (const simd_double2 *)ms->bridge_force_coeff;
            simd_double2 disp = 0, speed = 0, pin = 0;
            #pragma clang loop unroll_count(4)
            for (int m = 0; m < (ms->num_modes + 1) / 2; ++m) {
                simd_double2 x = u[m], w = v[m] + impulse * hw[m];
                simd_double2 un = rc[m] * x + rs[m] * w;
                simd_double2 vn = rc[m] * w - rs[m] * x;
                u[m] = un;
                v[m] = vn;
                if (sub != 3) {
                    disp += hw[m] * (un * ik[m]);
                    speed += hw[m] * vn;
                }
                if (!endpoint || sub == 3) pin += bf[m] * un;
            }
            y[s] = simd_reduce_add(disp);
            vy[s] = simd_reduce_add(speed) * ms->inv_sqrt_M;
            f_pin_acc += simd_reduce_add(pin);
        }
        if (*io_hammer_active) {
            *io_hammer_vel_m_s -= total * inv_mass * dt_sub;
            *io_hammer_pos_m += *io_hammer_vel_m_s * dt_sub;
            if (*io_hammer_pos_m < -0.0025 && *io_hammer_vel_m_s <= 0) {
                *io_hammer_active = false;
                *io_hammer_vel_m_s = 0;
            }
        }
    }
    return endpoint ? f_pin_acc : 0.25 * f_pin_acc;
}

double psp_stiff_string_step_hammer_sub4(PSPModalString *strings,
                                         int32_t num_strings,
                                         const double * _Nullable string_hit_scales,
                                         double *io_hammer_pos_m,
                                         double *io_hammer_vel_m_s,
                                         bool *io_hammer_active,
                                         double hammer_mass_kg,
                                         double K_per_string,
                                         double hammer_p,
                                         double hysteresis_s_m,
                                         double dt) {
    return step_contact(strings, num_strings, string_hit_scales, io_hammer_pos_m, io_hammer_vel_m_s,
                        io_hammer_active, hammer_mass_kg, K_per_string, hammer_p, hysteresis_s_m, dt, false);
}

double psp_stiff_string_step_hammer_sub4_endpoint(PSPModalString *strings,
                                                  int32_t num_strings,
                                                  const double * _Nullable string_hit_scales,
                                                  double *io_hammer_pos_m,
                                                  double *io_hammer_vel_m_s,
                                                  bool *io_hammer_active,
                                                  double hammer_mass_kg,
                                                  double K_per_string,
                                                  double hammer_p,
                                                  double hysteresis_s_m,
                                                  double dt) {
    return step_contact(strings, num_strings, string_hit_scales, io_hammer_pos_m, io_hammer_vel_m_s,
                        io_hammer_active, hammer_mass_kg, K_per_string, hammer_p, hysteresis_s_m, dt, true);
}

double psp_stiff_string_step_free_coupled(PSPModalString *strings,
                                          int32_t num_strings,
                                          int32_t max_modes_cap,
                                          double cpl_scale,
                                          double dt,
                                          double * _Nullable out_bridge_vel_sig) {
    if (!strings || num_strings <= 0) {
        if (out_bridge_vel_sig) *out_bridge_vel_sig = 0.0;
        return 0.0;
    }
    int32_t const S = (num_strings > PSP_MAX_COUPLED_STRINGS) ? PSP_MAX_COUPLED_STRINGS : num_strings;
    int32_t const cap = (max_modes_cap > 0) ? max_modes_cap : PSP_MAX_MODES_PER_STRING;

    double unison_bridge_sig = 0.0;
    if (cpl_scale != 0.0 || out_bridge_vel_sig != NULL) {
        for (int32_t s = 0; s < S; s++) {
            const PSPModalString *ms = &strings[s];
            const int32_t M_eff = (ms->num_modes > cap) ? cap : ms->num_modes;
            const int32_t M2 = (M_eff + 1) >> 1;
            const simd_double2 *v2  = (const simd_double2 *)ms->v;
            const simd_double2 *bc2 = (const simd_double2 *)ms->bridge_vel_cpl;
            simd_double2 acc = 0.0;
            for (int32_t m = 0; m < M2; m++) {
                acc += bc2[m] * v2[m];
            }
            unison_bridge_sig += acc.x + acc.y;
        }
    }
    if (out_bridge_vel_sig) {
        *out_bridge_vel_sig = unison_bridge_sig;
    }

    const double cpl_term = -cpl_scale * unison_bridge_sig * dt;
    double F_pin_N = 0.0;

#if defined(__OPTIMIZE__)
    simd_double2 f_pin_vec = 0.0;
    for (int32_t s = 0; s < S; s++) {
        PSPModalString *ms = &strings[s];
        const int32_t M_eff = (ms->num_modes > cap) ? cap : ms->num_modes;
        const int32_t M2 = (M_eff + 1) >> 1;

        simd_double2 *u2 = (simd_double2 *)ms->u;
        simd_double2 *v2 = (simd_double2 *)ms->v;
        const simd_double2 *rc2 = (const simd_double2 *)ms->rot_cos;
        const simd_double2 *rs2 = (const simd_double2 *)ms->rot_sin;
        const simd_double2 *bc2 = (const simd_double2 *)ms->bridge_vel_cpl;
        const simd_double2 *bf2 = (const simd_double2 *)ms->bridge_force_coeff;

        for (int32_t m = 0; m < M2; m++) {
            simd_double2 um = u2[m];
            simd_double2 vm = v2[m] + cpl_term * bc2[m];
            simd_double2 c  = rc2[m];
            simd_double2 sn = rs2[m];
            simd_double2 un = c * um + sn * vm;
            simd_double2 vn = c * vm - sn * um;
            u2[m] = un;
            v2[m] = vn;
            f_pin_vec += bf2[m] * un;
        }
    }
    F_pin_N = f_pin_vec.x + f_pin_vec.y;
#else
    double tmp_rs_u[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    for (int32_t s = 0; s < S; s++) {
        PSPModalString *ms = &strings[s];
        const vDSP_Length M = (vDSP_Length)((ms->num_modes > cap) ? cap : ms->num_modes);
        if (cpl_term != 0.0) {
            vDSP_vsmaD(ms->bridge_vel_cpl, 1, &cpl_term, ms->v, 1, ms->v, 1, M);
        }
        vDSP_vmulD(ms->rot_sin, 1, ms->u, 1, tmp_rs_u, 1, M);
        vDSP_vmulD(ms->rot_cos, 1, ms->u, 1, ms->u, 1, M);
        vDSP_vmaD(ms->rot_sin, 1, ms->v, 1, ms->u, 1, ms->u, 1, M);
        vDSP_vmsbD(ms->rot_cos, 1, ms->v, 1, tmp_rs_u, 1, ms->v, 1, M);

        double f_s = 0.0;
        vDSP_dotprD(ms->bridge_force_coeff, 1, ms->u, 1, &f_s, M);
        F_pin_N += f_s;
    }
#endif
    return F_pin_N;
}

double psp_stiff_string_total_energy_J(const PSPModalString *strings,
                                       int32_t num_strings,
                                       int32_t max_modes_cap) {
    if (!strings || num_strings <= 0) return 0.0;
    int32_t const S = (num_strings > PSP_MAX_COUPLED_STRINGS) ? PSP_MAX_COUPLED_STRINGS : num_strings;
    int32_t const cap = (max_modes_cap > 0) ? max_modes_cap : PSP_MAX_MODES_PER_STRING;
    double e_sum_sq = 0.0;
    for (int32_t s = 0; s < S; s++) {
        const PSPModalString *ms = &strings[s];
        const int32_t M_eff = (ms->num_modes > cap) ? cap : ms->num_modes;
        const int32_t M2 = (M_eff + 1) >> 1;
        const simd_double2 *u2 = (const simd_double2 *)ms->u;
        const simd_double2 *v2 = (const simd_double2 *)ms->v;
        simd_double2 e2 = 0.0;
        for (int32_t m = 0; m < M2; m++) {
            e2 += u2[m] * u2[m] + v2[m] * v2[m];
        }
        e_sum_sq += e2.x + e2.y;
    }
    return 0.5 * e_sum_sq;
}

void psp_stiff_string_inject_bridge_impulse(PSPModalString *s,
                                            int32_t max_modes_cap,
                                            double impulse_scale) {
    if (!s || impulse_scale == 0.0) return;
    int32_t const cap = (max_modes_cap > 0 && max_modes_cap < s->num_modes) ? max_modes_cap : s->num_modes;
    int32_t const lim2 = cap >> 1;
    simd_double2 *v2 = (simd_double2 *)s->v;
    const simd_double2 *bc2 = (const simd_double2 *)s->bridge_vel_cpl;
    for (int32_t m = 0; m < lim2; m++) {
        v2[m] += impulse_scale * bc2[m];
    }
}

void psp_stiff_string_sample_wave(const PSPModalString *s,
                                  float *out_displacement_m,
                                  int32_t num_points) {
    if (!out_displacement_m || num_points <= 0) return;
    memset(out_displacement_m, 0, (size_t)num_points * sizeof(float));
    if (!s || s->num_modes <= 0) return;

    const int32_t M = s->num_modes;
    double q[PSP_MAX_MODES_PER_STRING];
    vDSP_vmulD(s->u, 1, s->inv_sqrt_K, 1, q, 1, (vDSP_Length)M);

    for (int32_t p = 0; p < num_points; p++) {
        double x_norm = (num_points > 1) ? ((double)p / (double)(num_points - 1)) : 0.5;
        double y = 0.0;
        for (int32_t m = 0; m < M; m++) {
            y += q[m] * sin((double)(m + 1) * M_PI * x_norm);
        }
        out_displacement_m[p] = (float)y;
    }
}

int32_t psp_stiff_string_get_modal_displacements(const PSPModalString *s,
                                                 float *out_q_m,
                                                 int32_t max_modes) {
    if (!s || !out_q_m || max_modes <= 0) return 0;
    int32_t count = (s->num_modes < max_modes) ? s->num_modes : max_modes;
    for (int32_t m = 0; m < count; m++) {
        out_q_m[m] = (float)(s->u[m] * s->inv_sqrt_K[m]);
    }
    return count;
}

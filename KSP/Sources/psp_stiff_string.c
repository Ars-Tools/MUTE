//
//  psp_stiff_string.c
//  MUTE — Generic 1D Dispersive Stiff String & Hunt-Crossley Viscoelastic Contact Exciter (Accelerate vForce/vDSP)
//
#include "psp_stiff_string_contact.h"
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double clampd(double x, double lo, double hi) {
    return simd_clamp(x, lo, hi);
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
    // Count partials of the stiff string, f_m = m f0 sqrt(1 + B m^2), below the 0.47 fs
    // ceiling of psp_stiff_string_update_modes_vforce. Use its clamps so both agree.
    // Counting with the ideal harmonic series kept up to 45 % of a treble wire's modes
    // above the ceiling, where they ran at a clamped angle with no bridge port.
    double const L = clampd(p->length_m, 0.03, 3.5);
    double const mu = clampd(p->linear_density_kg_m, 1.0e-4, 0.5);
    double const T = clampd(p->tension_N, 10.0, 5000.0);
    double const f0 = fmax(15.0, sqrt(T / mu) / (2.0 * L));
    double const B = fmax(0.0, psp_stiff_string_inharmonicity_B(p));
    double const X = (0.47 * fs_out) / f0;
    // Positive root of B m^4 + m^2 = X^2, written to avoid cancellation as B -> 0.
    double const m2 = 2.0 * X * X / (1.0 + sqrt(1.0 + 4.0 * B * X * X));
    int32_t m = (int32_t)floor(sqrt(m2));
    if (m > PSP_MAX_MODES_PER_STRING) m = PSP_MAX_MODES_PER_STRING;
    while (m > 4 && (double)m * f0 * sqrt(1.0 + B * (double)m * (double)m) >= 0.47 * fs_out) --m;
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
    double inv_r_vec[PSP_MAX_MODES_PER_STRING];
    double sqrt_om_vec[PSP_MAX_MODES_PER_STRING];
    double neg_sigma_dt[PSP_MAX_MODES_PER_STRING];
    double decay_r[PSP_MAX_MODES_PER_STRING];
    double angle_vec[PSP_MAX_MODES_PER_STRING];
    double sin_vec[PSP_MAX_MODES_PER_STRING];
    double cos_vec[PSP_MAX_MODES_PER_STRING];

    PSPTransverseLossModel loss_model;
    psp_stiff_string_prepare_transverse_loss(p, &loss_model);

    int n_modes = (int)M;
    for (int32_t i = 0; i < M; i++) {
        double m_d = (double)(i + 1);
        stiff_arg[i] = fma(B, m_d * m_d, 1.0);
    }
    if (refresh_geometry) {
        vDSP_vrampD(&dmp_ratio, &dmp_ratio, s->damper_sin2, 1, (vDSP_Length)M);
        vvsinpi(s->damper_sin2, s->damper_sin2, &n_modes);
        vDSP_vsqD(s->damper_sin2, 1, s->damper_sin2, 1, (vDSP_Length)M);
    }

    vvrsqrt(inv_r_vec, stiff_arg, &n_modes);

    const double om0_ideal = 2.0 * M_PI * f0_ideal;
    const double inv_om0_scale = s->inv_sqrt_M / om0_ideal;
    for (int32_t i = 0; i < M; i++) {
        double m_d = (double)(i + 1);
        double r_m = stiff_arg[i] * inv_r_vec[i];
        double omega_m = om0_ideal * m_d * r_m;
        s->omega[i] = omega_m;
        s->inv_sqrt_K[i] = (inv_om0_scale / m_d) * inv_r_vec[i];
    }

    vvsqrt(sqrt_om_vec, s->omega, &n_modes);

    for (int32_t i = 0; i < M; i++) {
        double m_d = (double)(i + 1);
        double omega_m = s->omega[i];
        double f_m = omega_m * (1.0 / (2.0 * M_PI));

        double sigma_int = psp_stiff_string_eval_transverse_loss(&loss_model, m_d * m_d, omega_m, sqrt_om_vec[i]);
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
            nyq_w = 0.5 * (1.0 + cospi(t));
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
    int const M = (int)s->num_modes;
    double const L = fmax(0.03, s->cur_si.length_m);
    double const alpha = clampd(strike_ratio, 0.01, 0.49);
    double const w_h = fmax(1.0e-4, contact_width_m);
    double const r_step = w_h / (2.0 * L);

    double ang[2 * PSP_MAX_MODES_PER_STRING], sn[2 * PSP_MAX_MODES_PER_STRING];
    vDSP_vrampD(&alpha, &alpha, ang, 1, (vDSP_Length)M);
    vDSP_vrampD(&r_step, &r_step, ang + M, 1, (vDSP_Length)M);
    int const n2 = 2 * M;
    vvsinpi(sn, ang, &n2);

    for (int32_t i = 0; i < M; i++) {
        double const r = ang[M + i];
        double const theta = r * M_PI;
        double win = 0.0;
        if (fabs(r - 1.0) < 1.0e-5 * (1.0 / M_PI)) {
            win = 0.5;
        } else if (r < 16.0) {  /* same Hann-window truncation as the residual sum */
            double const sinc_th = (theta > 1.0e-8) ? (sn[M + i] / theta) : 1.0;
            win = sinc_th / fma(-r, r, 1.0);
        }
        s->hammer_weight[i] = sn[i] * win;
    }
    if ((M & 1) && M < PSP_MAX_MODES_PER_STRING) {
        s->hammer_weight[M] = 0.0;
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
    return psp_stiff_string_contact_inline(strings, num_strings, string_hit_scales, io_hammer_pos_m, io_hammer_vel_m_s,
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
    return psp_stiff_string_contact_inline(strings, num_strings, string_hit_scales, io_hammer_pos_m, io_hammer_vel_m_s,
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
            unison_bridge_sig += simd_reduce_add(acc);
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
    F_pin_N = simd_reduce_add(f_pin_vec);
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
        e_sum_sq += simd_reduce_add(e2);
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
    vDSP_vclr(out_displacement_m, 1, (vDSP_Length)num_points);
    if (!s || s->num_modes <= 0) return;

    const int M = (int)s->num_modes;
    double q[PSP_MAX_MODES_PER_STRING];
    double basis[PSP_MAX_MODES_PER_STRING];
    vDSP_vmulD(s->u, 1, s->inv_sqrt_K, 1, q, 1, (vDSP_Length)M);

    const double inv_span = (num_points > 1) ? (1.0 / (double)(num_points - 1)) : 0.0;
    for (int32_t p = 0; p < num_points; p++) {
        const double x_norm = (num_points > 1) ? ((double)p * inv_span) : 0.5;
        vDSP_vrampD(&x_norm, &x_norm, basis, 1, (vDSP_Length)M);
        vvsinpi(basis, basis, &M);
        double y = 0.0;
        vDSP_dotprD(q, 1, basis, 1, &y, (vDSP_Length)M);
        out_displacement_m[p] = (float)y;
    }
}

int32_t psp_stiff_string_get_modal_displacements(const PSPModalString *s,
                                                 float *out_q_m,
                                                 int32_t max_modes) {
    if (!s || !out_q_m || max_modes <= 0) return 0;
    int32_t const count = (s->num_modes < max_modes) ? s->num_modes : max_modes;
    if (count > 0) {
        double q[PSP_MAX_MODES_PER_STRING];
        vDSP_vmulD(s->u, 1, s->inv_sqrt_K, 1, q, 1, (vDSP_Length)count);
        vDSP_vdpsp(q, 1, out_q_m, 1, (vDSP_Length)count);
    }
    return count;
}

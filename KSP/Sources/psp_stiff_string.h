//
//  psp_stiff_string.h
//  MUTE — Generic 1D Dispersive Stiff String & Hunt-Crossley Viscoelastic Contact Exciter (SI Units)
//
#ifndef MUTE_PSP_STIFF_STRING_H
#define MUTE_PSP_STIFF_STRING_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

#define PSP_MAX_MODES_PER_STRING 64
#define PSP_MAX_COUPLED_STRINGS 4

/// Instrument-agnostic SI-unit physical parameters of a 1D dispersive stiff string (Euler-Bernoulli + tension)
typedef struct {
    double length_m;            ///< Speaking length L [m]
    double core_diameter_m;     ///< Core wire diameter d [m] (governs bending stiffness EI)
    double linear_density_kg_m; ///< Effective linear mass density mu [kg/m]
    double tension_N;           ///< Axial tension T [N]
    double youngs_modulus_Pa;   ///< Core Young's modulus E [Pa = N/m^2]
    double loss_b1_inv_s;       ///< Fundamental air + termination decay rate at f_1 [1/s]
    double loss_b3_s;           ///< Core viscoelastic / thermoelastic friction scale [s]
} PSPStringParamsSI;

/// Precomputed per-string physical constants for Cuesta & Valette (1988) / Valette (1995)
/// transverse stiff-string damping:
///   1. Stokes cylindrical viscous air boundary layer (Landau & Lifshitz §24) + pin support residual
///   2. Core bending viscoelasticity (0.5 * delta_ve * omega_m * B m^2 / (1 + B m^2))
///   3. Zener transverse thermoelastic heat relaxation across core diameter d_core
///   4. Helical copper overwinding inter-coil slip on wound bass strings (mu > mu_core)
typedef struct {
    double B;           ///< Core bending inharmonicity B = pi^2 E I_core / (T L^2)
    double B_wrap;      ///< Outer overwound coil bending factor B * (d_ext / d_core)^2
    double c_const;     ///< Frequency-flat termination support + static Stokes drag [1/s]
    double c_sqrt;      ///< Stokes cylindrical boundary-layer sqrt(omega) drag [s^-1/2]
    double half_d_ve;   ///< 0.5 * delta_ve (core Young's modulus viscoelastic loss tangent)
    double half_d_th;   ///< 0.5 * Delta_th (Zener transverse thermoelastic strength)
    double tau_th;      ///< Zener transverse thermal diffusion relaxation time [s]
    double half_d_wrap; ///< 0.5 * delta_wrap * (mu_wrap / mu) (helical overwinding slip)
    double c_pin;       ///< Agraffe/bridge-pin viscoelastic reflection ceiling (2 f_0 * gamma_pin) [1/s]
    double tau_pin;     ///< Termination contact relaxation time [s]
} PSPTransverseLossModel;

/// Populate Cuesta-Valette transverse damping constants from SI string parameters.
/// Strictly zero-preserving (`loss_b1_inv_s <= 0 && loss_b3_s <= 0` => exact lossless vacuum).
static inline void psp_stiff_string_prepare_transverse_loss(const PSPStringParamsSI *p,
                                                            PSPTransverseLossModel *out) {
    const double b1 = (p->loss_b1_inv_s > 0.0) ? p->loss_b1_inv_s : 0.0;
    const double b3 = (p->loss_b3_s > 0.0) ? p->loss_b3_s : 0.0;
    if (b1 <= 0.0 && b3 <= 0.0) {
        *out = (PSPTransverseLossModel){0};
        return;
    }

    const double pi_c = 3.14159265358979323846;
    const double L = (p->length_m < 0.03) ? 0.03 : ((p->length_m > 3.5) ? 3.5 : p->length_m);
    const double d_core = (p->core_diameter_m < 1.0e-4) ? 1.0e-4 : ((p->core_diameter_m > 0.01) ? 0.01 : p->core_diameter_m);
    const double mu = (p->linear_density_kg_m < 1.0e-4) ? 1.0e-4 : ((p->linear_density_kg_m > 0.5) ? 0.5 : p->linear_density_kg_m);
    const double T = (p->tension_N < 10.0) ? 10.0 : ((p->tension_N > 5000.0) ? 5000.0 : p->tension_N);
    const double E = p->youngs_modulus_Pa;

    const double d2 = d_core * d_core;
    const double I_core = (pi_c * d2 * d2) / 64.0;
    const double B_raw = (pi_c * pi_c * E * I_core) / (T * L * L);
    const double B = (B_raw > 0.0) ? B_raw : 0.0;

    double rho_core = 7850.0, chi_th = 1.2e-5, d_th_nom = 3.5e-3, b3_nom = 3.4e-9, d_ve_nom = 1.45e-3;
    if (E < 45.0e9) {
        rho_core = 1300.0; chi_th = 1.5e-7; d_th_nom = 0.0;    b3_nom = 1.9e-8; d_ve_nom = 0.020;
    } else if (E < 107.5e9) {
        rho_core = 8470.0; chi_th = 3.4e-5; d_th_nom = 3.6e-3; b3_nom = 6.8e-9; d_ve_nom = 2.3e-3;
    } else if (E < 110.8e9) {
        rho_core = 8960.0; chi_th = 1.14e-4; d_th_nom = 3.0e-3; b3_nom = 7.4e-9; d_ve_nom = 2.4e-3;
    } else if (E < 135.0e9) {
        rho_core = 8800.0; chi_th = 1.8e-5; d_th_nom = 2.8e-3; b3_nom = 6.0e-9; d_ve_nom = 2.1e-3;
    } else if (E < 187.0e9) {
        rho_core = 7750.0; chi_th = 2.0e-5; d_th_nom = 2.4e-3; b3_nom = 5.2e-9; d_ve_nom = 1.85e-3;
    } else if (E > 240.0e9) {
        rho_core = 4500.0; chi_th = 0.9e-5; d_th_nom = 1.6e-3; b3_nom = 1.8e-9; d_ve_nom = 7.2e-4;
    }

    const double mu_core = rho_core * (0.25 * pi_c * d2);
    const double mu_wrap = (mu > mu_core * 1.005) ? (mu - mu_core) : 0.0;
    const double d_ext2 = d2 + (16.0 * mu_wrap) / (pi_c * pi_c * 8960.0);
    const double d_ext = sqrt(d_ext2);
    const double f_wrap = mu_wrap / mu;

    const double two_f0 = sqrt(T / mu) / L;
    double c_const = 0.0, c_sqrt = 0.0;
    if (b1 > 0.0) {
        const double eta_air = 1.81e-5;
        const double nu_air  = 1.503e-5;
        const double c0 = (pi_c * eta_air) / mu;
        const double c1 = c0 * (0.5 * d_ext * sqrt(2.0 / nu_air));
        const double om1 = pi_c * two_f0 * sqrt(1.0 + B);
        const double s1 = c0 + c1 * sqrt(om1);
        const double g_air = (s1 > 0.0) ? ((b1 < s1) ? (b1 / s1) : 1.0) : 0.0;
        const double sig_sup = (b1 > s1) ? (b1 - s1) : 0.0;
        c_const = sig_sup + g_air * c0;
        c_sqrt  = g_air * c1;
    }

    double half_d_ve = 0.0, half_d_th = 0.0, tau_th = 0.0, half_d_wrap = 0.0, c_pin = 0.0, tau_pin = 0.0;
    if (b3 > 0.0) {
        const double b3_scale = (b3 / b3_nom > 100.0) ? 100.0 : (b3 / b3_nom);
        const double dve = d_ve_nom * b3_scale;
        const double dth = d_th_nom * b3_scale;
        const double dwr = 2.4e-3 * b3_scale * f_wrap;
        const double gpin = 3.1e-3 * b3_scale;
        half_d_ve   = 0.5 * ((dve > 0.08) ? 0.08 : dve);
        half_d_th   = 0.5 * ((dth > 0.08) ? 0.08 : dth);
        tau_th      = d2 / (13.55 * chi_th);
        half_d_wrap = 0.5 * ((dwr > 0.08) ? 0.08 : dwr);
        c_pin       = two_f0 * ((gpin > 0.08) ? 0.08 : gpin);
        tau_pin     = 2.4e-5;
    }

    out->B           = B;
    out->B_wrap      = B * (d_ext2 / d2);
    out->c_const     = c_const;
    out->c_sqrt      = c_sqrt;
    out->half_d_ve   = half_d_ve;
    out->half_d_th   = half_d_th;
    out->tau_th      = tau_th;
    out->half_d_wrap = half_d_wrap;
    out->c_pin       = c_pin;
    out->tau_pin     = tau_pin;
}

/// Branchless, singularity-free Cuesta-Valette transverse modal decay rate sigma_m [1/s].
static inline double psp_stiff_string_eval_transverse_loss(const PSPTransverseLossModel *lm,
                                                           double m_sq,
                                                           double omega,
                                                           double sqrt_omega) {
    const double sig_ext = lm->c_const + lm->c_sqrt * sqrt_omega;
    const double bm2 = lm->B * m_sq;
    const double u_bend = bm2 / (1.0 + bm2);
    const double wt = omega * lm->tau_th;
    const double zener = lm->half_d_th * (wt / (1.0 + wt * wt));
    const double sig_core = omega * u_bend * (lm->half_d_ve + zener);
    const double bwm2 = lm->B_wrap * m_sq;
    const double sig_wrap = omega * lm->half_d_wrap * (bwm2 / (1.0 + bwm2));
    const double wp = omega * lm->tau_pin;
    const double wp2 = wp * wp;
    const double sig_pin = lm->c_pin * (wp2 / (1.0 + wp2));
    return sig_ext + sig_core + sig_wrap + sig_pin;
}

/// Instrument-agnostic SI-unit physical parameters of a nonlinear viscoelastic contact exciter (hammer / mallet / plectrum)
typedef struct {
    double mass_kg;             ///< Effective exciter mass M_h [kg]
    double felt_density_kg_m3;  ///< Crown bulk density [kg/m^3]
    double felt_thickness_m;    ///< Crown compliant layer thickness [m]
    double contact_width_m;     ///< Spatial contact width along string w_h [m]
    double strike_ratio;        ///< Normalized strike coordinate x_0 / L (dimensionless)
    double hysteresis_s_m;      ///< Hunt-Crossley viscoelastic slope beta [s/m]
} PSPHammerParamsSI;

/// Structure-of-Arrays (16-byte aligned) energy-normalized modal state for a single stiff string
typedef struct {
    PSPStringParamsSI base_si;
    PSPStringParamsSI cur_si;
    int32_t num_modes;

    /* Energy-normalized modal coordinates: E_m = 0.5 * (u_m^2 + v_m^2) [Joules] */
    double u[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double v[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));

    /* Control-rate cached coefficients (updated via Accelerate vForce) */
    double omega[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double inv_sqrt_K[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double rot_cos[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double rot_sin[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double rot_cos_sub[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double rot_sin_sub[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double hammer_weight[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double damper_sin2[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double bridge_force_coeff[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));
    double bridge_vel_cpl[PSP_MAX_MODES_PER_STRING] __attribute__((aligned(16)));

    double inv_sqrt_M;
} PSPModalString;

/// Dimensionless Fletcher inharmonicity coefficient B = (pi^2 * E * I) / (T * L^2)
double psp_stiff_string_inharmonicity_B(const PSPStringParamsSI *p);

/// Stiffness-corrected first partial frequency f_1 = f_0_ideal * sqrt(1 + B) [Hz]
double psp_stiff_string_fundamental_hz(const PSPStringParamsSI *p);

/// Exact inverse SI tension T [N] required to achieve `target_f0_hz` given L, mu, d, E
double psp_stiff_string_tension_for_hz(const PSPStringParamsSI *p, double target_f0_hz);

/// Number of stiff-string partials below 0.47 `fs_out`, inharmonicity included [4 .. PSP_MAX_MODES_PER_STRING]
int32_t psp_stiff_string_recommended_modes(const PSPStringParamsSI *p, double fs_out);

/// Derive Hunt-Crossley nonlinear contact stiffness K [N/m^p] and exponent p from SI felt parameters
void psp_hammer_derive_felt_contact_law(const PSPHammerParamsSI *h,
                                        double density_offset_kg_m3,
                                        double *out_K,
                                        double *out_p);

/// Batch-update dispersion-free exact modal rotation coefficients via Accelerate vForce
void psp_stiff_string_update_modes_vforce(PSPModalString *s,
                                          double dt,
                                          double fs_out,
                                          double damper_R_Ns_m,
                                          double damper_pos_ratio,
                                          double bridge_characteristic_Z,
                                          bool refresh_geometry);

/// Update raised-cosine spatial exciter projection weights `hammer_weight` using `_simd_sinc`
void psp_stiff_string_update_strike_weights(PSPModalString *s,
                                            double strike_ratio,
                                            double contact_width_m);

/// Instantaneous transverse displacement y(x_0, t) [m] at the exciter strike coordinate
double psp_stiff_string_displacement_at_strike(const PSPModalString *s);

/// Advance 1 sample (4x sub-stepped) of coupled Hunt-Crossley nonlinear contact across `1..num_strings` strings;
/// returns net transverse termination force at bridge pin [N].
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
                                         double dt);

/// Same contact integration, returning the conjugate pin force at the final substep.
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
                                                  double dt);

/// Advance 1 sample of free-ringing / bridge-coupled strings (`1..num_strings`) using 128-bit SIMD rotation;
/// returns net transverse termination force at bridge pin [N] and writes `out_bridge_vel_sig` if non-null.
double psp_stiff_string_step_free_coupled(PSPModalString *strings,
                                          int32_t num_strings,
                                          int32_t max_modes_cap,
                                          double cpl_scale,
                                          double dt,
                                          double * _Nullable out_bridge_vel_sig);

/// Total vibrational energy E = 0.5 * sum(u_m^2 + v_m^2) [Joules] across `num_strings`
double psp_stiff_string_total_energy_J(const PSPModalString *strings,
                                       int32_t num_strings,
                                       int32_t max_modes_cap);

/// Inject sympathetic bridge velocity impulse into modal velocity vector `v`
void psp_stiff_string_inject_bridge_impulse(PSPModalString *s,
                                            int32_t max_modes_cap,
                                            double impulse_scale);

/// Sample spatial transverse waveform y(x, t) [m] at `num_points` uniformly spaced along [0, L]
void psp_stiff_string_sample_wave(const PSPModalString *s,
                                  float *out_displacement_m,
                                  int32_t num_points);

/// Export physical modal displacements q_m = u_m / sqrt(K_m) [m]
int32_t psp_stiff_string_get_modal_displacements(const PSPModalString *s,
                                                 float *out_q_m,
                                                 int32_t max_modes);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_STIFF_STRING_H */

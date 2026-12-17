//
//  psp_stiff_string.h
//  MUTE — Generic 1D Dispersive Stiff String & Hunt-Crossley Viscoelastic Contact Exciter (SI Units)
//
#ifndef MUTE_PSP_STIFF_STRING_H
#define MUTE_PSP_STIFF_STRING_H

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
    double loss_b1_inv_s;       ///< Frequency-independent viscous/air damping [1/s]
    double loss_b3_s;           ///< High-frequency internal friction damping [s]
} PSPStringParamsSI;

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

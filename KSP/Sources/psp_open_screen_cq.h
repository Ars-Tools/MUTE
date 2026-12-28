//
//  psp_open_screen_cq.h
//  MUTE — Instrument-Agnostic Full-Band Phase-Extracted 3D Panel Convolution-Quadrature BEM
//         Separates causal time-domain FIR pairs `(H_direct, H_reflect)` across `0 .. fs/2`
//         with exact oblique Hadamard disk self-terms, 3x3 sub-tiled high-aspect near pairs,
//         NEON stationary-phase `_simd_sinc2` form factors, and 5x5 Johnston `sinh` radiation quadrature.
//
#ifndef MUTE_PSP_OPEN_SCREEN_CQ_H
#define MUTE_PSP_OPEN_SCREEN_CQ_H

#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

/// One oriented 3D rectangular/equivalent diffraction & reflection panel in SI units.
typedef struct {
    simd_double3 center;      ///< 3D panel centroid [m]
    simd_double3 tangent_x;   ///< Unit tangent axis u [1]
    simd_double3 tangent_y;   ///< Unit tangent axis v [1]
    simd_double3 normal;      ///< Unit normal (+n = outer/shadow side, -n = inner reflective side)
    double span_x;            ///< Panel width along `tangent_x` [m]
    double span_y;            ///< Panel height along `tangent_y` [m]
    double compliance;        ///< Low-bass mass-law compliance `rho_0 / areal_mass` [1/m] (0.0 = rigid)
    double inner_gate;        ///< [0..1] gate multiplying `smoothstep(0.005, 0.08, (-cos_m)*(-cos_s))` for `H_refl`
} PSPOpenScreenPanel3D;

/// Instrument-agnostic configuration for Laplace-shifted 3D open-screen CQ-BEM synthesis.
typedef struct {
    double sample_rate_hz;          ///< Audio sample rate [Hz] (<= 0 -> 48000.0)
    int32_t fir_length;             ///< Power of 2 in [64, 65536]; <= 0 auto-selects 1024/2048/4096
    double speed_of_sound_m_s;      ///< Ambient sound speed c_0 [m/s] (<= 0 -> 343.0)
    double air_density_kg_m3;       ///< Ambient air density rho_0 [kg/m^3] (<= 0 -> 1.204)
    double advance_seconds;         ///< Shared time advance [s] (< 0 -> auto `fmax(0, min_dist/c0 - 8/fs)`)
    double laplace_damping_s_inv;   ///< Laplace contour shift sigma [1/s] (<= 0 -> `1.5 * sample_rate_hz / fir_length`)
    double max_frequency_hz;        ///< Upper frequency cutoff [Hz] (<= 0 -> `0.5 * sample_rate_hz`)
    double baffle_cutoff_rad_s;     ///< Open-back finite-baffle dipole roll-off `omega_b` [rad/s] (> 0 -> `s / (s + omega_b)`)
    double enclosure_closed_weight; ///< [0..1] causal enclosure low-pass blend weight (0 = none)
    double enclosure_cutoff_rad_s;  ///< Enclosure cutoff [rad/s] (e.g. `2 * pi * 520.0`)
    double enclosure_lp_scale;      ///< Enclosure low-pass transmission scale (e.g. `0.52`)
} PSPOpenScreenCQConfig;

/// Recommended power-of-two causal FIR length (~21.3 ms window: <=52k -> 1024, <=104k -> 2048, >104k -> 4096).
int32_t psp_open_screen_cq_recommended_fir_length(double sample_rate_hz);

/// External 1D Gauss-Legendre rule provider (`[-1, 1]` nodes & weights of length `order`, backed by `MUSE.Integrate`).
typedef bool (*PSPGaussLegendreRuleHook)(
    int32_t order,
    double *out_nodes,
    double *out_weights
);

/// External 1D Johnston-Elliott `sinh`-transformed quadrature mapper (`MUSE.Integrate.JohnstonSinh.map1DInto`).
typedef void (*PSPJohnstonSinh1DMapHook)(
    const double *gl_nodes,
    const double *gl_weights,
    int32_t count,
    double lower,
    double upper,
    double projection,
    double standoff,
    double min_standoff,
    double *out_nodes,
    double *out_weights
);

/// Register `MUSE.Integrate` Gauss-Legendre and Johnston `sinh` quadrature hooks into `MUTE.KSP`
/// (falls back automatically to `dlsym` symbols `psp_mute_integrate_gauss_legendre` / `psp_mute_integrate_johnston_sinh_1d`).
void psp_open_screen_cq_register_quadrature_hooks(
    PSPGaussLegendreRuleHook _Nullable gl_hook,
    PSPJohnstonSinh1DMapHook _Nullable sinh_hook
);

/// Populate `[-1, 1]` Gauss-Legendre `nodes` and `weights` of length `order` via the registered `MUSE.Integrate` hook.
bool psp_ksp_gauss_legendre_rule(
    int32_t order,
    double * _Nullable out_nodes,
    double * _Nullable out_weights
);

/// Solve full-band phase-extracted 3D panel CQ-BEM on CPU (parallel Accelerate LAPACK `zgesv_` + NEON SIMD)
/// and synthesize causal separated `(out_h_direct, out_h_reflect)` FIRs of shape `[source_count * receiver_count * fir_length]`.
bool psp_open_screen_cq_solve(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m,
    double *out_h_direct,
    double *out_h_reflect,
    double * _Nullable out_advance_seconds
);

/* ========================================================================= *
 *  Shared Precomputed CQ-BEM Plan API (for Metal 4 Batched GMRES & Hybrid)
 * ========================================================================= */

typedef struct PSPOpenScreenCQPlan PSPOpenScreenCQPlan;

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_plan_create(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
);

/// Build a receiver-independent BEM operator plan (`receivers` / `rad_quad` omitted) for Stage 1 panel density solving.
PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_operator_plan_create(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count
);

/// Build a lightweight radiation-only plan (`O(N^2)` panel operator tables omitted) for Stage 2 field evaluation from cached `mu_tilde`.
PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_radiation_plan_create(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
);

void psp_open_screen_cq_plan_destroy(PSPOpenScreenCQPlan *plan);

int32_t psp_open_screen_cq_plan_fir_length(const PSPOpenScreenCQPlan *plan);
int32_t psp_open_screen_cq_plan_panel_count(const PSPOpenScreenCQPlan *plan);
int32_t psp_open_screen_cq_plan_source_count(const PSPOpenScreenCQPlan *plan);
int32_t psp_open_screen_cq_plan_receiver_count(const PSPOpenScreenCQPlan *plan);
int32_t psp_open_screen_cq_plan_active_bin_count(const PSPOpenScreenCQPlan *plan);
double  psp_open_screen_cq_plan_advance_seconds(const PSPOpenScreenCQPlan *plan);
double  psp_open_screen_cq_plan_laplace_damping(const PSPOpenScreenCQPlan *plan);
double  psp_open_screen_cq_plan_k_imag_neg(const PSPOpenScreenCQPlan *plan);
const double *psp_open_screen_cq_plan_active_k_real(const PSPOpenScreenCQPlan *plan);

/// Export static panel descriptors (`panel_count * 16` floats = `4 * float4` per panel)
/// and per-(source, panel) incident tangent cosines (`source_count * panel_count * 2` floats) for Metal 4.
void psp_open_screen_cq_plan_export_gpu_geometry(
    const PSPOpenScreenCQPlan *plan,
    float *out_panels_f32,
    float *out_source_inc_f32
);

/// Prepare exact fp64 Hadamard diagonals, inverse diagonals, diagonally-scaled `hat_rhs`, and `epos` unscaling factors
/// for a batch of `batch_bin_count` active frequency bins (`batch_bin_count * source_count` systems of length `panel_count`).
void psp_open_screen_cq_plan_prepare_scaled_batch(
    const PSPOpenScreenCQPlan *plan,
    int32_t active_offset,
    int32_t batch_bin_count,
    DSPDoubleComplex *out_diag,
    DSPDoubleComplex *out_inv_diag,
    DSPDoubleComplex *out_hat_rhs,
    DSPDoubleComplex *out_epos
);

/// Solve a single active frequency bin (`[source_count * panel_count]` `mu_tilde` densities) in fp64 via LAPACK `zgesv_`,
/// or compute the maximum relative residual of candidate `mu_tilde` densities against the exact fp64 operator.
bool psp_open_screen_cq_plan_solve_bin_cpu(
    const PSPOpenScreenCQPlan *plan,
    int32_t active_index,
    DSPDoubleComplex *out_mu_tilde
);

/// Solve all active frequency bins (`[active_bin_count * source_count * panel_count]` `mu_tilde` densities) in parallel on CPU via LAPACK `zgesv_`.
bool psp_open_screen_cq_plan_solve_all_cpu(
    const PSPOpenScreenCQPlan *plan,
    DSPDoubleComplex *out_all_mu_tilde
);

double psp_open_screen_cq_plan_verify_bin_residual(
    const PSPOpenScreenCQPlan *plan,
    int32_t active_index,
    const DSPDoubleComplex *mu_tilde
);

/// Evaluate Johnston `5x5` `sinh` radiation integrals across all bins from `all_mu_tilde`
/// (`[active_bin_count * source_count * panel_count]`, or NULL when `panel_count == 0`) and run CQ-IFFT + causal guards.
bool psp_open_screen_cq_synthesize_from_densities(
    const PSPOpenScreenCQPlan *plan,
    const DSPDoubleComplex * _Nullable all_mu_tilde,
    double *out_h_direct,
    double *out_h_reflect
);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_OPEN_SCREEN_CQ_H */

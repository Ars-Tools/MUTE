//
//  psp_open_screen_cq.h
//  MUTE — Instrument-Agnostic Full-Band Phase-Extracted 3D Patch Convolution-Quadrature BEM
//         Supports arbitrary 3-vertex triangles, 4-vertex convex quads/trapezoids/S-curve facets,
//         and high-aspect-ratio louvers with:
//         - Exact Hadamard boundary finite-part + Duffy/JohnstonSinh self-terms (zero disk approx)
//         - Tolerance-driven (`eps_tol`) independent-axis Gauss-Legendre & JohnstonSinh quadrature
//         - Hybrid Metal 4 2-slot pipelined GPU far/mid-field + fp64 CSR near-singular solver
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

/// Default relative quadrature tolerance when `quadrature_tolerance <= 0.0`.
#define PSP_OPEN_SCREEN_CQ_DEFAULT_QUAD_TOL 1.0e-6

/// Oriented 3D rectangular diffraction & reflection panel in SI units (backward-compatible).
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

/// General planar 3-vertex (triangle) or 4-vertex (convex quad / trapezoid / S-curve boundary facet) patch.
typedef struct {
    simd_double3 v0;          ///< Corner 0 [m]
    simd_double3 v1;          ///< Corner 1 [m]
    simd_double3 v2;          ///< Corner 2 [m]
    simd_double3 v3;          ///< Corner 3 [m] (ignored / equal to `v2` when `vertex_count == 3`)
    simd_double3 normal;      ///< Unit normal (+n = outer/shadow side, -n = inner reflective side)
    int32_t vertex_count;     ///< 3 (triangle) or 4 (convex quad)
    double compliance;        ///< Low-bass mass-law compliance `rho_0 / areal_mass` [1/m] (0.0 = rigid)
    double inner_gate;        ///< [0..1] gate multiplying `smoothstep(0.005, 0.08, (-cos_m)*(-cos_s))` for `H_refl`
} PSPOpenScreenPatch3D;

/// 1st-order directional 3D receiver matching `GA.Transducer3D`:
/// `G(theta) = (1 - polar_pattern) + polar_pattern * cos(theta)`, where `theta` is the angle
/// between `direction` and the incoming arrival ray pointing from `position` toward the source/scatterer.
typedef struct {
    simd_double3 position;    ///< Receiver 3D position [m]
    simd_double3 direction;   ///< 3D aim direction vector (normalized internally; zero -> isotropic term only)
    double polar_pattern;     ///< [0..1]: 0=omni, 0.25=subcardioid, 0.5=cardioid, ~0.634=supercardioid, 0.75=hypercardioid, 1=figure-8
} PSPOpenScreenReceiver3D;

/// Convert a rectangular `PSPOpenScreenPanel3D` into an exact 4-corner `PSPOpenScreenPatch3D`.
PSPOpenScreenPatch3D psp_open_screen_patch_from_panel(const PSPOpenScreenPanel3D *panel);

/// Instrument-agnostic configuration for Lubich BDF2 3D open-screen CQ-BEM synthesis.
typedef struct {
    double sample_rate_hz;          ///< Audio sample rate [Hz] (<= 0 -> 48000.0)
    int32_t fir_length;             ///< Power of 2 in [64, 65536]; <= 0 auto-selects 1024/2048/4096
    double speed_of_sound_m_s;      ///< Ambient sound speed c_0 [m/s] (<= 0 -> 343.0)
    double air_density_kg_m3;       ///< Ambient air density rho_0 [kg/m^3] (<= 0 -> 1.204)
    double advance_seconds;         ///< Shared time advance [s] (< 0 -> auto `fmax(0, min_dist/c0 - 8/fs)`)
    double laplace_damping_s_inv;   ///< Base Lubich contour shift sigma_0 [1/s] (<= 0 -> `-ln(eps_cq) / (2 * T_FFT)`)
    double max_frequency_hz;        ///< Upper frequency cutoff [Hz] (<= 0 -> `0.5 * sample_rate_hz`)
    double baffle_cutoff_rad_s;     ///< Open-back finite-baffle dipole roll-off `omega_b` [rad/s] (> 0 -> `s / (s + omega_b)`)
    double enclosure_closed_weight; ///< [0..1] causal enclosure low-pass blend weight (0 = none)
    double enclosure_cutoff_rad_s;  ///< Enclosure cutoff [rad/s] (e.g. `2 * pi * 520.0`)
    double enclosure_lp_scale;      ///< Enclosure low-pass transmission scale (e.g. `0.52`)
    double max_near_wavenumber;     ///< Near-singular CSR rule build wavenumber [1/m] (<= 0 -> full `k_max`)
    int32_t radiation_quad_order;   ///< Per-axis 2D JohnstonSinh radiation quadrature order (<= 0 -> 5, in [2, 16])
    int32_t cq_bdf2_oversample;     ///< Lubich BDF2 contour substep ratio K (<= 0 -> 32; 1 = single-step BDF2)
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

/// Solve full-band phase-extracted 3D patch CQ-BEM on CPU (parallel Accelerate LAPACK `zgesv_`)
/// for general 3/4-vertex patches with explicit `quadrature_tolerance` (`<= 0 -> 1e-6`).
bool psp_open_screen_cq_patch_solve(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m,
    double *out_h_direct,
    double *out_h_reflect,
    double * _Nullable out_advance_seconds
);

/// Backward-compatible rectangular `PSPOpenScreenPanel3D` CPU solver (`quadrature_tolerance = 1e-6`).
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

/// Evaluate the exact phase-extracted hypersingular BEM matrix `A(k_c)` (column-major `patch_count * patch_count`)
/// and patch-averaged incident RHS `b(k_c)` at arbitrary complex wavenumber `k_c = k_real - i * k_imag_neg`
/// (`k_real >= 0, k_imag_neg >= 0`; outgoing Green's function `exp(-i * k_c * r) / (4 * pi * r)`).
bool psp_open_screen_cq_evaluate_patch_system(
    const PSPOpenScreenPatch3D *patches,
    int32_t patch_count,
    simd_double3 source_pos,
    double air_density_kg_m3,
    DSPDoubleComplex wavenumber_kc,
    double quadrature_tolerance,
    DSPDoubleComplex *out_matrix_col_major,
    DSPDoubleComplex * _Nullable out_rhs
);

/* ========================================================================= *
 *  Shared Precomputed CQ-BEM Plan API (for Metal 4 Batched GMRES & Hybrid)
 * ========================================================================= */

typedef struct PSPOpenScreenCQPlan PSPOpenScreenCQPlan;
typedef struct PSPOpenScreenCQBatchWorkspace PSPOpenScreenCQBatchWorkspace;

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_patch_plan_create(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
);

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_patch_operator_plan_create(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count
);

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_patch_radiation_plan_create(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count,
    const simd_double3 *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
);

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_patch_directional_radiation_plan_create(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPatch3D * _Nullable patches,
    int32_t patch_count,
    double quadrature_tolerance,
    const simd_double3 *sources,
    int32_t source_count,
    const PSPOpenScreenReceiver3D *receivers,
    int32_t receiver_count,
    const double * _Nullable rim_detour_m
);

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

PSPOpenScreenCQPlan * _Nullable psp_open_screen_cq_operator_plan_create(
    const PSPOpenScreenCQConfig *config,
    const PSPOpenScreenPanel3D * _Nullable panels,
    int32_t panel_count,
    const simd_double3 *sources,
    int32_t source_count
);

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
int32_t psp_open_screen_cq_plan_mask_words_per_row(const PSPOpenScreenCQPlan *plan);
int32_t psp_open_screen_cq_plan_near_pair_count(const PSPOpenScreenCQPlan *plan);
int32_t psp_open_screen_cq_plan_far_pair_count(const PSPOpenScreenCQPlan *plan);
double  psp_open_screen_cq_plan_quadrature_tolerance(const PSPOpenScreenCQPlan *plan);
double  psp_open_screen_cq_plan_advance_seconds(const PSPOpenScreenCQPlan *plan);
double  psp_open_screen_cq_plan_laplace_damping(const PSPOpenScreenCQPlan *plan);
double  psp_open_screen_cq_plan_k_imag_neg(const PSPOpenScreenCQPlan *plan);
const double *psp_open_screen_cq_plan_active_k_real(const PSPOpenScreenCQPlan *plan);
const double *psp_open_screen_cq_plan_active_k_imag_neg(const PSPOpenScreenCQPlan *plan);

/// Precomputed per-`(row, col)` geometric metadata (`8` bytes) for GPU matrix assembly (`N <= 256`).
typedef struct {
    float d;             ///< Exact 3D shortest distance `dist(x_row, patch_col)` [m]
    uint8_t n_bern_u;    ///< Bernstein-ellipse Gauss-Legendre order along `u` (`1..10`)
    uint8_t n_bern_v;    ///< Bernstein-ellipse Gauss-Legendre order along `v` (`1..10`)
    uint8_t skip;        ///< `1` if diagonal (`row == col`) or CSR near-singular pair, `0` otherwise
    uint8_t _pad;
} PSPOpenScreenPairMetaGPU;

/// Export general 3/4-vertex patch descriptors (`panel_count * 24` floats = `6 * float4` per patch),
/// per-(source, patch) incident tangent cosines (`source_count * panel_count * 2` floats),
/// per-(row, col) near/diagonal exclusion bitmask (`panel_count * mask_words` `uint32_t`s),
/// and 1D Gauss-Legendre `[-1, 1]` `(node, weight)` tables for orders `1..10` (`55 * 2 = 110` floats).
void psp_open_screen_cq_plan_export_gpu_tables(
    const PSPOpenScreenCQPlan *plan,
    float *out_patches_f32,
    float *out_source_inc_f32,
    uint32_t *out_near_mask_u32,
    float *out_gl_table_f32
);

/// Export column-major `panel_count * panel_count` (`col * N + row`) geometric pair metadata for 1-pass GPU assembly.
void psp_open_screen_cq_plan_export_pair_meta(
    const PSPOpenScreenCQPlan *plan,
    PSPOpenScreenPairMetaGPU *out_pair_meta
);

/// Allocate per-slot CPU batch workspace holding pre-assembled `fp64` near-singular CSR matrix entries
/// for up to `max_batch_bins * source_count` systems.
PSPOpenScreenCQBatchWorkspace * _Nullable psp_open_screen_cq_batch_workspace_create(
    const PSPOpenScreenCQPlan *plan,
    int32_t max_batch_bins
);

/// Grow-only ensure `ws` can hold `total_near` CSR near-singular entries per system for a rebound plan.
bool psp_open_screen_cq_batch_workspace_rebind(
    PSPOpenScreenCQBatchWorkspace *ws,
    const PSPOpenScreenCQPlan *plan
);

void psp_open_screen_cq_batch_workspace_destroy(PSPOpenScreenCQBatchWorkspace * _Nullable ws);

/// Prepare exact `fp64` Hadamard+Duffy+Sinh diagonals, inverse diagonals, patch-averaged `hat_rhs`, `epos`,
/// and `fp64` near-singular CSR couplings into `ws` for a batch of `batch_bin_count` active frequency bins.
void psp_open_screen_cq_plan_prepare_scaled_batch_ws(
    const PSPOpenScreenCQPlan *plan,
    PSPOpenScreenCQBatchWorkspace * _Nullable ws,
    int32_t active_offset,
    int32_t batch_bin_count,
    DSPDoubleComplex *out_diag,
    DSPDoubleComplex *out_inv_diag,
    DSPDoubleComplex *out_hat_rhs,
    DSPDoubleComplex *out_epos
);

/// Legacy wrapper without CSR workspace (computes diagonals, inverse diagonals, `hat_rhs`, and `epos`).
void psp_open_screen_cq_plan_prepare_scaled_batch(
    const PSPOpenScreenCQPlan *plan,
    int32_t active_offset,
    int32_t batch_bin_count,
    DSPDoubleComplex *out_diag,
    DSPDoubleComplex *out_inv_diag,
    DSPDoubleComplex *out_hat_rhs,
    DSPDoubleComplex *out_epos
);

/// Evaluate `y_out = (D_f64 + A_near_hat_f64) * x_in` in `fp64` across active systems in a batch
/// (designed to run on CPU concurrently while Metal 4 computes `y_far` on GPU).
void psp_open_screen_cq_batch_workspace_eval_diag_and_near(
    const PSPOpenScreenCQPlan *plan,
    const PSPOpenScreenCQBatchWorkspace * _Nullable ws,
    int32_t batch_bin_count,
    const bool *active_sys_mask,
    const DSPDoubleComplex *diag_batch,
    const DSPDoubleComplex *x_in,
    DSPDoubleComplex *y_out
);

/// Merge 1-pass GPU-assembled `float2` column-major `A_far` with exact `fp64` diagonals & CSR near-singular entries,
/// solve all `batch_bin_count * source_count` linear systems in parallel across CPU cores using L1-resident `fp64`
/// Right-Jacobi-Preconditioned GMRES(m) (with automatic in-place `zgesv_` fallback), and write `out_all_mu_chunk`.
bool psp_open_screen_cq_solve_assembled_batch(
    const PSPOpenScreenCQPlan *plan,
    const PSPOpenScreenCQBatchWorkspace * _Nullable ws,
    int32_t batch_bin_count,
    const float * _Nullable gpu_far_col_major_f32,
    const DSPDoubleComplex *diag_batch,
    const DSPDoubleComplex *inv_diag_batch,
    const DSPDoubleComplex *hat_rhs_batch,
    const DSPDoubleComplex *epos_batch,
    int32_t gmres_restart,
    int32_t gmres_max_iter,
    double gmres_rtol,
    DSPDoubleComplex *out_all_mu_chunk
);

bool psp_open_screen_cq_plan_solve_bin_cpu(
    const PSPOpenScreenCQPlan *plan,
    int32_t active_index,
    DSPDoubleComplex *out_mu_tilde
);

bool psp_open_screen_cq_plan_solve_all_cpu(
    const PSPOpenScreenCQPlan *plan,
    DSPDoubleComplex *out_all_mu_tilde
);

double psp_open_screen_cq_plan_verify_bin_residual(
    const PSPOpenScreenCQPlan *plan,
    int32_t active_index,
    const DSPDoubleComplex *mu_tilde
);

/// Evaluate tolerance-driven 2D `JohnstonSinh`/GL radiation integrals across all bins from `all_mu_tilde`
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

//
//  ksp_modal_bank.h
//  MUTE — Generic Multi-Port Modal + Passive Foster State-Space Bank &
//         Implicit Schur-Complement Nonlinear Junction Solvers
//         (Unilateral Hunt-Crossley / Buzz-Ring Contact & Regularized LuGre Bristle Stick-Slip)
//
#ifndef MUTE_KSP_MODAL_BANK_H
#define MUTE_KSP_MODAL_BANK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

#define KSP_MAX_JUNCTION_PORTS 16

/// Opaque multi-port damped modal + passive Foster state-space resonator bank.
typedef struct KSPModalBank KSPModalBank;

/// Viscoelastic power-law / Hunt-Crossley unilateral contact parameters (hammer, buzz-ring, sawari, chien, snare).
typedef struct {
    double stiffness;       ///< Contact stiffness k_c [N / m^p] (>= 0)
    double exponent;        ///< Power-law exponent p (>= 1.0; e.g. 1.5 Hertzian, 2.0..2.5 felt/buzz)
    double damping;         ///< Hunt-Crossley hysteresis / viscoelastic damping c_d [s/m] (>= 0)
} KSPUnilateralContactParams;

/// Regularized elasto-plastic bristle / LuGre stick-slip friction parameters (bowed string, rosined wheel).
typedef struct {
    double sigma_0;         ///< Bristle stiffness [N/m] (> 0)
    double sigma_1;         ///< Bristle micro-damping [N*s/m] (>= 0)
    double sigma_2;         ///< Viscous sliding friction [N*s/m] (>= 0)
    double mu_s;            ///< Static friction coefficient (>= mu_d > 0)
    double mu_d;            ///< Dynamic / Coulomb sliding friction coefficient (> 0)
    double stribeck_vel;    ///< Stribeck characteristic velocity v_s [m/s] (> 0)
    double reg_vel;         ///< Smooth |v_rel| regularization velocity eps_v [m/s] (0 -> default 1e-6)
} KSPBristleFrictionParams;

/* ========================================================================= *
 *  Multi-Port Modal + Foster Bank Lifecycle & Configuration
 * ========================================================================= */

/// Create a multi-port modal + Foster resonator bank at `sample_rate_hz`.
/// - `num_ports`: >= 1 collocated drive/observation ports
/// - `num_modes`: >= 0 damped 2nd-order eigenmodes `(omega_m > 0, sigma_m >= 0)`
/// - `num_foster_poles`: >= 0 passive above-band poles (`omega_l == 0` 1st-order or `omega_l > 0` 2nd-order)
/// - `num_outputs`: >= 0 optional auxiliary linear output channels (e.g. radiation zones / pickups)
KSPModalBank * _Nullable ksp_modal_bank_create(double sample_rate_hz,
                                               int32_t num_ports,
                                               int32_t num_modes,
                                               int32_t num_foster_poles,
                                               int32_t num_outputs);

void ksp_modal_bank_destroy(KSPModalBank * _Nullable bank);
void ksp_modal_bank_reset(KSPModalBank *bank);

/// Configure 2nd-order modes (`omega_rad_s [num_modes]`, `sigma_1_s [num_modes]`) and
/// port-to-mode coupling matrix `phi_port_to_mode [num_ports * num_modes]` (row-major).
/// Automatically rebuilds the symmetric instantaneous mobility matrix `G`.
bool ksp_modal_bank_set_modes(KSPModalBank *bank,
                              const double *omega_rad_s,
                              const double *sigma_1_s,
                              const double *phi_port_to_mode);

/// Configure passive 1st-order (`omega_rad_s[l] == 0`) and/or 2nd-order (`omega_rad_s[l] > 0`)
/// Foster poles and port-to-pole coupling `psi_port_to_pole [num_ports * num_foster_poles]` (row-major).
/// Automatically rebuilds `G`.
bool ksp_modal_bank_set_foster_poles(KSPModalBank *bank,
                                     const double *omega_rad_s,
                                     const double *sigma_1_s,
                                     const double *psi_port_to_pole);

/// Configure per-port static residual compliance diagonal `c_res_per_port [num_ports]` [m/N] (NULL -> zero).
/// Contributes `c_res[p] / dt` to `G[p, p]` via unconditionally passive Backward-Euler spring integration.
bool ksp_modal_bank_set_residual_compliance(KSPModalBank *bank,
                                            const double * _Nullable c_res_per_port);

/// Configure optional auxiliary output projection matrices (`mode_to_out [num_outputs * num_modes]`,
/// `foster_to_out [num_outputs * num_foster_poles]`, row-major) mapping modal/Foster accelerations to outputs.
bool ksp_modal_bank_set_output_projection(KSPModalBank *bank,
                                          const double * _Nullable mode_to_out,
                                          const double * _Nullable foster_to_out);

/* ========================================================================= *
 *  Queries, Mobility / Gram Matrix, Energy & Passivity Diagnostics
 * ========================================================================= */

int32_t ksp_modal_bank_num_ports(const KSPModalBank *bank);
int32_t ksp_modal_bank_num_modes(const KSPModalBank *bank);
int32_t ksp_modal_bank_num_foster_poles(const KSPModalBank *bank);
int32_t ksp_modal_bank_num_outputs(const KSPModalBank *bank);
double  ksp_modal_bank_dt(const KSPModalBank *bank);

/// Row-major `[num_ports * num_ports]` symmetric positive semi-definite instantaneous mobility matrix `G`
/// satisfying `v_port = v_free + G * f_port` identically at every sample.
const double *ksp_modal_bank_mobility_matrix(const KSPModalBank *bank);

/// Extract principal `k x k` submatrix of `G` for `port_indices[0 .. k-1]` into `out_G_sub [k * k]`.
void ksp_modal_bank_extract_sub_mobility(const KSPModalBank *bank,
                                         const int32_t *port_indices,
                                         int32_t k,
                                         double *out_G_sub);

/// Total mechanical energy currently stored in modes, Foster poles, and residual compliances [J].
double ksp_modal_bank_energy_J(const KSPModalBank *bank);

/// Exact continuous-time driving-point conductance `Re Y_{pp}(omega) >= 0` at `port_index`.
double ksp_modal_bank_admittance_real(const KSPModalBank *bank,
                                      int32_t port_index,
                                      double omega_rad_s);

/* ========================================================================= *
 *  RT-Safe Predictor, Commit, & Force-Driven Block Stepping
 * ========================================================================= */

/// Predict unforced port velocities `out_v_free [num_ports]` at sample `n` before port forces are applied.
void ksp_modal_bank_predict_port_velocities(const KSPModalBank *bank,
                                            double *out_v_free);

/// Commit port forces `port_forces [num_ports]` at sample `n` and advance all modal/Foster/compliance states.
void ksp_modal_bank_commit_port_forces(KSPModalBank *bank,
                                       const double *port_forces);

/// Extended commit that also writes committed power-conjugate port velocities `v = v_free + G * f`
/// (`out_port_vel [num_ports]`, if non-NULL) and auxiliary output accelerations (`out_aux_accel [num_outputs]`).
void ksp_modal_bank_commit_port_forces_ex(KSPModalBank *bank,
                                          const double *port_forces,
                                          double * _Nullable out_port_vel,
                                          double * _Nullable out_aux_accel);

/// RT-safe block stepping for purely force-driven blocks (`port_forces [frames * num_ports]`).
void ksp_modal_bank_step_block(KSPModalBank *bank,
                               const double *port_forces,
                               double * _Nullable out_port_vel,
                               double * _Nullable out_aux_accel,
                               int32_t frames);

/* ========================================================================= *
 *  Implicit Schur-Complement Multi-Port Nonlinear Junction Solvers
 * ========================================================================= */

/// Solve `1 <= num_contacts <= KSP_MAX_JUNCTION_PORTS` viscoelastic power-law / Hunt-Crossley unilateral
/// contacts on the delay-free Schur-complement equation `v = v_free + G * f(delta, delta_dot)`:
///   `f_i = -k_c * delta_i^p * max(0, 1 + c_d * delta_dot_i)` when penetrating (`delta > 0`), else `0`,
/// discretized with the Itoh-Abe energy-conserving secant contact gradient and solved via safeguarded
/// Newton-Raphson with exact analytical Jacobian (`J = I + G * D(v)`, `det J >= 1`).
/// Unconditionally non-sticking (`f_i <= 0`) and unconditionally energy-bounded (`Delta(E_bank + V_contact) <= 0`).
bool ksp_junction_solve_unilateral_contact(int32_t num_contacts,
                                           double dt,
                                           const double *G,
                                           const double *v_free,
                                           const double * _Nullable v_obstacle,
                                           const KSPUnilateralContactParams *params,
                                           double *io_penetration,
                                           double *out_forces,
                                           double *out_velocities);

/// Elastic potential energy `sum_i (k_c / (p + 1)) * max(0, penetration[i])^(p + 1)` stored in contacts [J].
double ksp_junction_unilateral_potential_energy(int32_t num_contacts,
                                                const KSPUnilateralContactParams *params,
                                                const double *penetration);

/// Solve `1 <= num_contacts <= KSP_MAX_JUNCTION_PORTS` regularized elasto-plastic bristle / LuGre stick-slip
/// friction junctions on `v = v_free + G * f(z, v_rel)` with Stribeck curve
///   `mu(v_rel) = mu_d + (mu_s - mu_d) * exp(-(v_rel / v_s)^2)`
/// and L-stable implicit bristle update `dz/dt = v_rel - (sigma_0 * |v_rel|_reg / (F_N * mu(v_rel))) * z`,
/// where `v_rel = v - v_drive`. Updates `io_bristle_z` in-place.
bool ksp_junction_solve_bristle_friction(int32_t num_contacts,
                                         double dt,
                                         const double *G,
                                         const double *v_free,
                                         const double *v_drive,
                                         const double *normal_forces,
                                         const KSPBristleFrictionParams *params,
                                         double *io_bristle_z,
                                         double *out_forces,
                                         double *out_velocities);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_KSP_MODAL_BANK_H */

//
//  psp_plate_general.h
//  MUTE — Instrument-Agnostic 2D Arbitrary-Planform Orthotropic C1 Hermite Plate FEM
//         (Oblique Boundary Folding, Discrete 1D Scalloped Ribs & Curved/Torsional Bridges,
//          2-Port Reciprocal Pin Coupling, Rayleigh Fluid Loading, Visualization Grid)
//         + Passive 2-Port Foster Above-Band Continuum Completion (SI Units, Accelerate/AMX)
//
#ifndef MUTE_PSP_PLATE_GENERAL_H
#define MUTE_PSP_PLATE_GENERAL_H

#include "psp_plate_fem.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

/// Diagnostic status returned by `psp_general_plate_create`.
typedef enum {
    PSP_EIGS_OK                   = 0, ///< Converged and passed residual certificate
    PSP_EIGS_INVALID_ARGUMENT     = 1, ///< Null pointers, non-positive dimension/count, or invalid parameters
    PSP_EIGS_FACTORIZATION_FAILED = 2, ///< Stiffness/mass pencil is not symmetric positive definite
    PSP_EIGS_NOT_CONVERGED        = 3, ///< Eigensolver did not reach Ritz tolerance
    PSP_EIGS_VERIFICATION_FAILED  = 4  ///< Residual certificate exceeded tolerance
} PSPSparseEigsStatus;

/// External sparse generalized eigensolver hook (`K x = lambda M x` for lower-triangle symmetric CSC).
/// Returns solved mode count `>= 0` on `PSP_EIGS_OK`, or negative `-PSPSparseEigsStatus` on failure.
typedef int32_t (*PSPSparseEigsLowestHook)(
    int32_t n,
    const long *column_starts,
    const int *row_indices,
    const double *stiffness,
    const double *mass,
    int32_t max_count,
    double max_eigenvalue,
    double shift,
    double ritz_tol,
    double certificate_tol,
    double *out_eigenvalues,
    double *out_eigenvectors,
    double * _Nullable out_residuals
);

/// Register the sparse generalized eigensolver hook (`MUSE.LinAlg.eigs` installed by `MUTE.PSP.FEM.installKSPHooks()`).
void psp_general_plate_register_eigs_hook(PSPSparseEigsLowestHook _Nullable hook);

/// Dispatch a symmetric lower-triangle CSC generalized eigenproblem `K x = lambda M x` through the registered
/// `MUSE.LinAlg.eigs` hook (falling back automatically to `dlsym(RTLD_DEFAULT, "psp_mute_linalg_eigs_lowest")`).
/// Returns the number of certified modes (`0 ..<= max_count`) and writes diagnostic status to `*out_status`.
int32_t psp_general_plate_solve_eigs(
    int32_t n,
    const long * _Nullable column_starts,
    const int * _Nullable row_indices,
    const double * _Nullable stiffness,
    const double * _Nullable mass,
    int32_t max_count,
    double max_eigenvalue,
    double shift,
    double ritz_tol,
    double certificate_tol,
    double * _Nullable out_eigenvalues,
    double * _Nullable out_eigenvectors,
    double * _Nullable out_residuals,
    PSPSparseEigsStatus * _Nullable out_status
);

/// Domain membership callback for arbitrary 2D plate planforms (returns true inside Ω).
typedef bool (*PSPPlateDomainFn)(double x_m, double y_m, void * _Nullable ctx);

/// Optional thickness distribution callback `h(x, y)` [m] (when NULL, uses quadratic center-to-edge taper).
typedef double (*PSPPlateThicknessFn)(double x_m, double y_m, void * _Nullable ctx);

/// Optional custom radiation-zone assignment callback `z(x, y)` returning `0 ..< num_zones` (when NULL, uses `zones`).
typedef int32_t (*PSPPlateZoneFn)(double x_m, double y_m, void * _Nullable ctx);

/// One discrete 1D stiffener (scalloped rib or curved/split bridge) defined along a 2D polyline.
typedef struct {
    int32_t num_points;                 ///< Polyline vertex count (>= 2)
    const double *x_m;                  ///< Vertex X coordinates [m]
    const double *y_m;                  ///< Vertex Y coordinates [m]
    const double * _Nullable EI_Nm2;    ///< Per-vertex flexural rigidity EI(s) [N*m^2] (NULL -> uniform_EI)
    const double * _Nullable GJ_Nm2;    ///< Per-vertex torsional rigidity GJ(s) [N*m^2] (NULL -> uniform_GJ)
    const double * _Nullable mu_kg_m;   ///< Per-vertex linear mass density mu(s) [kg/m] (NULL -> uniform_mu)
    const double * _Nullable I_rot_kg_m;///< Per-vertex rotary inertia I_theta(s) [kg*m] (NULL -> uniform_I_rot)
    double uniform_EI_Nm2;
    double uniform_GJ_Nm2;
    double uniform_mu_kg_m;
    double uniform_I_rot_kg_m;
} PSPPlateStiffener1D;

/// Drive pin specification with 2D position [m] and unit tangent vector `s = (dir_x, dir_y)` for port-1 slope coupling.
typedef struct {
    double x_m;
    double y_m;
    double dir_x;
    double dir_y;
} PSPPlatePinSpec;

/// Generalized 2D orthotropic plate configuration (completely instrument-agnostic, SI units).
typedef struct {
    PSPPlateParamsSI base;
    double grain_angle_rad;             ///< Principal orthotropic axis rotation angle theta_grain [rad]
    int32_t nx;                         ///< Background C1 Hermite grid cells along X (e.g. 16..40)
    int32_t ny;                         ///< Background C1 Hermite grid cells along Y (e.g. 12..32)
    int32_t max_modes;                  ///< Maximum eigenmodes to retain (e.g. 64..512)
    double max_modal_freq_hz;           ///< Upper modal cutoff frequency [Hz] (INFINITY for all max_modes)
    double air_density_kg_m3;           ///< Ambient air density rho_0 [kg/m^3] (default 1.204; 0 disables fluid loading)
    double speed_of_sound_m_s;          ///< Ambient sound speed c_0 [m/s] (default 343.0)
    double sample_rate_hz;              ///< Simulation sample rate f_s [Hz]
    int32_t vis_nx;                     ///< Visualization grid width (0 disables visualization sampling)
    int32_t vis_ny;                     ///< Visualization grid height (0 disables visualization sampling)
    PSPPlateDomainFn _Nullable contains_fn;
    void * _Nullable contains_ctx;
    PSPPlateThicknessFn _Nullable thickness_fn;
    void * _Nullable thickness_ctx;
    PSPPlateZoneFn _Nullable zone_fn;
    void * _Nullable zone_ctx;
} PSPGeneralPlateConfig;

/// Opaque dynamically allocated generalized 2-port C1 Hermite plate modal resonator.
typedef struct PSPGeneralPlate PSPGeneralPlate;

/// Assemble & solve an arbitrary-planform 2D orthotropic plate via the registered sparse eigensolver hook (`MUSE.LinAlg.eigs`).
PSPGeneralPlate * _Nullable psp_general_plate_create(
    const PSPGeneralPlateConfig *config,
    const PSPPlateStiffener1D * _Nullable stiffeners,
    int32_t num_stiffeners,
    const PSPPlatePinSpec *pins,
    int32_t num_pins,
    const PSPPlateZoneBounds * _Nullable zones,
    int32_t num_zones,
    double default_plane_z_m,
    PSPSparseEigsStatus * _Nullable out_status);

void psp_general_plate_destroy(PSPGeneralPlate *plate);
void psp_general_plate_reset(PSPGeneralPlate *plate);

/// Update damping & fluid-loading radiation resistance without re-solving FEM.
void psp_general_plate_update_damping_air(PSPGeneralPlate *plate,
                                          double loss_factor,
                                          double air_density_kg_m3,
                                          double speed_of_sound_m_s);

int32_t psp_general_plate_num_pins(const PSPGeneralPlate *plate);
int32_t psp_general_plate_num_zones(const PSPGeneralPlate *plate);
int32_t psp_general_plate_num_modes(const PSPGeneralPlate *plate);
int32_t psp_general_plate_num_dofs(const PSPGeneralPlate *plate);
double  psp_general_plate_area_m2(const PSPGeneralPlate *plate);
double  psp_general_plate_baffle_radius_m(const PSPGeneralPlate *plate);
double  psp_general_plate_max_cert_residual(const PSPGeneralPlate *plate);

const double *psp_general_plate_eigenfrequencies_hz(const PSPGeneralPlate *plate);
const double *psp_general_plate_omega(const PSPGeneralPlate *plate);
const double *psp_general_plate_sigma(const PSPGeneralPlate *plate);
/// `[num_pins * num_modes]` row-major: `phi_m(x_p)` [kg^-0.5].
const double *psp_general_plate_phi_to_mode(const PSPGeneralPlate *plate);
/// `[num_pins * num_modes]` row-major: `d_{s_p} phi_m(x_p)` [m^-1 * kg^-0.5].
const double *psp_general_plate_slope_to_mode(const PSPGeneralPlate *plate);
/// `[num_zones * num_modes]` row-major: integral of `phi_m` over zone z [m^2 * kg^-0.5].
const double *psp_general_plate_mode_to_zone_area(const PSPGeneralPlate *plate);
/// `[num_zones * 3]` flat XYZ zone centroids [m].
const double *psp_general_plate_zone_centers_xyz(const PSPGeneralPlate *plate);
/// `[num_pins]` Gram diagonals: sum_m phi_m(x_p)^2, sum_m (d_s phi_m)^2, sum_m phi_m * d_s phi_m.
const double *psp_general_plate_gram_phi_sq(const PSPGeneralPlate *plate);
const double *psp_general_plate_gram_slope_sq(const PSPGeneralPlate *plate);
const double *psp_general_plate_gram_cross(const PSPGeneralPlate *plate);
/// `[num_modes]` Rayleigh radiation effective area squared `S_rad^2(k_m)` and air added mass per unit rho.
const double *psp_general_plate_rayleigh_s2(const PSPGeneralPlate *plate);
const double *psp_general_plate_air_mass_per_rho(const PSPGeneralPlate *plate);
/// Optional `[vis_nx * vis_ny * num_modes]` Float32 surface mode basis (NULL when vis_nx/vis_ny == 0).
const float * _Nullable psp_general_plate_vis_phi(const PSPGeneralPlate *plate,
                                                  int32_t * _Nullable out_vis_nx,
                                                  int32_t * _Nullable out_vis_ny);

/// RT-safe 1-port block stepping: `pin_forces` `[frames * num_pins]` -> `zone_vol_accel` `[frames * num_zones]`.
void psp_general_plate_step_block(PSPGeneralPlate *plate,
                                  const double *pin_forces,
                                  double *zone_vol_accel,
                                  int32_t frames);

/// RT-safe 2-port single-sample stepping:
/// `port_forces` has length `2 * num_pins` (interleaved `[F_transverse_p [N], M_slope_p [N*m]]`).
/// Writes updated 2-port velocities `[v_transverse_p [m/s], omega_slope_p [rad/s]]` into `out_port_vel` (if non-NULL)
/// and zone volume accelerations `[m^3/s^2]` into `out_zone_vol_accel` (if non-NULL).
void psp_general_plate_step_ports_sample(PSPGeneralPlate *plate,
                                         const double *port_forces,
                                         double * _Nullable out_port_vel,
                                         double * _Nullable out_zone_vol_accel);

/// Total mechanical energy (kinetic + potential) currently stored in all modes [J].
double psp_general_plate_energy_J(const PSPGeneralPlate *plate);

/// Export solved modal/radiation arrays into a fixed-capacity `PSPPlateFEM` struct
/// (plus optional row-strided `out_slope_to_mode` `[num_pins * max_modes_stride]` and
/// `out_vis_phi` `[vis_cells * max_modes_stride]`).
void psp_general_plate_export_fem(const PSPGeneralPlate *src,
                                  PSPPlateFEM *dst,
                                  double * _Nullable out_slope_to_mode,
                                  int32_t max_modes_stride,
                                  float * _Nullable out_vis_phi,
                                  int32_t vis_cells);

/* ========================================================================= *
 *  Passive 2-Port Foster Above-Band Continuum Completion (Arbitrary P, Z, L)
 * ========================================================================= */

typedef struct {
    int32_t num_poles;          ///< Log-spaced Foster poles per pin (default 8)
    double f_cut_hz;            ///< Modal ceiling frequency [Hz] (0 -> derive from plate's highest mode)
    double f_max_hz;            ///< Upper continuum frequency [Hz] (0 -> min(0.47 * fs, 16000 Hz))
    double beam_EI_Nm2;         ///< Optional bridge/rib flexural rigidity at pins [N*m^2] (0 -> plate only)
    double beam_GJ_Nm2;         ///< Optional bridge torsional rigidity at pins [N*m^2] (0 -> plate only)
    double beam_mu_kg_m;        ///< Optional bridge linear mass [kg/m]
    double beam_I_rot_kg_m;     ///< Optional bridge rotary inertia [kg*m]
    double rib_EI_per_spacing;  ///< Optional smeared rib EI/spacing [N*m] (0 -> derive from plate params)
    double air_density_kg_m3;   ///< Ambient air density rho_0 [kg/m^3]
    double speed_of_sound_m_s;  ///< Ambient sound speed c_0 [m/s]
    double total_beam_mass_kg;  ///< Optional total stiffener/rib/bridge mass added to SEA plate mass [kg]
} PSPPlateContinuumConfig;

typedef struct PSPPlateContinuum PSPPlateContinuum;

/// Build a passive 2-port Foster continuum bank for all pins of `plate` (with optional per-pin distance to beam free end `pin_end_dist_m`).
PSPPlateContinuum * _Nullable psp_plate_continuum_create(
    const PSPGeneralPlate *plate,
    const PSPPlateContinuumConfig *config,
    const double * _Nullable pin_end_dist_m);

void psp_plate_continuum_destroy(PSPPlateContinuum *cont);
void psp_plate_continuum_reset(PSPPlateContinuum *cont);

int32_t psp_plate_continuum_num_pins(const PSPPlateContinuum *cont);
int32_t psp_plate_continuum_num_poles(const PSPPlateContinuum *cont);
double  psp_plate_continuum_f_cut_hz(const PSPPlateContinuum *cont);
double  psp_plate_continuum_f_max_hz(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_gram_b0_sq(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_gram_bslp_sq(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_c_res_port0(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_c_res_slope(const PSPPlateContinuum *cont);
const int32_t *psp_plate_continuum_pin_zone(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_omega(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_sigma(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_rot_cos(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_rot_sin(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_b0(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_bslp(const PSPPlateContinuum *cont);
const double *psp_plate_continuum_zone_area(const PSPPlateContinuum *cont);

/// Evaluate exact analytical driving-point 2-port admittance real part `Re Y_00(omega), Re Y_11(omega)` at pin `p`
/// (guaranteed >= 0 for all omega due to passive Foster pole-residue construction).
void psp_plate_continuum_admittance_real(const PSPPlateContinuum *cont,
                                         int32_t pin_index,
                                         double omega_rad_s,
                                         double *out_re_y00,
                                         double *out_re_y11);

/// RT-safe 2-port single-sample stepping (zero allocations, zero locks).
/// Accumulates into `io_port_vel` (`2 * num_pins`, if non-NULL) and `io_zone_vol_accel` (`num_zones`, if non-NULL).
void psp_plate_continuum_step_ports_sample(PSPPlateContinuum *cont,
                                           const double *port_forces,
                                           double * _Nullable io_port_vel,
                                           double * _Nullable io_zone_vol_accel);

/// RT-safe 1-port block stepping accumulating into `io_zone_vol_accel` (`[frames * num_zones]`).
void psp_plate_continuum_step_block(PSPPlateContinuum *cont,
                                    const double *pin_forces,
                                    double *io_zone_vol_accel,
                                    int32_t frames);

/// Total mechanical energy currently stored in the continuum bank [J].
double psp_plate_continuum_energy_J(const PSPPlateContinuum *cont);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_PLATE_GENERAL_H */

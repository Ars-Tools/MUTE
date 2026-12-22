//
//  psp_plate_fem.h
//  MUTE — Generic 2D Orthotropic C1 Hermite Plate FEM Modal Resonator (SI Units, Accelerate LAPACK/AMX)
//
#ifndef MUTE_PSP_PLATE_FEM_H
#define MUTE_PSP_PLATE_FEM_H

#include <stdbool.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

#define PSP_PLATE_MAX_PINS 128
// Full free basis of the default 9 × 8 Hermite mesh after rim constraints.
#define PSP_PLATE_MAX_MODES 288
#define PSP_PLATE_MAX_ZONES 8
#define PSP_PLATE_DEFAULT_NX 9
#define PSP_PLATE_DEFAULT_NY 8

/// Instrument-agnostic SI structural parameters of an orthotropic tapered plate with ribs, bridge & arch
typedef struct {
    double width_x_m;           ///< Plate dimension along primary orthotropic axis L_x [m]
    double length_y_m;          ///< Plate dimension across primary axis L_y [m]
    double center_thickness_m;  ///< Crown thickness at plate center [m]
    double edge_thickness_m;    ///< Diaphragm tapered thickness at perimeter [m]
    double density_kg_m3;       ///< Plate material bulk density [kg/m^3]
    double Ex_Pa;               ///< Young's modulus along primary axis [Pa]
    double Ey_Pa;               ///< Young's modulus across primary axis [Pa]
    double Gxy_Pa;              ///< In-plane shear modulus [Pa]
    double poisson_xy;          ///< Major Poisson's ratio
    double rib_stiffness_factor;///< Cross-axis rib stiffening factor
    double rib_mass_ratio;      ///< Added mass fraction from ribs
    double bridge_mass_kg_m;    ///< Linear mass density along drive pin curve [kg/m]
    double rim_rot_stiffness;   ///< Perimeter rotational clamping stiffness [N*m/m/rad]
    double crown_arch_stiffness;///< Arch/crown membrane foundation stiffness [N/m^3]
    double wood_loss_factor;    ///< Internal damping loss factor eta
} PSPPlateParamsSI;

/// Rectangular acoustic radiation zone bounds on the 2D plate [m] + 3D elevation z_m [m]
typedef struct {
    double x0_m;
    double x1_m;
    double y0_m;
    double y1_m;
    double z_m;
} PSPPlateZoneBounds;

/// Modal-reduced real-time plate resonator solved via 16-DOF Bogner-Fox-Schmit C1 FEM & LAPACK `dsygvd_`
typedef struct {
    PSPPlateParamsSI si;
    double dt;
    int32_t num_pins;           ///< Active drive pin count [1 .. PSP_PLATE_MAX_PINS]
    int32_t num_zones;          ///< Active radiation zone count [1 .. PSP_PLATE_MAX_ZONES]
    int32_t num_modes;          ///< Retained eigenmodes below cutoff
    int32_t num_dofs;           ///< Unconstrained FEM degrees of freedom solved by LAPACK

    double mode_freq_hz[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double omega[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));

    /* Energy-normalized modal coordinates (M_modal == 1.0 kg by LAPACK M-orthonormality) */
    double u[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double v[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));

    double rot_cos[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double rot_sin[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double sigma[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));

    /* Pin-to-mode coupling matrix [num_pins x PSP_PLATE_MAX_MODES] [kg^-0.5] */
    double pin_to_mode[PSP_PLATE_MAX_PINS * PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));

    /* Mode-to-radiation-zone area integral matrix [num_zones x PSP_PLATE_MAX_MODES] [kg^-0.5 * m^2] */
    double mode_to_zone_area[PSP_PLATE_MAX_ZONES * PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));

    /* Broadband coincidence radiation filter states above FEM mesh cutoff */
    double hf_accel_lp[PSP_PLATE_MAX_ZONES];
    double hf_prev_force[PSP_PLATE_MAX_ZONES];
    double zone_center_xyz_m[PSP_PLATE_MAX_ZONES][3];

    /* Linear pin interpolation into the broadband radiation zones, fixed at init. */
    double hf_pin_weights[PSP_PLATE_MAX_ZONES * PSP_PLATE_MAX_PINS] __attribute__((aligned(16)));

    /* Vacuum eigenfrequencies, potential-flow air added mass per unit air density [m^3/kg],
     * applied mass-normalization scale alpha_m = (1 + rho_air * mu_air)^(-1/2), and Rayleigh
     * surface-integral effective radiation area squared S_rad^2(k_m) [m^4/kg] + d(S_rad^2)/dk. */
    double baffle_radius_m;
    double omega_vac[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double air_mass_per_rho[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double air_alpha_cur[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double rayleigh_s2_ref[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double rayleigh_k_ref[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
    double rayleigh_ds2_dk[PSP_PLATE_MAX_MODES] __attribute__((aligned(16)));
} PSPPlateFEM;

/// Assemble 2D Bogner-Fox-Schmit C1 plate FEM & solve generalized eigenproblem via LAPACK `dsygvd_`.
/// If `custom_zones` is NULL, automatically partitions `[0, width_x_m] x [0, length_y_m]` into `num_zones` at `default_plane_z_m`.
bool psp_plate_fem_init(PSPPlateFEM *plate,
                        const PSPPlateParamsSI *params,
                        int32_t nx,
                        int32_t ny,
                        int32_t num_pins,
                        const double * _Nullable pin_norm_x,
                        const double * _Nullable pin_norm_y,
                        int32_t num_zones,
                        const PSPPlateZoneBounds * _Nullable custom_zones,
                        double default_plane_z_m,
                        double max_modal_freq_hz,
                        double fs_sim);

/// Reset modal displacements, velocities, and coincidence filters to silence
void psp_plate_fem_reset_state(PSPPlateFEM *plate);

/// Update modal damping/rotation coefficients without re-solving FEM
void psp_plate_fem_update_damping(PSPPlateFEM *plate, double loss_factor);

/// Block-vectorized stepping in chunks of at most 32 samples via AMX `cblas_dgemm` + `simd_double2`
/// `pin_forces_block` has shape `[frame_count x num_pins]`; `out_zone_vol_accel_block` has shape `[frame_count x num_zones]`.
void psp_plate_fem_step_block(PSPPlateFEM *plate,
                              const double *pin_forces_block,
                              double *out_zone_vol_accel_block,
                              int32_t frame_count);

/// Single-sample feedback path with one frame of scratch storage
void psp_plate_fem_step_sample(PSPPlateFEM *plate,
                               const double *pin_forces_N,
                               double *out_zone_vol_accel_m3_s2);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_PLATE_FEM_H */

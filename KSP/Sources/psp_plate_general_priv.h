//
//  psp_plate_general_priv.h
//  MUTE — Internal Structures & Geometry/CSC Helpers for 2D Orthotropic C1 Hermite Plate FEM
//
#ifndef MUTE_PSP_PLATE_GENERAL_PRIV_H
#define MUTE_PSP_PLATE_GENERAL_PRIV_H

#include "psp_plate_general.h"
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#pragma clang assume_nonnull begin

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define PSP_GENERAL_PLATE_MAX_GRID 96

static inline double gp_clampd(double x, double lo, double hi) {
    return simd_clamp(x, lo, hi);
}

static inline int32_t gp_clampi(int32_t x, int32_t lo, int32_t hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline double gp_sinc1(double x) {
    return (fabs(x) > 1.0e-8) ? (sin(x) / x) : fma(x * x, -1.0 / 6.0, 1.0);
}

static inline void gp_hermite_1d(double s, double a, double H[_Nonnull 4], double dH[_Nonnull 4], double d2H[_Nonnull 4]) {
    const double s2 = s * s, s3 = s2 * s;
    const double inv_a = 1.0 / a, inv_a2 = inv_a * inv_a;
    H[0] = 1.0 - 3.0 * s2 + 2.0 * s3;
    H[1] = a * (s - 2.0 * s2 + s3);
    H[2] = 3.0 * s2 - 2.0 * s3;
    H[3] = a * (-s2 + s3);

    dH[0] = (-6.0 * s + 6.0 * s2) * inv_a;
    dH[1] = 1.0 - 4.0 * s + 3.0 * s2;
    dH[2] = (6.0 * s - 6.0 * s2) * inv_a;
    dH[3] = -2.0 * s + 3.0 * s2;

    d2H[0] = (-6.0 + 12.0 * s) * inv_a2;
    d2H[1] = (-4.0 + 6.0 * s) * inv_a;
    d2H[2] = (6.0 - 12.0 * s) * inv_a2;
    d2H[3] = (-2.0 + 6.0 * s) * inv_a;
}

/* Fold oblique boundary corner DOFs: w_x = n_x * w_n, w_y = n_y * w_n (tangential slope = 0). */
static inline void gp_fold_oblique(double B[_Nonnull 4], double nx, double ny) {
    B[1] = nx * B[1] + ny * B[2];
    B[2] = 0.0;
}

static inline bool gp_domain_contains(const PSPGeneralPlateConfig *cfg, double x, double y) {
    const double lx = cfg->base.width_x_m;
    const double ly = cfg->base.length_y_m;
    if (x < -1e-12 || x > lx + 1e-12 || y < -1e-12 || y > ly + 1e-12) return false;
    if (cfg->contains_fn) {
        return cfg->contains_fn(x, y, cfg->contains_ctx);
    }
    return (x > 0.0 && x < lx && y > 0.0 && y < ly);
}

static inline double gp_thickness_at(const PSPGeneralPlateConfig *cfg, double x, double y) {
    if (cfg->thickness_fn) {
        return fmax(1.0e-4, cfg->thickness_fn(x, y, cfg->thickness_ctx));
    }
    const double nx = 2.0 * (x / cfg->base.width_x_m) - 1.0;
    const double ny = 2.0 * (y / cfg->base.length_y_m) - 1.0;
    const double r2 = gp_clampd(0.5 * (nx * nx + ny * ny), 0.0, 1.0);
    return fmax(1.0e-4, fma(cfg->base.edge_thickness_m - cfg->base.center_thickness_m, r2, cfg->base.center_thickness_m));
}

typedef struct {
    int32_t row, col;
    double k_val, m_val;
} GPTriplet;

typedef struct {
    GPTriplet * _Nullable data;
    size_t count;
    size_t cap;
} GPTripletVec;

typedef struct {
    int32_t count;
    int32_t dof[16];
    double weight[16];
} GPStencil;

struct PSPGeneralPlate {
    PSPPlateParamsSI si;
    double grain_angle_rad;
    double dt;
    double area_m2;
    double baffle_radius_m;
    double max_cert_residual;
    double air_density;
    double sound_speed;
    int32_t num_pins;
    int32_t num_zones;
    int32_t num_modes;
    int32_t num_dofs;
    int32_t vis_nx;
    int32_t vis_ny;

    /* Per-mode arrays [num_modes] */
    double * _Nullable mode_freq_hz;
    double * _Nullable omega_vac;
    double * _Nullable omega;
    double * _Nullable sigma;
    double * _Nullable rot_cos;
    double * _Nullable rot_sin;
    double * _Nullable u;
    double * _Nullable v;
    double * _Nullable air_mass_per_rho;
    double * _Nullable air_alpha_cur;
    double * _Nullable rayleigh_s2_ref;
    double * _Nullable rayleigh_k_ref;
    double * _Nullable rayleigh_ds2_dk;

    /* Coupling matrices */
    double * _Nullable phi_to_mode;        /* [num_pins * num_modes] */
    double * _Nullable slope_to_mode;      /* [num_pins * num_modes] */
    double * _Nullable mode_to_zone_area;  /* [num_zones * num_modes] */
    double * _Nullable zone_centers_xyz;   /* [num_zones * 3] */
    double * _Nullable pin_xy;             /* [num_pins * 2] */
    double * _Nullable pin_thickness_m;    /* [num_pins] */
    double * _Nullable pin_y_span_m;       /* [num_pins] */
    int32_t * _Nullable pin_zone;          /* [num_pins] */
    double * _Nullable gram_phi_sq;        /* [num_pins] */
    double * _Nullable gram_slope_sq;      /* [num_pins] */
    double * _Nullable gram_cross;         /* [num_pins] */
    float  * _Nullable vis_phi;            /* [vis_nx * vis_ny * num_modes] or NULL */

    /* RT-safe scratch buffers (allocated once at init, never in step) */
    double * _Nullable scratch_modal_f;    /* [32 * num_modes] */
    double * _Nullable scratch_modal_v;    /* [num_modes] */
    double * _Nullable scratch_modal_a;    /* [32 * num_modes] */
};

struct PSPPlateContinuum {
    int32_t num_pins;
    int32_t num_zones;
    int32_t num_poles;
    double dt;
    double f_cut_hz;
    double f_max_hz;

    int32_t * _Nullable pin_zone;          /* [P] */
    double * _Nullable omega;              /* [P * L] */
    double * _Nullable sigma;              /* [P * L] */
    double * _Nullable rot_cos;            /* [P * L] */
    double * _Nullable rot_sin;            /* [P * L] */
    double * _Nullable b0;                 /* [P * L] */
    double * _Nullable bslp;               /* [P * L] */
    double * _Nullable zone_area;          /* [P * L] */
    double * _Nullable gram_b0_sq;         /* [P] */
    double * _Nullable gram_bslp_sq;       /* [P] */
    double * _Nullable c_res_port0;        /* [P] */
    double * _Nullable c_res_slope;        /* [P] */

    double * _Nullable u0;                 /* [P * L] */
    double * _Nullable v0;                 /* [P * L] */
    double * _Nullable u1;                 /* [P * L] */
    double * _Nullable v1;                 /* [P * L] */
};

void gp_estimate_boundary_normal(const PSPGeneralPlateConfig *cfg, double x, double y,
                                 double ax, double ay,
                                 double *out_nx, double *out_ny);

void gp_rotated_Q(const PSPPlateParamsSI *si, double theta_rad, double Q[_Nonnull 3][3]);

bool gp_trip_push(GPTripletVec *vec, int32_t r, int32_t c, double kv, double mv);

bool gp_compress_csc(GPTripletVec *vec, int32_t n_free,
                     long * _Nullable * _Nonnull out_col_starts,
                     int * _Nullable * _Nonnull out_row_indices,
                     double * _Nullable * _Nonnull out_k_vals,
                     double * _Nullable * _Nonnull out_m_vals);

bool gp_assemble_beam_pt(double x, double y, double tx, double ty, double ds,
                         double EI, double GJ, double mu, double I_rot,
                         int32_t NX, int32_t NY, double ax, double ay,
                         const bool *elem_active, const int32_t *dof_map,
                         const double *node_nx, const double *node_ny,
                         GPTripletVec *trips);

void gp_build_stencil(double x, double y, bool is_slope, double sx_dir, double sy_dir,
                      int32_t NX, int32_t NY, double ax, double ay,
                      const bool *elem_active, const int32_t *dof_map,
                      const double *node_nx, const double *node_ny,
                      GPStencil *out);

double gp_rayleigh_s2(int32_t P, double k_wave, double k_baffle,
                      const double *dist_mat, const double *hx, const double *hy,
                      const double *psi, double *out_ds2_dk);

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_PLATE_GENERAL_PRIV_H */

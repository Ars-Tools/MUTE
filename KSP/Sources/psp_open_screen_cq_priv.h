//
//  psp_open_screen_cq_priv.h
//  MUTE — Internal SIMD & Tolerance-Driven Quadrature Structures for 3D Patch CQ-BEM
//
#ifndef MUTE_PSP_OPEN_SCREEN_CQ_PRIV_H
#define MUTE_PSP_OPEN_SCREEN_CQ_PRIV_H

#include <complex.h>
#include "psp_open_screen_cq.h"
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#pragma clang assume_nonnull begin

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define OSCQ_MAX_WORKERS        32L
#define OSCQ_MAX_GL_ORDER       10
#define OSCQ_GPU_GL_TABLE_LEN   ((OSCQ_MAX_GL_ORDER * (OSCQ_MAX_GL_ORDER + 1)) / 2)
#define OSCQ_GL_CACHE_MAX_ORDER 16
#define OSCQ_GL_TABLE_LEN       ((OSCQ_GL_CACHE_MAX_ORDER * (OSCQ_GL_CACHE_MAX_ORDER + 1)) / 2)
#define OSCQ_MAX_SINH_ORDER     16
#define OSCQ_MAX_DIAG_ORDER     24
#define OSCQ_MAX_1D_PTS         64
#define OSCQ_NEAR_RATIO_GATE    0.55
#define OSCQ_MIN_FIELD_DIST_M   0.01

static inline int32_t oscq_active_worker_count(int32_t max_tasks) {
    if (max_tasks <= 1) return 1;
    long const ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    long const hw = (ncpu > 1L) ? ncpu : 1L;
    long const capped = (hw > OSCQ_MAX_WORKERS) ? OSCQ_MAX_WORKERS : hw;
    return (max_tasks < (int32_t)capped) ? max_tasks : (int32_t)capped;
}

/// 4-wide NEON `simd_double4` full-range IEEE-754 `exp(x)` (`[-700, 700]`, `< 1e-14` relative error).
static SIMD_CFUNC simd_double4 oscq_exp_d4(simd_double4 x) {
    simd_double4 const xc = simd_clamp(x, (simd_double4)(-700.0), (simd_double4)700.0);
    const double inv_ln2 = 0x1.71547652b82fep+0;
    const double ln2_hi  = 0x1.62e42fefa0000p-1;
    const double ln2_lo  = 0x1.cf79abc9e3b3ap-40;

    simd_double4 const kd = rint(xc * inv_ln2);
    simd_long4 const ki = simd_long(kd);
    simd_double4 const r = fma(-kd, ln2_lo, fma(-kd, ln2_hi, xc));

    simd_double4 p = 1.0 / 39916800.0;
    p = fma(p, r, 1.0 / 3628800.0);
    p = fma(p, r, 1.0 / 362880.0);
    p = fma(p, r, 1.0 / 40320.0);
    p = fma(p, r, 1.0 / 5040.0);
    p = fma(p, r, 1.0 / 720.0);
    p = fma(p, r, 1.0 / 120.0);
    p = fma(p, r, 1.0 / 24.0);
    p = fma(p, r, 1.0 / 6.0);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);

    simd_long4 const exp_bits = (ki + 1023L) << 52;
    simd_double4 scale;
    memcpy(&scale, &exp_bits, sizeof(scale));
    return p * scale;
}

static inline void * _Nullable oscq_aligned_calloc32(size_t count, size_t elem_size) {
    size_t const total = count * elem_size;
    if (total == 0) return NULL;
    void *ptr = NULL;
    size_t const alloc_bytes = (total + 31u) & ~(size_t)31u;
    if (posix_memalign(&ptr, 32, alloc_bytes) != 0 || !ptr) return NULL;
    memset(ptr, 0, alloc_bytes);
    return ptr;
}

static inline double oscq_clampd(double x, double lo, double hi) {
    return simd_clamp(x, lo, hi);
}

static inline double oscq_smoothstep(double edge0, double edge1, double x) {
    double const t = oscq_clampd((x - edge0) / fmax(1.0e-9, edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

/// Evaluate 1st-order polar receiver sensitivity `G(theta) = (1 - p) + p * cos(theta)`
/// along `arrival_vec` pointing from receiver toward the incoming source/scatterer.
static inline double oscq_receiver_polar_gain(
    simd_double3 dir_unit,
    double polar,
    bool has_dir,
    simd_double3 arrival_vec
) {
    if (polar <= 1.0e-12) return 1.0;
    double const len2 = simd_length_squared(arrival_vec);
    if (!has_dir || len2 <= 1.0e-24) return 1.0 - polar;
    double const cos_th = oscq_clampd(simd_dot(dir_unit, arrival_vec) / sqrt(len2), -1.0, 1.0);
    return fma(polar, cos_th, 1.0 - polar);
}

static SIMD_CFUNC simd_double4 oscq_sin_cw_d4(simd_double4 x) {
    const double inv_pi = 0x1.45f306dc9c883p-2;
    const double pi_1   = 0x1.921fb50000000p+1;
    const double pi_2   = 0x1.110b460000000p-25;
    const double pi_3   = 0x1.1a62633145c07p-53;

    simd_double4 const kd = rint(x * inv_pi);
    simd_long4 const ki = simd_long(kd);
    simd_double4 const r = fma(-kd, pi_3, fma(-kd, pi_2, fma(-kd, pi_1, x)));
    simd_double4 const r2 = r * r;
    simd_double4 const r4 = r2 * r2;

    simd_double4 const e0 = fma(r2,  1.0 / 120.0,            -1.0 / 6.0);
    simd_double4 const e1 = fma(r2,  1.0 / 362880.0,         -1.0 / 5040.0);
    simd_double4 const e2 = fma(r2,  1.0 / 6227020800.0,     -1.0 / 39916800.0);
    simd_double4 const e3 = fma(r2,  1.0 / 355687428096000.0, -1.0 / 1307674368000.0);
    simd_double4 const p01 = fma(r4, e1, e0);
    simd_double4 const p23 = fma(r4, fma(r4, -1.0 / 121645100408832000.0, e3), e2);
    simd_double4 const sp = fma(r4 * r4, p23, p01);
    simd_double4 const sr = fma(r * r2, sp, r);
    return simd_select(sr, -sr, ((ki & 1L) != 0L));
}

static SIMD_CFUNC simd_double4 oscq_sinc1_d4(simd_double4 x) {
    simd_double4 const sx = oscq_sin_cw_d4(x);
    simd_long4 const nzx = (simd_abs(x) > 1.0e-8);
    simd_double4 const num_x = simd_select(fma(x * x, -1.0 / 6.0, 1.0), sx, nzx);
    simd_double4 const den_x = simd_select((simd_double4)1.0, x, nzx);
    return num_x / den_x;
}

static SIMD_CFUNC simd_double4 oscq_sinc2_d4(simd_double4 x, simd_double4 y) {
    return oscq_sinc1_d4(x) * oscq_sinc1_d4(y);
}

static inline __attribute__((__always_inline__)) void oscq_sincos_d4(
    simd_double4 x,
    simd_double4 * _Nonnull restrict out_sin,
    simd_double4 * _Nonnull restrict out_cos
) {
    const double inv_pio2 = 0x1.45f306dc9c883p-1;
    const double pio2_1   = 0x1.921fb50000000p+0;
    const double pio2_2   = 0x1.110b460000000p-26;
    const double pio2_3   = 0x1.1a62633145c07p-54;

    simd_double4 const kd = rint(x * inv_pio2);
    simd_long4 const ki = simd_long(kd);
    simd_double4 const r = fma(-kd, pio2_3, fma(-kd, pio2_2, fma(-kd, pio2_1, x)));
    simd_double4 const r2 = r * r;
    simd_double4 const r4 = r2 * r2;

    simd_double4 const s01 = fma(r4, fma(r2,  1.0 / 362880.0,     -1.0 / 5040.0),
                                     fma(r2,  1.0 / 120.0,        -1.0 / 6.0));
    simd_double4 const s23 = fma(r4, -1.0 / 1307674368000.0,
                                     fma(r2,  1.0 / 6227020800.0, -1.0 / 39916800.0));
    simd_double4 const sr = fma(r * r2, fma(r4 * r4, s23, s01), r);

    simd_double4 const c01 = fma(r4, fma(r2,  1.0 / 40320.0,      -1.0 / 720.0),
                                     fma(r2,  1.0 / 24.0,         -0.5));
    simd_double4 const c23 = fma(r4, fma(r2,  1.0 / 20922789888000.0, -1.0 / 87178291200.0),
                                     fma(r2,  1.0 / 479001600.0,      -1.0 / 3628800.0));
    simd_double4 const cr = fma(r2, fma(r4 * r4, c23, c01), 1.0);

    simd_long4 const swap_m = ((ki & 1L) != 0L);
    simd_double4 const sn0 = simd_select(sr, cr, swap_m);
    simd_double4 const cs0 = simd_select(cr, sr, swap_m);

    *out_sin = simd_select(sn0, -sn0, ((ki & 2L) != 0L));
    *out_cos = simd_select(cs0, -cs0, (((ki + 1L) & 2L) != 0L));
}

/// Planar 3- or 4-vertex patch in canonical tangent frame & bilinear coordinates.
typedef struct {
    simd_double3 pos;         ///< Exact area-weighted planar centroid
    simd_double3 tx;          ///< Principal unit tangent axis u
    simd_double3 ty;          ///< Principal unit tangent axis v (`n x tx`)
    simd_double3 n;           ///< Unit normal (+n shadow, -n inner reflective)
    simd_double3 poly_v[4];   ///< CCW 3D planar vertices (`0..vertex_count-1`)
    double bx[4];             ///< Bilinear corner u-coordinates relative to `pos` (`bx[3]=bx[2]` for triangle)
    double by[4];             ///< Bilinear corner v-coordinates relative to `pos` (`by[3]=by[2]` for triangle)
    double lu;                ///< Principal span along u [m]
    double lv;                ///< Principal span along v [m]
    double area;              ///< Exact polygon area [m^2]
    double compliance;        ///< Mass-law compliance [1/m]
    double inner_gate;        ///< [0..1] gate for `H_refl`
    double stat_diag;         ///< Exact Hadamard boundary finite-part `A_ii^stat`
    double lin_cx;            ///< Non-centrosymmetric linear-phase CPV integral coeff along tx
    double lin_cy;            ///< Non-centrosymmetric linear-phase CPV integral coeff along ty
    int32_t vertex_count;     ///< 3 or 4
    bool is_rect;             ///< True if exact axis-aligned rectangle `[-lu/2, lu/2] x [-lv/2, lv/2]`
    bool is_centrosym;        ///< True if 4-gon is centrosymmetric `p_{m+2} = -p_m` (exact 2x diagonal folding)
} OSCQPatch3D;

/// CSR near-singular pair metadata (`d < OSCQ_NEAR_RATIO_GATE * max(lu, lv)`).
typedef struct {
    int32_t row;
    int32_t col;
    int32_t offset;           ///< Start index in `near_*_v` `simd_double4` pools
    int32_t vec4_count;       ///< Number of `simd_double4` vectors for 3-window Sinh+GL rule
    int32_t filon_offset;     ///< Start index in `near_*_v` for 4x4 contiguous Filon-Midpoint rule (`4` vec4s)
    double k_res;             ///< True spectral resolution wavenumber `min(1.35*(nu-1)/lu, 1.35*(nv-1)/lv)`
} OSCQNearPairMeta;

/// Per-(source, receiver, patch) radiation quadrature slice metadata.
typedef struct {
    int32_t offset;           ///< Start index in `rad_*_v` `simd_double4` pools
    int32_t vec4_count;       ///< Number of `simd_double4` vectors
    double inner_weight;      ///< Specular inner-face reflection split weight in `[0, 1]`
    double max_r_tot;         ///< Maximum `R_s + R_m` across quadrature points [m]
    double kcap_u;            ///< Spectral GL/Sinh resolution limit along u
    double kcap_v;            ///< Spectral GL/Sinh resolution limit along v
} OSCQRadSlice;

typedef struct {
    double omega_cross;       ///< P0 patch Nyquist crossover `2.2 * c0 / sqrt(area_hit)` [rad/s] (0 = unoccluded)
    double omega_mass;        ///< Panel mass-law cutoff `2 * c0 * compliance / |cos_inc|` [rad/s] (0 = rigid)
    double detour_m;          ///< Minimum Fermat detour around exterior screen boundary `dR_edge >= 0` [m]
    double detour_damp;       ///< Base `exp(-k_imag_neg * detour_m)`
    double spread_ratio;      ///< `R_dir / (R_dir + detour_m)` along diffracted path (`0` if closed surface)
    double shadow_blend;      ///< Smooth `[0..1]` transition across `5 mm` exterior rim seam
    double rim_rx_gain;       ///< 1st-order directional receiver gain along Fermat rim arrival ray (`1.0` when omni)
} OSCQDirectShadowZM;

struct PSPOpenScreenCQPlan {
    double fs;
    int32_t fir_len;
    int32_t n_bins;
    vDSP_Length fft_log2n;
    double c0;
    double rho0;
    double sigma_lap;
    double cq_rho;
    double k_imag_neg;
    double k_max_real;
    double k_near_build;
    double quad_tol;
    double neg_ln_tol;
    double advance_sec;
    double baffle_cutoff_rad_s;
    double enclosure_closed_w;
    double enclosure_cutoff_rad_s;
    double enclosure_lp_scale;
    int32_t rad_quad_order;
    int32_t cq_bdf2_oversample;

    int32_t panel_count;
    int32_t panel_vec4;
    int32_t panel_pad;
    int32_t mask_words;
    int32_t source_count;
    int32_t receiver_count;
    int32_t active_bin_count;
    int32_t total_near;
    int32_t far_pair_count;

    /// Cached 1D `[-1, 1]` Gauss-Legendre tables for orders `1 .. OSCQ_GL_CACHE_MAX_ORDER` (`offset = n*(n-1)/2`).
    double gl_nodes[OSCQ_GL_TABLE_LEN];
    double gl_weights[OSCQ_GL_TABLE_LEN];

    OSCQPatch3D * _Nullable patches;
    simd_double3 * _Nullable sources;
    simd_double3 * _Nullable receivers;
    simd_double3 * _Nullable receiver_dirs;
    double * _Nullable receiver_polars;
    double * _Nullable rx_dir_gain_zm;

    int32_t * _Nullable active_bins;
    double * _Nullable active_k_real;
    double * _Nullable active_k_imag_neg;
    DSPDoubleComplex * _Nullable active_aa_win;

    double * _Nullable R_pz;
    double * _Nullable exp_pos_ki_pz;
    double * _Nullable exp_neg_ki_pz;
    double * _Nullable g_inc_x;
    double * _Nullable g_inc_y;

    double * _Nullable dR_rim;
    double * _Nullable R_dir_zm;
    double * _Nullable p_free_amp_zm;
    double * _Nullable rim_damp_zm;
    double * _Nullable max_r_lid;
    OSCQDirectShadowZM * _Nullable shadow_zm;

    /// Diagonal Duffy + JohnstonSinh quadrature pool (`diag_total_vec4` elements).
    int32_t diag_total_vec4;
    int32_t * _Nullable diag_offset;
    int32_t * _Nullable diag_vec4;
    simd_double4 * _Nullable diag_ux_v;
    simd_double4 * _Nullable diag_uy_v;
    simd_double4 * _Nullable diag_r_v;
    simd_double4 * _Nullable diag_w_v;
    simd_double4 * _Nullable diag_exp_neg_ki_v;

    /// Patch-averaged incident RHS quadrature pool (`rhs_total_vec4` elements, indexed by `z * N + i`).
    int32_t rhs_total_vec4;
    int32_t * _Nullable rhs_offset;
    int32_t * _Nullable rhs_vec4;
    simd_double4 * _Nullable rhs_r_v;
    simd_double4 * _Nullable rhs_w_damp_v;

    /// CSR near-singular pair table (`row`-sorted, `near_row_start` of length `N + 1`) + GPU exclusion bitmask.
    uint32_t * _Nullable near_mask_u32;
    int32_t * _Nullable near_row_start;
    OSCQNearPairMeta * _Nullable near_pairs;
    int32_t near_total_vec4;
    simd_double4 * _Nullable near_r_v;
    simd_double4 * _Nullable near_w_stat_v;
    simd_double4 * _Nullable near_c0_v;
    simd_double4 * _Nullable near_rn_r2_v;
    simd_double4 * _Nullable near_du_v;
    simd_double4 * _Nullable near_dv_v;
    simd_double4 * _Nullable near_hdu_v;
    simd_double4 * _Nullable near_hdv_v;
    simd_double4 * _Nullable near_gxr_v;
    simd_double4 * _Nullable near_gyr_v;

    /// Radiation 2D JohnstonSinh/GL quadrature pool (`rad_total_vec4` elements, indexed by `(z * M + m) * N + e`).
    int32_t rad_total_vec4;
    OSCQRadSlice * _Nullable rad_slices;
    simd_double4 * _Nullable rad_r_tot_v;
    simd_double4 * _Nullable rad_r_mic_v;
    simd_double4 * _Nullable rad_rm_re_v;
    simd_double4 * _Nullable rad_gx_sub_v;
    simd_double4 * _Nullable rad_gy_sub_v;
    simd_double4 * _Nullable rad_base_damped_v;
};

typedef struct {
    double _Complex * _Nullable A;
    double _Complex * _Nullable x;
    double _Complex * _Nullable r;
    double _Complex * _Nullable w;
    double _Complex * _Nullable V;
    double _Complex * _Nullable Z_basis;
    double _Complex * _Nullable H;
    double _Complex * _Nullable dh;
    double _Complex * _Nullable g;
    double _Complex * _Nullable sn;
    double * _Nullable cs;
    __LAPACK_int * _Nullable ipiv;
} OSCQAssembledGMRESSpace;

struct PSPOpenScreenCQBatchWorkspace {
    int32_t max_batch_bins;
    int32_t source_count;
    int32_t panel_count;
    int32_t panel_pad;
    int32_t total_near;
    size_t near_cap;
    int32_t max_gmres_m;
    int32_t worker_count;
    /// Assembled `fp64` scaled near-pair couplings `A_near_hat[sys * total_near + p_idx]`.
    DSPDoubleComplex * _Nullable near_hat_values;
    /// Per-worker scratch (`worker_count * panel_pad`) for zero-allocation batch preparation.
    double * _Nullable worker_sin_pz;
    double * _Nullable worker_cos_pz;
    /// Pre-allocated per-worker GMRES/LU buffers (`N <= 256`) for zero-allocation assembled solves.
    OSCQAssembledGMRESSpace gmres_workers[OSCQ_MAX_WORKERS];
};

/* ========================================================================= *
 *  Internal Geometry & Quadrature Builders (`psp_open_screen_cq_quad.c`)
 * ========================================================================= */

PSPGaussLegendreRuleHook _Nullable oscq_resolve_gl_hook(void);
PSPJohnstonSinh1DMapHook _Nullable oscq_resolve_sinh_hook(void);

bool oscq_init_patch(const PSPOpenScreenPatch3D *src, OSCQPatch3D *out_patch);

/// Evaluate bilinear position `y(xi, eta)` (relative to `patch->pos` in 2D `(u, v)` and 3D) and Jacobian `J(xi, eta)`.
static inline void oscq_patch_eval_bilinear(
    const OSCQPatch3D *pan,
    double xi,
    double eta,
    double * _Nonnull out_u,
    double * _Nonnull out_v,
    double * _Nonnull out_jac,
    simd_double3 * _Nonnull out_du_xi,
    simd_double3 * _Nonnull out_dv_eta
) {
    double const mx = 0.5 * (1.0 - xi), px = 0.5 * (1.0 + xi);
    double const my = 0.5 * (1.0 - eta), py = 0.5 * (1.0 + eta);
    double const n0 = mx * my, n1 = px * my, n2 = px * py, n3 = mx * py;

    double const u = n0 * pan->bx[0] + n1 * pan->bx[1] + n2 * pan->bx[2] + n3 * pan->bx[3];
    double const v = n0 * pan->by[0] + n1 * pan->by[1] + n2 * pan->by[2] + n3 * pan->by[3];

    double const dux = 0.5 * (my * (pan->bx[1] - pan->bx[0]) + py * (pan->bx[2] - pan->bx[3]));
    double const dvx = 0.5 * (my * (pan->by[1] - pan->by[0]) + py * (pan->by[2] - pan->by[3]));
    double const duy = 0.5 * (mx * (pan->bx[3] - pan->bx[0]) + px * (pan->bx[2] - pan->bx[1]));
    double const dvy = 0.5 * (mx * (pan->by[3] - pan->by[0]) + px * (pan->by[2] - pan->by[1]));

    *out_u = u;
    *out_v = v;
    *out_jac = fmax(0.0, dux * dvy - duy * dvx);
    *out_du_xi = dux * pan->tx + dvx * pan->ty;
    *out_dv_eta = duy * pan->tx + dvy * pan->ty;
}

/// Shortest 3D distance `d = dist(pt, patch)` and corresponding bilinear coordinates `(xi0, eta0) in [-1, 1]^2`.
double oscq_patch_point_distance(
    const OSCQPatch3D *pan,
    simd_double3 pt,
    double * _Nullable out_xi0,
    double * _Nullable out_eta0
);

/// Populate cached 1D Gauss-Legendre tables for orders `1 .. OSCQ_GL_CACHE_MAX_ORDER`.
bool oscq_populate_gl_cache(double gl_nodes[_Nonnull OSCQ_GL_TABLE_LEN],
                            double gl_weights[_Nonnull OSCQ_GL_TABLE_LEN]);

/// Build a 3-window `[left GL] + [center JohnstonSinh] + [right GL]` 1D quadrature rule on `[a_lo, a_hi]`
/// when `phys_dist < 0.5 * phys_span`, or a single polynomial Gauss-Legendre rule otherwise.
int32_t oscq_build_1d_windowed_rule(
    PSPJohnstonSinh1DMapHook _Nullable sinh_hook,
    const double gl_nodes_cache[_Nonnull OSCQ_GL_TABLE_LEN],
    const double gl_weights_cache[_Nonnull OSCQ_GL_TABLE_LEN],
    double a_lo,
    double a_hi,
    double phys_dist,
    double phys_span,
    double center_ref,
    double neg_ln_tol,
    double k_eff,
    int32_t max_wing_gl,
    double * _Nullable out_nodes,
    double * _Nullable out_weights
);

/// Select polynomial Gauss-Legendre order `n in [1, OSCQ_MAX_GL_ORDER]` on a non-singular axis (`d >= 0.5 * span`).
static inline int32_t oscq_select_gl_axis_order(
    double dist,
    double span,
    double neg_ln_tol,
    double k_eff
) {
    double const safe_span = fmax(1.0e-9, span);
    double const ratio2 = (2.0 * fmax(1.0e-9, dist)) / safe_span;
    double const denom = 2.0 * asinh(ratio2);
    int32_t const n_bern = (denom > 1.0e-9) ? (int32_t)ceil(neg_ln_tol / denom) : OSCQ_MAX_GL_ORDER;
    double const kl = fmax(0.0, k_eff) * safe_span;
    double const eps_tol = exp(-neg_ln_tol);
    int32_t const n_osc = (kl * kl <= 24.0 * eps_tol)
        ? 1
        : (int32_t)ceil(0.6795704571147613 * kl + 1.0);
    int32_t n = (n_bern > n_osc) ? n_bern : n_osc;
    if (n < 1) n = 1;
    if (n > OSCQ_MAX_GL_ORDER) n = OSCQ_MAX_GL_ORDER;
    return n;
}

bool oscq_gmres_space_init(OSCQAssembledGMRESSpace *sp, int32_t N, int32_t m);
void oscq_gmres_space_free(OSCQAssembledGMRESSpace *sp);

bool oscq_build_diag_pools(PSPOpenScreenCQPlan *p);
bool oscq_build_rhs_and_near_pools(PSPOpenScreenCQPlan *p);
bool oscq_build_radiation_pools(PSPOpenScreenCQPlan *p);

double _Complex oscq_eval_diag_patch_zone(
    const PSPOpenScreenCQPlan *p,
    int32_t col,
    double k_real,
    double k_imag_neg,
    double gx,
    double gy
);

/// Evaluate off-diagonal `(row, col)` coupling on smooth GL region (`d >= OSCQ_NEAR_RATIO_GATE * max(lu, lv)`) in `fp64`
/// using the exact same `(n_u, n_v)` rule as `BEM3D.metal` (returning unscaled `A_raw[row, col]`).
double _Complex oscq_eval_smooth_pair_raw(
    const OSCQPatch3D *pr,
    const OSCQPatch3D *pc,
    const double gl_nodes[_Nonnull OSCQ_GL_TABLE_LEN],
    const double gl_weights[_Nonnull OSCQ_GL_TABLE_LEN],
    double neg_ln_tol,
    double k_real,
    double k_imag_neg,
    double gx_c,
    double gy_c
);

/// Evaluate near-singular CSR pair `np` (`A_raw[row, col]`) at `(k_real, k_imag_neg, gx_c, gy_c)` in `fp64`.
double _Complex oscq_eval_near_pair_raw(
    const PSPOpenScreenCQPlan *p,
    const OSCQNearPairMeta *np,
    double k_real,
    double k_imag_neg,
    double gx_c,
    double gy_c
);

/// Evaluate patch-averaged incident RHS `rhs_tilde[col]` for source `z` at `(k_real, k_imag_neg)`.
double _Complex oscq_eval_rhs_patch_zone(
    const PSPOpenScreenCQPlan *p,
    int32_t z,
    int32_t col,
    double k_real,
    double k_imag_neg
);

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_OPEN_SCREEN_CQ_PRIV_H */

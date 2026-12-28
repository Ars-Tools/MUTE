//
//  psp_open_screen_cq_priv.h
//  MUTE — Internal SIMD & Precomputed Geometry Structures for Phase-Extracted 3D Panel CQ-BEM
//
#ifndef MUTE_PSP_OPEN_SCREEN_CQ_PRIV_H
#define MUTE_PSP_OPEN_SCREEN_CQ_PRIV_H

#include <complex.h>
#include "psp_open_screen_cq.h"
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define OSCQ_MAX_WORKERS   4L
#define OSCQ_GL2D_ORDER    5
#define OSCQ_GL2D_PTS      (OSCQ_GL2D_ORDER * OSCQ_GL2D_ORDER)
#define OSCQ_GL2D_VEC4     ((OSCQ_GL2D_PTS + 3) / 4)
#define OSCQ_DIAG_GL_ORDER 12
#define OSCQ_DIAG_VEC4     (OSCQ_DIAG_GL_ORDER / 4)
#define OSCQ_SUB_NX        3
#define OSCQ_SUB_NY        3
#define OSCQ_SUB_PTS       (OSCQ_SUB_NX * OSCQ_SUB_NY)
#define OSCQ_SUB_VEC4      ((OSCQ_SUB_PTS + 3) / 4)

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

static SIMD_CFUNC __attribute__((__unused__)) simd_double4 oscq_sinc2_d4(simd_double4 x, simd_double4 y) {
    simd_double4 const sx = oscq_sin_cw_d4(x);
    simd_double4 const sy = oscq_sin_cw_d4(y);
    simd_long4 const nzx = (simd_abs(x) > 1.0e-8);
    simd_long4 const nzy = (simd_abs(y) > 1.0e-8);
    simd_double4 const num_x = simd_select(fma(x * x, -1.0 / 6.0, 1.0), sx, nzx);
    simd_double4 const den_x = simd_select((simd_double4)1.0, x, nzx);
    simd_double4 const num_y = simd_select(fma(y * y, -1.0 / 6.0, 1.0), sy, nzy);
    simd_double4 const den_y = simd_select((simd_double4)1.0, y, nzy);
    return (num_x * num_y) / (den_x * den_y);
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

static inline double _Complex oscq_exact_oblique_disk_diag(
    double _Complex k_c,
    double k_real,
    double s_inc,
    double a_eq,
    double _Complex exp_neg_ikc_a,
    const double r_pts[_Nonnull OSCQ_DIAG_GL_ORDER],
    const simd_double4 w_exp_re_v[_Nonnull OSCQ_DIAG_VEC4],
    const simd_double4 w_exp_im_v[_Nonnull OSCQ_DIAG_VEC4]
) {
    double const s_w = k_real * s_inc;
    double _Complex const term_bdy =
        -j0(s_w * a_eq) * exp_neg_ikc_a / (2.0 * a_eq) - 0.5 * I * k_c;

    if (s_w * a_eq < 1.0e-9) {
        return term_bdy;
    }

    double kern_s[OSCQ_DIAG_GL_ORDER] __attribute__((aligned(32)));
    for (int q = 0; q < OSCQ_DIAG_GL_ORDER; q++) {
        double const r = r_pts[q];
        double const sr = s_w * r;
        kern_s[q] = (sr > 1.0e-8) ? (s_w * j1(sr) / r) : (0.5 * s_w * s_w);
    }

    const simd_double4 *kern_v = (const simd_double4 *)kern_s;
    simd_double4 acc_re = 0.0;
    simd_double4 acc_im = 0.0;
    for (int b = 0; b < OSCQ_DIAG_VEC4; b++) {
        acc_re += kern_v[b] * w_exp_re_v[b];
        acc_im += kern_v[b] * w_exp_im_v[b];
    }
    double _Complex const integ = simd_reduce_add(acc_re) + I * simd_reduce_add(acc_im);
    return term_bdy - 0.5 * integ;
}

typedef struct {
    simd_double3 pos;
    simd_double3 tx;
    simd_double3 ty;
    simd_double3 n;
    double ax;
    double ay;
    double area;
    double a_eq;
    double compliance;
    double inner_gate;
    double near_thresh;
} OSCQPanel3D;

typedef struct __attribute__((aligned(32))) {
    simd_double4 r_tot_v[OSCQ_GL2D_VEC4];
    simd_double4 r_mic_v[OSCQ_GL2D_VEC4];
    simd_double4 rm_re_v[OSCQ_GL2D_VEC4];
    simd_double4 gx_sub_v[OSCQ_GL2D_VEC4];
    simd_double4 gy_sub_v[OSCQ_GL2D_VEC4];
    simd_double4 base_damped_v[OSCQ_GL2D_VEC4];
    double inner_weight;
    double max_r_tot;
} OSCQRadQuad;

typedef struct __attribute__((aligned(32))) {
    int32_t row;
    simd_double4 r_v[OSCQ_SUB_VEC4];
    simd_double4 w_static_v[OSCQ_SUB_VEC4];
    simd_double4 c0_v[OSCQ_SUB_VEC4];
    simd_double4 rn_v[OSCQ_SUB_VEC4];
    simd_double4 hax_gxr_v[OSCQ_SUB_VEC4];
    simd_double4 hay_gyr_v[OSCQ_SUB_VEC4];
} OSCQNearPairSIMD;

struct PSPOpenScreenCQPlan {
    double fs;
    int32_t fir_len;
    int32_t n_bins;
    vDSP_Length fft_log2n;
    double c0;
    double rho0;
    double sigma_lap;
    double k_imag_neg;
    double advance_sec;
    double baffle_cutoff_rad_s;
    double enclosure_closed_w;
    double enclosure_cutoff_rad_s;
    double enclosure_lp_scale;

    int32_t panel_count;
    int32_t panel_vec4;
    int32_t panel_pad;
    int32_t source_count;
    int32_t receiver_count;
    int32_t active_bin_count;
    int32_t total_near;

    OSCQPanel3D * _Nullable panels;
    simd_double3 * _Nullable sources;
    simd_double3 * _Nullable receivers;

    int32_t * _Nullable active_bins;
    double * _Nullable active_k_real;
    double * _Nullable active_aa_win;

    double * _Nullable R_pz;
    double * _Nullable exp_pos_ki_pz;
    double * _Nullable exp_neg_ki_pz;
    double * _Nullable rn_pz;
    double * _Nullable g_inc_x;
    double * _Nullable g_inc_y;
    double * _Nullable sin_inc;

    double * _Nullable dR_rim;
    double * _Nullable R_dir_zm;
    double * _Nullable p_free_amp_zm;
    double * _Nullable rim_damp_zm;
    double * _Nullable max_r_lid;

    OSCQRadQuad * _Nullable rad_quad;

    double * _Nullable diag_r;
    simd_double4 * _Nullable diag_w_damp_v;
    double * _Nullable diag_exp_neg_kia;

    OSCQNearPairSIMD * _Nullable near_pairs;
    int32_t * _Nullable near_start;
    int32_t * _Nullable near_count;
    int32_t * _Nullable far_count;
    int32_t * _Nullable far_rows;
    simd_double4 * _Nullable far_hax_gxr_v;
    simd_double4 * _Nullable far_hay_gyr_v;
    simd_double4 * _Nullable col_sub_u_v;
    simd_double4 * _Nullable col_sub_v_v;
    simd_double4 * _Nullable base_R_v;
    simd_double4 * _Nullable base_w_stat_v;
    simd_double4 * _Nullable base_c0_v;
    simd_double4 * _Nullable base_rn_v;
};

#endif /* MUTE_PSP_OPEN_SCREEN_CQ_PRIV_H */

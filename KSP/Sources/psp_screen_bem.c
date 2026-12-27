//
//  psp_screen_bem.c
//  MUTE — 3D Open-Space Complex-Frequency Helmholtz BEM & Zero-Latency Partitioned N-Mic Convolver
//
#include <complex.h>
#include "psp_screen_bem.h"
#include "gl_quadrature.h"
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Upper bound on concurrent BEM frequency-bin workers (off-thread staging only). */
#define PSP_BEM_MAX_BIN_WORKERS 4L
#include <dispatch/dispatch.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define PSP_BEM_GL2D_ORDER 5
#define PSP_BEM_GL2D_PTS (PSP_BEM_GL2D_ORDER * PSP_BEM_GL2D_ORDER)
#define PSP_BEM_GL2D_VEC4 ((PSP_BEM_GL2D_PTS + 3) / 4)
#define PSP_BEM_DIAG_GL_ORDER 12
#define PSP_BEM_DIAG_VEC4 (PSP_BEM_DIAG_GL_ORDER / 4)
#define PSP_BEM_PANEL_VEC4 ((PSP_BEM_NUM_PANELS + 3) / 4)
#define PSP_BEM_PANEL_PAD (PSP_BEM_PANEL_VEC4 * 4)

/* 1-ULP call-free NEON Estrin SIMD _simd_sinc & sincos overloads (|x| <= 2^20) extending
 * Apple <simd/quaternion.h> scalar _simd_sinc(double) across contiguous SIMD vector tiles
 * with zero function calls (keeping all 32 128-bit NEON q-registers un-clobbered) and zero 0/0 NaNs. */
static SIMD_CFUNC __attribute__((__unused__)) simd_double2 _simd_sinc(simd_double2 x) {
    const double inv_pi = 0x1.45f306dc9c883p-2;
    const double pi_1   = 0x1.921fb50000000p+1;
    const double pi_2   = 0x1.110b460000000p-25;
    const double pi_3   = 0x1.1a62633145c07p-53;

    simd_double2 const kd = rint(x * inv_pi);
    simd_long2 const ki = simd_long(kd);
    simd_double2 const r = fma(-kd, pi_3, fma(-kd, pi_2, fma(-kd, pi_1, x)));
    simd_double2 const r2 = r * r;
    simd_double2 const r4 = r2 * r2;

    simd_double2 const e0 = fma(r2,  1.0 / 120.0,            -1.0 / 6.0);
    simd_double2 const e1 = fma(r2,  1.0 / 362880.0,         -1.0 / 5040.0);
    simd_double2 const e2 = fma(r2,  1.0 / 6227020800.0,     -1.0 / 39916800.0);
    simd_double2 const e3 = fma(r2,  1.0 / 355687428096000.0, -1.0 / 1307674368000.0);
    simd_double2 const p01 = fma(r4, e1, e0);
    simd_double2 const p23 = fma(r4, fma(r4, -1.0 / 121645100408832000.0, e3), e2);
    simd_double2 const sp = fma(r4 * r4, p23, p01);
    simd_double2 const sr = fma(r * r2, sp, r);
    simd_double2 const sx = simd_select(sr, -sr, ((ki & 1L) != 0L));

    simd_long2 const nz = (simd_abs(x) > 1.0e-8);
    simd_double2 const xs = simd_select((simd_double2)1.0, x, nz);
    return simd_select(fma(x * x, -1.0 / 6.0, 1.0), sx / xs, nz);
}

/* Cody–Waite reduced Estrin sine shared by `_simd_sinc` and `_simd_sinc2` (|x| <= 2^20). */
static SIMD_CFUNC simd_double4 psp_simd_sin_cw_d4(simd_double4 x) {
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

static SIMD_CFUNC __attribute__((__unused__)) simd_double4 _simd_sinc(simd_double4 x) {
    simd_double4 const sx = psp_simd_sin_cw_d4(x);
    simd_long4 const nz = (simd_abs(x) > 1.0e-8);
    simd_double4 const xs = simd_select((simd_double4)1.0, x, nz);
    return simd_select(fma(x * x, -1.0 / 6.0, 1.0), sx / xs, nz);
}

/* Separable sinc(x) sinc(y) with one division. Masks are per axis, so a zero projected gradient
 * on one axis (symmetric panels) still gives exactly 1 * sin(y) / y. */
static SIMD_CFUNC __attribute__((__unused__)) simd_double4 _simd_sinc2(simd_double4 x, simd_double4 y) {
    simd_double4 const sx = psp_simd_sin_cw_d4(x);
    simd_double4 const sy = psp_simd_sin_cw_d4(y);
    simd_long4 const nzx = (simd_abs(x) > 1.0e-8);
    simd_long4 const nzy = (simd_abs(y) > 1.0e-8);
    simd_double4 const num_x = simd_select(fma(x * x, -1.0 / 6.0, 1.0), sx, nzx);
    simd_double4 const den_x = simd_select((simd_double4)1.0, x, nzx);
    simd_double4 const num_y = simd_select(fma(y * y, -1.0 / 6.0, 1.0), sy, nzy);
    simd_double4 const den_y = simd_select((simd_double4)1.0, y, nzy);
    return (num_x * num_y) / (den_x * den_y);
}

static SIMD_CFUNC __attribute__((__unused__)) simd_double8 _simd_sinc(simd_double8 x) {
    return simd_make_double8(_simd_sinc(x.lo), _simd_sinc(x.hi));
}

static inline __attribute__((__always_inline__)) void psp_simd_sincos_d4(simd_double4 x,
                                                                         simd_double4 * restrict out_sin,
                                                                         simd_double4 * restrict out_cos) {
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

static inline void *aligned_calloc32(size_t count, size_t elem_size) {
    size_t const total = count * elem_size;
    if (total == 0) return NULL;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 32, (total + 31u) & ~(size_t)31u) != 0 || !ptr) {
        return NULL;
    }
    memset(ptr, 0, total);
    return ptr;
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
} BEMPanel3D;

typedef struct __attribute__((aligned(32))) {
    simd_double4 r_tot_v[PSP_BEM_GL2D_VEC4];
    simd_double4 r_mic_v[PSP_BEM_GL2D_VEC4];
    simd_double4 rm_re_v[PSP_BEM_GL2D_VEC4];
    simd_double4 gx_sub_v[PSP_BEM_GL2D_VEC4];
    simd_double4 gy_sub_v[PSP_BEM_GL2D_VEC4];
    simd_double4 base_damped_v[PSP_BEM_GL2D_VEC4];
    double inner_weight;
    double max_r_tot;
} PrecompRadQuad;

static inline double clampd(double x, double lo, double hi) {
    return simd_clamp(x, lo, hi);
}

static inline double smoothstep_d(double edge0, double edge1, double x) {
    double const t = clampd((x - edge0) / fmax(1.0e-9, edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

static inline int32_t clamp_mics(int32_t n) {
    return n < 1 ? 1 : (n > PSP_BEM_MAX_MICS ? PSP_BEM_MAX_MICS : n);
}

static inline int32_t clamp_zones(int32_t z) {
    return z < 1 ? 1 : (z > PSP_BEM_MAX_ZONES ? PSP_BEM_MAX_ZONES : z);
}

static inline vDSP_Length select_fir_log2n(double fs) {
    if (fs <= 52000.0) return 10; /* 1024 taps (~21.3 ms @ 48 kHz) */
    if (fs <= 104000.0) return 11; /* 2048 taps (~21.3 ms @ 96 kHz) */
    return 12; /* 4096 taps (~21.3 ms @ 192 kHz) */
}

static inline void compute_fir_support(const double *fir, int32_t L, int32_t *out_off, int32_t *out_len) {
    int32_t k0 = 0;
    while (k0 < L && fir[k0] == 0.0) k0++;
    if (k0 >= L) {
        *out_off = 0;
        *out_len = 0;
        return;
    }
    int32_t k1 = L - 1;
    while (k1 > k0 && fir[k1] == 0.0) k1--;
    *out_off = k0;
    *out_len = k1 - k0 + 1;
}

static void map_sinh_1d_gl5(const double *gl_t,
                            const double *gl_w,
                            double lo, double hi,
                            double u0, double b_raw,
                            double out_u[PSP_BEM_GL2D_ORDER],
                            double out_w[PSP_BEM_GL2D_ORDER]) {
    double const b = fmax(1.0e-3, b_raw);
    double const eta_lo = asinh((lo - u0) / b);
    double const eta_hi = asinh((hi - u0) / b);
    double const mu  = 0.5 * (eta_hi - eta_lo);
    double const mid = 0.5 * (eta_hi + eta_lo);

    double tau[PSP_BEM_GL2D_ORDER];
    double sh[PSP_BEM_GL2D_ORDER];
    double ch[PSP_BEM_GL2D_ORDER];
    int const n_i = PSP_BEM_GL2D_ORDER;

    vDSP_vsmsaD(gl_t, 1, &mu, &mid, tau, 1, PSP_BEM_GL2D_ORDER);
    vvsinh(sh, tau, &n_i);
    vvcosh(ch, tau, &n_i);

    vDSP_vsmsaD(sh, 1, &b, &u0, out_u, 1, PSP_BEM_GL2D_ORDER);
    double const jac_scale = b * mu;
    vDSP_vmulD(gl_w, 1, ch, 1, out_w, 1, PSP_BEM_GL2D_ORDER);
    vDSP_vsmulD(out_w, 1, &jac_scale, out_w, 1, PSP_BEM_GL2D_ORDER);
}

static void build_sinh_2d_gl5(const gl_quadrature_t *gl5,
                              double ax, double ay,
                              simd_double2 proj, double standoff,
                              simd_double2 out_pts[PSP_BEM_GL2D_PTS],
                              double out_w2d[PSP_BEM_GL2D_PTS],
                              double out_du[PSP_BEM_GL2D_PTS],
                              double out_dv[PSP_BEM_GL2D_PTS]) {
    const double *gl_t = gl5->factor;
    const double *gl_w = gl5->factor + PSP_BEM_GL2D_ORDER;
    double u[PSP_BEM_GL2D_ORDER], wu[PSP_BEM_GL2D_ORDER];
    double v[PSP_BEM_GL2D_ORDER], wv[PSP_BEM_GL2D_ORDER];

    double const px = clampd(proj.x, -0.65 * ax, +0.65 * ax);
    double const py = clampd(proj.y, -0.65 * ay, +0.65 * ay);

    map_sinh_1d_gl5(gl_t, gl_w, -0.5 * ax, +0.5 * ax, px, standoff, u, wu);
    map_sinh_1d_gl5(gl_t, gl_w, -0.5 * ay, +0.5 * ay, py, standoff, v, wv);

    for (int ix = 0; ix < PSP_BEM_GL2D_ORDER; ix++) {
        for (int iy = 0; iy < PSP_BEM_GL2D_ORDER; iy++) {
            int const q = ix * PSP_BEM_GL2D_ORDER + iy;
            out_pts[q] = (simd_double2){u[ix], v[iy]};
            out_w2d[q] = wu[ix] * wv[iy];
            out_du[q]  = wu[ix];
            out_dv[q]  = wv[iy];
        }
    }
}

/* Exact Hadamard finite-part integral over an equivalent disk r < a_eq for an oblique
 * phase-extracted wave e^(-i k r sin(theta_inc) cos(phi)):
 *   I = -J0(s_w a) e^(-i k_c a) / (2 a) - i k_c / 2 - (1/2) int_0^a (s_w J1(s_w r) / r) e^(-i k_c r) dr
 * Matches static -1/(2a) at k->0, exterior boundary phase e^(-i k_c a) across r=a,
 * and Kirchhoff oblique wave impedance -i k_c cos(theta_inc) / 2 at k*a >> 1. */
static inline double _Complex exact_oblique_disk_diag(double _Complex k_c,
                                                      double k_real,
                                                      double s_inc,
                                                      double a_eq,
                                                      double _Complex exp_neg_ikc_a,
                                                      const double r_pts[PSP_BEM_DIAG_GL_ORDER],
                                                      const simd_double4 w_exp_re_v[PSP_BEM_DIAG_VEC4],
                                                      const simd_double4 w_exp_im_v[PSP_BEM_DIAG_VEC4]) {
    /* `s_inc` comes straight from the orthonormal tangent projection (no `sqrt(1 - c^2)` cancellation). */
    double const s_w = k_real * s_inc;
    double _Complex const term_bdy =
        -j0(s_w * a_eq) * exp_neg_ikc_a / (2.0 * a_eq) - 0.5 * I * k_c;

    if (s_w * a_eq < 1.0e-9) {
        return term_bdy;
    }

    double kern_s[PSP_BEM_DIAG_GL_ORDER] __attribute__((aligned(32)));
    for (int q = 0; q < PSP_BEM_DIAG_GL_ORDER; q++) {
        double const r = r_pts[q];
        double const sr = s_w * r;
        kern_s[q] = (sr > 1.0e-8) ? (s_w * j1(sr) / r) : (0.5 * s_w * s_w);
    }

    const simd_double4 *kern_v = (const simd_double4 *)kern_s;
    simd_double4 acc_re = 0.0;
    simd_double4 acc_im = 0.0;
    for (int b = 0; b < PSP_BEM_DIAG_VEC4; b++) {
        acc_re += kern_v[b] * w_exp_re_v[b];
        acc_im += kern_v[b] * w_exp_im_v[b];
    }
    double _Complex const integ = simd_reduce_add(acc_re) + I * simd_reduce_add(acc_im);
    return term_bdy - 0.5 * integ;
}

static inline void screen_row_bounds_x(const PSPScreenBEM *bem,
                                       int32_t iy,
                                       double wx,
                                       double *out_lo,
                                       double *out_hi) {
    if (bem->si.has_custom_planform && iy >= 0 && iy < PSP_BEM_SCREEN_NY) {
        double const lo = clampd(bem->si.row_span_lo[iy], 0.0, 0.92);
        double const hi = clampd(bem->si.row_span_hi[iy], lo + 0.08, 1.0);
        *out_lo = lo * wx;
        *out_hi = hi * wx;
    } else {
        *out_lo = 0.0;
        *out_hi = wx;
    }
}

static double build_lid_panels(const PSPScreenBEM *bem,
                               double rho0,
                               BEMPanel3D out_panels[PSP_BEM_NUM_PANELS]) {
    const int32_t NX = PSP_BEM_SCREEN_NX;
    const int32_t NY = PSP_BEM_SCREEN_NY;
    const double wx = fmax(0.05, bem->si.screen_width_x_m);
    const double ly = fmax(0.05, bem->si.screen_length_y_m);

    /* Closed lid (0 deg) rests on felt/music-desk rail (~0.8 deg front clearance) */
    const double angle_deg = clampd(bem->si.open_angle_deg, 0.0, 88.0);
    const int32_t axis = bem->si.hinge_axis;
    const double eff_deg = (axis == PSP_BEM_HINGE_LOUVER_X)
        ? clampd(angle_deg * 1.625, 0.8, 78.0)
        : fmax(0.8, angle_deg);
    double sin_t, cos_t;
    sincospi(eff_deg / 180.0, &sin_t, &cos_t);

    /* +n = outer/shadow side, -n = inner reflective face */
    simd_double3 lid_tx, lid_ty, lid_n;
    if (axis == PSP_BEM_HINGE_REAR_X) {
        lid_tx = (simd_double3){1.0, 0.0, 0.0};
        lid_ty = (simd_double3){0.0, -cos_t, sin_t};
        lid_n  = (simd_double3){0.0,  sin_t, cos_t};
    } else if (axis == PSP_BEM_HINGE_FRONT_Z) {
        lid_tx = (simd_double3){ cos_t, -sin_t, 0.0};
        lid_ty = (simd_double3){ 0.0,    0.0,   1.0};
        lid_n  = (simd_double3){-sin_t, -cos_t, 0.0};
    } else if (axis == PSP_BEM_HINGE_LOUVER_X) {
        lid_tx = (simd_double3){1.0,  0.0,   0.0};
        lid_ty = (simd_double3){0.0,  sin_t, cos_t};
        lid_n  = (simd_double3){0.0, -cos_t, sin_t};
    } else {
        lid_tx = (simd_double3){ cos_t, 0.0, sin_t};
        lid_ty = (simd_double3){ 0.0,   1.0, 0.0};
        lid_n  = (simd_double3){-sin_t, 0.0, cos_t};
    }

    const double row_step = ly / (double)NY;
    const double lid_ay = (axis == PSP_BEM_HINGE_LOUVER_X)
        ? (row_step - smoothstep_d(1.5, 8.0, angle_deg) * (row_step - fmin(row_step, 0.092)))
        : row_step;
    /* Hardwood lacquered lid (~20 mm maple/mahogany, areal mass ~18 kg/m^2) low-bass mass-law compliance */
    const double lid_compliance = rho0 / 18.0;

    int32_t count = 0;
    double total_area = 0.0;
    for (int32_t iy = 0; iy < NY; iy++) {
        double u_lo = 0.0, u_hi = wx;
        screen_row_bounds_x(bem, iy, wx, &u_lo, &u_hi);
        double u_bot_hi = u_hi;
        double u_top_hi = u_hi;
        if (axis == PSP_BEM_HINGE_LOUVER_X && bem->si.has_custom_planform) {
            double prev_lo = 0.0, prev_hi = wx;
            if (iy > 0) screen_row_bounds_x(bem, iy - 1, wx, &prev_lo, &prev_hi);
            double next_lo = 0.0, next_hi = u_hi;
            if (iy + 1 < NY) screen_row_bounds_x(bem, iy + 1, wx, &next_lo, &next_hi);
            else next_hi = fmax(u_lo + 0.04 * wx, 0.5 * u_hi);
            u_bot_hi = fmax(u_hi, 0.5 * (prev_hi + u_hi));
            u_top_hi = fmin(u_hi, 0.5 * (u_hi + next_hi));
        }
        const double span_hi_eff = (axis == PSP_BEM_HINGE_LOUVER_X && bem->si.has_custom_planform) ? u_bot_hi : u_hi;
        const double lid_ax = fmax(0.01, (span_hi_eff - u_lo) / (double)NX);
        const double v_local = ((double)iy + 0.5) * row_step;

        for (int32_t ix = 0; ix < NX; ix++) {
            double const u_s = u_lo + ((double)ix + 0.5) * lid_ax;
            double pan_ay = lid_ay;
            double z_hinge_row = bem->si.hinge_z_m + (double)(iy + 1) * row_step;
            if (axis == PSP_BEM_HINGE_LOUVER_X && bem->si.has_custom_planform && u_s > u_top_hi && u_bot_hi > u_top_hi + 1.0e-4) {
                /* Curved bentside miter taper: outer slat columns follow the sloped bentside ceiling smoothly */
                const double frac = clampd((u_bot_hi - u_s) / (u_bot_hi - u_top_hi), 0.25, 1.0);
                pan_ay = lid_ay * frac;
                z_hinge_row = bem->si.hinge_z_m + ((double)iy + frac) * row_step;
            }
            const double lid_area = lid_ax * pan_ay;
            const double aspect_scale = sqrt((2.0 * lid_ax * pan_ay) / (lid_ax * lid_ax + pan_ay * pan_ay));
            const double lid_a_eq = sqrt(lid_area / M_PI) * aspect_scale;

            simd_double3 pos;
            if (axis == PSP_BEM_HINGE_REAR_X) {
                pos = (simd_double3){
                    bem->si.hinge_x_m + u_s,
                    bem->si.hinge_y_m - v_local * cos_t,
                    bem->si.hinge_z_m + v_local * sin_t
                };
            } else if (axis == PSP_BEM_HINGE_FRONT_Z) {
                pos = (simd_double3){
                    bem->si.hinge_x_m + u_s * cos_t,
                    bem->si.hinge_y_m - u_s * sin_t,
                    bem->si.hinge_z_m + v_local
                };
            } else if (axis == PSP_BEM_HINGE_LOUVER_X) {
                pos = (simd_double3){
                    bem->si.hinge_x_m + u_s,
                    bem->si.hinge_y_m - 0.5 * pan_ay * sin_t,
                    z_hinge_row - 0.5 * pan_ay * cos_t
                };
            } else {
                pos = (simd_double3){
                    bem->si.hinge_x_m + u_s * cos_t,
                    bem->si.screen_origin_y_m + v_local,
                    bem->si.hinge_z_m + u_s * sin_t
                };
            }
            out_panels[count++] = (BEMPanel3D){
                .pos = pos,
                .tx = lid_tx,
                .ty = lid_ty,
                .n = lid_n,
                .ax = lid_ax,
                .ay = lid_ay,
                .area = lid_area,
                .a_eq = lid_a_eq,
                .compliance = lid_compliance
            };
            total_area += lid_area;
        }
    }
    return total_area;
}

/* Excess path length over the top edge of the horizontal case rim (z = hinge_z_m) when a receiver
 * is placed outside the rim planform below rim height while the soundboard is recessed inside.
 * Returns 0.0 identically for rear-hinged vertical uprights or whenever the straight line of sight
 * passes through the top rim aperture. */
static double compute_rim_lip_detour(const PSPScreenBEM *bem,
                                     simd_double3 vz,
                                     simd_double3 vm) {
    if (bem->si.hinge_axis == PSP_BEM_HINGE_FRONT_Z ||
        bem->si.hinge_axis == PSP_BEM_HINGE_LOUVER_X) return 0.0;
    if (bem->si.case_rim_depth_m <= 0.005) return 0.0;
    double const z_rim = bem->si.hinge_z_m;
    if (vz.z >= z_rim - 0.01) return 0.0;

    double const wx = fmax(0.05, bem->si.screen_width_x_m);
    double const ly = fmax(0.05, bem->si.screen_length_y_m);
    double const y0 = (bem->si.hinge_axis == PSP_BEM_HINGE_REAR_X)
        ? (bem->si.hinge_y_m - ly)
        : bem->si.screen_origin_y_m;
    double const y1 = y0 + ly;

    if (vm.z > vz.z + 1.0e-4) {
        double const t = (z_rim - vz.z) / (vm.z - vz.z);
        if (t > 0.0 && t <= 1.0) {
            double const x_hit = vz.x + t * (vm.x - vz.x);
            double const y_hit = vz.y + t * (vm.y - vz.y);
            if (y_hit >= y0 - 0.02 && y_hit <= y1 + 0.02) {
                int32_t const iy_hit = (int32_t)clampd(
                    floor(((y_hit - y0) / ly) * (double)PSP_BEM_SCREEN_NY),
                    0.0, (double)(PSP_BEM_SCREEN_NY - 1));
                double u_lo = 0.0, u_hi = wx;
                screen_row_bounds_x(bem, iy_hit, wx, &u_lo, &u_hi);
                double const x_lo = bem->si.hinge_x_m + u_lo;
                double const x_hi = bem->si.hinge_x_m + u_hi;
                if (x_hit >= x_lo - 0.02 && x_hit <= x_hi + 0.02) {
                    return 0.0;
                }
            }
        }
    }

    /* Closest point on the planform rim lip at z = z_rim to the direct chord */
    simd_double3 const mid = 0.5 * (vz + vm);
    double const y_lip = clampd(mid.y, y0, y1);
    int32_t const iy_lip = (int32_t)clampd(
        floor(((y_lip - y0) / ly) * (double)PSP_BEM_SCREEN_NY),
        0.0, (double)(PSP_BEM_SCREEN_NY - 1));
    double u_lo = 0.0, u_hi = wx;
    screen_row_bounds_x(bem, iy_lip, wx, &u_lo, &u_hi);
    simd_double3 const p_lip = {
        clampd(mid.x, bem->si.hinge_x_m + u_lo, bem->si.hinge_x_m + u_hi),
        y_lip,
        z_rim
    };
    double const r_dir = fmax(0.05, simd_distance(vz, vm));
    double const r_via = simd_distance(vz, p_lip) + simd_distance(p_lip, vm);
    return fmax(0.0, r_via - r_dir);
}

static bool ensure_bem_fft_and_buffers(PSPScreenBEM *bem,
                                       int32_t zones,
                                       int32_t mics,
                                       vDSP_Length req_log2n) {
    if (!bem->fft_setup || bem->fft_log2n != req_log2n) {
        if (bem->fft_setup) {
            vDSP_destroy_fftsetupD(bem->fft_setup);
        }
        bem->fft_log2n = req_log2n;
        bem->fft_setup = vDSP_create_fftsetupD(req_log2n, kFFTRadix2);
        if (!bem->fft_setup) return false;
    }

    if (!bem->part_fft_setup) {
        bem->part_fft_setup = vDSP_create_fftsetupD(7, kFFTRadix2); /* 2^7 = 128-pt overlap-save */
        if (!bem->part_fft_setup) return false;
    }

    int32_t const fir_len = 1 << req_log2n;
    int32_t const num_parts = fir_len / PSP_BEM_PART_LEN;
    int32_t const p_tail = (num_parts > 1) ? (num_parts - 1) : 1;

    size_t const slots = (size_t)mics * (size_t)p_tail * (size_t)zones * 2u;
    size_t const spec_elems = slots * (size_t)(2 * PSP_BEM_PART_LEN);

    if (!bem->tail_spec || bem->tail_spec_elems < spec_elems) {
        double *new_spec = (double *)calloc(spec_elems, sizeof(double));
        if (!new_spec) return false;
        free(bem->tail_spec);
        bem->tail_spec = new_spec;
        bem->tail_spec_elems = spec_elems;
    } else {
        memset(bem->tail_spec, 0, spec_elems * sizeof(double));
    }

    if (!bem->tail_active || bem->tail_active_elems < slots) {
        uint8_t *new_act = (uint8_t *)calloc(slots, sizeof(uint8_t));
        if (!new_act) return false;
        free(bem->tail_active);
        bem->tail_active = new_act;
        bem->tail_active_elems = slots;
    } else {
        memset(bem->tail_active, 0, slots * sizeof(uint8_t));
    }

    bem->fir_len = fir_len;
    bem->num_parts = num_parts;
    return true;
}

/* Real-time zero-allocation evaluation of next 64-sample tail partition from FDL spectra */
static void eval_tail_partition_rt(PSPScreenBEM *bem) {
    int32_t const num_parts = bem->num_parts;
    int32_t const M_avail = clamp_mics(bem->si.num_mics > 0 ? bem->si.num_mics : 2);
    if (num_parts <= 1 || !bem->part_fft_setup || !bem->tail_spec || !bem->tail_active) {
        for (int32_t ch = 0; ch < M_avail; ch++) {
            memset(bem->tail_out[ch], 0, PSP_BEM_PART_LEN * sizeof(double));
        }
        return;
    }

    int32_t const ZONES = clamp_zones(bem->num_zones > 0 ? bem->num_zones : 4);
    int32_t const p_tail = num_parts - 1;
    int32_t const head = bem->fdl_head;
    int32_t const ring_mask = PSP_BEM_MAX_PARTS - 1;

    double acc_re[PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double acc_im[PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double y_time[2 * PSP_BEM_PART_LEN] __attribute__((aligned(16)));

    DSPDoubleSplitComplex acc_split = {acc_re, acc_im};
    DSPDoubleSplitComplex acc_tail  = {acc_re + 1, acc_im + 1};
    vDSP_Length const tail_bins = (vDSP_Length)(PSP_BEM_PART_LEN - 1);

    for (int32_t ch = 0; ch < M_avail; ch++) {
        memset(acc_re, 0, sizeof(acc_re));
        memset(acc_im, 0, sizeof(acc_im));
        double dc_sum = 0.0;
        double nyq_sum = 0.0;
        bool any_active = false;

        for (int32_t pt = 0; pt < p_tail; pt++) {
            int32_t const ring_idx = (head + pt) & ring_mask;
            size_t const base_slot = (((size_t)ch * (size_t)p_tail + (size_t)pt) * (size_t)ZONES) * 2u;

            for (int32_t z = 0; z < ZONES; z++) {
                size_t const s_dir = base_slot + (size_t)z * 2u;
                if (bem->tail_active[s_dir]) {
                    any_active = true;
                    double *u_re = bem->fdl_dir_re[ring_idx][z];
                    double *u_im = bem->fdl_dir_im[ring_idx][z];
                    double *h_re = bem->tail_spec + s_dir * (size_t)(2 * PSP_BEM_PART_LEN);
                    double *h_im = h_re + PSP_BEM_PART_LEN;

                    dc_sum  += u_re[0] * h_re[0];
                    nyq_sum += u_im[0] * h_im[0];
                    DSPDoubleSplitComplex u_tail = {u_re + 1, u_im + 1};
                    DSPDoubleSplitComplex h_tail = {h_re + 1, h_im + 1};
                    vDSP_zvmaD(&u_tail, 1, &h_tail, 1, &acc_tail, 1, &acc_tail, 1, tail_bins);
                }

                size_t const s_refl = s_dir + 1u;
                if (bem->tail_active[s_refl]) {
                    any_active = true;
                    double *u_re = bem->fdl_refl_re[ring_idx][z];
                    double *u_im = bem->fdl_refl_im[ring_idx][z];
                    double *h_re = bem->tail_spec + s_refl * (size_t)(2 * PSP_BEM_PART_LEN);
                    double *h_im = h_re + PSP_BEM_PART_LEN;

                    dc_sum  += u_re[0] * h_re[0];
                    nyq_sum += u_im[0] * h_im[0];
                    DSPDoubleSplitComplex u_tail = {u_re + 1, u_im + 1};
                    DSPDoubleSplitComplex h_tail = {h_re + 1, h_im + 1};
                    vDSP_zvmaD(&u_tail, 1, &h_tail, 1, &acc_tail, 1, &acc_tail, 1, tail_bins);
                }
            }
        }

        if (!any_active) {
            memset(bem->tail_out[ch], 0, PSP_BEM_PART_LEN * sizeof(double));
        } else {
            acc_re[0] = dc_sum;
            acc_im[0] = nyq_sum;
            vDSP_fft_zripD(bem->part_fft_setup, &acc_split, 1, 7, kFFTDirection_Inverse);
            vDSP_ztocD(&acc_split, 1, (DSPDoubleComplex *)y_time, 2, PSP_BEM_PART_LEN);
            /* Overlap-save keeps the valid linear-convolution second half [64 .. 127] */
            memcpy(bem->tail_out[ch], y_time + PSP_BEM_PART_LEN, PSP_BEM_PART_LEN * sizeof(double));
        }
    }
}

bool psp_screen_bem_solve_firs(PSPScreenBEM *bem,
                               const double (*zone_centers_xyz_m)[3]) {
    if (!bem || !zone_centers_xyz_m) return false;

    const int32_t ZONES = clamp_zones(bem->num_zones > 0 ? bem->num_zones : 4);
    bem->num_zones = ZONES;
    const int32_t M_MICS = clamp_mics(bem->si.num_mics > 0 ? bem->si.num_mics : 2);
    bem->si.num_mics = M_MICS;

    const double fs = (bem->fs_out > 8000.0) ? bem->fs_out : 48000.0;
    bem->fs_out = fs;

    const vDSP_Length req_log2n = select_fir_log2n(fs);
    if (!ensure_bem_fft_and_buffers(bem, ZONES, M_MICS, req_log2n)) {
        return false;
    }

    const int32_t N_FFT = bem->fir_len;
    const int32_t N_BINS = N_FFT / 2 + 1;
    const int32_t P_TAIL = bem->num_parts - 1;
    const int32_t N_PANELS = PSP_BEM_NUM_PANELS;

    const double c0 = clampd(bem->si.speed_of_sound_m_s, 300.0, 400.0);
    const double rho0 = clampd(bem->si.air_density_kg_m3, 0.8, 1.6);
    const double angle_deg = clampd(bem->si.open_angle_deg, 0.0, 88.0);
    const double open_gate = smoothstep_d(2.0, 9.0, angle_deg);

    simd_double3 v_mics[PSP_BEM_MAX_MICS];
    for (int32_t ch = 0; ch < M_MICS; ch++) {
        v_mics[ch] = (simd_double3){
            bem->si.mic_xyz_m[ch][0],
            bem->si.mic_xyz_m[ch][1],
            bem->si.mic_xyz_m[ch][2]
        };
    }

    simd_double3 v_zones[PSP_BEM_MAX_ZONES];
    for (int32_t z = 0; z < ZONES; z++) {
        v_zones[z] = (simd_double3){
            zone_centers_xyz_m[z][0],
            zone_centers_xyz_m[z][1],
            zone_centers_xyz_m[z][2]
        };
    }

    BEMPanel3D panels[PSP_BEM_NUM_PANELS];
    const double total_lid_area = build_lid_panels(bem, rho0, panels);

    gl_quadrature_t const * const gl5 = gl_quadrature_create(PSP_BEM_GL2D_ORDER);
    gl_quadrature_t const * const gl12 = gl_quadrature_create(PSP_BEM_DIAG_GL_ORDER);
    if (!gl5 || !gl12) {
        if (gl5) gl_quadrature_destroy(gl5);
        if (gl12) gl_quadrature_destroy(gl12);
        return false;
    }

    PrecompRadQuad *rad_quad = (PrecompRadQuad *)aligned_calloc32(
        (size_t)(ZONES * M_MICS * N_PANELS), sizeof(PrecompRadQuad));

    size_t const spec_elems = (size_t)(ZONES * M_MICS * N_BINS);
    double _Complex *H_dir  = (double _Complex *)calloc(spec_elems, sizeof(double _Complex));
    double _Complex *H_refl = (double _Complex *)calloc(spec_elems, sizeof(double _Complex));
    double *fir_work        = (double *)malloc((size_t)N_FFT * sizeof(double));
    double *split_buf       = (double *)malloc((size_t)N_FFT * sizeof(double));
    double *unweight_buf    = (double *)malloc((size_t)N_FFT * sizeof(double));

    if (!rad_quad || !H_dir || !H_refl || !fir_work || !split_buf || !unweight_buf) {
        gl_quadrature_destroy(gl5);
        gl_quadrature_destroy(gl12);
        free(rad_quad);
        free(H_dir); free(H_refl);
        free(fir_work); free(split_buf); free(unweight_buf);
        return false;
    }

    /* Laplace Complex-Frequency Convolution Quadrature (CQ-BEM):
     * Gentle contour shift sigma = 1.5 / T_fft avoids circular wrap-around while keeping
     * time-domain unweighting exp(+sigma * t) < 1.8 across all open-space reflections. */
    const double t_fft = (double)N_FFT / fs;
    const double sigma_lap = 1.5 / t_fft;
    const double k_imag_neg = sigma_lap / c0;

    double R_pz[PSP_BEM_MAX_ZONES][PSP_BEM_PANEL_PAD] __attribute__((aligned(32)));
    double exp_pos_ki_pz[PSP_BEM_MAX_ZONES][PSP_BEM_PANEL_PAD] __attribute__((aligned(32)));
    double exp_neg_ki_pz[PSP_BEM_MAX_ZONES][PSP_BEM_PANEL_PAD] __attribute__((aligned(32)));
    double rn_pz[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    double g_inc_x[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    double g_inc_y[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    double sin_inc[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    double dR_rim[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS];
    double max_r_lid[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS];
    memset(R_pz, 0, sizeof(R_pz));
    memset(exp_pos_ki_pz, 0, sizeof(exp_pos_ki_pz));
    memset(exp_neg_ki_pz, 0, sizeof(exp_neg_ki_pz));

    for (int32_t z = 0; z < ZONES; z++) {
        simd_double3 const vz = v_zones[z];
        for (int32_t e = 0; e < N_PANELS; e++) {
            const BEMPanel3D *pan = &panels[e];
            simd_double3 const d = pan->pos - vz;
            double const r_c = fmax(1.0e-3, simd_length(d));
            R_pz[z][e] = r_c;
            double const e_pos = exp(k_imag_neg * r_c);
            exp_pos_ki_pz[z][e] = e_pos;
            exp_neg_ki_pz[z][e] = 1.0 / e_pos;
            rn_pz[z][e] = simd_dot(d, pan->n);
            g_inc_x[z][e] = simd_dot(d, pan->tx) / r_c;
            g_inc_y[z][e] = simd_dot(d, pan->ty) / r_c;
            /* sin(theta_inc) from the tangential direction cosines of the orthonormal (tx, ty, n) frame,
               capped where the grazing regularization cos >= 0.10 holds. */
            sin_inc[z][e] = fmin(simd_length((simd_double2){g_inc_x[z][e], g_inc_y[z][e]}),
                                 0x1.fd6efe4c9b8a5p-1 /* sqrt(1 - 0.10^2) */);
        }
    }

    simd_double2 pts_2d[PSP_BEM_GL2D_PTS];
    double w_2d[PSP_BEM_GL2D_PTS];
    double du_2d[PSP_BEM_GL2D_PTS];
    double dv_2d[PSP_BEM_GL2D_PTS];

    for (int32_t z = 0; z < ZONES; z++) {
        simd_double3 const vz = v_zones[z];
        for (int32_t ch = 0; ch < M_MICS; ch++) {
            simd_double3 const vm = v_mics[ch];
            dR_rim[z][ch] = compute_rim_lip_detour(bem, vz, vm);
            double max_path = simd_distance(vz, vm) + dR_rim[z][ch];

            for (int32_t e = 0; e < N_PANELS; e++) {
                const BEMPanel3D *pan = &panels[e];
                double const r_c = R_pz[z][e];
                simd_double3 const rel_m = vm - pan->pos;
                simd_double3 const rel_s = vz - pan->pos;
                double const h_m = fmax(0.02, fabs(simd_dot(rel_m, pan->n)));
                double const h_s = fmax(0.02, fabs(simd_dot(rel_s, pan->n)));

                /* Focus Johnston sinh quadrature on the stationary-phase / ray-piercing point of R_s + R_m */
                simd_double2 const p_s = {simd_dot(rel_s, pan->tx), simd_dot(rel_s, pan->ty)};
                simd_double2 const p_m = {simd_dot(rel_m, pan->tx), simd_dot(rel_m, pan->ty)};
                simd_double2 const proj = (h_m * p_s + h_s * p_m) / (h_s + h_m);
                double const h_eff = fmax(0.02, (h_s * h_m) / (h_s + h_m));

                build_sinh_2d_gl5(gl5, pan->ax, pan->ay, proj, h_eff, pts_2d, w_2d, du_2d, dv_2d);

                PrecompRadQuad *rq = &rad_quad[(z * M_MICS + ch) * N_PANELS + e];

                /* Coordinate-free inner-vs-shadow separation:
                 * Only separate inner-face specular reflection into H_refl when BOTH source and mic
                 * lie on the inner (-n) face of an open lid. Shadow-side diffraction/cancellation
                 * stays 100% in H_dir so destructive interference p_free + p_scat = 0 is exact! */
                double w_in = 0.0;
                double const cos_m = simd_dot(rel_m, pan->n) / fmax(1.0e-3, simd_length(rel_m));
                double const cos_s = simd_dot(rel_s, pan->n) / fmax(1.0e-3, simd_length(rel_s));
                if (cos_m < 0.0 && cos_s < 0.0) {
                    w_in = open_gate * smoothstep_d(0.005, 0.08, (-cos_m) * (-cos_s));
                }
                rq->inner_weight = w_in;

                double r_tot_s[PSP_BEM_GL2D_VEC4 * 4] __attribute__((aligned(32))) = {0};
                double r_mic_s[PSP_BEM_GL2D_VEC4 * 4] __attribute__((aligned(32))) = {0};
                double rm_re_s[PSP_BEM_GL2D_VEC4 * 4] __attribute__((aligned(32))) = {0};
                double gx_s[PSP_BEM_GL2D_VEC4 * 4]    __attribute__((aligned(32))) = {0};
                double gy_s[PSP_BEM_GL2D_VEC4 * 4]    __attribute__((aligned(32))) = {0};
                double bd_s[PSP_BEM_GL2D_VEC4 * 4]    __attribute__((aligned(32))) = {0};
                double neg_ki_s[PSP_BEM_GL2D_PTS];
                double damp_s[PSP_BEM_GL2D_PTS];

                double pan_max_r = 0.0;
                for (int q = 0; q < PSP_BEM_GL2D_PTS; q++) {
                    simd_double3 const v_sp = pan->pos + pts_2d[q].x * pan->tx + pts_2d[q].y * pan->ty;
                    simd_double3 const d_src = v_sp - vz;
                    simd_double3 const d_mic = vm - v_sp;

                    double const R_s = fmax(0.01, simd_length(d_src));
                    double const R_m2 = fmax(1.0e-4, simd_length_squared(d_mic));
                    double const R_m = sqrt(R_m2);

                    double const tot_gx = simd_dot(d_src, pan->tx) / R_s - simd_dot(d_mic, pan->tx) / R_m;
                    double const tot_gy = simd_dot(d_src, pan->ty) / R_s - simd_dot(d_mic, pan->ty) / R_m;
                    double const r_tot = R_s + R_m;
                    if (r_tot > pan_max_r) pan_max_r = r_tot;

                    /* Spherical incident basis shape r_c / R_s keeps Kirchhoff jump uniform across near-field panels */
                    double const sph_shape = r_c / R_s;
                    r_tot_s[q] = r_tot;
                    r_mic_s[q] = R_m;
                    rm_re_s[q] = 1.0 + k_imag_neg * R_m;
                    gx_s[q]    = 0.5 * tot_gx * du_2d[q];
                    gy_s[q]    = 0.5 * tot_gy * dv_2d[q];
                    bd_s[q]    = sph_shape * w_2d[q] * simd_dot(d_mic, pan->n) / (4.0 * M_PI * R_m2 * R_m);
                    neg_ki_s[q] = -k_imag_neg * r_tot;
                }
                int const n_gl = PSP_BEM_GL2D_PTS;
                vvexp(damp_s, neg_ki_s, &n_gl);
                vDSP_vmulD(bd_s, 1, damp_s, 1, bd_s, 1, PSP_BEM_GL2D_PTS);

                memcpy(rq->r_tot_v,       r_tot_s, sizeof(r_tot_s));
                memcpy(rq->r_mic_v,       r_mic_s, sizeof(r_mic_s));
                memcpy(rq->rm_re_v,       rm_re_s, sizeof(rm_re_s));
                memcpy(rq->gx_sub_v,      gx_s,    sizeof(gx_s));
                memcpy(rq->gy_sub_v,      gy_s,    sizeof(gy_s));
                memcpy(rq->base_damped_v, bd_s,    sizeof(bd_s));

                rq->max_r_tot = pan_max_r;
                if (pan_max_r > max_path) max_path = pan_max_r;
            }
            max_r_lid[z][ch] = max_path;
        }
    }

    gl_quadrature_destroy(gl5);

    const double *gl12_t = gl12->factor;
    const double *gl12_w = gl12->factor + PSP_BEM_DIAG_GL_ORDER;

    /* Precompute Hadamard diagonal quadrature nodes and Laplace-damped weights per panel */
    double diag_r[PSP_BEM_NUM_PANELS][PSP_BEM_DIAG_GL_ORDER] __attribute__((aligned(32)));
    simd_double4 diag_w_damp_v[PSP_BEM_NUM_PANELS][PSP_BEM_DIAG_VEC4] __attribute__((aligned(32)));
    double diag_exp_neg_kia[PSP_BEM_NUM_PANELS];
    for (int32_t col = 0; col < N_PANELS; col++) {
        double const a_eq = panels[col].a_eq;
        double const half_a = 0.5 * a_eq;
        diag_exp_neg_kia[col] = exp(-k_imag_neg * a_eq);
        double wd_s[PSP_BEM_DIAG_GL_ORDER] __attribute__((aligned(32)));
        double neg_kir[PSP_BEM_DIAG_GL_ORDER];
        for (int q = 0; q < PSP_BEM_DIAG_GL_ORDER; q++) {
            double const r = half_a * (gl12_t[q] + 1.0);
            diag_r[col][q] = r;
            neg_kir[q] = -k_imag_neg * r;
        }
        int const n_dgl = PSP_BEM_DIAG_GL_ORDER;
        vvexp(wd_s, neg_kir, &n_dgl);
        for (int q = 0; q < PSP_BEM_DIAG_GL_ORDER; q++) {
            wd_s[q] *= half_a * gl12_w[q];
        }
        memcpy(diag_w_damp_v[col], wd_s, sizeof(wd_s));
    }
    gl_quadrature_destroy(gl12);

    /* Precompute panel-to-panel 3D geometric tensors in 32-byte aligned contiguous SIMD tiles:
     * - Near-neighbor high-aspect-ratio pairs use 3x3 sub-tiles packed into 3 x simd_double4 (lanes 9..11 zero-weighted).
     * - Far pairs per column are packed contiguously into simd_double4 blocks. */
    enum { SUB_NY = 3, SUB_NX = 3, SUB_PTS = SUB_NX * SUB_NY, SUB_VEC4 = (SUB_PTS + 3) / 4 };

    typedef struct __attribute__((aligned(32))) {
        int32_t row;
        simd_double4 r_v[SUB_VEC4];
        simd_double4 w_static_v[SUB_VEC4];
        simd_double4 c0_v[SUB_VEC4];
        simd_double4 rn_v[SUB_VEC4];
        simd_double4 hax_gxr_v[SUB_VEC4];
        simd_double4 hay_gyr_v[SUB_VEC4];
    } NearPanelPairSIMD;

    NearPanelPairSIMD *near_pairs = (NearPanelPairSIMD *)aligned_calloc32(
        (size_t)(N_PANELS * N_PANELS), sizeof(NearPanelPairSIMD));
    if (!near_pairs) {
        free(rad_quad);
        free(H_dir); free(H_refl);
        free(fir_work); free(split_buf); free(unweight_buf);
        return false;
    }

    int32_t near_start[PSP_BEM_NUM_PANELS] = {0};
    int32_t near_count[PSP_BEM_NUM_PANELS] = {0};
    int32_t far_count[PSP_BEM_NUM_PANELS]  = {0};
    int32_t far_rows[PSP_BEM_NUM_PANELS][PSP_BEM_PANEL_PAD];
    simd_double4 far_hax_gxr_v[PSP_BEM_NUM_PANELS][PSP_BEM_PANEL_VEC4] __attribute__((aligned(32)));
    simd_double4 far_hay_gyr_v[PSP_BEM_NUM_PANELS][PSP_BEM_PANEL_VEC4] __attribute__((aligned(32)));
    simd_double4 col_sub_u_v[PSP_BEM_NUM_PANELS][SUB_VEC4]             __attribute__((aligned(32)));
    simd_double4 col_sub_v_v[PSP_BEM_NUM_PANELS][SUB_VEC4]             __attribute__((aligned(32)));

    simd_double4 base_R_v[PSP_BEM_NUM_PANELS][PSP_BEM_PANEL_VEC4]       __attribute__((aligned(32)));
    simd_double4 base_w_stat_v[PSP_BEM_NUM_PANELS][PSP_BEM_PANEL_VEC4]  __attribute__((aligned(32)));
    simd_double4 base_c0_v[PSP_BEM_NUM_PANELS][PSP_BEM_PANEL_VEC4]      __attribute__((aligned(32)));
    simd_double4 base_rn_v[PSP_BEM_NUM_PANELS][PSP_BEM_PANEL_VEC4]      __attribute__((aligned(32)));

    memset(far_rows, 0, sizeof(far_rows));
    memset(far_hax_gxr_v, 0, sizeof(far_hax_gxr_v));
    memset(far_hay_gyr_v, 0, sizeof(far_hay_gyr_v));

    int32_t total_near = 0;
    for (int32_t col = 0; col < N_PANELS; col++) {
        const BEMPanel3D *pc = &panels[col];
        const double max_side = fmax(pc->ax, pc->ay);
        const double min_side = fmax(1.0e-4, fmin(pc->ax, pc->ay));
        const bool high_aspect = (max_side > 1.35 * min_side);
        const double near_thresh = 2.2 * max_side;

        const double sub_ax = pc->ax / (double)SUB_NX;
        const double sub_ay = pc->ay / (double)SUB_NY;
        const double sub_area = pc->area / (double)SUB_PTS;

        double u_s[SUB_VEC4 * 4] __attribute__((aligned(32))) = {0};
        double v_s[SUB_VEC4 * 4] __attribute__((aligned(32))) = {0};
        for (int ix = 0, q = 0; ix < SUB_NX; ++ix) {
            double const u = ((double)ix - 1.0) * sub_ax;
            for (int iy = 0; iy < SUB_NY; ++iy, ++q) {
                u_s[q] = u;
                v_s[q] = ((double)iy - 1.0) * sub_ay;
            }
        }
        memcpy(col_sub_u_v[col], u_s, sizeof(u_s));
        memcpy(col_sub_v_v[col], v_s, sizeof(v_s));

        double R_col_s[PSP_BEM_PANEL_PAD]      __attribute__((aligned(32))) = {0};
        double w_stat_col_s[PSP_BEM_PANEL_PAD] __attribute__((aligned(32))) = {0};
        double c0_col_s[PSP_BEM_PANEL_PAD]     __attribute__((aligned(32))) = {0};
        double rn_col_s[PSP_BEM_PANEL_PAD]     __attribute__((aligned(32))) = {0};
        double fgx_s[PSP_BEM_PANEL_PAD]        __attribute__((aligned(32))) = {0};
        double fgy_s[PSP_BEM_PANEL_PAD]        __attribute__((aligned(32))) = {0};

        near_start[col] = total_near;
        int32_t fcnt = 0;

        for (int32_t row = 0; row < N_PANELS; row++) {
            if (row == col) continue;

            const BEMPanel3D *pr = &panels[row];
            simd_double3 const r_vec = pr->pos - pc->pos;
            double const R = fmax(1.0e-3, simd_length(r_vec));
            double const inv_R = simd_recip(R);
            simd_double3 const r_hat = r_vec * inv_R;
            double const ndot = simd_dot(pr->n, pc->n);
            double const rn_prod = simd_dot(r_hat, pr->n) * simd_dot(r_hat, pc->n);

            simd_double3 const dp = -r_vec;
            double const gxr = simd_dot(dp, pc->tx) * inv_R;
            double const gyr = simd_dot(dp, pc->ty) * inv_R;

            R_col_s[row]      = R;
            w_stat_col_s[row] = -k_imag_neg * R;
            c0_col_s[row]     = fma(-3.0, rn_prod, ndot);
            rn_col_s[row]     = rn_prod;

            if (high_aspect && R < near_thresh) {
                NearPanelPairSIMD *np = &near_pairs[total_near++];
                np->row = row;

                double rq_s[SUB_VEC4 * 4]  __attribute__((aligned(32))) = {0};
                double ws_s[SUB_VEC4 * 4]  __attribute__((aligned(32))) = {0};
                double c0_s[SUB_VEC4 * 4]  __attribute__((aligned(32))) = {0};
                double rn_s[SUB_VEC4 * 4]  __attribute__((aligned(32))) = {0};
                double hgx_s[SUB_VEC4 * 4] __attribute__((aligned(32))) = {0};
                double hgy_s[SUB_VEC4 * 4] __attribute__((aligned(32))) = {0};

                for (int q = 0; q < SUB_PTS; ++q) {
                    simd_double3 const y_pt = pc->pos + u_s[q] * pc->tx + v_s[q] * pc->ty;
                    simd_double3 const rv = pr->pos - y_pt;
                    double const rq = fmax(1.0e-3, simd_length(rv));
                    double const inv_rq = simd_recip(rq);
                    simd_double3 const rh = rv * inv_rq;
                    simd_double3 const dpq = -rv;
                    double const rnq = simd_dot(rh, pr->n) * simd_dot(rh, pc->n);

                    rq_s[q]  = rq;
                    ws_s[q]  = -k_imag_neg * rq;
                    c0_s[q]  = fma(-3.0, rnq, ndot);
                    rn_s[q]  = rnq;
                    hgx_s[q] = 0.5 * sub_ax * (simd_dot(dpq, pc->tx) * inv_rq);
                    hgy_s[q] = 0.5 * sub_ay * (simd_dot(dpq, pc->ty) * inv_rq);
                }
                int const n_sub_pts = SUB_PTS;
                vvexp(ws_s, ws_s, &n_sub_pts);
                for (int q = 0; q < SUB_PTS; ++q) {
                    double const inv_rq = simd_recip(rq_s[q]);
                    ws_s[q] *= (sub_area * (1.0 / (4.0 * M_PI))) * (inv_rq * inv_rq * inv_rq);
                }

                memcpy(np->r_v,        rq_s,  sizeof(rq_s));
                memcpy(np->w_static_v, ws_s,  sizeof(ws_s));
                memcpy(np->c0_v,       c0_s,  sizeof(c0_s));
                memcpy(np->rn_v,       rn_s,  sizeof(rn_s));
                memcpy(np->hax_gxr_v,  hgx_s, sizeof(hgx_s));
                memcpy(np->hay_gyr_v,  hgy_s, sizeof(hgy_s));
            } else {
                far_rows[col][fcnt] = row;
                fgx_s[fcnt] = 0.5 * pc->ax * gxr;
                fgy_s[fcnt] = 0.5 * pc->ay * gyr;
                fcnt++;
            }
        }
        {
            int const n_pan_i = N_PANELS;
            vvexp(w_stat_col_s, w_stat_col_s, &n_pan_i);
            w_stat_col_s[col] = 0.0;
            double const area_4pi = pc->area * (1.0 / (4.0 * M_PI));
            for (int32_t row = 0; row < N_PANELS; row++) {
                if (row == col) continue;
                double const inv_R = simd_recip(R_col_s[row]);
                w_stat_col_s[row] *= area_4pi * (inv_R * inv_R * inv_R);
            }
        }

        near_count[col] = total_near - near_start[col];
        far_count[col]  = fcnt;
        memcpy(far_hax_gxr_v[col], fgx_s, sizeof(fgx_s));
        memcpy(far_hay_gyr_v[col], fgy_s, sizeof(fgy_s));
        memcpy(base_R_v[col],      R_col_s,      sizeof(R_col_s));
        memcpy(base_w_stat_v[col], w_stat_col_s, sizeof(w_stat_col_s));
        memcpy(base_c0_v[col],     c0_col_s,     sizeof(c0_col_s));
        memcpy(base_rn_v[col],     rn_col_s,     sizeof(rn_col_s));
    }

    double min_dist = 100.0;
    double R_dir_zm[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS] = {{0}};
    double p_free_amp_zm[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS] = {{0}};
    double rim_damp_zm[PSP_BEM_MAX_ZONES][PSP_BEM_MAX_MICS] = {{0}};
    for (int32_t z = 0; z < ZONES; z++) {
        for (int32_t ch = 0; ch < M_MICS; ch++) {
            double const d = simd_distance(v_zones[z], v_mics[ch]);
            if (d < min_dist) min_dist = d;
            double const r_dir = fmax(0.05, d);
            R_dir_zm[z][ch] = r_dir;
            p_free_amp_zm[z][ch] = (rho0 / (4.0 * M_PI * r_dir)) * exp(-k_imag_neg * r_dir);
            rim_damp_zm[z][ch] = exp(-k_imag_neg * dR_rim[z][ch]);
        }
    }
    /* Shared time origin with forte_room.c (earliest direct arrival lands at sample +8.0) */
    const double t_pre_offset = fmax(0.0, (min_dist / c0) - (8.0 / fs));

    /* Open-bottom finite soundboard front-to-back dipole short-circuit roll-off when case rim or baffle radius is active */
    const bool has_open_back_baffle = (bem->si.case_rim_depth_m > 0.005) || (bem->si.baffle_radius_m > 0.005);
    const double a_sb = (bem->si.baffle_radius_m > 0.005)
        ? bem->si.baffle_radius_m
        : sqrt(fmax(2.5e-3, total_lid_area) / M_PI);
    const double omega_baffle = c0 / (0.40 * a_sb);
    const bool has_louver_enclosure = (bem->si.hinge_axis == PSP_BEM_HINGE_LOUVER_X) &&
                                      (bem->si.case_rim_depth_m > 0.005);
    const double louver_closed_w = has_louver_enclosure
        ? (cospi(clampd(angle_deg * 1.625, 0.8, 78.0) / 180.0) * clampd(bem->si.reflectivity, 0.0, 1.0))
        : 0.0;
    const double omega_swell = 2.0 * M_PI * 520.0;

    const double f_nyq = 0.5 * fs;
    const double f_aa_lo = 0.85 * f_nyq;

    /* Frequency bins are independent: every bin writes only its own `H_dir` / `H_refl` slots, and all
     * mutable per-bin work (A_base, A_zone, rhs, ipiv, diagonal phase weights and the near-pair Green's
     * tensors) lives in per-worker scratch. Each bin runs the same operations in the same order as the
     * serial loop, so the FIRs are bit-identical for any worker count. Workers are capped so staging
     * never crowds the audio thread's performance cores. */
    typedef struct {
        simd_double4 diag_w_exp_re_v[PSP_BEM_NUM_PANELS][PSP_BEM_DIAG_VEC4];
        simd_double4 diag_w_exp_im_v[PSP_BEM_NUM_PANELS][PSP_BEM_DIAG_VEC4];
        double _Complex diag_exp_a[PSP_BEM_NUM_PANELS];
        double _Complex A_base[PSP_BEM_NUM_PANELS * PSP_BEM_NUM_PANELS];
        double _Complex A_zone[PSP_BEM_NUM_PANELS * PSP_BEM_NUM_PANELS];
        double _Complex rhs[PSP_BEM_NUM_PANELS];
        __LAPACK_int ipiv[PSP_BEM_NUM_PANELS];
        simd_double4 (*near_k_re)[SUB_VEC4];
        simd_double4 (*near_k_im)[SUB_VEC4];
    } BEMBinScratch;
    long const ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    long const usable = ncpu - 2L;
    size_t const workers = (size_t)(usable < 1L ? 1L : (usable > PSP_BEM_MAX_BIN_WORKERS ? PSP_BEM_MAX_BIN_WORKERS : usable));
    BEMBinScratch *scratch = (BEMBinScratch *)aligned_calloc32(workers, sizeof(BEMBinScratch));
    simd_double4 *near_k_buf = (simd_double4 *)aligned_calloc32(
        workers * (size_t)(total_near > 0 ? total_near : 1) * 2u * SUB_VEC4, sizeof(simd_double4));
    if (!scratch || !near_k_buf) {
        free(scratch);
        free(near_k_buf);
        free(near_pairs);
        free(rad_quad);
        free(H_dir); free(H_refl);
        free(fir_work); free(split_buf); free(unweight_buf);
        return false;
    }
    for (size_t w = 0; w < workers; w++) {
        simd_double4 *base = near_k_buf + w * (size_t)(total_near > 0 ? total_near : 1) * 2u * SUB_VEC4;
        scratch[w].near_k_re = (simd_double4 (*)[SUB_VEC4])base;
        scratch[w].near_k_im = (simd_double4 (*)[SUB_VEC4])(base + (size_t)(total_near > 0 ? total_near : 1) * SUB_VEC4);
    }
    __typeof__(&R_dir_zm[0]) const R_dir_zm_p = R_dir_zm;
    __typeof__(&R_pz[0]) const R_pz_p = R_pz;
    __typeof__(&base_R_v[0]) const base_R_v_p = base_R_v;
    __typeof__(&base_c0_v[0]) const base_c0_v_p = base_c0_v;
    __typeof__(&base_rn_v[0]) const base_rn_v_p = base_rn_v;
    __typeof__(&base_w_stat_v[0]) const base_w_stat_v_p = base_w_stat_v;
    __typeof__(&dR_rim[0]) const dR_rim_p = dR_rim;
    __typeof__(&diag_exp_neg_kia[0]) const diag_exp_neg_kia_p = diag_exp_neg_kia;
    __typeof__(&diag_r[0]) const diag_r_p = diag_r;
    __typeof__(&diag_w_damp_v[0]) const diag_w_damp_v_p = diag_w_damp_v;
    __typeof__(&exp_neg_ki_pz[0]) const exp_neg_ki_pz_p = exp_neg_ki_pz;
    __typeof__(&exp_pos_ki_pz[0]) const exp_pos_ki_pz_p = exp_pos_ki_pz;
    __typeof__(&far_count[0]) const far_count_p = far_count;
    __typeof__(&far_hax_gxr_v[0]) const far_hax_gxr_v_p = far_hax_gxr_v;
    __typeof__(&far_hay_gyr_v[0]) const far_hay_gyr_v_p = far_hay_gyr_v;
    __typeof__(&far_rows[0]) const far_rows_p = far_rows;
    __typeof__(&g_inc_x[0]) const g_inc_x_p = g_inc_x;
    __typeof__(&g_inc_y[0]) const g_inc_y_p = g_inc_y;
    __typeof__(&near_count[0]) const near_count_p = near_count;
    __typeof__(&near_start[0]) const near_start_p = near_start;
    __typeof__(&p_free_amp_zm[0]) const p_free_amp_zm_p = p_free_amp_zm;
    __typeof__(&panels[0]) const panels_p = panels;
    __typeof__(&rim_damp_zm[0]) const rim_damp_zm_p = rim_damp_zm;
    __typeof__(&rn_pz[0]) const rn_pz_p = rn_pz;
    __typeof__(&sin_inc[0]) const sin_inc_p = sin_inc;
    __typeof__(&v_zones[0]) const v_zones_p = v_zones;
    __typeof__(&col_sub_u_v[0]) const col_sub_u_v_p = col_sub_u_v;
    __typeof__(&col_sub_v_v[0]) const col_sub_v_v_p = col_sub_v_v;
    dispatch_queue_t const bin_queue = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
    dispatch_apply(workers, bin_queue, ^(size_t worker) {
        BEMBinScratch *const wk = &scratch[worker];
        for (int32_t bin = (int32_t)worker; bin < N_BINS; bin += (int32_t)workers) {
                double const freq = ((double)bin * fs) / (double)N_FFT;
                double aa_win = 1.0;
                if (freq >= f_nyq) {
                    aa_win = 0.0;
                } else if (freq > f_aa_lo) {
                    aa_win = 0.5 * (1.0 + cospi((freq - f_aa_lo) / (f_nyq - f_aa_lo)));
                }

                if (aa_win <= 0.0) {
                    continue;
                }

                double const omega = 2.0 * M_PI * freq;
                double const k_real = omega / c0;
                double _Complex const s_lap = sigma_lap + I * omega;
                double _Complex const k_c = k_real - I * k_imag_neg;
                double _Complex const baffle_tf = has_open_back_baffle ? (s_lap / (s_lap + omega_baffle)) : 1.0;
                double _Complex const swell_tf = (louver_closed_w > 1.0e-5)
                    ? ((1.0 - louver_closed_w) + louver_closed_w * (0.52 * omega_swell / (s_lap + omega_swell)))
                    : 1.0;
                double _Complex const phase_advance = aa_win * baffle_tf * swell_tf * cexp(s_lap * t_pre_offset);

                simd_double4 const kr_v  = (simd_double4)k_real;
                simd_double4 const nkr_v = (simd_double4)(-k_real);
                simd_double4 const ki_v  = (simd_double4)k_imag_neg;
                simd_double4 const kc2_re_v = (simd_double4)(k_real * k_real - k_imag_neg * k_imag_neg);
                simd_double4 const kc2_im_v = (simd_double4)(-2.0 * k_real * k_imag_neg);

                /* 1. Assemble zone-independent 3D off-diagonal base matrix wk->A_base & diagonal phase weights in SIMD */
                for (int32_t col = 0; col < N_PANELS; col++) {
                    double const a_eq = panels_p[col].a_eq;
                    double sa_a, ca_a;
                    sincos(-k_real * a_eq, &sa_a, &ca_a);
                    wk->diag_exp_a[col] = diag_exp_neg_kia_p[col] * (ca_a + I * sa_a);

                    const simd_double4 *dr_v = (const simd_double4 *)diag_r_p[col];
                    for (int b = 0; b < PSP_BEM_DIAG_VEC4; b++) {
                        simd_double4 sv, cv;
                        psp_simd_sincos_d4(nkr_v * dr_v[b], &sv, &cv);
                        wk->diag_w_exp_re_v[col][b] = diag_w_damp_v_p[col][b] * cv;
                        wk->diag_w_exp_im_v[col][b] = diag_w_damp_v_p[col][b] * sv;
                    }

                    double a_re_s[PSP_BEM_PANEL_PAD] __attribute__((aligned(32)));
                    double a_im_s[PSP_BEM_PANEL_PAD] __attribute__((aligned(32)));
                    for (int b = 0; b < PSP_BEM_PANEL_VEC4; b++) {
                        simd_double4 const R_v = base_R_v_p[col][b];
                        simd_double4 const R2_v = R_v * R_v;
                        simd_double4 const ikr_re = 1.0 + ki_v * R_v;
                        simd_double4 const ikr_im = kr_v * R_v;
                        simd_double4 const c0_v = base_c0_v_p[col][b];
                        simd_double4 const rn_r2 = base_rn_v_p[col][b] * R2_v;
                        simd_double4 const ten_re = c0_v * ikr_re + rn_r2 * kc2_re_v;
                        simd_double4 const ten_im = c0_v * ikr_im + rn_r2 * kc2_im_v;

                        simd_double4 sv, cv;
                        psp_simd_sincos_d4(nkr_v * R_v, &sv, &cv);
                        simd_double4 const ws = base_w_stat_v_p[col][b];
                        ((simd_double4 *)a_re_s)[b] = ws * (ten_re * cv - ten_im * sv);
                        ((simd_double4 *)a_im_s)[b] = ws * (ten_re * sv + ten_im * cv);
                    }
                    for (int32_t row = 0; row < N_PANELS; row++) {
                        wk->A_base[col * N_PANELS + row] = (row == col) ? 0.0 : (a_re_s[row] + I * a_im_s[row]);
                    }
                }

                /* 2. Precompute zone-independent 3x3 sub-tile Green's tensors once per bin (shared across all 8 zones) */
                for (int32_t idx = 0; idx < total_near; idx++) {
                    const NearPanelPairSIMD *np = &near_pairs[idx];
                    for (int b = 0; b < SUB_VEC4; b++) {
                        simd_double4 const r_v = np->r_v[b];
                        simd_double4 const r2_v = r_v * r_v;
                        simd_double4 const ikr_re = 1.0 + ki_v * r_v;
                        simd_double4 const ikr_im = kr_v * r_v;
                        simd_double4 const c0_v = np->c0_v[b];
                        simd_double4 const rn_r2 = np->rn_v[b] * r2_v;
                        simd_double4 const ten_re = c0_v * ikr_re + rn_r2 * kc2_re_v;
                        simd_double4 const ten_im = c0_v * ikr_im + rn_r2 * kc2_im_v;

                        simd_double4 sv, cv;
                        psp_simd_sincos_d4(nkr_v * r_v, &sv, &cv);
                        simd_double4 const ws = np->w_static_v[b];
                        wk->near_k_re[idx][b] = ws * (ten_re * cv - ten_im * sv);
                        wk->near_k_im[idx][b] = ws * (ten_re * sv + ten_im * cv);
                    }
                }

                for (int32_t z = 0; z < ZONES; z++) {
                    simd_double3 const v_src = v_zones_p[z];

                    /* Factor e^(i k_c (R_pz_p[z][row] - R_pz_p[z][col])) = epos_pz[row] * eneg_pz[col] across 8 x simd_double4 */
                    double sin_pz[PSP_BEM_PANEL_PAD] __attribute__((aligned(32)));
                    double cos_pz[PSP_BEM_PANEL_PAD] __attribute__((aligned(32)));
                    const simd_double4 *rpz_v = (const simd_double4 *)R_pz_p[z];
                    for (int b = 0; b < PSP_BEM_PANEL_VEC4; b++) {
                        psp_simd_sincos_d4(kr_v * rpz_v[b], (simd_double4 *)sin_pz + b, (simd_double4 *)cos_pz + b);
                    }
                    double _Complex epos_pz[PSP_BEM_NUM_PANELS];
                    double _Complex eneg_pz[PSP_BEM_NUM_PANELS];
                    for (int32_t e = 0; e < N_PANELS; e++) {
                        epos_pz[e] = exp_pos_ki_pz_p[z][e] * (cos_pz[e] + I * sin_pz[e]);
                        eneg_pz[e] = exp_neg_ki_pz_p[z][e] * (cos_pz[e] - I * sin_pz[e]);
                    }

                    for (int32_t col = 0; col < N_PANELS; col++) {
                        const BEMPanel3D *pan_c = &panels_p[col];
                        double const r_col = R_pz_p[z][col];
                        double const gx_c = g_inc_x_p[z][col];
                        double const gy_c = g_inc_y_p[z][col];
                        double _Complex const eneg_col = eneg_pz[col];

                        wk->A_zone[col * N_PANELS + col] =
                            exact_oblique_disk_diag(k_c, k_real, sin_inc_p[z][col], pan_c->a_eq,
                                                    wk->diag_exp_a[col], diag_r_p[col],
                                                    wk->diag_w_exp_re_v[col], wk->diag_w_exp_im_v[col])
                            - pan_c->compliance;

                        /* Far off-diagonal rows evaluated contiguously in simd_double4 _simd_sinc blocks */
                        int32_t const fcnt = far_count_p[col];
                        if (fcnt > 0) {
                            int32_t const fvec = (fcnt + 3) >> 2;
                            simd_double4 const hax_gxc_v = (simd_double4)(0.5 * pan_c->ax * gx_c);
                            simd_double4 const hay_gyc_v = (simd_double4)(0.5 * pan_c->ay * gy_c);
                            double ws_far[PSP_BEM_PANEL_PAD] __attribute__((aligned(32)));
                            for (int32_t b = 0; b < fvec; b++) {
                                simd_double4 const sx = kr_v * (hax_gxc_v + far_hax_gxr_v_p[col][b]);
                                simd_double4 const sy = kr_v * (hay_gyc_v + far_hay_gyr_v_p[col][b]);
                                ((simd_double4 *)ws_far)[b] = _simd_sinc2(sx, sy);
                            }
                            for (int32_t fi = 0; fi < fcnt; fi++) {
                                int32_t const row = far_rows_p[col][fi];
                                wk->A_zone[col * N_PANELS + row] =
                                    wk->A_base[col * N_PANELS + row] * (epos_pz[row] * eneg_col) * ws_far[fi];
                            }
                        }

                        /* Near-neighbor high-aspect-ratio pairs evaluated in 3 x simd_double4 contiguous sub-tiles */
                        int32_t const ncnt = near_count_p[col];
                        if (ncnt > 0) {
                            simd_double4 const gxc_v = (simd_double4)gx_c;
                            simd_double4 const gyc_v = (simd_double4)gy_c;
                            simd_double4 const hax_sub_gxc_v = (simd_double4)((0.5 * pan_c->ax / (double)SUB_NX) * gx_c);
                            simd_double4 const hay_sub_gyc_v = (simd_double4)((0.5 * pan_c->ay / (double)SUB_NY) * gy_c);

                            simd_double4 inc_sin_v[SUB_VEC4];
                            simd_double4 inc_cos_v[SUB_VEC4];
                            for (int b = 0; b < SUB_VEC4; b++) {
                                simd_double4 const inc_ph = nkr_v * (col_sub_u_v_p[col][b] * gxc_v + col_sub_v_v_p[col][b] * gyc_v);
                                psp_simd_sincos_d4(inc_ph, &inc_sin_v[b], &inc_cos_v[b]);
                            }

                            int32_t const nstart = near_start_p[col];
                            for (int32_t ni = 0; ni < ncnt; ni++) {
                                const NearPanelPairSIMD *np = &near_pairs[nstart + ni];
                                simd_double4 sum_re = 0.0;
                                simd_double4 sum_im = 0.0;
                                for (int b = 0; b < SUB_VEC4; b++) {
                                    simd_double4 const sx = kr_v * (hax_sub_gxc_v + np->hax_gxr_v[b]);
                                    simd_double4 const sy = kr_v * (hay_sub_gyc_v + np->hay_gyr_v[b]);
                                    simd_double4 const ws = _simd_sinc2(sx, sy);
                                    simd_double4 const kre = wk->near_k_re[nstart + ni][b];
                                    simd_double4 const kim = wk->near_k_im[nstart + ni][b];
                                    sum_re = fma(ws, fma(kre, inc_cos_v[b], -kim * inc_sin_v[b]), sum_re);
                                    sum_im = fma(ws, fma(kre, inc_sin_v[b],  kim * inc_cos_v[b]), sum_im);
                                }
                                double _Complex const sub_sum = simd_reduce_add(sum_re) + I * simd_reduce_add(sum_im);
                                int32_t const row = np->row;
                                wk->A_zone[col * N_PANELS + row] = sub_sum * (epos_pz[row] * eneg_col);
                            }
                        }

                        /* Spherical-basis collocated normal incident derivative -dp_free/dn * e^(+i k_c r_col) */
                        wk->rhs[col] = (rho0 / (4.0 * M_PI)) * (rn_pz_p[z][col] / (r_col * r_col * r_col))
                                   * (1.0 + I * k_c * r_col);
                    }

                    __LAPACK_int n_lp = (__LAPACK_int)N_PANELS;
                    __LAPACK_int nrhs = 1;
                    __LAPACK_int info = 0;
                    zgesv_(&n_lp, &nrhs,
                           (__LAPACK_double_complex *)wk->A_zone, &n_lp, wk->ipiv,
                           (__LAPACK_double_complex *)wk->rhs,  &n_lp, &info);

                    for (int32_t ch = 0; ch < M_MICS; ch++) {
                        double _Complex p_scat_dir = 0.0;
                        double _Complex p_scat_refl = 0.0;

                        if (info == 0) {
                            for (int32_t e = 0; e < N_PANELS; e++) {
                                double _Complex const mu_tilde = wk->rhs[e];
                                const PrecompRadQuad *rq = &rad_quad[(z * M_MICS + ch) * N_PANELS + e];

                                simd_double4 acc_re = 0.0;
                                simd_double4 acc_im = 0.0;
                                for (int b = 0; b < PSP_BEM_GL2D_VEC4; b++) {
                                    simd_double4 const sinc_2d = _simd_sinc2(kr_v * rq->gx_sub_v[b], kr_v * rq->gy_sub_v[b]);
                                    simd_double4 const sc = sinc_2d * rq->base_damped_v[b];
                                    simd_double4 sin_v, cos_v;
                                    psp_simd_sincos_d4(nkr_v * rq->r_tot_v[b], &sin_v, &cos_v);
                                    simd_double4 const ikrm_re = rq->rm_re_v[b];
                                    simd_double4 const ikrm_im = kr_v * rq->r_mic_v[b];
                                    acc_re = fma(sc, fma(ikrm_re, cos_v, -ikrm_im * sin_v), acc_re);
                                    acc_im = fma(sc, fma(ikrm_re, sin_v,  ikrm_im * cos_v), acc_im);
                                }

                                double _Complex const panel_int = simd_reduce_add(acc_re) + I * simd_reduce_add(acc_im);
                                double _Complex const p_pan = mu_tilde * panel_int;
                                double const w_in = rq->inner_weight;
                                p_scat_dir  += (1.0 - w_in) * p_pan;
                                p_scat_refl += w_in * p_pan;
                            }
                        }

                        double const R_dir = R_dir_zm_p[z][ch];
                        double const detour = dR_rim_p[z][ch];
                        double s_dir, c_dir;
                        sincos(-k_real * R_dir, &s_dir, &c_dir);
                        double _Complex rim_diff = 1.0;
                        if (detour > 1.0e-5) {
                            /* Causal minimum-phase Sommerfeld/Keller edge diffraction over the case rim lip */
                            double s_rim, c_rim;
                            sincos(-k_real * detour, &s_rim, &c_rim);
                            rim_diff = (rim_damp_zm_p[z][ch] * (c_rim + I * s_rim))
                                     / csqrt(1.0 + (2.0 / M_PI) * I * k_c * detour);
                        }
                        double _Complex const p_free = (p_free_amp_zm_p[z][ch] * (c_dir + I * s_dir)) * rim_diff;

                        size_t const idx = (size_t)((z * M_MICS + ch) * N_BINS + bin);
                        H_dir[idx]  = (p_free + p_scat_dir) * phase_advance;
                        H_refl[idx] = p_scat_refl * phase_advance;
                    }
                }
            }
    });
    free(scratch);
    free(near_k_buf);

    free(near_pairs);

    /* Enforce real values at DC (s = sigma + i*0) and Nyquist */
    for (int32_t z = 0; z < ZONES; z++) {
        for (int32_t ch = 0; ch < M_MICS; ch++) {
            size_t const base = (size_t)((z * M_MICS + ch) * N_BINS);
            H_dir[base + 0]  = creal(H_dir[base + 0]);
            H_refl[base + 0] = creal(H_refl[base + 0]);
            H_dir[base + N_BINS - 1]  = 0.0;
            H_refl[base + N_BINS - 1] = 0.0;
        }
    }

    double const inv_nfft = 1.0 / (double)N_FFT;
    {
        double const step_s = sigma_lap / fs;
        int const n_fft_i = (int)N_FFT;
        vDSP_vrampD(&(double const){0.0}, &step_s, unweight_buf, 1, (vDSP_Length)N_FFT);
        vvexp(unweight_buf, unweight_buf, &n_fft_i);
        vDSP_vsmulD(unweight_buf, 1, &inv_nfft, unweight_buf, 1, (vDSP_Length)N_FFT);
    }

    const vDSP_Length half_n = (vDSP_Length)(N_FFT / 2);
    double *split_re = split_buf;
    double *split_im = split_buf + half_n;
    DSPDoubleSplitComplex split = {split_re, split_im};

    double const part_prescale = 1.0 / (4.0 * (2.0 * (double)PSP_BEM_PART_LEN));
    double g_pad[2 * PSP_BEM_PART_LEN] __attribute__((aligned(16)));

    memset(bem->fir_direct_rev, 0, sizeof(bem->fir_direct_rev));
    memset(bem->fir_refl_rev, 0, sizeof(bem->fir_refl_rev));
    memset(bem->head_dir_rev, 0, sizeof(bem->head_dir_rev));
    memset(bem->head_refl_rev, 0, sizeof(bem->head_refl_rev));

    for (int32_t z = 0; z < ZONES; z++) {
        for (int32_t ch = 0; ch < M_MICS; ch++) {
            /* Earliest physical wavefront arrival and Huygens open-space tail bound for (z, ch) */
            double const r_first = simd_distance(v_zones[z], v_mics[ch]) + dR_rim[z][ch];
            double const n_arrival = ((r_first / c0) - t_pre_offset) * fs;
            int32_t const n_guard_end = (int32_t)floor(fmax(0.0, n_arrival - 6.0));

            double const n_last_scat = ((max_r_lid[z][ch] / c0) - t_pre_offset) * fs;
            int32_t tail_start = (int32_t)ceil(n_last_scat + 0.0045 * fs);
            int32_t tail_end   = tail_start + (int32_t)ceil(0.0030 * fs);
            if (tail_end > N_FFT) tail_end = N_FFT;
            if (tail_start > tail_end - 8) tail_start = (tail_end > 8) ? (tail_end - 8) : 0;

            const double _Complex *specs[2] = {
                &H_dir[(z * M_MICS + ch) * N_BINS],
                &H_refl[(z * M_MICS + ch) * N_BINS]
            };

            for (int kind = 0; kind < 2; kind++) {
                const double _Complex *hs = specs[kind];

                /* Exact 1.0x DC & Nyquist packing for vDSP_fft_zripD Inverse */
                split_re[0] = creal(hs[0]);
                split_im[0] = creal(hs[N_BINS - 1]);
                DSPDoubleSplitComplex tail_split = {split_re + 1, split_im + 1};
                vDSP_ctozD((const DSPDoubleComplex *)(hs + 1), 2, &tail_split, 1, half_n - 1);

                vDSP_fft_zripD(bem->fft_setup, &split, 1, bem->fft_log2n, kFFTDirection_Inverse);
                vDSP_ztocD(&split, 1, (DSPDoubleComplex *)fir_work, 2, half_n);

                /* Undo Laplace attenuation e^(+sigma * n / fs) / N_FFT */
                vDSP_vmulD(fir_work, 1, unweight_buf, 1, fir_work, 1, (vDSP_Length)N_FFT);

                /* 1. Enforce Fermat causal silence ahead of compact anti-aliasing mainlobe */
                if (n_guard_end > 0) {
                    int32_t const fade_start = (n_guard_end > 3) ? (n_guard_end - 3) : 0;
                    if (fade_start > 0) {
                        vDSP_vclrD(fir_work, 1, (vDSP_Length)(fade_start < N_FFT ? fade_start : N_FFT));
                    }
                    int32_t const fade_len = n_guard_end - fade_start;
                    for (int32_t k = 0; k < fade_len && (fade_start + k) < N_FFT; k++) {
                        double const w = 0.5 * (1.0 - cospi((double)k / (double)fade_len));
                        fir_work[fade_start + k] *= w;
                    }
                } else {
                    fir_work[0] = 0.0;
                }

                /* 2. Smooth 3D Huygens open-space completion taper */
                int32_t const fade_out_len = fmax(1, tail_end - tail_start);
                for (int32_t n = tail_start; n < tail_end; n++) {
                    double const u = (double)(n - tail_start) / (double)fade_out_len;
                    fir_work[n] *= 0.5 * (1.0 + cospi(u));
                }
                if (tail_end < N_FFT) {
                    vDSP_vclrD(fir_work + tail_end, 1, (vDSP_Length)(N_FFT - tail_end));
                }

                double peak_abs = 0.0;
                vDSP_maxmgvD(fir_work, 1, &peak_abs, (vDSP_Length)N_FFT);
                double const eps_floor = fmax(1.0e-15, peak_abs * 1.0e-8);
                for (int32_t n = 0; n < N_FFT; n++) {
                    if (fabs(fir_work[n]) < eps_floor) {
                        fir_work[n] = 0.0;
                    }
                }

                /* Populate reversed 256-tap diagnostics preview */
                double *diag_rev = (kind == 0) ? bem->fir_direct_rev[z][ch] : bem->fir_refl_rev[z][ch];
                int32_t const n_diag = (N_FFT < PSP_BEM_FIR_LEN) ? N_FFT : PSP_BEM_FIR_LEN;
                memcpy(diag_rev + (PSP_BEM_FIR_LEN - n_diag), fir_work, (size_t)n_diag * sizeof(double));
                vDSP_vrvrsD(diag_rev + (PSP_BEM_FIR_LEN - n_diag), 1, (vDSP_Length)n_diag);

                /* Populate reversed 64-tap zero-latency head kernel & support bounds */
                double *head_rev = (kind == 0) ? bem->head_dir_rev[z][ch] : bem->head_refl_rev[z][ch];
                memcpy(head_rev, fir_work, PSP_BEM_PART_LEN * sizeof(double));
                vDSP_vrvrsD(head_rev, 1, PSP_BEM_PART_LEN);
                if (kind == 0) {
                    compute_fir_support(head_rev, PSP_BEM_PART_LEN, &bem->dir_offset[z][ch], &bem->dir_len[z][ch]);
                } else {
                    compute_fir_support(head_rev, PSP_BEM_PART_LEN, &bem->refl_offset[z][ch], &bem->refl_len[z][ch]);
                }

                /* Populate 128-pt overlap-save FFT partitions p = 1 .. num_parts - 1 */
                for (int32_t pt = 0; pt < P_TAIL; pt++) {
                    const double *slice = fir_work + (size_t)(pt + 1) * PSP_BEM_PART_LEN;
                    double part_max = 0.0;
                    vDSP_maxmgvD(slice, 1, &part_max, PSP_BEM_PART_LEN);

                    size_t const slot_idx =
                        (((size_t)ch * (size_t)P_TAIL + (size_t)pt) * (size_t)ZONES + (size_t)z) * 2u + (size_t)kind;
                    double *h_re = bem->tail_spec + slot_idx * (size_t)(2 * PSP_BEM_PART_LEN);
                    double *h_im = h_re + PSP_BEM_PART_LEN;

                    if (part_max == 0.0) {
                        bem->tail_active[slot_idx] = 0;
                        memset(h_re, 0, (size_t)(2 * PSP_BEM_PART_LEN) * sizeof(double));
                    } else {
                        bem->tail_active[slot_idx] = 1;
                        memcpy(g_pad, slice, PSP_BEM_PART_LEN * sizeof(double));
                        memset(g_pad + PSP_BEM_PART_LEN, 0, PSP_BEM_PART_LEN * sizeof(double));
                        DSPDoubleSplitComplex h_sp = {h_re, h_im};
                        vDSP_ctozD((const DSPDoubleComplex *)g_pad, 2, &h_sp, 1, PSP_BEM_PART_LEN);
                        vDSP_fft_zripD(bem->part_fft_setup, &h_sp, 1, 7, kFFTDirection_Forward);
                        vDSP_vsmulD(h_re, 1, &part_prescale, h_re, 1, 2 * PSP_BEM_PART_LEN);
                    }
                }
            }
        }
    }

    free(unweight_buf);
    free(rad_quad);
    free(H_dir);
    free(H_refl);
    free(fir_work);
    free(split_buf);
    return true;
}

bool psp_screen_bem_init(PSPScreenBEM *bem,
                         const PSPScreenBEMParamsSI *params,
                         int32_t num_zones,
                         const double (*zone_centers_xyz_m)[3],
                         double fs_out) {
    if (!bem || !params || !zone_centers_xyz_m) return false;
    memset(bem, 0, sizeof(PSPScreenBEM));
    bem->si = *params;
    bem->num_zones = clamp_zones(num_zones);
    bem->si.num_mics = clamp_mics(params->num_mics > 0 ? params->num_mics : 2);
    bem->fs_out = (fs_out > 8000.0) ? fs_out : 48000.0;

    bem->refl_cur = clampd(params->reflectivity, 0.0, 1.2);
    bem->refl_step = 0.0;

    double const fc = 1800.0 + 14000.0 * clampd(params->surface_brightness, 0.0, 1.0);
    bem->refl_lp_coeff = 1.0 - exp(-2.0 * M_PI * fc / bem->fs_out);

    if (!psp_screen_bem_solve_firs(bem, zone_centers_xyz_m)) {
        psp_screen_bem_destroy(bem);
        return false;
    }
    return true;
}

bool psp_screen_bem_load_firs(PSPScreenBEM *bem,
                              int32_t num_zones,
                              int32_t num_mics,
                              int32_t fir_len,
                              double fs_out,
                              double reflectivity,
                              double brightness,
                              const double *h_dir,
                              const double *h_refl) {
    if (!bem || !h_dir || !h_refl) return false;
    if (fir_len < PSP_BEM_PART_LEN || fir_len > PSP_BEM_MAX_FIR_LEN || (fir_len & (fir_len - 1)) != 0) {
        return false;
    }

    const int32_t ZONES = clamp_zones(num_zones);
    const int32_t MICS  = clamp_mics(num_mics);
    const double fs     = (fs_out > 8000.0) ? fs_out : 48000.0;
    const int32_t N_FFT = fir_len;
    const int32_t NUM_PARTS = N_FFT / PSP_BEM_PART_LEN;
    const int32_t P_TAIL = NUM_PARTS - 1;
    vDSP_Length log2n = 0;
    while ((1 << log2n) < N_FFT) log2n++;

    bem->num_zones = ZONES;
    bem->si.num_mics = MICS;
    bem->fs_out = fs;
    bem->si.reflectivity = clampd(reflectivity, 0.0, 1.2);
    bem->si.surface_brightness = clampd(brightness, 0.0, 1.0);
    bem->refl_cur = bem->si.reflectivity;
    bem->refl_step = 0.0;
    double const fc = 1800.0 + 14000.0 * bem->si.surface_brightness;
    bem->refl_lp_coeff = 1.0 - exp(-2.0 * M_PI * fc / fs);

    bem->fir_len = N_FFT;
    bem->num_parts = NUM_PARTS;

    if (!bem->fft_setup || bem->fft_log2n != log2n) {
        if (bem->fft_setup) vDSP_destroy_fftsetupD(bem->fft_setup);
        bem->fft_setup = vDSP_create_fftsetupD(log2n, kFFTRadix2);
        bem->fft_log2n = log2n;
    }
    if (!bem->part_fft_setup) {
        bem->part_fft_setup = vDSP_create_fftsetupD(7, kFFTRadix2);
    }
    if (!bem->fft_setup || !bem->part_fft_setup) return false;

    size_t const active_elems = (P_TAIL > 0) ? ((size_t)MICS * (size_t)P_TAIL * (size_t)ZONES * 2u) : 1u;
    size_t const spec_elems   = active_elems * (size_t)(2 * PSP_BEM_PART_LEN);

    if (bem->tail_spec_elems < spec_elems) {
        free(bem->tail_spec);
        bem->tail_spec = (double *)calloc(spec_elems, sizeof(double));
        bem->tail_spec_elems = bem->tail_spec ? spec_elems : 0;
    } else if (bem->tail_spec) {
        memset(bem->tail_spec, 0, spec_elems * sizeof(double));
    }
    if (bem->tail_active_elems < active_elems) {
        free(bem->tail_active);
        bem->tail_active = (uint8_t *)calloc(active_elems, sizeof(uint8_t));
        bem->tail_active_elems = bem->tail_active ? active_elems : 0;
    } else if (bem->tail_active) {
        memset(bem->tail_active, 0, active_elems * sizeof(uint8_t));
    }
    if (!bem->tail_spec || !bem->tail_active) return false;

    memset(bem->fir_direct_rev, 0, sizeof(bem->fir_direct_rev));
    memset(bem->fir_refl_rev, 0, sizeof(bem->fir_refl_rev));
    memset(bem->head_dir_rev, 0, sizeof(bem->head_dir_rev));
    memset(bem->head_refl_rev, 0, sizeof(bem->head_refl_rev));
    memset(bem->dir_offset, 0, sizeof(bem->dir_offset));
    memset(bem->dir_len, 0, sizeof(bem->dir_len));
    memset(bem->refl_offset, 0, sizeof(bem->refl_offset));
    memset(bem->refl_len, 0, sizeof(bem->refl_len));

    double g_pad[2 * PSP_BEM_PART_LEN] __attribute__((aligned(16)));
    double const part_prescale = 0.25 / (double)(2 * PSP_BEM_PART_LEN);

    for (int32_t z = 0; z < ZONES; z++) {
        for (int32_t ch = 0; ch < MICS; ch++) {
            for (int kind = 0; kind < 2; kind++) {
                const double *src = ((kind == 0) ? h_dir : h_refl)
                    + ((size_t)z * (size_t)MICS + (size_t)ch) * (size_t)N_FFT;

                double *diag_rev = (kind == 0) ? bem->fir_direct_rev[z][ch] : bem->fir_refl_rev[z][ch];
                int32_t const n_diag = (N_FFT < PSP_BEM_FIR_LEN) ? N_FFT : PSP_BEM_FIR_LEN;
                memcpy(diag_rev + (PSP_BEM_FIR_LEN - n_diag), src, (size_t)n_diag * sizeof(double));
                vDSP_vrvrsD(diag_rev + (PSP_BEM_FIR_LEN - n_diag), 1, (vDSP_Length)n_diag);

                double *head_rev = (kind == 0) ? bem->head_dir_rev[z][ch] : bem->head_refl_rev[z][ch];
                memcpy(head_rev, src, PSP_BEM_PART_LEN * sizeof(double));
                vDSP_vrvrsD(head_rev, 1, PSP_BEM_PART_LEN);
                if (kind == 0) {
                    compute_fir_support(head_rev, PSP_BEM_PART_LEN, &bem->dir_offset[z][ch], &bem->dir_len[z][ch]);
                } else {
                    compute_fir_support(head_rev, PSP_BEM_PART_LEN, &bem->refl_offset[z][ch], &bem->refl_len[z][ch]);
                }

                for (int32_t pt = 0; pt < P_TAIL; pt++) {
                    const double *slice = src + (size_t)(pt + 1) * PSP_BEM_PART_LEN;
                    double part_max = 0.0;
                    vDSP_maxmgvD(slice, 1, &part_max, PSP_BEM_PART_LEN);

                    size_t const slot_idx =
                        (((size_t)ch * (size_t)P_TAIL + (size_t)pt) * (size_t)ZONES + (size_t)z) * 2u + (size_t)kind;
                    double *h_re = bem->tail_spec + slot_idx * (size_t)(2 * PSP_BEM_PART_LEN);
                    double *h_im = h_re + PSP_BEM_PART_LEN;

                    if (part_max == 0.0) {
                        bem->tail_active[slot_idx] = 0;
                        memset(h_re, 0, (size_t)(2 * PSP_BEM_PART_LEN) * sizeof(double));
                    } else {
                        bem->tail_active[slot_idx] = 1;
                        memcpy(g_pad, slice, PSP_BEM_PART_LEN * sizeof(double));
                        memset(g_pad + PSP_BEM_PART_LEN, 0, PSP_BEM_PART_LEN * sizeof(double));
                        DSPDoubleSplitComplex h_sp = {h_re, h_im};
                        vDSP_ctozD((const DSPDoubleComplex *)g_pad, 2, &h_sp, 1, PSP_BEM_PART_LEN);
                        vDSP_fft_zripD(bem->part_fft_setup, &h_sp, 1, 7, kFFTDirection_Forward);
                        vDSP_vsmulD(h_re, 1, &part_prescale, h_re, 1, 2 * PSP_BEM_PART_LEN);
                    }
                }
            }
        }
    }
    return true;
}

bool psp_screen_bem_clone_slot(const PSPScreenBEM *src, PSPScreenBEM *dst) {
    if (!src || !dst) return false;
    *dst = *src;
    dst->fft_setup = NULL;
    dst->part_fft_setup = NULL;
    dst->tail_spec = NULL;
    dst->tail_active = NULL;

    dst->fft_setup = vDSP_create_fftsetupD(src->fft_log2n, kFFTRadix2);
    dst->part_fft_setup = vDSP_create_fftsetupD(7, kFFTRadix2);
    if (!dst->fft_setup || !dst->part_fft_setup) {
        psp_screen_bem_destroy(dst);
        return false;
    }

    if (src->tail_spec && src->tail_spec_elems > 0) {
        dst->tail_spec = (double *)malloc(src->tail_spec_elems * sizeof(double));
        if (!dst->tail_spec) {
            psp_screen_bem_destroy(dst);
            return false;
        }
        memcpy(dst->tail_spec, src->tail_spec, src->tail_spec_elems * sizeof(double));
    }

    if (src->tail_active && src->tail_active_elems > 0) {
        dst->tail_active = (uint8_t *)malloc(src->tail_active_elems * sizeof(uint8_t));
        if (!dst->tail_active) {
            psp_screen_bem_destroy(dst);
            return false;
        }
        memcpy(dst->tail_active, src->tail_active, src->tail_active_elems * sizeof(uint8_t));
    }

    return true;
}

void psp_screen_bem_copy_runtime_state(const PSPScreenBEM *src, PSPScreenBEM *dst) {
    if (!src || !dst) return;
    memcpy(dst->head_hist_dir, src->head_hist_dir, sizeof(dst->head_hist_dir));
    memcpy(dst->head_hist_refl, src->head_hist_refl, sizeof(dst->head_hist_refl));
    memcpy(dst->block_prev_dir, src->block_prev_dir, sizeof(dst->block_prev_dir));
    memcpy(dst->block_cur_dir, src->block_cur_dir, sizeof(dst->block_cur_dir));
    memcpy(dst->block_prev_refl, src->block_prev_refl, sizeof(dst->block_prev_refl));
    memcpy(dst->block_cur_refl, src->block_cur_refl, sizeof(dst->block_cur_refl));
    memcpy(dst->fdl_dir_re, src->fdl_dir_re, sizeof(dst->fdl_dir_re));
    memcpy(dst->fdl_dir_im, src->fdl_dir_im, sizeof(dst->fdl_dir_im));
    memcpy(dst->fdl_refl_re, src->fdl_refl_re, sizeof(dst->fdl_refl_re));
    memcpy(dst->fdl_refl_im, src->fdl_refl_im, sizeof(dst->fdl_refl_im));
    memcpy(dst->refl_lp_state, src->refl_lp_state, sizeof(dst->refl_lp_state));
    memcpy(dst->dc_x, src->dc_x, sizeof(dst->dc_x));
    memcpy(dst->dc_y, src->dc_y, sizeof(dst->dc_y));
    dst->in_cursor = src->in_cursor;
    dst->fdl_head = src->fdl_head;
    dst->refl_cur = src->refl_cur;

    /* Evaluate dst's tail output from the shared FDL history using dst's newly solved partitions */
    eval_tail_partition_rt(dst);
}

void psp_screen_bem_destroy(PSPScreenBEM *bem) {
    if (!bem) return;
    if (bem->fft_setup) {
        vDSP_destroy_fftsetupD(bem->fft_setup);
        bem->fft_setup = NULL;
    }
    if (bem->part_fft_setup) {
        vDSP_destroy_fftsetupD(bem->part_fft_setup);
        bem->part_fft_setup = NULL;
    }
    if (bem->tail_spec) {
        free(bem->tail_spec);
        bem->tail_spec = NULL;
    }
    if (bem->tail_active) {
        free(bem->tail_active);
        bem->tail_active = NULL;
    }
    bem->tail_spec_elems = 0;
    bem->tail_active_elems = 0;
}

void psp_screen_bem_set_surface_character(PSPScreenBEM *bem,
                                          double reflectivity_0_to_1,
                                          double brightness_0_to_1,
                                          int32_t subvector_frames) {
    if (!bem) return;
    (void)subvector_frames;
    double const target_r = clampd(reflectivity_0_to_1, 0.0, 1.2);
    bem->si.reflectivity = target_r;
    bem->si.surface_brightness = clampd(brightness_0_to_1, 0.0, 1.0);
    bem->refl_step = 0.0;

    double const fc = 1800.0 + 14000.0 * bem->si.surface_brightness;
    bem->refl_lp_coeff = 1.0 - exp(-2.0 * M_PI * fc / fmax(8000.0, bem->fs_out));
}

void psp_screen_bem_reset_state(PSPScreenBEM *bem) {
    if (!bem) return;
    memset(bem->head_hist_dir, 0, sizeof(bem->head_hist_dir));
    memset(bem->head_hist_refl, 0, sizeof(bem->head_hist_refl));
    memset(bem->block_prev_dir, 0, sizeof(bem->block_prev_dir));
    memset(bem->block_cur_dir, 0, sizeof(bem->block_cur_dir));
    memset(bem->block_prev_refl, 0, sizeof(bem->block_prev_refl));
    memset(bem->block_cur_refl, 0, sizeof(bem->block_cur_refl));
    memset(bem->fdl_dir_re, 0, sizeof(bem->fdl_dir_re));
    memset(bem->fdl_dir_im, 0, sizeof(bem->fdl_dir_im));
    memset(bem->fdl_refl_re, 0, sizeof(bem->fdl_refl_re));
    memset(bem->fdl_refl_im, 0, sizeof(bem->fdl_refl_im));
    memset(bem->tail_out, 0, sizeof(bem->tail_out));
    memset(bem->refl_lp_state, 0, sizeof(bem->refl_lp_state));
    memset(bem->dc_x, 0, sizeof(bem->dc_x));
    memset(bem->dc_y, 0, sizeof(bem->dc_y));
    bem->in_cursor = 0;
    bem->fdl_head = 0;
}

void psp_screen_bem_step_block_multich(PSPScreenBEM *bem,
                                       const double *zone_vol_accel_block,
                                       double out_pressures_Pa[PSP_BEM_MAX_MICS][32],
                                       int32_t num_mics,
                                       int32_t frame_count) {
    if (!bem || !zone_vol_accel_block || !out_pressures_Pa || frame_count <= 0) return;
    if (frame_count > 32) frame_count = 32;

    const int32_t ZONES = clamp_zones(bem->num_zones > 0 ? bem->num_zones : 4);
    const int32_t M_req = clamp_mics(num_mics);
    const int32_t M_avail = clamp_mics(bem->si.num_mics > 0 ? bem->si.num_mics : 2);
    const int32_t M_eval = (M_req <= M_avail) ? M_req : M_avail;

    const int32_t B = PSP_BEM_PART_LEN;
    const double lp_a = bem->refl_lp_coeff;
    const double target_r = clampd(bem->si.reflectivity, 0.0, 1.2);
    const double refl_slew = 1.0 - exp(-1.0 / (0.004 * fmax(8000.0, bem->fs_out)));

    double refl_vec[32];
    double accum[PSP_BEM_MAX_MICS][32];
    double conv_tmp[32];
    double u_time[2 * PSP_BEM_PART_LEN] __attribute__((aligned(16)));

    int32_t offset = 0;
    while (offset < frame_count) {
        int32_t const cur = bem->in_cursor;
        int32_t const rem_part = B - cur;
        int32_t chunk = frame_count - offset;
        if (chunk > rem_part) chunk = rem_part;
        vDSP_Length const N_v = (vDSP_Length)chunk;

        for (int32_t i = 0; i < chunk; i++) {
            bem->refl_cur += refl_slew * (target_r - bem->refl_cur);
            refl_vec[i] = bem->refl_cur;
        }

        for (int32_t ch = 0; ch < M_eval; ch++) {
            memcpy(accum[ch], &bem->tail_out[ch][cur], (size_t)chunk * sizeof(double));
        }

        for (int32_t z = 0; z < ZONES; z++) {
            double *h_dir = bem->head_hist_dir[z];
            double *h_refl = bem->head_hist_refl[z];
            double *blk_dir = bem->block_cur_dir[z];
            double *blk_refl = bem->block_cur_refl[z];
            double lp_st = bem->refl_lp_state[z];

            for (int32_t i = 0; i < chunk; i++) {
                double const x_in = zone_vol_accel_block[(offset + i) * ZONES + z];
                lp_st += lp_a * (x_in - lp_st);
                double const x_rf = lp_st * refl_vec[i];

                h_dir[B - 1 + i] = x_in;
                h_refl[B - 1 + i] = x_rf;
                blk_dir[cur + i] = x_in;
                blk_refl[cur + i] = x_rf;
            }
            bem->refl_lp_state[z] = lp_st;

            for (int32_t ch = 0; ch < M_eval; ch++) {
                int32_t const d_len = bem->dir_len[z][ch];
                if (d_len > 0) {
                    int32_t const d_off = bem->dir_offset[z][ch];
                    vDSP_convD(h_dir + d_off, 1, bem->head_dir_rev[z][ch] + d_off, 1,
                               conv_tmp, 1, N_v, (vDSP_Length)d_len);
                    vDSP_vaddD(accum[ch], 1, conv_tmp, 1, accum[ch], 1, N_v);
                }

                int32_t const r_len = bem->refl_len[z][ch];
                if (r_len > 0) {
                    int32_t const r_off = bem->refl_offset[z][ch];
                    vDSP_convD(h_refl + r_off, 1, bem->head_refl_rev[z][ch] + r_off, 1,
                               conv_tmp, 1, N_v, (vDSP_Length)r_len);
                    vDSP_vaddD(accum[ch], 1, conv_tmp, 1, accum[ch], 1, N_v);
                }
            }

            memmove(h_dir, &h_dir[chunk], (size_t)(B - 1) * sizeof(double));
            memmove(h_refl, &h_refl[chunk], (size_t)(B - 1) * sizeof(double));
        }

        for (int32_t ch = 0; ch < M_eval; ch++) {
            double dx = bem->dc_x[ch];
            double dy = bem->dc_y[ch];
            for (int32_t i = 0; i < chunk; i++) {
                double const p = accum[ch][i];
                double const y = p - dx + 0.9986 * dy;
                dx = p;
                dy = y;
                out_pressures_Pa[ch][offset + i] = y;
            }
            bem->dc_x[ch] = dx;
            bem->dc_y[ch] = dy;
        }

        bem->in_cursor = cur + chunk;
        offset += chunk;

        /* Strictly at global multiples of B = 64 samples, push [prev | cur] into FDL & compute next tail */
        if (bem->in_cursor == B) {
            bem->in_cursor = 0;
            if (bem->num_parts > 1 && bem->part_fft_setup) {
                int32_t const new_head = (bem->fdl_head + PSP_BEM_MAX_PARTS - 1) & (PSP_BEM_MAX_PARTS - 1);
                bem->fdl_head = new_head;

                for (int32_t z = 0; z < ZONES; z++) {
                    memcpy(u_time, bem->block_prev_dir[z], B * sizeof(double));
                    memcpy(u_time + B, bem->block_cur_dir[z], B * sizeof(double));
                    memcpy(bem->block_prev_dir[z], bem->block_cur_dir[z], B * sizeof(double));
                    DSPDoubleSplitComplex u_dir_sp = {
                        bem->fdl_dir_re[new_head][z],
                        bem->fdl_dir_im[new_head][z]
                    };
                    vDSP_ctozD((const DSPDoubleComplex *)u_time, 2, &u_dir_sp, 1, B);
                    vDSP_fft_zripD(bem->part_fft_setup, &u_dir_sp, 1, 7, kFFTDirection_Forward);

                    memcpy(u_time, bem->block_prev_refl[z], B * sizeof(double));
                    memcpy(u_time + B, bem->block_cur_refl[z], B * sizeof(double));
                    memcpy(bem->block_prev_refl[z], bem->block_cur_refl[z], B * sizeof(double));
                    DSPDoubleSplitComplex u_refl_sp = {
                        bem->fdl_refl_re[new_head][z],
                        bem->fdl_refl_im[new_head][z]
                    };
                    vDSP_ctozD((const DSPDoubleComplex *)u_time, 2, &u_refl_sp, 1, B);
                    vDSP_fft_zripD(bem->part_fft_setup, &u_refl_sp, 1, 7, kFFTDirection_Forward);
                }

                eval_tail_partition_rt(bem);
            }
        }
    }

    for (int32_t ch = M_eval; ch < M_req; ch++) {
        memcpy(out_pressures_Pa[ch], out_pressures_Pa[ch % M_eval], (size_t)frame_count * sizeof(double));
    }
}

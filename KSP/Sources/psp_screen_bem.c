//
//  psp_screen_bem.c
//  MUTE — Generic 3D Phase-Extracted Open-Screen Helmholtz BEM & Arbitrary N-Mic FIR Convolver
//
#include <complex.h>
#include "psp_screen_bem.h"
#include "gl_quadrature.h"
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double clampd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline int32_t clamp_mics(int32_t n) {
    if (n < 1) return 1;
    if (n > PSP_BEM_MAX_MICS) return PSP_BEM_MAX_MICS;
    return n;
}

static inline int32_t clamp_zones(int32_t z) {
    if (z < 1) return 1;
    if (z > PSP_BEM_MAX_ZONES) return PSP_BEM_MAX_ZONES;
    return z;
}

bool psp_screen_bem_solve_firs(PSPScreenBEM *bem,
                               const double (*zone_centers_xyz_m)[3]) {
    if (!bem || !zone_centers_xyz_m) return false;

    const int32_t ZONES = clamp_zones(bem->num_zones > 0 ? bem->num_zones : 4);
    bem->num_zones = ZONES;
    const int32_t M_MICS = clamp_mics(bem->si.num_mics > 0 ? bem->si.num_mics : 2);
    bem->si.num_mics = M_MICS;

    const int32_t NX = PSP_BEM_SCREEN_NX;
    const int32_t NY = PSP_BEM_SCREEN_NY;
    const int32_t N_PANELS = PSP_BEM_NUM_PANELS;
    const int32_t N_FFT = PSP_BEM_FIR_LEN;
    const int32_t N_BINS = N_FFT / 2 + 1;

    const double fs = bem->fs_out;
    const double c0 = clampd(bem->si.speed_of_sound_m_s, 300.0, 400.0);
    const double rho0 = clampd(bem->si.air_density_kg_m3, 0.8, 1.6);

    const double angle_deg = clampd(bem->si.open_angle_deg, 0.0, 88.0);
    const double eff_deg = fmax(2.0, angle_deg);
    const double theta = eff_deg * (M_PI / 180.0);
    const double cos_t = cos(theta);
    const double sin_t = sin(theta);

    const simd_double3 v_tx = {cos_t,  0.0, sin_t};
    const simd_double3 v_ty = {0.0,    1.0, 0.0};
    const simd_double3 v_n  = {-sin_t, 0.0, cos_t};

    const double ax = fmax(0.05, bem->si.screen_width_x_m) / (double)NX;
    const double ay = fmax(0.05, bem->si.screen_length_y_m) / (double)NY;
    const double panel_area = ax * ay;
    const double inv_panel_area = 1.0 / panel_area;
    const double a_eq = sqrt(panel_area / M_PI);
    const simd_double2 panel_lo = {-0.5 * ax, -0.5 * ay};
    const simd_double2 panel_hi = {+0.5 * ax, +0.5 * ay};

    simd_double3 panel_pos[PSP_BEM_NUM_PANELS];
    for (int32_t iy = 0; iy < NY; iy++) {
        for (int32_t ix = 0; ix < NX; ix++) {
            int32_t idx = iy * NX + ix;
            double u_s = ((double)ix + 0.5) * ax;
            double v_s = ((double)iy + 0.5) * ay;
            panel_pos[idx] = (simd_double3){
                u_s * cos_t,
                v_s,
                bem->si.hinge_z_m + u_s * sin_t
            };
        }
    }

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

    double R_pz[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    double g_inc_x[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    double g_inc_y[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    simd_double2 src_proj[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    double src_standoff[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    double rhs_moment_r3[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];
    double rhs_moment_r2[PSP_BEM_MAX_ZONES][PSP_BEM_NUM_PANELS];

    gl_quadrature_t const * const gl2 = gl_quadrature_create(2);
    gl_quadrature_t const * const gl4 = gl_quadrature_create(4);
    gl_quadrature_t const * const gl6 = gl_quadrature_create(6);
    if (!gl2 || !gl4 || !gl6) {
        if (gl2) gl_quadrature_destroy(gl2);
        if (gl4) gl_quadrature_destroy(gl4);
        if (gl6) gl_quadrature_destroy(gl6);
        return false;
    }

    for (int32_t z = 0; z < ZONES; z++) {
        simd_double3 const vz = v_zones[z];
        for (int32_t e = 0; e < N_PANELS; e++) {
            simd_double3 const vp = panel_pos[e];
            simd_double3 const d = vp - vz;
            double const r_exact = fmax(1.0e-3, simd_length(d));
            R_pz[z][e] = r_exact;
            g_inc_x[z][e] = simd_dot(d, v_tx) / r_exact;
            g_inc_y[z][e] = simd_dot(d, v_ty) / r_exact;

            simd_double3 const rel = vz - vp;
            simd_double2 const proj = {simd_dot(rel, v_tx), simd_dot(rel, v_ty)};
            double const h_perp = fmax(0.01, fabs(simd_dot(rel, v_n)));
            src_proj[z][e] = proj;
            src_standoff[z][e] = h_perp;

            __complex double const moments = gl_quadrature_integrate_sinh(
                gl4, panel_lo, panel_hi, proj, h_perp,
                ^(simd_double2 const * _Nonnull const pts,
                  __complex double * _Nonnull const vals,
                  intptr_t const n2) {
                    for (intptr_t q = 0; q < n2; ++q) {
                        simd_double3 const r_vec = (vp + pts[q].x * v_tx + pts[q].y * v_ty) - vz;
                        double const R2 = fmax(1.0e-6, simd_length_squared(r_vec));
                        double const R = sqrt(R2);
                        double const rn = simd_dot(r_vec, v_n);
                        vals[q] = (rn / (R2 * R)) + I * (rn / R2);
                    }
                });
            rhs_moment_r3[z][e] = creal(moments) * inv_panel_area;
            rhs_moment_r2[z][e] = cimag(moments) * inv_panel_area;
        }
    }

    simd_double2 mic_proj[PSP_BEM_MAX_MICS][PSP_BEM_NUM_PANELS];
    double mic_standoff[PSP_BEM_MAX_MICS][PSP_BEM_NUM_PANELS];
    for (int32_t ch = 0; ch < M_MICS; ch++) {
        for (int32_t e = 0; e < N_PANELS; e++) {
            simd_double3 const rel = v_mics[ch] - panel_pos[e];
            mic_proj[ch][e] = (simd_double2){simd_dot(rel, v_tx), simd_dot(rel, v_ty)};
            mic_standoff[ch][e] = fmax(0.01, fabs(simd_dot(rel, v_n)));
        }
    }

    double min_dist = 100.0;
    for (int32_t z = 0; z < ZONES; z++) {
        for (int32_t ch = 0; ch < M_MICS; ch++) {
            double d = simd_distance(v_zones[z], v_mics[ch]);
            if (d < min_dist) min_dist = d;
        }
    }
    const double t_pre_offset = fmax(0.0, (min_dist / c0) - (8.0 / fs));

    size_t spec_elems = (size_t)(ZONES * M_MICS * N_BINS);
    double _Complex *H_dir = (double _Complex *)calloc(spec_elems, sizeof(double _Complex));
    double _Complex *H_refl = (double _Complex *)calloc(spec_elems, sizeof(double _Complex));
    double _Complex *A_base = (double _Complex *)malloc((size_t)(N_PANELS * N_PANELS) * sizeof(double _Complex));
    double _Complex *A_zone = (double _Complex *)malloc((size_t)(N_PANELS * N_PANELS) * sizeof(double _Complex));
    double _Complex *rhs_z  = (double _Complex *)malloc((size_t)N_PANELS * sizeof(double _Complex));
    __LAPACK_int *ipiv = (__LAPACK_int *)malloc((size_t)N_PANELS * sizeof(__LAPACK_int));

    if (!H_dir || !H_refl || !A_base || !A_zone || !rhs_z || !ipiv) {
        gl_quadrature_destroy(gl2); gl_quadrature_destroy(gl4); gl_quadrature_destroy(gl6);
        free(H_dir); free(H_refl); free(A_base); free(A_zone); free(rhs_z); free(ipiv);
        return false;
    }

    const double rim_enclosure_escape = 0.35 + 0.65 * clampd(angle_deg / 18.0, 0.0, 1.0);
    const double screen_open_vis = clampd((angle_deg - 2.5) / 34.0, 0.0, 1.0);
    const double panel_span = hypot(ax, ay);

    for (int32_t bin = 1; bin < N_BINS; bin++) {
        double const freq = ((double)bin * fs) / (double)N_FFT;
        double const omega = 2.0 * M_PI * freq;
        double const k_wav = omega / c0;
        double _Complex const phase_advance = cexp(I * omega * t_pre_offset);

        double const ka = k_wav * panel_span;
        gl_quadrature_t const * const gl_rad = (ka < 1.8) ? gl2 : ((ka < 5.5) ? gl4 : gl6);
        double const sub_ax = ax / (double)gl_rad->length;
        double const sub_ay = ay / (double)gl_rad->length;

        double _Complex const diag_val = -(cexp(-I * k_wav * a_eq) + I * k_wav * a_eq) / (2.0 * a_eq);
        for (int32_t col = 0; col < N_PANELS; col++) {
            for (int32_t row = 0; row < N_PANELS; row++) {
                if (row == col) {
                    A_base[col * N_PANELS + row] = diag_val;
                } else {
                    double const R = simd_distance(panel_pos[row], panel_pos[col]);
                    A_base[col * N_PANELS + row] =
                        panel_area * (1.0 + I * k_wav * R) * cexp(-I * k_wav * R) / (4.0 * M_PI * R * R * R);
                }
            }
        }

        for (int32_t z = 0; z < ZONES; z++) {
            simd_double3 const v_src = v_zones[z];

            for (int32_t col = 0; col < N_PANELS; col++) {
                double const r_col = R_pz[z][col];
                double const gx_c = g_inc_x[z][col];
                double const gy_c = g_inc_y[z][col];

                for (int32_t row = 0; row < N_PANELS; row++) {
                    if (row == col) {
                        A_zone[col * N_PANELS + row] = A_base[col * N_PANELS + row];
                    } else {
                        simd_double3 const dp = panel_pos[col] - panel_pos[row];
                        double const R = simd_length(dp);
                        double const gx_r = simd_dot(dp, v_tx) / R;
                        double const gy_r = simd_dot(dp, v_ty) / R;
                        double const w_sinc = _simd_sinc(0.5 * k_wav * (gx_c + gx_r) * ax)
                                            * _simd_sinc(0.5 * k_wav * (gy_c + gy_r) * ay);
                        double const d_phase = k_wav * (R_pz[z][row] - r_col);
                        A_zone[col * N_PANELS + row] =
                            A_base[col * N_PANELS + row] * cexp(I * d_phase) * w_sinc;
                    }
                }

                rhs_z[col] = (rho0 / (4.0 * M_PI))
                           * (rhs_moment_r3[z][col] + I * k_wav * rhs_moment_r2[z][col]);
            }

            __LAPACK_int n_lp = (__LAPACK_int)N_PANELS;
            __LAPACK_int nrhs = 1;
            __LAPACK_int info = 0;
            zgesv_(&n_lp, &nrhs,
                   (__LAPACK_double_complex *)A_zone, &n_lp, ipiv,
                   (__LAPACK_double_complex *)rhs_z,  &n_lp, &info);

            for (int32_t ch = 0; ch < M_MICS; ch++) {
                simd_double3 const v_mic = v_mics[ch];
                double _Complex p_scat = 0.0;

                if (info == 0) {
                    for (int32_t e = 0; e < N_PANELS; e++) {
                        double _Complex const mu_tilde = rhs_z[e];
                        simd_double3 const v_pan = panel_pos[e];

                        bool const src_closer = (src_standoff[z][e] < mic_standoff[ch][e]);
                        simd_double2 const proj = src_closer ? src_proj[z][e] : mic_proj[ch][e];
                        double const standoff   = src_closer ? src_standoff[z][e] : mic_standoff[ch][e];

                        double _Complex const panel_int = gl_quadrature_integrate_sinh(
                            gl_rad, panel_lo, panel_hi, proj, standoff,
                            ^(simd_double2 const * _Nonnull const pts,
                              __complex double * _Nonnull const vals,
                              intptr_t const n2) {
                                double phase_arr[36];
                                double sin_arr[36];
                                double cos_arr[36];
                                double amp_re[36];
                                double amp_im[36];

                                for (intptr_t q = 0; q < n2; ++q) {
                                    simd_double3 const v_sp = v_pan + pts[q].x * v_tx + pts[q].y * v_ty;
                                    simd_double3 const d_src = v_sp - v_src;
                                    simd_double3 const d_mic = v_mic - v_sp;

                                    double const R_src = fmax(0.01, simd_length(d_src));
                                    double const R_mic2 = fmax(1.0e-4, simd_length_squared(d_mic));
                                    double const R_mic = sqrt(R_mic2);

                                    double const tot_gx = simd_dot(d_src, v_tx) / R_src
                                                        - simd_dot(d_mic, v_tx) / R_mic;
                                    double const tot_gy = simd_dot(d_src, v_ty) / R_src
                                                        - simd_dot(d_mic, v_ty) / R_mic;

                                    double const sinc_2d = _simd_sinc(0.5 * k_wav * tot_gx * sub_ax)
                                                         * _simd_sinc(0.5 * k_wav * tot_gy * sub_ay);

                                    double const scale = sinc_2d * simd_dot(d_mic, v_n)
                                                       / (4.0 * M_PI * R_mic2 * R_mic);
                                    amp_re[q] = scale;
                                    amp_im[q] = scale * k_wav * R_mic;
                                    phase_arr[q] = -k_wav * (R_src + R_mic);
                                }

                                int const count_i = (int)n2;
                                vvsincos(sin_arr, cos_arr, phase_arr, &count_i);

                                for (intptr_t q = 0; q < n2; ++q) {
                                    double const c = cos_arr[q];
                                    double const s = sin_arr[q];
                                    vals[q] = (amp_re[q] * c - amp_im[q] * s)
                                            + I * (amp_re[q] * s + amp_im[q] * c);
                                }
                            });

                        p_scat += mu_tilde * panel_int;
                    }
                }

                double const R_dir = fmax(0.10, simd_distance(v_src, v_mic));
                double _Complex const p_free = rho0 * cexp(-I * k_wav * R_dir) / (4.0 * M_PI * R_dir);

                size_t const idx = (size_t)((z * M_MICS + ch) * N_BINS + bin);
                H_dir[idx]  = (p_free + (1.0 - screen_open_vis) * p_scat) * rim_enclosure_escape * phase_advance;
                H_refl[idx] = (screen_open_vis * p_scat) * phase_advance;
            }
        }
    }

    for (int32_t z = 0; z < ZONES; z++) {
        for (int32_t ch = 0; ch < M_MICS; ch++) {
            size_t base = (size_t)((z * M_MICS + ch) * N_BINS);
            H_dir[base + 0] = 0.0;
            H_refl[base + 0] = 0.0;
            H_dir[base + N_BINS - 1]  = creal(H_dir[base + N_BINS - 1]);
            H_refl[base + N_BINS - 1] = creal(H_refl[base + N_BINS - 1]);
        }
    }

    if (!bem->fft_setup) {
        gl_quadrature_destroy(gl2); gl_quadrature_destroy(gl4); gl_quadrature_destroy(gl6);
        free(H_dir); free(H_refl); free(A_base); free(A_zone); free(rhs_z); free(ipiv);
        return false;
    }

    double split_re[PSP_BEM_FIR_LEN / 2];
    double split_im[PSP_BEM_FIR_LEN / 2];
    DSPDoubleSplitComplex split = {split_re, split_im};
    const vDSP_Length half_n = (vDSP_Length)(N_FFT / 2);

    for (int32_t z = 0; z < ZONES; z++) {
        for (int32_t ch = 0; ch < M_MICS; ch++) {
            const double _Complex *specs[2] = {
                &H_dir[(z * M_MICS + ch) * N_BINS],
                &H_refl[(z * M_MICS + ch) * N_BINS]
            };
            double *dsts[2] = {
                bem->fir_direct_rev[z][ch],
                bem->fir_refl_rev[z][ch]
            };

            for (int kind = 0; kind < 2; kind++) {
                const double _Complex *hs = specs[kind];
                double *fir = dsts[kind];

                split_re[0] = 2.0 * creal(hs[0]);
                split_im[0] = 2.0 * creal(hs[N_BINS - 1]);
                DSPDoubleSplitComplex tail_split = {split_re + 1, split_im + 1};
                vDSP_ctozD((const DSPDoubleComplex *)(hs + 1), 2, &tail_split, 1, half_n - 1);

                vDSP_fft_zripD(bem->fft_setup, &split, 1, bem->fft_log2n, kFFTDirection_Inverse);
                vDSP_ztocD(&split, 1, (DSPDoubleComplex *)fir, 2, half_n);

                vDSP_vmulD(fir, 1, bem->ifft_win_scale, 1, fir, 1, (vDSP_Length)N_FFT);
                vDSP_vrvrsD(fir, 1, (vDSP_Length)N_FFT);
            }
        }
    }

    gl_quadrature_destroy(gl2);
    gl_quadrature_destroy(gl4);
    gl_quadrature_destroy(gl6);
    free(H_dir);
    free(H_refl);
    free(A_base);
    free(A_zone);
    free(rhs_z);
    free(ipiv);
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

    bem->fft_log2n = (vDSP_Length)__builtin_ctz(PSP_BEM_FIR_LEN);
    bem->fft_setup = vDSP_create_fftsetupD(bem->fft_log2n, kFFTRadix2);
    if (!bem->fft_setup) return false;

    const double inv_n = 1.0 / (double)PSP_BEM_FIR_LEN;
    for (int32_t n = 0; n < PSP_BEM_FIR_LEN; n++) {
        double win = 1.0;
        if (n < 4) {
            win = 0.5 * (1.0 - __cospi((double)n / 4.0));
        } else if (n > PSP_BEM_FIR_LEN - 48) {
            win = 0.5 * (1.0 + __cospi((double)(n - (PSP_BEM_FIR_LEN - 48)) / 48.0));
        }
        bem->ifft_win_scale[n] = win * inv_n;
    }

    bem->refl_cur = clampd(params->reflectivity, 0.0, 1.2);
    bem->refl_step = 0.0;

    double fc = 1800.0 + 14000.0 * clampd(params->surface_brightness, 0.0, 1.0);
    bem->refl_lp_coeff = 1.0 - exp(-2.0 * M_PI * fc / bem->fs_out);

    if (!psp_screen_bem_solve_firs(bem, zone_centers_xyz_m)) {
        psp_screen_bem_destroy(bem);
        return false;
    }
    return true;
}

bool psp_screen_bem_clone_slot(const PSPScreenBEM *src, PSPScreenBEM *dst) {
    if (!src || !dst) return false;
    *dst = *src;
    dst->fft_setup = vDSP_create_fftsetupD(src->fft_log2n, kFFTRadix2);
    return (dst->fft_setup != NULL);
}

void psp_screen_bem_copy_runtime_state(const PSPScreenBEM *src, PSPScreenBEM *dst) {
    if (!src || !dst) return;
    memcpy(dst->hist_direct, src->hist_direct, sizeof(dst->hist_direct));
    memcpy(dst->hist_refl_filt, src->hist_refl_filt, sizeof(dst->hist_refl_filt));
    memcpy(dst->refl_lp_state, src->refl_lp_state, sizeof(dst->refl_lp_state));
    memcpy(dst->dc_x, src->dc_x, sizeof(dst->dc_x));
    memcpy(dst->dc_y, src->dc_y, sizeof(dst->dc_y));
    dst->write_pos = src->write_pos;
    dst->refl_cur = src->refl_cur;
}

void psp_screen_bem_destroy(PSPScreenBEM *bem) {
    if (!bem) return;
    if (bem->fft_setup) {
        vDSP_destroy_fftsetupD(bem->fft_setup);
        bem->fft_setup = NULL;
    }
}

void psp_screen_bem_set_surface_character(PSPScreenBEM *bem,
                                          double reflectivity_0_to_1,
                                          double brightness_0_to_1,
                                          int32_t subvector_frames) {
    if (!bem) return;
    (void)subvector_frames;
    double target_r = clampd(reflectivity_0_to_1, 0.0, 1.2);
    bem->si.reflectivity = target_r;
    bem->si.surface_brightness = clampd(brightness_0_to_1, 0.0, 1.0);
    bem->refl_step = 0.0;

    double fc = 1800.0 + 14000.0 * bem->si.surface_brightness;
    bem->refl_lp_coeff = 1.0 - exp(-2.0 * M_PI * fc / bem->fs_out);
}

void psp_screen_bem_reset_state(PSPScreenBEM *bem) {
    if (!bem) return;
    memset(bem->hist_direct, 0, sizeof(bem->hist_direct));
    memset(bem->hist_refl_filt, 0, sizeof(bem->hist_refl_filt));
    memset(bem->refl_lp_state, 0, sizeof(bem->refl_lp_state));
    memset(bem->dc_x, 0, sizeof(bem->dc_x));
    memset(bem->dc_y, 0, sizeof(bem->dc_y));
    bem->write_pos = 0;
}

void psp_screen_bem_step_block_multich(PSPScreenBEM *bem,
                                       const double *zone_vol_accel_block,
                                       double out_pressures_Pa[PSP_BEM_MAX_MICS][32],
                                       int32_t num_mics,
                                       int32_t frame_count) {
    if (!bem || !zone_vol_accel_block || !out_pressures_Pa || frame_count <= 0) return;

    const int32_t ZONES = clamp_zones(bem->num_zones > 0 ? bem->num_zones : 4);
    const int32_t M_req = clamp_mics(num_mics);
    const int32_t M_avail = clamp_mics(bem->si.num_mics > 0 ? bem->si.num_mics : 2);
    const int32_t M_eval = (M_req <= M_avail) ? M_req : M_avail;

    const int32_t L = PSP_BEM_FIR_LEN;
    const vDSP_Length N_v = (vDSP_Length)frame_count;
    const vDSP_Length L_v = (vDSP_Length)L;
    const double lp_a = bem->refl_lp_coeff;

    const double target_r = clampd(bem->si.reflectivity, 0.0, 1.2);
    const double refl_slew = 1.0 - exp(-1.0 / (0.004 * fmax(8000.0, bem->fs_out)));
    double refl_vec[32];
    for (int32_t i = 0; i < frame_count; i++) {
        bem->refl_cur += refl_slew * (target_r - bem->refl_cur);
        refl_vec[i] = bem->refl_cur;
    }

    double accum[PSP_BEM_MAX_MICS][32];
    for (int32_t ch = 0; ch < M_req; ch++) {
        memset(accum[ch], 0, (size_t)frame_count * sizeof(double));
    }
    double conv_tmp[32];

    for (int32_t z = 0; z < ZONES; z++) {
        double *h_dir = bem->hist_direct[z];
        double *h_refl = bem->hist_refl_filt[z];
        double lp_st = bem->refl_lp_state[z];

        for (int32_t i = 0; i < frame_count; i++) {
            double x_in = zone_vol_accel_block[i * ZONES + z];
            lp_st += lp_a * (x_in - lp_st);
            h_dir[L - 1 + i] = x_in;
            h_refl[L - 1 + i] = lp_st * refl_vec[i];
        }
        bem->refl_lp_state[z] = lp_st;

        for (int32_t ch = 0; ch < M_eval; ch++) {
            vDSP_convD(h_dir, 1, bem->fir_direct_rev[z][ch], 1, conv_tmp, 1, N_v, L_v);
            vDSP_vaddD(accum[ch], 1, conv_tmp, 1, accum[ch], 1, N_v);

            vDSP_convD(h_refl, 1, bem->fir_refl_rev[z][ch], 1, conv_tmp, 1, N_v, L_v);
            vDSP_vaddD(accum[ch], 1, conv_tmp, 1, accum[ch], 1, N_v);
        }

        memmove(h_dir, &h_dir[frame_count], (size_t)(L - 1) * sizeof(double));
        memmove(h_refl, &h_refl[frame_count], (size_t)(L - 1) * sizeof(double));
    }

    for (int32_t ch = 0; ch < M_eval; ch++) {
        double dx = bem->dc_x[ch];
        double dy = bem->dc_y[ch];
        for (int32_t i = 0; i < frame_count; i++) {
            double p = accum[ch][i];
            double y = p - dx + 0.9986 * dy;
            dx = p;
            dy = y;
            out_pressures_Pa[ch][i] = y;
        }
        bem->dc_x[ch] = dx;
        bem->dc_y[ch] = dy;
    }

    for (int32_t ch = M_eval; ch < M_req; ch++) {
        memcpy(out_pressures_Pa[ch], out_pressures_Pa[ch % M_eval], (size_t)frame_count * sizeof(double));
    }
}

//
//  ksp_modal_bank.c
//  MUTE — Generic Multi-Port Modal + Passive Foster State-Space Bank
//
#include "ksp_modal_bank.h"
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define KSP_MODAL_BLOCK_CHUNK 32

struct KSPModalBank {
    double fs;
    double dt;
    double inv_dt;
    int32_t num_ports;
    int32_t num_modes;
    int32_t num_foster;
    int32_t num_outputs;

    /* 2nd-order damped modes [num_modes] */
    double *m_omega;
    double *m_sigma;
    double *m_rc;       /* exp(-sigma * dt) * cos(omega * dt) */
    double *m_rs;       /* exp(-sigma * dt) * sin(omega * dt) */
    double *m_gain;     /* 0.25 * dt * (1 + rc) > 0 */
    double *m_wu;       /* omega * u [m/s * kg^0.5] */
    double *m_v;        /* v [m/s * kg^0.5] */
    double *phi;        /* [num_ports * num_modes] row-major */
    double *mode_out;   /* [num_outputs * num_modes] row-major (or NULL) */

    /* 1st/2nd-order passive Foster poles [num_foster] */
    double *f_omega;
    double *f_sigma;
    double *f_rc;
    double *f_rs;
    double *f_gain;
    double *f_wu;
    double *f_v;
    double *psi;        /* [num_ports * num_foster] row-major */
    double *foster_out; /* [num_outputs * num_foster] row-major (or NULL) */

    /* Static residual compliance [num_ports] & state */
    double *c_res;
    double *x_res;

    /* Symmetric PSD instantaneous mobility matrix G [num_ports * num_ports] */
    double *G;

    /* Preallocated RT scratch buffers (zero RT allocations) */
    double *scratch_mf;     /* [KSP_MODAL_BLOCK_CHUNK * max(1, num_modes)] */
    double *scratch_mv;     /* [KSP_MODAL_BLOCK_CHUNK * max(1, num_modes)] */
    double *scratch_ma;     /* [KSP_MODAL_BLOCK_CHUNK * max(1, num_modes)] */
    double *scratch_ff;     /* [KSP_MODAL_BLOCK_CHUNK * max(1, num_foster)] */
    double *scratch_fv;     /* [KSP_MODAL_BLOCK_CHUNK * max(1, num_foster)] */
    double *scratch_fa;     /* [KSP_MODAL_BLOCK_CHUNK * max(1, num_foster)] */
};

static inline void *aligned_calloc32(size_t count, size_t elem_size) {
    if (count == 0 || elem_size == 0) return NULL;
    if (count > SIZE_MAX / elem_size) return NULL;
    size_t const total = count * elem_size;
    size_t const alloc_sz = (total + 31u) & ~(size_t)31u;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 32, alloc_sz) != 0 || !ptr) return NULL;
    memset(ptr, 0, alloc_sz);
    return ptr;
}

static void recompute_mobility_matrix(KSPModalBank *b) {
    const int32_t P = b->num_ports;
    const int32_t M = b->num_modes;
    const int32_t L = b->num_foster;
    const double inv_dt = b->inv_dt;

    for (int32_t p = 0; p < P; ++p) {
        const double *phi_p = b->phi ? (b->phi + (size_t)p * (size_t)M) : NULL;
        const double *psi_p = b->psi ? (b->psi + (size_t)p * (size_t)L) : NULL;

        for (int32_t q = p; q < P; ++q) {
            double acc = 0.0;
            if (M > 0 && phi_p) {
                const double *phi_q = b->phi + (size_t)q * (size_t)M;
                for (int32_t m = 0; m < M; ++m) {
                    acc = fma(b->m_gain[m] * phi_p[m], phi_q[m], acc);
                }
            }
            if (L > 0 && psi_p) {
                const double *psi_q = b->psi + (size_t)q * (size_t)L;
                for (int32_t l = 0; l < L; ++l) {
                    acc = fma(b->f_gain[l] * psi_p[l], psi_q[l], acc);
                }
            }
            if (p == q && b->c_res[p] > 0.0) {
                acc += b->c_res[p] * inv_dt;
            }
            b->G[(size_t)p * (size_t)P + (size_t)q] = acc;
            b->G[(size_t)q * (size_t)P + (size_t)p] = acc;
        }
    }
}

KSPModalBank * _Nullable ksp_modal_bank_create(double sample_rate_hz,
                                               int32_t num_ports,
                                               int32_t num_modes,
                                               int32_t num_foster_poles,
                                               int32_t num_outputs) {
    if (!(sample_rate_hz > 0.0 && isfinite(sample_rate_hz))) return NULL;
    if (num_ports < 1 || num_modes < 0 || num_foster_poles < 0 || num_outputs < 0) return NULL;

    KSPModalBank *b = (KSPModalBank *)calloc(1, sizeof(KSPModalBank));
    if (!b) return NULL;

    b->fs = sample_rate_hz;
    b->dt = 1.0 / sample_rate_hz;
    b->inv_dt = sample_rate_hz;
    b->num_ports = num_ports;
    b->num_modes = num_modes;
    b->num_foster = num_foster_poles;
    b->num_outputs = num_outputs;

    const size_t P = (size_t)num_ports;
    const size_t M = (size_t)num_modes;
    const size_t L = (size_t)num_foster_poles;
    const size_t Z = (size_t)num_outputs;

    b->c_res = (double *)aligned_calloc32(P, sizeof(double));
    b->x_res = (double *)aligned_calloc32(P, sizeof(double));
    b->G     = (double *)aligned_calloc32(P * P, sizeof(double));
    bool ok = (b->c_res && b->x_res && b->G);

    if (ok && M > 0) {
        b->m_omega    = (double *)aligned_calloc32(M, sizeof(double));
        b->m_sigma    = (double *)aligned_calloc32(M, sizeof(double));
        b->m_rc       = (double *)aligned_calloc32(M, sizeof(double));
        b->m_rs       = (double *)aligned_calloc32(M, sizeof(double));
        b->m_gain     = (double *)aligned_calloc32(M, sizeof(double));
        b->m_wu       = (double *)aligned_calloc32(M, sizeof(double));
        b->m_v        = (double *)aligned_calloc32(M, sizeof(double));
        b->phi        = (double *)aligned_calloc32(P * M, sizeof(double));
        b->scratch_mf = (double *)aligned_calloc32(KSP_MODAL_BLOCK_CHUNK * M, sizeof(double));
        b->scratch_mv = (double *)aligned_calloc32(KSP_MODAL_BLOCK_CHUNK * M, sizeof(double));
        b->scratch_ma = (double *)aligned_calloc32(KSP_MODAL_BLOCK_CHUNK * M, sizeof(double));
        if (!b->m_omega || !b->m_sigma || !b->m_rc || !b->m_rs || !b->m_gain ||
            !b->m_wu || !b->m_v || !b->phi || !b->scratch_mf || !b->scratch_mv || !b->scratch_ma) {
            ok = false;
        }
        if (ok && Z > 0) {
            b->mode_out = (double *)aligned_calloc32(Z * M, sizeof(double));
            if (!b->mode_out) ok = false;
        }
    }

    if (ok && L > 0) {
        b->f_omega    = (double *)aligned_calloc32(L, sizeof(double));
        b->f_sigma    = (double *)aligned_calloc32(L, sizeof(double));
        b->f_rc       = (double *)aligned_calloc32(L, sizeof(double));
        b->f_rs       = (double *)aligned_calloc32(L, sizeof(double));
        b->f_gain     = (double *)aligned_calloc32(L, sizeof(double));
        b->f_wu       = (double *)aligned_calloc32(L, sizeof(double));
        b->f_v        = (double *)aligned_calloc32(L, sizeof(double));
        b->psi        = (double *)aligned_calloc32(P * L, sizeof(double));
        b->scratch_ff = (double *)aligned_calloc32(KSP_MODAL_BLOCK_CHUNK * L, sizeof(double));
        b->scratch_fv = (double *)aligned_calloc32(KSP_MODAL_BLOCK_CHUNK * L, sizeof(double));
        b->scratch_fa = (double *)aligned_calloc32(KSP_MODAL_BLOCK_CHUNK * L, sizeof(double));
        if (!b->f_omega || !b->f_sigma || !b->f_rc || !b->f_rs || !b->f_gain ||
            !b->f_wu || !b->f_v || !b->psi || !b->scratch_ff || !b->scratch_fv || !b->scratch_fa) {
            ok = false;
        }
        if (ok && Z > 0) {
            b->foster_out = (double *)aligned_calloc32(Z * L, sizeof(double));
            if (!b->foster_out) ok = false;
        }
    }

    if (!ok) {
        ksp_modal_bank_destroy(b);
        return NULL;
    }
    return b;
}

void ksp_modal_bank_destroy(KSPModalBank * _Nullable b) {
    if (!b) return;
    free(b->m_omega); free(b->m_sigma); free(b->m_rc); free(b->m_rs); free(b->m_gain);
    free(b->m_wu); free(b->m_v); free(b->phi); free(b->mode_out);
    free(b->f_omega); free(b->f_sigma); free(b->f_rc); free(b->f_rs); free(b->f_gain);
    free(b->f_wu); free(b->f_v); free(b->psi); free(b->foster_out);
    free(b->c_res); free(b->x_res); free(b->G);
    free(b->scratch_mf); free(b->scratch_mv); free(b->scratch_ma);
    free(b->scratch_ff); free(b->scratch_fv); free(b->scratch_fa);
    free(b);
}

void ksp_modal_bank_reset(KSPModalBank *b) {
    if (!b) return;
    if (b->num_modes > 0) {
        memset(b->m_wu, 0, (size_t)b->num_modes * sizeof(double));
        memset(b->m_v,  0, (size_t)b->num_modes * sizeof(double));
    }
    if (b->num_foster > 0) {
        memset(b->f_wu, 0, (size_t)b->num_foster * sizeof(double));
        memset(b->f_v,  0, (size_t)b->num_foster * sizeof(double));
    }
    memset(b->x_res, 0, (size_t)b->num_ports * sizeof(double));
}

bool ksp_modal_bank_set_modes(KSPModalBank *b,
                              const double *omega_rad_s,
                              const double *sigma_1_s,
                              const double *phi_port_to_mode) {
    if (!b || !omega_rad_s || !sigma_1_s || !phi_port_to_mode) return false;
    const int32_t M = b->num_modes;
    if (M <= 0) return true;

    const double dt = b->dt;
    for (int32_t m = 0; m < M; ++m) {
        double const om = omega_rad_s[m];
        double const sg = sigma_1_s[m];
        if (!(om > 0.0 && om * dt < M_PI && sg >= 0.0 && isfinite(om) && isfinite(sg))) {
            return false;
        }
    }

    for (int32_t m = 0; m < M; ++m) {
        double const om = omega_rad_s[m];
        double const sg = sigma_1_s[m];
        double const r = (sg == 0.0) ? 1.0 : exp(-sg * dt);
        double const rc = r * cos(om * dt);
        double const rs = r * sin(om * dt);
        b->m_omega[m] = om;
        b->m_sigma[m] = sg;
        b->m_rc[m]    = rc;
        b->m_rs[m]    = rs;
        b->m_gain[m]  = 0.25 * dt * (1.0 + rc);
    }
    memcpy(b->phi, phi_port_to_mode, (size_t)b->num_ports * (size_t)M * sizeof(double));
    recompute_mobility_matrix(b);
    return true;
}

bool ksp_modal_bank_set_foster_poles(KSPModalBank *b,
                                     const double *omega_rad_s,
                                     const double *sigma_1_s,
                                     const double *psi_port_to_pole) {
    if (!b || !omega_rad_s || !sigma_1_s || !psi_port_to_pole) return false;
    const int32_t L = b->num_foster;
    if (L <= 0) return true;

    const double dt = b->dt;
    for (int32_t l = 0; l < L; ++l) {
        double const om = omega_rad_s[l];
        double const sg = sigma_1_s[l];
        if (!(om >= 0.0 && om * dt < M_PI && sg >= 0.0 && (om > 0.0 || sg > 0.0) &&
              isfinite(om) && isfinite(sg))) {
            return false;
        }
    }

    for (int32_t l = 0; l < L; ++l) {
        double const om = omega_rad_s[l];
        double const sg = sigma_1_s[l];
        double const r = (sg == 0.0) ? 1.0 : exp(-sg * dt);
        double const rc = (om == 0.0) ? r : (r * cos(om * dt));
        double const rs = (om == 0.0) ? 0.0 : (r * sin(om * dt));
        b->f_omega[l] = om;
        b->f_sigma[l] = sg;
        b->f_rc[l]    = rc;
        b->f_rs[l]    = rs;
        b->f_gain[l]  = 0.25 * dt * (1.0 + rc);
        b->f_wu[l]    = 0.0;
    }
    memcpy(b->psi, psi_port_to_pole, (size_t)b->num_ports * (size_t)L * sizeof(double));
    recompute_mobility_matrix(b);
    return true;
}

bool ksp_modal_bank_set_residual_compliance(KSPModalBank *b,
                                            const double * _Nullable c_res_per_port) {
    if (!b) return false;
    const int32_t P = b->num_ports;
    if (!c_res_per_port) {
        memset(b->c_res, 0, (size_t)P * sizeof(double));
        memset(b->x_res, 0, (size_t)P * sizeof(double));
        recompute_mobility_matrix(b);
        return true;
    }
    for (int32_t p = 0; p < P; ++p) {
        if (!(c_res_per_port[p] >= 0.0 && isfinite(c_res_per_port[p]))) return false;
    }
    memcpy(b->c_res, c_res_per_port, (size_t)P * sizeof(double));
    recompute_mobility_matrix(b);
    return true;
}

bool ksp_modal_bank_set_output_projection(KSPModalBank *b,
                                          const double * _Nullable mode_to_out,
                                          const double * _Nullable foster_to_out) {
    if (!b) return false;
    const int32_t Z = b->num_outputs;
    if (Z <= 0) return true;

    if (b->num_modes > 0 && b->mode_out) {
        if (mode_to_out) {
            memcpy(b->mode_out, mode_to_out, (size_t)Z * (size_t)b->num_modes * sizeof(double));
        } else {
            memset(b->mode_out, 0, (size_t)Z * (size_t)b->num_modes * sizeof(double));
        }
    }
    if (b->num_foster > 0 && b->foster_out) {
        if (foster_to_out) {
            memcpy(b->foster_out, foster_to_out, (size_t)Z * (size_t)b->num_foster * sizeof(double));
        } else {
            memset(b->foster_out, 0, (size_t)Z * (size_t)b->num_foster * sizeof(double));
        }
    }
    return true;
}

int32_t ksp_modal_bank_num_ports(const KSPModalBank *b)        { return b ? b->num_ports : 0; }
int32_t ksp_modal_bank_num_modes(const KSPModalBank *b)        { return b ? b->num_modes : 0; }
int32_t ksp_modal_bank_num_foster_poles(const KSPModalBank *b) { return b ? b->num_foster : 0; }
int32_t ksp_modal_bank_num_outputs(const KSPModalBank *b)      { return b ? b->num_outputs : 0; }
double  ksp_modal_bank_dt(const KSPModalBank *b)               { return b ? b->dt : 0.0; }

const double *ksp_modal_bank_mobility_matrix(const KSPModalBank *b) {
    return b->G;
}

void ksp_modal_bank_extract_sub_mobility(const KSPModalBank *b,
                                         const int32_t *port_indices,
                                         int32_t k,
                                         double *out_G_sub) {
    if (!b || !port_indices || !out_G_sub || k <= 0) return;
    const int32_t P = b->num_ports;
    for (int32_t r = 0; r < k; ++r) {
        const int32_t pr = port_indices[r];
        for (int32_t c = 0; c < k; ++c) {
            const int32_t pc = port_indices[c];
            double val = 0.0;
            if (pr >= 0 && pr < P && pc >= 0 && pc < P) {
                val = b->G[(size_t)pr * (size_t)P + (size_t)pc];
            }
            out_G_sub[(size_t)r * (size_t)k + (size_t)c] = val;
        }
    }
}

double ksp_modal_bank_energy_J(const KSPModalBank *b) {
    if (!b) return 0.0;
    double e = 0.0;
    for (int32_t m = 0; m < b->num_modes; ++m) {
        double const wu = b->m_wu[m];
        double const vm = b->m_v[m];
        e = fma(0.5, wu * wu + vm * vm, e);
    }
    for (int32_t l = 0; l < b->num_foster; ++l) {
        double const wu = b->f_wu[l];
        double const vl = b->f_v[l];
        e = fma(0.5, wu * wu + vl * vl, e);
    }
    for (int32_t p = 0; p < b->num_ports; ++p) {
        if (b->c_res[p] > 0.0) {
            double const xr = b->x_res[p];
            e += 0.5 * (xr * xr) / b->c_res[p];
        }
    }
    return e;
}

double ksp_modal_bank_admittance_real(const KSPModalBank *b,
                                      int32_t port_index,
                                      double omega_rad_s) {
    if (!b || port_index < 0 || port_index >= b->num_ports) return 0.0;
    const double w = omega_rad_s;
    double re_y = 0.0;

    if (b->num_modes > 0) {
        const double *phi_row = b->phi + (size_t)port_index * (size_t)b->num_modes;
        for (int32_t m = 0; m < b->num_modes; ++m) {
            double const om = b->m_omega[m];
            double const sg = b->m_sigma[m];
            double const ph = phi_row[m];
            if (sg > 0.0 && ph != 0.0) {
                double const d1 = sg * sg + (w - om) * (w - om);
                double const d2 = sg * sg + (w + om) * (w + om);
                re_y = fma(0.5 * ph * ph, sg / d1 + sg / d2, re_y);
            }
        }
    }

    if (b->num_foster > 0) {
        const double *psi_row = b->psi + (size_t)port_index * (size_t)b->num_foster;
        for (int32_t l = 0; l < b->num_foster; ++l) {
            double const om = b->f_omega[l];
            double const sg = b->f_sigma[l];
            double const ps = psi_row[l];
            if (sg > 0.0 && ps != 0.0) {
                double const d1 = sg * sg + (w - om) * (w - om);
                double const d2 = sg * sg + (w + om) * (w + om);
                re_y = fma(0.5 * ps * ps, sg / d1 + sg / d2, re_y);
            }
        }
    }
    return re_y;
}

void ksp_modal_bank_predict_port_velocities(const KSPModalBank *b,
                                            double *out_v_free) {
    if (!b || !out_v_free) return;
    const int32_t P = b->num_ports;
    const int32_t M = b->num_modes;
    const int32_t L = b->num_foster;
    const double inv_dt = b->inv_dt;

    for (int32_t p = 0; p < P; ++p) {
        double v_sum = (b->c_res[p] > 0.0) ? (-b->x_res[p] * inv_dt) : 0.0;

        if (M > 0) {
            const double *phi_row = b->phi + (size_t)p * (size_t)M;
            for (int32_t m = 0; m < M; ++m) {
                double const vf = 0.5 * fma(1.0 + b->m_rc[m], b->m_v[m], -b->m_rs[m] * b->m_wu[m]);
                v_sum = fma(phi_row[m], vf, v_sum);
            }
        }
        if (L > 0) {
            const double *psi_row = b->psi + (size_t)p * (size_t)L;
            for (int32_t l = 0; l < L; ++l) {
                double const vf = 0.5 * fma(1.0 + b->f_rc[l], b->f_v[l], -b->f_rs[l] * b->f_wu[l]);
                v_sum = fma(psi_row[l], vf, v_sum);
            }
        }
        out_v_free[p] = v_sum;
    }
}

void ksp_modal_bank_commit_port_forces_ex(KSPModalBank *b,
                                          const double *port_forces,
                                          double * _Nullable out_port_vel,
                                          double * _Nullable out_aux_accel) {
    if (!b || !port_forces) return;
    const int32_t P = b->num_ports;
    const int32_t M = b->num_modes;
    const int32_t L = b->num_foster;
    const int32_t Z = b->num_outputs;
    const double dt = b->dt;
    const double half_dt = 0.5 * dt;
    const double inv_dt = b->inv_dt;

    if (out_port_vel) {
        for (int32_t p = 0; p < P; ++p) {
            if (b->c_res[p] > 0.0) {
                double const xn = b->c_res[p] * port_forces[p];
                out_port_vel[p] = (xn - b->x_res[p]) * inv_dt;
                b->x_res[p] = xn;
            } else {
                out_port_vel[p] = 0.0;
            }
        }
    } else {
        for (int32_t p = 0; p < P; ++p) {
            if (b->c_res[p] > 0.0) {
                b->x_res[p] = b->c_res[p] * port_forces[p];
            }
        }
    }

    if (out_aux_accel && Z > 0) {
        memset(out_aux_accel, 0, (size_t)Z * sizeof(double));
    }

    if (M > 0) {
        double *mf = b->scratch_mf;
        double *mv = b->scratch_mv;
        double *ma = b->scratch_ma;
        memset(mf, 0, (size_t)M * sizeof(double));
        for (int32_t p = 0; p < P; ++p) {
            double const fp = port_forces[p];
            if (fp != 0.0) {
                vDSP_vsmaD(b->phi + (size_t)p * (size_t)M, 1, &fp, mf, 1, mf, 1, (vDSP_Length)M);
            }
        }
        for (int32_t m = 0; m < M; ++m) {
            double const v0 = b->m_v[m];
            double const wu0 = b->m_wu[m];
            double const rc = b->m_rc[m];
            double const rs = b->m_rs[m];
            double const kick = half_dt * mf[m];
            double const vp = v0 + kick;
            double const next_wu = fma(rc, wu0, rs * vp);
            double const vm = fma(-rs, wu0, rc * vp);
            double const next_v = vm + kick;
            b->m_wu[m] = next_wu;
            b->m_v[m]  = next_v;
            mv[m] = 0.25 * ((v0 + vp) + (vm + next_v));
            ma[m] = (next_v - v0) * inv_dt;
        }
        if (out_port_vel) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, P, M, 1.0, b->phi, M, mv, 1, 1.0, out_port_vel, 1);
        }
        if (out_aux_accel && Z > 0 && b->mode_out) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, Z, M, 1.0, b->mode_out, M, ma, 1, 1.0, out_aux_accel, 1);
        }
    }

    if (L > 0) {
        double *ff = b->scratch_ff;
        double *fv = b->scratch_fv;
        double *fa = b->scratch_fa;
        memset(ff, 0, (size_t)L * sizeof(double));
        for (int32_t p = 0; p < P; ++p) {
            double const fp = port_forces[p];
            if (fp != 0.0) {
                vDSP_vsmaD(b->psi + (size_t)p * (size_t)L, 1, &fp, ff, 1, ff, 1, (vDSP_Length)L);
            }
        }
        for (int32_t l = 0; l < L; ++l) {
            double const v0 = b->f_v[l];
            double const wu0 = b->f_wu[l];
            double const rc = b->f_rc[l];
            double const rs = b->f_rs[l];
            double const kick = half_dt * ff[l];
            double const vp = v0 + kick;
            double const next_wu = fma(rc, wu0, rs * vp);
            double const vm = fma(-rs, wu0, rc * vp);
            double const next_v = vm + kick;
            b->f_wu[l] = next_wu;
            b->f_v[l]  = next_v;
            fv[l] = 0.25 * ((v0 + vp) + (vm + next_v));
            fa[l] = (next_v - v0) * inv_dt;
        }
        if (out_port_vel) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, P, L, 1.0, b->psi, L, fv, 1, 1.0, out_port_vel, 1);
        }
        if (out_aux_accel && Z > 0 && b->foster_out) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, Z, L, 1.0, b->foster_out, L, fa, 1, 1.0, out_aux_accel, 1);
        }
    }
}

void ksp_modal_bank_commit_port_forces(KSPModalBank *b,
                                       const double *port_forces) {
    ksp_modal_bank_commit_port_forces_ex(b, port_forces, NULL, NULL);
}

void ksp_modal_bank_step_block(KSPModalBank *b,
                               const double *port_forces,
                               double * _Nullable out_port_vel,
                               double * _Nullable out_aux_accel,
                               int32_t frames) {
    if (!b || !port_forces || frames <= 0) return;
    const int32_t P = b->num_ports;
    const int32_t M = b->num_modes;
    const int32_t L = b->num_foster;
    const int32_t Z = b->num_outputs;
    const double half_dt = 0.5 * b->dt;
    const double inv_dt = b->inv_dt;

    int32_t done = 0;
    while (done < frames) {
        const int32_t chunk = (frames - done > KSP_MODAL_BLOCK_CHUNK) ? KSP_MODAL_BLOCK_CHUNK : (frames - done);
        const double *f_in = port_forces + (size_t)done * (size_t)P;
        double *v_out = out_port_vel  ? (out_port_vel  + (size_t)done * (size_t)P) : NULL;
        double *a_out = (out_aux_accel && Z > 0) ? (out_aux_accel + (size_t)done * (size_t)Z) : NULL;

        if (v_out) {
            for (int32_t t = 0; t < chunk; ++t) {
                for (int32_t p = 0; p < P; ++p) {
                    if (b->c_res[p] > 0.0) {
                        double const xn = b->c_res[p] * f_in[(size_t)t * (size_t)P + (size_t)p];
                        v_out[(size_t)t * (size_t)P + (size_t)p] = (xn - b->x_res[p]) * inv_dt;
                        b->x_res[p] = xn;
                    } else {
                        v_out[(size_t)t * (size_t)P + (size_t)p] = 0.0;
                    }
                }
            }
        } else {
            const double *f_last = f_in + (size_t)(chunk - 1) * (size_t)P;
            for (int32_t p = 0; p < P; ++p) {
                if (b->c_res[p] > 0.0) b->x_res[p] = b->c_res[p] * f_last[p];
            }
        }

        if (a_out) {
            memset(a_out, 0, (size_t)chunk * (size_t)Z * sizeof(double));
        }

        if (M > 0) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        chunk, M, P, 1.0, f_in, P, b->phi, M, 0.0, b->scratch_mf, M);
            for (int32_t t = 0; t < chunk; ++t) {
                const double *mf = b->scratch_mf + (size_t)t * (size_t)M;
                double *mv = b->scratch_mv + (size_t)t * (size_t)M;
                double *ma = b->scratch_ma + (size_t)t * (size_t)M;
                for (int32_t m = 0; m < M; ++m) {
                    double const v0 = b->m_v[m];
                    double const wu0 = b->m_wu[m];
                    double const rc = b->m_rc[m], rs = b->m_rs[m];
                    double const kick = half_dt * mf[m];
                    double const vp = v0 + kick;
                    double const next_wu = fma(rc, wu0, rs * vp);
                    double const vm = fma(-rs, wu0, rc * vp);
                    double const next_v = vm + kick;
                    b->m_wu[m] = next_wu;
                    b->m_v[m]  = next_v;
                    mv[m] = 0.25 * ((v0 + vp) + (vm + next_v));
                    ma[m] = (next_v - v0) * inv_dt;
                }
            }
            if (v_out) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            chunk, P, M, 1.0, b->scratch_mv, M, b->phi, M, 1.0, v_out, P);
            }
            if (a_out && b->mode_out) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            chunk, Z, M, 1.0, b->scratch_ma, M, b->mode_out, M, 1.0, a_out, Z);
            }
        }

        if (L > 0) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        chunk, L, P, 1.0, f_in, P, b->psi, L, 0.0, b->scratch_ff, L);
            for (int32_t t = 0; t < chunk; ++t) {
                const double *ff = b->scratch_ff + (size_t)t * (size_t)L;
                double *fv = b->scratch_fv + (size_t)t * (size_t)L;
                double *fa = b->scratch_fa + (size_t)t * (size_t)L;
                for (int32_t l = 0; l < L; ++l) {
                    double const v0 = b->f_v[l];
                    double const wu0 = b->f_wu[l];
                    double const rc = b->f_rc[l], rs = b->f_rs[l];
                    double const kick = half_dt * ff[l];
                    double const vp = v0 + kick;
                    double const next_wu = fma(rc, wu0, rs * vp);
                    double const vm = fma(-rs, wu0, rc * vp);
                    double const next_v = vm + kick;
                    b->f_wu[l] = next_wu;
                    b->f_v[l]  = next_v;
                    fv[l] = 0.25 * ((v0 + vp) + (vm + next_v));
                    fa[l] = (next_v - v0) * inv_dt;
                }
            }
            if (v_out) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            chunk, P, L, 1.0, b->scratch_fv, L, b->psi, L, 1.0, v_out, P);
            }
            if (a_out && b->foster_out) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            chunk, Z, L, 1.0, b->scratch_fa, L, b->foster_out, L, 1.0, a_out, Z);
            }
        }

        done += chunk;
    }
}

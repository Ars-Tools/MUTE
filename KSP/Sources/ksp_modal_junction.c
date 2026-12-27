//
//  ksp_modal_junction.c
//  MUTE — Implicit Schur-Complement Multi-Port Nonlinear Junction Solvers
//         (Unilateral Hunt-Crossley / Itoh-Abe Contact & Regularized LuGre Bristle Stick-Slip)
//
#include "ksp_modal_bank.h"
#include <math.h>
#include <string.h>

/* ========================================================================= *
 *  Small K x K Dense Solver (RT-Safe, Zero Heap Allocation)
 * ========================================================================= */

static bool solve_small_linear_system(int32_t K,
                                      double A[KSP_MAX_JUNCTION_PORTS][KSP_MAX_JUNCTION_PORTS],
                                      const double *b,
                                      double *x_out) {
    if (K == 1) {
        double const d = A[0][0];
        if (fabs(d) <= 1.0e-30) return false;
        x_out[0] = b[0] / d;
        return true;
    }
    if (K == 2) {
        double const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
        if (fabs(det) <= 1.0e-30) return false;
        double const inv_det = 1.0 / det;
        x_out[0] = (A[1][1] * b[0] - A[0][1] * b[1]) * inv_det;
        x_out[1] = (A[0][0] * b[1] - A[1][0] * b[0]) * inv_det;
        return true;
    }

    double rhs[KSP_MAX_JUNCTION_PORTS];
    memcpy(rhs, b, (size_t)K * sizeof(double));

    for (int32_t col = 0; col < K; ++col) {
        int32_t piv = col;
        double max_abs = fabs(A[col][col]);
        for (int32_t r = col + 1; r < K; ++r) {
            double const a = fabs(A[r][col]);
            if (a > max_abs) { max_abs = a; piv = r; }
        }
        if (max_abs <= 1.0e-24) return false;
        if (piv != col) {
            for (int32_t c = col; c < K; ++c) {
                double const tmp = A[col][c];
                A[col][c] = A[piv][c];
                A[piv][c] = tmp;
            }
            double const tr = rhs[col];
            rhs[col] = rhs[piv];
            rhs[piv] = tr;
        }
        double const inv_piv = 1.0 / A[col][col];
        for (int32_t r = col + 1; r < K; ++r) {
            double const f = A[r][col] * inv_piv;
            if (f != 0.0) {
                for (int32_t c = col + 1; c < K; ++c) {
                    A[r][c] -= f * A[col][c];
                }
                rhs[r] -= f * rhs[col];
            }
        }
    }

    for (int32_t r = K - 1; r >= 0; --r) {
        double s = rhs[r];
        for (int32_t c = r + 1; c < K; ++c) {
            s = fma(-A[r][c], x_out[c], s);
        }
        x_out[r] = s / A[r][r];
    }
    return true;
}

/* ========================================================================= *
 *  (a) Implicit Unilateral Viscoelastic Power-Law / Hunt-Crossley Contact
 * ========================================================================= */

static inline void eval_unilateral_1d(double delta_prev,
                                      double v_rel,
                                      double dt,
                                      const KSPUnilateralContactParams *prm,
                                      double *out_f,
                                      double *out_df_dv) {
    const double k_c = prm->stiffness;
    const double p   = (prm->exponent >= 1.0) ? prm->exponent : 1.0;
    const double c_d = (prm->damping >= 0.0)  ? prm->damping  : 0.0;

    if (!(k_c > 0.0)) {
        *out_f = 0.0;
        *out_df_dv = 0.0;
        return;
    }

    const double gamma = fma(c_d, v_rel, 1.0);
    if (gamma <= 0.0) {
        /* Unconditionally non-sticking: fast rebound never generates tensile adhesion */
        *out_f = 0.0;
        *out_df_dv = 0.0;
        return;
    }

    const double a = delta_prev;
    const double b = fma(dt, v_rel, a);
    if (a <= 0.0 && b <= 0.0) {
        *out_f = 0.0;
        *out_df_dv = 0.0;
        return;
    }

    const double ap = (a > 0.0) ? a : 0.0;
    const double bp = (b > 0.0) ? b : 0.0;
    const double diff = b - a;
    const double scale = fmax(ap, bp);

    double phi = 0.0;
    double dphi_db = 0.0;

    if (ap > 0.0 && bp > 0.0 && fabs(diff) <= 1.0e-6 * scale) {
        /* Cancellation-free midpoint Taylor expansion of Itoh-Abe secant gradient */
        double const m = 0.5 * (ap + bp);
        double const mp_m1 = (p == 1.0) ? 1.0 : pow(m, p - 1.0);
        double const mp = mp_m1 * m;
        double const ratio = diff / m;
        phi = k_c * mp * fma(p * (p - 1.0) / 24.0, ratio * ratio, 1.0);
        dphi_db = 0.5 * k_c * p * mp_m1 * fma((p - 1.0) / 6.0, ratio, 1.0);
    } else {
        double const Va  = (ap > 0.0) ? ((k_c / (p + 1.0)) * pow(ap, p + 1.0)) : 0.0;
        double const dVb = (bp > 0.0) ? (k_c * pow(bp, p)) : 0.0;
        double const Vb  = (bp > 0.0) ? ((dVb * bp) / (p + 1.0)) : 0.0;
        phi = (Vb - Va) / diff;
        dphi_db = (dVb * diff - (Vb - Va)) / (diff * diff);
    }
    if (phi < 0.0) phi = 0.0;
    if (dphi_db < 0.0) dphi_db = 0.0;

    *out_f     = -phi * gamma;
    *out_df_dv = -(dt * dphi_db * gamma + phi * c_d);
}

double ksp_junction_unilateral_potential_energy(int32_t num_contacts,
                                                const KSPUnilateralContactParams *params,
                                                const double *penetration) {
    if (num_contacts <= 0 || !params || !penetration) return 0.0;
    double energy = 0.0;
    for (int32_t i = 0; i < num_contacts; ++i) {
        double const d = penetration[i];
        double const k_c = params[i].stiffness;
        double const p = (params[i].exponent >= 1.0) ? params[i].exponent : 1.0;
        if (d > 0.0 && k_c > 0.0) {
            energy += (k_c / (p + 1.0)) * pow(d, p + 1.0);
        }
    }
    return energy;
}

bool ksp_junction_solve_unilateral_contact(int32_t num_contacts,
                                           double dt,
                                           const double *G,
                                           const double *v_free,
                                           const double * _Nullable v_obstacle,
                                           const KSPUnilateralContactParams *params,
                                           double *io_penetration,
                                           double *out_forces,
                                           double *out_velocities) {
    if (num_contacts < 1 || num_contacts > KSP_MAX_JUNCTION_PORTS || !(dt > 0.0)) return false;
    if (!G || !v_free || !params || !io_penetration || !out_forces || !out_velocities) return false;

    const int32_t K = num_contacts;

    /* 0-iteration fast exit when all contacts remain separated at f = 0 */
    bool any_active = false;
    for (int32_t i = 0; i < K; ++i) {
        double const v_obs = v_obstacle ? v_obstacle[i] : 0.0;
        double f0 = 0.0, df0 = 0.0;
        eval_unilateral_1d(io_penetration[i], v_free[i] - v_obs, dt, &params[i], &f0, &df0);
        if (f0 < 0.0) {
            any_active = true;
            break;
        }
    }
    if (!any_active) {
        for (int32_t i = 0; i < K; ++i) {
            double const v_obs = v_obstacle ? v_obstacle[i] : 0.0;
            out_forces[i] = 0.0;
            out_velocities[i] = v_free[i];
            io_penetration[i] = fma(dt, v_free[i] - v_obs, io_penetration[i]);
        }
        return true;
    }

    /* Specialized 1D bracketed Newton-Raphson (strictly monotone R'(v) >= 1) */
    if (K == 1) {
        double const g00 = fmax(0.0, G[0]);
        double const vf = v_free[0];
        double const v_obs = v_obstacle ? v_obstacle[0] : 0.0;
        double const d0 = io_penetration[0];

        if (g00 == 0.0) {
            double f = 0.0, df = 0.0;
            eval_unilateral_1d(d0, vf - v_obs, dt, &params[0], &f, &df);
            out_forces[0] = f;
            out_velocities[0] = vf;
            io_penetration[0] = fma(dt, vf - v_obs, d0);
            return true;
        }

        double f_hi = 0.0, df_hi = 0.0;
        eval_unilateral_1d(d0, vf - v_obs, dt, &params[0], &f_hi, &df_hi);
        double v_hi = vf;
        double step = -( -g00 * f_hi ) / (1.0 - g00 * df_hi);
        if (!(step > 0.0)) step = fmax(1.0e-3, fabs(vf - v_obs) + 1.0);
        double v_lo = vf - 2.0 * step;
        for (int expand = 0; expand < 40; ++expand) {
            double fl = 0.0, dfl = 0.0;
            eval_unilateral_1d(d0, v_lo - v_obs, dt, &params[0], &fl, &dfl);
            double const rl = v_lo - vf - g00 * fl;
            if (rl <= 0.0) break;
            step *= 4.0;
            v_lo = vf - step;
        }

        double v = vf - 0.5 * (vf - v_lo);
        double const tol = 1.0e-14 * (1.0 + fabs(vf) + fabs(v_obs));
        double f = 0.0, df = 0.0;

        for (int iter = 0; iter < 40; ++iter) {
            eval_unilateral_1d(d0, v - v_obs, dt, &params[0], &f, &df);
            double const r = v - vf - g00 * f;
            if (fabs(r) <= tol || (v_hi - v_lo) <= tol) break;
            if (r > 0.0) v_hi = v;
            else         v_lo = v;

            double const dr = 1.0 - g00 * df;
            double const v_newt = v - r / dr;
            if (v_newt > v_lo && v_newt < v_hi) {
                v = v_newt;
            } else {
                v = 0.5 * (v_lo + v_hi);
            }
        }

        eval_unilateral_1d(d0, v - v_obs, dt, &params[0], &f, &df);
        out_forces[0] = f;
        out_velocities[0] = vf + g00 * f;
        io_penetration[0] = fma(dt, out_velocities[0] - v_obs, d0);
        return true;
    }

    /* General K x K coupled Newton-Raphson + Armijo backtracking line search */
    double v[KSP_MAX_JUNCTION_PORTS];
    double f[KSP_MAX_JUNCTION_PORTS];
    double df[KSP_MAX_JUNCTION_PORTS];
    double res[KSP_MAX_JUNCTION_PORTS];
    double neg_res[KSP_MAX_JUNCTION_PORTS];
    double dv[KSP_MAX_JUNCTION_PORTS];
    double J[KSP_MAX_JUNCTION_PORTS][KSP_MAX_JUNCTION_PORTS];

    double v_scale = 1.0;
    for (int32_t i = 0; i < K; ++i) {
        v[i] = v_free[i];
        v_scale += fabs(v_free[i]);
    }
    const double tol2 = (1.0e-13 * v_scale) * (1.0e-13 * v_scale);

    for (int iter = 0; iter < 36; ++iter) {
        for (int32_t i = 0; i < K; ++i) {
            double const v_obs = v_obstacle ? v_obstacle[i] : 0.0;
            eval_unilateral_1d(io_penetration[i], v[i] - v_obs, dt, &params[i], &f[i], &df[i]);
        }

        double r_norm2 = 0.0;
        for (int32_t i = 0; i < K; ++i) {
            double gf = 0.0;
            for (int32_t j = 0; j < K; ++j) {
                gf = fma(G[(size_t)i * (size_t)K + (size_t)j], f[j], gf);
            }
            double const ri = v[i] - v_free[i] - gf;
            res[i] = ri;
            neg_res[i] = -ri;
            r_norm2 = fma(ri, ri, r_norm2);
        }
        if (r_norm2 <= tol2) break;

        for (int32_t i = 0; i < K; ++i) {
            for (int32_t j = 0; j < K; ++j) {
                J[i][j] = ((i == j) ? 1.0 : 0.0) - G[(size_t)i * (size_t)K + (size_t)j] * df[j];
            }
        }
        if (!solve_small_linear_system(K, J, neg_res, dv)) break;

        double alpha = 1.0;
        double v_try[KSP_MAX_JUNCTION_PORTS];
        double f_try[KSP_MAX_JUNCTION_PORTS];
        for (int ls = 0; ls < 16; ++ls) {
            for (int32_t i = 0; i < K; ++i) {
                v_try[i] = fma(alpha, dv[i], v[i]);
                double const v_obs = v_obstacle ? v_obstacle[i] : 0.0;
                double dummy_df = 0.0;
                eval_unilateral_1d(io_penetration[i], v_try[i] - v_obs, dt, &params[i], &f_try[i], &dummy_df);
            }
            double try_norm2 = 0.0;
            for (int32_t i = 0; i < K; ++i) {
                double gf = 0.0;
                for (int32_t j = 0; j < K; ++j) {
                    gf = fma(G[(size_t)i * (size_t)K + (size_t)j], f_try[j], gf);
                }
                double const ri = v_try[i] - v_free[i] - gf;
                try_norm2 = fma(ri, ri, try_norm2);
            }
            if (try_norm2 <= (1.0 - 1.0e-4 * alpha) * r_norm2 || ls == 15) {
                memcpy(v, v_try, (size_t)K * sizeof(double));
                break;
            }
            alpha *= 0.5;
        }
    }

    for (int32_t i = 0; i < K; ++i) {
        double const v_obs = v_obstacle ? v_obstacle[i] : 0.0;
        eval_unilateral_1d(io_penetration[i], v[i] - v_obs, dt, &params[i], &out_forces[i], &df[i]);
    }
    for (int32_t i = 0; i < K; ++i) {
        double gf = 0.0;
        for (int32_t j = 0; j < K; ++j) {
            gf = fma(G[(size_t)i * (size_t)K + (size_t)j], out_forces[j], gf);
        }
        double const vi = v_free[i] + gf;
        out_velocities[i] = vi;
        double const v_obs = v_obstacle ? v_obstacle[i] : 0.0;
        io_penetration[i] = fma(dt, vi - v_obs, io_penetration[i]);
    }
    return true;
}

/* ========================================================================= *
 *  (b) Implicit Regularized Elasto-Plastic Bristle / LuGre Stick-Slip Friction
 * ========================================================================= */

static inline void eval_bristle_1d(double z_prev,
                                   double v_rel,
                                   double normal_force,
                                   double dt,
                                   const KSPBristleFrictionParams *prm,
                                   double *out_z_next,
                                   double *out_f,
                                   double *out_df_dv) {
    const double sig2 = (prm->sigma_2 >= 0.0) ? prm->sigma_2 : 0.0;
    if (!(normal_force > 0.0 && prm->sigma_0 > 0.0 && prm->mu_d > 0.0)) {
        *out_z_next = 0.0;
        *out_f      = -sig2 * v_rel;
        *out_df_dv  = -sig2;
        return;
    }

    const double sig0  = prm->sigma_0;
    const double sig1  = (prm->sigma_1 >= 0.0) ? prm->sigma_1 : 0.0;
    const double mu_d  = prm->mu_d;
    const double mu_s  = (prm->mu_s >= mu_d) ? prm->mu_s : mu_d;
    const double vs    = (prm->stribeck_vel > 1.0e-9) ? prm->stribeck_vel : 0.1;
    const double eps_v = (prm->reg_vel > 0.0) ? prm->reg_vel : 1.0e-6;

    /* C^infty zero-creep regularized speed |v_rel|_reg = sqrt(v_rel^2 + eps^2) - eps */
    const double hyp  = hypot(v_rel, eps_v);
    const double av   = fmax(0.0, hyp - eps_v);
    const double dav  = v_rel / hyp;

    const double inv_vs = 1.0 / vs;
    const double us     = v_rel * inv_vs;
    const double us2    = us * us;
    const double exp_s  = (us2 < 700.0) ? exp(-us2) : 0.0;
    const double dmu_sd = mu_s - mu_d;
    const double mu     = mu_d + dmu_sd * exp_s;
    const double dmu    = dmu_sd * exp_s * (-2.0 * us * inv_vs);

    const double g      = normal_force * mu;
    const double dg     = normal_force * dmu;
    const double alpha  = (sig0 * av) / g;
    const double dalpha = sig0 * (dav * g - av * dg) / (g * g);

    const double denom  = fma(dt, alpha, 1.0);
    const double z_next = fma(dt, v_rel, z_prev) / denom;
    const double dz_dt  = fma(-alpha, z_prev, v_rel) / denom;
    const double ddz_dv = fma(-dalpha, z_next, 1.0) / denom;

    *out_z_next = z_next;
    *out_f      = -(fma(sig0, z_next, fma(sig1, dz_dt, sig2 * v_rel)));
    *out_df_dv  = -(fma(fma(sig0, dt, sig1), ddz_dv, sig2));
}

bool ksp_junction_solve_bristle_friction(int32_t num_contacts,
                                         double dt,
                                         const double *G,
                                         const double *v_free,
                                         const double *v_drive,
                                         const double *normal_forces,
                                         const KSPBristleFrictionParams *params,
                                         double *io_bristle_z,
                                         double *out_forces,
                                         double *out_velocities) {
    if (num_contacts < 1 || num_contacts > KSP_MAX_JUNCTION_PORTS || !(dt > 0.0)) return false;
    if (!G || !v_free || !v_drive || !normal_forces || !params ||
        !io_bristle_z || !out_forces || !out_velocities) {
        return false;
    }

    const int32_t K = num_contacts;

    /* Specialized 1D bracketed Newton-Raphson + bisection (immune to Stribeck negative-slope folds) */
    if (K == 1) {
        const double g00 = fmax(0.0, G[0]);
        const double vf  = v_free[0];
        const double vb  = v_drive[0];
        const double fn  = normal_forces[0];
        const double z0  = io_bristle_z[0];

        if (g00 == 0.0 || (!(fn > 0.0) && !(params[0].sigma_2 > 0.0))) {
            double zn = 0.0, f = 0.0, df = 0.0;
            eval_bristle_1d(z0, vf - vb, fn, dt, &params[0], &zn, &f, &df);
            io_bristle_z[0] = zn;
            out_forces[0] = f;
            out_velocities[0] = vf + g00 * f;
            return true;
        }

        const double k_stick = params[0].sigma_0 * dt + fmax(0.0, params[0].sigma_1) + fmax(0.0, params[0].sigma_2);
        const double v_stick = (vf - g00 * (params[0].sigma_0 * z0 - k_stick * vb)) / (1.0 + g00 * k_stick);

        double half_w = g00 * (fmax(0.0, fn) * fmax(params[0].mu_s, params[0].mu_d)
                             + (params[0].sigma_0 + fmax(0.0, params[0].sigma_1) / dt) * fabs(z0))
                      + fabs(vb - vf) + 1.0;
        double v_lo = fmin(vf, vb) - half_w;
        double v_hi = fmax(vf, vb) + half_w;

        for (int expand = 0; expand < 32; ++expand) {
            double z_tmp = 0.0, fl = 0.0, fh = 0.0, df_tmp = 0.0;
            eval_bristle_1d(z0, v_lo - vb, fn, dt, &params[0], &z_tmp, &fl, &df_tmp);
            eval_bristle_1d(z0, v_hi - vb, fn, dt, &params[0], &z_tmp, &fh, &df_tmp);
            double const rl = v_lo - vf - g00 * fl;
            double const rh = v_hi - vf - g00 * fh;
            if (rl <= 0.0 && rh >= 0.0) break;
            half_w *= 4.0;
            if (rl > 0.0) v_lo = fmin(vf, vb) - half_w;
            if (rh < 0.0) v_hi = fmax(vf, vb) + half_w;
        }

        double v = (v_stick > v_lo && v_stick < v_hi) ? v_stick : (0.5 * (v_lo + v_hi));
        const double tol = 1.0e-14 * (1.0 + fabs(vf) + fabs(vb));
        double zn = 0.0, f = 0.0, df = 0.0;

        for (int iter = 0; iter < 48; ++iter) {
            eval_bristle_1d(z0, v - vb, fn, dt, &params[0], &zn, &f, &df);
            double const r = v - vf - g00 * f;
            if (fabs(r) <= tol || (v_hi - v_lo) <= tol) break;
            if (r > 0.0) v_hi = v;
            else         v_lo = v;

            double const dr = 1.0 - g00 * df;
            if (dr > 1.0e-9) {
                double const v_newt = v - r / dr;
                if (v_newt > v_lo && v_newt < v_hi) {
                    v = v_newt;
                    continue;
                }
            }
            v = 0.5 * (v_lo + v_hi);
        }

        eval_bristle_1d(z0, v - vb, fn, dt, &params[0], &zn, &f, &df);
        io_bristle_z[0] = zn;
        out_forces[0] = f;
        out_velocities[0] = vf + g00 * f;
        return true;
    }

    /* Multi-port K x K coupled damped Newton-Raphson */
    double v[KSP_MAX_JUNCTION_PORTS];
    double zn[KSP_MAX_JUNCTION_PORTS];
    double f[KSP_MAX_JUNCTION_PORTS];
    double df[KSP_MAX_JUNCTION_PORTS];
    double res[KSP_MAX_JUNCTION_PORTS];
    double neg_res[KSP_MAX_JUNCTION_PORTS];
    double dv[KSP_MAX_JUNCTION_PORTS];
    double J[KSP_MAX_JUNCTION_PORTS][KSP_MAX_JUNCTION_PORTS];

    for (int32_t i = 0; i < K; ++i) {
        double const k_st = (normal_forces[i] > 0.0)
            ? (params[i].sigma_0 * dt + fmax(0.0, params[i].sigma_1) + fmax(0.0, params[i].sigma_2))
            : fmax(0.0, params[i].sigma_2);
        df[i] = k_st;
    }
    for (int32_t i = 0; i < K; ++i) {
        double rhs_i = v_free[i];
        for (int32_t j = 0; j < K; ++j) {
            double const gij = G[(size_t)i * (size_t)K + (size_t)j];
            J[i][j] = ((i == j) ? 1.0 : 0.0) + gij * df[j];
            double const zj = (normal_forces[j] > 0.0) ? (params[j].sigma_0 * io_bristle_z[j]) : 0.0;
            rhs_i += gij * (df[j] * v_drive[j] - zj);
        }
        neg_res[i] = rhs_i;
    }
    if (!solve_small_linear_system(K, J, neg_res, v)) {
        memcpy(v, v_free, (size_t)K * sizeof(double));
    }

    double v_scale = 1.0;
    for (int32_t i = 0; i < K; ++i) v_scale += fabs(v_free[i]) + fabs(v_drive[i]);
    const double tol2 = (1.0e-13 * v_scale) * (1.0e-13 * v_scale);

    for (int iter = 0; iter < 48; ++iter) {
        for (int32_t i = 0; i < K; ++i) {
            eval_bristle_1d(io_bristle_z[i], v[i] - v_drive[i], normal_forces[i],
                            dt, &params[i], &zn[i], &f[i], &df[i]);
        }

        double r_norm2 = 0.0;
        for (int32_t i = 0; i < K; ++i) {
            double gf = 0.0;
            for (int32_t j = 0; j < K; ++j) {
                gf = fma(G[(size_t)i * (size_t)K + (size_t)j], f[j], gf);
            }
            double const ri = v[i] - v_free[i] - gf;
            res[i] = ri;
            neg_res[i] = -ri;
            r_norm2 = fma(ri, ri, r_norm2);
        }
        if (r_norm2 <= tol2) break;

        bool solved = false;
        double reg = 0.0;
        for (int attempt = 0; attempt < 4 && !solved; ++attempt) {
            for (int32_t i = 0; i < K; ++i) {
                for (int32_t j = 0; j < K; ++j) {
                    J[i][j] = ((i == j) ? (1.0 + reg) : 0.0) - G[(size_t)i * (size_t)K + (size_t)j] * df[j];
                }
            }
            solved = solve_small_linear_system(K, J, neg_res, dv);
            reg = (reg == 0.0) ? 1.0e-6 : (reg * 100.0);
        }
        if (!solved) break;

        double alpha = 1.0;
        double v_try[KSP_MAX_JUNCTION_PORTS];
        double f_try[KSP_MAX_JUNCTION_PORTS];
        for (int ls = 0; ls < 16; ++ls) {
            for (int32_t i = 0; i < K; ++i) {
                v_try[i] = fma(alpha, dv[i], v[i]);
                double zt = 0.0, dft = 0.0;
                eval_bristle_1d(io_bristle_z[i], v_try[i] - v_drive[i], normal_forces[i],
                                dt, &params[i], &zt, &f_try[i], &dft);
            }
            double try_norm2 = 0.0;
            for (int32_t i = 0; i < K; ++i) {
                double gf = 0.0;
                for (int32_t j = 0; j < K; ++j) {
                    gf = fma(G[(size_t)i * (size_t)K + (size_t)j], f_try[j], gf);
                }
                double const ri = v_try[i] - v_free[i] - gf;
                try_norm2 = fma(ri, ri, try_norm2);
            }
            if (try_norm2 <= (1.0 - 1.0e-4 * alpha) * r_norm2 || ls == 15) {
                memcpy(v, v_try, (size_t)K * sizeof(double));
                break;
            }
            alpha *= 0.5;
        }
    }

    for (int32_t i = 0; i < K; ++i) {
        eval_bristle_1d(io_bristle_z[i], v[i] - v_drive[i], normal_forces[i],
                        dt, &params[i], &io_bristle_z[i], &out_forces[i], &df[i]);
    }
    for (int32_t i = 0; i < K; ++i) {
        double gf = 0.0;
        for (int32_t j = 0; j < K; ++j) {
            gf = fma(G[(size_t)i * (size_t)K + (size_t)j], out_forces[j], gf);
        }
        out_velocities[i] = v_free[i] + gf;
    }
    return true;
}

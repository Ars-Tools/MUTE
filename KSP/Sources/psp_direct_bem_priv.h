//
//  psp_direct_bem_priv.h
//  MUTE — Shared Internal Helpers & Quadrature Tables for 2D & 3D Direct/Indirect BEM
//
#ifndef MUTE_PSP_DIRECT_BEM_PRIV_H
#define MUTE_PSP_DIRECT_BEM_PRIV_H

#include "psp_direct_bem.h"
#include <complex.h>
#include <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define PSP_INV_2PI  0.15915494309189533576888376337251436
#define PSP_INV_4PI  0.07957747154594766788444188168625718
#define PSP_EPS_F32  1.1920928955078125e-7
#define PSP_EULER    0.57721566490153286060651209008240243

static inline PSPDirectBEMComplex c_make(double re, double im) {
    PSPDirectBEMComplex z = { re, im };
    return z;
}

static inline PSPDirectBEMComplex c_zero(void) {
    return c_make(0.0, 0.0);
}

static inline bool c_is_zero(PSPDirectBEMComplex a) {
    return a.re == 0.0 && a.im == 0.0;
}

static inline PSPDirectBEMComplex c_add(PSPDirectBEMComplex a, PSPDirectBEMComplex b) {
    return c_make(a.re + b.re, a.im + b.im);
}

static inline PSPDirectBEMComplex c_sub(PSPDirectBEMComplex a, PSPDirectBEMComplex b) {
    return c_make(a.re - b.re, a.im - b.im);
}

static inline PSPDirectBEMComplex c_neg(PSPDirectBEMComplex a) {
    return c_make(-a.re, -a.im);
}

static inline PSPDirectBEMComplex c_conj(PSPDirectBEMComplex a) {
    return c_make(a.re, -a.im);
}

static inline PSPDirectBEMComplex c_scale(PSPDirectBEMComplex a, double s) {
    return c_make(a.re * s, a.im * s);
}

static inline PSPDirectBEMComplex c_mul(PSPDirectBEMComplex a, PSPDirectBEMComplex b) {
    return c_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

static inline PSPDirectBEMComplex c_fma(PSPDirectBEMComplex a, PSPDirectBEMComplex b, PSPDirectBEMComplex acc) {
    return c_make(fma(a.re, b.re, fma(-a.im, b.im, acc.re)),
                  fma(a.re, b.im, fma(a.im, b.re, acc.im)));
}

static inline double c_abs2(PSPDirectBEMComplex a) {
    return a.re * a.re + a.im * a.im;
}

static inline double c_abs(PSPDirectBEMComplex a) {
    return hypot(a.re, a.im);
}

static inline PSPDirectBEMComplex c_div(PSPDirectBEMComplex a, PSPDirectBEMComplex b) {
    double ar = fabs(b.re), ai = fabs(b.im);
    if (ar >= ai) {
        double r = b.im / b.re;
        double d = b.re + b.im * r;
        return c_make((a.re + a.im * r) / d, (a.im - a.re * r) / d);
    } else {
        double r = b.re / b.im;
        double d = b.im + b.re * r;
        return c_make((a.re * r + a.im) / d, (a.im * r - a.re) / d);
    }
}

static inline PSPDirectBEMComplex c_exp_iz(PSPDirectBEMComplex z) {
    double damp = (z.im == 0.0) ? 1.0 : exp(-z.im);
    return c_make(damp * cos(z.re), damp * sin(z.re));
}

static const double GL4_X[4] = {
    -0.86113631159405257522, -0.33998104358485626480,
     0.33998104358485626480,  0.86113631159405257522
};
static const double GL4_W[4] = {
     0.34785484513745385737,  0.65214515486254614263,
     0.65214515486254614263,  0.34785484513745385737
};

static const double GL8_X[8] = {
    -0.96028985649753623168, -0.79666647741362673959,
    -0.52553240991632898582, -0.18343464249564980494,
     0.18343464249564980494,  0.52553240991632898582,
     0.79666647741362673959,  0.96028985649753623168
};
static const double GL8_W[8] = {
     0.10122853629037625915,  0.22238103445337447054,
     0.31370664587788728734,  0.36268378337836198297,
     0.36268378337836198297,  0.31370664587788728734,
     0.22238103445337447054,  0.10122853629037625915
};

static const double GL12_X[12] = {
    -0.98156063424671925069, -0.90411725637047485668,
    -0.76990267419430468704, -0.58731795428661744730,
    -0.36783149899818019375, -0.12523340851146891547,
     0.12523340851146891547,  0.36783149899818019375,
     0.58731795428661744730,  0.76990267419430468704,
     0.90411725637047485668,  0.98156063424671925069
};
static const double GL12_W[12] = {
     0.04717533638651182719,  0.10693932599531843096,
     0.16007832854334622633,  0.20316742672306592175,
     0.23349253653835480876,  0.24914704581340278500,
     0.24914704581340278500,  0.23349253653835480876,
     0.20316742672306592175,  0.16007832854334622633,
     0.10693932599531843096,  0.04717533638651182719
};

#define DUN7_A1 0.79742698535308732240
#define DUN7_B1 0.10128650732345633880
#define DUN7_A2 0.05971587178976982046
#define DUN7_B2 0.47014206410511508977
#define DUN7_W0 0.22500000000000000000
#define DUN7_W1 0.12593918054482715260
#define DUN7_W2 0.13239415278850618074

static const double TRI7_U[7] = {
    1.0 / 3.0,
    DUN7_A1, DUN7_B1, DUN7_B1,
    DUN7_A2, DUN7_B2, DUN7_B2
};
static const double TRI7_V[7] = {
    1.0 / 3.0,
    DUN7_B1, DUN7_A1, DUN7_B1,
    DUN7_B2, DUN7_A2, DUN7_B2
};
static const double TRI7_W[7] = {
    DUN7_W0,
    DUN7_W1, DUN7_W1, DUN7_W1,
    DUN7_W2, DUN7_W2, DUN7_W2
};

typedef struct {
    PSPDirectBEMComplex V;
    PSPDirectBEMComplex K;
    PSPDirectBEMComplex Kp;
    PSPDirectBEMComplex H;
} LayerQuad;

static inline LayerQuad layer_zero(void) {
    LayerQuad q = { c_zero(), c_zero(), c_zero(), c_zero() };
    return q;
}

static inline LayerQuad layer_add(LayerQuad a, LayerQuad b) {
    LayerQuad q = {
        c_add(a.V,  b.V),
        c_add(a.K,  b.K),
        c_add(a.Kp, b.Kp),
        c_add(a.H,  b.H)
    };
    return q;
}

static inline bool layer_converged(const LayerQuad * __nonnull coarse, const LayerQuad * __nonnull fine,
                                   bool need_V, bool need_K, bool need_Kp, bool need_H,
                                   double tol) {
    const double tol2 = tol * tol;
    const double abs_floor2 = 1e-26;
    if (need_V) {
        double d2 = c_abs2(c_sub(fine->V, coarse->V));
        double n2 = c_abs2(fine->V);
        if (d2 > tol2 * n2 + abs_floor2) return false;
    }
    if (need_K) {
        double d2 = c_abs2(c_sub(fine->K, coarse->K));
        double n2 = c_abs2(fine->K);
        if (d2 > tol2 * n2 + abs_floor2) return false;
    }
    if (need_Kp) {
        double d2 = c_abs2(c_sub(fine->Kp, coarse->Kp));
        double n2 = c_abs2(fine->Kp);
        if (d2 > tol2 * n2 + abs_floor2) return false;
    }
    if (need_H) {
        double d2 = c_abs2(c_sub(fine->H, coarse->H));
        double n2 = c_abs2(fine->H);
        if (d2 > tol2 * n2 + abs_floor2) return false;
    }
    return true;
}

static inline int singularity_order_for(uint8_t bc_kind, bool use_beta) {
    if (use_beta && bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET) return 3;
    if (bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET || use_beta) return 2;
    return 1;
}

static inline PSPDirectBEMComplex combine_column_entry(const LayerQuad * __nonnull L,
                                                       uint8_t bc_kind,
                                                       PSPDirectBEMComplex bc_alpha,
                                                       PSPDirectBEMComplex beta,
                                                       bool is_diag) {
    const double half = is_diag ? 0.5 : 0.0;
    const bool use_beta = !c_is_zero(beta);

    switch (bc_kind) {
        case PSP_DIRECT_BEM_BC_NEUMANN: {
            PSPDirectBEMComplex res = c_make(L->K.re + half, L->K.im);
            if (use_beta) {
                res = c_fma(beta, L->H, res);
            }
            return res;
        }
        case PSP_DIRECT_BEM_BC_DIRICHLET: {
            PSPDirectBEMComplex res = c_neg(L->V);
            if (use_beta) {
                PSPDirectBEMComplex term = c_make(half - L->Kp.re, -L->Kp.im);
                res = c_fma(beta, term, res);
            }
            return res;
        }
        default: {
            PSPDirectBEMComplex Ap = c_make(L->K.re + half, L->K.im);
            PSPDirectBEMComplex Aq = c_neg(L->V);
            if (use_beta) {
                Ap = c_fma(beta, L->H, Ap);
                PSPDirectBEMComplex term = c_make(half - L->Kp.re, -L->Kp.im);
                Aq = c_fma(beta, term, Aq);
            }
            return c_fma(bc_alpha, Aq, Ap);
        }
    }
}

static inline PSPDirectBEMComplex combine_indirect_row_entry(const LayerQuad * __nonnull L,
                                                             uint8_t row_bc_kind,
                                                             PSPDirectBEMComplex row_bc_alpha,
                                                             const PSPIndirectBEMAnsatz * __nonnull ansatz,
                                                             bool is_diag) {
    const double half = is_diag ? 0.5 : 0.0;
    const bool use_V = !c_is_zero(ansatz->c_V);
    const bool use_K = !c_is_zero(ansatz->c_K);

    switch (row_bc_kind) {
        case PSP_DIRECT_BEM_BC_DIRICHLET: {
            PSPDirectBEMComplex res = c_zero();
            if (use_V) res = c_fma(ansatz->c_V, L->V, res);
            if (use_K) res = c_fma(ansatz->c_K, c_make(L->K.re - half, L->K.im), res);
            return res;
        }
        case PSP_DIRECT_BEM_BC_NEUMANN: {
            PSPDirectBEMComplex res = c_zero();
            if (use_V) res = c_fma(ansatz->c_V, c_make(L->Kp.re + half, L->Kp.im), res);
            if (use_K) res = c_fma(ansatz->c_K, L->H, res);
            return res;
        }
        default: {
            PSPDirectBEMComplex p_part = c_zero();
            PSPDirectBEMComplex q_part = c_zero();
            if (use_V) {
                p_part = c_fma(ansatz->c_V, L->V, p_part);
                q_part = c_fma(ansatz->c_V, c_make(L->Kp.re + half, L->Kp.im), q_part);
            }
            if (use_K) {
                p_part = c_fma(ansatz->c_K, c_make(L->K.re - half, L->K.im), p_part);
                q_part = c_fma(ansatz->c_K, L->H, q_part);
            }
            return c_sub(q_part, c_mul(row_bc_alpha, p_part));
        }
    }
}

__attribute__((visibility("hidden")))
void psp_bem_self_integrals_3d(PSPDirectBEMComplex k,
                               const PSPDirectBEMElement3D * __nonnull el,
                               bool need_V, bool need_H,
                               PSPDirectBEMComplex * __nonnull V_out,
                               PSPDirectBEMComplex * __nonnull H_out);

__attribute__((visibility("hidden")))
LayerQuad psp_bem_integrate_triangle_3d(const PSPDirectBEMParams * __nonnull params,
                                        simd_double3 x, simd_double3 nx,
                                        const PSPDirectBEMElement3D * __nonnull src,
                                        bool need_V, bool need_K, bool need_Kp, bool need_H);

#endif

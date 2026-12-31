//
//  psp_direct_bem_indirect3d.c
//  MUTE — 3D Indirect BEM, Oriented Acoustic Dipoles, & SIMD Split Evaluation
//
#include "psp_direct_bem_priv.h"

static inline PSPDirectBEMComplex indirect_entry_3d(const PSPDirectBEMElement3D *elements,
                                                    const PSPDirectBEMComplex *diag,
                                                    intptr_t row, intptr_t col,
                                                    const PSPDirectBEMParams *params,
                                                    const PSPIndirectBEMAnsatz *ansatz) {
    if (row == col) return diag[row];

    const PSPDirectBEMElement3D *target = &elements[row];
    const PSPDirectBEMElement3D *source = &elements[col];
    const bool use_V = !c_is_zero(ansatz->c_V);
    const bool use_K = !c_is_zero(ansatz->c_K);

    bool need_p = (target->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_q = (target->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);

    LayerQuad L = psp_bem_integrate_triangle_3d(params,
                                                target->centroid, target->normal,
                                                source,
                                                use_V && need_p,
                                                use_K && need_p,
                                                use_V && need_q,
                                                use_K && need_q);
    return combine_indirect_row_entry(&L, target->bc_kind, target->bc_alpha, ansatz, false);
}

typedef struct {
    const PSPDirectBEMElement3D *elements;
    const PSPDirectBEMComplex *diag;
    intptr_t count;
    const PSPDirectBEMParams *params;
    const PSPIndirectBEMAnsatz *ansatz;
    bool accumulate;
    enum CBLAS_TRANSPOSE trans;
    intptr_t nrhs;
    const PSPDirectBEMComplex *X;
    intptr_t ldX;
    PSPDirectBEMComplex *Y;
    intptr_t ldY;
    const intptr_t *row_starts;
    const int32_t *col_indices;
} Indirect3DContext;

static void indirect_diag_3d_worker(void *ctx_ptr, size_t idx) {
    Indirect3DContext *ctx = (Indirect3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    const PSPDirectBEMElement3D *el = &ctx->elements[i];
    const bool use_V = !c_is_zero(ctx->ansatz->c_V);
    const bool use_K = !c_is_zero(ctx->ansatz->c_K);
    bool need_V = use_V && (el->bc_kind != PSP_DIRECT_BEM_BC_NEUMANN);
    bool need_H = use_K && (el->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);

    LayerQuad L = layer_zero();
    psp_bem_self_integrals_3d(ctx->params->wavenumber, el, need_V, need_H, &L.V, &L.H);
    ctx->Y[i] = combine_indirect_row_entry(&L, el->bc_kind, el->bc_alpha, ctx->ansatz, true);
}

void psp_indirect_bem_3d_diagonal(const PSPDirectBEMElement3D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params,
                                  const PSPIndirectBEMAnsatz *ansatz,
                                  PSPDirectBEMComplex *diag_out) {
    if (count <= 0) return;
    Indirect3DContext ctx = { elements, NULL, count, params, ansatz, false, CblasNoTrans, 1, NULL, 0, diag_out, count, NULL, NULL };
    if (count >= 64) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, indirect_diag_3d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) indirect_diag_3d_worker(&ctx, (size_t)i);
    }
}

static void indirect_matvec_3d_worker(void *ctx_ptr, size_t idx) {
    Indirect3DContext *ctx = (Indirect3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t n = ctx->count;
    intptr_t nrhs = ctx->nrhs;

    if (nrhs == 1) {
        PSPDirectBEMComplex sum = ctx->accumulate ? ctx->Y[i] : c_zero();
        for (intptr_t j = 0; j < n; ++j) {
            PSPDirectBEMComplex a;
            switch (ctx->trans) {
                case CblasNoTrans:
                    a = indirect_entry_3d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
                    break;
                case CblasTrans:
                    a = indirect_entry_3d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz);
                    break;
                default:
                    a = c_conj(indirect_entry_3d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz));
                    break;
            }
            sum = c_fma(a, ctx->X[j], sum);
        }
        ctx->Y[i] = sum;
        return;
    }

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < nrhs; ++c) ctx->Y[i + c * ctx->ldY] = c_zero();
    }
    for (intptr_t j = 0; j < n; ++j) {
        PSPDirectBEMComplex a;
        switch (ctx->trans) {
            case CblasNoTrans:
                a = indirect_entry_3d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
                break;
            case CblasTrans:
                a = indirect_entry_3d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz);
                break;
            default:
                a = c_conj(indirect_entry_3d(ctx->elements, ctx->diag, j, i, ctx->params, ctx->ansatz));
                break;
        }
        for (intptr_t c = 0; c < nrhs; ++c) {
            ctx->Y[i + c * ctx->ldY] = c_fma(a, ctx->X[j + c * ctx->ldX], ctx->Y[i + c * ctx->ldY]);
        }
    }
}

void psp_indirect_bem_3d_matvec(const PSPDirectBEMElement3D *elements,
                                const PSPDirectBEMComplex *diag,
                                intptr_t count,
                                const PSPDirectBEMParams *params,
                                const PSPIndirectBEMAnsatz *ansatz,
                                bool accumulate,
                                enum CBLAS_TRANSPOSE trans,
                                intptr_t nrhs,
                                const PSPDirectBEMComplex *X,
                                intptr_t ldX,
                                PSPDirectBEMComplex *Y,
                                intptr_t ldY) {
    if (count <= 0 || nrhs <= 0) return;
    Indirect3DContext ctx = { elements, diag, count, params, ansatz, accumulate, trans, nrhs, X, ldX, Y, ldY, NULL, NULL };
    if (count >= 16) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, indirect_matvec_3d_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) indirect_matvec_3d_worker(&ctx, (size_t)i);
    }
}

static void indirect_matvec_3d_near_csr_worker(void *ctx_ptr, size_t idx) {
    Indirect3DContext *ctx = (Indirect3DContext *)ctx_ptr;
    intptr_t i = (intptr_t)idx;
    intptr_t nrhs = ctx->nrhs;
    intptr_t start = ctx->row_starts[i];
    intptr_t end = ctx->row_starts[i + 1];

    if (nrhs == 1) {
        PSPDirectBEMComplex sum = ctx->accumulate ? ctx->Y[i] : c_zero();
        sum = c_fma(ctx->diag[i], ctx->X[i], sum);
        if (ctx->col_indices) {
            for (intptr_t p = start; p < end; ++p) {
                intptr_t j = (intptr_t)ctx->col_indices[p];
                PSPDirectBEMComplex a = indirect_entry_3d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
                sum = c_fma(a, ctx->X[j], sum);
            }
        }
        ctx->Y[i] = sum;
        return;
    }

    for (intptr_t c = 0; c < nrhs; ++c) {
        PSPDirectBEMComplex base = ctx->accumulate ? ctx->Y[i + c * ctx->ldY] : c_zero();
        ctx->Y[i + c * ctx->ldY] = c_fma(ctx->diag[i], ctx->X[i + c * ctx->ldX], base);
    }
    if (ctx->col_indices) {
        for (intptr_t p = start; p < end; ++p) {
            intptr_t j = (intptr_t)ctx->col_indices[p];
            PSPDirectBEMComplex a = indirect_entry_3d(ctx->elements, ctx->diag, i, j, ctx->params, ctx->ansatz);
            for (intptr_t c = 0; c < nrhs; ++c) {
                ctx->Y[i + c * ctx->ldY] = c_fma(a, ctx->X[j + c * ctx->ldX], ctx->Y[i + c * ctx->ldY]);
            }
        }
    }
}

void psp_indirect_bem_3d_matvec_near_csr(const PSPDirectBEMElement3D *elements,
                                         const PSPDirectBEMComplex *diag,
                                         intptr_t count,
                                         const PSPDirectBEMParams *params,
                                         const PSPIndirectBEMAnsatz *ansatz,
                                         const intptr_t *row_starts,
                                         const int32_t * _Nullable col_indices,
                                         bool accumulate,
                                         intptr_t nrhs,
                                         const PSPDirectBEMComplex *X,
                                         intptr_t ldX,
                                         PSPDirectBEMComplex *Y,
                                         intptr_t ldY) {
    if (count <= 0 || nrhs <= 0) return;
    Indirect3DContext ctx = { elements, diag, count, params, ansatz, accumulate, CblasNoTrans, nrhs, X, ldX, Y, ldY, row_starts, col_indices };
    if (count >= 16) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, indirect_matvec_3d_near_csr_worker);
    } else {
        for (intptr_t i = 0; i < count; ++i) indirect_matvec_3d_near_csr_worker(&ctx, (size_t)i);
    }
}

static void dense_indirect_3d_worker(void *ctx_ptr, size_t idx) {
    Indirect3DContext *ctx = (Indirect3DContext *)ctx_ptr;
    intptr_t col = (intptr_t)idx;
    PSPDirectBEMComplex *colPtr = ctx->Y + col * ctx->ldY;
    for (intptr_t row = 0; row < ctx->count; ++row) {
        colPtr[row] = indirect_entry_3d(ctx->elements, ctx->diag, row, col, ctx->params, ctx->ansatz);
    }
}

void psp_indirect_bem_3d_assemble_dense(const PSPDirectBEMElement3D *elements,
                                        const PSPDirectBEMComplex *diag,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        PSPDirectBEMComplex *A_out,
                                        intptr_t ldA) {
    if (count <= 0) return;
    Indirect3DContext ctx = { elements, diag, count, params, ansatz, false, CblasNoTrans, 1, NULL, 0, A_out, ldA, NULL, NULL };
    if (count >= 8) {
        dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &ctx, dense_indirect_3d_worker);
    } else {
        for (intptr_t c = 0; c < count; ++c) dense_indirect_3d_worker(&ctx, (size_t)c);
    }
}

typedef struct {
    const PSPDirectBEMElement3D *elements;
    intptr_t count;
    const PSPDirectBEMParams *params;
    const PSPIndirectBEMAnsatz *ansatz;
    const PSPDirectBEMComplex *density;
    intptr_t ldD;
    intptr_t nrhs;
    const simd_double3 *receivers;
    intptr_t nr;
    bool accumulate;
    PSPDirectBEMComplex *out;
    intptr_t ldOut;
} IndirectEval3DContext;

static void indirect_eval_3d_worker(void *ctx_ptr, size_t idx) {
    IndirectEval3DContext *ctx = (IndirectEval3DContext *)ctx_ptr;
    intptr_t r = (intptr_t)idx;
    simd_double3 xr = ctx->receivers[r];
    simd_double3 dummy_n = simd_make_double3(0.0, 0.0, 0.0);
    const bool use_V = !c_is_zero(ctx->ansatz->c_V);
    const bool use_K = !c_is_zero(ctx->ansatz->c_K);

    if (!ctx->accumulate) {
        for (intptr_t c = 0; c < ctx->nrhs; ++c) ctx->out[r + c * ctx->ldOut] = c_zero();
    }

    for (intptr_t j = 0; j < ctx->count; ++j) {
        LayerQuad L = psp_bem_integrate_triangle_3d(ctx->params, xr, dummy_n, &ctx->elements[j],
                                                    use_V, use_K, false, false);
        PSPDirectBEMComplex w = c_zero();
        if (use_V) w = c_fma(ctx->ansatz->c_V, L.V, w);
        if (use_K) w = c_fma(ctx->ansatz->c_K, L.K, w);
        for (intptr_t c = 0; c < ctx->nrhs; ++c) {
            ctx->out[r + c * ctx->ldOut] = c_fma(w, ctx->density[j + c * ctx->ldD], ctx->out[r + c * ctx->ldOut]);
        }
    }
}

void psp_indirect_bem_3d_evaluate_field(const PSPDirectBEMElement3D *elements,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        const PSPDirectBEMComplex *density,
                                        intptr_t ldD,
                                        intptr_t nrhs,
                                        const simd_double3 *receivers,
                                        intptr_t nr,
                                        bool accumulate,
                                        PSPDirectBEMComplex *out,
                                        intptr_t ldOut) {
    if (count <= 0 || nr <= 0 || nrhs <= 0) return;
    IndirectEval3DContext ctx = { elements, count, params, ansatz, density, ldD, nrhs, receivers, nr, accumulate, out, ldOut };
    if (nr >= 16) {
        dispatch_apply_f((size_t)nr, DISPATCH_APPLY_AUTO, &ctx, indirect_eval_3d_worker);
    } else {
        for (intptr_t r = 0; r < nr; ++r) indirect_eval_3d_worker(&ctx, (size_t)r);
    }
}

/* ========================================================================= *
 *  3D Oriented Acoustic Dipole Sources & SIMD Split Scattered Evaluation
 * ========================================================================= */

static inline PSPDirectBEMComplex c3_dot_real(PSPDirectBEMComplex3 m, simd_double3 v) {
    return c_make(fma(m.x.re, v.x, fma(m.y.re, v.y, m.z.re * v.z)),
                  fma(m.x.im, v.x, fma(m.y.im, v.y, m.z.im * v.z)));
}

static inline void eval_dipole_3d_point(PSPDirectBEMComplex k,
                                        simd_double3 x,
                                        simd_double3 nx,
                                        bool need_dpdn,
                                        simd_double3 xd,
                                        PSPDirectBEMComplex3 md,
                                        PSPDirectBEMComplex *out_p,
                                        PSPDirectBEMComplex *out_dpdn) {
    simd_double3 const d = x - xd;
    double const r2 = simd_length_squared(d);
    if (r2 <= 1.0e-30) {
        *out_p = c_zero();
        *out_dpdn = c_zero();
        return;
    }

    double const inv_r2 = 1.0 / r2;
    double const r = sqrt(r2);
    PSPDirectBEMComplex const z = c_scale(k, r);
    PSPDirectBEMComplex const G = c_scale(c_exp_iz(z), PSP_INV_4PI / r);
    PSPDirectBEMComplex const one_minus_iz = c_make(1.0 + z.im, -z.re);
    PSPDirectBEMComplex const m_dot_d = c3_dot_real(md, d);
    PSPDirectBEMComplex const G_inv_r2 = c_scale(G, inv_r2);

    *out_p = c_mul(m_dot_d, c_mul(one_minus_iz, G_inv_r2));

    if (!need_dpdn) {
        *out_dpdn = c_zero();
        return;
    }

    PSPDirectBEMComplex const m_dot_nx = c3_dot_real(md, nx);
    double const d_dot_nx = simd_dot(d, nx);
    PSPDirectBEMComplex const z2 = c_mul(z, z);
    PSPDirectBEMComplex const poly = c_make(3.0 + 3.0 * z.im - z2.re, -3.0 * z.re - z2.im);
    PSPDirectBEMComplex const term1 = c_mul(one_minus_iz, m_dot_nx);
    PSPDirectBEMComplex const term2 = c_mul(poly, c_scale(m_dot_d, d_dot_nx * inv_r2));
    *out_dpdn = c_mul(G_inv_r2, c_sub(term1, term2));
}

void psp_direct_bem_3d_incident_dipoles(const PSPDirectBEMElement3D *elements,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const simd_double3 *positions,
                                        const PSPDirectBEMComplex3 *moments,
                                        intptr_t nd,
                                        PSPDirectBEMComplex *B,
                                        intptr_t ldB) {
    if (count <= 0 || nd <= 0) return;
    const PSPDirectBEMComplex k = params->wavenumber;
    const PSPDirectBEMComplex beta = params->beta;
    const bool use_beta = !c_is_zero(beta);

    for (intptr_t d = 0; d < nd; ++d) {
        const simd_double3 xd = positions[d];
        const PSPDirectBEMComplex3 md = moments[d];
        PSPDirectBEMComplex *col = B + d * ldB;
        for (intptr_t i = 0; i < count; ++i) {
            PSPDirectBEMComplex p_inc = c_zero(), dpdn = c_zero();
            eval_dipole_3d_point(k, elements[i].centroid, elements[i].normal,
                                 use_beta, xd, md, &p_inc, &dpdn);
            if (use_beta) {
                p_inc = c_fma(beta, dpdn, p_inc);
            }
            col[i] = p_inc;
        }
    }
}

void psp_indirect_bem_3d_incident_dipoles(const PSPDirectBEMElement3D *elements,
                                          intptr_t count,
                                          const PSPDirectBEMParams *params,
                                          const simd_double3 *positions,
                                          const PSPDirectBEMComplex3 *moments,
                                          intptr_t nd,
                                          PSPDirectBEMComplex *B,
                                          intptr_t ldB) {
    if (count <= 0 || nd <= 0) return;
    const PSPDirectBEMComplex k = params->wavenumber;

    for (intptr_t d = 0; d < nd; ++d) {
        const simd_double3 xd = positions[d];
        const PSPDirectBEMComplex3 md = moments[d];
        PSPDirectBEMComplex *col = B + d * ldB;
        for (intptr_t i = 0; i < count; ++i) {
            const PSPDirectBEMElement3D *el = &elements[i];
            const bool need_dpdn = (el->bc_kind != PSP_DIRECT_BEM_BC_DIRICHLET);
            PSPDirectBEMComplex p_inc = c_zero(), dpdn = c_zero();
            eval_dipole_3d_point(k, el->centroid, el->normal, need_dpdn, xd, md, &p_inc, &dpdn);

            switch (el->bc_kind) {
                case PSP_DIRECT_BEM_BC_DIRICHLET:
                    col[i] = c_sub(el->bc_value, p_inc);
                    break;
                case PSP_DIRECT_BEM_BC_NEUMANN:
                    col[i] = c_sub(el->bc_value, dpdn);
                    break;
                default: {
                    PSPDirectBEMComplex comb = c_sub(dpdn, c_mul(el->bc_alpha, p_inc));
                    col[i] = c_sub(el->bc_value, comb);
                    break;
                }
            }
        }
    }
}

void psp_direct_bem_3d_dipole_field(PSPDirectBEMComplex wavenumber,
                                    const simd_double3 *positions,
                                    const PSPDirectBEMComplex3 *moments,
                                    intptr_t nd,
                                    const simd_double3 *receivers,
                                    intptr_t nr,
                                    PSPDirectBEMComplex *out,
                                    intptr_t ldOut) {
    if (nd <= 0 || nr <= 0) return;
    const simd_double3 zero_n = simd_make_double3(0.0, 0.0, 0.0);
    for (intptr_t d = 0; d < nd; ++d) {
        const simd_double3 xd = positions[d];
        const PSPDirectBEMComplex3 md = moments[d];
        PSPDirectBEMComplex *col = out + d * ldOut;
        for (intptr_t r = 0; r < nr; ++r) {
            PSPDirectBEMComplex p_inc = c_zero(), dummy = c_zero();
            eval_dipole_3d_point(wavenumber, receivers[r], zero_n, false, xd, md, &p_inc, &dummy);
            col[r] = p_inc;
        }
    }
}

static inline __attribute__((__always_inline__)) void bem_simd_sincos_d4(simd_double4 x,
                                                                         simd_double4 * restrict out_sin,
                                                                         simd_double4 * restrict out_cos) {
    if (__builtin_expect(!simd_all(simd_abs(x) < 1.0e6), 0)) {
        *out_sin = simd_make_double4(sin(x[0]), sin(x[1]), sin(x[2]), sin(x[3]));
        *out_cos = simd_make_double4(cos(x[0]), cos(x[1]), cos(x[2]), cos(x[3]));
        return;
    }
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

static inline __attribute__((__always_inline__)) simd_double4 bem_simd_exp_d4(simd_double4 x) {
    const double inv_ln2 = 0x1.71547652b82fep+0;
    const double ln2_hi  = 0x1.62e42fefa39efp-1;
    const double ln2_lo  = 0x1.abc9e3b39803fp-56;

    simd_double4 const xc = simd_clamp(x, -708.0, 708.0);
    simd_double4 const kd = rint(xc * inv_ln2);
    simd_long4 const ki = simd_long(kd);
    simd_double4 const r = fma(-kd, ln2_lo, fma(-kd, ln2_hi, xc));
    simd_double4 const r2 = r * r;
    simd_double4 const r4 = r2 * r2;

    simd_double4 const p01 = fma(r2, fma(r, 1.0 / 120.0,      1.0 / 24.0),
                                     fma(r, 1.0 / 6.0,        0.5));
    simd_double4 const p23 = fma(r2, fma(r, 1.0 / 362880.0,   1.0 / 40320.0),
                                     fma(r, 1.0 / 5040.0,     1.0 / 720.0));
    simd_double4 const p45 = fma(r2, 1.0 / 479001600.0,
                                     fma(r, 1.0 / 39916800.0, 1.0 / 3628800.0));
    simd_double4 const tail = fma(r4 * r4, p45, fma(r4, p23, p01));
    simd_double4 const er = fma(r2, tail, r + 1.0);

    simd_long4 const pow2_bits = (ki + 1023L) << 52;
    simd_double4 scale;
    memcpy(&scale, &pow2_bits, sizeof(scale));
    return simd_select((simd_double4)0.0, er * scale, x > -708.0);
}

typedef struct {
    const PSPDirectBEMElement3D *elements;
    intptr_t count;
    PSPDirectBEMComplex wavenumber;
    const PSPDirectBEMComplex *density;
    intptr_t nrhs;
    const simd_double3 *receivers;
    intptr_t nr;
    const double *w_inner;
    PSPDirectBEMComplex *p_scat_dir;
    PSPDirectBEMComplex *p_scat_refl;
} SplitEval3DContext;

static void split_eval_3d_worker(void *ctx_ptr, size_t idx) {
    const SplitEval3DContext *ctx = (const SplitEval3DContext *)ctx_ptr;
    const intptr_t r = (intptr_t)idx;
    const intptr_t count = ctx->count;
    const intptr_t nrhs = ctx->nrhs;
    const intptr_t nr = ctx->nr;
    const simd_double3 xm = ctx->receivers[r];
    const PSPDirectBEMComplex k = ctx->wavenumber;
    const bool has_damp = (k.im != 0.0);

    const simd_double4 u_lo = { TRI7_U[0], TRI7_U[1], TRI7_U[2], TRI7_U[3] };
    const simd_double4 u_hi = { TRI7_U[4], TRI7_U[5], TRI7_U[6], 1.0 / 3.0 };
    const simd_double4 v_lo = { TRI7_V[0], TRI7_V[1], TRI7_V[2], TRI7_V[3] };
    const simd_double4 v_hi = { TRI7_V[4], TRI7_V[5], TRI7_V[6], 1.0 / 3.0 };
    const simd_double4 w_lo = { TRI7_W[0] * PSP_INV_4PI, TRI7_W[1] * PSP_INV_4PI,
                                TRI7_W[2] * PSP_INV_4PI, TRI7_W[3] * PSP_INV_4PI };
    const simd_double4 w_hi = { TRI7_W[4] * PSP_INV_4PI, TRI7_W[5] * PSP_INV_4PI,
                                TRI7_W[6] * PSP_INV_4PI, 0.0 };

    for (intptr_t z = 0; z < nrhs; ++z) {
        ctx->p_scat_dir[z * nr + r]  = c_zero();
        ctx->p_scat_refl[z * nr + r] = c_zero();
    }

    for (intptr_t j = 0; j < count; ++j) {
        const PSPDirectBEMElement3D *el = &ctx->elements[j];
        if (el->area <= 0.0) continue;

        const simd_double3 v0 = el->v0;
        const simd_double3 e1 = el->v1 - v0;
        const simd_double3 e2 = el->v2 - v0;
        const simd_double3 ny = el->normal;
        const double area = el->area;
        const simd_double3 d0 = xm - v0;

        simd_double4 const dx0 = d0.x - fma(e1.x, u_lo, e2.x * v_lo);
        simd_double4 const dy0 = d0.y - fma(e1.y, u_lo, e2.y * v_lo);
        simd_double4 const dz0 = d0.z - fma(e1.z, u_lo, e2.z * v_lo);
        simd_double4 const r2_0 = fma(dx0, dx0, fma(dy0, dy0, dz0 * dz0));
        simd_long4   const val0 = (r2_0 > 1.0e-24);
        simd_double4 const r2s0 = simd_select((simd_double4)1.0, r2_0, val0);
        simd_double4 const r0   = sqrt(r2s0);
        simd_double4 const ir0  = 1.0 / r0;
        simd_double4 const ir2_0 = 1.0 / r2s0;
        simd_double4 const dny0 = fma(dx0, ny.x, fma(dy0, ny.y, dz0 * ny.z));
        simd_double4 const zre0 = k.re * r0;
        simd_double4 const zim0 = k.im * r0;
        simd_double4 sin0, cos0;
        bem_simd_sincos_d4(zre0, &sin0, &cos0);
        simd_double4 const dmp0 = has_damp ? bem_simd_exp_d4(-zim0) : (simd_double4)1.0;
        simd_double4 const amp0 = simd_select((simd_double4)0.0,
                                              (area * w_lo) * dmp0 * ir0 * (dny0 * ir2_0), val0);
        simd_double4 const omz0 = 1.0 + zim0;
        simd_double4 const kre0 = amp0 * fma(omz0, cos0, zre0 * sin0);
        simd_double4 const kim0 = amp0 * fma(omz0, sin0, -zre0 * cos0);

        simd_double4 const dx1 = d0.x - fma(e1.x, u_hi, e2.x * v_hi);
        simd_double4 const dy1 = d0.y - fma(e1.y, u_hi, e2.y * v_hi);
        simd_double4 const dz1 = d0.z - fma(e1.z, u_hi, e2.z * v_hi);
        simd_double4 const r2_1 = fma(dx1, dx1, fma(dy1, dy1, dz1 * dz1));
        simd_long4   const val1 = (r2_1 > 1.0e-24);
        simd_double4 const r2s1 = simd_select((simd_double4)1.0, r2_1, val1);
        simd_double4 const r1   = sqrt(r2s1);
        simd_double4 const ir1  = 1.0 / r1;
        simd_double4 const ir2_1 = 1.0 / r2s1;
        simd_double4 const dny1 = fma(dx1, ny.x, fma(dy1, ny.y, dz1 * ny.z));
        simd_double4 const zre1 = k.re * r1;
        simd_double4 const zim1 = k.im * r1;
        simd_double4 sin1, cos1;
        bem_simd_sincos_d4(zre1, &sin1, &cos1);
        simd_double4 const dmp1 = has_damp ? bem_simd_exp_d4(-zim1) : (simd_double4)1.0;
        simd_double4 const amp1 = simd_select((simd_double4)0.0,
                                              (area * w_hi) * dmp1 * ir1 * (dny1 * ir2_1), val1);
        simd_double4 const omz1 = 1.0 + zim1;
        simd_double4 const kre1 = amp1 * fma(omz1, cos1, zre1 * sin1);
        simd_double4 const kim1 = amp1 * fma(omz1, sin1, -zre1 * cos1);

        const PSPDirectBEMComplex K_rj = c_make(simd_reduce_add(kre0 + kre1),
                                                simd_reduce_add(kim0 + kim1));

        for (intptr_t z = 0; z < nrhs; ++z) {
            const double wi = ctx->w_inner[(z * nr + r) * count + j];
            const double wd = 1.0 - wi;
            const PSPDirectBEMComplex contrib = c_mul(K_rj, ctx->density[z * count + j]);
            const intptr_t out_idx = z * nr + r;
            if (wd != 0.0) {
                ctx->p_scat_dir[out_idx] = c_add(ctx->p_scat_dir[out_idx], c_scale(contrib, wd));
            }
            if (wi != 0.0) {
                ctx->p_scat_refl[out_idx] = c_add(ctx->p_scat_refl[out_idx], c_scale(contrib, wi));
            }
        }
    }
}

void psp_indirect_bem_3d_evaluate_split_3d(const PSPDirectBEMElement3D *elements,
                                           intptr_t count,
                                           PSPDirectBEMComplex wavenumber,
                                           const PSPDirectBEMComplex *density,
                                           intptr_t nrhs,
                                           const simd_double3 *receivers,
                                           intptr_t nr,
                                           const double *w_inner,
                                           PSPDirectBEMComplex *p_scat_dir,
                                           PSPDirectBEMComplex *p_scat_refl) {
    if (nr <= 0 || nrhs <= 0) return;
    if (count <= 0) {
        memset(p_scat_dir,  0, (size_t)(nr * nrhs) * sizeof(PSPDirectBEMComplex));
        memset(p_scat_refl, 0, (size_t)(nr * nrhs) * sizeof(PSPDirectBEMComplex));
        return;
    }

    SplitEval3DContext ctx = {
        elements, count, wavenumber, density, nrhs, receivers, nr, w_inner, p_scat_dir, p_scat_refl
    };
    if (nr >= 4 && nr * count >= 256) {
        dispatch_apply_f((size_t)nr, DISPATCH_APPLY_AUTO, &ctx, split_eval_3d_worker);
    } else {
        for (intptr_t r = 0; r < nr; ++r) split_eval_3d_worker(&ctx, (size_t)r);
    }
}

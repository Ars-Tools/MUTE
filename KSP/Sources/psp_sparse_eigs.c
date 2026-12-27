//
//  psp_sparse_eigs.c
//  MUTE — Sparse Cholesky + M-Orthonormal Block Lanczos Generalized Eigensolver
//
#include "psp_sparse_eigs.h"
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { PSP_EIGS_BLOCK = 8 };

static inline double eigs_uniform_half(uint64_t *state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (double)((*state * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}

/* Y = A * X for symmetric lower-triangle CSC A; X and Y are stored row-major with block width 8. */
static void sym_csc_mul_block(int32_t n,
                              const long * restrict col_starts,
                              const int * restrict row_indices,
                              const double * restrict values,
                              const double * restrict X,
                              double * restrict Y) {
    enum { b = PSP_EIGS_BLOCK };
    memset(Y, 0, (size_t)n * b * sizeof(double));
    const simd_double2 * restrict X2 = (const simd_double2 *)X;
    simd_double2 * restrict Y2 = (simd_double2 *)Y;
    for (int32_t c = 0; c < n; ++c) {
        long at = col_starts[c];
        const long end = col_starts[c + 1];
        if (at >= end) continue;
        const simd_double2 *xc = X2 + (size_t)c * 4;
        const simd_double2 xc0 = xc[0], xc1 = xc[1], xc2 = xc[2], xc3 = xc[3];
        simd_double2 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        if (row_indices[at] == c) {
            const double a = values[at++];
            s0 = a * xc0; s1 = a * xc1; s2 = a * xc2; s3 = a * xc3;
        }
        for (; at < end; ++at) {
            const int32_t r = row_indices[at];
            const double a = values[at];
            const simd_double2 *xr = X2 + (size_t)r * 4;
            simd_double2 *yr = Y2 + (size_t)r * 4;
            if (r != c) {
                yr[0] += a * xc0; yr[1] += a * xc1; yr[2] += a * xc2; yr[3] += a * xc3;
                s0 += a * xr[0];  s1 += a * xr[1];  s2 += a * xr[2];  s3 += a * xr[3];
            } else {
                s0 += a * xc0;    s1 += a * xc1;    s2 += a * xc2;    s3 += a * xc3;
            }
        }
        simd_double2 *yc = Y2 + (size_t)c * 4;
        yc[0] += s0; yc[1] += s1; yc[2] += s2; yc[3] += s3;
    }
}

static int32_t ortho_block(int32_t n, int32_t width, double *R, double *MR, double *T,
                           const double *G, double floor2, double *smallest2) {
    enum { b = PSP_EIGS_BLOCK };
    double U[b * b], P[b * b], eig[b], work[34 * b], inv_diag[b];
    double least = INFINITY;
    for (int32_t j = 0; j < width; ++j) {
        const double gjj = G[j * b + j];
        if (!(gjj > floor2)) return -2;
        least = fmin(least, gjj);
        inv_diag[j] = 1.0 / sqrt(gjj);
    }
    for (int32_t c = 0; c < width; ++c) {
        for (int32_t r = 0; r < width; ++r) {
            U[c * b + r] = G[c * b + r] * (inv_diag[c] * inv_diag[r]);
        }
    }
    __LAPACK_int order = width, lda = b, lwork = 34 * b, info = 0;
    dsyev_("V", "U", &order, U, &lda, eig, work, &lwork, &info);
    if (info != 0) return -1;
    if (!(eig[0] > 1.0e-8)) return -2;

    for (int32_t i = 0; i < width; ++i) {
        const double inv_eig = 1.0 / sqrt(eig[i]);
        for (int32_t a = 0; a < width; ++a) {
            P[i * b + a] = U[i * b + a] * (inv_diag[a] * inv_eig);
        }
    }
    *smallest2 = eig[0] * least;
    for (int pass = 0; pass < 2; ++pass) {
        double *block = pass ? MR : R;
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, width, n, width, 1.0, P, b, block, b, 0.0, T, b);
        memcpy(block, T, (size_t)n * b * sizeof(double));
    }
    return width;
}

static int32_t ortho_pivoted(int32_t n, int32_t width, double *R, double *MR,
                             double floor2, double *dropped2) {
    enum { b = PSP_EIGS_BLOCK };
    int32_t kept = 0;
    while (kept < width) {
        int32_t pick = -1;
        double best = floor2;
        for (int32_t j = kept; j < width; ++j) {
            const double norm2 = cblas_ddot(n, R + j, b, MR + j, b);
            if (norm2 > best) {
                best = norm2;
                pick = j;
            }
        }
        if (pick < 0) break;
        if (pick != kept) {
            cblas_dswap(n, R + pick, b, R + kept, b);
            cblas_dswap(n, MR + pick, b, MR + kept, b);
        }
        const double inv_n = 1.0 / sqrt(best);
        cblas_dscal(n, inv_n, R + kept, b);
        cblas_dscal(n, inv_n, MR + kept, b);
        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t j = kept + 1; j < width; ++j) {
                const double along = cblas_ddot(n, MR + kept, b, R + j, b);
                cblas_daxpy(n, -along, R + kept, b, R + j, b);
                cblas_daxpy(n, -along, MR + kept, b, MR + j, b);
            }
        }
        kept++;
    }
    for (int32_t j = kept; j < width; ++j) {
        *dropped2 += fmax(cblas_ddot(n, R + j, b, MR + j, b), 0.0);
    }
    return kept;
}

int32_t psp_sparse_eigs_lowest(int32_t n,
                               const long *column_starts,
                               const int *row_indices,
                               const double *stiffness,
                               const double *mass,
                               int32_t max_count,
                               double lambda_max,
                               double shift,
                               double ritz_tol,
                               double certificate_tol,
                               double *out_lambda,
                               double *out_modes,
                               double * _Nullable out_residuals,
                               PSPSparseEigsStatus * _Nullable out_status) {
    if (n < 1 || max_count < 1 || !column_starts || !row_indices || !stiffness || !mass ||
        !out_lambda || !out_modes || !isfinite(shift) || shift < 0.0) {
        if (out_status) *out_status = PSP_EIGS_INVALID_ARGUMENT;
        return 0;
    }

    const double tol_ritz = (isfinite(ritz_tol) && ritz_tol > 0.0) ? ritz_tol : 1.0e-9;
    const double tol_cert = (isfinite(certificate_tol) && certificate_tol > 0.0) ? certificate_tol : 1.0e-6;
    const int32_t want = (max_count < n) ? max_count : n;
    const long nnz = column_starts[n];
    if (nnz < 1) {
        if (out_status) *out_status = PSP_EIGS_INVALID_ARGUMENT;
        return 0;
    }

    double *k_shifted = NULL;
    const double *k_factor_vals = stiffness;
    if (shift > 0.0) {
        k_shifted = (double *)malloc((size_t)nnz * sizeof(double));
        if (!k_shifted) {
            if (out_status) *out_status = PSP_EIGS_FACTORIZATION_FAILED;
            return 0;
        }
        for (long i = 0; i < nnz; ++i) {
            k_shifted[i] = fma(shift, mass[i], stiffness[i]);
        }
        k_factor_vals = k_shifted;
    }

    const bool bounded = isfinite(lambda_max) && (lambda_max + shift) > 0.0;
    const double lam_cut_shifted = bounded ? (lambda_max + shift) : INFINITY;
    const double theta_cut = bounded ? (1.0 / (1.20 * lam_cut_shifted)) : 0.0;

    enum { b = PSP_EIGS_BLOCK };
    const int32_t block_init = (n < b) ? n : b;
    int32_t ret_count = want;

    const enum BLAS_THREADING prev_blas_threading = BLASGetThreading();
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);

    SparseMatrixStructure pattern = {
        .rowCount = n,
        .columnCount = n,
        .columnStarts = (long *)column_starts,
        .rowIndices = (int *)row_indices,
        .attributes = { .kind = SparseSymmetric, .triangle = SparseLowerTriangle },
        .blockSize = 1
    };
    SparseMatrix_Double K_sp = { .structure = pattern, .data = (double *)k_factor_vals };
    SparseOpaqueFactorization_Double K_chol = SparseFactor(SparseFactorizationCholesky, K_sp);
    if (K_chol.status != SparseStatusOK) {
        SparseCleanup(K_chol);
        free(k_shifted);
        BLASSetThreading(prev_blas_threading);
        if (out_status) *out_status = PSP_EIGS_FACTORIZATION_FAILED;
        return 0;
    }

    int32_t cap = (n - b < 3 * want) ? n : (3 * want + b);
    if (cap < block_init) cap = n;
    const int32_t rhs = (want > b) ? want : b;

    double *V = (double *)malloc((size_t)n * (size_t)cap * sizeof(double));
    double *H = (double *)calloc((size_t)cap * (size_t)cap, sizeof(double));
    double *R = NULL;
    if (posix_memalign((void **)&R, 64, (size_t)n * b * 3 * sizeof(double)) != 0) R = NULL;
    if (R) memset(R, 0, (size_t)n * b * 3 * sizeof(double));
    double *C = (double *)malloc((size_t)cap * b * sizeof(double));
    double *B = (double *)malloc((size_t)n * (size_t)rhs * 2 * sizeof(double));
    void *solve_work = malloc(K_chol.solveWorkspaceRequiredStatic +
                              (size_t)rhs * K_chol.solveWorkspaceRequiredPerRHS);
    double *ritz = NULL;
    double *theta = NULL;
    int32_t ritz_order = 0;
    bool converged = false;
    bool ok = (V && H && R && C && B && solve_work);

    double *MR = R ? R + (size_t)n * b : NULL;
    double *T  = R ? R + (size_t)n * b * 2 : NULL;
    double *W  = B ? B + (size_t)n * (size_t)rhs : NULL;
    double G[b * b];

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    int32_t m = 0;
    int32_t last = 0;
    int32_t width = block_init;
    int32_t min_basis = bounded ? ((2 * block_init < want) ? (2 * block_init) : want) : want;
    int32_t next_test = bounded
        ? ((4 * block_init < n) ? (4 * block_init) : n)
        : ((want + (3 * want) / 4 < n) ? (want + (3 * want) / 4) : n);
    if (next_test < min_basis) next_test = min_basis;
    int32_t tested_at = 0;
    int32_t restarts = 0;
    double tested_residual = 0.0;
    double dropped2 = 0.0;

    if (ok) {
        for (int32_t r = 0; r < n; ++r) {
            for (int32_t j = 0; j < width; ++j) {
                R[(size_t)r * b + j] = eigs_uniform_half(&rng);
            }
        }
    }

    while (ok) {
        sym_csc_mul_block(n, column_starts, row_indices, mass, R, MR);
        for (int pass = 0; pass < 2 && m > 0; ++pass) {
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, width, m, n, 1.0, MR, b, V, n, 0.0, C, b);
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, width, n, m, -1.0, C, b, V, n, 1.0, R, b);
            if (last > 0) {
                for (int32_t j = 0; j < width; ++j) {
                    double *hj = H + (size_t)(m - last + j) * (size_t)cap;
                    vDSP_vaddD(hj, 1, C + j, b, hj, 1, (vDSP_Length)m);
                }
            }
            if (pass == 0) sym_csc_mul_block(n, column_starts, row_indices, mass, R, MR);
        }

        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, width, width, n, 1.0, R, b, MR, b, 0.0, G, b);
        double scale2 = 0.0;
        for (int32_t c = 0; c < width; ++c) {
            for (int32_t r = 0; r < c; ++r) {
                G[c * b + r] = G[r * b + c] = 0.5 * (G[c * b + r] + G[r * b + c]);
            }
            double image2 = G[c * b + c];
            if (last > 0) {
                double h2 = 0.0;
                const double *h = H + (size_t)(m - last + c) * (size_t)cap;
                vDSP_dotprD(h, 1, h, 1, &h2, (vDSP_Length)m);
                image2 += h2;
            }
            scale2 = fmax(scale2, image2);
        }
        const double floor2 = 4096.0 * DBL_EPSILON * DBL_EPSILON * scale2;
        bool exhausted = true;
        for (int32_t j = 0; j < width; ++j) {
            exhausted = exhausted && !(G[j * b + j] > floor2);
        }

        if (last > 0 && m >= min_basis && (m >= next_test || m == cap || exhausted)) {
            free(ritz); free(theta);
            const __LAPACK_int order = m;
            __LAPACK_int lwork = 1 + 6 * order + 2 * order * order;
            __LAPACK_int liwork = 3 + 5 * order;
            __LAPACK_int info = 0;
            ritz = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
            theta = (double *)malloc((size_t)m * sizeof(double));
            double *work = (double *)malloc((size_t)lwork * sizeof(double));
            __LAPACK_int *iwork = (__LAPACK_int *)malloc((size_t)liwork * sizeof(__LAPACK_int));
            if (!ritz || !theta || !work || !iwork) {
                free(work); free(iwork);
                ok = false;
                break;
            }
            for (int32_t c = 0; c < m; ++c) {
                memcpy(ritz + (size_t)c * (size_t)m, H + (size_t)c * (size_t)cap, (size_t)(c + 1) * sizeof(double));
            }
            dsyevd_("V", "U", &order, ritz, &order, theta, work, &lwork, iwork, &liwork, &info);
            free(work); free(iwork);
            if (info != 0) {
                ok = false;
                break;
            }
            ritz_order = m;
            int32_t target = want;
            bool band_spanned = true;
            if (bounded) {
                int32_t in_band = 0;
                while (in_band < m && in_band < want && theta[m - 1 - in_band] >= theta_cut) {
                    ++in_band;
                }
                if (in_band < 1) in_band = 1;
                const int32_t guard = 2 * block_init;
                const int32_t with_guard = in_band + guard;
                target = (with_guard < want) ? with_guard : want;
                if (target > m) target = m;
                band_spanned = (target == want) || (m == n) || exhausted ||
                               (m >= with_guard && theta[m - target] < theta_cut);
            }
            if (!band_spanned) {
                next_test = m + 4 * block_init;
            } else {
                double residual = 0.0;
                for (int32_t i = m - target; i < m; ++i) {
                    const double *y = ritz + (size_t)i * (size_t)m + (size_t)(m - last);
                    double rho2 = 0.0;
                    for (int32_t c = 0; c < width; ++c) {
                        rho2 += y[c] * cblas_ddot(width, G + c * b, 1, y, 1);
                    }
                    residual = fmax(residual, (sqrt(fmax(rho2, 0.0)) + sqrt(dropped2)) / fmax(fabs(theta[i]), DBL_MIN));
                }
                if (residual <= tol_ritz || m == n) {
                    converged = true;
                    ret_count = target;
                    break;
                }
                double rate = 0.3;
                if (tested_at > 0 && m > tested_at && residual < tested_residual) {
                    rate = pow(residual / tested_residual, (double)block_init / (double)(m - tested_at));
                    rate = fmin(0.7, fmax(0.05, rate));
                }
                const double blocks = ceil(log(tol_ritz / residual) / log(rate));
                next_test = m + block_init * (int32_t)fmin(fmax(blocks, 1.0), 64.0);
                tested_at = m;
                tested_residual = residual;
            }
        }

        if (m == n || (exhausted && m >= min_basis)) break;

        if (m + b > cap && cap < n) {
            const int32_t grown = (n - cap < want + b) ? n : (cap + want + b);
            double *V2 = (double *)realloc(V, (size_t)n * (size_t)grown * sizeof(double));
            double *H2 = (double *)calloc((size_t)grown * (size_t)grown, sizeof(double));
            double *C2 = (double *)realloc(C, (size_t)grown * b * sizeof(double));
            if (V2) V = V2;
            if (C2) C = C2;
            if (!V2 || !H2 || !C2) {
                free(H2);
                ok = false;
                break;
            }
            for (int32_t c = 0; c < m; ++c) {
                memcpy(H2 + (size_t)c * (size_t)grown, H + (size_t)c * (size_t)cap, (size_t)m * sizeof(double));
            }
            free(H);
            H = H2;
            cap = grown;
        }

        if (exhausted) {
            if (++restarts > 8) {
                ok = false;
                break;
            }
            width = (n - m < b) ? (n - m) : b;
            memset(R, 0, (size_t)n * b * sizeof(double));
            for (int32_t r = 0; r < n; ++r) {
                for (int32_t j = 0; j < width; ++j) {
                    R[(size_t)r * b + j] = eigs_uniform_half(&rng);
                }
            }
            last = 0;
            continue;
        }

        double smallest2 = 0.0, unused = 0.0;
        int32_t kept = ortho_block(n, width, R, MR, T, G, floor2, &smallest2);
        if (kept == -2) {
            kept = ortho_pivoted(n, width, R, MR, floor2, (last > 0) ? &dropped2 : &unused);
            smallest2 = 0.0;
        }
        if (kept > n - m) kept = n - m;
        if (kept > 0) {
            sym_csc_mul_block(n, column_starts, row_indices, mass, R, MR);
            if (m > 0 && smallest2 < 1.0e-6 * scale2) {
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, kept, m, n, 1.0, MR, b, V, n, 0.0, C, b);
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, kept, n, m, -1.0, C, b, V, n, 1.0, R, b);
                sym_csc_mul_block(n, column_starts, row_indices, mass, R, MR);
            }
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, kept, kept, n, 1.0, R, b, MR, b, 0.0, G, b);
            for (int32_t c = 0; c < kept; ++c) {
                for (int32_t r = 0; r < c; ++r) {
                    G[c * b + r] = G[r * b + c] = 0.5 * (G[c * b + r] + G[r * b + c]);
                }
            }
            if (ortho_block(n, kept, R, MR, T, G, 0.0, &unused) != kept) kept = 0;
        }
        if (kept <= 0) {
            ok = false;
            break;
        }

        if (kept == b) {
            vDSP_mtransD(R, 1, V + (size_t)m * (size_t)n, 1, (vDSP_Length)b, (vDSP_Length)n);
            vDSP_mtransD(MR, 1, B, 1, (vDSP_Length)b, (vDSP_Length)n);
        } else {
            for (int32_t j = 0; j < kept; ++j) {
                cblas_dcopy(n, R + j, b, V + (size_t)(m + j) * (size_t)n, 1);
                cblas_dcopy(n, MR + j, b, B + (size_t)j * (size_t)n, 1);
            }
        }
        DenseMatrix_Double B_dm = { .rowCount = n, .columnCount = kept, .columnStride = n, .data = B };
        DenseMatrix_Double W_dm = { .rowCount = n, .columnCount = kept, .columnStride = n, .data = W };
        SparseSolve(K_chol, B_dm, W_dm, solve_work);
        if (kept == b) {
            vDSP_mtransD(W, 1, R, 1, (vDSP_Length)n, (vDSP_Length)b);
        } else {
            memset(R, 0, (size_t)n * b * sizeof(double));
            for (int32_t j = 0; j < kept; ++j) {
                cblas_dcopy(n, W + (size_t)j * (size_t)n, 1, R + j, b);
            }
        }
        m += kept;
        last = kept;
        width = kept;
        restarts = 0;
    }

    PSPSparseEigsStatus status = PSP_EIGS_NOT_CONVERGED;
    int32_t final_count = 0;

    if (ok && converged && ritz && theta) {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, ret_count, ritz_order, 1.0, V, n,
                    ritz + (size_t)(ritz_order - ret_count) * (size_t)ritz_order, ritz_order, 0.0, out_modes, n);
        for (int32_t i = 0; i < ret_count / 2; ++i) {
            cblas_dswap(n, out_modes + (size_t)i * (size_t)n, 1,
                        out_modes + (size_t)(ret_count - 1 - i) * (size_t)n, 1);
        }
        for (int32_t i = 0; i < ret_count; ++i) {
            double *phi = out_modes + (size_t)i * (size_t)n;
            vDSP_Length imax = 0;
            double amax = 0.0;
            vDSP_maxmgviD(phi, 1, &amax, &imax, (vDSP_Length)n);
            if (phi[imax] < 0.0) cblas_dscal(n, -1.0, phi, 1);
        }

        /* Exact Rayleigh quotient on original (K, M), M-normalization, and dual L2 + (K + shift*M)^-1 energy-norm
         * residual certificate:
         *   1) rel_res    = ||r_i||_2 / (||K x_i||_2 + (|lambda_i| + shift) * ||M x_i||_2) <= tol_cert
         *   2) energy_res = sqrt(max(r_i^T (K + shift*M)^-1 r_i, 0) / max(|lambda_i| + shift, DBL_MIN)) <= tol_cert
         *   3) lambda_i + shift > 0 (lambda_i > 0 when shift == 0). */
        bool all_certified = true;
        int32_t in_band_count = 0;

        for (int32_t first = 0; first < ret_count; first += b) {
            const int32_t cols = (ret_count - first < b) ? (ret_count - first) : b;
            memset(R, 0, (size_t)n * b * sizeof(double));
            if (cols == b) {
                vDSP_mtransD(out_modes + (size_t)first * (size_t)n, 1, R, 1, (vDSP_Length)n, (vDSP_Length)b);
            } else {
                for (int32_t j = 0; j < cols; ++j) {
                    cblas_dcopy(n, out_modes + (size_t)(first + j) * (size_t)n, 1, R + j, b);
                }
            }
            sym_csc_mul_block(n, column_starts, row_indices, mass, R, MR);
            sym_csc_mul_block(n, column_starts, row_indices, stiffness, R, T);

            for (int32_t j = 0; j < cols; ++j) {
                const int32_t idx = first + j;
                const double mjj = cblas_ddot(n, R + j, b, MR + j, b);
                const double kjj = cblas_ddot(n, R + j, b, T + j, b);
                double lam = 0.0;
                if (mjj > 0.0) {
                    const double inv_norm = 1.0 / sqrt(mjj);
                    cblas_dscal(n, inv_norm, out_modes + (size_t)idx * (size_t)n, 1);
                    cblas_dscal(n, inv_norm, MR + j, b);
                    cblas_dscal(n, inv_norm, T + j, b);
                    lam = kjj / mjj;
                } else {
                    lam = (1.0 / theta[ritz_order - 1 - idx]) - shift;
                }
                out_lambda[idx] = lam;

                double *r_col = B + (size_t)j * (size_t)n;
                double res2 = 0.0, kx2 = 0.0, mx2 = 0.0;
                for (int32_t r = 0; r < n; ++r) {
                    const double kv = T[(size_t)r * b + j];
                    const double mv = MR[(size_t)r * b + j];
                    const double diff = kv - lam * mv;
                    r_col[r] = diff;
                    res2 = fma(diff, diff, res2);
                    kx2 = fma(kv, kv, kx2);
                    mx2 = fma(mv, mv, mx2);
                }
                const double denom = fmax(sqrt(kx2) + (fabs(lam) + shift) * sqrt(mx2), DBL_MIN);
                G[j] = sqrt(res2) / denom;
            }

            DenseMatrix_Double B_cert = { .rowCount = n, .columnCount = cols, .columnStride = n, .data = B };
            DenseMatrix_Double W_cert = { .rowCount = n, .columnCount = cols, .columnStride = n, .data = W };
            SparseSolve(K_chol, B_cert, W_cert, solve_work);

            for (int32_t j = 0; j < cols; ++j) {
                const int32_t idx = first + j;
                const double lam = out_lambda[idx];
                const double rel_res = G[j];
                const double rw = cblas_ddot(n, B + (size_t)j * (size_t)n, 1, W + (size_t)j * (size_t)n, 1);
                const double energy_res = isfinite(rw)
                    ? sqrt(fmax(rw, 0.0) / fmax(fabs(lam) + shift, DBL_MIN))
                    : INFINITY;
                const double cert_res = fmax(rel_res, energy_res);
                if (out_residuals) out_residuals[idx] = cert_res;

                if (!bounded || lam <= lambda_max) {
                    in_band_count = idx + 1;
                    const bool pos_ok = (shift == 0.0) ? (lam > 0.0) : (lam + shift > 0.0);
                    if (!(pos_ok && isfinite(rel_res) && rel_res <= tol_cert && energy_res <= tol_cert)) {
                        all_certified = false;
                    }
                }
            }
        }

        if (all_certified) {
            status = PSP_EIGS_OK;
            final_count = bounded ? in_band_count : ret_count;
        } else {
            status = PSP_EIGS_VERIFICATION_FAILED;
            final_count = 0;
        }
    }

    SparseCleanup(K_chol);
    free(k_shifted);
    BLASSetThreading(prev_blas_threading);
    free(V); free(H); free(R); free(C); free(B); free(solve_work); free(ritz); free(theta);
    if (out_status) *out_status = status;
    return final_count;
}

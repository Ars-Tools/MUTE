//
//  psp_sparse_eigs.h
//  MUTE — Sparse Cholesky + M-Orthonormal Block Lanczos Generalized Eigensolver
//         Solves K x = lambda M x for real symmetric lower-triangle CSC (K, M) with optional shift sigma >= 0
//         and independent L2 relative residual certification.
//
#ifndef MUTE_PSP_SPARSE_EIGS_H
#define MUTE_PSP_SPARSE_EIGS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PSP_EIGS_OK                   = 0, ///< Converged and passed independent residual certificate
    PSP_EIGS_INVALID_ARGUMENT     = 1, ///< Null pointers, non-positive dimension/count, or invalid tolerances
    PSP_EIGS_FACTORIZATION_FAILED = 2, ///< (K + shift * M) is not symmetric positive definite
    PSP_EIGS_NOT_CONVERGED        = 3, ///< Block Lanczos did not reach Ritz tolerance
    PSP_EIGS_VERIFICATION_FAILED  = 4  ///< Independent certificate residual exceeded certificate_tol
} PSPSparseEigsStatus;

/// Solve the lowest `<= max_count` generalized eigenpairs of `K x = lambda M x`
/// (or all eigenpairs with `lambda <= lambda_max`, capped at `max_count`) for real symmetric
/// lower-triangle compressed-column (CSC) matrices `K` and `M` sharing `(column_starts, row_indices)`.
///
/// - When `shift > 0`, factors `K_sigma = K + shift * M` (supporting positive semi-definite `K`),
///   computes M-orthonormal eigenvectors, and shifts eigenvalues back (`lambda = lambda_shifted - shift`).
/// - Every returned eigenpair `(lambda[i], modes[:, i])` is independently certified with:
///     `r_i = ||K x_i - lambda_i M x_i||_2 / (||K x_i||_2 + |lambda_i| * ||M x_i||_2) <= certificate_tol`
///   and written into `out_residuals[i]` (if non-null).
/// - Returns the number of converged & certified eigenpairs (0 on failure).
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
                               PSPSparseEigsStatus * _Nullable out_status);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_SPARSE_EIGS_H */

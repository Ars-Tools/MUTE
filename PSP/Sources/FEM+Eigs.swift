//
//  FEM+Eigs.swift
//  MUTE — Public Sparse Block Lanczos Generalized Eigensolver (`K x = λ M x`)
//         Accelerate Sparse Cholesky + M-Orthonormal Full Reorthogonalization + Independent L2 Certificate.
//
import Accelerate
import Acoustica
import Foundation

extension FEM {
    /// Diagnostic status returned by `FEM.lowestEigenpairs`.
    public enum EigenStatus: Int32, Sendable, Equatable, Swift.Error {
        case ok = 0
        case invalidArgument = 1
        case factorizationFailed = 2
        case notConverged = 3
        case verificationFailed = 4
    }

    /// Certified generalized eigenpairs `(λ_m, φ_m)` satisfying `K φ_m = λ_m M φ_m`
    /// with M-orthonormality `φ_i^T M φ_j = δ_ij` and independent relative residual certificates.
    public struct EigenResult: Sendable {
        /// Matrix dimension `n`.
        public let dimension: Int
        /// Number of converged & certified eigenpairs returned.
        public let count: Int
        /// Eigenvalues `λ_0 <= λ_1 <= ...` [e.g. rad²/s²].
        public let eigenvalues: Array<Float64>
        /// M-orthonormal eigenvectors stored column-major (`dimension × count`).
        public let eigenvectors: Array<Float64>
        /// Independent relative L2 residual `||K φ_m - λ_m M φ_m||_2 / (||K φ_m||_2 + |λ_m| ||M φ_m||_2)` per mode.
        public let residuals: Array<Float64>
        /// Maximum relative L2 residual across all returned eigenpairs.
        public let maxResidual: Float64
        /// Diagnostic solver status.
        public let status: EigenStatus

        /// Access eigenvector `modeIndex` (`0 ..< count`) as an `ArraySlice<Float64>` of length `dimension`.
        @inlinable
        public func eigenvector(_ modeIndex: Int) -> ArraySlice<Float64> {
            let start = modeIndex * dimension
            return eigenvectors[start..<(start + dimension)]
        }

        /// Natural frequencies `f_m = sqrt(max(0, λ_m)) / (2π)` [Hz] for structural/acoustic eigenproblems.
        public var frequenciesHz: Array<Float64> {
            eigenvalues.map { $0 > 0 ? ($0.squareRoot() / (2.0 * .pi)) : 0.0 }
        }
    }

    /// Solve the lowest `<= maxCount` generalized eigenpairs (or all eigenpairs with `λ <= lambdaMax`)
    /// of `K x = λ M x` for symmetric lower-triangle CSC sparse matrices `(K, M)` sharing one sparsity pattern.
    ///
    /// - Parameters:
    ///   - dimension: Matrix order `n`.
    ///   - columnStarts: CSC column pointers of length `n + 1`.
    ///   - rowIndices: Lower-triangle row indices of length `columnStarts[n]` (`row >= col`).
    ///   - stiffness: Lower-triangle values of symmetric matrix `K`.
    ///   - mass: Lower-triangle values of symmetric positive definite matrix `M`.
    ///   - maxCount: Maximum number of lowest eigenpairs to return.
    ///   - lambdaMax: Optional upper eigenvalue bound `(2π f_max)²` (`Float64.infinity` for all `maxCount`).
    ///   - shift: Optional non-negative shift `σ >= 0` (`K + σ M` factored; supports semi-definite `K`).
    ///   - ritzTolerance: Internal Block Lanczos Ritz convergence tolerance (default `1e-9`).
    ///   - certificateTolerance: Independent relative L2 residual certificate threshold (default `1e-6`).
    public static func lowestEigenpairs(
        dimension n: Int,
        columnStarts: Array<Int>,
        rowIndices: Array<Int32>,
        stiffness: Array<Float64>,
        mass: Array<Float64>,
        maxCount: Int,
        lambdaMax: Float64 = .infinity,
        shift: Float64 = 0.0,
        ritzTolerance: Float64 = 1e-9,
        certificateTolerance: Float64 = 1e-6
    ) -> EigenResult {
        guard n > 0, maxCount > 0,
              columnStarts.count == n + 1,
              let nnz = columnStarts.last, nnz > 0,
              rowIndices.count == nnz,
              stiffness.count == nnz,
              mass.count == nnz else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .invalidArgument)
        }

        let want = min(maxCount, n)
        var lambdas = Array<Float64>(repeating: 0.0, count: want)
        var modes = Array<Float64>(repeating: 0.0, count: n * want)
        var residuals = Array<Float64>(repeating: 0.0, count: want)
        var rawStatus = PSP_EIGS_INVALID_ARGUMENT

        let solved: Int32 = columnStarts.withUnsafeBufferPointer { csBuf in
            rowIndices.withUnsafeBufferPointer { riBuf in
                stiffness.withUnsafeBufferPointer { kBuf in
                    mass.withUnsafeBufferPointer { mBuf in
                        lambdas.withUnsafeMutableBufferPointer { lBuf in
                            modes.withUnsafeMutableBufferPointer { vBuf in
                                residuals.withUnsafeMutableBufferPointer { rBuf in
                                    psp_sparse_eigs_lowest(
                                        Int32(n),
                                        csBuf.baseAddress.unsafelyUnwrapped,
                                        riBuf.baseAddress.unsafelyUnwrapped,
                                        kBuf.baseAddress.unsafelyUnwrapped,
                                        mBuf.baseAddress.unsafelyUnwrapped,
                                        Int32(want),
                                        lambdaMax,
                                        shift,
                                        ritzTolerance,
                                        certificateTolerance,
                                        lBuf.baseAddress.unsafelyUnwrapped,
                                        vBuf.baseAddress.unsafelyUnwrapped,
                                        rBuf.baseAddress.unsafelyUnwrapped,
                                        &rawStatus
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        let count = max(0, Int(solved))
        let status = EigenStatus(rawValue: Int32(rawStatus.rawValue)) ?? .verificationFailed
        guard count > 0, status == .ok else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: status)
        }

        let trimmedLambdas = Array(lambdas.prefix(count))
        let trimmedModes = Array(modes.prefix(n * count))
        let trimmedRes = Array(residuals.prefix(count))
        let maxRes = trimmedRes.max() ?? 0.0
        return EigenResult(dimension: n,
                           count: count,
                           eigenvalues: trimmedLambdas,
                           eigenvectors: trimmedModes,
                           residuals: trimmedRes,
                           maxResidual: maxRes,
                           status: status)
    }
}

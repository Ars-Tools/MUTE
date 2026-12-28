//
//  FEM+Eigs.swift
//  MUTE — Public Sparse Generalized Eigensolver (`K x = λ M x`) Backed by `MUSE.LinAlg.eigs`
//         + KSP General-Plate Hook Registration (`FEM.installKSPHooks()` / `psp_mute_linalg_eigs_lowest`).
//
import Accelerate
import Acoustica
import Dense
import Foundation
import LinAlg
import Sparse

/// C-callable entrypoint bridging `MUTE.KSP`'s `psp_general_plate_solve_eigs` / `psp_general_plate_create` to `MUSE.LinAlg.eigs`.
/// Returns solved mode count `>= 0` on `PSP_EIGS_OK`, or negative `-PSPSparseEigsStatus` on failure.
@_cdecl("psp_mute_linalg_eigs_lowest")
public func _pspMuteLinAlgEigsLowest(
    _ n: Int32,
    _ csPtr: UnsafePointer<Int>,
    _ riPtr: UnsafePointer<Int32>,
    _ kPtr: UnsafePointer<Double>,
    _ mPtr: UnsafePointer<Double>,
    _ maxCount: Int32,
    _ maxEigenvalue: Double,
    _ shift: Double,
    _ ritzTol: Double,
    _ certTol: Double,
    _ lamOut: UnsafeMutablePointer<Double>,
    _ vecOut: UnsafeMutablePointer<Double>,
    _ resOut: UnsafeMutablePointer<Double>?
) -> Int32 {
    let dim = Int(n)
    let want = Int(maxCount)
    guard dim > 0, want > 0 else {
        return -Int32(PSP_EIGS_INVALID_ARGUMENT.rawValue)
    }
    let nnz = csPtr[dim]
    guard csPtr[0] == 0, nnz > 0 else {
        return -Int32(PSP_EIGS_INVALID_ARGUMENT.rawValue)
    }

    let csArr = Array(UnsafeBufferPointer(start: csPtr, count: dim + 1))
    let riArr = Array(UnsafeBufferPointer(start: riPtr, count: nnz))
    let kArr  = Array(UnsafeBufferPointer(start: kPtr, count: nnz))
    let mArr  = Array(UnsafeBufferPointer(start: mPtr, count: nnz))

    let res = FEM.lowestEigenpairs(
        dimension: dim,
        columnStarts: csArr,
        rowIndices: riArr,
        stiffness: kArr,
        mass: mArr,
        maxCount: want,
        lambdaMax: maxEigenvalue,
        shift: shift,
        ritzTolerance: ritzTol,
        certificateTolerance: certTol
    )

    guard res.status == .ok else {
        return -res.status.rawValue
    }
    let solved = res.count
    if solved > 0 {
        res.eigenvalues.withUnsafeBufferPointer { src in
            lamOut.update(from: src.baseAddress!, count: solved)
        }
        res.eigenvectors.withUnsafeBufferPointer { src in
            vecOut.update(from: src.baseAddress!, count: dim * solved)
        }
        if let resOut {
            res.residuals.withUnsafeBufferPointer { src in
                resOut.update(from: src.baseAddress!, count: solved)
            }
        }
    }
    return Int32(solved)
}

extension FEM {
    /// Register `MUTE.PSP`'s `MUSE.LinAlg.eigs` callback into `MUTE.KSP` (`psp_general_plate_register_eigs_hook`)
    /// so static builds with `-dead_strip` retain and bind the eigensolver deterministically.
    public static func installKSPHooks() {
        psp_general_plate_register_eigs_hook(_pspMuteLinAlgEigsLowest)
    }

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
    /// of `K x = λ M x` for symmetric lower-triangle CSC sparse matrices `(K, M)` sharing one sparsity pattern,
    /// backed by `MUSE.LinAlg.eigs` plus independent L2 + `(K + shift * M)^-1` energy-norm residual certification.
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
              shift.isFinite, shift >= 0.0,
              ritzTolerance.isFinite, ritzTolerance > 0.0,
              certificateTolerance.isFinite, certificateTolerance > 0.0,
              (lambdaMax.isNaN == false),
              columnStarts.count == n + 1,
              columnStarts[0] == 0,
              let nnz = columnStarts.last, nnz > 0,
              rowIndices.count == nnz,
              stiffness.count == nnz,
              mass.count == nnz,
              stiffness.allSatisfy(\.isFinite),
              mass.allSatisfy(\.isFinite) else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .invalidArgument)
        }

        for col in 0..<n {
            let s = columnStarts[col]
            let e = columnStarts[col + 1]
            guard s <= e, e <= nnz else {
                return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                                   residuals: [], maxResidual: .infinity, status: .invalidArgument)
            }
            for idx in s..<e {
                let r = Int(rowIndices[idx])
                guard r >= col && r < n else {
                    return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                                       residuals: [], maxResidual: .infinity, status: .invalidArgument)
                }
            }
        }

        let want = min(maxCount, n)
        let kShifted: Array<Float64> = (shift == 0.0)
            ? stiffness
            : zip(stiffness, mass).map { $0 + shift * $1 }
        let maxEigShifted: Double? = lambdaMax.isFinite ? (lambdaMax + shift) : nil

        // Exact symmetric Jacobi congruence equilibration `x = D y`:
        // `K_eq = D (K + shift*M) D` (unit diagonal), `M_eq = beta * D M D` (`max diag(M_eq) == 1`).
        // Eliminates O(h^-4) multi-unit scaling across C1 Hermite translational/slope/twist DOFs
        // so sub-femtogram rotational/twist masses (`~1e-15`) never trip solver pivot/floor thresholds,
        // while final Rayleigh quotients & residuals are still certified on the exact unscaled `(K, M)`.
        var diagKS = Array<Float64>(repeating: 0.0, count: n)
        var diagM = Array<Float64>(repeating: 0.0, count: n)
        for col in 0..<n {
            for idx in columnStarts[col]..<columnStarts[col + 1] where Int(rowIndices[idx]) == col {
                diagKS[col] += kShifted[idx]
                diagM[col] += mass[idx]
            }
        }
        // Strict SPD requirement on `K + shift*M` (never shift past negative eigenvalues when `shift == 0`):
        // any non-positive diagonal immediately proves non-SPD (`PSP_EIGS_FACTORIZATION_FAILED`).
        guard diagKS.allSatisfy({ $0.isFinite && $0 > 0.0 }) else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .factorizationFailed)
        }
        // Verify full Cholesky positive-definiteness of `K + shift*M` before invoking shift-invert `LinAlg.eigs`
        // (which could otherwise use indefinite LDL^T when `sigma == 0.0`).
        let ksIsSPD: Bool = {
            var csTmp = columnStarts
            var riTmp = rowIndices
            var ksTmp = kShifted
            return csTmp.withUnsafeMutableBufferPointer { csB in
                riTmp.withUnsafeMutableBufferPointer { riB in
                    ksTmp.withUnsafeMutableBufferPointer { ksB in
                        var symAttr = SparseAttributes_t()
                        symAttr.triangle = SparseLowerTriangle
                        symAttr.kind = SparseSymmetric
                        let st = SparseMatrixStructure(
                            rowCount: Int32(n),
                            columnCount: Int32(n),
                            columnStarts: csB.baseAddress!,
                            rowIndices: riB.baseAddress!,
                            attributes: symAttr,
                            blockSize: 1
                        )
                        let ksMat = SparseMatrix_Double(structure: st, data: ksB.baseAddress!)
                        let chol = SparseFactor(SparseFactorizationCholesky, ksMat)
                        defer { SparseCleanup(chol) }
                        return chol.status == SparseStatusOK
                    }
                }
            }
        }()
        guard ksIsSPD else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .factorizationFailed)
        }

        // Zero or identically vanishing mass matrix cannot form a positive M-Krylov subspace -> `.notConverged`.
        guard mass.contains(where: { $0 != 0.0 }) else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .notConverged)
        }

        var scaleD = Array<Float64>(repeating: 1.0, count: n)
        var massBeta: Float64 = 1.0
        var maxScaledMDiag: Float64 = 0.0
        for i in 0..<n {
            let d = 1.0 / diagKS[i].squareRoot()
            scaleD[i] = d
            let md = d * d * diagM[i]
            if md > maxScaledMDiag { maxScaledMDiag = md }
        }
        guard maxScaledMDiag > Double.leastNormalMagnitude && maxScaledMDiag.isFinite else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .notConverged)
        }
        massBeta = 1.0 / maxScaledMDiag
        var kSolveVals = Array<Float64>(repeating: 0.0, count: nnz)
        var mSolveVals = Array<Float64>(repeating: 0.0, count: nnz)
        for col in 0..<n {
            let dc = scaleD[col]
            for idx in columnStarts[col]..<columnStarts[col + 1] {
                let dr = scaleD[Int(rowIndices[idx])]
                let drc = dr * dc
                kSolveVals[idx] = kShifted[idx] * drc
                mSolveVals[idx] = mass[idx] * (drc * massBeta)
            }
        }
        let maxEigScaled: Double? = maxEigShifted.map { $0 / massBeta }

        let kCCS = CCS<Double>(rows: n, cols: n, colStart: columnStarts, rowIndex: rowIndices, valArray: kSolveVals)
        let mCCS = CCS<Double>(rows: n, cols: n, colStart: columnStarts, rowIndex: rowIndices, valArray: mSolveVals)

        let rawValues: Array<Double>
        let rawVectors: MatBuf<Double>
        do {
            let solved = try LinAlg.eigs(
                kCCS,
                mass: mCCS,
                count: want,
                sigma: 0.0,
                maxEigenvalue: maxEigScaled
            )
            rawValues = solved.values
            rawVectors = solved.vectors
        } catch {
            // `K + shift*M` was already proven strictly SPD via Cholesky above, so any Krylov/rank breakdown
            // (e.g., singular or rank-deficient `M` with `rank(M) < want`) maps to `.notConverged`.
            let desc = String(describing: error).lowercased()
            let mapped: EigenStatus
            if desc.contains("verif") || desc.contains("certif") || desc.contains("residual") {
                mapped = .verificationFailed
            } else if desc.contains("invalid") || desc.contains("dimension") || desc.contains("argument") {
                mapped = .invalidArgument
            } else {
                mapped = .notConverged
            }
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: mapped)
        }

        if !lambdaMax.isFinite && rawValues.count < want {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .notConverged)
        }
        let count = min(want, rawValues.count)
        if count == 0 {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: 0.0, status: .ok)
        }

        let rawLambdas = rawValues.prefix(count).map { $0 * massBeta - shift }
        var modes = Array<Float64>(repeating: 0.0, count: n * count)
        if rawVectors.ldr == 1 && rawVectors.ldc == n && rawVectors.storage.count >= n * count {
            rawVectors.storage.withUnsafeBufferPointer { src in
                for col in 0..<count {
                    let base = col * n
                    for row in 0..<n {
                        modes[base + row] = scaleD[row] * src[base + row]
                    }
                }
            }
        } else {
            for col in 0..<count {
                let base = col * n
                for row in 0..<n {
                    modes[base + row] = scaleD[row] * rawVectors[row, col]
                }
            }
        }

        // Deterministic sign convention: largest-magnitude component of each eigenvector is positive.
        modes.withUnsafeMutableBufferPointer { xB in
            for m in 0..<count {
                let colPtr = xB.baseAddress!.advanced(by: m * n)
                var imax: vDSP_Length = 0
                var amax: Double = 0.0
                vDSP_maxmgviD(colPtr, 1, &amax, &imax, vDSP_Length(n))
                if colPtr[Int(imax)] < 0.0 {
                    cblas_dscal(n, -1.0, colPtr, 1)
                }
            }
        }

        // Exact Rayleigh quotient on unshifted (K, M), M-normalization, and dual L2 + (K + shift*M)^-1 energy certification.
        var lambdas = rawLambdas
        let cert = certifySymmetricEigenpairs(
            n: n,
            columnStarts: columnStarts,
            rowIndices: rowIndices,
            stiffness: stiffness,
            kShifted: kShifted,
            mass: mass,
            shift: shift,
            lambdaMax: lambdaMax,
            lambdas: &lambdas,
            modes: &modes,
            count: count,
            certificateTolerance: certificateTolerance
        )
        guard cert.status == .ok else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: cert.maxResidual, status: cert.status)
        }

        let finalCount = cert.inBandCount
        if finalCount < count {
            lambdas.removeSubrange(finalCount..<count)
            modes.removeSubrange((finalCount * n)..<(count * n))
        }
        let finalResiduals = Array(cert.residuals.prefix(finalCount))
        let finalMaxRes = finalResiduals.max() ?? 0.0

        return EigenResult(
            dimension: n,
            count: finalCount,
            eigenvalues: lambdas,
            eigenvectors: modes,
            residuals: finalResiduals,
            maxResidual: finalMaxRes,
            status: .ok
        )
    }

    private static func certifySymmetricEigenpairs(
        n: Int,
        columnStarts: Array<Int>,
        rowIndices: Array<Int32>,
        stiffness: Array<Float64>,
        kShifted: Array<Float64>,
        mass: Array<Float64>,
        shift: Float64,
        lambdaMax: Float64,
        lambdas: inout Array<Float64>,
        modes: inout Array<Float64>,
        count: Int,
        certificateTolerance: Float64
    ) -> (status: EigenStatus, inBandCount: Int, residuals: Array<Float64>, maxResidual: Float64) {
        var kx = Array<Float64>(repeating: 0.0, count: n * count)
        var mx = Array<Float64>(repeating: 0.0, count: n * count)
        var rMat = Array<Float64>(repeating: 0.0, count: n * count)
        var relL2Arr = Array<Float64>(repeating: 0.0, count: count)
        var energyArr = Array<Float64>(repeating: 0.0, count: count)

        var csCopy = columnStarts
        var riCopy = rowIndices
        var kCopy = stiffness
        var ksCopy = kShifted
        var mCopy = mass

        let cholStatus: SparseStatus_t = csCopy.withUnsafeMutableBufferPointer { csB in
            riCopy.withUnsafeMutableBufferPointer { riB in
                kCopy.withUnsafeMutableBufferPointer { kB in
                    ksCopy.withUnsafeMutableBufferPointer { ksB in
                        mCopy.withUnsafeMutableBufferPointer { mB in
                            modes.withUnsafeMutableBufferPointer { xB in
                                kx.withUnsafeMutableBufferPointer { kxB in
                                    mx.withUnsafeMutableBufferPointer { mxB in
                                        rMat.withUnsafeMutableBufferPointer { rB in
                                            var symAttr = SparseAttributes_t()
                                            symAttr.triangle = SparseLowerTriangle
                                            symAttr.kind = SparseSymmetric
                                            let st = SparseMatrixStructure(
                                                rowCount: Int32(n),
                                                columnCount: Int32(n),
                                                columnStarts: csB.baseAddress!,
                                                rowIndices: riB.baseAddress!,
                                                attributes: symAttr,
                                                blockSize: 1
                                            )
                                            let K_sp = SparseMatrix_Double(structure: st, data: kB.baseAddress!)
                                            let KS_sp = SparseMatrix_Double(structure: st, data: ksB.baseAddress!)
                                            let M_sp = SparseMatrix_Double(structure: st, data: mB.baseAddress!)
                                            let X_dm = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(count), columnStride: Int32(n), attributes: .init(), data: xB.baseAddress!)
                                            let KX_dm = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(count), columnStride: Int32(n), attributes: .init(), data: kxB.baseAddress!)
                                            let MX_dm = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(count), columnStride: Int32(n), attributes: .init(), data: mxB.baseAddress!)
                                            SparseMultiply(K_sp, X_dm, KX_dm)
                                            SparseMultiply(M_sp, X_dm, MX_dm)

                                            // Exact M-normalization and Rayleigh quotient on unshifted (K, M)
                                            for m in 0..<count {
                                                let base = m * n
                                                let xCol = xB.baseAddress!.advanced(by: base)
                                                let kxCol = kxB.baseAddress!.advanced(by: base)
                                                let mxCol = mxB.baseAddress!.advanced(by: base)
                                                let rCol = rB.baseAddress!.advanced(by: base)

                                                let mjj = cblas_ddot(n, xCol, 1, mxCol, 1)
                                                let kjj = cblas_ddot(n, xCol, 1, kxCol, 1)
                                                let lam: Float64
                                                if mjj > 0.0 {
                                                    let invNorm = 1.0 / mjj.squareRoot()
                                                    cblas_dscal(n, invNorm, xCol, 1)
                                                    cblas_dscal(n, invNorm, mxCol, 1)
                                                    cblas_dscal(n, invNorm, kxCol, 1)
                                                    lam = kjj / mjj
                                                } else {
                                                    lam = lambdas[m]
                                                }
                                                lambdas[m] = lam

                                                var res2 = 0.0
                                                var kx2 = 0.0
                                                var mx2 = 0.0
                                                for i in 0..<n {
                                                    let kv = kxCol[i]
                                                    let mv = mxCol[i]
                                                    let diff = fma(-lam, mv, kv)
                                                    rCol[i] = diff
                                                    res2 = fma(diff, diff, res2)
                                                    kx2 = fma(kv, kv, kx2)
                                                    mx2 = fma(mv, mv, mx2)
                                                }
                                                let denom = max(
                                                    kx2.squareRoot() + (abs(lam) + shift) * mx2.squareRoot(),
                                                    Double.leastNormalMagnitude
                                                )
                                                relL2Arr[m] = res2.squareRoot() / denom
                                            }

                                            // Dual (K + shift*M)^-1 energy-norm residual via Sparse Cholesky
                                            let chol = SparseFactor(SparseFactorizationCholesky, KS_sp)
                                            defer { SparseCleanup(chol) }
                                            guard chol.status == SparseStatusOK else {
                                                return chol.status
                                            }
                                            var wOut = Array<Float64>(repeating: 0.0, count: n * count)
                                            let wsBytes = max(16, chol.solveWorkspaceRequiredStatic + count * chol.solveWorkspaceRequiredPerRHS)
                                            withUnsafeTemporaryAllocation(byteCount: wsBytes, alignment: 16) { ws in
                                                wOut.withUnsafeMutableBufferPointer { wB in
                                                    let R_dm = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(count), columnStride: Int32(n), attributes: .init(), data: rB.baseAddress!)
                                                    let W_dm = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(count), columnStride: Int32(n), attributes: .init(), data: wB.baseAddress!)
                                                    SparseSolve(chol, R_dm, W_dm, ws.baseAddress!)

                                                    for m in 0..<count {
                                                        let base = m * n
                                                        let rw = cblas_ddot(
                                                            n,
                                                            rB.baseAddress!.advanced(by: base), 1,
                                                            wB.baseAddress!.advanced(by: base), 1
                                                        )
                                                        let lamShiftScale = max(abs(lambdas[m]) + shift, Double.leastNormalMagnitude)
                                                        energyArr[m] = rw.isFinite
                                                            ? (max(rw, 0.0) / lamShiftScale).squareRoot()
                                                            : .infinity
                                                    }

                                                    // On high-order stiff operators (e.g., 4th-order Hermite beams/plates with shift > 0),
                                                    // energy-converged Lanczos vectors can carry tiny O(eps) high-eigenvalue components
                                                    // amplified by ||K|| in the unpreconditioned Euclidean L2 norm. One inverse-iteration
                                                    // Rayleigh-Ritz polish Y = (K + shift*M)^-1 (M X) using the already-factored Cholesky
                                                    // damps high-frequency contamination by O(shift / lambda_max) with zero extra factorizations.
                                                    let needsPolish = (0..<count).contains { m in
                                                        (!lambdaMax.isFinite || lambdas[m] <= lambdaMax)
                                                            && relL2Arr[m] > certificateTolerance
                                                            && energyArr[m].isFinite
                                                            && energyArr[m] <= max(1e-2, 1e3 * certificateTolerance)
                                                    }
                                                    if needsPolish {
                                                        SparseSolve(chol, MX_dm, W_dm, ws.baseAddress!)
                                                        for m in 0..<count {
                                                            let yCol = wB.baseAddress!.advanced(by: m * n)
                                                            let yn = cblas_dnrm2(n, yCol, 1)
                                                            if yn > Double.leastNormalMagnitude {
                                                                cblas_dscal(n, 1.0 / yn, yCol, 1)
                                                            }
                                                        }
                                                        SparseMultiply(K_sp, W_dm, KX_dm)
                                                        SparseMultiply(M_sp, W_dm, MX_dm)

                                                        var hK = Array<Float64>(repeating: 0.0, count: count * count)
                                                        var hM = Array<Float64>(repeating: 0.0, count: count * count)
                                                        cblas_dgemm(
                                                            CblasColMajor, CblasTrans, CblasNoTrans,
                                                            __LAPACK_int(count), __LAPACK_int(count), __LAPACK_int(n),
                                                            1.0, wB.baseAddress!, __LAPACK_int(n),
                                                            kxB.baseAddress!, __LAPACK_int(n),
                                                            0.0, &hK, __LAPACK_int(count)
                                                        )
                                                        cblas_dgemm(
                                                            CblasColMajor, CblasTrans, CblasNoTrans,
                                                            __LAPACK_int(count), __LAPACK_int(count), __LAPACK_int(n),
                                                            1.0, wB.baseAddress!, __LAPACK_int(n),
                                                            mxB.baseAddress!, __LAPACK_int(n),
                                                            0.0, &hM, __LAPACK_int(count)
                                                        )
                                                        for j in 0..<count {
                                                            for i in (j + 1)..<count {
                                                                let symK = 0.5 * (hK[j * count + i] + hK[i * count + j])
                                                                let symM = 0.5 * (hM[j * count + i] + hM[i * count + j])
                                                                hK[j * count + i] = symK; hK[i * count + j] = symK
                                                                hM[j * count + i] = symM; hM[i * count + j] = symM
                                                            }
                                                        }

                                                        var wSub = Array<Float64>(repeating: 0.0, count: count)
                                                        var itype: __LAPACK_int = 1
                                                        var nSub = __LAPACK_int(count)
                                                        var lda = nSub, ldb = nSub
                                                        var lwork = 1 + 6 * nSub + 2 * nSub * nSub
                                                        var liwork = 3 + 5 * nSub
                                                        var info: __LAPACK_int = 0
                                                        var work = Array<Float64>(repeating: 0.0, count: Int(lwork))
                                                        var iwork = Array<__LAPACK_int>(repeating: 0, count: Int(liwork))
                                                        var jobz = CChar(UnicodeScalar("V").value)
                                                        var uplo = CChar(UnicodeScalar("L").value)
                                                        dsygvd_(
                                                            &itype, &jobz, &uplo, &nSub,
                                                            &hK, &lda, &hM, &ldb, &wSub,
                                                            &work, &lwork, &iwork, &liwork, &info
                                                        )
                                                        if info == 0 {
                                                            cblas_dgemm(
                                                                CblasColMajor, CblasNoTrans, CblasNoTrans,
                                                                __LAPACK_int(n), __LAPACK_int(count), __LAPACK_int(count),
                                                                1.0, wB.baseAddress!, __LAPACK_int(n),
                                                                hK, __LAPACK_int(count),
                                                                0.0, xB.baseAddress!, __LAPACK_int(n)
                                                            )
                                                            cblas_dgemm(
                                                                CblasColMajor, CblasNoTrans, CblasNoTrans,
                                                                __LAPACK_int(n), __LAPACK_int(count), __LAPACK_int(count),
                                                                1.0, kxB.baseAddress!, __LAPACK_int(n),
                                                                hK, __LAPACK_int(count),
                                                                0.0, rB.baseAddress!, __LAPACK_int(n)
                                                            )
                                                            kxB.baseAddress!.update(from: rB.baseAddress!, count: n * count)
                                                            cblas_dgemm(
                                                                CblasColMajor, CblasNoTrans, CblasNoTrans,
                                                                __LAPACK_int(n), __LAPACK_int(count), __LAPACK_int(count),
                                                                1.0, mxB.baseAddress!, __LAPACK_int(n),
                                                                hK, __LAPACK_int(count),
                                                                0.0, rB.baseAddress!, __LAPACK_int(n)
                                                            )
                                                            mxB.baseAddress!.update(from: rB.baseAddress!, count: n * count)

                                                            for m in 0..<count {
                                                                let base = m * n
                                                                let xCol = xB.baseAddress!.advanced(by: base)
                                                                let kxCol = kxB.baseAddress!.advanced(by: base)
                                                                let mxCol = mxB.baseAddress!.advanced(by: base)
                                                                let rCol = rB.baseAddress!.advanced(by: base)

                                                                var imax: vDSP_Length = 0
                                                                var amax: Double = 0.0
                                                                vDSP_maxmgviD(xCol, 1, &amax, &imax, vDSP_Length(n))
                                                                if xCol[Int(imax)] < 0.0 {
                                                                    cblas_dscal(n, -1.0, xCol, 1)
                                                                    cblas_dscal(n, -1.0, kxCol, 1)
                                                                    cblas_dscal(n, -1.0, mxCol, 1)
                                                                }

                                                                let mjj = cblas_ddot(n, xCol, 1, mxCol, 1)
                                                                let kjj = cblas_ddot(n, xCol, 1, kxCol, 1)
                                                                let lam: Float64
                                                                if mjj > 0.0 {
                                                                    let invNorm = 1.0 / mjj.squareRoot()
                                                                    cblas_dscal(n, invNorm, xCol, 1)
                                                                    cblas_dscal(n, invNorm, mxCol, 1)
                                                                    cblas_dscal(n, invNorm, kxCol, 1)
                                                                    lam = kjj / mjj
                                                                } else {
                                                                    lam = wSub[m]
                                                                }
                                                                lambdas[m] = lam

                                                                var res2 = 0.0, kx2 = 0.0, mx2 = 0.0
                                                                for i in 0..<n {
                                                                    let kv = kxCol[i], mv = mxCol[i]
                                                                    let diff = fma(-lam, mv, kv)
                                                                    rCol[i] = diff
                                                                    res2 = fma(diff, diff, res2)
                                                                    kx2 = fma(kv, kv, kx2)
                                                                    mx2 = fma(mv, mv, mx2)
                                                                }
                                                                let denom = max(
                                                                    kx2.squareRoot() + (abs(lam) + shift) * mx2.squareRoot(),
                                                                    Double.leastNormalMagnitude
                                                                )
                                                                relL2Arr[m] = res2.squareRoot() / denom
                                                            }

                                                            SparseSolve(chol, R_dm, W_dm, ws.baseAddress!)
                                                            for m in 0..<count {
                                                                let base = m * n
                                                                let rw = cblas_ddot(
                                                                    n,
                                                                    rB.baseAddress!.advanced(by: base), 1,
                                                                    wB.baseAddress!.advanced(by: base), 1
                                                                )
                                                                let lamShiftScale = max(abs(lambdas[m]) + shift, Double.leastNormalMagnitude)
                                                                energyArr[m] = rw.isFinite
                                                                    ? (max(rw, 0.0) / lamShiftScale).squareRoot()
                                                                    : .infinity
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            return SparseStatusOK
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if cholStatus != SparseStatusOK {
            return (.factorizationFailed, 0, [], .infinity)
        }

        var residuals = Array<Float64>(repeating: 0.0, count: count)
        var maxRes = 0.0
        var inBandCount = 0
        let bounded = lambdaMax.isFinite
        for m in 0..<count {
            let lam = lambdas[m]
            let relL2 = relL2Arr[m]
            let energyRes = energyArr[m]
            let certRes = max(relL2, energyRes)
            residuals[m] = certRes
            if !bounded || lam <= lambdaMax {
                inBandCount = m + 1
                if certRes > maxRes { maxRes = certRes }
                let posOk = (shift == 0.0) ? (lam > 0.0) : (lam + shift > 0.0)
                if !(posOk && relL2.isFinite && relL2 <= certificateTolerance && energyRes.isFinite && energyRes <= certificateTolerance) {
                    return (.verificationFailed, 0, [], certRes)
                }
            }
        }
        return (.ok, bounded ? inBandCount : count, residuals, maxRes)
    }
}

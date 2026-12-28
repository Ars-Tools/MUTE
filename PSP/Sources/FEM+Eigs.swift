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
    guard csPtr[0] == 0 else {
        return -Int32(PSP_EIGS_INVALID_ARGUMENT.rawValue)
    }
    let nnz = csPtr[dim]
    guard nnz > 0 else {
        return -Int32(PSP_EIGS_INVALID_ARGUMENT.rawValue)
    }

    let res = FEM.solveLowestEigenpairsCore(
        dimension: dim,
        nnz: nnz,
        csPtr: csPtr,
        riPtr: riPtr,
        kPtr: kPtr,
        mPtr: mPtr,
        ownedCS: nil,
        ownedRI: nil,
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
    @usableFromInline
    static func registerEigsHook() {
        psp_general_plate_register_eigs_hook(_pspMuteLinAlgEigsLowest)
    }

    /// Register `MUTE.PSP`'s `MUSE.LinAlg.eigs` and `MUSE.Integrate` callbacks into `MUTE.KSP`
    /// so static builds with `-dead_strip` retain and bind all numerical hooks deterministically.
    public static func installKSPHooks() {
        registerEigsHook()
        BEM.registerQuadratureHooks()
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
        /// Independent relative residual certificate `max(relL2, relEnergy)` per mode.
        public let residuals: Array<Float64>
        /// Maximum relative residual across all returned eigenpairs.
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
              columnStarts.count == n + 1,
              columnStarts[0] == 0,
              let nnz = columnStarts.last, nnz > 0,
              rowIndices.count == nnz,
              stiffness.count == nnz,
              mass.count == nnz else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .invalidArgument)
        }

        return columnStarts.withUnsafeBufferPointer { csB in
            rowIndices.withUnsafeBufferPointer { riB in
                stiffness.withUnsafeBufferPointer { kB in
                    mass.withUnsafeBufferPointer { mB in
                        solveLowestEigenpairsCore(
                            dimension: n,
                            nnz: nnz,
                            csPtr: csB.baseAddress!,
                            riPtr: riB.baseAddress!,
                            kPtr: kB.baseAddress!,
                            mPtr: mB.baseAddress!,
                            ownedCS: columnStarts,
                            ownedRI: rowIndices,
                            maxCount: maxCount,
                            lambdaMax: lambdaMax,
                            shift: shift,
                            ritzTolerance: ritzTolerance,
                            certificateTolerance: certificateTolerance
                        )
                    }
                }
            }
        }
    }

    internal static func solveLowestEigenpairsCore(
        dimension n: Int,
        nnz: Int,
        csPtr: UnsafePointer<Int>,
        riPtr: UnsafePointer<Int32>,
        kPtr: UnsafePointer<Double>,
        mPtr: UnsafePointer<Double>,
        ownedCS: Array<Int>?,
        ownedRI: Array<Int32>?,
        maxCount: Int,
        lambdaMax: Float64,
        shift: Float64,
        ritzTolerance: Float64,
        certificateTolerance: Float64
    ) -> EigenResult {
        guard n > 0, maxCount > 0, nnz > 0,
              shift.isFinite, shift >= 0.0,
              ritzTolerance.isFinite, ritzTolerance > 0.0,
              certificateTolerance.isFinite, certificateTolerance > 0.0,
              (lambdaMax.isNaN == false) else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .invalidArgument)
        }

        for i in 0..<nnz {
            guard kPtr[i].isFinite && mPtr[i].isFinite else {
                return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                                   residuals: [], maxResidual: .infinity, status: .invalidArgument)
            }
        }

        for col in 0..<n {
            let s = csPtr[col]
            let e = csPtr[col + 1]
            guard s <= e, e <= nnz else {
                return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                                   residuals: [], maxResidual: .infinity, status: .invalidArgument)
            }
            for idx in s..<e {
                let r = Int(riPtr[idx])
                guard r >= col && r < n else {
                    return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                                       residuals: [], maxResidual: .infinity, status: .invalidArgument)
                }
            }
        }

        // Prevent nested BLAS/LAPACK thread-pool oversubscription when callers solve many plates in parallel.
        let prevBLASThreading = BLASGetThreading()
        _ = BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)
        defer { _ = BLASSetThreading(prevBLASThreading) }

        let want = min(maxCount, n)
        let ksAlloc: UnsafeMutablePointer<Double>?
        let ksPtr: UnsafePointer<Double>
        if shift == 0.0 {
            ksAlloc = nil
            ksPtr = kPtr
        } else {
            let buf = UnsafeMutablePointer<Double>.allocate(capacity: nnz)
            for i in 0..<nnz {
                buf[i] = fma(shift, mPtr[i], kPtr[i])
            }
            ksAlloc = buf
            ksPtr = UnsafePointer(buf)
        }
        defer { ksAlloc?.deallocate() }

        var diagKS = Array<Float64>(repeating: 0.0, count: n)
        var diagM = Array<Float64>(repeating: 0.0, count: n)
        var hasNonzeroMass = false
        for col in 0..<n {
            for idx in csPtr[col]..<csPtr[col + 1] {
                let mv = mPtr[idx]
                if mv != 0.0 { hasNonzeroMass = true }
                if Int(riPtr[idx]) == col {
                    diagKS[col] += ksPtr[idx]
                    diagM[col] += mv
                }
            }
        }

        // Strict SPD requirement on `K + shift*M` (never shift past negative eigenvalues when `shift == 0`).
        guard diagKS.allSatisfy({ $0.isFinite && $0 > 0.0 }) else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .factorizationFailed)
        }

        var symAttr = SparseAttributes_t()
        symAttr.triangle = SparseLowerTriangle
        symAttr.kind = SparseSymmetric
        let st = SparseMatrixStructure(
            rowCount: Int32(n),
            columnCount: Int32(n),
            columnStarts: UnsafeMutablePointer(mutating: csPtr),
            rowIndices: UnsafeMutablePointer(mutating: riPtr),
            attributes: symAttr,
            blockSize: 1
        )
        let K_sp = SparseMatrix_Double(structure: st, data: UnsafeMutablePointer(mutating: kPtr))
        let KS_sp = SparseMatrix_Double(structure: st, data: UnsafeMutablePointer(mutating: ksPtr))
        let M_sp = SparseMatrix_Double(structure: st, data: UnsafeMutablePointer(mutating: mPtr))

        // Single Cholesky factorization reused for both strict-SPD validation AND post-solve energy certification/polish.
        let chol = SparseFactor(SparseFactorizationCholesky, KS_sp)
        defer { SparseCleanup(chol) }
        guard chol.status == SparseStatusOK else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .factorizationFailed)
        }

        guard hasNonzeroMass else {
            return EigenResult(dimension: n, count: 0, eigenvalues: [], eigenvectors: [],
                               residuals: [], maxResidual: .infinity, status: .notConverged)
        }

        // Exact symmetric Jacobi congruence equilibration `x = D y`:
        // `K_eq = D (K + shift*M) D` (unit diagonal), `M_eq = beta * D M D` (`max diag(M_eq) == 1`).
        var scaleD = Array<Float64>(repeating: 1.0, count: n)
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
        let massBeta = 1.0 / maxScaledMDiag
        var kSolveVals = Array<Float64>(repeating: 0.0, count: nnz)
        var mSolveVals = Array<Float64>(repeating: 0.0, count: nnz)
        for col in 0..<n {
            let dc = scaleD[col]
            for idx in csPtr[col]..<csPtr[col + 1] {
                let dr = scaleD[Int(riPtr[idx])]
                let drc = dr * dc
                kSolveVals[idx] = ksPtr[idx] * drc
                mSolveVals[idx] = mPtr[idx] * (drc * massBeta)
            }
        }

        let maxEigShifted: Double? = lambdaMax.isFinite ? (lambdaMax + shift) : nil
        let maxEigScaled: Double? = maxEigShifted.map { $0 / massBeta }
        let csArray = ownedCS ?? Array(UnsafeBufferPointer(start: csPtr, count: n + 1))
        let riArray = ownedRI ?? Array(UnsafeBufferPointer(start: riPtr, count: nnz))

        let kCCS = CCS<Double>(rows: n, cols: n, colStart: csArray, rowIndex: riArray, valArray: kSolveVals)
        let mCCS = CCS<Double>(rows: n, cols: n, colStart: csArray, rowIndex: riArray, valArray: mSolveVals)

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

        var lambdas = rawValues.prefix(count).map { $0 * massBeta - shift }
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

        let cert = certifyAndPolishInBand(
            n: n,
            K_sp: K_sp,
            M_sp: M_sp,
            chol: chol,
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
        if finalCount < lambdas.count {
            lambdas.removeSubrange(finalCount..<lambdas.count)
            modes.removeSubrange((finalCount * n)..<modes.count)
        }

        return EigenResult(
            dimension: n,
            count: finalCount,
            eigenvalues: lambdas,
            eigenvectors: modes,
            residuals: cert.residuals,
            maxResidual: cert.maxResidual,
            status: .ok
        )
    }

    private static func certifyAndPolishInBand(
        n: Int,
        K_sp: SparseMatrix_Double,
        M_sp: SparseMatrix_Double,
        chol: SparseOpaqueFactorization_Double,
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

        let bounded = lambdaMax.isFinite
        var activeCount = count

        modes.withUnsafeMutableBufferPointer { xB in
            kx.withUnsafeMutableBufferPointer { kxB in
                mx.withUnsafeMutableBufferPointer { mxB in
                    rMat.withUnsafeMutableBufferPointer { rB in
                        let X_full = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(count), columnStride: Int32(n), attributes: .init(), data: xB.baseAddress!)
                        let KX_full = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(count), columnStride: Int32(n), attributes: .init(), data: kxB.baseAddress!)
                        let MX_full = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(count), columnStride: Int32(n), attributes: .init(), data: mxB.baseAddress!)
                        SparseMultiply(K_sp, X_full, KX_full)
                        SparseMultiply(M_sp, X_full, MX_full)

                        var inBand = 0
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

                            if !bounded || lam <= lambdaMax {
                                inBand = m + 1
                            }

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
                        activeCount = bounded ? inBand : count
                    }
                }
            }
        }

        // Truncate to `inBandCount` BEFORE `SparseSolve` / `needsPolish` so above-cutoff modes cost zero Cholesky solves.
        if activeCount == 0 {
            return (.ok, 0, [], 0.0)
        }

        var energyArr = Array<Float64>(repeating: 0.0, count: activeCount)
        var wOut = Array<Float64>(repeating: 0.0, count: n * activeCount)
        let wsBytes = max(16, chol.solveWorkspaceRequiredStatic + activeCount * chol.solveWorkspaceRequiredPerRHS)

        withUnsafeTemporaryAllocation(byteCount: wsBytes, alignment: 16) { ws in
            modes.withUnsafeMutableBufferPointer { xB in
                kx.withUnsafeMutableBufferPointer { kxB in
                    mx.withUnsafeMutableBufferPointer { mxB in
                        rMat.withUnsafeMutableBufferPointer { rB in
                            wOut.withUnsafeMutableBufferPointer { wB in
                                let X_act = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(activeCount), columnStride: Int32(n), attributes: .init(), data: xB.baseAddress!)
                                let KX_act = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(activeCount), columnStride: Int32(n), attributes: .init(), data: kxB.baseAddress!)
                                let MX_act = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(activeCount), columnStride: Int32(n), attributes: .init(), data: mxB.baseAddress!)
                                let R_act = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(activeCount), columnStride: Int32(n), attributes: .init(), data: rB.baseAddress!)
                                let W_act = DenseMatrix_Double(rowCount: Int32(n), columnCount: Int32(activeCount), columnStride: Int32(n), attributes: .init(), data: wB.baseAddress!)

                                SparseSolve(chol, R_act, W_act, ws.baseAddress!)
                                for m in 0..<activeCount {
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

                                let needsPolish = (0..<activeCount).contains { m in
                                    relL2Arr[m] > certificateTolerance
                                        && energyArr[m].isFinite
                                        && energyArr[m] <= max(1e-2, 1e3 * certificateTolerance)
                                }
                                if needsPolish {
                                    SparseSolve(chol, MX_act, W_act, ws.baseAddress!)
                                    for m in 0..<activeCount {
                                        let yCol = wB.baseAddress!.advanced(by: m * n)
                                        let yn = cblas_dnrm2(n, yCol, 1)
                                        if yn > Double.leastNormalMagnitude {
                                            cblas_dscal(n, 1.0 / yn, yCol, 1)
                                        }
                                    }
                                    SparseMultiply(K_sp, W_act, KX_act)
                                    SparseMultiply(M_sp, W_act, MX_act)

                                    var hK = Array<Float64>(repeating: 0.0, count: activeCount * activeCount)
                                    var hM = Array<Float64>(repeating: 0.0, count: activeCount * activeCount)
                                    cblas_dgemm(
                                        CblasColMajor, CblasTrans, CblasNoTrans,
                                        __LAPACK_int(activeCount), __LAPACK_int(activeCount), __LAPACK_int(n),
                                        1.0, wB.baseAddress!, __LAPACK_int(n),
                                        kxB.baseAddress!, __LAPACK_int(n),
                                        0.0, &hK, __LAPACK_int(activeCount)
                                    )
                                    cblas_dgemm(
                                        CblasColMajor, CblasTrans, CblasNoTrans,
                                        __LAPACK_int(activeCount), __LAPACK_int(activeCount), __LAPACK_int(n),
                                        1.0, wB.baseAddress!, __LAPACK_int(n),
                                        mxB.baseAddress!, __LAPACK_int(n),
                                        0.0, &hM, __LAPACK_int(activeCount)
                                    )
                                    for j in 0..<activeCount {
                                        for i in (j + 1)..<activeCount {
                                            let symK = 0.5 * (hK[j * activeCount + i] + hK[i * activeCount + j])
                                            let symM = 0.5 * (hM[j * activeCount + i] + hM[i * activeCount + j])
                                            hK[j * activeCount + i] = symK; hK[i * activeCount + j] = symK
                                            hM[j * activeCount + i] = symM; hM[i * activeCount + j] = symM
                                        }
                                    }

                                    var wSub = Array<Float64>(repeating: 0.0, count: activeCount)
                                    var itype: __LAPACK_int = 1
                                    var nSub = __LAPACK_int(activeCount)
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
                                        let elemCount = n * activeCount
                                        cblas_dgemm(
                                            CblasColMajor, CblasNoTrans, CblasNoTrans,
                                            __LAPACK_int(n), __LAPACK_int(activeCount), __LAPACK_int(activeCount),
                                            1.0, wB.baseAddress!, __LAPACK_int(n),
                                            hK, __LAPACK_int(activeCount),
                                            0.0, xB.baseAddress!, __LAPACK_int(n)
                                        )
                                        cblas_dgemm(
                                            CblasColMajor, CblasNoTrans, CblasNoTrans,
                                            __LAPACK_int(n), __LAPACK_int(activeCount), __LAPACK_int(activeCount),
                                            1.0, kxB.baseAddress!, __LAPACK_int(n),
                                            hK, __LAPACK_int(activeCount),
                                            0.0, rB.baseAddress!, __LAPACK_int(n)
                                        )
                                        kxB.baseAddress!.update(from: rB.baseAddress!, count: elemCount)
                                        cblas_dgemm(
                                            CblasColMajor, CblasNoTrans, CblasNoTrans,
                                            __LAPACK_int(n), __LAPACK_int(activeCount), __LAPACK_int(activeCount),
                                            1.0, mxB.baseAddress!, __LAPACK_int(n),
                                            hK, __LAPACK_int(activeCount),
                                            0.0, rB.baseAddress!, __LAPACK_int(n)
                                        )
                                        mxB.baseAddress!.update(from: rB.baseAddress!, count: elemCount)

                                        for m in 0..<activeCount {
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

                                        SparseSolve(chol, R_act, W_act, ws.baseAddress!)
                                        for m in 0..<activeCount {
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
                                _ = X_act
                            }
                        }
                    }
                }
            }
        }

        var finalInBand = 0
        var residuals = Array<Float64>(repeating: 0.0, count: activeCount)
        var maxRes = 0.0
        for m in 0..<activeCount {
            let lam = lambdas[m]
            let relL2 = relL2Arr[m]
            let energyRes = energyArr[m]
            let certRes = max(relL2, energyRes)
            residuals[m] = certRes
            if !bounded || lam <= lambdaMax {
                finalInBand = m + 1
                if certRes > maxRes { maxRes = certRes }
                let posOk = (shift == 0.0) ? (lam > 0.0) : (lam + shift > 0.0)
                if !(posOk && relL2.isFinite && relL2 <= certificateTolerance && energyRes.isFinite && energyRes <= certificateTolerance) {
                    return (.verificationFailed, 0, [], certRes)
                }
            }
        }
        if finalInBand < activeCount {
            residuals.removeSubrange(finalInBand..<activeCount)
        }
        return (.ok, finalInBand, residuals, maxRes)
    }
}

//
//  BEM+BatchedGMRES.swift
//  MUTE — Right-Jacobi-Preconditioned Multi-Wavenumber / Multi-RHS Batched Krylov GMRES(m) Solver
//         Backed by Accelerate CBLAS (`cblas_zgemv`, `cblas_dznrm2`) for Full AMX/NEON Speed even in `-Onone`.
//
import Accelerate
import Foundation
import Numerics

internal enum BatchedGMRES3D {
    /// Solve `batchCount` independent `n × n` linear systems `A_b X_b = B_b` (`X_b, B_b` of shape `n × rhsCount`)
    /// simultaneously in lockstep Krylov iterations, invoking a single batched `applyBatchMultiply` per Arnoldi step.
    ///
    /// Uses Right-Jacobi preconditioning `A_b M_b^{-1} Y_b = B_b`, `X_b = M_b^{-1} Y_b` with DGKS two-pass
    /// BLAS Level-2 (`cblas_zgemv`) Gram-Schmidt reorthogonalization and exact unitary complex Givens rotations,
    /// so `|g[j+1]|` equals the exact unpreconditioned Euclidean residual norm `||B_b[:, c] - A_b X_b[:, c]||_2`.
    static func solveBatch(
        count n: Int,
        batchCount: Int,
        rhsCount: Int,
        config: BEM.GMRES,
        inverseDiagonals: UnsafeBufferPointer<Complex128>,
        rhs: UnsafeBufferPointer<Complex128>,
        applyBatchMultiply: (_ activeBatchMask: UnsafeBufferPointer<Bool>,
                             _ x: UnsafePointer<Complex128>,
                             _ y: UnsafeMutablePointer<Complex128>) -> Void
    ) throws -> Array<Complex128> {
        let sysCount = batchCount * rhsCount
        let totalElems = sysCount * n
        guard n > 0, batchCount > 0, rhsCount > 0 else { return [] }

        let m = max(1, min(config.restart, n))
        let maxIter = max(1, config.maxIterations)
        let rtol = config.rtol
        let atol = config.atol
        let usePrecond = config.useDiagonalPreconditioner
        let rhsBase = rhs.baseAddress.unsafelyUnwrapped
        let invBaseAll = inverseDiagonals.baseAddress.unsafelyUnwrapped

        var xOut = Array<Complex128>(repeating: .zero, count: totalElems)
        var zBatch = Array<Complex128>(repeating: .zero, count: totalElems)
        var wBatch = Array<Complex128>(repeating: .zero, count: totalElems)

        var bNorm = Array<Float64>(repeating: 0.0, count: sysCount)
        var tol = Array<Float64>(repeating: 0.0, count: sysCount)
        var converged = Array<Bool>(repeating: false, count: sysCount)

        for s in 0..<sysCount {
            let bn = cblas_dznrm2(n, OpaquePointer(rhsBase.advanced(by: s * n)), 1)
            bNorm[s] = bn
            let t = max(atol, rtol * bn)
            tol[s] = t
            if bn <= t {
                converged[s] = true
            }
        }

        if converged.allSatisfy({ $0 }) {
            return xOut
        }

        let vStrideSys = (m + 1) * n
        let hStrideSys = (m + 1) * m
        let gStrideSys = m + 1
        var V = Array<Complex128>(repeating: .zero, count: sysCount * vStrideSys)
        var H = Array<Complex128>(repeating: .zero, count: sysCount * hStrideSys)
        var cs = Array<Float64>(repeating: 0.0, count: sysCount * m)
        var sn = Array<Complex128>(repeating: .zero, count: sysCount * m)
        var g = Array<Complex128>(repeating: .zero, count: sysCount * gStrideSys)
        var projTmp = Array<Complex128>(repeating: .zero, count: m + 1)
        var ySmall = Array<Complex128>(repeating: .zero, count: m)
        var dxTmp = Array<Complex128>(repeating: .zero, count: n)

        var activeBatchMask = Array<Bool>(repeating: false, count: batchCount)
        var activeInCycle = Array<Bool>(repeating: false, count: sysCount)
        var convergedInCycle = Array<Bool>(repeating: false, count: sysCount)
        var depth = Array<Int>(repeating: 0, count: sysCount)

        var oneC = Complex128(real: 1.0, imag: 0.0)
        var negOneC = Complex128(real: -1.0, imag: 0.0)
        var zeroC = Complex128.zero

        try xOut.withUnsafeMutableBufferPointer { xBuf in
            try zBatch.withUnsafeMutableBufferPointer { zBuf in
                try wBatch.withUnsafeMutableBufferPointer { wBuf in
                    try V.withUnsafeMutableBufferPointer { vBuf in
                        try H.withUnsafeMutableBufferPointer { hBuf in
                            try projTmp.withUnsafeMutableBufferPointer { pTmpBuf in
                                try ySmall.withUnsafeMutableBufferPointer { ySmBuf in
                                    try dxTmp.withUnsafeMutableBufferPointer { dxBuf in
                                        let xPtr = xBuf.baseAddress.unsafelyUnwrapped
                                        let zPtr = zBuf.baseAddress.unsafelyUnwrapped
                                        let wPtr = wBuf.baseAddress.unsafelyUnwrapped
                                        let vPtr = vBuf.baseAddress.unsafelyUnwrapped
                                        let hPtr = hBuf.baseAddress.unsafelyUnwrapped
                                        let pTmpPtr = pTmpBuf.baseAddress.unsafelyUnwrapped
                                        let ySmPtr = ySmBuf.baseAddress.unsafelyUnwrapped
                                        let dxPtr = dxBuf.baseAddress.unsafelyUnwrapped

                                        var totalIter = 0
                                        var cycle = 0

                                        while totalIter < maxIter {
                                            if cycle == 0 {
                                                for s in 0..<sysCount where !converged[s] {
                                                    let rNorm = bNorm[s]
                                                    if rNorm <= tol[s] {
                                                        converged[s] = true
                                                        continue
                                                    }
                                                    let src = rhsBase.advanced(by: s * n)
                                                    let v0 = vPtr.advanced(by: s * vStrideSys)
                                                    cblas_zcopy(n, OpaquePointer(src), 1, OpaquePointer(v0), 1)
                                                    cblas_zdscal(n, 1.0 / rNorm, OpaquePointer(v0), 1)
                                                    let gBase = s * gStrideSys
                                                    for k in 0...m { g[gBase + k] = .zero }
                                                    g[gBase] = Complex128(real: rNorm, imag: 0)
                                                }
                                            } else {
                                                for b in 0..<batchCount {
                                                    var anyUnconv = false
                                                    for c in 0..<rhsCount where !converged[b * rhsCount + c] {
                                                        anyUnconv = true; break
                                                    }
                                                    activeBatchMask[b] = anyUnconv
                                                }
                                                activeBatchMask.withUnsafeBufferPointer { maskBuf in
                                                    applyBatchMultiply(maskBuf, xPtr, wPtr)
                                                }
                                                for s in 0..<sysCount where !converged[s] {
                                                    let base = s * n
                                                    let wSub = wPtr.advanced(by: base)
                                                    let rSub = rhsBase.advanced(by: base)
                                                    // wSub = rhs - wSub = -1 * wSub + rhs
                                                    cblas_zdscal(n, -1.0, OpaquePointer(wSub), 1)
                                                    withUnsafePointer(to: &oneC) { oneP in
                                                        cblas_zaxpy(n, OpaquePointer(oneP), OpaquePointer(rSub), 1, OpaquePointer(wSub), 1)
                                                    }
                                                    let rNorm = cblas_dznrm2(n, OpaquePointer(wSub), 1)
                                                    if rNorm <= tol[s] {
                                                        converged[s] = true
                                                        continue
                                                    }
                                                    let v0 = vPtr.advanced(by: s * vStrideSys)
                                                    cblas_zcopy(n, OpaquePointer(wSub), 1, OpaquePointer(v0), 1)
                                                    cblas_zdscal(n, 1.0 / rNorm, OpaquePointer(v0), 1)
                                                    let gBase = s * gStrideSys
                                                    for k in 0...m { g[gBase + k] = .zero }
                                                    g[gBase] = Complex128(real: rNorm, imag: 0)
                                                }
                                            }

                                            if converged.allSatisfy({ $0 }) { break }

                                            for s in 0..<sysCount {
                                                activeInCycle[s] = !converged[s]
                                                convergedInCycle[s] = false
                                                depth[s] = 0
                                            }

                                            let cycleSteps = min(m, maxIter - totalIter)
                                            for j in 0..<cycleSteps {
                                                var anyActive = false
                                                for b in 0..<batchCount {
                                                    var bActive = false
                                                    for c in 0..<rhsCount {
                                                        let s = b * rhsCount + c
                                                        if activeInCycle[s] && !convergedInCycle[s] {
                                                            bActive = true; break
                                                        }
                                                    }
                                                    activeBatchMask[b] = bActive
                                                    if bActive { anyActive = true }
                                                }
                                                if !anyActive { break }

                                                totalIter += 1

                                                // 1) Precondition z_s = M_b^{-1} v_{j, s}
                                                for b in 0..<batchCount where activeBatchMask[b] {
                                                    let invB = invBaseAll.advanced(by: b * n)
                                                    for c in 0..<rhsCount {
                                                        let s = b * rhsCount + c
                                                        let zSub = zPtr.advanced(by: s * n)
                                                        if activeInCycle[s] && !convergedInCycle[s] {
                                                            let vj = vPtr.advanced(by: s * vStrideSys + j * n)
                                                            if usePrecond {
                                                                for i in 0..<n { zSub[i] = invB[i] * vj[i] }
                                                            } else {
                                                                cblas_zcopy(n, OpaquePointer(vj), 1, OpaquePointer(zSub), 1)
                                                            }
                                                        } else {
                                                            memset(zSub, 0, n * MemoryLayout<Complex128>.stride)
                                                        }
                                                    }
                                                }

                                                // 2) Single batched multi-wavenumber matvec w = A z
                                                activeBatchMask.withUnsafeBufferPointer { maskBuf in
                                                    applyBatchMultiply(maskBuf, zPtr, wPtr)
                                                }

                                                // 3) BLAS Level-2 DGKS two-pass Arnoldi orthogonalization + Givens QR
                                                let colsJ = j + 1
                                                for s in 0..<sysCount where activeInCycle[s] && !convergedInCycle[s] {
                                                    let wSub = wPtr.advanced(by: s * n)
                                                    let vSys = vPtr.advanced(by: s * vStrideSys)
                                                    let hCol = hPtr.advanced(by: s * hStrideSys + j * (m + 1))

                                                    for i in 0...colsJ { hCol[i] = .zero }

                                                    withUnsafePointer(to: &oneC) { oneP in
                                                        withUnsafePointer(to: &negOneC) { negP in
                                                            withUnsafePointer(to: &zeroC) { zeroP in
                                                                for _ in 0..<2 {
                                                                    // projTmp[0...j] = V[:, 0...j]^H * w
                                                                    cblas_zgemv(CblasColMajor, CblasConjTrans,
                                                                                n, colsJ,
                                                                                OpaquePointer(oneP),
                                                                                OpaquePointer(vSys), n,
                                                                                OpaquePointer(wSub), 1,
                                                                                OpaquePointer(zeroP),
                                                                                OpaquePointer(pTmpPtr), 1)
                                                                    // w -= V[:, 0...j] * projTmp[0...j]
                                                                    cblas_zgemv(CblasColMajor, CblasNoTrans,
                                                                                n, colsJ,
                                                                                OpaquePointer(negP),
                                                                                OpaquePointer(vSys), n,
                                                                                OpaquePointer(pTmpPtr), 1,
                                                                                OpaquePointer(oneP),
                                                                                OpaquePointer(wSub), 1)
                                                                    for i in 0..<colsJ {
                                                                        hCol[i] = hCol[i] + pTmpPtr[i]
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }

                                                    let hNext = cblas_dznrm2(n, OpaquePointer(wSub), 1)
                                                    if hNext > 1e-300 {
                                                        let vNext = vSys.advanced(by: (j + 1) * n)
                                                        cblas_zcopy(n, OpaquePointer(wSub), 1, OpaquePointer(vNext), 1)
                                                        cblas_zdscal(n, 1.0 / hNext, OpaquePointer(vNext), 1)
                                                    }

                                                    let csBase = s * m
                                                    let snBase = s * m
                                                    for i in 0..<j {
                                                        let ci = cs[csBase + i]
                                                        let si = sn[snBase + i]
                                                        let top = hCol[i]
                                                        let bot = hCol[i + 1]
                                                        hCol[i]     = top * ci + si * bot
                                                        hCol[i + 1] = bot * ci - si.conj * top
                                                    }

                                                    let a = hCol[j]
                                                    let cVal: Float64
                                                    let sVal: Complex128
                                                    if hNext == 0.0 {
                                                        cVal = 1.0; sVal = .zero
                                                    } else {
                                                        let aMag = a.magnitude
                                                        if aMag == 0.0 {
                                                            cVal = 0.0
                                                            sVal = Complex128(real: 1.0, imag: 0.0)
                                                            hCol[j] = Complex128(real: hNext, imag: 0.0)
                                                        } else {
                                                            let hypotVal = hypot(aMag, hNext)
                                                            cVal = aMag / hypotVal
                                                            let phase = a / aMag
                                                            sVal = phase * (hNext / hypotVal)
                                                            hCol[j] = phase * hypotVal
                                                        }
                                                    }
                                                    hCol[j + 1] = .zero
                                                    cs[csBase + j] = cVal
                                                    sn[snBase + j] = sVal

                                                    let gBase = s * gStrideSys
                                                    let gj = g[gBase + j]
                                                    g[gBase + j]     = gj * cVal
                                                    g[gBase + j + 1] = -(sVal.conj * gj)

                                                    depth[s] = j + 1
                                                    if g[gBase + j + 1].magnitude <= tol[s] || hNext <= 1e-300 {
                                                        convergedInCycle[s] = true
                                                    }
                                                }
                                            }

                                            // Back-substitute & update x_s += M_b^{-1} (V[:, 0..<d] * y) via BLAS `cblas_zgemv`
                                            for b in 0..<batchCount {
                                                let invB = invBaseAll.advanced(by: b * n)
                                                for c in 0..<rhsCount {
                                                    let s = b * rhsCount + c
                                                    let d = depth[s]
                                                    guard activeInCycle[s], d > 0 else { continue }

                                                    let hSys = hPtr.advanced(by: s * hStrideSys)
                                                    let gBase = s * gStrideSys
                                                    for i in stride(from: d - 1, through: 0, by: -1) {
                                                        var sum = g[gBase + i]
                                                        for col in (i + 1)..<d {
                                                            sum = sum - hSys[col * (m + 1) + i] * ySmPtr[col]
                                                        }
                                                        let hii = hSys[i * (m + 1) + i]
                                                        ySmPtr[i] = hii.magnitudeSquared > 1e-300 ? (sum / hii) : .zero
                                                    }

                                                    let vSys = vPtr.advanced(by: s * vStrideSys)
                                                    let xSub = xPtr.advanced(by: s * n)
                                                    withUnsafePointer(to: &oneC) { oneP in
                                                        withUnsafePointer(to: &zeroC) { zeroP in
                                                            cblas_zgemv(CblasColMajor, CblasNoTrans,
                                                                        n, d,
                                                                        OpaquePointer(oneP),
                                                                        OpaquePointer(vSys), n,
                                                                        OpaquePointer(ySmPtr), 1,
                                                                        OpaquePointer(zeroP),
                                                                        OpaquePointer(dxPtr), 1)
                                                        }
                                                    }
                                                    if usePrecond {
                                                        for i in 0..<n { xSub[i] = xSub[i] + invB[i] * dxPtr[i] }
                                                    } else {
                                                        withUnsafePointer(to: &oneC) { oneP in
                                                            cblas_zaxpy(n, OpaquePointer(oneP), OpaquePointer(dxPtr), 1, OpaquePointer(xSub), 1)
                                                        }
                                                    }

                                                    if convergedInCycle[s] {
                                                        converged[s] = true
                                                    }
                                                }
                                            }

                                            if converged.allSatisfy({ $0 }) { break }
                                            cycle += 1
                                        }

                                        if !converged.allSatisfy({ $0 }) {
                                            throw BEM.Error.maxIterations
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return xOut
    }
}

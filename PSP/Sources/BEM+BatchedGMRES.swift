//
//  BEM+BatchedGMRES.swift
//  MUTE — Right-Jacobi-Preconditioned Multi-Wavenumber / Multi-RHS Batched Krylov GMRES(m) Solver
//         Includes Reusable Non-Blocking Krylov Step-Machine (`BatchedGMRES3D.Workspace`) for 2-Slot
//         Asynchronous GPU/CPU Wavenumber-Batch Pipelining, Backed by Accelerate CBLAS (`cblas_zgemv`, `cblas_dznrm2`).
//
import Accelerate
import Darwin
import Foundation
import Numerics

internal enum BatchedGMRES3D {
    /// Non-blocking descriptor for the next batched matrix-vector product `output = A * input`
    /// required by a `Workspace` instance. All underlying pointers remain valid and unaliased
    /// across calls until the next `begin(...)`, `stepAfterMatvec(...)`, or `deinit`.
    struct MatvecRequest {
        let activeBatchMask: UnsafeBufferPointer<Bool>
        let input: UnsafePointer<Complex128>
        let output: UnsafeMutablePointer<Complex128>
    }

    /// Reusable, zero-reallocation Right-Jacobi-preconditioned Batched GMRES(m) step-machine.
    /// Splits CPU Krylov state updates (preconditioning, DGKS 2-pass BLAS `cblas_zgemv` Arnoldi,
    /// Givens rotations, back-substitution) from batched matvec execution so two independent
    /// wavenumber-batch slots can interleave GPU matvec execution with CPU Krylov updates.
    final class Workspace {
        private enum Phase {
            case idle
            case awaitingArnoldi
            case awaitingRestartResidual
            case finished
        }

        private(set) var n: Int = 0
        private(set) var batchCount: Int = 0
        private(set) var rhsCount: Int = 0
        private(set) var sysCount: Int = 0
        private var m: Int = 0
        private var maxIter: Int = 0
        private var rtol: Float64 = 1e-6
        private var atol: Float64 = 0.0
        private var usePrecond: Bool = true

        private var phase: Phase = .idle
        private var totalIter: Int = 0
        private var cycle: Int = 0
        private var cycleSteps: Int = 0
        private var j: Int = 0

        // Stable raw buffers (zero Swift Array COW / exclusivity checks across async GPU submissions)
        private var vecCap: Int = 0
        private var sysCap: Int = 0
        private var batchCap: Int = 0
        private var vCap: Int = 0
        private var hCap: Int = 0
        private var gCap: Int = 0
        private var mSysCap: Int = 0
        private var mCap: Int = 0
        private var nCap: Int = 0

        private var xPtr: UnsafeMutablePointer<Complex128>?
        private var zPtr: UnsafeMutablePointer<Complex128>?
        private var wPtr: UnsafeMutablePointer<Complex128>?
        private var vPtr: UnsafeMutablePointer<Complex128>?
        private var hPtr: UnsafeMutablePointer<Complex128>?
        private var csPtr: UnsafeMutablePointer<Float64>?
        private var snPtr: UnsafeMutablePointer<Complex128>?
        private var gPtr: UnsafeMutablePointer<Complex128>?
        private var pTmpPtr: UnsafeMutablePointer<Complex128>?
        private var ySmPtr: UnsafeMutablePointer<Complex128>?
        private var dxPtr: UnsafeMutablePointer<Complex128>?

        private var bNormPtr: UnsafeMutablePointer<Float64>?
        private var prevRNormPtr: UnsafeMutablePointer<Float64>?
        private var tolPtr: UnsafeMutablePointer<Float64>?
        private var convergedPtr: UnsafeMutablePointer<Bool>?
        private var activeBatchMaskPtr: UnsafeMutablePointer<Bool>?
        private var activeInCyclePtr: UnsafeMutablePointer<Bool>?
        private var convergedInCyclePtr: UnsafeMutablePointer<Bool>?
        private var depthPtr: UnsafeMutablePointer<Int>?

        init() {}

        deinit {
            xPtr?.deallocate()
            zPtr?.deallocate()
            wPtr?.deallocate()
            vPtr?.deallocate()
            hPtr?.deallocate()
            csPtr?.deallocate()
            snPtr?.deallocate()
            gPtr?.deallocate()
            pTmpPtr?.deallocate()
            ySmPtr?.deallocate()
            dxPtr?.deallocate()
            bNormPtr?.deallocate()
            prevRNormPtr?.deallocate()
            tolPtr?.deallocate()
            convergedPtr?.deallocate()
            activeBatchMaskPtr?.deallocate()
            activeInCyclePtr?.deallocate()
            convergedInCyclePtr?.deallocate()
            depthPtr?.deallocate()
        }

        var solutionPointer: UnsafePointer<Complex128> {
            UnsafePointer(xPtr.unsafelyUnwrapped)
        }

        var solutionCount: Int {
            sysCount * n
        }

        func copySolution() -> Array<Complex128> {
            let total = sysCount * n
            guard total > 0, let xp = xPtr else { return [] }
            return Array(UnsafeBufferPointer(start: xp, count: total))
        }

        private func ensureBuffer<T>(_ ptr: inout UnsafeMutablePointer<T>?, currentCap: inout Int, needed: Int) {
            if needed > currentCap || ptr == nil {
                ptr?.deallocate()
                let cap = max(1, needed)
                ptr = UnsafeMutablePointer<T>.allocate(capacity: cap)
                currentCap = cap
            }
        }

        private func ensureCapacity(n: Int, batchCount: Int, rhsCount: Int, m: Int) {
            let sCnt = batchCount * rhsCount
            let totalElems = sCnt * n
            let vElems = sCnt * (m + 1) * n
            let hElems = sCnt * (m + 1) * m
            let gElems = sCnt * (m + 1)
            let mSysElems = sCnt * m

            if totalElems > vecCap || xPtr == nil {
                xPtr?.deallocate(); zPtr?.deallocate(); wPtr?.deallocate()
                let cap = max(1, totalElems)
                xPtr = .allocate(capacity: cap)
                zPtr = .allocate(capacity: cap)
                wPtr = .allocate(capacity: cap)
                vecCap = cap
            }
            ensureBuffer(&vPtr, currentCap: &vCap, needed: vElems)
            ensureBuffer(&hPtr, currentCap: &hCap, needed: hElems)
            ensureBuffer(&gPtr, currentCap: &gCap, needed: gElems)

            if mSysElems > mSysCap || csPtr == nil {
                csPtr?.deallocate(); snPtr?.deallocate()
                let cap = max(1, mSysElems)
                csPtr = .allocate(capacity: cap)
                snPtr = .allocate(capacity: cap)
                mSysCap = cap
            }
            if (m + 1) > mCap || pTmpPtr == nil {
                pTmpPtr?.deallocate(); ySmPtr?.deallocate()
                let cap = max(2, m + 1)
                pTmpPtr = .allocate(capacity: cap)
                ySmPtr = .allocate(capacity: cap)
                mCap = cap
            }
            ensureBuffer(&dxPtr, currentCap: &nCap, needed: n)

            if sCnt > sysCap || bNormPtr == nil {
                bNormPtr?.deallocate(); prevRNormPtr?.deallocate(); tolPtr?.deallocate()
                convergedPtr?.deallocate(); activeInCyclePtr?.deallocate()
                convergedInCyclePtr?.deallocate(); depthPtr?.deallocate()
                let cap = max(1, sCnt)
                bNormPtr = .allocate(capacity: cap)
                prevRNormPtr = .allocate(capacity: cap)
                tolPtr = .allocate(capacity: cap)
                convergedPtr = .allocate(capacity: cap)
                activeInCyclePtr = .allocate(capacity: cap)
                convergedInCyclePtr = .allocate(capacity: cap)
                depthPtr = .allocate(capacity: cap)
                sysCap = cap
            }
            ensureBuffer(&activeBatchMaskPtr, currentCap: &batchCap, needed: batchCount)
        }

        /// Initialize a new batched solve `A_b X_b = B_b` and prepare the first preconditioned
        /// Krylov vector `z_0 = M_b^{-1} v_0`. Returns `nil` if `B_b` is already within tolerance.
        func begin(
            count n: Int,
            batchCount: Int,
            rhsCount: Int,
            config: BEM.GMRES,
            inverseDiagonals: UnsafeBufferPointer<Complex128>,
            rhs: UnsafeBufferPointer<Complex128>
        ) -> MatvecRequest? {
            self.n = n
            self.batchCount = batchCount
            self.rhsCount = rhsCount
            self.sysCount = batchCount * rhsCount
            guard n > 0, batchCount > 0, rhsCount > 0 else {
                self.phase = .finished
                return nil
            }

            let mVal = max(1, min(config.restart, n))
            self.m = mVal
            self.maxIter = max(1, config.maxIterations)
            self.rtol = config.rtol
            self.atol = config.atol
            self.usePrecond = config.useDiagonalPreconditioner
            self.totalIter = 0
            self.cycle = 0
            self.j = 0

            ensureCapacity(n: n, batchCount: batchCount, rhsCount: rhsCount, m: mVal)

            let totalElems = sysCount * n
            let xP = xPtr.unsafelyUnwrapped
            let zP = zPtr.unsafelyUnwrapped
            let wP = wPtr.unsafelyUnwrapped
            let vP = vPtr.unsafelyUnwrapped
            let gP = gPtr.unsafelyUnwrapped
            let bNorm = bNormPtr.unsafelyUnwrapped
            let prevRNorm = prevRNormPtr.unsafelyUnwrapped
            let tol = tolPtr.unsafelyUnwrapped
            let conv = convergedPtr.unsafelyUnwrapped
            let rhsBase = rhs.baseAddress.unsafelyUnwrapped
            let invBaseAll = inverseDiagonals.baseAddress.unsafelyUnwrapped

            memset(xP, 0, totalElems * MemoryLayout<Complex128>.stride)
            memset(zP, 0, totalElems * MemoryLayout<Complex128>.stride)
            memset(wP, 0, totalElems * MemoryLayout<Complex128>.stride)

            var allConv = true
            for s in 0..<sysCount {
                let bn = cblas_dznrm2(n, OpaquePointer(rhsBase.advanced(by: s * n)), 1)
                bNorm[s] = bn
                prevRNorm[s] = bn
                let t = max(atol, rtol * bn)
                tol[s] = t
                if bn <= t {
                    conv[s] = true
                } else {
                    conv[s] = false
                    allConv = false
                }
            }

            if allConv {
                phase = .finished
                return nil
            }

            let vStrideSys = (mVal + 1) * n
            let gStrideSys = mVal + 1
            for s in 0..<sysCount where !conv[s] {
                let rNorm = bNorm[s]
                let src = rhsBase.advanced(by: s * n)
                let v0 = vP.advanced(by: s * vStrideSys)
                cblas_zcopy(n, OpaquePointer(src), 1, OpaquePointer(v0), 1)
                cblas_zdscal(n, 1.0 / rNorm, OpaquePointer(v0), 1)
                let gBase = s * gStrideSys
                for k in 0...mVal { gP[gBase + k] = .zero }
                gP[gBase] = Complex128(real: rNorm, imag: 0.0)
            }

            return startCycle(invBaseAll: invBaseAll)
        }

        /// Advance CPU Krylov state after `req.output` (`wPtr`) has been populated with `A * req.input`.
        /// Returns the next `MatvecRequest`, or `nil` when all systems in the batch have converged.
        func stepAfterMatvec(
            inverseDiagonals: UnsafeBufferPointer<Complex128>,
            rhs: UnsafeBufferPointer<Complex128>
        ) throws -> MatvecRequest? {
            let invBaseAll = inverseDiagonals.baseAddress.unsafelyUnwrapped
            let rhsBase = rhs.baseAddress.unsafelyUnwrapped

            switch phase {
            case .idle, .finished:
                return nil

            case .awaitingRestartResidual:
                let wP = wPtr.unsafelyUnwrapped
                let vP = vPtr.unsafelyUnwrapped
                let gP = gPtr.unsafelyUnwrapped
                let bNorm = bNormPtr.unsafelyUnwrapped
                let prevRNorm = prevRNormPtr.unsafelyUnwrapped
                let tol = tolPtr.unsafelyUnwrapped
                let conv = convergedPtr.unsafelyUnwrapped
                let vStrideSys = (m + 1) * n
                let gStrideSys = m + 1
                let f32FloorScale = 12.0 * Float64(Float32.ulpOfOne)
                var oneC = Complex128(real: 1.0, imag: 0.0)

                for s in 0..<sysCount where !conv[s] {
                    let base = s * n
                    let wSub = wP.advanced(by: base)
                    let rSub = rhsBase.advanced(by: base)
                    cblas_zdscal(n, -1.0, OpaquePointer(wSub), 1)
                    withUnsafePointer(to: &oneC) { oneP in
                        cblas_zaxpy(n, OpaquePointer(oneP), OpaquePointer(rSub), 1, OpaquePointer(wSub), 1)
                    }
                    let rNorm = cblas_dznrm2(n, OpaquePointer(wSub), 1)
                    if !rNorm.isFinite {
                        phase = .finished
                        throw BEM.Error.maxIterations
                    }
                    let stagnatedAtF32Floor = (cycle >= 2)
                        && (rNorm >= 0.80 * prevRNorm[s])
                        && (rNorm <= max(tol[s] * 1.25, f32FloorScale * bNorm[s]))
                    prevRNorm[s] = rNorm
                    let acceptTol = (totalIter >= maxIter) ? (tol[s] * 1.25) : tol[s]
                    if rNorm <= acceptTol || stagnatedAtF32Floor {
                        conv[s] = true
                        continue
                    }
                    let v0 = vP.advanced(by: s * vStrideSys)
                    cblas_zcopy(n, OpaquePointer(wSub), 1, OpaquePointer(v0), 1)
                    cblas_zdscal(n, 1.0 / rNorm, OpaquePointer(v0), 1)
                    let gBase = s * gStrideSys
                    for k in 0...m { gP[gBase + k] = .zero }
                    gP[gBase] = Complex128(real: rNorm, imag: 0.0)
                }

                var allConv = true
                for s in 0..<sysCount where !conv[s] { allConv = false; break }
                if allConv {
                    phase = .finished
                    return nil
                }
                if totalIter >= maxIter {
                    phase = .finished
                    throw BEM.Error.maxIterations
                }
                return startCycle(invBaseAll: invBaseAll)

            case .awaitingArnoldi:
                runArnoldiOrthogonalizationStep()
                j += 1

                if j < cycleSteps, let nextReq = prepareArnoldiMatvec(invBaseAll: invBaseAll) {
                    return nextReq
                }

                runBackSubstitution(invBaseAll: invBaseAll)

                let conv = convergedPtr.unsafelyUnwrapped
                cycle += 1
                let maskP = activeBatchMaskPtr.unsafelyUnwrapped
                var anyUnconv = false
                for b in 0..<batchCount {
                    var bUnconv = false
                    for c in 0..<rhsCount where !conv[b * rhsCount + c] {
                        bUnconv = true
                        break
                    }
                    maskP[b] = bUnconv
                    if bUnconv { anyUnconv = true }
                }
                if !anyUnconv {
                    phase = .finished
                    return nil
                }
                phase = .awaitingRestartResidual
                return MatvecRequest(
                    activeBatchMask: UnsafeBufferPointer(start: maskP, count: batchCount),
                    input: UnsafePointer(xPtr.unsafelyUnwrapped),
                    output: wPtr.unsafelyUnwrapped
                )
            }
        }

        private func startCycle(invBaseAll: UnsafePointer<Complex128>) -> MatvecRequest? {
            let conv = convergedPtr.unsafelyUnwrapped
            let actCyc = activeInCyclePtr.unsafelyUnwrapped
            let convCyc = convergedInCyclePtr.unsafelyUnwrapped
            let dep = depthPtr.unsafelyUnwrapped
            for s in 0..<sysCount {
                actCyc[s] = !conv[s]
                convCyc[s] = false
                dep[s] = 0
            }
            cycleSteps = min(m, maxIter - totalIter)
            j = 0
            if cycleSteps <= 0 {
                phase = .finished
                return nil
            }
            return prepareArnoldiMatvec(invBaseAll: invBaseAll)
        }

        private func prepareArnoldiMatvec(invBaseAll: UnsafePointer<Complex128>) -> MatvecRequest? {
            let actCyc = activeInCyclePtr.unsafelyUnwrapped
            let convCyc = convergedInCyclePtr.unsafelyUnwrapped
            let maskP = activeBatchMaskPtr.unsafelyUnwrapped
            var anyActive = false

            for b in 0..<batchCount {
                var bActive = false
                for c in 0..<rhsCount {
                    let s = b * rhsCount + c
                    if actCyc[s] && !convCyc[s] {
                        bActive = true
                        break
                    }
                }
                maskP[b] = bActive
                if bActive { anyActive = true }
            }
            guard anyActive else { return nil }

            totalIter += 1
            let zP = zPtr.unsafelyUnwrapped
            let vP = vPtr.unsafelyUnwrapped
            let vStrideSys = (m + 1) * n

            for b in 0..<batchCount where maskP[b] {
                let invB = invBaseAll.advanced(by: b * n)
                for c in 0..<rhsCount {
                    let s = b * rhsCount + c
                    let zSub = zP.advanced(by: s * n)
                    if actCyc[s] && !convCyc[s] {
                        let vj = vP.advanced(by: s * vStrideSys + j * n)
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

            phase = .awaitingArnoldi
            return MatvecRequest(
                activeBatchMask: UnsafeBufferPointer(start: maskP, count: batchCount),
                input: UnsafePointer(zP),
                output: wPtr.unsafelyUnwrapped
            )
        }

        private func runArnoldiOrthogonalizationStep() {
            let wP = wPtr.unsafelyUnwrapped
            let vP = vPtr.unsafelyUnwrapped
            let hP = hPtr.unsafelyUnwrapped
            let cs = csPtr.unsafelyUnwrapped
            let sn = snPtr.unsafelyUnwrapped
            let gP = gPtr.unsafelyUnwrapped
            let pTmp = pTmpPtr.unsafelyUnwrapped
            let tol = tolPtr.unsafelyUnwrapped
            let actCyc = activeInCyclePtr.unsafelyUnwrapped
            let convCyc = convergedInCyclePtr.unsafelyUnwrapped
            let dep = depthPtr.unsafelyUnwrapped

            let vStrideSys = (m + 1) * n
            let hStrideSys = (m + 1) * m
            let gStrideSys = m + 1
            let colsJ = j + 1

            var oneC = Complex128(real: 1.0, imag: 0.0)
            var negOneC = Complex128(real: -1.0, imag: 0.0)
            var zeroC = Complex128.zero

            withUnsafePointer(to: &oneC) { oneP in
                withUnsafePointer(to: &negOneC) { negP in
                    withUnsafePointer(to: &zeroC) { zeroP in
                        for s in 0..<sysCount where actCyc[s] && !convCyc[s] {
                            let wSub = wP.advanced(by: s * n)
                            let vSys = vP.advanced(by: s * vStrideSys)
                            let hCol = hP.advanced(by: s * hStrideSys + j * (m + 1))

                            for i in 0...colsJ { hCol[i] = .zero }

                            for _ in 0..<2 {
                                cblas_zgemv(CblasColMajor, CblasConjTrans,
                                            n, colsJ,
                                            OpaquePointer(oneP),
                                            OpaquePointer(vSys), n,
                                            OpaquePointer(wSub), 1,
                                            OpaquePointer(zeroP),
                                            OpaquePointer(pTmp), 1)
                                cblas_zgemv(CblasColMajor, CblasNoTrans,
                                            n, colsJ,
                                            OpaquePointer(negP),
                                            OpaquePointer(vSys), n,
                                            OpaquePointer(pTmp), 1,
                                            OpaquePointer(oneP),
                                            OpaquePointer(wSub), 1)
                                for i in 0..<colsJ {
                                    hCol[i] = hCol[i] + pTmp[i]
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
                                    let phaseVal = a / aMag
                                    sVal = phaseVal * (hNext / hypotVal)
                                    hCol[j] = phaseVal * hypotVal
                                }
                            }
                            hCol[j + 1] = .zero
                            cs[csBase + j] = cVal
                            sn[snBase + j] = sVal

                            let gBase = s * gStrideSys
                            let gj = gP[gBase + j]
                            gP[gBase + j]     = gj * cVal
                            gP[gBase + j + 1] = -(sVal.conj * gj)

                            dep[s] = j + 1
                            if gP[gBase + j + 1].magnitude <= tol[s] || hNext <= 1e-300 {
                                convCyc[s] = true
                            }
                        }
                    }
                }
            }
        }

        private func runBackSubstitution(invBaseAll: UnsafePointer<Complex128>) {
            let xP = xPtr.unsafelyUnwrapped
            let vP = vPtr.unsafelyUnwrapped
            let hP = hPtr.unsafelyUnwrapped
            let gP = gPtr.unsafelyUnwrapped
            let ySm = ySmPtr.unsafelyUnwrapped
            let dx = dxPtr.unsafelyUnwrapped
            let actCyc = activeInCyclePtr.unsafelyUnwrapped
            let dep = depthPtr.unsafelyUnwrapped

            let vStrideSys = (m + 1) * n
            let hStrideSys = (m + 1) * m
            let gStrideSys = m + 1
            var oneC = Complex128(real: 1.0, imag: 0.0)
            var zeroC = Complex128.zero

            withUnsafePointer(to: &oneC) { oneP in
                withUnsafePointer(to: &zeroC) { zeroP in
                    for b in 0..<batchCount {
                        let invB = invBaseAll.advanced(by: b * n)
                        for c in 0..<rhsCount {
                            let s = b * rhsCount + c
                            let d = dep[s]
                            guard actCyc[s], d > 0 else { continue }

                            let hSys = hP.advanced(by: s * hStrideSys)
                            let gBase = s * gStrideSys
                            for i in stride(from: d - 1, through: 0, by: -1) {
                                var sum = gP[gBase + i]
                                for col in (i + 1)..<d {
                                    sum = sum - hSys[col * (m + 1) + i] * ySm[col]
                                }
                                let hii = hSys[i * (m + 1) + i]
                                ySm[i] = hii.magnitudeSquared > 1e-300 ? (sum / hii) : .zero
                            }

                            let vSys = vP.advanced(by: s * vStrideSys)
                            let xSub = xP.advanced(by: s * n)
                            cblas_zgemv(CblasColMajor, CblasNoTrans,
                                        n, d,
                                        OpaquePointer(oneP),
                                        OpaquePointer(vSys), n,
                                        OpaquePointer(ySm), 1,
                                        OpaquePointer(zeroP),
                                        OpaquePointer(dx), 1)
                            if usePrecond {
                                for i in 0..<n { xSub[i] = xSub[i] + invB[i] * dx[i] }
                            } else {
                                cblas_zaxpy(n, OpaquePointer(oneP), OpaquePointer(dx), 1, OpaquePointer(xSub), 1)
                            }
                        }
                    }
                }
            }
        }
    }

    /// Solve `batchCount` independent `n × n` linear systems `A_b X_b = B_b` (`X_b, B_b` of shape `n × rhsCount`)
    /// simultaneously in lockstep Krylov iterations, invoking `applyBatchMultiply` per Arnoldi step.
    static func solveBatch(
        count n: Int,
        batchCount: Int,
        rhsCount: Int,
        config: BEM.GMRES,
        inverseDiagonals: UnsafeBufferPointer<Complex128>,
        rhs: UnsafeBufferPointer<Complex128>,
        workspace: Workspace? = nil,
        applyBatchMultiply: (_ activeBatchMask: UnsafeBufferPointer<Bool>,
                             _ x: UnsafePointer<Complex128>,
                             _ y: UnsafeMutablePointer<Complex128>) -> Void
    ) throws -> Array<Complex128> {
        guard n > 0, batchCount > 0, rhsCount > 0 else { return [] }
        let ws = workspace ?? Workspace()
        var reqOpt = ws.begin(
            count: n,
            batchCount: batchCount,
            rhsCount: rhsCount,
            config: config,
            inverseDiagonals: inverseDiagonals,
            rhs: rhs
        )
        while let req = reqOpt {
            applyBatchMultiply(req.activeBatchMask, req.input, req.output)
            reqOpt = try ws.stepAfterMatvec(inverseDiagonals: inverseDiagonals, rhs: rhs)
        }
        return ws.copySolution()
    }
}

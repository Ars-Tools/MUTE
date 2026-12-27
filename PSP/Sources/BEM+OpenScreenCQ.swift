//
//  BEM+OpenScreenCQ.swift
//  MUTE — Instrument-Agnostic Finite-Baffle Volume-Acceleration Source, Reusable Multi-Frequency
//         Boundary Sweeper, Batched/SIMD Laplace-Shifted CQ-BEM Open-Screen FIR Synthesizer (`H_dir` / `H_refl` Split),
//         and Lock-Free Zero-Latency Dual-Path MIMO Convolver (`DSP.DualPathMIMOConvolver`).
//
import Accelerate
import Acoustica
import Darwin
import Dispatch
import DSP
import Foundation
import Metal
import Numerics
import simd

extension BEM {
    /// Instrument-agnostic SI volume-acceleration acoustic source (`Pa / (m^3/s^2)` = `kg/m^4`)
    /// with causal minimum-phase transition from a low-frequency dipole (`|k| * a_baffle << 1`)
    /// to a high-frequency monopole (`|k| * a_baffle >> 1`).
    ///
    /// Setting `baffleRadius == 0` yields an exact free-space monopole `p = rho_0 * exp(i k r) / (4 pi r)`.
    /// All poles lie strictly in the lower half-plane `Im(k) < 0` (`k = -i k_b`), guaranteeing strict causality
    /// under Laplace-shifted CQ-BEM (`Im(k) >= 0`).
    public struct BaffledVolumeSource3D: Sendable, Hashable {
        public var position: SIMD3<Float64>
        public var baffleNormal: SIMD3<Float64>
        public var baffleRadius: Float64
        public var airDensity: Float64

        public init(position: SIMD3<Float64>,
                    baffleNormal: SIMD3<Float64> = SIMD3(0, 0, 1),
                    baffleRadius: Float64 = 0.0,
                    airDensity: Float64 = 1.204) {
            self.position = position
            let nLen = simd.length(baffleNormal)
            self.baffleNormal = nLen > 1e-12 ? (baffleNormal / nLen) : SIMD3(0, 0, 1)
            self.baffleRadius = max(0.0, baffleRadius)
            self.airDensity = max(1e-6, airDensity)
        }

        /// Evaluate incident pressure `p_inc(x)` and outward normal derivative `∂p_inc/∂n(x)`
        /// for complex wavenumber `k = k_r + i k_i` (`k_r >= 0, k_i >= 0`).
        public func evaluate(at x: SIMD3<Float64>,
                             normal nx: SIMD3<Float64>,
                             wavenumber k: Complex128) -> (pressure: Complex128, normalDerivative: Complex128) {
            let d = x - position
            let r2 = simd.length_squared(d)
            guard r2 > 1e-24 else { return (.zero, .zero) }
            let r = r2.squareRoot()
            let invR2 = 1.0 / r2

            let zRe = k.real * r
            let zIm = k.imag * r
            let damp = (k.imag == 0.0) ? 1.0 : exp(-zIm)
            let amp = airDensity * damp / (4.0 * .pi * r)
            let G = Complex128(real: cos(zRe) * amp, imag: sin(zRe) * amp)

            let oneMinusIZ = Complex128(real: 1.0 + zIm, imag: -zRe)
            let dDotNx = simd.dot(d, nx)
            let dGdn = G * oneMinusIZ * Complex128(real: -dDotNx * invR2, imag: 0)

            guard baffleRadius > 1e-6 else {
                return (G, dGdn)
            }

            // Causal minimum-phase transition weights (poles at k = -i * k_b, strictly in Im(k) < 0):
            //   w_m(k) = k / (k + i k_b),   w_d(k) = (i k_b / (k + i k_b))^2
            let aDip = 0.40 * baffleRadius
            let kb = 1.0 / aDip
            let denom = Complex128(real: k.real, imag: k.imag + kb)
            let wMono = k / denom
            let ikbOverDenom = Complex128(real: 0, imag: kb) / denom
            let wDip = ikbOverDenom * ikbOverDenom

            let dDotNs = simd.dot(d, baffleNormal)
            let pDip = G * oneMinusIZ * Complex128(real: aDip * dDotNs * invR2, imag: 0)

            let z = Complex128(real: zRe, imag: zIm)
            let z2 = z * z
            let poly = Complex128(real: 3.0 + 3.0 * zIm - z2.real, imag: -3.0 * zRe - z2.imag)
            let nxDotNs = simd.dot(nx, baffleNormal)
            let geom = (dDotNx * dDotNs) * invR2
            let bracket = oneMinusIZ * Complex128(real: nxDotNs, imag: 0) - poly * Complex128(real: geom, imag: 0)
            let dDipDn = G * bracket * Complex128(real: aDip * invR2, imag: 0)

            let pTotal = wMono * G + wDip * pDip
            let qTotal = wMono * dGdn + wDip * dDipDn
            return (pTotal, qTotal)
        }

        /// Evaluate incident pressure `p_inc(x)` alone at receiver `x`.
        public func pressure(at x: SIMD3<Float64>, wavenumber k: Complex128) -> Complex128 {
            evaluate(at: x, normal: .zero, wavenumber: k).pressure
        }
    }

    /// Reusable multi-frequency open-screen / closed-boundary BEM workspace that builds element geometry
    /// and Metal 4 GPU buffers ONCE and rebinds or sweeps across frequency batches with zero per-bin GPU reallocations.
    public final class PreparedBoundary3D<Solver: BEM.SolverStrategy>: @unchecked Sendable {
        public let mesh: Geometry3D.Mesh
        private var indirectInstance: BEM.Indirect3D<Solver>?
        private var directInstance: BEM.Direct3D<Solver>?
        internal let solverTemplate: Solver
        internal let sweepLock = NSLock()
        internal var sweepMetalEngine: MetalBEM3DEngine?

        public init(mesh: Geometry3D.Mesh, solver: Solver) {
            self.mesh = mesh
            self.solverTemplate = solver
        }

        /// Bind or rebind an Indirect 3D BEM solver to complex wavenumber `k`, reusing GPU buffers & element geometry.
        public func indirect(wavenumber k: Complex128,
                             condition: BEM.BoundaryCondition = .rigid,
                             options: BEM.IndirectOptions = .init(formulation: .doubleLayer)) throws -> BEM.Indirect3D<Solver> {
            if let existing = indirectInstance {
                let rebound = try existing.rebind(wavenumber: k, solver: solverTemplate)
                indirectInstance = rebound
                return rebound
            }
            let created = try BEM.Indirect3D<Solver>(wavenumber: k,
                                                     mesh: mesh,
                                                     condition: condition,
                                                     options: options,
                                                     solver: solverTemplate)
            indirectInstance = created
            return created
        }

        /// Bind or rebind a Direct 3D BEM solver to complex wavenumber `k`, reusing GPU buffers & element geometry.
        public func direct(wavenumber k: Complex128,
                           condition: BEM.BoundaryCondition = .rigid,
                           options: BEM.DirectOptions = .init(formulation: .burtonMiller)) throws -> BEM.Direct3D<Solver> {
            if let existing = directInstance {
                let rebound = try existing.rebind(wavenumber: k, solver: solverTemplate)
                directInstance = rebound
                return rebound
            }
            let created = try BEM.Direct3D<Solver>(wavenumber: k,
                                                   mesh: mesh,
                                                   condition: condition,
                                                   options: options,
                                                   solver: solverTemplate)
            directInstance = created
            return created
        }
    }

    /// Result of a multi-frequency Laplace-shifted CQ-BEM synthesis on an arbitrary 3D open screen:
    /// separated causal time-domain FIR pairs `(hDirect, hReflect)` of shape `[zoneCount][micCount][firLength]`
    /// (flattened row-major as `((z * micCount + m) * firLength + n)`), plus shared phase advance `advanceSeconds`.
    public struct OpenScreenCQResult: Sendable {
        public let zoneCount: Int
        public let micCount: Int
        public let firLength: Int
        public let sampleRate: Float64
        public let advanceSeconds: Float64
        public let laplaceDamping: Float64
        /// Direct wave + diffraction/shadow occlusion component `H_dir` (always active).
        public let hDirect: Array<Float64>
        /// Inner-face specular reflection component `H_refl` (modulated in real time by `reflectivity` & `surfaceBrightness`).
        public let hReflect: Array<Float64>

        public init(zoneCount: Int,
                    micCount: Int,
                    firLength: Int,
                    sampleRate: Float64,
                    advanceSeconds: Float64,
                    laplaceDamping: Float64,
                    hDirect: Array<Float64>,
                    hReflect: Array<Float64>) {
            self.zoneCount = zoneCount
            self.micCount = micCount
            self.firLength = firLength
            self.sampleRate = sampleRate
            self.advanceSeconds = advanceSeconds
            self.laplaceDamping = laplaceDamping
            self.hDirect = hDirect
            self.hReflect = hReflect
        }

        @inlinable
        public func directFIR(zone: Int, mic: Int) -> ArraySlice<Float64> {
            let base = (zone * micCount + mic) * firLength
            return hDirect[base..<(base + firLength)]
        }

        @inlinable
        public func reflectFIR(zone: Int, mic: Int) -> ArraySlice<Float64> {
            let base = (zone * micCount + mic) * firLength
            return hReflect[base..<(base + firLength)]
        }
    }

    /// Synthesize causal, separated `(H_dir, H_refl)` FIR filters for an arbitrary 3D zero-thickness rigid open screen
    /// (`Geometry3D.Mesh` with outward/shadow normals `+n` and reflective inner faces `-n`) via multi-wavenumber
    /// batched Laplace-shifted CQ-BEM (`PreparedBoundary3D.solveIndirectSweep`) and NEON-SIMD 7-point Dunavant
    /// split scattered-field evaluation (`psp_indirect_bem_3d_evaluate_split_3d`).
    ///
    /// - Parameters:
    ///   - screen: 3D open-screen triangle mesh (normals `+n` point toward the shadow/outer side; `-n` is the inner reflective face).
    ///   - sources: Volume-acceleration emitters (`Z` zones, up to `MIMOConvolver.maxInputs` = 64 for real-time convolution).
    ///   - receivers: Receiver 3D coordinates (`M` mics, up to `MIMOConvolver.maxOutputs` = 32 for real-time convolution).
    ///   - sampleRate: Audio sample rate [Hz].
    ///   - firLength: Power-of-two FIR length in `[64, 65536]` (default `512`).
    ///   - speedOfSound: Speed of sound `c_0` [m/s].
    ///   - advanceSeconds: Optional phase advance subtracted from all paths; `nil` auto-aligns `minDist / c_0 - 8 / fs`.
    ///   - laplaceDamping: Laplace contour shift `σ` [1/s]; `nil` picks `1.5 / (firLength / sampleRate)`.
    ///   - maxFrequencyHz: Optional upper frequency ceiling for BEM solve (defaults to Nyquist `0.5 * sampleRate`).
    ///   - options: Indirect BEM options (defaults to `.doubleLayer` with `.outwardFromDomain`).
    ///   - solver: Any `BEM.SolverStrategy` (`.gmres`, `.hybrid`, `.cpu()`, `.metal()`, `.lu`).
    public static func synthesizeOpenScreenCQ<Solver: BEM.SolverStrategy>(
        screen: Geometry3D.Mesh,
        sources: Array<BaffledVolumeSource3D>,
        receivers: Array<SIMD3<Float64>>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int = 512,
        speedOfSound: Float64 = 343.0,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        options: BEM.IndirectOptions = .init(formulation: .doubleLayer, normalOrientation: .outwardFromDomain),
        solver: Solver
    ) throws -> OpenScreenCQResult {
        precondition(!sources.isEmpty && !receivers.isEmpty)
        precondition(firLength >= MIMOConvolver.minFIRLength
                     && firLength <= MIMOConvolver.maxSupportedFIRLength
                     && (firLength & (firLength - 1)) == 0)

        let zCount = sources.count
        let mCount = receivers.count
        let c0 = max(1.0, speedOfSound)
        let T = Float64(firLength) / sampleRate
        let sigma = laplaceDamping ?? (1.5 / T)

        let advance: Float64
        if let advanceSeconds {
            advance = max(0.0, advanceSeconds)
        } else {
            var minDist = Float64.infinity
            for s in sources {
                for r in receivers {
                    minDist = min(minDist, simd.distance(s.position, r))
                }
            }
            advance = max(0.0, minDist / c0 - 8.0 / sampleRate)
        }

        let nBins = firLength / 2 + 1
        let fNyq = 0.5 * sampleRate
        let maxFreq = min(fNyq, maxFrequencyHz ?? fNyq)
        let fAALo = 0.85 * maxFreq
        let df = sampleRate / Float64(firLength)

        // Convert screen triangles ONCE into `PSPDirectBEMElement3D`
        let kDummy = Complex128(real: 0.0, imag: max(sigma / c0, 1e-6))
        let (elements, _) = buildElements3D(
            wavenumber: kDummy,
            boundaries: screen.triangles.lazy.map { ($0, BEM.BoundaryCondition.rigid) },
            normalOrientation: options.normalOrientation,
            quadrature: options.quadrature,
            beta: 1,
            gpuTolerance: solver.gpuTolerance
        )
        let nElem = elements.count

        @inline(__always)
        func smoothstep(_ edge0: Float64, _ edge1: Float64, _ x: Float64) -> Float64 {
            let t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
            return t * t * (3.0 - 2.0 * t)
        }

        // Coordinate-free inner-vs-shadow separation weight wInner[(z * mCount + m) * nElem + j]:
        // 1 only when BOTH source z and receiver m lie on the inner (-n) reflective face of panel j;
        // 0 on the outer (+n) shadow side so destructive interference p_inc + p_scat stays 100% in H_dir.
        var wInner = Array<Float64>(repeating: 0.0, count: zCount * mCount * nElem)
        var maxScatDist = Array<Float64>(repeating: 0.0, count: zCount * mCount)
        for z in 0..<zCount {
            let xs = sources[z].position
            for m in 0..<mCount {
                let xm = receivers[m]
                var maxR = simd.distance(xs, xm)
                for j in 0..<nElem {
                    let cj = elements[j].centroid
                    let nj = elements[j].normal
                    let relS = xs - cj
                    let relM = xm - cj
                    let rS = max(1e-3, simd.length(relS))
                    let rM = max(1e-3, simd.length(relM))
                    maxR = max(maxR, rS + rM)
                    let cosS = simd.dot(relS, nj) / rS
                    let cosM = simd.dot(relM, nj) / rM
                    if cosS < 0.0 && cosM < 0.0 {
                        wInner[(z * mCount + m) * nElem + j] = smoothstep(0.005, 0.08, (-cosS) * (-cosM))
                    }
                }
                maxScatDist[z * mCount + m] = maxR
            }
        }

        // Identify active frequency bins (`aaWin > 0`) for batched multi-wavenumber sweep
        var activeBins = Array<Int>()
        var activeAAWins = Array<Float64>()
        var activeKs = Array<Complex128>()
        activeBins.reserveCapacity(nBins)
        activeAAWins.reserveCapacity(nBins)
        activeKs.reserveCapacity(nBins)

        for b in 0..<nBins {
            let freq = Float64(b) * df
            let aaWin: Float64
            if b == nBins - 1 || freq >= maxFreq {
                aaWin = 0.0
            } else if freq > fAALo {
                aaWin = 0.5 * (1.0 + cos(.pi * (freq - fAALo) / (maxFreq - fAALo)))
            } else {
                aaWin = 1.0
            }
            if aaWin <= 0.0 { continue }

            let omega = 2.0 * .pi * freq
            activeBins.append(b)
            activeAAWins.append(aaWin)
            activeKs.append(Complex128(real: omega / c0, imag: sigma / c0))
        }

        let sweepSolutions: Array<BEM.Indirect3D<Solver>.Solution>
        if nElem > 0 && !activeKs.isEmpty {
            let prepared = PreparedBoundary3D(mesh: screen, solver: solver)
            sweepSolutions = try prepared.solveIndirectSweep(
                wavenumbers: activeKs,
                rhsCount: zCount,
                condition: .rigid,
                options: options,
                batchSize: 16
            ) { k, z, x, n in
                sources[z].evaluate(at: x, normal: n, wavenumber: k)
            }
        } else {
            sweepSolutions = []
        }

        // Frequency-domain spectra [z][m][nBins] assembled in parallel via NEON-SIMD `psp_indirect_bem_3d_evaluate_split_3d`
        var specDir = Array<Complex128>(repeating: .zero, count: zCount * mCount * nBins)
        var specRefl = Array<Complex128>(repeating: .zero, count: zCount * mCount * nBins)

        if !activeBins.isEmpty {
            let binsSnap = activeBins
            let winsSnap = activeAAWins
            let ksSnap = activeKs
            let activeCount = binsSnap.count
            let expSigmaAdv = exp(sigma * advance)

            specDir.withUnsafeMutableBufferPointer { dirAllBuf in
                specRefl.withUnsafeMutableBufferPointer { reflAllBuf in
                    elements.withUnsafeBufferPointer { elBuf in
                        receivers.withUnsafeBufferPointer { recBuf in
                            wInner.withUnsafeBufferPointer { wBuf in
                                nonisolated(unsafe) let dirBase = dirAllBuf.baseAddress.unsafelyUnwrapped
                                nonisolated(unsafe) let reflBase = reflAllBuf.baseAddress.unsafelyUnwrapped
                                nonisolated(unsafe) let elPtr = elBuf.baseAddress
                                nonisolated(unsafe) let recPtr = recBuf.baseAddress.unsafelyUnwrapped
                                nonisolated(unsafe) let wPtr = wBuf.baseAddress

                                DispatchQueue.concurrentPerform(iterations: activeCount) { aIdx in
                                    let b = binsSnap[aIdx]
                                    let aaWin = winsSnap[aIdx]
                                    let k = ksSnap[aIdx]
                                    let omega = 2.0 * .pi * Float64(b) * df

                                    let advScale = aaWin * expSigmaAdv
                                    let advPhase = -omega * advance
                                    let phaseShift = Complex128(real: advScale * cos(advPhase), imag: advScale * sin(advPhase))

                                    var pScatDir = Array<Complex128>(repeating: .zero, count: mCount * zCount)
                                    var pScatRefl = Array<Complex128>(repeating: .zero, count: mCount * zCount)

                                    if nElem > 0, let elValid = elPtr, let wValid = wPtr {
                                        let sol = sweepSolutions[aIdx]
                                        let kC = PSPDirectBEMComplex(re: k.real, im: k.imag)
                                        sol.density.withUnsafeBufferPointer { densBuf in
                                            pScatDir.withUnsafeMutableBufferPointer { sdBuf in
                                                pScatRefl.withUnsafeMutableBufferPointer { srBuf in
                                                    densBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(
                                                        to: PSPDirectBEMComplex.self, capacity: nElem * zCount
                                                    ) { densPtr in
                                                        sdBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(
                                                            to: PSPDirectBEMComplex.self, capacity: mCount * zCount
                                                        ) { sdPtr in
                                                            srBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(
                                                                to: PSPDirectBEMComplex.self, capacity: mCount * zCount
                                                            ) { srPtr in
                                                                psp_indirect_bem_3d_evaluate_split_3d(
                                                                    elValid, nElem, kC,
                                                                    densPtr, zCount,
                                                                    recPtr, mCount,
                                                                    wValid, sdPtr, srPtr
                                                                )
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    for z in 0..<zCount {
                                        for m in 0..<mCount {
                                            let pInc = sources[z].pressure(at: receivers[m], wavenumber: k)
                                            let pair = z * mCount + m
                                            let outIdx = pair * nBins + b
                                            var hD = (pInc + pScatDir[pair]) * phaseShift
                                            var hR = pScatRefl[pair] * phaseShift
                                            if b == 0 {
                                                hD = Complex128(real: hD.real, imag: 0.0)
                                                hR = Complex128(real: hR.real, imag: 0.0)
                                            }
                                            dirBase[outIdx] = hD
                                            reflBase[outIdx] = hR
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Inverse real FFT + Laplace un-weighting exp(+sigma * n / fs) / N_FFT
        let log2n = vDSP_Length(Int(round(log2(Float64(firLength)))))
        guard let fftSetup = vDSP_create_fftsetupD(log2n, FFTRadix(kFFTRadix2)) else {
            throw BEM.Error.internalError
        }
        defer { vDSP_destroy_fftsetupD(fftSetup) }

        let halfN = firLength / 2
        var unweight = Array<Float64>(repeating: 0.0, count: firLength)
        let invN = 1.0 / Float64(firLength)
        for n in 0..<firLength {
            unweight[n] = exp(sigma * Float64(n) / sampleRate) * invN
        }

        var hDirOut = Array<Float64>(repeating: 0.0, count: zCount * mCount * firLength)
        var hReflOut = Array<Float64>(repeating: 0.0, count: zCount * mCount * firLength)
        var splitRe = Array<Float64>(repeating: 0.0, count: halfN)
        var splitIm = Array<Float64>(repeating: 0.0, count: halfN)
        var timeBuf = Array<Float64>(repeating: 0.0, count: firLength)

        func synthesizeFIR(from spectrum: Array<Complex128>,
                           pairIdx: Int,
                           nGuardEnd: Int,
                           tailStart: Int,
                           tailEnd: Int,
                           into dest: inout Array<Float64>) {
            let sBase = pairIdx * nBins
            splitRe[0] = spectrum[sBase].real
            splitIm[0] = spectrum[sBase + halfN].real
            for b in 1..<halfN {
                let h = spectrum[sBase + b]
                splitRe[b] = h.real
                splitIm[b] = -h.imag // conj(H[b]) for e^{-iωt} delay convention
            }
            splitRe.withUnsafeMutableBufferPointer { reBuf in
                splitIm.withUnsafeMutableBufferPointer { imBuf in
                    var split = DSPDoubleSplitComplex(realp: reBuf.baseAddress.unsafelyUnwrapped,
                                                      imagp: imBuf.baseAddress.unsafelyUnwrapped)
                    vDSP_fft_zripD(fftSetup, &split, 1, log2n, FFTDirection(kFFTDirection_Inverse))
                    timeBuf.withUnsafeMutableBufferPointer { tBuf in
                        tBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: DSPDoubleComplex.self, capacity: halfN) { cPtr in
                            vDSP_ztocD(&split, 1, cPtr, 2, vDSP_Length(halfN))
                        }
                    }
                }
            }
            let dBase = pairIdx * firLength
            for n in 0..<firLength {
                dest[dBase + n] = timeBuf[n] * unweight[n]
            }

            // 1) Fermat causal silence ahead of compact anti-aliasing mainlobe (t < r_min / c_0)
            if nGuardEnd > 0 {
                let fadeStart = max(0, nGuardEnd - 3)
                let clearCount = min(fadeStart, firLength)
                for n in 0..<clearCount { dest[dBase + n] = 0.0 }
                let fadeLen = max(1, nGuardEnd - fadeStart)
                for k in 0..<fadeLen where (fadeStart + k) < firLength {
                    let w = 0.5 * (1.0 - cos(.pi * Float64(k) / Float64(fadeLen)))
                    dest[dBase + fadeStart + k] *= w
                }
            }

            // 2) Smooth 3D Huygens open-space tail completion taper
            if tailStart < firLength {
                let fadeLen = max(1, tailEnd - tailStart)
                for n in tailStart..<min(tailEnd, firLength) {
                    let u = Float64(n - tailStart) / Float64(fadeLen)
                    dest[dBase + n] *= 0.5 * (1.0 + cos(.pi * u))
                }
                if tailEnd < firLength {
                    for n in tailEnd..<firLength { dest[dBase + n] = 0.0 }
                }
            }
        }

        for z in 0..<zCount {
            for m in 0..<mCount {
                let pair = z * mCount + m
                let rFirst = simd.distance(sources[z].position, receivers[m])
                let nArrival = (rFirst / c0 - advance) * sampleRate
                let nGuardEnd = Int(floor(max(0.0, nArrival - 6.0)))
                let nLastScat = (maxScatDist[pair] / c0 - advance) * sampleRate
                let tailEnd = min(firLength, max(nGuardEnd + 16, Int(ceil(nLastScat + 0.0075 * sampleRate))))
                let tailStart = max(0, min(tailEnd - 8, Int(ceil(nLastScat + 0.0045 * sampleRate))))

                synthesizeFIR(from: specDir, pairIdx: pair, nGuardEnd: nGuardEnd, tailStart: tailStart, tailEnd: tailEnd, into: &hDirOut)
                synthesizeFIR(from: specRefl, pairIdx: pair, nGuardEnd: nGuardEnd, tailStart: tailStart, tailEnd: tailEnd, into: &hReflOut)
            }
        }

        return OpenScreenCQResult(zoneCount: zCount,
                                  micCount: mCount,
                                  firLength: firLength,
                                  sampleRate: sampleRate,
                                  advanceSeconds: advance,
                                  laplaceDamping: sigma,
                                  hDirect: hDirOut,
                                  hReflect: hReflOut)
    }

    /// Lock-free, 100% RT-safe zero-latency dual-path partitioned MIMO convolver (`DSP.DualPathMIMOConvolver`,
    /// up to `64` zones × `32` mics, zero audio-thread allocations/locks/exclusivity checks) for separated
    /// `(H_dir, H_refl)` open-screen CQ-BEM FIRs with real-time `reflectivity` & `surfaceBrightness` modulation
    /// and clickless C1 raised-cosine crossfade when new FIRs are staged from a background solver thread.
    public final class OpenScreenConvolver: @unchecked Sendable {
        public static let maxZones: Int = MIMOConvolver.maxInputs
        public static let maxMics: Int = MIMOConvolver.maxOutputs

        public let convolver: DualPathMIMOConvolver
        public let zoneCount: Int
        public let micCount: Int
        public let sampleRate: Float64

        /// Map physical inner-screen `(reflectivity, surfaceBrightness)` to `DualPathMIMOConvolver`
        /// `(gain, shelfPole, highShelfGain)` parameters:
        /// - `surfaceBrightness == 0.0` (matte): 1-pole lowpass above `1.8 kHz` (`highShelfGain == 0`).
        /// - `0.0 < surfaceBrightness < 1.0`: smooth 1-pole high-shelf (`fc = 1.8 + 14.0 * b kHz`, `hf = b^2`).
        /// - `surfaceBrightness >= 1.0` (bright lacquer): flat full-bandwidth pass-through (`pole = 0`, `hf = 1`).
        @inlinable
        public static func auxiliaryParameters(
            reflectivity: Float64,
            surfaceBrightness: Float64,
            sampleRate: Float64
        ) -> (gain: Float64, shelfPole: Float64, highShelfGain: Float64) {
            let gain = reflectivity.isFinite ? min(max(reflectivity, 0.0), 1.5) : 0.0
            let b = surfaceBrightness.isFinite ? min(max(surfaceBrightness, 0.0), 1.0) : 0.85
            if b >= 1.0 {
                return (gain, 0.0, 1.0)
            }
            let fs = sampleRate.isFinite ? max(8_000.0, sampleRate) : 48_000.0
            let cutoffHz = 1_800.0 + 14_000.0 * b
            let pole = DualPathMIMOConvolver.shelfPole(cutoffHz: cutoffHz, sampleRate: fs)
            return (gain, pole, b * b)
        }

        public init?(result: OpenScreenCQResult,
                     reflectivity: Float64 = 1.0,
                     surfaceBrightness: Float64 = 0.85,
                     crossfadeSamples: Int = 256,
                     maxFIRLength: Int? = nil) {
            guard result.sampleRate.isFinite, result.sampleRate > 0 else { return nil }
            let resolvedMaxFIR = max(result.firLength, maxFIRLength ?? result.firLength)
            let slew = max(32, min(256, Int(round(0.004 * result.sampleRate))))
            let aux = Self.auxiliaryParameters(reflectivity: reflectivity,
                                               surfaceBrightness: surfaceBrightness,
                                               sampleRate: result.sampleRate)
            guard let dual = DualPathMIMOConvolver(
                inputCount: result.zoneCount,
                outputCount: result.micCount,
                directIRs: result.hDirect,
                auxiliaryIRs: result.hReflect,
                firLength: result.firLength,
                maxFIRLength: resolvedMaxFIR,
                crossfadeSamples: max(0, crossfadeSamples),
                slewSamples: slew,
                auxGain: aux.gain,
                auxShelfPole: aux.shelfPole,
                auxHighShelfGain: aux.highShelfGain
            ) else {
                return nil
            }
            self.convolver = dual
            self.zoneCount = result.zoneCount
            self.micCount = result.micCount
            self.sampleRate = result.sampleRate
        }

        /// Off-thread: stage newly synthesized `(H_dir, H_refl)` FIRs into inactive convolver slots and publish lock-freely.
        /// Audio thread picks up the new slots with shared FDL history continuity and C1 raised-cosine crossfade.
        @discardableResult
        public func stageUpdate(_ result: OpenScreenCQResult,
                                reflectivity: Float64,
                                surfaceBrightness: Float64) -> Bool {
            guard result.zoneCount == zoneCount, result.micCount == micCount else { return false }
            let ok = convolver.stage(directIRs: result.hDirect,
                                     auxiliaryIRs: result.hReflect,
                                     firLength: result.firLength)
            if ok {
                setSurfaceCharacter(reflectivity: reflectivity, surfaceBrightness: surfaceBrightness)
            }
            return ok
        }

        /// RT-safe: modulate inner-face reflection gain and high-frequency sheen lock-freely with zero latency.
        public func setSurfaceCharacter(reflectivity: Float64, surfaceBrightness: Float64) {
            let aux = Self.auxiliaryParameters(reflectivity: reflectivity,
                                               surfaceBrightness: surfaceBrightness,
                                               sampleRate: sampleRate)
            convolver.setAuxiliaryParameters(gain: aux.gain,
                                             shelfPole: aux.shelfPole,
                                             highShelfGain: aux.highShelfGain)
        }

        /// Reset internal delay lines & filter states (call only when transport is stopped).
        public func reset() {
            convolver.reset()
        }

        /// 100% RT-safe (zero allocations, zero locks, zero Swift Array exclusivity checks, arbitrary `frameCount`):
        /// Convolve interleaved `zoneVolumeAccelerations` (`[frameCount × zoneCount]`) into planar pressure
        /// `outputPlanar` (`[channelCount × stride]`).
        public func processBlock(zoneVolumeAccelerations: UnsafePointer<Float64>,
                                 outputPlanar: UnsafeMutablePointer<Float64>,
                                 channelCount: Int,
                                 stride: Int,
                                 frameCount: Int,
                                 accumulate: Bool = false) {
            let nCh = min(channelCount, micCount)
            guard nCh > 0, frameCount > 0, stride >= frameCount else { return }
            convolver.process(inputInterleaved: zoneVolumeAccelerations,
                              outputPlanar: outputPlanar,
                              outputChannels: nCh,
                              outputStride: stride,
                              frames: frameCount,
                              accumulate: accumulate)
        }
    }
}

//
//  BEM+ClosedBodyCQ.swift
//  MUTE — Closed-Body 3D Multi-RHS Laplace-Shifted CQ-BEM Synthesizer & Surface Density Cache
//         Solves prescribed surface normal acceleration modes (`∂p/∂n_body = -ρ₀ ψ_q`, `q_BEM = +ρ₀ ψ_q`)
//         AND exterior `BEM.DipoleSource3D` scattering on the same rigid closed 3D body in ONE shared
//         Metal 4 batched GMRES complex-wavenumber sweep (with low-`|k|R < 2` Burton–Miller taper),
//         caches solved surface densities, and performs fast 0-GMRES receiver relocation with analytical
//         pressure + directional gradient (`p_grad = (i / (k + i ω_hp / c₀)) (d̂ · ∇p)`) proximity effect.
//
import Accelerate
import Acoustica
import Darwin
import Dispatch
import Foundation
import Numerics
import Synchronization
import simd

// MARK: - Receiver & Result Types

extension BEM {
    /// 3D acoustic receiver (microphone) specification for closed-body CQ-BEM evaluation.
    ///
    /// Polar response combines exterior pressure `p` and directional pressure-gradient velocity term
    /// `p_grad = (i / (k + i ω_hp / c₀)) * (d̂ · ∇p)`:
    /// `p_mic = (1 - polarPattern) * p + polarPattern * p_grad`.
    /// - `0.0`: Omnidirectional
    /// - `0.5`: Cardioid (with physical near-field proximity bass boost & far-field rear null)
    /// - `1.0`: Figure-8 bidirectional pressure-gradient microphone
    public struct AcousticReceiver3D: Sendable, Hashable {
        public var position: SIMD3<Float64>
        public var direction: SIMD3<Float64>
        public var polarPattern: Float64

        @inlinable
        public init(position: SIMD3<Float64>,
                    direction: SIMD3<Float64> = SIMD3(0, 0, 1),
                    polarPattern: Float64 = 0.0) {
            self.position = position
            let len = simd.length(direction)
            self.direction = len > 1e-12 ? (direction / len) : .zero
            self.polarPattern = simd_clamp(polarPattern, 0.0, 1.0)
        }

        /// Convenience initializer matching `cardioid = 0.0` (Omni), `0.5` (Cardioid), `1.0` (Figure-8).
        @inlinable
        public init(position: SIMD3<Float64>,
                    direction: SIMD3<Float64> = SIMD3(0, 0, 1),
                    cardioid: Float64) {
            self.init(position: position, direction: direction, polarPattern: cardioid)
        }

        /// Construct directly from a `GA.Transducer3D` (preserving exact `polarPattern ∈ [0, 1]`).
        @inlinable
        public init(_ transducer: GA.Transducer3D) {
            self.init(position: transducer.position,
                      direction: transducer.direction,
                      polarPattern: transducer.polarPattern)
        }
    }

    /// Result of closed-body 3D CQ-BEM causal MIMO FIR synthesis.
    public struct ClosedBodyCQResult: Sendable {
        public let emitterCount: Int
        public let accelerationModeCount: Int
        public let dipoleCount: Int
        public let receiverCount: Int
        public let firLength: Int
        public let sampleRate: Float64
        public let advanceSeconds: Float64
        public let laplaceDamping: Float64
        /// Row-major `[emitterCount * receiverCount * firLength]` (`irs[(e * receiverCount + r) * firLength + n]`),
        /// matching `MIMOConvolver` / `ksp_mimo_convolver_stage` layout directly.
        public let irs: Array<Float64>

        @inlinable
        public func ir(emitter: Int, receiver: Int) -> ArraySlice<Float64> {
            precondition(emitter >= 0 && emitter < emitterCount && receiver >= 0 && receiver < receiverCount)
            let start = (emitter * receiverCount + receiver) * firLength
            return irs[start..<(start + firLength)]
        }
    }
}

// MARK: - Solved Surface Density Cache & 0-GMRES Receiver Evaluation

extension BEM {
    /// Cached closed-body 3D BEM surface pressures and Neumann fluxes across all active CQ complex wavenumbers.
    /// Reusing this object allows instant 0-GMRES receiver relocation and microphone polar-pattern changes.
    public struct ClosedBodyCQSolvedDensities: Sendable {
        public let elementCount: Int
        public let accelerationModeCount: Int
        public let dipoleCount: Int
        public let sampleRate: Float64
        public let firLength: Int
        public let activeBinCount: Int
        public let speedOfSound: Float64
        public let airDensity: Float64
        public let laplaceDamping: Float64
        public let maxFrequencyHz: Float64
        public let wavenumbers: Array<Complex128>
        public let dipoles: Array<BEM.DipoleSource3D>
        /// Per-active-bin solved surface pressure `[activeBin][emitter * elementCount + elem]` (column-major).
        public let surfacePressures: Array<Array<Complex128>>
        /// Column-major `[emitterCount * elementCount]` frequency-independent surface Neumann flux `q_BEM`
        /// (`+ρ₀ ψ_q` for `0..<accelerationModeCount`, zero for dipoles).
        public let surfaceNormalDerivatives: Array<Complex128>

        @usableFromInline internal let baseElements: Array<PSPDirectBEMElement3D>
        @usableFromInline internal let baseParams: PSPDirectBEMParams
        @usableFromInline internal let emitterReferencePoints: Array<Array<SIMD3<Float64>>>

        @inlinable
        public var emitterCount: Int { accelerationModeCount + dipoleCount }

        /// Evaluate exterior complex frequency-domain transfer functions `H_BEM[bin][receiver + emitter * receiverCount]`
        /// across all active CQ wavenumbers using exact analytical Kirchhoff–Helmholtz pressure and directional
        /// gradient kernels (0 GMRES solves).
        ///
        /// - Parameter proximityHighPassHz: Causal 1st-order acoustic capsule high-pass corner `f_hp` [Hz] on the
        ///   pressure-gradient velocity term `p_grad = (i / (k + i 2π f_hp / c₀)) (d̂ · ∇p)` (set `0.0` for exact `i / k`).
        public func evaluateFrequencyResponses(
            receivers: Array<BEM.AcousticReceiver3D>,
            proximityHighPassHz: Float64 = 20.0
        ) -> Array<Array<Complex128>> {
            let nr = receivers.count
            let ne = emitterCount
            let n = elementCount
            guard nr > 0, ne > 0, activeBinCount > 0 else {
                return Array(repeating: [], count: activeBinCount)
            }

            let recPositions = receivers.map(\.position)
            let recDirections = receivers.map(\.direction)
            let recPolars = receivers.map(\.polarPattern)
            let needAnyGrad = recPolars.contains { $0 > 1e-12 }
            let omegaHP = max(0.0, proximityHighPassHz.isFinite ? proximityHighPassHz : 0.0) * (2.0 * .pi)
            let kHP = omegaHP / max(1e-6, speedOfSound)
            let modeCount = accelerationModeCount
            let dCount = dipoleCount
            let c0Elements = baseElements
            let c0Params = baseParams
            let allQ = surfaceNormalDerivatives
            let allP = surfacePressures
            let ks = wavenumbers
            let dips = dipoles

            let outBox = UnsafeMutableBufferPointer<Array<Complex128>?>.allocate(capacity: activeBinCount)
            outBox.initialize(repeating: nil)
            defer { outBox.deinitialize(); outBox.deallocate() }
            nonisolated(unsafe) let outPtr = outBox.baseAddress!

            DispatchQueue.concurrentPerform(iterations: activeBinCount) { bin in
                let k = ks[bin]
                var params = c0Params
                params.wavenumber = PSPDirectBEMComplex(re: k.real, im: k.imag)
                params.beta = PSPDirectBEMComplex(re: 0, im: 0)

                var elems = c0Elements
                if n > 0 {
                    elems.withUnsafeMutableBufferPointer { elBuf in
                        _ = psp_direct_bem_3d_prepare(elBuf.baseAddress.unsafelyUnwrapped, n, &params)
                    }
                }

                var pField = Array<Complex128>(repeating: .zero, count: nr * ne)
                var gField = needAnyGrad ? Array<Complex128>(repeating: .zero, count: nr * ne) : []

                if n > 0 {
                    let pBin = allP[bin]
                    elems.withUnsafeBufferPointer { elBuf in
                        pBin.withUnsafeBufferPointer { pBuf in
                            allQ.withUnsafeBufferPointer { qBuf in
                                recPositions.withUnsafeBufferPointer { rBuf in
                                    recDirections.withUnsafeBufferPointer { dBuf in
                                        pField.withUnsafeMutableBufferPointer { outPBuf in
                                            pBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(
                                                to: PSPDirectBEMComplex.self, capacity: n * ne
                                            ) { pC in
                                                qBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(
                                                    to: PSPDirectBEMComplex.self, capacity: n * ne
                                                ) { qC in
                                                    outPBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(
                                                        to: PSPDirectBEMComplex.self, capacity: nr * ne
                                                    ) { outPC in
                                                        let qPtr: UnsafePointer<PSPDirectBEMComplex>? = (modeCount > 0) ? qC : nil
                                                        if needAnyGrad {
                                                            gField.withUnsafeMutableBufferPointer { outGBuf in
                                                                outGBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(
                                                                    to: PSPDirectBEMComplex.self, capacity: nr * ne
                                                                ) { outGC in
                                                                    psp_direct_bem_3d_evaluate_field_and_gradient(
                                                                        elBuf.baseAddress.unsafelyUnwrapped, n, &params,
                                                                        pC, n, qPtr, n, ne,
                                                                        rBuf.baseAddress.unsafelyUnwrapped,
                                                                        dBuf.baseAddress.unsafelyUnwrapped, nr,
                                                                        false, outPC, nr, outGC, nr
                                                                    )
                                                                }
                                                            }
                                                        } else {
                                                            psp_direct_bem_3d_evaluate_field_and_gradient(
                                                                elBuf.baseAddress.unsafelyUnwrapped, n, &params,
                                                                pC, n, qPtr, n, ne,
                                                                rBuf.baseAddress.unsafelyUnwrapped,
                                                                nil, nr,
                                                                false, outPC, nr, nil, nr
                                                            )
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Add incident dipole pressure and directional gradient for exterior dipole emitters
                if dCount > 0 {
                    for d in 0..<dCount {
                        let dip = dips[d]
                        let colBase = (modeCount + d) * nr
                        for r in 0..<nr {
                            let ev = dip.evaluate(at: recPositions[r],
                                                  normal: needAnyGrad ? recDirections[r] : .zero,
                                                  wavenumber: k)
                            pField[colBase + r] = pField[colBase + r] + ev.pressure
                            if needAnyGrad {
                                gField[colBase + r] = gField[colBase + r] + ev.normalDerivative
                            }
                        }
                    }
                }

                // Combine omni pressure and directional gradient velocity with physical proximity effect
                if needAnyGrad {
                    let kEff = Complex128(real: k.real, imag: k.imag + kHP)
                    let gradScale = Complex128(real: 0, imag: 1.0) / kEff
                    for e in 0..<ne {
                        let colBase = e * nr
                        for r in 0..<nr {
                            let alpha = recPolars[r]
                            if alpha > 1e-12 {
                                let idx = colBase + r
                                let pGrad = gradScale * gField[idx]
                                pField[idx] = pField[idx] * (1.0 - alpha) + pGrad * alpha
                            }
                        }
                    }
                }

                outPtr[bin] = pField
            }

            return (0..<activeBinCount).map { outBox[$0] ?? [] }
        }

        /// Fast 0-GMRES receiver evaluation + phase extraction + Laplace-unweighted CQ-IFFT returning causal MIMO FIRs.
        public func synthesizeFIRs(
            receivers: Array<BEM.AcousticReceiver3D>,
            advanceSeconds: Float64? = nil,
            proximityHighPassHz: Float64 = 20.0,
            applyCausalGuard: Bool = true
        ) -> BEM.ClosedBodyCQResult {
            let nr = receivers.count
            let ne = emitterCount
            let nFFT = firLength
            let nBins = nFFT / 2 + 1
            let fs = sampleRate
            let c0 = speedOfSound
            let sigma = laplaceDamping

            guard nr > 0, ne > 0, nFFT >= 16 else {
                return BEM.ClosedBodyCQResult(
                    emitterCount: ne,
                    accelerationModeCount: accelerationModeCount,
                    dipoleCount: dipoleCount,
                    receiverCount: nr,
                    firLength: nFFT,
                    sampleRate: fs,
                    advanceSeconds: max(0.0, advanceSeconds ?? 0.0),
                    laplaceDamping: sigma,
                    irs: Array(repeating: 0.0, count: max(0, ne * nr * nFFT))
                )
            }

            // Compute exact per-(emitter, receiver) shortest acoustic path distance
            var minDistPair = Array<Float64>(repeating: .infinity, count: ne * nr)
            var globalMinDist = Float64.infinity
            for e in 0..<ne {
                let pts = emitterReferencePoints[e]
                for r in 0..<nr {
                    let xr = receivers[r].position
                    var dMin = Float64.infinity
                    for pt in pts {
                        let d = simd.distance(xr, pt)
                        if d < dMin { dMin = d }
                    }
                    if !dMin.isFinite { dMin = 0.0 }
                    minDistPair[e * nr + r] = dMin
                    if dMin < globalMinDist { globalMinDist = dMin }
                }
            }
            if !globalMinDist.isFinite { globalMinDist = 0.0 }

            let resolvedAdvance: Float64
            if let explicit = advanceSeconds, explicit.isFinite, explicit >= 0.0 {
                resolvedAdvance = explicit
            } else {
                resolvedAdvance = max(0.0, (globalMinDist / c0) - (8.0 / fs))
            }

            let responses = evaluateFrequencyResponses(receivers: receivers,
                                                       proximityHighPassHz: proximityHighPassHz)

            // Precompute phase-advance factors in DSP DFT convention:
            // BEM uses exp(-i ω t) -> H_DFT[b] = conj(H_BEM[b]) * exp(+σ t_adv) * exp(+i ω_b t_adv)
            let df = fs / Float64(nFFT)
            let expSigmaAdv = exp(sigma * resolvedAdvance)
            var phaseAdvRe = Array<Float64>(repeating: 1.0, count: activeBinCount)
            var phaseAdvIm = Array<Float64>(repeating: 0.0, count: activeBinCount)
            for b in 0..<activeBinCount {
                let fBin = Float64(b) * df
                let halfTurns = 2.0 * fBin * resolvedAdvance
                phaseAdvRe[b] = expSigmaAdv * __cospi(halfTurns)
                phaseAdvIm[b] = expSigmaAdv * __sinpi(halfTurns)
            }

            // Smooth raised-cosine high-frequency rolloff when `maxFrequencyHz < fs / 2`
            var binWindow = Array<Float64>(repeating: 1.0, count: activeBinCount)
            if activeBinCount < nBins && activeBinCount > 8 {
                let taperBins = max(4, activeBinCount / 12)
                let startBin = max(1, activeBinCount - taperBins)
                for b in startBin..<activeBinCount {
                    let u = Float64(b - startBin + 1) / Float64(activeBinCount - startBin + 1)
                    binWindow[b] = 0.5 * (1.0 + __cospi(u))
                }
            }

            // Laplace contour unweighting: `exp(+σ n / fs) / N_FFT`
            var unweight = Array<Float64>(repeating: 0.0, count: nFFT)
            var zeroStart = 0.0
            var step = sigma / fs
            var nFFTi = Int32(nFFT)
            var invN = 1.0 / Float64(nFFT)
            unweight.withUnsafeMutableBufferPointer { uBuf in
                let ptr = uBuf.baseAddress!
                vDSP_vrampD(&zeroStart, &step, ptr, 1, vDSP_Length(nFFT))
                vvexp(ptr, ptr, &nFFTi)
                vDSP_vsmulD(ptr, 1, &invN, ptr, 1, vDSP_Length(nFFT))
            }

            let log2n = vDSP_Length(nFFT.trailingZeroBitCount)
            let halfN = nFFT / 2
            let endTaperLen = (nFFT >= 64) ? 16 : max(2, nFFT / 8)
            let endTaperStart = nFFT - endTaperLen

            var irs = Array<Float64>(repeating: 0.0, count: ne * nr * nFFT)
            guard let fftSetup = vDSP_create_fftsetupD(log2n, FFTRadix(kFFTRadix2)) else {
                return BEM.ClosedBodyCQResult(
                    emitterCount: ne,
                    accelerationModeCount: accelerationModeCount,
                    dipoleCount: dipoleCount,
                    receiverCount: nr,
                    firLength: nFFT,
                    sampleRate: fs,
                    advanceSeconds: resolvedAdvance,
                    laplaceDamping: sigma,
                    irs: irs
                )
            }
            defer { vDSP_destroy_fftsetupD(fftSetup) }

            var splitReal = Array<Float64>(repeating: 0.0, count: halfN)
            var splitImag = Array<Float64>(repeating: 0.0, count: halfN)
            var firWork = Array<Float64>(repeating: 0.0, count: nFFT)

            for e in 0..<ne {
                for r in 0..<nr {
                    let pairIdx = e * nr + r
                    let colIdx = e * nr + r

                    // Populate split-complex spectrum (DC in real[0], Nyquist in imag[0], bins 1..<halfN)
                    for i in 0..<halfN { splitReal[i] = 0.0; splitImag[i] = 0.0 }

                    let h0 = responses[0][colIdx]
                    splitReal[0] = h0.real * expSigmaAdv * binWindow[0]
                    if activeBinCount >= nBins {
                        let hNyq = responses[nBins - 1][colIdx]
                        // Real part of conj(hNyq) * phaseAdv
                        let nyqRe = Darwin.fma(hNyq.real, phaseAdvRe[nBins - 1], hNyq.imag * phaseAdvIm[nBins - 1])
                        splitImag[0] = nyqRe * binWindow[nBins - 1]
                    } else {
                        splitImag[0] = 0.0
                    }

                    let maxInterior = min(halfN, activeBinCount)
                    for b in 1..<maxInterior {
                        let h = responses[b][colIdx]
                        let w = binWindow[b]
                        let pr = phaseAdvRe[b]
                        let pi = phaseAdvIm[b]
                        // conj(h) = (h.real, -h.imag); conj(h) * (pr + i pi)
                        splitReal[b] = w * Darwin.fma(h.real, pr, h.imag * pi)
                        splitImag[b] = w * Darwin.fma(h.real, pi, -h.imag * pr)
                    }

                    splitReal.withUnsafeMutableBufferPointer { rBuf in
                        splitImag.withUnsafeMutableBufferPointer { iBuf in
                            var split = DSPDoubleSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                            vDSP_fft_zripD(fftSetup, &split, 1, log2n, FFTDirection(kFFTDirection_Inverse))
                            firWork.withUnsafeMutableBufferPointer { wBuf in
                                wBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: halfN) { cPtr in
                                    vDSP_ztocD(&split, 1, cPtr, 2, vDSP_Length(halfN))
                                }
                            }
                        }
                    }

                    firWork.withUnsafeMutableBufferPointer { wBuf in
                        let wPtr = wBuf.baseAddress!
                        vDSP_vmulD(wPtr, 1, unweight, 1, wPtr, 1, vDSP_Length(nFFT))
                    }

                    if applyCausalGuard {
                        let nArrival = ((minDistPair[pairIdx] / c0) - resolvedAdvance) * fs
                        let nGuardEnd = Int(floor(max(0.0, nArrival - 3.0)))
                        if nGuardEnd > 0 {
                            let fadeStart = max(0, nGuardEnd - 2)
                            let clearCount = min(fadeStart, nFFT)
                            for k in 0..<clearCount { firWork[k] = 0.0 }
                            let fadeLen = nGuardEnd - fadeStart
                            if fadeLen > 0 {
                                for k in 0..<fadeLen where (fadeStart + k) < nFFT {
                                    firWork[fadeStart + k] *= 0.5 * (1.0 - __cospi(Float64(k) / Float64(fadeLen)))
                                }
                            }
                        }
                    }

                    for k in 0..<endTaperLen {
                        let u = Float64(k + 1) / Float64(endTaperLen)
                        firWork[endTaperStart + k] *= 0.5 * (1.0 + __cospi(u))
                    }

                    var peakAbs = 0.0
                    vDSP_maxmgvD(firWork, 1, &peakAbs, vDSP_Length(nFFT))
                    let floorEps = 1.0e-15 * max(1.0, peakAbs)
                    let dstBase = pairIdx * nFFT
                    for n in 0..<nFFT {
                        let v = firWork[n]
                        irs[dstBase + n] = abs(v) < floorEps ? 0.0 : v
                    }
                }
            }

            return BEM.ClosedBodyCQResult(
                emitterCount: ne,
                accelerationModeCount: accelerationModeCount,
                dipoleCount: dipoleCount,
                receiverCount: nr,
                firLength: nFFT,
                sampleRate: fs,
                advanceSeconds: resolvedAdvance,
                laplaceDamping: sigma,
                irs: irs
            )
        }
    }
}

// MARK: - Thread-Safe Cache (`BEM.ClosedBodyCQCache`)

extension BEM {
    /// Thread-safe bounded LRU cache for `BEM.ClosedBodyCQSolvedDensities`.
    public final class ClosedBodyCQCache: Sendable {
        public struct Key: Sendable, Hashable {
            public let geometryHash: UInt64
            public let modesHash: UInt64
            public let dipolesHash: UInt64
            public let triangleCount: Int
            public let accelerationModeCount: Int
            public let dipoleCount: Int
            public let sampleRateBits: UInt64
            public let firLength: Int
            public let speedOfSoundBits: UInt64
            public let airDensityBits: UInt64
            public let laplaceDampingBits: UInt64
            public let maxFrequencyHzBits: UInt64
            public let options: BEM.DirectOptions

            @inline(__always)
            private static func fnvMix(_ h: inout UInt64, _ value: UInt64) {
                h ^= value
                h &*= 1099511628211
            }

            public static func make(
                mesh: Geometry3D.Mesh,
                accelerationModes: Array<Array<Float64>>,
                dipoles: Array<BEM.DipoleSource3D>,
                sampleRate: Float64,
                firLength: Int,
                speedOfSound: Float64,
                airDensity: Float64,
                laplaceDamping: Float64,
                maxFrequencyHz: Float64,
                options: BEM.DirectOptions
            ) -> Self {
                var gh: UInt64 = 14695981039346656037
                for t in mesh.triangles {
                    fnvMix(&gh, t.v0.x.bitPattern); fnvMix(&gh, t.v0.y.bitPattern); fnvMix(&gh, t.v0.z.bitPattern)
                    fnvMix(&gh, t.v1.x.bitPattern); fnvMix(&gh, t.v1.y.bitPattern); fnvMix(&gh, t.v1.z.bitPattern)
                    fnvMix(&gh, t.v2.x.bitPattern); fnvMix(&gh, t.v2.y.bitPattern); fnvMix(&gh, t.v2.z.bitPattern)
                }
                var mh: UInt64 = 14695981039346656037
                for mode in accelerationModes {
                    fnvMix(&mh, UInt64(mode.count))
                    for v in mode { fnvMix(&mh, v.bitPattern) }
                }
                var dh: UInt64 = 14695981039346656037
                for dip in dipoles {
                    fnvMix(&dh, dip.position.x.bitPattern); fnvMix(&dh, dip.position.y.bitPattern); fnvMix(&dh, dip.position.z.bitPattern)
                    fnvMix(&dh, dip.moment.x.real.bitPattern); fnvMix(&dh, dip.moment.x.imag.bitPattern)
                    fnvMix(&dh, dip.moment.y.real.bitPattern); fnvMix(&dh, dip.moment.y.imag.bitPattern)
                    fnvMix(&dh, dip.moment.z.real.bitPattern); fnvMix(&dh, dip.moment.z.imag.bitPattern)
                }
                return Self(
                    geometryHash: gh,
                    modesHash: mh,
                    dipolesHash: dh,
                    triangleCount: mesh.triangles.count,
                    accelerationModeCount: accelerationModes.count,
                    dipoleCount: dipoles.count,
                    sampleRateBits: sampleRate.bitPattern,
                    firLength: firLength,
                    speedOfSoundBits: speedOfSound.bitPattern,
                    airDensityBits: airDensity.bitPattern,
                    laplaceDampingBits: laplaceDamping.bitPattern,
                    maxFrequencyHzBits: maxFrequencyHz.bitPattern,
                    options: options
                )
            }
        }

        private struct State {
            var entries: Dictionary<Key, ClosedBodyCQSolvedDensities> = [:]
            var order: Array<Key> = []
            var hits: Int = 0
            var misses: Int = 0
        }

        public let capacity: Int
        private let state = Mutex<State>(State())

        public init(capacity: Int = 8) {
            self.capacity = max(1, capacity)
        }

        public var count: Int { state.withLock { $0.entries.count } }
        public var hitCount: Int { state.withLock { $0.hits } }
        public var missCount: Int { state.withLock { $0.misses } }

        public func lookup(_ key: Key) -> ClosedBodyCQSolvedDensities? {
            state.withLock { st in
                guard let hit = st.entries[key] else {
                    st.misses += 1
                    return nil
                }
                st.hits += 1
                if let idx = st.order.firstIndex(of: key) {
                    st.order.remove(at: idx)
                    st.order.append(key)
                }
                return hit
            }
        }

        public func store(_ densities: ClosedBodyCQSolvedDensities, for key: Key) {
            state.withLock { st in
                if st.entries[key] == nil && st.order.count >= capacity {
                    let oldest = st.order.removeFirst()
                    st.entries.removeValue(forKey: oldest)
                }
                if let idx = st.order.firstIndex(of: key) {
                    st.order.remove(at: idx)
                }
                st.order.append(key)
                st.entries[key] = densities
            }
        }

        public func removeAll() {
            state.withLock { st in
                st.entries.removeAll()
                st.order.removeAll()
            }
        }
    }
}

// MARK: - `BEM.PreparedBoundary3D` Closed-Body CQ-BEM Sweep & Synthesis

// MARK: - Internal Helpers for Closed-Body Direct Sweep RHS & Regularized Burton-Miller

@usableFromInline
internal func assembleDirectNeumannAndDipolesRHS3D(
    elements: Array<PSPDirectBEMElement3D>,
    params: PSPDirectBEMParams,
    negQBEM: Array<Complex128>,
    modeCount: Int,
    dipolePositions: Array<SIMD3<Float64>>,
    dipoleMoments: Array<PSPDirectBEMComplex3>,
    rhsOut: UnsafeMutablePointer<Complex128>
) {
    let n = elements.count
    if modeCount > 0 {
        var dirElems = elements
        let dirKind = UInt8(PSP_DIRECT_BEM_BC_DIRICHLET.rawValue)
        let zeroC = PSPDirectBEMComplex(re: 0, im: 0)
        for i in 0..<n {
            dirElems[i].bc_kind = dirKind
            dirElems[i].bc_value = zeroC
            dirElems[i].bc_alpha = zeroC
        }
        var dirDiag = Array<Complex128>(repeating: .zero, count: n)
        var pDir = params
        dirElems.withUnsafeMutableBufferPointer { elBuf in
            _ = psp_direct_bem_3d_prepare(elBuf.baseAddress.unsafelyUnwrapped, n, &pDir)
            dirDiag.withUnsafeMutableBufferPointer { dBuf in
                dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                    psp_direct_bem_3d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &pDir, dPtr)
                }
            }
        }
        dirElems.withUnsafeBufferPointer { elBuf in
            dirDiag.withUnsafeBufferPointer { dBuf in
                negQBEM.withUnsafeBufferPointer { xBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        xBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n * modeCount) { xPtr in
                            rhsOut.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n * modeCount) { yPtr in
                                psp_direct_bem_3d_matvec(
                                    elBuf.baseAddress.unsafelyUnwrapped, dPtr, n, &pDir,
                                    false, CblasNoTrans, modeCount, xPtr, n, yPtr, n
                                )
                            }
                        }
                    }
                }
            }
        }
    }
    if !dipolePositions.isEmpty {
        assembleDirectDipoleRHS3D(elements: elements, params: params,
                                  positions: dipolePositions, moments: dipoleMoments,
                                  rhs: rhsOut.advanced(by: modeCount * n), ld: n)
    }
}

extension BEM.PreparedBoundary3D {
    @inline(__always)
    internal static func resolveDirectBeta(formulation: BEM.Formulation,
                                           wavenumber k: Complex128,
                                           lowFreqRadius: Float64?) -> Complex128 {
        if formulation == .burtonMiller, let rChar = lowFreqRadius, rChar > 0.0 {
            let kr = k.magnitude * rChar
            if kr < 2.0 {
                let taper = 0.25 * kr * kr
                return (Complex128(real: 0, imag: -1.0) / k) * taper
            }
        }
        return formulation.coupling(for: k)
    }

    internal func executeClosedBodyDirectSweep(
        wavenumbers: Array<Complex128>,
        negQBEM: Array<Complex128>,
        modeCount: Int,
        dipoles: Array<BEM.DipoleSource3D>,
        options: BEM.DirectOptions,
        lowFreqBurtonMillerRadius: Float64?,
        batchSize: Int
    ) throws -> (baseElements: Array<PSPDirectBEMElement3D>,
                 baseParams: PSPDirectBEMParams,
                 surfacePressures: Array<Array<Complex128>>) {
        guard !wavenumbers.isEmpty else { return ([], PSPDirectBEMParams(), []) }
        for k in wavenumbers { try BEM.Direct<Geometry3D, Solver>.validateWavenumber(k) }
        let (baseElems, baseParams) = prepareBaseGeometry(isDirect: true,
                                                          firstK: wavenumbers[0],
                                                          condition: .rigid,
                                                          directOptions: options,
                                                          indirectOptions: .init())
        let n = baseElems.count
        guard n > 0 else { throw BEM.Error.emptyBoundary }
        let (pos, mom) = unpackDipoles3D(dipoles)
        let totalRHS = modeCount + pos.count
        guard totalRHS > 0 else {
            return (baseElems, baseParams, Array(repeating: [], count: wavenumbers.count))
        }
        let raw = try executeUnifiedSweep(
            isDirect: true,
            wavenumbers: wavenumbers,
            baseElements: baseElems,
            baseParams: baseParams,
            condition: .rigid,
            directOptions: options,
            indirectOptions: .init(),
            batchSize: max(1, batchSize),
            rhsSource: .neumannAndDipoles(negQBEM: negQBEM, modeCount: modeCount,
                                          dipolePositions: pos, dipoleMoments: mom),
            lowFreqBurtonMillerRadius: lowFreqBurtonMillerRadius
        )
        return (baseElems, baseParams, raw.map(\.unknowns))
    }

    /// Solve a single shared Metal 4 batched GMRES complex-wavenumber CQ-BEM sweep (`k_b = (ω_b + i σ) / c₀`)
    /// for both prescribed surface normal acceleration modes (`∂p/∂n_body = -ρ₀ ψ_q`, `q_BEM = +ρ₀ ψ_q`)
    /// and exterior `DipoleSource3D` scattering on this rigid closed 3D body, using Burton–Miller with
    /// low-`|k|R < 2` regularization taper.
    public func solveClosedBodyCQ(
        accelerationModes: Array<Array<Float64>> = [],
        dipoles: Array<BEM.DipoleSource3D> = [],
        sampleRate: Float64 = 48_000.0,
        firLength: Int = 1024,
        speedOfSound: Float64 = 343.0,
        airDensity: Float64 = 1.204,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
        batchSize: Int = 16,
        cache: BEM.ClosedBodyCQCache? = nil
    ) throws -> BEM.ClosedBodyCQSolvedDensities {
        guard sampleRate.isFinite, sampleRate > 0.0,
              speedOfSound.isFinite, speedOfSound > 0.0,
              airDensity.isFinite, airDensity > 0.0,
              firLength >= 16, (firLength & (firLength - 1)) == 0 else {
            throw BEM.Error.parameterError
        }
        let tris = mesh.triangles
        guard !tris.isEmpty else { throw BEM.Error.emptyBoundary }
        for mode in accelerationModes {
            guard mode.count == tris.count else { throw BEM.Error.parameterError }
        }

        let nBins = firLength / 2 + 1
        let resolvedMaxFreq = min(0.5 * sampleRate, max(1.0, maxFrequencyHz ?? (0.5 * sampleRate)))
        let df = sampleRate / Float64(firLength)
        let activeBins = min(nBins, max(2, Int(floor(resolvedMaxFreq / df)) + 1))
        let resolvedSigma: Float64
        if let explicitSigma = laplaceDamping, explicitSigma.isFinite, explicitSigma > 0.0 {
            resolvedSigma = explicitSigma
        } else {
            resolvedSigma = 2.0 * sampleRate / Float64(firLength)
        }

        let cacheKey = cache.map { _ in
            BEM.ClosedBodyCQCache.Key.make(
                mesh: mesh,
                accelerationModes: accelerationModes,
                dipoles: dipoles,
                sampleRate: sampleRate,
                firLength: firLength,
                speedOfSound: speedOfSound,
                airDensity: airDensity,
                laplaceDamping: resolvedSigma,
                maxFrequencyHz: resolvedMaxFreq,
                options: options
            )
        }
        if let cache, let key = cacheKey, let cached = cache.lookup(key) {
            return cached
        }

        // Characteristic radius for low-|k|R < 2 Burton-Miller regularization
        var lo = tris[0].v0
        var hi = tris[0].v0
        var validTriIndices: Array<Int> = []
        validTriIndices.reserveCapacity(tris.count)
        for (idx, tri) in tris.enumerated() {
            lo = simd.min(lo, simd.min(tri.v0, simd.min(tri.v1, tri.v2)))
            hi = simd.max(hi, simd.max(tri.v0, simd.max(tri.v1, tri.v2)))
            if simd.length(simd.cross(tri.v1 - tri.v0, tri.v2 - tri.v0)) > 1e-15 {
                validTriIndices.append(idx)
            }
        }
        let span = hi - lo
        let rChar = max(1e-6, 0.5 * max(span.x, max(span.y, span.z)))
        let n = validTriIndices.count
        guard n > 0 else { throw BEM.Error.emptyBoundary }

        let modeCount = accelerationModes.count
        let dipoleCount = dipoles.count
        let totalEmitters = modeCount + dipoleCount

        // Build complex Laplace-shifted wavenumbers k_b = (ω_b + i σ) / c₀
        let kIm = resolvedSigma / speedOfSound
        var wavenumbers = Array<Complex128>()
        wavenumbers.reserveCapacity(activeBins)
        for b in 0..<activeBins {
            let omegaB = 2.0 * .pi * Float64(b) * df
            wavenumbers.append(Complex128(real: omegaB / speedOfSound, imag: kIm))
        }

        // Surface Neumann values for acceleration modes:
        // Outward body normal acceleration `ψ_q` => `∂p/∂n_body = -ρ₀ ψ_q`.
        // For `.intoDomain` (`n_Ω = -n_body`), `q_BEM = ∂p/∂n_Ω = +ρ₀ ψ_q`, `-q_BEM = -ρ₀ ψ_q`.
        // For `.outwardFromDomain` (`n_Ω = +n_body`), `q_BEM = -ρ₀ ψ_q`, `-q_BEM = +ρ₀ ψ_q`.
        let qSign: Float64 = (options.normalOrientation == .intoDomain) ? 1.0 : -1.0
        var qBEMAll = Array<Complex128>(repeating: .zero, count: n * max(1, totalEmitters))
        var negQBEM = Array<Complex128>(repeating: .zero, count: n * modeCount)
        for q in 0..<modeCount {
            let mode = accelerationModes[q]
            let colBase = q * n
            for e in 0..<n {
                let qVal = qSign * airDensity * mode[validTriIndices[e]]
                qBEMAll[colBase + e] = Complex128(real: qVal, imag: 0.0)
                negQBEM[colBase + e] = Complex128(real: -qVal, imag: 0.0)
            }
        }

        let sweep = try executeClosedBodyDirectSweep(
            wavenumbers: wavenumbers,
            negQBEM: negQBEM,
            modeCount: modeCount,
            dipoles: dipoles,
            options: options,
            lowFreqBurtonMillerRadius: rChar,
            batchSize: batchSize
        )

        // Precompute per-emitter active reference points for tight causal arrival guards
        var refPoints: Array<Array<SIMD3<Float64>>> = []
        refPoints.reserveCapacity(totalEmitters)
        for q in 0..<modeCount {
            let mode = accelerationModes[q]
            var pts: Array<SIMD3<Float64>> = []
            for e in 0..<n where abs(mode[validTriIndices[e]]) > 1e-15 {
                pts.append(sweep.baseElements[e].centroid)
            }
            if pts.isEmpty {
                pts = sweep.baseElements.map(\.centroid)
            }
            refPoints.append(pts)
        }
        for dip in dipoles {
            refPoints.append([dip.position])
        }

        let solved = BEM.ClosedBodyCQSolvedDensities(
            elementCount: n,
            accelerationModeCount: modeCount,
            dipoleCount: dipoleCount,
            sampleRate: sampleRate,
            firLength: firLength,
            activeBinCount: activeBins,
            speedOfSound: speedOfSound,
            airDensity: airDensity,
            laplaceDamping: resolvedSigma,
            maxFrequencyHz: resolvedMaxFreq,
            wavenumbers: wavenumbers,
            dipoles: dipoles,
            surfacePressures: sweep.surfacePressures,
            surfaceNormalDerivatives: totalEmitters > 0 ? qBEMAll : [],
            baseElements: sweep.baseElements,
            baseParams: sweep.baseParams,
            emitterReferencePoints: refPoints
        )

        if let cache, let key = cacheKey {
            cache.store(solved, for: key)
        }
        return solved
    }

    /// Solve (or reuse `cache`) and synthesize causal phase-extracted MIMO FIRs at `receivers`.
    public func synthesizeClosedBodyCQ(
        accelerationModes: Array<Array<Float64>> = [],
        dipoles: Array<BEM.DipoleSource3D> = [],
        receivers: Array<BEM.AcousticReceiver3D>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int = 1024,
        speedOfSound: Float64 = 343.0,
        airDensity: Float64 = 1.204,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        proximityHighPassHz: Float64 = 20.0,
        applyCausalGuard: Bool = true,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
        batchSize: Int = 16,
        cache: BEM.ClosedBodyCQCache? = nil
    ) throws -> BEM.ClosedBodyCQResult {
        let solved = try solveClosedBodyCQ(
            accelerationModes: accelerationModes,
            dipoles: dipoles,
            sampleRate: sampleRate,
            firLength: firLength,
            speedOfSound: speedOfSound,
            airDensity: airDensity,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            options: options,
            batchSize: batchSize,
            cache: cache
        )
        return solved.synthesizeFIRs(
            receivers: receivers,
            advanceSeconds: advanceSeconds,
            proximityHighPassHz: proximityHighPassHz,
            applyCausalGuard: applyCausalGuard
        )
    }
}

// MARK: - Top-Level Static Convenience

extension BEM {
    /// One-shot convenience synthesizer for closed-body 3D CQ-BEM MIMO FIRs.
    public static func synthesizeClosedBodyCQ<Solver: BEM.SolverStrategy>(
        mesh: Geometry3D.Mesh,
        accelerationModes: Array<Array<Float64>> = [],
        dipoles: Array<BEM.DipoleSource3D> = [],
        receivers: Array<BEM.AcousticReceiver3D>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int = 1024,
        speedOfSound: Float64 = 343.0,
        airDensity: Float64 = 1.204,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        proximityHighPassHz: Float64 = 20.0,
        applyCausalGuard: Bool = true,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
        batchSize: Int = 16,
        solver: Solver,
        cache: BEM.ClosedBodyCQCache? = nil
    ) throws -> BEM.ClosedBodyCQResult {
        let boundary = BEM.PreparedBoundary3D(mesh: mesh, solver: solver)
        return try boundary.synthesizeClosedBodyCQ(
            accelerationModes: accelerationModes,
            dipoles: dipoles,
            receivers: receivers,
            sampleRate: sampleRate,
            firLength: firLength,
            speedOfSound: speedOfSound,
            airDensity: airDensity,
            advanceSeconds: advanceSeconds,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            proximityHighPassHz: proximityHighPassHz,
            applyCausalGuard: applyCausalGuard,
            options: options,
            batchSize: batchSize,
            cache: cache
        )
    }

    /// Default Hybrid GMRES overload of `BEM.synthesizeClosedBodyCQ`.
    public static func synthesizeClosedBodyCQ(
        mesh: Geometry3D.Mesh,
        accelerationModes: Array<Array<Float64>> = [],
        dipoles: Array<BEM.DipoleSource3D> = [],
        receivers: Array<BEM.AcousticReceiver3D>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int = 1024,
        speedOfSound: Float64 = 343.0,
        airDensity: Float64 = 1.204,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        proximityHighPassHz: Float64 = 20.0,
        applyCausalGuard: Bool = true,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
        batchSize: Int = 16,
        cache: BEM.ClosedBodyCQCache? = nil
    ) throws -> BEM.ClosedBodyCQResult {
        try synthesizeClosedBodyCQ(
            mesh: mesh,
            accelerationModes: accelerationModes,
            dipoles: dipoles,
            receivers: receivers,
            sampleRate: sampleRate,
            firLength: firLength,
            speedOfSound: speedOfSound,
            airDensity: airDensity,
            advanceSeconds: advanceSeconds,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            proximityHighPassHz: proximityHighPassHz,
            applyCausalGuard: applyCausalGuard,
            options: options,
            batchSize: batchSize,
            solver: .gmres,
            cache: cache
        )
    }
}

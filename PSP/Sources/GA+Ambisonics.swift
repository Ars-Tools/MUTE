//
//  GA+Ambisonics.swift
//  MUTE — Higher-Order 3D Ambisonics (`ACN/SN3D`, `N3D`, `Orthonormal`) for Geometrical Acoustics
//         Powered by `MUSE.Special` (`SphericalHarmonics`, `SHRotation`, `SHNormalization`):
//         - `GA.AmbisonicEncoder3D`: Arbitrary-order `(L + 1)²` ISM + Diffuse SH-FDN room encoding,
//           exact `SHRotation` 3D covariance, virtual `Transducer3D` & HOA beam decoding, and `MIMOConvolver` export
//         - `GA.AmbisonicRotator3D`: 100% RT-safe lock-free 3D Ambisonic orientation steerer with C1 crossfade
//
import Acoustica
import Darwin
import DSP
import Foundation
import Numerics
import Special
import Synchronization
import simd

@inline(__always)
private func allocateAmbisonicAligned(count: Int) -> UnsafeMutablePointer<Float64>? {
    let bytes = (max(1, count) * MemoryLayout<Float64>.stride + 63) & ~63
    var raw: UnsafeMutableRawPointer? = nil
    guard Darwin.posix_memalign(&raw, 64, bytes) == 0, let valid = raw else { return nil }
    Darwin.memset(valid, 0, bytes)
    return valid.assumingMemoryBound(to: Float64.self)
}

@inline(__always)
private func nextPow2AtLeast64(_ n: Int) -> Int {
    var v = max(64, n)
    v -= 1
    v |= v >> 1
    v |= v >> 2
    v |= v >> 4
    v |= v >> 8
    v |= v >> 16
    return min(v + 1, MIMOConvolver.maxSupportedFIRLength)
}

extension GA {
    /// Higher-Order 3D Ambisonic room encoder, rotator, and virtual-microphone / beam decoder
    /// in Ambisonic Channel Number (`ACN = l*(l+1) + m`) ordering up to arbitrary order `maxDegree`.
    ///
    /// Defaults to universal **AmbiX** (`normalization = .sn3d`, `condonShortley = false`), while supporting
    /// `.n3d` and `.orthonormal` seamlessly.
    public struct AmbisonicEncoder3D: Sendable, Hashable {
        public let maxDegree: Int
        public let normalization: SHNormalization
        public let condonShortley: Bool

        @inlinable
        public var channelCount: Int {
            SphericalHarmonics.componentCount(maxDegree: maxDegree)
        }

        public init(maxDegree: Int = 3,
                    normalization: SHNormalization = .sn3d,
                    condonShortley: Bool = false) {
            self.maxDegree = max(0, maxDegree)
            self.normalization = normalization
            self.condonShortley = condonShortley
        }

        // MARK: - Plane-Wave & Reflection-Path Encoding

        /// Evaluate `(maxDegree + 1)²` real spherical harmonic weights into `output` with zero heap allocations.
        @inlinable
        public func encodeDirection(_ direction: SIMD3<Float64>, into output: UnsafeMutablePointer<Float64>) {
            SphericalHarmonics.evaluateReal(
                maxDegree: maxDegree,
                direction: direction,
                normalization: normalization,
                condonShortley: condonShortley,
                into: output
            )
        }

        /// Evaluate `(maxDegree + 1)²` real spherical harmonic weights for an incoming wave from `direction`.
        public func encodeDirection(_ direction: SIMD3<Float64>) -> Array<Float64> {
            SphericalHarmonics.evaluateReal(
                maxDegree: maxDegree,
                direction: direction,
                normalization: normalization,
                condonShortley: condonShortley
            )
        }

        /// Encode a pre-traced list of 3D specular reflection paths into `(delay, bandGains, shWeights)` tuples,
        /// including physical SI air-density scaling `ρ₀` and optional emitter polar directivity & `SHRotation`.
        public func encodePaths(
            _ paths: Array<GA.ReflectionPath<Geometry3D>>,
            emitter: GA.Transducer3D? = nil,
            airDensity: Float64 = 1.204,
            includeDirect: Bool = true,
            orientation: SHRotation? = nil,
            transposeOrientation: Bool = false
        ) -> Array<(delaySeconds: Float64, bandGains: SIMD8<Float64>, shWeights: Array<Float64>)> {
            let nCh = channelCount
            var result: Array<(delaySeconds: Float64, bandGains: SIMD8<Float64>, shWeights: Array<Float64>)> = []
            result.reserveCapacity(paths.count)

            var rawSH = Array<Float64>(repeating: 0.0, count: nCh)
            var rotSH = Array<Float64>(repeating: 0.0, count: nCh)

            for path in paths {
                if path.order == 0 && !includeDirect { continue }
                let txGain = emitter?.gain(along: path.departureDirection) ?? 1.0
                let scale = airDensity * txGain
                guard abs(scale) > 1e-15 else { continue }

                rawSH.withUnsafeMutableBufferPointer { buf in
                    encodeDirection(path.arrivalDirection, into: buf.baseAddress.unsafelyUnwrapped)
                }
                let finalSH: Array<Float64>
                if let orientation, orientation.maxDegree == maxDegree {
                    rawSH.withUnsafeBufferPointer { inBuf in
                        rotSH.withUnsafeMutableBufferPointer { outBuf in
                            orientation.apply(input: inBuf.baseAddress.unsafelyUnwrapped,
                                              output: outBuf.baseAddress.unsafelyUnwrapped,
                                              transpose: transposeOrientation)
                        }
                    }
                    finalSH = rotSH.map { $0 * scale }
                } else {
                    finalSH = rawSH.map { $0 * scale }
                }
                result.append((path.delaySeconds, path.bandGains, finalSH))
            }
            return result
        }

        /// Evaluate the complex frequency-domain `(maxDegree + 1)²` Ambisonic transfer vector at `wavenumber`
        /// (`p_{l,m}(k) = Σ_p ρ₀ * txGain_p * path.gain * exp(i k r_p) * Y_{l,m}(arrivalDirection_p)`).
        public func transferFunction(
            wavenumber k: Float64,
            imageSource: GA.ImageSource3D,
            emitter: GA.Transducer3D,
            listenerPosition: SIMD3<Float64>,
            orientation: SHRotation? = nil,
            transposeOrientation: Bool = false
        ) -> Array<Complex128> {
            let paths = imageSource.tracePaths(source: emitter.position, receiver: listenerPosition)
            let rho0 = imageSource.medium.airDensity
            let encoded = encodePaths(paths,
                                      emitter: emitter,
                                      airDensity: rho0,
                                      includeDirect: imageSource.options.includeDirect,
                                      orientation: orientation,
                                      transposeOrientation: transposeOrientation)
            let nCh = channelCount
            var out = Array<Complex128>(repeating: .zero, count: nCh)
            for ( p, enc ) in zip(paths.filter { $0.order > 0 || imageSource.options.includeDirect }, encoded) {
                // `enc.shWeights` already carries `rho0 * txGain`; multiply by `p.gain * exp(i k r)`
                let phase = k * p.distance
                let phasor = Complex128(real: p.gain * Darwin.cos(phase), imag: p.gain * Darwin.sin(phase))
                for ch in 0..<nCh {
                    let w = enc.shWeights[ch]
                    out[ch] = out[ch] + Complex128(real: phasor.real * w, imag: phasor.imag * w)
                }
            }
            return out
        }

        // MARK: - Time-Domain Ambisonic Room Impulse Response Synthesis & MIMOConvolver Staging

        /// Synthesize a flat row-major `[emitters.count * channelCount * firLength]` Ambisonic impulse response matrix
        /// (`irs[(z * channelCount + ch) * firLength + n]`) combining shelf-filtered cubic-Lagrange ISM reflections
        /// and an isotropic diffuse Spherical-Harmonic FDN late tail, ready for `DSP.MIMOConvolver`.
        public func synthesizeMIMOIRs(
            imageSource: GA.ImageSource3D,
            emitters: Array<GA.Transducer3D>,
            listenerPosition: SIMD3<Float64>,
            orientation: SHRotation? = nil,
            transposeOrientation: Bool = false,
            sampleRate: Float64 = 48_000.0,
            firLength: Int,
            directPath: GA.DirectPathPolicy = .freeField,
            includeFDN: Bool = true,
            fdn: GA.FDN? = nil,
            shelfCrossoverHz: Float64 = 1800.0
        ) -> Array<Float64> {
            let nEm = emitters.count
            let nCh = channelCount
            let N = max(1, firLength)
            guard nEm > 0 else { return [] }

            let rho0 = max(1e-6, imageSource.medium.airDensity)
            let includeDirect: Bool
            let advanceSec: Float64
            switch directPath {
            case .freeField:
                includeDirect = true
                advanceSec = 0.0
            case .external(let adv):
                includeDirect = false
                advanceSec = max(0.0, adv)
            }

            let fc = min(max(shelfCrossoverHz, 100.0), 0.45 * sampleRate)
            let pole = Darwin.exp(-2.0 * .pi * fc / sampleRate)

            var irs = Array<Float64>(repeating: 0.0, count: nEm * nCh * N)
            var rawSH = Array<Float64>(repeating: 0.0, count: nCh)
            var rotSH = Array<Float64>(repeating: 0.0, count: nCh)

            // 1) Synthesize exact directional early reflections per emitter
            // Note: because cubic Lagrange + 1-pole shelf filtering is strictly linear in tap gain,
            // accumulating un-filtered DC & HF weighted impulses per `(z, ch)` and running ONE 1-pole shelf pass
            // per `(z, ch)` channel is both O(N) fast AND algebraically identical to filtering each tap separately!
            var dcImpulse = Array<Float64>(repeating: 0.0, count: N)
            var hfImpulse = Array<Float64>(repeating: 0.0, count: N)

            for (z, em) in emitters.enumerated() {
                let paths = imageSource.tracePaths(source: em.position, receiver: listenerPosition)

                // Precompute per-path fractional-delay Lagrange indices + weights and rotated SH vectors
                struct PreparedTap {
                    let base: Int
                    let w: SIMD4<Float64>
                    let gDCBase: Float64
                    let gHFBase: Float64
                    let sh: Array<Float64>
                }
                var taps: Array<PreparedTap> = []
                taps.reserveCapacity(paths.count)

                for path in paths {
                    if path.order == 0 && !includeDirect { continue }
                    let txGain = em.gain(along: path.departureDirection)
                    let scale = rho0 * txGain
                    guard abs(scale) > 1e-14 else { continue }

                    let gDC = ((path.bandGains[0] + path.bandGains[1] + path.bandGains[2]) / 3.0) * scale
                    let gHF = ((path.bandGains[5] + path.bandGains[6] + path.bandGains[7]) / 3.0) * scale
                    guard abs(gDC) > 1e-14 || abs(gHF) > 1e-14 else { continue }

                    let dSamp = max(1.0, (path.delaySeconds - advanceSec) * sampleRate)
                    let baseF = Darwin.floor(dSamp)
                    let base = Int(baseF)
                    guard base - 1 < N else { continue }
                    let u = dSamp - baseF
                    let w0 = -u * (u - 1.0) * (u - 2.0) / 6.0
                    let w1 =  (u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0
                    let w2 = -(u + 1.0) * u * (u - 2.0) / 2.0
                    let w3 =  (u + 1.0) * u * (u - 1.0) / 6.0

                    rawSH.withUnsafeMutableBufferPointer { buf in
                        encodeDirection(path.arrivalDirection, into: buf.baseAddress.unsafelyUnwrapped)
                    }
                    let shVec: Array<Float64>
                    if let orientation, orientation.maxDegree == maxDegree {
                        rawSH.withUnsafeBufferPointer { inBuf in
                            rotSH.withUnsafeMutableBufferPointer { outBuf in
                                orientation.apply(input: inBuf.baseAddress.unsafelyUnwrapped,
                                                  output: outBuf.baseAddress.unsafelyUnwrapped,
                                                  transpose: transposeOrientation)
                            }
                        }
                        shVec = rotSH
                    } else {
                        shVec = rawSH
                    }
                    taps.append(PreparedTap(base: base, w: SIMD4(w0, w1, w2, w3), gDCBase: gDC, gHFBase: gHF, sh: shVec))
                }

                for ch in 0..<nCh {
                    for i in 0..<N {
                        dcImpulse[i] = 0.0
                        hfImpulse[i] = 0.0
                    }
                    for tp in taps {
                        let yCh = tp.sh[ch]
                        guard abs(yCh) > 1e-15 else { continue }
                        let dc = tp.gDCBase * yCh
                        let hf = tp.gHFBase * yCh
                        let i0 = tp.base - 1
                        if i0 >= 0 && i0 < N {
                            dcImpulse[i0] += dc * tp.w[0]
                            hfImpulse[i0] += hf * tp.w[0]
                        }
                        if tp.base >= 0 && tp.base < N {
                            dcImpulse[tp.base] += dc * tp.w[1]
                            hfImpulse[tp.base] += hf * tp.w[1]
                        }
                        if tp.base + 1 < N {
                            dcImpulse[tp.base + 1] += dc * tp.w[2]
                            hfImpulse[tp.base + 1] += hf * tp.w[2]
                        }
                        if tp.base + 2 < N {
                            dcImpulse[tp.base + 2] += dc * tp.w[3]
                            hfImpulse[tp.base + 2] += hf * tp.w[3]
                        }
                    }

                    // Run exact Jot 1-pole shelf filter:
                    // y[n] = 0.5*(1-p)*(dc[n] + dc[n-1]) + 0.5*(1+p)*(hf[n] - hf[n-1]) + p * y[n-1]
                    let outBase = (z * nCh + ch) * N
                    let cDC = 0.5 * (1.0 - pole)
                    let cHF = 0.5 * (1.0 + pole)
                    var prevDC = 0.0
                    var prevHF = 0.0
                    var yPrev = 0.0
                    for n in 0..<N {
                        let xDC = dcImpulse[n]
                        let xHF = hfImpulse[n]
                        let y = cDC * (xDC + prevDC) + cHF * (xHF - prevHF) + pole * yPrev
                        prevDC = xDC
                        prevHF = xHF
                        yPrev = y
                        irs[outBase + n] = y
                    }
                }
            }

            // 2) Add isotropic diffuse Spherical-Harmonic FDN late tail when requested
            if includeFDN {
                var baseFDN = fdn ?? imageSource.makeFDN(sampleRate: sampleRate, lineCount: 16)
                baseFDN.predelaySeconds = max(0.0, baseFDN.predelaySeconds - advanceSec)
                let durationSec = Float64(N) / sampleRate

                // Generate Q = max(16, 2 * nCh) quasi-uniform Fibonacci plane-wave incidence directions on S²
                // with independent decorrelated FDN streams so the diffuse SH covariance matches exact
                // `(degreeScale(l)² / (2l + 1)) * δ_{ll'} δ_{mm'}` up to degree `maxDegree`!
                let qCount = max(16, 2 * nCh)
                let invSqrtQ = 1.0 / Float64(qCount).squareRoot()
                var qSH = Array<Array<Float64>>()
                qSH.reserveCapacity(qCount)

                var dirStreams = Array<Array<Float64>>()
                dirStreams.reserveCapacity(qCount)

                for q in 0..<qCount {
                    let zVal = 1.0 - (2.0 * Float64(q) + 1.0) / Float64(qCount)
                    let rXY = max(0.0, 1.0 - zVal * zVal).squareRoot()
                    let phi = Float64(q) * 2.39996322972865332
                    let uDir = SIMD3<Float64>(rXY * Darwin.cos(phi), rXY * Darwin.sin(phi), zVal)

                    rawSH.withUnsafeMutableBufferPointer { buf in
                        encodeDirection(uDir, into: buf.baseAddress.unsafelyUnwrapped)
                    }
                    if let orientation, orientation.maxDegree == maxDegree {
                        rawSH.withUnsafeBufferPointer { inBuf in
                            rotSH.withUnsafeMutableBufferPointer { outBuf in
                                orientation.apply(input: inBuf.baseAddress.unsafelyUnwrapped,
                                                  output: outBuf.baseAddress.unsafelyUnwrapped,
                                                  transpose: transposeOrientation)
                            }
                        }
                        qSH.append(rotSH)
                    } else {
                        qSH.append(rawSH)
                    }

                    // Perturb prime delay window slightly per stream family so all Q streams are mutually uncorrelated
                    var qFDN = baseFDN
                    if q > 0 {
                        let jitter = 1.0 + 0.013 * Float64(q % 11) + 0.0031 * Float64(q / 11)
                        qFDN.delayLengths = baseFDN.delayLengths.enumerated().map { idx, d in
                            max(7, Int(Darwin.round(Float64(d) * jitter)) + 2 * ((q + idx) % 5))
                        }
                    }
                    dirStreams.append(qFDN.renderImpulseResponse(duration: durationSec).samples)
                }

                for (z, em) in emitters.enumerated() {
                    let txDiffuse = em.diffuseFieldGain * rho0 * invSqrtQ
                    for q in 0..<qCount {
                        let stream = dirStreams[q]
                        let sh = qSH[q]
                        let countS = min(N, stream.count)
                        // Alternate polarity deterministically per emitter z & direction q for multi-emitter decorrelation
                        let signZ: Float64 = (((z * 13 + q * 7) & 1) == 0) ? 1.0 : -1.0
                        let scaleQ = txDiffuse * signZ
                        for ch in 0..<nCh {
                            let w = scaleQ * sh[ch]
                            guard abs(w) > 1e-15 else { continue }
                            let baseIdx = (z * nCh + ch) * N
                            for n in 0..<countS {
                                irs[baseIdx + n] += w * stream[n]
                            }
                        }
                    }
                }
            }

            return irs
        }

        /// Synthesize `(maxDegree + 1)²` Ambisonic `GA.ImpulseResponse` channels for a single emitter.
        public func encodeImpulseResponses(
            imageSource: GA.ImageSource3D,
            emitter: GA.Transducer3D,
            listenerPosition: SIMD3<Float64>,
            orientation: SHRotation? = nil,
            transposeOrientation: Bool = false,
            sampleRate: Float64 = 48_000.0,
            duration: Float64 = 1.0,
            directPath: GA.DirectPathPolicy = .freeField,
            includeFDN: Bool = true,
            fdn: GA.FDN? = nil,
            shelfCrossoverHz: Float64 = 1800.0
        ) -> Array<GA.ImpulseResponse> {
            let frames = max(1, Int(Darwin.ceil(duration * sampleRate)))
            let flat = synthesizeMIMOIRs(
                imageSource: imageSource,
                emitters: [emitter],
                listenerPosition: listenerPosition,
                orientation: orientation,
                transposeOrientation: transposeOrientation,
                sampleRate: sampleRate,
                firLength: frames,
                directPath: directPath,
                includeFDN: includeFDN,
                fdn: fdn,
                shelfCrossoverHz: shelfCrossoverHz
            )
            let nCh = channelCount
            return (0..<nCh).map { ch in
                let start = ch * frames
                return GA.ImpulseResponse(sampleRate: sampleRate, samples: Array(flat[start..<(start + frames)]))
            }
        }

        /// Build a ready-to-run RT-safe `DSP.MIMOConvolver` rendering `emitters` directly into `(maxDegree + 1)²`
        /// Ambisonic channels (supports up to `maxDegree = 4`, i.e., 25-channel 4th-order Ambisonics!).
        public func makeConvolver(
            imageSource: GA.ImageSource3D,
            emitters: Array<GA.Transducer3D>,
            listenerPosition: SIMD3<Float64>,
            orientation: SHRotation? = nil,
            transposeOrientation: Bool = false,
            sampleRate: Float64 = 48_000.0,
            firLength: Int = 4096,
            crossfadeSamples: Int = 256,
            directPath: GA.DirectPathPolicy = .freeField,
            includeFDN: Bool = true,
            fdn: GA.FDN? = nil
        ) -> MIMOConvolver? {
            let nCh = channelCount
            guard !emitters.isEmpty, nCh <= MIMOConvolver.maxOutputs else { return nil }
            let pow2Len = nextPow2AtLeast64(firLength)
            let irs = synthesizeMIMOIRs(
                imageSource: imageSource,
                emitters: emitters,
                listenerPosition: listenerPosition,
                orientation: orientation,
                transposeOrientation: transposeOrientation,
                sampleRate: sampleRate,
                firLength: pow2Len,
                directPath: directPath,
                includeFDN: includeFDN,
                fdn: fdn
            )
            return MIMOConvolver(inputCount: emitters.count,
                                 outputCount: nCh,
                                 irs: irs,
                                 firLength: pow2Len,
                                 crossfadeSamples: crossfadeSamples)
        }

        // MARK: - 3D Spherical Harmonic Rotation & Virtual-Microphone / Beam Decoding

        /// Rotate `(maxDegree + 1)²`-channel Ambisonic impulse responses by `rotation ∈ SO(3)` via `MUSE.Special.SHRotation`.
        public func rotate(
            ambisonics: Array<GA.ImpulseResponse>,
            rotation: simd_double3x3,
            transpose: Bool = false
        ) -> Array<GA.ImpulseResponse> {
            let nCh = channelCount
            guard ambisonics.count >= nCh else { return ambisonics }
            let frames = ambisonics[0].samples.count
            let fs = ambisonics[0].sampleRate
            let rot = SHRotation(maxDegree: maxDegree,
                                 rotation: rotation,
                                 normalization: normalization,
                                 condonShortley: condonShortley)

            var out = (0..<nCh).map { _ in Array<Float64>(repeating: 0.0, count: frames) }
            var inVec = Array<Float64>(repeating: 0.0, count: nCh)
            var outVec = Array<Float64>(repeating: 0.0, count: nCh)

            inVec.withUnsafeMutableBufferPointer { inBuf in
                outVec.withUnsafeMutableBufferPointer { outBuf in
                    let pIn = inBuf.baseAddress.unsafelyUnwrapped
                    let pOut = outBuf.baseAddress.unsafelyUnwrapped
                    for f in 0..<frames {
                        for ch in 0..<nCh { pIn[ch] = ambisonics[ch].samples[f] }
                        rot.apply(input: pIn, output: pOut, transpose: transpose)
                        for ch in 0..<nCh { out[ch][f] = pOut[ch] }
                    }
                }
            }
            return out.map { GA.ImpulseResponse(sampleRate: fs, samples: $0) }
        }

        /// Compute exact `(maxDegree + 1)²` Ambisonic decoding weights for a 1st-order virtual `GA.Transducer3D`
        /// (`G(θ) = (1 - p) + p cos(θ)`), invariant under `.sn3d`, `.n3d`, and `.orthonormal` normalizations.
        public func decoderWeights(for receiver: GA.Transducer3D) -> Array<Float64> {
            let nCh = channelCount
            var w = Array<Float64>(repeating: 0.0, count: nCh)
            let p = min(max(receiver.polarPattern, 0.0), 1.0)
            let alpha0 = normalization.degreeScale(degree: 0)
            w[0] = (1.0 - p) / alpha0

            if maxDegree >= 1, p > 1e-12, simd.length_squared(receiver.direction) > 1e-24 {
                let yDir = encodeDirection(receiver.direction)
                let alpha1 = normalization.degreeScale(degree: 1)
                let invAlpha1Sq = p / (alpha1 * alpha1)
                for m in -1...1 {
                    let acn = SphericalHarmonics.acnIndex(degree: 1, order: m)
                    w[acn] = invAlpha1Sq * yDir[acn]
                }
            }
            return w
        }

        /// Compute `(maxDegree + 1)²` higher-order axisymmetric beamformer weights `G(θ) = Σ_{l=0}^L a_l P_l(cos θ)`
        /// steered along `direction` (defaults to order-`L` hypercardioid `a_l = (2l + 1)/(L + 1)²` with `G(0) = 1`
        /// and maximum directivity factor `DF = (L + 1)²`).
        public func beamWeights(
            direction: SIMD3<Float64>,
            orderWeights: Array<Float64>? = nil
        ) -> Array<Float64> {
            let nCh = channelCount
            let yDir = encodeDirection(direction)
            let denom = Float64((maxDegree + 1) * (maxDegree + 1))
            var w = Array<Float64>(repeating: 0.0, count: nCh)
            for l in 0...maxDegree {
                let aL: Float64
                if let orderWeights, l < orderWeights.count {
                    aL = orderWeights[l]
                } else {
                    aL = Float64(2 * l + 1) / denom
                }
                let alphaL = normalization.degreeScale(degree: l)
                let scaleL = aL / (alphaL * alphaL)
                for m in -l...l {
                    let acn = SphericalHarmonics.acnIndex(degree: l, order: m)
                    w[acn] = scaleL * yDir[acn]
                }
            }
            return w
        }

        /// Decode `(maxDegree + 1)²` Ambisonic `GA.ImpulseResponse` channels onto virtual `GA.Transducer3D` microphones/speakers.
        public func decode(
            ambisonics: Array<GA.ImpulseResponse>,
            receivers: Array<GA.Transducer3D>
        ) -> Array<GA.ImpulseResponse> {
            let nCh = channelCount
            guard ambisonics.count >= nCh, !receivers.isEmpty else { return [] }
            let frames = ambisonics[0].samples.count
            let fs = ambisonics[0].sampleRate

            return receivers.map { rx in
                let w = decoderWeights(for: rx)
                var samples = Array<Float64>(repeating: 0.0, count: frames)
                for ch in 0..<nCh {
                    let wCh = w[ch]
                    guard abs(wCh) > 1e-15 else { continue }
                    let src = ambisonics[ch].samples
                    for f in 0..<frames {
                        samples[f] += wCh * src[f]
                    }
                }
                return GA.ImpulseResponse(sampleRate: fs, samples: samples)
            }
        }

        /// 100% RT-safe (zero allocations, zero locks): decode planar `(maxDegree + 1)²` Ambisonics into planar
        /// receiver/speaker outputs using a precomputed row-major `[receiverCount * channelCount]` decoder matrix.
        public func decode(
            ambisonicsPlanar: UnsafePointer<Float64>,
            ambisonicStride: Int,
            outputPlanar: UnsafeMutablePointer<Float64>,
            outputStride: Int,
            frames: Int,
            decoderMatrix: UnsafePointer<Float64>,
            receiverCount: Int,
            accumulate: Bool = false
        ) {
            let nCh = channelCount
            guard frames > 0, receiverCount > 0, ambisonicStride >= frames, outputStride >= frames else { return }
            for r in 0..<receiverCount {
                let outRow = outputPlanar.advanced(by: r * outputStride)
                if !accumulate {
                    Darwin.memset(outRow, 0, frames * MemoryLayout<Float64>.stride)
                }
                let wRow = decoderMatrix.advanced(by: r * nCh)
                for ch in 0..<nCh {
                    let w = wRow[ch]
                    guard abs(w) > 1e-15 else { continue }
                    let inRow = ambisonicsPlanar.advanced(by: ch * ambisonicStride)
                    for f in 0..<frames {
                        outRow[f] = outRow[f].addingProduct(w, inRow[f])
                    }
                }
            }
        }
    }

    // MARK: - RT-Safe Lock-Free 3D Ambisonic Orientation Rotator (`GA.AmbisonicRotator3D`)

    /// 100% RT-safe lock-free 3D Spherical-Harmonic audio stream rotator (`MUSE.Special.SHRotation` with 4-slot
    /// staging and C1 raised-cosine audio-thread crossfade).
    public final class AmbisonicRotator3D: @unchecked Sendable {
        private static let slotCount = 4

        private struct RTRotatorState {
            var currentSlot: Int
            var previousSlot: Int
            var fadeRemaining: Int
            var started: Bool
        }

        public let maxDegree: Int
        public let channelCount: Int
        public let condonShortley: Bool
        public let crossfadeSamples: Int

        private let blockElementCount: Int
        /// Raw C aligned buffer holding `4 * blockElementCount` + `3 * channelCount` scratch values.
        private let slab: UnsafeMutablePointer<Float64>
        private let rtState: UnsafeMutablePointer<RTRotatorState>
        private let slotBusy0: Atomic<Bool>
        private let slotBusy1: Atomic<Bool>
        private let slotBusy2: Atomic<Bool>
        private let slotBusy3: Atomic<Bool>
        private let pendingSlot: Atomic<Int>

        public init?(maxDegree: Int = 3,
                     initialRotation: simd_double3x3 = matrix_identity_double3x3,
                     condonShortley: Bool = false,
                     crossfadeSamples: Int = 128) {
            let L = max(0, maxDegree)
            let nCh = SphericalHarmonics.componentCount(maxDegree: L)
            let nBlk = SHRotation.totalBlockElements(maxDegree: L)
            let totalDoubles = Self.slotCount * nBlk + 3 * nCh
            guard let mem = allocateAmbisonicAligned(count: totalDoubles),
                  let stRaw = Darwin.calloc(1, MemoryLayout<RTRotatorState>.stride) else {
                return nil
            }
            let st = stRaw.assumingMemoryBound(to: RTRotatorState.self)
            st.pointee = RTRotatorState(currentSlot: 0, previousSlot: 0, fadeRemaining: 0, started: false)

            self.maxDegree = L
            self.channelCount = nCh
            self.condonShortley = condonShortley
            self.crossfadeSamples = max(0, crossfadeSamples)
            self.blockElementCount = nBlk
            self.slab = mem
            self.rtState = st
            self.slotBusy0 = Atomic<Bool>(true)
            self.slotBusy1 = Atomic<Bool>(false)
            self.slotBusy2 = Atomic<Bool>(false)
            self.slotBusy3 = Atomic<Bool>(false)
            self.pendingSlot = Atomic<Int>(-1)

            writeRotationBlocks(rotation: initialRotation, intoSlot: 0)
        }

        deinit {
            Darwin.free(slab)
            Darwin.free(rtState)
        }

        private func tryAcquireFreeSlot() -> Int? {
            if !slotBusy0.exchange(true, ordering: .acquiringAndReleasing) { return 0 }
            if !slotBusy1.exchange(true, ordering: .acquiringAndReleasing) { return 1 }
            if !slotBusy2.exchange(true, ordering: .acquiringAndReleasing) { return 2 }
            if !slotBusy3.exchange(true, ordering: .acquiringAndReleasing) { return 3 }
            return nil
        }

        @inline(__always)
        private func releaseSlot(_ slot: Int) {
            switch slot {
            case 0: slotBusy0.store(false, ordering: .releasing)
            case 1: slotBusy1.store(false, ordering: .releasing)
            case 2: slotBusy2.store(false, ordering: .releasing)
            case 3: slotBusy3.store(false, ordering: .releasing)
            default: break
            }
        }

        private func writeRotationBlocks(rotation: simd_double3x3, intoSlot slot: Int) {
            let rot = SHRotation(maxDegree: maxDegree, rotation: rotation, normalization: .sn3d, condonShortley: condonShortley)
            let dst = slab.advanced(by: slot * blockElementCount)
            for l in 0...maxDegree {
                let dim = 2 * l + 1
                let base = SHRotation.blockOffset(degree: l)
                for r in -l...l {
                    for c in -l...l {
                        dst[base + (r + l) * dim + (c + l)] = rot.element(degree: l, row: r, column: c)
                    }
                }
            }
        }

        /// Control/head-tracking thread: stage a new `SO(3)` orientation lock-freely for clickless audio-thread crossfade.
        @discardableResult
        public func setOrientation(rotation: simd_double3x3) -> Bool {
            guard let slot = tryAcquireFreeSlot() else { return false }
            writeRotationBlocks(rotation: rotation, intoSlot: slot)
            let old = pendingSlot.exchange(slot, ordering: .acquiringAndReleasing)
            if old >= 0 { releaseSlot(old) }
            return true
        }

        /// Control/head-tracking thread: stage a new unit-quaternion orientation lock-freely.
        @discardableResult
        public func setOrientation(quaternion: simd_quatd) -> Bool {
            setOrientation(rotation: simd_matrix3x3(quaternion.normalized))
        }

        @inline(__always)
        private func applySlotBlocks(slot: Int,
                                     inVec: UnsafePointer<Float64>,
                                     outVec: UnsafeMutablePointer<Float64>,
                                     transpose: Bool) {
            let blocks = slab.advanced(by: slot * blockElementCount)
            for l in 0...maxDegree {
                let dim = 2 * l + 1
                let acnBase = l * l
                let blkBase = SHRotation.blockOffset(degree: l)
                if !transpose {
                    for r in 0..<dim {
                        var s = 0.0
                        let rowOff = blkBase + r * dim
                        for c in 0..<dim {
                            s = s.addingProduct(blocks[rowOff + c], inVec[acnBase + c])
                        }
                        outVec[acnBase + r] = s
                    }
                } else {
                    for r in 0..<dim {
                        var s = 0.0
                        for c in 0..<dim {
                            s = s.addingProduct(blocks[blkBase + c * dim + r], inVec[acnBase + c])
                        }
                        outVec[acnBase + r] = s
                    }
                }
            }
        }

        /// 100% RT-safe (zero allocations, zero locks, in-place alias-safe): rotate planar `(maxDegree + 1)²`-channel
        /// Ambisonic audio (`[channelCount × stride]`).
        public func process(inputPlanar: UnsafePointer<Float64>,
                            inputStride: Int,
                            outputPlanar: UnsafeMutablePointer<Float64>,
                            outputStride: Int,
                            frames: Int,
                            transpose: Bool = false) {
            guard frames > 0, inputStride >= frames, outputStride >= frames else { return }
            let nCh = channelCount
            let scratchBase = slab.advanced(by: Self.slotCount * blockElementCount)
            let inFrame = scratchBase
            let curOut = inFrame.advanced(by: nCh)
            let prevOut = curOut.advanced(by: nCh)

            let wasStarted = rtState.pointee.started
            rtState.pointee.started = true

            if rtState.pointee.fadeRemaining == 0 {
                let next = pendingSlot.exchange(-1, ordering: .acquiringAndReleasing)
                if next >= 0 {
                    let oldCur = rtState.pointee.currentSlot
                    rtState.pointee.previousSlot = oldCur
                    rtState.pointee.currentSlot = next
                    if wasStarted && crossfadeSamples > 0 {
                        rtState.pointee.fadeRemaining = crossfadeSamples
                    } else {
                        releaseSlot(oldCur)
                        rtState.pointee.fadeRemaining = 0
                    }
                }
            }

            let curSlot = rtState.pointee.currentSlot
            for f in 0..<frames {
                for ch in 0..<nCh {
                    inFrame[ch] = inputPlanar[ch * inputStride + f]
                }
                if rtState.pointee.fadeRemaining > 0 {
                    let prevSlot = rtState.pointee.previousSlot
                    let u = 1.0 - Float64(rtState.pointee.fadeRemaining) / Float64(max(1, crossfadeSamples))
                    let alpha = 0.5 * (1.0 - Darwin.cos(.pi * u))
                    let oneMinusAlpha = 1.0 - alpha
                    applySlotBlocks(slot: curSlot, inVec: inFrame, outVec: curOut, transpose: transpose)
                    applySlotBlocks(slot: prevSlot, inVec: inFrame, outVec: prevOut, transpose: transpose)
                    for ch in 0..<nCh {
                        outputPlanar[ch * outputStride + f] = alpha * curOut[ch] + oneMinusAlpha * prevOut[ch]
                    }
                    rtState.pointee.fadeRemaining -= 1
                    if rtState.pointee.fadeRemaining == 0 {
                        releaseSlot(prevSlot)
                    }
                } else {
                    applySlotBlocks(slot: curSlot, inVec: inFrame, outVec: curOut, transpose: transpose)
                    for ch in 0..<nCh {
                        outputPlanar[ch * outputStride + f] = curOut[ch]
                    }
                }
            }
        }
    }
}

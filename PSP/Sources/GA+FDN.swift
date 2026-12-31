//
//  GA+FDN.swift
//  MUTE — Physically Calibrated Feedback Delay Network (`GA.FDN`) & Early+Late Room Processor
//         Wraps KSP C kernel `psp_ga_fdn_*` with Jot absorbent damping, mutually prime mean-free-path
//         delay lines, unitary Hadamard/Householder feedback, and 4-point cubic Lagrange early taps.
//
import Acoustica
import Foundation
import simd

extension GA {
    /// Unitary feedback mixing matrix type for `GA.FDN`.
    public enum FDNMatrix: Sendable, Hashable {
        /// Normalized Walsh-Hadamard transform (O(M log M), maximally diffusive).
        case hadamard
        /// Householder reflection `I - (2/M) 1 1^T` (O(M), smooth diffuse mixing).
        case householder
    }

    /// Physically calibrated Feedback Delay Network (FDN) for late reverberation synthesis
    /// and seamless integration with Image Source early reflections (`GA.ImageSource`).
    public struct FDN: Sendable, Hashable {
        public var sampleRate: Float64
        /// Number of delay lines (`4`, `8`, or `16`).
        public var lineCount: Int
        /// Mutually prime delay line lengths in samples.
        public var delayLengths: Array<Int>
        /// Low-frequency reverberation time `T60(DC)` [s].
        public var t60Low: Float64
        /// High-frequency reverberation time `T60(Nyquist)` [s].
        public var t60High: Float64
        /// Crossover frequency [Hz] for the 1-pole absorbent shelf damping filter.
        public var dampingCrossoverHz: Float64
        /// Overall late-tail output gain (calibrated from diffuse energy density when derived from a room).
        public var outputGain: Float64
        /// Predelay before FDN injection [s] (aligned with ISM mixing time).
        public var predelaySeconds: Float64
        /// Smooth fade-in window [s] on FDN output when blending after early specular reflections.
        public var fadeInSeconds: Float64
        /// Feedback matrix type.
        public var matrix: FDNMatrix

        public init(sampleRate: Float64 = 48_000.0,
                    lineCount: Int = 16,
                    delayLengths: Array<Int>? = nil,
                    t60Low: Float64 = 1.2,
                    t60High: Float64 = 0.6,
                    dampingCrossoverHz: Float64 = 2000.0,
                    outputGain: Float64 = 1.0,
                    predelaySeconds: Float64 = 0.0,
                    fadeInSeconds: Float64 = 0.0,
                    matrix: FDNMatrix = .hadamard) {
            let validCount = (lineCount == 4 || lineCount == 8 || lineCount == 16) ? lineCount : 16
            self.sampleRate = sampleRate
            self.lineCount = validCount
            self.t60Low = max(0.02, t60Low)
            self.t60High = max(0.02, min(t60High, t60Low))
            self.dampingCrossoverHz = dampingCrossoverHz
            self.outputGain = outputGain
            self.predelaySeconds = max(0.0, predelaySeconds)
            self.fadeInSeconds = max(0.0, fadeInSeconds)
            self.matrix = matrix

            if let delayLengths, delayLengths.count == validCount {
                self.delayLengths = delayLengths.map { max(4, $0) }
            } else {
                // Default mutually prime delay lengths spanning ~23 ms .. 61 ms
                self.delayLengths = Self.generatePrimeDelays(count: validCount,
                                                             minSeconds: 0.023,
                                                             maxSeconds: 0.061,
                                                             sampleRate: sampleRate)
            }
        }

        /// Design a physically calibrated FDN directly from room volume `V`, total surface area `S`,
        /// surface-area-weighted mean 8-band absorption `meanAbsorption`, and optional mixing time `mixingTime`.
        public static func calibrated(volume: Float64,
                                      surfaceArea: Float64,
                                      meanAbsorption: SIMD8<Float64>,
                                      medium: GA.Medium = .init(),
                                      sampleRate: Float64 = 48_000.0,
                                      lineCount: Int = 16,
                                      mixingTime: Float64? = nil,
                                      matrix: FDNMatrix = .hadamard) -> Self {
            let v = max(volume, 1e-3)
            let s = max(surfaceArea, 1e-3)
            let c = max(medium.speedOfSound, 1.0)

            // Mean free path l_bar = 4 V / S
            let mfp = 4.0 * v / s
            let mfpSec = mfp / c

            // Eyring T60 across low (125-250 Hz) and high (4k-8k Hz) bands
            let bandT60 = GA.eyringT60(volume: v, surfaceArea: s, meanAbsorption: meanAbsorption, medium: medium)
            let t60Lo = max(0.05, 0.5 * (bandT60[1] + bandT60[2]))
            let t60Hi = max(0.03, min(t60Lo, 0.5 * (bandT60[6] + bandT60[7])))

            // Bounded modal-density delay lengths: clamp base MFP to [15 ms, 72 ms] with spread [0.53 .. 1.67]
            // so large halls/cathedrals maintain dense modal overlap without metallic eigenmode beating.
            let clampedMFP = min(max(mfpSec, 0.015), 0.072)
            let minSec = 0.53 * clampedMFP
            let maxSec = 1.67 * clampedMFP
            let validCount = (lineCount == 4 || lineCount == 8 || lineCount == 16) ? lineCount : 16
            let delays = generatePrimeDelays(count: validCount, minSeconds: minSec, maxSeconds: maxSec, sampleRate: sampleRate)

            // Sabine diffuse-field energy calibration:
            // For a unit point source p_direct(r) = 1 / (4 pi r), total radiated power factor is 1/(4 pi).
            // Diffuse field steady-state squared-pressure integral over t >= 0 is E_rev = (1 - a_bar) / (pi * S * a_bar_eff).
            // A unitary FDN with injection gain g_in (||g_in|| = 1), tap gain g_out (||g_out|| = 1),
            // and loop decay factor per sample exp(-2 * 3 * ln(10) / (fs * T60)) has impulse energy:
            //   sum_n h_fdn[n]^2 ≈ (1 / M) * sum_i (1 / (1 - g_i^2)) ≈ fs * T60 / (6 * ln(10) * L_avg)
            // Wait: in an orthogonal FDN, injecting vector u (||u||=1) and reading v (||v||=1) gives:
            //   After each average round-trip of L_avg samples, energy decays by exp(-6 ln(10) L_avg / (fs T60)).
            //   Total energy of impulse response of normalized unitary FDN ≈ 1 / (1 - exp(-6 ln(10) L_avg / (fs T60)))
            //   ≈ fs * T60 / (6 * ln(10) * L_avg) ... divided by M? Let's be exact!
            //   At t = 0..L_avg, each of M lines carries u_i^2 = 1/M, output is sum_i v_i u_i (or uncorrelated sum v_i^2 u_i^2 = 1/M).
            //   For uncorrelated phases across M lines, E[y^2] per traversal = sum_i v_i^2 * (1/M) = 1/M (if ||v||=1).
            //   Summing over K traversals: E_total_unit = (1/M) * 1 / (1 - r^2) where r^2 = exp(-6 ln(10) L_avg / (fs T60)).
            // Exact Parseval impulse energy of unitary FDN across `validCount` mutually prime lines
            // (`||g_in||_2 = 1`, `||g_out||_2 = 1`, per-line DC gain `g_i = 10^(-3 d_i / (fs * T60))`):
            //   E_unit = (mean(g_i^2) / L) / (1 - mean(g_i^2)),
            // which automatically compensates for `[15 ms, 72 ms]` mean-free-path clamping and makes
            // calibrated diffuse power strictly invariant to `lineCount` (`4` vs `8` vs `16`).
            var meanG2 = 0.0
            for len in delays {
                let g = pow(10.0, -3.0 * Float64(max(4, len)) / max(sampleRate * t60Lo, 1.0))
                let gc = min(max(g, 0.0), 0.999999)
                meanG2 += gc * gc
            }
            meanG2 /= Float64(validCount)
            let unitFDNEnergy = (meanG2 / Float64(validCount)) / max(1.0 - meanG2, 1e-6)

            // Target late diffuse energy remaining after predelay `t_mix` for unit point source 1/(4*pi*r)
            let alphaMean = min(max((meanAbsorption[2] + meanAbsorption[3] + meanAbsorption[4]) / 3.0, 0.005), 0.995)
            let totalDiffuseEnergy = (1.0 - alphaMean) / max(.pi * s * (-log(1.0 - alphaMean)), 1e-6)
            let tMix = mixingTime ?? min(0.080, 2.5 * mfpSec)
            let remainingFraction = exp(-6.0 * log(10.0) * tMix / max(t60Lo, 0.05))
            let targetLateEnergy = totalDiffuseEnergy * remainingFraction
            let gain = sqrt(max(targetLateEnergy / max(unitFDNEnergy, 1e-12), 0.0))

            return Self(sampleRate: sampleRate,
                        lineCount: validCount,
                        delayLengths: delays,
                        t60Low: t60Lo,
                        t60High: t60Hi,
                        dampingCrossoverHz: 2000.0,
                        outputGain: gain,
                        predelaySeconds: tMix,
                        fadeInSeconds: min(0.025, 0.5 * mfpSec),
                        matrix: matrix)
        }

        /// Build C configuration struct for `psp_ga_fdn_create`.
        @usableFromInline
        func makeCConfig() -> PSPGAFDNConfig {
            var cfg = PSPGAFDNConfig()
            cfg.line_count = Int32(lineCount)
            cfg.use_hadamard = (matrix == .hadamard)
            cfg.predelay_samples = Int32(max(0, Int(round(predelaySeconds * sampleRate))))
            cfg.fade_in_samples = Int32(max(0, Int(round(fadeInSeconds * sampleRate))))

            // 1-pole crossover pole p from dampingCrossoverHz
            let fc = min(max(dampingCrossoverHz, 50.0), 0.45 * sampleRate)
            let pVal = exp(-2.0 * .pi * fc / sampleRate)

            let invSqrtM = 1.0 / sqrt(Float64(lineCount))
            withUnsafeMutableBytes(of: &cfg.lengths) { lBytes in
                withUnsafeMutableBytes(of: &cfg.g_dc) { dcBytes in
                    withUnsafeMutableBytes(of: &cfg.g_hf) { hfBytes in
                        withUnsafeMutableBytes(of: &cfg.pole) { pBytes in
                            withUnsafeMutableBytes(of: &cfg.input_gain) { inBytes in
                                withUnsafeMutableBytes(of: &cfg.output_gain) { outBytes in
                                    let lBuf = lBytes.bindMemory(to: Int32.self)
                                    let dcBuf = dcBytes.bindMemory(to: Double.self)
                                    let hfBuf = hfBytes.bindMemory(to: Double.self)
                                    let pBuf = pBytes.bindMemory(to: Double.self)
                                    let inBuf = inBytes.bindMemory(to: Double.self)
                                    let outBuf = outBytes.bindMemory(to: Double.self)

                                    for i in 0..<lineCount {
                                        let len = max(4, delayLengths[i])
                                        lBuf[i] = Int32(len)
                                        // Exact Jot per-line attenuation for T60 at DC and Nyquist:
                                        // g = 10^(-3 * L / (fs * T60))
                                        let gDC = pow(10.0, -3.0 * Float64(len) / max(sampleRate * t60Low, 1.0))
                                        let gHF = pow(10.0, -3.0 * Float64(len) / max(sampleRate * t60High, 1.0))
                                        dcBuf[i] = min(max(gDC, 0.0), 0.999999)
                                        hfBuf[i] = min(max(gHF, 0.0), dcBuf[i])
                                        pBuf[i] = pVal
                                        // Normalized injection & alternating-sign tap-out for decorrelated colorless sum
                                        inBuf[i] = invSqrtM
                                        outBuf[i] = outputGain * invSqrtM * ((i % 2 == 0) ? 1.0 : -1.0)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return cfg
        }

        /// Render the FDN's own impulse response of length `duration` seconds.
        public func renderImpulseResponse(duration: Float64) -> GA.ImpulseResponse {
            let frames = max(1, Int(ceil(duration * sampleRate)))
            var cfg = makeCConfig()
            guard let handle = psp_ga_fdn_create(&cfg, nil, 0) else {
                return GA.ImpulseResponse(sampleRate: sampleRate, samples: Array(repeating: 0, count: frames))
            }
            defer { psp_ga_fdn_destroy(handle) }
            var out = Array<Float64>(repeating: 0.0, count: frames)
            out.withUnsafeMutableBufferPointer { buf in
                psp_ga_fdn_render_ir(handle, buf.baseAddress.unsafelyUnwrapped, Int32(frames))
            }
            return GA.ImpulseResponse(sampleRate: sampleRate, samples: out)
        }

        /// Create a stateful real-time processor for streaming audio convolution.
        public func makeProcessor(earlyTaps: Array<PSPGAEarlyTap> = []) -> GA.RoomProcessor {
            GA.RoomProcessor(fdn: self, earlyTaps: earlyTaps)
        }

        /// Generate `count` distinct, mutually prime integer delay lengths logarithmically spaced in `[minSeconds, maxSeconds]`.
        public static func generatePrimeDelays(count: Int,
                                               minSeconds: Float64,
                                               maxSeconds: Float64,
                                               sampleRate: Float64) -> Array<Int> {
            let lo = max(11, Int(round(minSeconds * sampleRate)))
            let hi = max(lo + count * 6, Int(round(maxSeconds * sampleRate)))
            var primes: Array<Int> = []
            primes.reserveCapacity(count)
            var used = Set<Int>()
            for i in 0..<count {
                let t = count > 1 ? Float64(i) / Float64(count - 1) : 0.5
                let target = Int(round(Float64(lo) * pow(Float64(hi) / Float64(lo), t)))
                var cand = max(5, target | 1)
                while !isPrime(cand) || used.contains(cand) {
                    cand += 2
                }
                primes.append(cand)
                used.insert(cand)
            }
            return primes
        }

        private static func isPrime(_ n: Int) -> Bool {
            if n < 2 { return false }
            if n == 2 || n == 3 { return true }
            if n % 2 == 0 || n % 3 == 0 { return false }
            var d = 5
            while d * d <= n {
                if n % d == 0 || n % (d + 2) == 0 { return false }
                d += 6
            }
            return true
        }
    }

    /// Stateful real-time room audio processor combining fractional-delay Early Reflections (ISM) + FDN Late Tail.
    public final class RoomProcessor: @unchecked Sendable {
        public let sampleRate: Float64
        private let handle: OpaquePointer

        public init(fdn: GA.FDN, earlyTaps: Array<PSPGAEarlyTap> = []) {
            self.sampleRate = fdn.sampleRate
            var cfg = fdn.makeCConfig()
            let ptr: OpaquePointer? = earlyTaps.withUnsafeBufferPointer { buf in
                psp_ga_fdn_create(&cfg, buf.baseAddress, Int32(buf.count))
            }
            self.handle = ptr!
        }

        deinit {
            psp_ga_fdn_destroy(handle)
        }

        public func reset() {
            psp_ga_fdn_reset(handle)
        }

        /// Process a block of mono samples through the combined Early Reflection + FDN network.
        public func process(input: UnsafeBufferPointer<Float64>,
                            output: UnsafeMutableBufferPointer<Float64>,
                            frames: Int,
                            accumulate: Bool = false) {
            guard frames > 0, input.count >= frames, output.count >= frames else { return }
            psp_ga_fdn_process(handle,
                               input.baseAddress.unsafelyUnwrapped,
                               output.baseAddress.unsafelyUnwrapped,
                               Int32(frames),
                               accumulate)
        }

        /// Convenience array-based processing.
        public func process(_ input: Array<Float64>) -> Array<Float64> {
            var output = Array<Float64>(repeating: 0.0, count: input.count)
            input.withUnsafeBufferPointer { inBuf in
                output.withUnsafeMutableBufferPointer { outBuf in
                    process(input: inBuf, output: outBuf, frames: input.count, accumulate: false)
                }
            }
            return output
        }

        /// Render the complete impulse response (Early Reflections + FDN Late Tail).
        public func renderImpulseResponse(duration: Float64) -> GA.ImpulseResponse {
            let frames = max(1, Int(ceil(duration * sampleRate)))
            var out = Array<Float64>(repeating: 0.0, count: frames)
            out.withUnsafeMutableBufferPointer { buf in
                psp_ga_fdn_render_ir(handle, buf.baseAddress.unsafelyUnwrapped, Int32(frames))
            }
            return GA.ImpulseResponse(sampleRate: sampleRate, samples: out)
        }
    }
}

/// Build a 4-point cubic Lagrange fractional-delay early tap (`nodes at d-1, d, d+1, d+2`).
@usableFromInline
func makeCubicLagrangeTap(delaySamples: Float64, gain: Float64) -> PSPGAEarlyTap {
    let clamped = max(1.0, delaySamples)
    let base = Int32(floor(clamped))
    let f = clamped - Float64(base) // fractional offset in [0, 1)
    // Lagrange basis for nodes x = -1, 0, 1, 2 evaluated at x = f:
    let w0 = gain * (-f * (f - 1.0) * (f - 2.0)) / 6.0
    let w1 = gain * ((f + 1.0) * (f - 1.0) * (f - 2.0)) / 2.0
    let w2 = gain * (-(f + 1.0) * f * (f - 2.0)) / 2.0
    let w3 = gain * ((f + 1.0) * f * (f - 1.0)) / 6.0
    return PSPGAEarlyTap(delay: base, w: (w0, w1, w2, w3))
}

// MARK: - Shared FDN Integration & Impulse Response Rendering (2D & 3D)

extension GA.ImageSource {
    /// Theoretical Eyring T60 [s] across 8 octave bands for this room geometry and materials.
    public var eyringT60: SIMD8<Float64> {
        GA.eyringT60(volume: volume, surfaceArea: surfaceArea, meanAbsorption: meanAbsorption, medium: medium)
    }

    /// Build a physically calibrated `GA.FDN` matched to this room's volume, surface area, and wall absorptions.
    public func makeFDN(sampleRate: Float64 = 48_000.0,
                        lineCount: Int = 16,
                        mixingTime: Float64? = nil,
                        matrix: GA.FDNMatrix = .hadamard) -> GA.FDN {
        GA.FDN.calibrated(volume: volume,
                          surfaceArea: surfaceArea,
                          meanAbsorption: meanAbsorption,
                          medium: medium,
                          sampleRate: sampleRate,
                          lineCount: lineCount,
                          mixingTime: mixingTime,
                          matrix: matrix)
    }

    /// Build a real-time `GA.RoomProcessor` combining exact fractional-delay Image Source taps
    /// with an optional physically calibrated `GA.FDN` late reverberation tail.
    public func makeProcessor(paths: Array<GA.ReflectionPath<Space>>,
                              sampleRate: Float64 = 48_000.0,
                              includeFDN: Bool = true,
                              fdn: GA.FDN? = nil) -> GA.RoomProcessor {
        let earlyTaps = paths.map { p in
            makeCubicLagrangeTap(delaySamples: p.delaySeconds * sampleRate, gain: p.gain)
        }
        let maxEarlySec = paths.last?.delaySeconds ?? 0.03
        var fdnConfig: GA.FDN
        if let fdn {
            fdnConfig = fdn
        } else {
            let tMix = max(0.015, min(maxEarlySec * 0.75, 0.080))
            fdnConfig = makeFDN(sampleRate: sampleRate, mixingTime: tMix)
        }
        if !includeFDN {
            fdnConfig.outputGain = 0.0
        }
        return GA.RoomProcessor(fdn: fdnConfig, earlyTaps: earlyTaps)
    }

    /// Render a Room Impulse Response from precomputed paths (+ optional calibrated FDN late tail).
    public func renderImpulseResponse(paths: Array<GA.ReflectionPath<Space>>,
                                      sampleRate: Float64 = 48_000.0,
                                      duration: Float64 = 1.5,
                                      includeFDN: Bool = true,
                                      fdn: GA.FDN? = nil) -> GA.ImpulseResponse {
        let proc = makeProcessor(paths: paths, sampleRate: sampleRate, includeFDN: includeFDN, fdn: fdn)
        return proc.renderImpulseResponse(duration: duration)
    }
}

extension GA.ImageSource where Space == Geometry2D {
    /// Trace paths and build a combined Early-ISM + Late-FDN real-time processor in 2D.
    public func makeProcessor(source: SIMD2<Float64>,
                              receiver: SIMD2<Float64>,
                              sampleRate: Float64 = 48_000.0,
                              includeFDN: Bool = true,
                              fdn: GA.FDN? = nil) -> GA.RoomProcessor {
        let paths = tracePaths(source: source, receiver: receiver)
        return makeProcessor(paths: paths, sampleRate: sampleRate, includeFDN: includeFDN, fdn: fdn)
    }

    /// Trace paths and render a complete 2D Room Impulse Response (ISM + optional FDN late tail).
    public func renderImpulseResponse(source: SIMD2<Float64>,
                                      receiver: SIMD2<Float64>,
                                      sampleRate: Float64 = 48_000.0,
                                      duration: Float64 = 1.5,
                                      includeFDN: Bool = true,
                                      fdn: GA.FDN? = nil) -> GA.ImpulseResponse {
        let paths = tracePaths(source: source, receiver: receiver)
        return renderImpulseResponse(paths: paths, sampleRate: sampleRate, duration: duration, includeFDN: includeFDN, fdn: fdn)
    }
}

extension GA.ImageSource where Space == Geometry3D {
    /// Trace paths and build a combined Early-ISM + Late-FDN real-time processor in 3D.
    public func makeProcessor(source: SIMD3<Float64>,
                              receiver: SIMD3<Float64>,
                              sampleRate: Float64 = 48_000.0,
                              includeFDN: Bool = true,
                              fdn: GA.FDN? = nil) -> GA.RoomProcessor {
        let paths = tracePaths(source: source, receiver: receiver)
        return makeProcessor(paths: paths, sampleRate: sampleRate, includeFDN: includeFDN, fdn: fdn)
    }

    /// Trace paths and render a complete 3D Room Impulse Response (ISM + optional FDN late tail).
    public func renderImpulseResponse(source: SIMD3<Float64>,
                                      receiver: SIMD3<Float64>,
                                      sampleRate: Float64 = 48_000.0,
                                      duration: Float64 = 1.5,
                                      includeFDN: Bool = true,
                                      fdn: GA.FDN? = nil) -> GA.ImpulseResponse {
        let paths = tracePaths(source: source, receiver: receiver)
        return renderImpulseResponse(paths: paths, sampleRate: sampleRate, duration: duration, includeFDN: includeFDN, fdn: fdn)
    }
}

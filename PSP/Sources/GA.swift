//
//  GA.swift
//  MUTE — Geometrical Acoustics Namespace (`GA`: Image Source + FDN, Metal Hardware Ray Tracing)
//         Follows the `Method.Model<Geometry>` architecture while keeping `Geometry` pure.
//
import Foundation
import Numerics
import simd

/// Geometrical Acoustics namespace (`GA.ImageSource<Space>`, `GA.RayTrace<Space>`, `GA.FDN`).
public enum GA {
    /// Standard 8 octave-band center frequencies [Hz]: 63, 125, 250, 500, 1000, 2000, 4000, 8000 Hz.
    public static let octaveBandFrequencies = SIMD8<Float64>(63, 125, 250, 500, 1000, 2000, 4000, 8000)

    /// Method-local spatial protocol for Geometrical Acoustics (`Geometry2D` / `Geometry3D` conform).
    public protocol Space: Geometry where Vector: SIMD, Vector.Scalar == Float64 {
        static var dimension: Int { get }
    }

    /// Surface acoustic properties across 8 octave bands (63 Hz .. 8000 Hz).
    public struct Material: Sendable, Hashable {
        /// Energy absorption coefficient `α ∈ [0, 1]` per octave band (0 = rigid mirror, 1 = anechoic).
        public var absorption: SIMD8<Float64>
        /// Diffuse scattering coefficient `s ∈ [0, 1]` per octave band (0 = pure specular, 1 = Lambertian diffuse).
        public var scattering: SIMD8<Float64>

        @inlinable
        public init(absorption: SIMD8<Float64>, scattering: SIMD8<Float64> = SIMD8(repeating: 0.1)) {
            self.absorption = absorption.clamped(lowerBound: SIMD8(repeating: 0), upperBound: SIMD8(repeating: 1))
            self.scattering = scattering.clamped(lowerBound: SIMD8(repeating: 0), upperBound: SIMD8(repeating: 1))
        }

        /// Broadband uniform absorption and scattering across all 8 octave bands.
        @inlinable
        public init(absorption: Float64, scattering: Float64 = 0.1) {
            self.init(absorption: SIMD8(repeating: absorption), scattering: SIMD8(repeating: scattering))
        }

        /// Pressure reflection amplitude `R = sqrt(1 - α)` per octave band.
        @inlinable
        public var pressureReflection: SIMD8<Float64> {
            var r = SIMD8<Float64>.zero
            for b in 0..<8 { r[b] = sqrt(max(0.0, 1.0 - absorption[b])) }
            return r
        }

        /// Energy reflection factor `1 - α` per octave band.
        @inlinable
        public var energyReflection: SIMD8<Float64> {
            SIMD8(repeating: 1.0) - absorption
        }

        /// Broadband mean absorption coefficient across mid/full bands.
        @inlinable
        public var meanAbsorption: Float64 {
            var s = 0.0
            for b in 0..<8 { s += absorption[b] }
            return s / 8.0
        }

        /// Broadband mean scattering coefficient.
        @inlinable
        public var meanScattering: Float64 {
            var s = 0.0
            for b in 0..<8 { s += scattering[b] }
            return s / 8.0
        }

        // MARK: Acoustic Material Presets (Typical Architectural Values, 63 Hz .. 8 kHz)

        public static let rigid         = Material(absorption: 0.0, scattering: 0.0)
        public static let open          = Material(absorption: 1.0, scattering: 0.0)
        public static let concrete      = Material(absorption: SIMD8(0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.05),
                                                   scattering: SIMD8(0.05, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20))
        public static let plaster       = Material(absorption: SIMD8(0.02, 0.02, 0.03, 0.04, 0.05, 0.05, 0.06, 0.07),
                                                   scattering: SIMD8(0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20))
        public static let wood          = Material(absorption: SIMD8(0.18, 0.15, 0.11, 0.10, 0.07, 0.06, 0.07, 0.08),
                                                   scattering: SIMD8(0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.25, 0.28))
        public static let carpet        = Material(absorption: SIMD8(0.02, 0.04, 0.08, 0.20, 0.35, 0.55, 0.65, 0.70),
                                                   scattering: SIMD8(0.05, 0.08, 0.12, 0.18, 0.25, 0.30, 0.35, 0.40))
        public static let curtain       = Material(absorption: SIMD8(0.05, 0.08, 0.22, 0.45, 0.60, 0.68, 0.70, 0.72),
                                                   scattering: SIMD8(0.10, 0.15, 0.22, 0.30, 0.38, 0.45, 0.50, 0.55))
        public static let acousticPanel = Material(absorption: SIMD8(0.12, 0.25, 0.55, 0.80, 0.90, 0.92, 0.90, 0.88),
                                                   scattering: SIMD8(0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45))
    }

    /// Air attenuation coefficient `m` [Np/m] in energy (`I(r) ~ exp(-m * r)`) across the 8 octave bands.
    public struct AirAbsorption: Sendable, Hashable {
        /// Energy attenuation coefficient `m` in Np/m per octave band (`I(r) = I0 * exp(-m * r)`, `p(r) = p0 * exp(-0.5 * m * r)`).
        public var energyNpPerMeter: SIMD8<Float64>

        @inlinable
        public init(energyNpPerMeter: SIMD8<Float64>) {
            self.energyNpPerMeter = pointwiseMax(energyNpPerMeter, SIMD8(repeating: 0))
        }

        /// Lossless air (ideal for exact analytical comparisons against BEM / FEM / Sabine).
        public static let none = AirAbsorption(energyNpPerMeter: .zero)

        /// Standard indoor air at 20 °C, 50% relative humidity (ISO 9613-1 values in Np/m for energy).
        public static let standard = AirAbsorption(
            energyNpPerMeter: SIMD8(0.00003, 0.00010, 0.00028, 0.00064, 0.00107, 0.00228, 0.00682, 0.02350)
        )

        /// Convert dB/m attenuation into energy Np/m (`m_Np = dB_per_m * ln(10) / 10`).
        public static func fromDecibelsPerMeter(_ dBPerMeter: SIMD8<Float64>) -> Self {
            AirAbsorption(energyNpPerMeter: dBPerMeter * (log(10.0) / 10.0))
        }
    }

    /// Acoustic propagation medium properties.
    public struct Medium: Sendable, Hashable {
        public var speedOfSound: Float64
        public var airDensity: Float64
        public var airAbsorption: AirAbsorption

        @inlinable
        public init(speedOfSound: Float64 = 343.0,
                    airDensity: Float64 = 1.204,
                    airAbsorption: AirAbsorption = .standard) {
            self.speedOfSound = speedOfSound
            self.airDensity = airDensity
            self.airAbsorption = airAbsorption
        }

        /// Lossless standard air (c = 343 m/s, no air absorption).
        public static let lossless = Medium(speedOfSound: 343.0, airDensity: 1.204, airAbsorption: .none)
    }

    /// A validated specular reflection path from source (or mirrored image source) to receiver.
    public struct ReflectionPath<Space: GA.Space>: Sendable, Hashable {
        public let imagePosition: Space.Vector
        public let distance: Float64
        public let delaySeconds: Float64
        public let order: Int
        public let wallTags: Array<Int>
        /// Broadband pressure gain (includes geometric spreading, wall reflection products, and air attenuation).
        public let gain: Float64
        /// Per-octave-band pressure gains (63 Hz .. 8 kHz).
        public let bandGains: SIMD8<Float64>
        /// Unit vector pointing from receiver toward the apparent image source.
        public let arrivalDirection: Space.Vector
        /// Unit vector pointing from the real source toward the first bounce point (or toward receiver for order 0).
        public let departureDirection: Space.Vector

        @inlinable
        public init(imagePosition: Space.Vector,
                    distance: Float64,
                    delaySeconds: Float64,
                    order: Int,
                    wallTags: Array<Int>,
                    gain: Float64,
                    bandGains: SIMD8<Float64>,
                    arrivalDirection: Space.Vector,
                    departureDirection: Space.Vector? = nil) {
            self.imagePosition = imagePosition
            self.distance = distance
            self.delaySeconds = delaySeconds
            self.order = order
            self.wallTags = wallTags
            self.gain = gain
            self.bandGains = bandGains
            self.arrivalDirection = arrivalDirection
            self.departureDirection = departureDirection ?? (-arrivalDirection)
        }
    }

    /// Time-frequency Energy Decay Histogram (Echogram) accumulated across 8 octave bands.
    public struct Echogram: Sendable, Hashable {
        public let binDuration: Float64
        public let binCount: Int
        /// Per-bin 8-octave-band acoustic energy density `[binIndex][band]`.
        public var bins: Array<SIMD8<Float64>>

        public init(binDuration: Float64, binCount: Int, bins: Array<SIMD8<Float64>>? = nil) {
            self.binDuration = binDuration
            self.binCount = binCount
            self.bins = bins ?? Array<SIMD8<Float64>>(repeating: .zero, count: max(0, binCount))
        }

        /// Physical energy normalization convention between ray-traced unit-power intensity (`1 / (4π r²)`)
        /// and 3D monopole Green's function squared pressure (`1 / (4π r)² = intensity / (4π)`).
        public enum EnergyNormalization: Sendable, Hashable {
            /// Unit-power acoustic intensity (`1 / (4π r²)` in 3D, `1 / (2π r)` in 2D) as stored directly in `bins`.
            case unitPowerIntensity
            /// 3D monopole Green's function squared pressure `1 / (4π r)² = intensity / (4π)`,
            /// matching `GA.ImageSource3D` and `GA.FDN.calibrated` (`0.0 dB` handover with zero `4π` jump).
            case monopoleGreen3D
        }

        /// Total energy summed across all bins for each octave band (unit-power intensity `1 / (4π r²)` in 3D).
        public var totalBandEnergy: SIMD8<Float64> {
            bins.reduce(.zero, +)
        }

        /// Total energy scaled to 3D monopole Green's function squared pressure `1 / (4π r)² = totalBandEnergy / (4π)`,
        /// directly comparable to `GA.ImageSource3D` path squared gains and `GA.FDN.calibrated`.
        public var monopoleGreen3DBandEnergy: SIMD8<Float64> {
            totalBandEnergy / (4.0 * .pi)
        }

        /// Broadband total energy (mean across the 8 octave bands per bin).
        public var broadbandBins: Array<Float64> {
            bins.map { v in
                var s = 0.0
                for b in 0..<8 { s += v[b] }
                return s / 8.0
            }
        }

        /// Schroeder backward-integrated Energy Decay Curve (EDC) in dB (normalized so peak = 0 dB) for octave band `band`.
        public func schroederEDC(band: Int) -> Array<Float64> {
            guard binCount > 0 else { return [] }
            let b = min(max(band, 0), 7)
            var edc = Array<Float64>(repeating: 0.0, count: binCount)
            var acc = 0.0
            for i in stride(from: binCount - 1, through: 0, by: -1) {
                acc += max(0.0, bins[i][b])
                edc[i] = acc
            }
            let peak = max(edc[0], 1e-30)
            return edc.map { e in 10.0 * log10(max(e / peak, 1e-12)) }
        }

        /// Estimate reverberation time T60 [s] for octave band `band` via linear regression on Schroeder EDC
        /// over `[startDB, endDB]` (default T20: `-5 dB` to `-25 dB`, extrapolated to `-60 dB`).
        public func t60(band: Int = 3, startDB: Float64 = -5.0, endDB: Float64 = -25.0) -> Float64? {
            let edc = schroederEDC(band: band)
            return Self.estimateT60(edcDB: edc, dt: binDuration, startDB: startDB, endDB: endDB)
        }

        /// Estimate T60 [s] for all 8 octave bands.
        public func bandT60(startDB: Float64 = -5.0, endDB: Float64 = -25.0) -> Array<Float64?> {
            (0..<8).map { t60(band: $0, startDB: startDB, endDB: endDB) }
        }

        /// Clarity index C80 [dB] for octave band `band` (ratio of energy in first 80 ms to energy after 80 ms).
        public func c80(band: Int = 3) -> Float64 {
            let b = min(max(band, 0), 7)
            let split = min(binCount, Int(round(0.080 / max(binDuration, 1e-9))))
            var early = 0.0, late = 0.0
            for i in 0..<binCount {
                if i < split { early += bins[i][b] } else { late += bins[i][b] }
            }
            return 10.0 * log10(max(early, 1e-30) / max(late, 1e-30))
        }

        /// Definition D50 ∈ [0, 1] for octave band `band` (energy in first 50 ms / total energy).
        public func d50(band: Int = 3) -> Float64 {
            let b = min(max(band, 0), 7)
            let split = min(binCount, Int(round(0.050 / max(binDuration, 1e-9))))
            var early = 0.0, total = 0.0
            for i in 0..<binCount {
                let e = bins[i][b]
                total += e
                if i < split { early += e }
            }
            return total > 1e-30 ? early / total : 0.0
        }

        /// Synthesize a playable time-domain Room Impulse Response from this echogram via stochastic velvet/Gaussian
        /// fine-structure shaping matched to the broadband energy envelope under `normalization`.
        public func synthesizeImpulseResponse(sampleRate: Float64 = 48_000.0,
                                              seed: UInt64 = 0x5EED_CAFE_1234_5678,
                                              normalization: EnergyNormalization = .unitPowerIntensity) -> ImpulseResponse {
            let totalSec = Float64(binCount) * binDuration
            let nSamples = max(1, Int(ceil(totalSec * sampleRate)))
            var out = Array<Float64>(repeating: 0.0, count: nSamples)
            let bb = broadbandBins
            let normScale: Float64 = switch normalization {
            case .unitPowerIntensity: 1.0
            case .monopoleGreen3D: 1.0 / (4.0 * .pi)
            }

            var rng = SplitMix64(seed: seed)
            let samplesPerBin = max(1.0, binDuration * sampleRate)

            for i in 0..<binCount {
                let energy = bb[i] * normScale
                guard energy > 1e-30 else { continue }
                let s0 = Int(floor(Float64(i) * samplesPerBin))
                let s1 = min(nSamples, max(s0 + 1, Int(floor(Float64(i + 1) * samplesPerBin))))
                let count = s1 - s0
                guard count > 0 else { continue }

                // Distribute bin energy across `count` samples with unit-RMS random polarity/Gaussian pulses
                var raw = Array<Float64>(repeating: 0.0, count: count)
                var sumSq = 0.0
                for k in 0..<count {
                    let g = rng.nextGaussian()
                    raw[k] = g
                    sumSq += g * g
                }
                let scale = sqrt(energy / max(sumSq, 1e-30))
                for k in 0..<count {
                    out[s0 + k] += raw[k] * scale
                }
            }
            return ImpulseResponse(sampleRate: sampleRate, samples: out)
        }

        @usableFromInline
        static func estimateT60(edcDB: Array<Float64>,
                                dt: Float64,
                                startDB: Float64 = -5.0,
                                endDB: Float64 = -25.0) -> Float64? {
            var sumT = 0.0, sumY = 0.0, sumTT = 0.0, sumTY = 0.0
            var count = 0
            for (i, db) in edcDB.enumerated() {
                if db <= startDB && db >= endDB {
                    let t = Float64(i) * dt
                    sumT += t
                    sumY += db
                    sumTT += t * t
                    sumTY += t * db
                    count += 1
                }
            }
            guard count >= 2 else { return nil }
            let n = Float64(count)
            let denom = n * sumTT - sumT * sumT
            guard abs(denom) > 1e-24 else { return nil }
            let slope = (n * sumTY - sumT * sumY) / denom // dB/s (negative)
            guard slope < -1e-6 else { return nil }
            return -60.0 / slope
        }
    }

    /// Time-domain Room Impulse Response with ISO 3382 acoustic metrics.
    public struct ImpulseResponse: Sendable, Hashable {
        public let sampleRate: Float64
        public var samples: Array<Float64>

        @inlinable
        public init(sampleRate: Float64, samples: Array<Float64>) {
            self.sampleRate = sampleRate
            self.samples = samples
        }

        @inlinable
        public var durationSeconds: Float64 {
            Float64(samples.count) / max(sampleRate, 1.0)
        }

        /// Schroeder backward-integrated decay curve [dB] (starting from peak energy sample).
        public func schroederEDC() -> Array<Float64> {
            guard !samples.isEmpty else { return [] }
            let n = samples.count
            var edc = Array<Float64>(repeating: 0.0, count: n)
            var acc = 0.0
            for i in stride(from: n - 1, through: 0, by: -1) {
                let s = samples[i]
                acc += s * s
                edc[i] = acc
            }
            let peak = max(edc[0], 1e-30)
            return edc.map { e in 10.0 * log10(max(e / peak, 1e-12)) }
        }

        /// Estimate broadband T60 [s] from Schroeder EDC (default T20: -5 dB to -25 dB).
        public func t60(startDB: Float64 = -5.0, endDB: Float64 = -25.0) -> Float64? {
            let edc = schroederEDC()
            return Echogram.estimateT60(edcDB: edc, dt: 1.0 / sampleRate, startDB: startDB, endDB: endDB)
        }

        /// Estimate Early Decay Time EDT [s] (0 dB to -10 dB extrapolated to -60 dB).
        public func edt() -> Float64? {
            t60(startDB: -0.1, endDB: -10.0)
        }

        /// Clarity C80 [dB] measured relative to the first arrival peak.
        public var c80: Float64 {
            guard !samples.isEmpty else { return 0 }
            let peakIdx = samples.enumerated().max(by: { abs($0.element) < abs($1.element) })?.offset ?? 0
            let split = min(samples.count, peakIdx + Int(round(0.080 * sampleRate)))
            var early = 0.0, late = 0.0
            for i in peakIdx..<samples.count {
                let e = samples[i] * samples[i]
                if i < split { early += e } else { late += e }
            }
            return 10.0 * log10(max(early, 1e-30) / max(late, 1e-30))
        }
    }

    // MARK: - Analytical Room Acoustic Formulas (Sabine & Eyring)

    /// Theoretical Eyring reverberation time T60 [s] for each of the 8 octave bands.
    public static func eyringT60(volume: Float64,
                                 surfaceArea: Float64,
                                 meanAbsorption: SIMD8<Float64>,
                                 medium: Medium = .init()) -> SIMD8<Float64> {
        let coeff = 24.0 * log(10.0) / max(medium.speedOfSound, 1.0) // ≈ 55.26 / c ≈ 0.1611 at 343 m/s
        var out = SIMD8<Float64>.zero
        for b in 0..<8 {
            let a = min(max(meanAbsorption[b], 0.0), 0.9999)
            let wallTerm = -surfaceArea * log(1.0 - a)
            let airTerm = 4.0 * medium.airAbsorption.energyNpPerMeter[b] * volume
            let denom = max(wallTerm + airTerm, 1e-12)
            out[b] = coeff * volume / denom
        }
        return out
    }

    /// Theoretical Sabine reverberation time T60 [s] for each of the 8 octave bands.
    public static func sabineT60(volume: Float64,
                                 surfaceArea: Float64,
                                 meanAbsorption: SIMD8<Float64>,
                                 medium: Medium = .init()) -> SIMD8<Float64> {
        let coeff = 24.0 * log(10.0) / max(medium.speedOfSound, 1.0)
        var out = SIMD8<Float64>.zero
        for b in 0..<8 {
            let a = max(meanAbsorption[b], 0.0)
            let wallTerm = surfaceArea * a
            let airTerm = 4.0 * medium.airAbsorption.energyNpPerMeter[b] * volume
            let denom = max(wallTerm + airTerm, 1e-12)
            out[b] = coeff * volume / denom
        }
        return out
    }
}

public typealias GeometricalAcoustics = GA

extension Geometry2D: GA.Space {
    @inlinable public static var dimension: Int { 2 }
}

extension Geometry3D: GA.Space {
    @inlinable public static var dimension: Int { 3 }
}

// MARK: - Fast Deterministic PRNG for IR Synthesis & CPU Ray Tracing

@usableFromInline
struct SplitMix64: Sendable {
    @usableFromInline var state: UInt64

    @inlinable
    init(seed: UInt64) {
        self.state = seed != 0 ? seed : 0x9E37_79B9_7F4A_7C15
    }

    @inlinable
    mutating func nextUInt64() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// Uniform in (0, 1)
    @inlinable
    mutating func nextUniform() -> Float64 {
        Float64((nextUInt64() >> 11) + 1) / Float64((UInt64(1) << 53) + 1)
    }

    /// Standard normal N(0, 1) via Box-Muller
    @inlinable
    mutating func nextGaussian() -> Float64 {
        let u1 = nextUniform()
        let u2 = nextUniform()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * .pi * u2)
    }
}

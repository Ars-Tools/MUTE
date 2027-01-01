//
//  OpenScreenDirectionalTests.swift
//  MUTE.PSPTests — 1st-Order Directional Receivers (`GA.Transducer3D`) in `BEM.synthesizeOpenScreenCQ`
//                  & High-Capacity `BEM.OpenScreenCQCache` Multi-Angle Swell-Shutter Bank Verification.
//
import Foundation
import Testing
import simd
@testable import PSP

@Suite("Open-Screen CQ-BEM Directional Receivers & Swell-Bank Cache Tests")
struct OpenScreenDirectionalTests {
    private static func rms(_ slice: ArraySlice<Float64>) -> Float64 {
        guard !slice.isEmpty else { return 0.0 }
        let sumSq = slice.reduce(0.0) { $0 + $1 * $1 }
        return (sumSq / Float64(slice.count)).squareRoot()
    }

    private static func maxAbsDiff(_ a: Array<Float64>, _ b: Array<Float64>) -> Float64 {
        zip(a, b).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
    }

    private static func buildSwellLouverPatches(shutterAngleRad: Float64, slatCount: Int = 4) -> [BEM.OpenScreenPatch3D] {
        let ct = cos(shutterAngleRad)
        let st = sin(shutterAngleRad)
        // Hinged vertical louver slats along X (width 0.14 m, height 0.60 m, pitch 0.16 m)
        let slatWidth = 0.14
        let slatHeight = 0.60
        let pitch = 0.16
        let tx = SIMD3<Float64>(ct, st, 0.0)
        let ty = SIMD3<Float64>(0.0, 0.0, 1.0)
        let n  = SIMD3<Float64>(-st, ct, 0.0) // +n points toward +Y (outer nave side) when closed (angle = 0)
        var patches: [BEM.OpenScreenPatch3D] = []
        patches.reserveCapacity(slatCount)
        let xStart = -0.5 * Float64(slatCount - 1) * pitch
        for i in 0..<slatCount {
            let cx = xStart + Float64(i) * pitch
            patches.append(
                BEM.OpenScreenPatch3D(panel: .init(
                    center: SIMD3(cx, 0.0, 0.50),
                    tangentX: tx,
                    tangentY: ty,
                    normal: n,
                    spanX: slatWidth,
                    spanY: slatHeight,
                    compliance: 1.204 / 22.0,
                    innerGate: 1.0
                ))
            )
        }
        return patches
    }

    @Test("Bit-Identical Omni Parity & Exact On-Axis Unity Gain Across All 1st-Order Polar Patterns")
    func omniParityAndOnAxisUnity() throws {
        let fs = 48_000.0
        let firLen = 512
        let srcPos = SIMD3<Float64>(0.0, -0.45, 0.50)
        let sources = [BEM.BaffledVolumeSource3D(position: srcPos, baffleRadius: 0.0, airDensity: 1.204)]

        // 1) Free-field (0 patches): verify exact bit-compatibility for omni & exact polar law G(θ) = (1-p) + p cos(θ)
        let micPos = SIMD3<Float64>(0.0, 1.55, 0.50)
        let towardSrc = simd.normalize(srcPos - micPos) // (0, -1, 0)
        let sideDir = SIMD3<Float64>(1.0, 0.0, 0.0)     // 90° off-axis
        let awayDir = -towardSrc                        // 180° rear

        let omniLegacy = try BEM.synthesizeOpenScreenCQ(
            patches: [],
            sources: sources,
            receivers: [micPos],
            sampleRate: fs,
            firLength: firLen,
            solver: .cpu()
        )
        let directionalMics: [GA.Transducer3D] = [
            .omni(position: micPos, direction: towardSrc),
            .subcardioid(position: micPos, direction: towardSrc),
            .cardioid(position: micPos, direction: towardSrc),
            .supercardioid(position: micPos, direction: towardSrc),
            .hypercardioid(position: micPos, direction: towardSrc),
            .figure8(position: micPos, direction: towardSrc),
            .figure8(position: micPos, direction: sideDir),
            .cardioid(position: micPos, direction: awayDir),
            .figure8(position: micPos, direction: awayDir),
        ]
        let dirRes = try BEM.synthesizeOpenScreenCQ(
            patches: [],
            sources: sources,
            receivers: directionalMics,
            sampleRate: fs,
            firLength: firLen,
            solver: .cpu()
        )

        let omniIR = Array(omniLegacy.directFIR(zone: 0, mic: 0))
        let omniPeak = omniIR.map(abs).max() ?? 0.0
        #expect(omniPeak > 1e-4)

        // Omni Transducer3D matches legacy [SIMD3<Double>] bit-for-bit
        let dirOmniIR = Array(dirRes.directFIR(zone: 0, mic: 0))
        #expect(dirOmniIR == omniIR)

        // All on-axis polar patterns (subcardioid..figure8) match omni to machine precision
        for m in 1...5 {
            let ir = Array(dirRes.directFIR(zone: 0, mic: m))
            #expect(Self.maxAbsDiff(ir, omniIR) < 1e-12 * omniPeak, "On-axis mic \(m) diverged from omni")
        }

        // Figure-8 at 90°: exact null
        let fig8SidePeak = dirRes.directFIR(zone: 0, mic: 6).map(abs).max() ?? 1.0
        #expect(fig8SidePeak < 1e-12 * omniPeak)

        // Cardioid at 180°: exact null
        let cardRearPeak = dirRes.directFIR(zone: 0, mic: 7).map(abs).max() ?? 1.0
        #expect(cardRearPeak < 1e-12 * omniPeak)

        // Figure-8 at 180°: exact polarity inversion (-omni)
        let fig8RearIR = Array(dirRes.directFIR(zone: 0, mic: 8))
        let negOmniIR = omniIR.map { -$0 }
        #expect(Self.maxAbsDiff(fig8RearIR, negOmniIR) < 1e-12 * omniPeak)

        // 2) With multi-slat louver screen: omni Transducer3D matches legacy [SIMD3<Double>] bit-for-bit
        let patches = Self.buildSwellLouverPatches(shutterAngleRad: 0.35, slatCount: 4)
        let solved = try BEM.solveOpenScreenCQDensities(
            patches: patches,
            sources: sources,
            sampleRate: fs,
            firLength: firLen,
            solver: .cpu()
        )
        let legacyWithScreen = try BEM.synthesizeOpenScreenCQ(solved: solved, receivers: [micPos])
        let omniWithScreen = try BEM.synthesizeOpenScreenCQ(
            solved: solved,
            receivers: [GA.Transducer3D.omni(position: micPos, direction: towardSrc)]
        )
        #expect(omniWithScreen.hDirect == legacyWithScreen.hDirect)
        #expect(omniWithScreen.hReflect == legacyWithScreen.hReflect)
    }

    @Test("Far-Field Polar Nulls, 3D Upward Gallery Tilt, Causality & Passivity with BEM Scattering Screen")
    func farFieldPolarNullsAndUpwardTiltWithBEMScreen() throws {
        let fs = 48_000.0
        let firLen = 512
        let c0 = 343.0

        // Elevated organ division at z = 6.0 m with small 0.5 m × 0.5 m reflective casework screen behind it
        let srcPos = SIMD3<Float64>(0.0, 0.0, 6.0)
        let screenPatch = BEM.OpenScreenPatch3D(panel: .init(
            center: SIMD3(0.0, -0.35, 6.0),
            tangentX: SIMD3(1, 0, 0),
            tangentY: SIMD3(0, 0, 1),
            normal: SIMD3(0, -1, 0), // -n faces +Y (toward nave/mics), so screen acts as inner reflective case back
            spanX: 0.50,
            spanY: 0.50,
            compliance: 0.0,
            innerGate: 1.0
        ))
        let sources = [BEM.BaffledVolumeSource3D(position: srcPos, baffleRadius: 0.0, airDensity: 1.204)]

        // Far-field nave microphone at y = 18 m, z = 1.5 m (elevated arrival vector to gallery organ)
        let micPos = SIMD3<Float64>(0.0, 18.0, 1.5)
        let toOrgan = simd.normalize(srcPos - micPos) // tilted upward toward gallery!
        let perpHoriz = SIMD3<Float64>(1.0, 0.0, 0.0) // exact 90° to both source and screen center
        let horizontalForward = SIMD3<Float64>(0.0, -1.0, 0.0) // horizontal (non-tilted) aim

        let solved = try BEM.solveOpenScreenCQDensities(
            patches: [screenPatch],
            sources: sources,
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            solver: .cpu()
        )

        let mics: [GA.Transducer3D] = [
            .omni(position: micPos),                                   // 0: omni reference
            .cardioid(position: micPos, direction: toOrgan),           // 1: upward-tilted cardioid aimed at gallery
            .figure8(position: micPos, direction: toOrgan),            // 2: upward-tilted figure-8 aimed at gallery
            .figure8(position: micPos, direction: perpHoriz),          // 3: figure-8 at 90° null
            .cardioid(position: micPos, direction: -toOrgan),          // 4: cardioid at 180° null
            .figure8(position: micPos, direction: -toOrgan),           // 5: figure-8 at 180° inverted
            .supercardioid(position: micPos, direction: horizontalForward), // 6: horizontal supercardioid (partial cos θ)
        ]

        let res = try BEM.synthesizeOpenScreenCQ(solved: solved, receivers: mics)

        let rmsDirOmni = Self.rms(res.directFIR(zone: 0, mic: 0))
        let rmsReflOmni = Self.rms(res.reflectFIR(zone: 0, mic: 0))
        #expect(rmsDirOmni > 1e-6)
        #expect(rmsReflOmni > 1e-7)

        // Upward-tilted on-axis cardioid & figure-8 match omni within 1% on both direct and scattered reflection
        #expect(abs(Self.rms(res.directFIR(zone: 0, mic: 1)) / rmsDirOmni - 1.0) < 0.01)
        #expect(abs(Self.rms(res.reflectFIR(zone: 0, mic: 1)) / rmsReflOmni - 1.0) < 0.01)
        #expect(abs(Self.rms(res.directFIR(zone: 0, mic: 2)) / rmsDirOmni - 1.0) < 0.01)
        #expect(abs(Self.rms(res.reflectFIR(zone: 0, mic: 2)) / rmsReflOmni - 1.0) < 0.01)

        // Far-field 90° figure-8 null on BOTH direct and BEM scattered reflection
        #expect(Self.rms(res.directFIR(zone: 0, mic: 3)) < 1e-10 * rmsDirOmni)
        #expect(Self.rms(res.reflectFIR(zone: 0, mic: 3)) < 0.02 * rmsReflOmni)

        // Far-field 180° cardioid null on BOTH direct and BEM scattered reflection
        #expect(Self.rms(res.directFIR(zone: 0, mic: 4)) < 1e-10 * rmsDirOmni)
        #expect(Self.rms(res.reflectFIR(zone: 0, mic: 4)) < 0.01 * rmsReflOmni)

        // Far-field 180° figure-8 polarity inversion on total response
        let omniTot = zip(res.directFIR(zone: 0, mic: 0), res.reflectFIR(zone: 0, mic: 0)).map(+)
        let invTot  = zip(res.directFIR(zone: 0, mic: 5), res.reflectFIR(zone: 0, mic: 5)).map(+)
        let invErr = zip(omniTot, invTot).map { abs($0 + $1) }.max() ?? 1.0
        let omniTotPeak = omniTot.map(abs).max() ?? 1.0
        #expect(invErr < 0.01 * omniTotPeak)

        // Horizontal supercardioid receiving elevated organ gallery matches analytical G(θ) = (1 - p) + p cos(θ)
        let expectedGain = mics[6].gain(along: toOrgan)
        let horizDirRatio = Self.rms(res.directFIR(zone: 0, mic: 6)) / rmsDirOmni
        #expect(abs(horizDirRatio - abs(expectedGain)) < 0.01)

        // Strict causality & passivity across all directional mics
        let dist = simd.distance(srcPos, micPos)
        let nGuard = max(0, Int(floor((dist / c0 - res.advanceSeconds) * fs)) - 4)
        for m in 0..<mics.count {
            let dSlice = Array(res.directFIR(zone: 0, mic: m))
            let rSlice = Array(res.reflectFIR(zone: 0, mic: m))
            let tot = zip(dSlice, rSlice).map(+)
            let preE = tot[0..<nGuard].reduce(0.0) { $0 + $1 * $1 }
            let totE = tot.reduce(0.0) { $0 + $1 * $1 }
            if totE > 1e-18 {
                #expect(preE / totE < 1e-5, "Mic \(m) failed causality check: preE/totE = \(preE / totE)")
            }
            // Passivity: no 1st-order directional pattern exceeds omni RMS (+1% numerical tolerance)
            #expect(Self.rms(res.directFIR(zone: 0, mic: m)) <= 1.01 * rmsDirOmni)
            #expect(Self.rms(res.reflectFIR(zone: 0, mic: m)) <= 1.01 * rmsReflOmni)
        }
    }

    @Test("Near-Field Directional Separation Between Direct Source & Opposite Reflective Screen")
    func nearFieldDirectionalSeparation() throws {
        let fs = 48_000.0
        let firLen = 512

        // Source at y = -1.0, Mic at y = 0.0, Reflective screen behind mic at y = +1.0
        let srcPos = SIMD3<Float64>(0.0, -1.0, 0.0)
        let micPos = SIMD3<Float64>(0.0, 0.0, 0.0)
        let rearScreen = BEM.OpenScreenPatch3D(panel: .init(
            center: SIMD3(0.0, 1.0, 0.0),
            tangentX: SIMD3(1, 0, 0),
            tangentY: SIMD3(0, 0, 1),
            normal: SIMD3(0, 1, 0), // -n points toward -Y (faces source & mic)
            spanX: 1.2,
            spanY: 1.2,
            compliance: 0.0,
            innerGate: 1.0
        ))
        let sources = [BEM.BaffledVolumeSource3D(position: srcPos, baffleRadius: 0.0, airDensity: 1.204)]

        let solved = try BEM.solveOpenScreenCQDensities(
            patches: [rearScreen],
            sources: sources,
            sampleRate: fs,
            firLength: firLen,
            solver: .cpu()
        )

        let mics: [GA.Transducer3D] = [
            .omni(position: micPos),
            .cardioid(position: micPos, direction: SIMD3(0, -1, 0)), // aimed at source, rejects rear screen
            .cardioid(position: micPos, direction: SIMD3(0, +1, 0)), // aimed at rear screen, nulls direct source
        ]
        let res = try BEM.synthesizeOpenScreenCQ(solved: solved, receivers: mics)

        let dirOmni = Self.rms(res.directFIR(zone: 0, mic: 0))
        let reflOmni = Self.rms(res.reflectFIR(zone: 0, mic: 0))

        // Cardioid aimed at source: preserves direct (~1.0×), strongly rejects rear screen reflection (< 0.15×)
        let dirTowardSrc = Self.rms(res.directFIR(zone: 0, mic: 1))
        let reflTowardSrc = Self.rms(res.reflectFIR(zone: 0, mic: 1))
        #expect(abs(dirTowardSrc / dirOmni - 1.0) < 0.02)
        #expect(reflTowardSrc < 0.15 * reflOmni)

        // Cardioid aimed at rear screen: rejects direct source (< 1e-10×), captures rear reflection (> 0.90×)
        let dirTowardScr = Self.rms(res.directFIR(zone: 0, mic: 2))
        let reflTowardScr = Self.rms(res.reflectFIR(zone: 0, mic: 2))
        #expect(dirTowardScr < 1e-10 * dirOmni)
        #expect(reflTowardScr > 0.90 * reflOmni)
    }

    @Test("OpenScreenCQCache(capacity: 32) Swell-Angle Bank Zero-Eviction & Zero-GMRES Directional Re-Synthesis")
    func highCapacityCacheAndStage1Reuse() throws {
        let fs = 48_000.0
        let firLen = 256
        let sources = [BEM.BaffledVolumeSource3D(position: SIMD3(0.0, -0.45, 0.50), baffleRadius: 0.0)]
        let cache = BEM.OpenScreenCQCache(capacity: 32)
        #expect(cache.capacity == 32)

        // Populate 32 distinct swell-shutter angles (0° .. 77.5° in 2.5° increments)
        let angleCount = 32
        var patchBanks: [[BEM.OpenScreenPatch3D]] = []
        patchBanks.reserveCapacity(angleCount)
        let micA = GA.Transducer3D.cardioid(position: SIMD3(0.0, 2.0, 0.50), direction: SIMD3(0, -1, 0))
        for idx in 0..<angleCount {
            let deg = Float64(idx) * 2.5
            let patches = Self.buildSwellLouverPatches(shutterAngleRad: deg * .pi / 180.0, slatCount: 3)
            patchBanks.append(patches)
            _ = try BEM.synthesizeOpenScreenCQ(
                patches: patches,
                sources: sources,
                receivers: [micA],
                sampleRate: fs,
                firLength: firLen,
                solver: .cpu(),
                cache: cache
            )
        }

        #expect(cache.count == 32)
        #expect(cache.misses == 32)
        #expect(cache.hits == 0)

        // Re-synthesize ALL 32 shutter angles with completely different mic position, upward tilt & figure-8 polar pattern:
        // Stage-1 densities MUST be 100% cache hits (0 additional misses, 0 GMRES/Metal re-solves)!
        let micB = GA.Transducer3D.figure8(
            position: SIMD3(1.2, 4.5, -0.6),
            direction: simd.normalize(SIMD3(-1.2, -4.5, 1.1))
        )
        for idx in 0..<angleCount {
            let res = try BEM.synthesizeOpenScreenCQ(
                patches: patchBanks[idx],
                sources: sources,
                receivers: [micB],
                sampleRate: fs,
                firLength: firLen,
                solver: .cpu(),
                cache: cache
            )
            #expect(res.micCount == 1)
            #expect(res.firLength == firLen)
            let directFinite = res.hDirect.allSatisfy(\.isFinite)
            let reflectFinite = res.hReflect.allSatisfy(\.isFinite)
            #expect(directFinite)
            #expect(reflectFinite)
        }

        #expect(cache.count == 32)
        #expect(cache.misses == 32)
        #expect(cache.hits == 32)
    }
}

//
//  BEMGeneralizationTests.swift
//  MUTE — Analytical & Performance Verification Suite for BEM Generalizations:
//         1. `BEM.OpenScreenConvolver` backed by `DSP.DualPathMIMOConvolver` (beyond 8×16 ceiling, RT-safe modulation & C1 crossfade)
//         2. Multi-Wavenumber 3D-Grid Metal 4 / CPU Batched `solveDirectSweep` & `solveIndirectSweep` + `synthesizeOpenScreenCQ` Speedup
//         3. Oriented 3D Aeroacoustic Dipole Scattering (`BEM.DipoleSource3D`) vs Exact Analytical Mie Series (`MUSE.Special`)
//         4. Multi-Port Vibro-Acoustic Radiation Impedance (`BEM.computeRadiationImpedance`) vs Analytical Pulsating & Oscillating Sphere
//
import Accelerate
import Acoustica
import Foundation
import Metal
import Numerics
import PSP
import Special
import simd
import Testing

@Suite
struct BEMGeneralizationTests {

    private static func relativeL2Error(_ actual: Array<Complex128>, _ expected: Array<Complex128>) -> Float64 {
        precondition(actual.count == expected.count)
        var num = 0.0
        var den = 0.0
        for (a, e) in zip(actual, expected) {
            num += (a - e).magnitudeSquared
            den += e.magnitudeSquared
        }
        return (num / max(den, 1e-30)).squareRoot()
    }

    // MARK: - 1. `OpenScreenConvolver` on `DSP.DualPathMIMOConvolver` (Expanded Channel Counts & Modulation)

    @Test
    func openScreenConvolverDualPathMIMOAndExpandedScale() throws {
        // Exceed old 8 zones × 16 mics limit -> 12 zones × 20 mics!
        let zoneCount = 12
        let micCount = 20
        let firLength = 128
        let fs = 48_000.0

        var hDir = Array<Float64>(repeating: 0.0, count: zoneCount * micCount * firLength)
        var hRefl = Array<Float64>(repeating: 0.0, count: zoneCount * micCount * firLength)
        for z in 0..<zoneCount {
            for m in 0..<micCount {
                let base = (z * micCount + m) * firLength
                // Direct arrival at tap (z + m) % 32, reflection arrival at tap 40 + (z + m) % 32
                hDir[base + ((z + m) % 32)] = 0.25 / Float64(1 + z)
                hRefl[base + 40 + ((z + m) % 32)] = 0.15 / Float64(1 + (m % 5))
            }
        }

        let cq = BEM.OpenScreenCQResult(
            zoneCount: zoneCount,
            micCount: micCount,
            firLength: firLength,
            sampleRate: fs,
            advanceSeconds: 0.0,
            laplaceDamping: 100.0,
            hDirect: hDir,
            hReflect: hRefl
        )

        // 1A) Full lacquer (reflectivity = 1.0, surfaceBrightness = 1.0) -> exact sum hDir + hRefl across irregular block sizes
        let conv = try #require(BEM.OpenScreenConvolver(result: cq,
                                                        reflectivity: 1.0,
                                                        surfaceBrightness: 1.0,
                                                        crossfadeSamples: 128))
        #expect(conv.zoneCount == zoneCount)
        #expect(conv.micCount == micCount)

        let totalFrames = 256
        var impulseIn = Array<Float64>(repeating: 0.0, count: totalFrames * zoneCount)
        // Fire unit impulse on zone 0 and 0.5 impulse on zone 11 at frame 0
        impulseIn[0] = 1.0
        impulseIn[11] = 0.5

        var outFull = Array<Float64>(repeating: 0.0, count: micCount * totalFrames)
        let irregularChunks = [1, 7, 32, 64, 93, 59] // Includes > 32 frames per call!
        impulseIn.withUnsafeBufferPointer { inBuf in
            outFull.withUnsafeMutableBufferPointer { outBuf in
                var off = 0
                for c in irregularChunks {
                    conv.processBlock(zoneVolumeAccelerations: inBuf.baseAddress!.advanced(by: off * zoneCount),
                                      outputPlanar: outBuf.baseAddress!.advanced(by: off),
                                      channelCount: micCount,
                                      stride: totalFrames,
                                      frameCount: c,
                                      accumulate: false)
                    off += c
                }
            }
        }

        for m in 0..<micCount {
            for n in 0..<firLength {
                let b0 = (0 * micCount + m) * firLength + n
                let b11 = (11 * micCount + m) * firLength + n
                let expected = 1.0 * (hDir[b0] + hRefl[b0]) + 0.5 * (hDir[b11] + hRefl[b11])
                let actual = outFull[m * totalFrames + n]
                #expect(abs(actual - expected) < 1e-12, "Mismatch at mic \(m), tap \(n): \(actual) vs \(expected)")
            }
        }

        // 1B) Reflectivity = 0.0 -> exact hDir only
        conv.setSurfaceCharacter(reflectivity: 0.0, surfaceBrightness: 1.0)
        conv.reset()
        var outZeroRefl = Array<Float64>(repeating: 0.0, count: micCount * totalFrames)
        conv.processBlock(zoneVolumeAccelerations: impulseIn,
                          outputPlanar: &outZeroRefl,
                          channelCount: micCount,
                          stride: totalFrames,
                          frameCount: totalFrames)
        for m in 0..<micCount {
            for n in 0..<firLength {
                let b0 = (0 * micCount + m) * firLength + n
                let b11 = (11 * micCount + m) * firLength + n
                let expected = 1.0 * hDir[b0] + 0.5 * hDir[b11]
                let actual = outZeroRefl[m * totalFrames + n]
                #expect(abs(actual - expected) < 1e-12)
            }
        }

        // 1C) SurfaceBrightness = 0.0 (matte) vs 1.0 (lacquer) at Nyquist excitation: matte attenuates HF reflection!
        var zeroDir = Array<Float64>(repeating: 0.0, count: firLength)
        var unitRefl = Array<Float64>(repeating: 0.0, count: firLength)
        unitRefl[0] = 1.0
        let cq1x1 = BEM.OpenScreenCQResult(zoneCount: 1, micCount: 1, firLength: firLength, sampleRate: fs,
                                           advanceSeconds: 0.0, laplaceDamping: 100.0, hDirect: zeroDir, hReflect: unitRefl)
        let convBright = try #require(BEM.OpenScreenConvolver(result: cq1x1, reflectivity: 1.0, surfaceBrightness: 1.0))
        let convMatte = try #require(BEM.OpenScreenConvolver(result: cq1x1, reflectivity: 1.0, surfaceBrightness: 0.0))

        let nyqSignal = (0..<256).map { ($0 & 1) == 0 ? 1.0 : -1.0 }
        var outBright = Array<Float64>(repeating: 0.0, count: 256)
        var outMatte = Array<Float64>(repeating: 0.0, count: 256)
        convBright.processBlock(zoneVolumeAccelerations: nyqSignal, outputPlanar: &outBright, channelCount: 1, stride: 256, frameCount: 256)
        convMatte.processBlock(zoneVolumeAccelerations: nyqSignal, outputPlanar: &outMatte, channelCount: 1, stride: 256, frameCount: 256)
        #expect(abs(abs(outBright[255]) - 1.0) < 1e-12)
        #expect(abs(outMatte[255]) < 0.15, "Matte surfaceBrightness=0 must roll off Nyquist reflection, got \(abs(outMatte[255]))")

        // 1D) Verify accumulate: true & clickless stageUpdate under continuous sine wave
        zeroDir[0] = 0.5
        let cq1x1Updated = BEM.OpenScreenCQResult(zoneCount: 1, micCount: 1, firLength: firLength, sampleRate: fs,
                                                  advanceSeconds: 0.0, laplaceDamping: 100.0, hDirect: zeroDir, hReflect: unitRefl)
        let sineFrames = 1024
        let sineIn = (0..<sineFrames).map { sin(2.0 * .pi * 440.0 * Float64($0) / fs) }
        var sineOut = Array<Float64>(repeating: 0.0, count: sineFrames)
        sineIn.withUnsafeBufferPointer { sIn in
            sineOut.withUnsafeMutableBufferPointer { sOut in
                convBright.reset()
                convBright.processBlock(zoneVolumeAccelerations: sIn.baseAddress!,
                                        outputPlanar: sOut.baseAddress!,
                                        channelCount: 1, stride: sineFrames, frameCount: 512)
                #expect(convBright.stageUpdate(cq1x1Updated, reflectivity: 0.8, surfaceBrightness: 0.7))
                convBright.processBlock(zoneVolumeAccelerations: sIn.baseAddress!.advanced(by: 512),
                                        outputPlanar: sOut.baseAddress!.advanced(by: 512),
                                        channelCount: 1, stride: sineFrames, frameCount: 512)
            }
        }
        let steadyStep = (256..<512).map { abs(sineOut[$0] - sineOut[$0 - 1]) }.max() ?? 1e-6
        let fadeStep = (512..<768).map { abs(sineOut[$0] - sineOut[$0 - 1]) }.max() ?? 0.0
        #expect(fadeStep < steadyStep * 2.5 + 1e-5, "stageUpdate crossfade must be clickless: fadeStep=\(fadeStep), steady=\(steadyStep)")
    }

    // MARK: - 2. Batched Multi-Wavenumber `solveDirectSweep` & `solveIndirectSweep` Parity & CQ Speedup

    @Test
    func batchedMultiWavenumberSweepParityAndCQSpeedup() throws {
        let sphere = Geometry3D.Mesh.sphere(radius: 0.45, subdivisions: 2, equalArea: true) // 320 triangles
        let sources = [
            SIMD3<Float64>(0.0, 0.0, 1.5),
            SIMD3<Float64>(1.2, -0.5, 0.4),
        ]
        let testWavenumbers: Array<Complex128> = (0..<18).map { idx in
            if idx == 0 {
                return Complex128(real: 0.0, imag: 0.65) // Pure imaginary Laplace DC bin
            }
            let kr = 0.4 + 0.22 * Float64(idx)
            let ki = (idx % 3 == 0) ? 0.0 : 0.35
            return Complex128(real: kr, imag: ki)
        }

        let dirOpts = BEM.DirectOptions(formulation: .burtonMiller, normalOrientation: .intoDomain)
        let indOpts = BEM.IndirectOptions(formulation: .combined, normalOrientation: .intoDomain)

        // Single-wavenumber CPU fp64 ground truth
        let refPrep = BEM.PreparedBoundary3D(mesh: sphere, solver: .cpu(rtol: 1e-8))
        var refDirectSols = Array<BEM.Direct3D<BEM.GMRES>.Solution>()
        var refIndirectSols = Array<BEM.Indirect3D<BEM.GMRES>.Solution>()
        for k in testWavenumbers {
            let dOp = try refPrep.direct(wavenumber: k, condition: .rigid, options: dirOpts)
            refDirectSols.append(try dOp.solve(sources: sources))
            let iOp = try refPrep.indirect(wavenumber: k, condition: .rigid, options: indOpts)
            refIndirectSols.append(try iOp.solve(sources: sources))
        }

        // 2A) CPU Parallel Batched Sweep vs Single-Wavenumber Reference (< 1e-5)
        let cpuSweep = BEM.PreparedBoundary3D(mesh: sphere, solver: .cpu(rtol: 1e-8))
        let cpuDirSols = try cpuSweep.solveDirectSweep(wavenumbers: testWavenumbers, sources: sources,
                                                       condition: .rigid, options: dirOpts, batchSize: 8)
        let cpuIndSols = try cpuSweep.solveIndirectSweep(wavenumbers: testWavenumbers, sources: sources,
                                                         condition: .rigid, options: indOpts, batchSize: 8)
        for idx in 0..<testWavenumbers.count {
            let errD = Self.relativeL2Error(cpuDirSols[idx].pressure, refDirectSols[idx].pressure)
            let errI = Self.relativeL2Error(cpuIndSols[idx].density, refIndirectSols[idx].density)
            #expect(errD < 1e-5, "CPU solveDirectSweep bin \(idx) relErr=\(errD)")
            #expect(errI < 1e-5, "CPU solveIndirectSweep bin \(idx) relErr=\(errI)")
        }

        // 2B) Metal 4 3D-Grid Hybrid Batched Sweep vs Single-Wavenumber Hybrid (< 1e-5) & CPU Reference
        let sweepDev = MTLCreateSystemDefaultDevice()
        let sweepQueue = sweepDev?.makeMTL4CommandQueue()
        let sweepSer = sweepQueue.map { Metal4QueueSerializer.mutex(for: $0) }

        let hybSingle = BEM.PreparedBoundary3D(mesh: sphere, solver: .hybrid(tolerance: 1e-4, rtol: 1e-8, on: sweepQueue, serializer: sweepSer))
        let hybSweep = BEM.PreparedBoundary3D(mesh: sphere, solver: .hybrid(tolerance: 1e-4, rtol: 1e-8, on: sweepQueue, serializer: sweepSer))
        let hybDirSols = try hybSweep.solveDirectSweep(wavenumbers: testWavenumbers, sources: sources,
                                                       condition: .rigid, options: dirOpts, batchSize: 12)
        let hybIndSols = try hybSweep.solveIndirectSweep(wavenumbers: testWavenumbers, sources: sources,
                                                         condition: .rigid, options: indOpts, batchSize: 12)
        for (idx, k) in testWavenumbers.enumerated() {
            let singleD = try hybSingle.direct(wavenumber: k, condition: .rigid, options: dirOpts).solve(sources: sources).pressure
            let singleI = try hybSingle.indirect(wavenumber: k, condition: .rigid, options: indOpts).solve(sources: sources).density
            let errD = Self.relativeL2Error(hybDirSols[idx].pressure, singleD)
            let errI = Self.relativeL2Error(hybIndSols[idx].density, singleI)
            #expect(errD < 1e-5, "Hybrid Metal 4 solveDirectSweep vs single-wavenumber bin \(idx) relErr=\(errD)")
            #expect(errI < 1e-5, "Hybrid Metal 4 solveIndirectSweep vs single-wavenumber bin \(idx) relErr=\(errI)")
        }

        // 2C) Metal 4 3D-Grid Standalone fp32 Batched Sweep vs Single-Wavenumber fp32 & CPU fp64 Evaluated Field (< 3e-2)
        let gpuSingle = BEM.PreparedBoundary3D(mesh: sphere, solver: .metal(rtol: 1e-6, on: sweepQueue, serializer: sweepSer))
        let gpuSweep = BEM.PreparedBoundary3D(mesh: sphere, solver: .metal(rtol: 1e-6, on: sweepQueue, serializer: sweepSer))
        let gpuDirSols = try gpuSweep.solveDirectSweep(wavenumbers: testWavenumbers, sources: sources,
                                                       condition: .rigid, options: dirOpts, batchSize: 12)
        let gpuIndSols = try gpuSweep.solveIndirectSweep(wavenumbers: testWavenumbers, sources: sources,
                                                         condition: .rigid, options: indOpts, batchSize: 12)
        let fieldRecs = [SIMD3<Float64>(0.0, 0.0, 1.1), SIMD3<Float64>(1.0, 0.4, -0.3), SIMD3<Float64>(-0.8, -0.6, -0.7)]
        for (idx, k) in testWavenumbers.enumerated() {
            let sDirOp = try gpuSingle.direct(wavenumber: k, condition: .rigid, options: dirOpts)
            let sIndOp = try gpuSingle.indirect(wavenumber: k, condition: .rigid, options: indOpts)
            let singleDP = try sDirOp.solve(sources: sources).pressure
            let singleID = try sIndOp.solve(sources: sources).density
            #expect(Self.relativeL2Error(gpuDirSols[idx].pressure, singleDP) < 1e-4)
            #expect(Self.relativeL2Error(gpuIndSols[idx].density, singleID) < 1e-4)

            // Verify evaluated total field (`p_inc + p_scat`) from batched standalone fp32 sweep matches CPU fp64 within < 3e-2!
            let nr = fieldRecs.count
            let ns = sources.count
            var pInc = Array<Complex128>(repeating: .zero, count: nr * ns)
            pInc.withUnsafeMutableBufferPointer { incBuf in
                Geometry3D.evaluatePointSourceField(wavenumber: k, sources: sources, receivers: fieldRecs,
                                                    output: incBuf.baseAddress!, ldOut: nr)
            }
            let cpuDirOp = try refPrep.direct(wavenumber: k, condition: .rigid, options: dirOpts)
            let cpuIndOp = try refPrep.indirect(wavenumber: k, condition: .rigid, options: indOpts)
            let pTotRefD = zip(pInc, cpuDirOp.evaluateScattered(receivers: fieldRecs, solution: refDirectSols[idx])).map(+)
            let pTotGPUD = zip(pInc, sDirOp.evaluateScattered(receivers: fieldRecs, solution: gpuDirSols[idx])).map(+)
            let pTotRefI = zip(pInc, cpuIndOp.evaluateScattered(receivers: fieldRecs, solution: refIndirectSols[idx])).map(+)
            let pTotGPUI = zip(pInc, sIndOp.evaluateScattered(receivers: fieldRecs, solution: gpuIndSols[idx])).map(+)
            #expect(Self.relativeL2Error(pTotGPUD, pTotRefD) < 3e-2, "Standalone fp32 Direct total field bin \(idx)")
            #expect(Self.relativeL2Error(pTotGPUI, pTotRefI) < 3e-2, "Standalone fp32 Indirect total field bin \(idx)")
        }

        // 2D) LU SolverStrategy Sweep Parity
        let smallSphere = Geometry3D.Mesh.sphere(radius: 0.45, subdivisions: 1, equalArea: true) // 80 triangles
        let luPrep = BEM.PreparedBoundary3D(mesh: smallSphere, solver: .lu)
        let luKs = Array(testWavenumbers.prefix(4))
        let luSols = try luPrep.solveDirectSweep(wavenumbers: luKs, sources: [sources[0]], condition: .rigid, options: dirOpts)
        for (idx, k) in luKs.enumerated() {
            let single = try BEM.Direct3D(wavenumber: k, mesh: smallSphere, condition: .rigid, options: dirOpts, solver: .lu)
                .solve(sources: [sources[0]]).pressure
            #expect(Self.relativeL2Error(luSols[idx].pressure, single) < 1e-12)
        }

        // 2E) Benchmark `synthesizeOpenScreenCQ` (3D-grid Metal 4 batched sweep + NEON SIMD split eval) vs serial single-bin baseline
        let screen = Geometry3D.Mesh.quad(origin: SIMD3(-0.7, -0.7, 0.0),
                                          u: SIMD3(1.4, 0.0, 0.0),
                                          v: SIMD3(0.0, 1.4, 0.0),
                                          nu: 12, nv: 12) // 288 triangles
        let bafSrcs = [
            BEM.BaffledVolumeSource3D(position: SIMD3(-0.2, 0.0, -0.5), baffleRadius: 0.2),
            BEM.BaffledVolumeSource3D(position: SIMD3( 0.2, 0.1, -0.5), baffleRadius: 0.2),
        ]
        let mics = (0..<8).map { i -> SIMD3<Float64> in
            let ang = 2.0 * .pi * Float64(i) / 8.0
            return SIMD3(0.35 * cos(ang), 0.35 * sin(ang), (i % 2 == 0) ? 0.55 : -0.45)
        }

        let t0 = ContinuousClock.now
        let cqFast = try BEM.synthesizeOpenScreenCQ(
            screen: screen,
            sources: bafSrcs,
            receivers: mics,
            sampleRate: 16_000.0,
            firLength: 256,
            maxFrequencyHz: 2_400.0,
            solver: .metal(rtol: 1e-5)
        )
        let fastElapsed = ContinuousClock.now - t0

        // Compare against serial single-wavenumber Metal loop over the same active bins
        let t1 = ContinuousClock.now
        let serialPrep = BEM.PreparedBoundary3D(mesh: screen, solver: .metal(rtol: 1e-5))
        let df = 16_000.0 / 256.0
        let sigma = cqFast.laplaceDamping
        var serialBins = 0
        for b in 0...128 {
            let f = Float64(b) * df
            if b == 128 || f >= 2_400.0 { continue }
            let k = Complex128(real: 2.0 * .pi * f / 343.0, imag: sigma / 343.0)
            let op = try serialPrep.indirect(wavenumber: k, condition: .rigid, options: .init(formulation: .doubleLayer))
            let sol = try op.solve(rhsCount: bafSrcs.count, incident: { z, x, n in
                bafSrcs[z].evaluate(at: x, normal: n, wavenumber: k)
            })
            _ = op.evaluateScattered(receivers: mics, solution: sol)
            serialBins += 1
        }
        let serialElapsed = ContinuousClock.now - t1

        #expect(serialBins > 30)
        #expect(cqFast.hDirect.allSatisfy(\.isFinite) && cqFast.hReflect.allSatisfy(\.isFinite))
        #expect(fastElapsed < serialElapsed, "Batched synthesizeOpenScreenCQ (\(fastElapsed)) should beat serial (\(serialElapsed))")
        print("synthesizeOpenScreenCQ batched+SIMD: \(fastElapsed) vs serial (\(serialBins) bins): \(serialElapsed)")
    }

    // MARK: - 3. Oriented 3D Dipole Scattering off Rigid Sphere vs Exact `MUSE.Special` Mie Series

    /// Exact analytical 3D Mie total pressure (`p_inc + p_scat`) for an arbitrarily positioned and arbitrarily
    /// oriented complex 3D acoustic dipole `p_inc(x) = -m · ∇_x G_k(x, x_s)` outside a rigid sphere of radius `a`
    /// centered at the origin, evaluated via `MUSE.Special` (`SphericalBessel` + `SphericalHarmonics`).
    private static func exactRigidSphereDipoleMie(
        wavenumber k: Float64,
        sphereRadius a: Float64,
        dipole: BEM.DipoleSource3D,
        receiver x: SIMD3<Float64>,
        maxDegree L: Int = 28
    ) -> (incidentSeries: Complex128, total: Complex128) {
        let xs = dipole.position
        let rs = simd.length(xs)
        let r = simd.length(x)
        precondition(rs > a && r > a)

        // Build right-handed local orthonormal frame (e1, e2, e3) with e3 = xs / rs (source at north pole (0, 0, rs))
        let e3 = xs / rs
        let helper = abs(e3.z) < 0.9 ? SIMD3<Float64>(0, 0, 1) : SIMD3<Float64>(1, 0, 0)
        let e1 = simd.normalize(simd.cross(helper, e3))
        let e2 = simd.cross(e3, e1)

        // Project complex dipole moment m into local triad: m' = (m1, m2, m3)
        let m = dipole.moment
        let m1 = m.x * e1.x + m.y * e1.y + m.z * e1.z
        let m2 = m.x * e2.x + m.y * e2.y + m.z * e2.z
        let m3 = m.x * e3.x + m.y * e3.y + m.z * e3.z

        // Receiver direction in local frame
        let xLocal = SIMD3<Float64>(simd.dot(x, e1), simd.dot(x, e2), simd.dot(x, e3))

        // Evaluate SphericalBessel from MUSE.Special at k*a, k*rs, and k*r
        let besselKa = SphericalBessel.evaluate(maxDegree: L, z: k * a)
        let besselKrs = SphericalBessel.evaluate(maxDegree: L, z: k * rs)
        let besselKr = SphericalBessel.evaluate(maxDegree: L, z: k * r)

        // Evaluate orthonormal real SphericalHarmonics from MUSE.Special at receiver direction xLocal
        // In ACN order (`l*(l+1) + m`) with `condonShortley = false`:
        // At north pole (0, 0, rs), ∇_{x'_s} [h_l^(1)(k r_s) Y_{l,m}(x'_s)] is nonzero ONLY for m in {-1, 0, +1}:
        //   m =  0 (∂/∂z'_s): k * h_l^(1)'(k r_s) * sqrt((2l + 1) / (4π))
        //   m = +1 (∂/∂x'_s): (h_l^(1)(k r_s) / r_s) * sqrt((2l + 1) / (4π)) * sqrt(l(l + 1) / 2)   (l >= 1)
        //   m = -1 (∂/∂y'_s): (h_l^(1)(k r_s) / r_s) * sqrt((2l + 1) / (4π)) * sqrt(l(l + 1) / 2)   (l >= 1)
        let yReal = SphericalHarmonics.evaluateReal(maxDegree: L,
                                                    direction: xLocal,
                                                    normalization: .orthonormal,
                                                    condonShortley: false)

        let ik = Complex128(real: 0.0, imag: k)
        var pIncSeries = Complex128.zero
        var pScat = Complex128.zero

        for l in 0...L {
            let norm0 = ((2.0 * Float64(l) + 1.0) / (4.0 * .pi)).squareRoot()

            // Longitudinal / radial dipole multipole amplitude A_{l, 0}
            let a0 = ik * m3 * (k * norm0) * besselKrs.h1Prime[l]
            let y0 = yReal[SphericalHarmonics.acnIndex(degree: l, order: 0)]
            var angularMode = a0 * y0

            if l >= 1 {
                let transScale = norm0 * (Float64(l * (l + 1)) * 0.5).squareRoot() / rs
                let h1Krs = besselKrs.h1[l]
                let aPlus1 = ik * m1 * transScale * h1Krs
                let aMinus1 = ik * m2 * transScale * h1Krs
                let yPlus1 = yReal[SphericalHarmonics.acnIndex(degree: l, order: 1)]
                let yMinus1 = yReal[SphericalHarmonics.acnIndex(degree: l, order: -1)]
                angularMode = angularMode + aPlus1 * yPlus1 + aMinus1 * yMinus1
            }

            if r < rs {
                pIncSeries = pIncSeries + angularMode * besselKr.j[l]
            }

            // Rigid sphere boundary condition ∂(p_inc + p_scat)/∂r|_{r=a} = 0 => -j'_l(ka) / h_l^(1)'(ka)
            let scatterRatio = -(besselKa.h1Prime[l].conj * (besselKa.jPrime[l] / besselKa.h1Prime[l].magnitudeSquared))
            pScat = pScat + angularMode * scatterRatio * besselKr.h1[l]
        }

        let pIncExact = dipole.pressure(at: x, wavenumber: Complex128(real: k, imag: 0))
        return (pIncSeries, pIncExact + pScat)
    }

    @Test
    func orientedDipole3DMieScatteringWithMUSESpecial() throws {
        let a = 0.5
        let k = 2.2 // ka = 1.1
        let dipole = BEM.DipoleSource3D(
            position: SIMD3<Float64>(0.75, -0.60, 1.35), // rs ≈ 1.6568 > a
            force: SIMD3<Complex128>(
                Complex128(real:  1.2, imag: -0.4),
                Complex128(real: -0.7, imag:  0.9),
                Complex128(real:  0.5, imag:  0.3)
            )
        )

        // Step 1: Self-verify MUSE.Special multipole addition theorem for p_inc at interior test points (a < r < rs)
        let interiorCheckPoints = [
            SIMD3<Float64>(0.55,  0.20,  0.35),
            SIMD3<Float64>(-0.40, 0.50, -0.30),
            SIMD3<Float64>(0.15, -0.65,  0.45),
        ]
        for pt in interiorCheckPoints {
            let (seriesInc, _) = Self.exactRigidSphereDipoleMie(wavenumber: k, sphereRadius: a, dipole: dipole, receiver: pt, maxDegree: 46)
            let closedInc = dipole.pressure(at: pt, wavenumber: Complex128(real: k, imag: 0))
            let relDiff = (seriesInc - closedInc).magnitude / max(closedInc.magnitude, 1e-15)
            #expect(relDiff < 1e-12, "MUSE.Special dipole addition theorem self-check failed: \(relDiff)")
        }

        // Also cross-check complex SH (`SphericalHarmonics.evaluateComplex`) rotational invariance
        let cSH = SphericalHarmonics.evaluateComplex(maxDegree: 4, direction: SIMD3(0.3, -0.7, 0.64), normalization: .orthonormal)
        let sumNormSq = (0...4).map { l -> Float64 in
            (-l...l).map { m in cSH[SphericalHarmonics.acnIndex(degree: l, order: m)].magnitudeSquared }.reduce(0, +)
        }
        for (l, s) in sumNormSq.enumerated() {
            let expectedUnsöld = Float64(2 * l + 1) / (4.0 * .pi)
            #expect(abs(s - expectedUnsöld) < 1e-13)
        }

        // Step 2: Evaluate exact analytical Mie total field at 12 3D receivers around the sphere
        var receivers = Array<SIMD3<Float64>>()
        for idx in 0..<12 {
            let phi = 2.0 * .pi * Float64(idx) / 12.0
            let z = -0.8 + 1.6 * Float64(idx) / 11.0
            let rho = (max(0.0, 1.0 - z * z)).squareRoot()
            let rDist = (idx % 2 == 0) ? 1.15 : 2.10
            receivers.append(SIMD3(rDist * rho * cos(phi), rDist * rho * sin(phi), rDist * z))
        }
        let expectedTotal = receivers.map {
            Self.exactRigidSphereDipoleMie(wavenumber: k, sphereRadius: a, dipole: dipole, receiver: $0, maxDegree: 32).total
        }

        let sphere = Geometry3D.Mesh.sphere(radius: a, subdivisions: 3, equalArea: true) // 1280 triangles

        // Verify Direct3D (Burton-Miller, Hybrid & Metal) and Indirect3D (Combined Brakhage-Werner, Hybrid)
        let directHyb = try BEM.Direct3D(
            wavenumber: k,
            mesh: sphere,
            condition: .rigid,
            options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
            solver: .hybrid(tolerance: 1e-4, rtol: 1e-7)
        )
        let directGPU = try BEM.Direct3D(
            wavenumber: k,
            mesh: sphere,
            condition: .rigid,
            options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
            solver: .metal(rtol: 1e-5)
        )
        let indirectHyb = try BEM.Indirect3D(
            wavenumber: k,
            mesh: sphere,
            condition: .rigid,
            options: .init(formulation: .combined, normalOrientation: .intoDomain),
            solver: .hybrid(tolerance: 1e-4, rtol: 1e-7)
        )

        let pDirectHyb = try directHyb.evaluate(receivers: receivers, dipoles: [dipole])
        let pDirectGPU = try directGPU.evaluate(receivers: receivers, dipoles: [dipole])
        let pIndirectHyb = try indirectHyb.evaluate(receivers: receivers, dipoles: [dipole])

        let errDirectHyb = Self.relativeL2Error(pDirectHyb, expectedTotal)
        let errDirectGPU = Self.relativeL2Error(pDirectGPU, expectedTotal)
        let errIndirectHyb = Self.relativeL2Error(pIndirectHyb, expectedTotal)

        print(String(format: "3D Dipole Rigid Sphere Mie Error (N=%d, ka=%.2f): DirectHyb=%.3e | DirectGPU=%.3e | IndirectHyb=%.3e",
                     sphere.triangleCount, k * a, errDirectHyb, errDirectGPU, errIndirectHyb))

        #expect(errDirectHyb < 2.0e-2, "Direct3D Hybrid dipole Mie error too high: \(errDirectHyb)")
        #expect(errDirectGPU < 3.0e-2, "Direct3D Metal fp32 dipole Mie error too high: \(errDirectGPU)")
        #expect(errIndirectHyb < 2.5e-2, "Indirect3D Hybrid dipole Mie error too high: \(errIndirectHyb)")
    }

    // MARK: - 4. Vibro-Acoustic Radiation Impedance Matrix (`BEM.computeRadiationImpedance`)

    @Test
    func vibroAcousticRadiationImpedancePulsatingAndOscillatingSphere() throws {
        let a = 0.25
        let rho0 = 1.204
        let c0 = 343.0
        let areaSphere = 4.0 * .pi * a * a
        let sphere = Geometry3D.Mesh.sphere(radius: a, subdivisions: 3, equalArea: true) // 1280 triangles
        let tris = sphere.triangles

        // Port 0: Breathing mode φ_0(e) = 1.0 (pulsating sphere)
        let modeBreathing = Array<Float64>(repeating: 1.0, count: tris.count)
        // Port 1: Rigid-body axial dipole mode φ_1(e) = n_z(e) (oscillating sphere along +z)
        let modeDipoleZ = tris.map { tri -> Float64 in
            let c = (tri.v0 + tri.v1 + tri.v2) / 3.0
            let len = simd.length(c)
            return len > 1e-12 ? (c.z / len) : 0.0
        }

        // 4A) Low-frequency asymptotic regime (ka = 0.05):
        //     - Breathing added mass -> 4 π a^3 ρ_0 (3 × displaced fluid mass)
        //     - Translating sphere added mass -> (2/3) π a^3 ρ_0 (0.5 × displaced fluid mass)
        //     - Strict passivity Re(Z_pp) > 0, reciprocity Z_01 ≈ Z_10, orthogonality |Z_01| << |Z_00|
        let kaLow = 0.05
        let kLow = kaLow / a
        let omegaLow = kLow * c0

        let zLow = try BEM.computeRadiationImpedance(
            mesh: sphere,
            velocityModes: [modeBreathing, modeDipoleZ],
            wavenumber: kLow,
            airDensity: rho0,
            speedOfSound: c0,
            options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
            solver: .hybrid(tolerance: 1e-4, rtol: 1e-8)
        )

        #expect(zLow.portCount == 2)
        let r0Low = zLow.radiationResistance(port: 0)
        let r1Low = zLow.radiationResistance(port: 1)
        let mAdd0Low = zLow.addedMass(port: 0, omega: omegaLow)
        let mAdd1Low = zLow.addedMass(port: 1, omega: omegaLow)

        let exactZ0SpecLow = Complex128(real: (rho0 * c0) * (kaLow * kaLow) / (1.0 + kaLow * kaLow),
                                        imag: -(rho0 * c0) * kaLow / (1.0 + kaLow * kaLow))
        let exactZ0MechLow = Complex128(real: exactZ0SpecLow.real * areaSphere,
                                        imag: exactZ0SpecLow.imag * areaSphere)
        let exactMAdd0Zero = 4.0 * .pi * (a * a * a) * rho0
        let exactMAdd0AtKa = exactMAdd0Zero / (1.0 + kaLow * kaLow)
        let exactMAdd1Zero = (2.0 / 3.0) * .pi * (a * a * a) * rho0

        print(String(format: "Pulsating Sphere (ka=%.2f): R_0=%.4e (exact %.4e), M_add0=%.5f kg (exact %.5f kg, ka->0: %.5f kg), M_add1=%.5f kg (exact %.5f kg)",
                     kaLow, r0Low, exactZ0MechLow.real, mAdd0Low, exactMAdd0AtKa, exactMAdd0Zero, mAdd1Low, exactMAdd1Zero))

        #expect(r0Low > 0.0 && r1Low > 0.0, "Radiation resistance must be strictly positive")
        #expect(abs(r0Low - exactZ0MechLow.real) / exactZ0MechLow.real < 2.5e-2)
        #expect(abs(mAdd0Low - exactMAdd0AtKa) / exactMAdd0AtKa < 1.5e-2)
        #expect(abs(mAdd0Low - exactMAdd0Zero) / exactMAdd0Zero < 2.0e-2)
        #expect(abs(mAdd1Low - exactMAdd1Zero) / exactMAdd1Zero < 2.5e-2)

        // Reciprocity & spherical harmonic orthogonality between l=0 and l=1 modes
        let z01 = zLow[0, 1]
        let z10 = zLow[1, 0]
        #expect((z01 - z10).magnitude / zLow[0, 0].magnitude < 1e-4, "Reciprocity Z_01 == Z_10 violated")
        #expect(z01.magnitude / zLow[0, 0].magnitude < 1e-3, "Breathing and dipole modes must be orthogonal")

        // 4B) Dispersive mid/high-frequency curve (ka = 0.6, 1.2, 2.0) against z(ka) = ρ_0 c_0 ka (ka - i) / (1 + (ka)^2)
        for ka in [0.6, 1.2, 2.0] {
            let k = ka / a
            let omega = k * c0
            let zMat = try BEM.computeRadiationImpedance(
                mesh: sphere,
                velocityModes: [modeBreathing],
                omega: omega,
                airDensity: rho0,
                speedOfSound: c0,
                options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
                solver: .hybrid(tolerance: 1e-4, rtol: 1e-7)
            )
            let zSpecActual = Complex128(real: zMat[0, 0].real / areaSphere, imag: zMat[0, 0].imag / areaSphere)
            let zSpecExact = Complex128(real: (rho0 * c0) * (ka * ka) / (1.0 + ka * ka),
                                        imag: -(rho0 * c0) * ka / (1.0 + ka * ka))
            let relErr = (zSpecActual - zSpecExact).magnitude / zSpecExact.magnitude
            #expect(zMat.radiationResistance(port: 0) > 0.0)
            #expect(zMat.addedMass(port: 0, omega: omega) > 0.0)
            #expect(relErr < 2.0e-2, "Pulsating sphere specific impedance error at ka=\(ka): \(relErr)")
        }
    }
}

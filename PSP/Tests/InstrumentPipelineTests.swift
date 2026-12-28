//
//  InstrumentPipelineTests.swift
//  MUTE — Comprehensive Verification for Instrument-Agnostic Physical Acoustics Pipeline:
//         1. Complex-wavenumber BEM (CPU/Hybrid/Metal 4), Buffer Reuse, Warm-Start & Causal CQ-BEM (H_dir / H_refl)
//         2. Sparse Block Lanczos Eigensolver (vs LAPACK dsygvd_), Arbitrary-Planform 2-Port Plate FEM & Passive Foster Continuum
//         3. GA MIMO Room Processor (SI ρ₀/(4πr), advanceSeconds, Polar Directivity, Shelf Early Taps, Obstacle Mesh, Clickless Crossfade)
//         4. Metal 4 Transient Compiler Non-Retention & External Queue Serializer Invocation
//
import Accelerate
import Acoustica
import Foundation
import Metal
import Numerics
import PSP
import simd
import Synchronization
import Testing

@Suite
struct InstrumentPipelineTestCases {

    // MARK: - 1. Complex-Wavenumber BEM (2D/3D, CPU vs Hybrid vs Metal 4, Reuse & Warm-Start)

    @Test
    func complexWavenumberBEMParityReuseAndWarmStart() throws {
        // 1A) 3D Rigid Sphere at Laplace-damped complex wavenumber k = 2.0 + 0.6i AND DC bin k = 0 + 0.8i
        let sphere = Geometry3D.Mesh.sphere(radius: 0.5, subdivisions: 2, equalArea: true) // 320 triangles
        let src = SIMD3<Float64>(0.0, 0.0, 1.8)
        let recs = [
            SIMD3<Float64>(0.0, 0.0, 1.2),
            SIMD3<Float64>(1.2, 0.3, 0.1),
            SIMD3<Float64>(0.0, 0.0, -1.4),
        ]

        let testKs: [Complex128] = [
            Complex128(real: 0.0, imag: 0.8),  // Pure imaginary DC Laplace bin
            Complex128(real: 2.0, imag: 0.6),  // Complex damped oscillating bin
        ]

        for k in testKs {
            let cpu = try BEM.Direct3D(
                wavenumber: k,
                mesh: sphere,
                condition: .rigid,
                options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
                solver: .cpu(rtol: 1e-8)
            )
            let hyb = try BEM.Direct3D(
                wavenumber: k,
                mesh: sphere,
                condition: .rigid,
                options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
                solver: .hybrid(tolerance: 1e-4, rtol: 1e-8)
            )
            let gpu = try BEM.Direct3D(
                wavenumber: k,
                mesh: sphere,
                condition: .rigid,
                options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
                solver: .metal(rtol: 1e-6)
            )

            let pCPU = try cpu.evaluate(receivers: recs, sources: [src])
            let pHyb = try hyb.evaluate(receivers: recs, sources: [src])
            let pGPU = try gpu.evaluate(receivers: recs, sources: [src])

            let normCPU = sqrt(pCPU.map(\.magnitudeSquared).reduce(0, +))
            let diffHyb = sqrt(zip(pCPU, pHyb).map { ($0 - $1).magnitudeSquared }.reduce(0, +)) / max(normCPU, 1e-12)
            let diffGPU = sqrt(zip(pCPU, pGPU).map { ($0 - $1).magnitudeSquared }.reduce(0, +)) / max(normCPU, 1e-12)

            #expect(normCPU > 1e-4)
            #expect(diffHyb < 1e-4, "Complex k=\(k) Hybrid vs CPU relDiff=\(diffHyb)")
            #expect(diffGPU < 3e-2, "Complex k=\(k) Metal fp32 vs CPU relDiff=\(diffGPU)")
        }

        // 1B) 2D Rigid Disk at complex wavenumber (including pure imaginary DC bin k = 0 + 0.7i)
        let disk = Geometry2D.Triangulation.disk(radius: 0.5, maxEdgeLength: 0.12)
        for k in testKs {
            let bem2D = try BEM.Direct2D(
                wavenumber: k,
                boundaries: disk.boundarySegments,
                condition: .rigid,
                options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
                solver: .cpu(rtol: 1e-8)
            )
            let p2D = try bem2D.evaluate(receivers: [SIMD2(1.2, 0.0), SIMD2(-1.2, 0.2)], sources: [SIMD2(1.8, 0.0)])
            for val in p2D {
                #expect(val.real.isFinite && val.imag.isFinite)
            }
            // At pure imaginary k = i*k_i, the 2D Green's function K_0(k_i r)/(2π) is strictly real -> scattered field is real!
            if k.real == 0 {
                let maxImag = p2D.map { abs($0.imag) }.max() ?? 0
                let maxReal = p2D.map { abs($0.real) }.max() ?? 1
                #expect(maxImag / maxReal < 1e-9, "Pure imaginary k=i*k_i must yield real field in 2D, got imag/real=\(maxImag / maxReal)")
            }
        }

        // 1C) PreparedBoundary3D buffer reuse + rebind + GMRES warm-start parity
        let k1 = Complex128(real: 1.5, imag: 0.5)
        let k2 = Complex128(real: 1.6, imag: 0.5)
        let prepared = BEM.PreparedBoundary3D(mesh: sphere, solver: .hybrid(tolerance: 1e-4, rtol: 1e-8))
        let op1 = try prepared.indirect(wavenumber: k1, condition: .rigid, options: .init(formulation: .combined, normalOrientation: .intoDomain))
        let sol1 = try op1.solve(sources: [src])
        let op2 = try prepared.indirect(wavenumber: k2, condition: .rigid, options: .init(formulation: .combined, normalOrientation: .intoDomain))
        let sol2Warm = try op2.solve(sources: [src], initialGuess: sol1.density)
        let sol2Cold = try op2.solve(sources: [src])

        let warmErr = zip(sol2Warm.density, sol2Cold.density).map { ($0 - $1).magnitude }.max() ?? 0
        let refNorm = sol2Cold.density.map(\.magnitude).max() ?? 1
        #expect(warmErr / refNorm < 1e-6, "Rebound + warm-started Indirect 3D BEM mismatch: \(warmErr / refNorm)")
    }

    // MARK: - 2. Open-Screen CQ-BEM Causality (<-100 dB pre-ringing) & H_dir / H_refl Separation

    @Test
    func openScreenCQBEMCausalityAndReflectionSplit() throws {
        // Build a 1.6 m × 1.6 m flat rigid screen at z = 0 with +n = (0, 0, +1) (outer shadow side = +z, inner reflective side = -z)
        let screen = Geometry3D.Mesh.quad(origin: SIMD3(-0.8, -0.8, 0.0),
                                          u: SIMD3(1.6, 0.0, 0.0),
                                          v: SIMD3(0.0, 1.6, 0.0),
                                          nu: 8, nv: 8)
        let source = BEM.BaffledVolumeSource3D(
            position: SIMD3(0.0, 0.0, -0.60),
            baffleNormal: SIMD3(0, 0, 1),
            baffleRadius: 0.25,
            airDensity: 1.204
        )
        let micShadow = SIMD3<Float64>(0.0, 0.0,  0.60) // Outer shadow side (+z, r = 1.20 m)
        let micRefl   = SIMD3<Float64>(0.25, 0.0, -0.45) // Inner reflective side (-z, r = 0.29 m)

        let fs = 8_000.0
        let c0 = 343.0
        let firLen = 256
        // Stay within the P0 mesh spatial resolution limit (h = 0.20 m => well-resolved up to ~900 Hz)
        let cq = try BEM.synthesizeOpenScreenCQ(
            screen: screen,
            sources: [source],
            receivers: [micShadow, micRefl],
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            advanceSeconds: 0.0,
            maxFrequencyHz: 900.0,
            options: .init(formulation: .doubleLayer, normalOrientation: .outwardFromDomain),
            solver: .cpu(rtol: 1e-7)
        )

        // 2A) Strict causality check on micShadow (r = 1.20 m => t_arr = 3.498 ms => n_arr ≈ 28 samples)
        // Check pre-arrival energy in samples 0 ..< 16 (well before geometric arrival at 28)
        let dirShadow = Array(cq.directFIR(zone: 0, mic: 0))
        let reflShadow = Array(cq.reflectFIR(zone: 0, mic: 0))
        let totShadow = zip(dirShadow, reflShadow).map(+)
        let preEnergy = totShadow[0..<16].map { $0 * $0 }.reduce(0, +)
        let totalEnergy = totShadow.map { $0 * $0 }.reduce(0, +)
        let preRatioDB = 10.0 * log10(max(preEnergy, 1e-30) / max(totalEnergy, 1e-30))
        print(String(format: "CQ-BEM Shadow FIR pre-arrival energy = %.1f dB (totalE=%.4e)", preRatioDB, totalEnergy))
        #expect(totalEnergy > 1e-8)
        #expect(preRatioDB < -100.0, "Non-causal pre-ringing exceeded -100 dB: \(preRatioDB) dB")

        // 2B) H_dir + H_refl separation invariants:
        // - On shadow side (+z, w_inner = 0): H_refl must be ~0, so H_dir carries the full diffraction/occlusion shadow even at reflectivity = 0!
        let reflShadowEnergy = reflShadow.map { $0 * $0 }.reduce(0, +)
        #expect(reflShadowEnergy / max(totalEnergy, 1e-30) < 1e-12, "Shadow side H_refl must be ~0 so shadow persists at reflectivity=0")

        // Compare shadow-side H_dir energy against free-field (no screen) at same receiver -> must show clear acoustic shadow attenuation!
        let cqFree = try BEM.synthesizeOpenScreenCQ(
            screen: Geometry3D.Mesh(vertices: [], indices: []),
            sources: [source],
            receivers: [micShadow],
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            advanceSeconds: 0.0,
            maxFrequencyHz: 900.0,
            solver: .cpu()
        )
        let freeShadowEnergy = cqFree.directFIR(zone: 0, mic: 0).map { $0 * $0 }.reduce(0, +)
        print(String(format: "CQ-BEM Shadow attenuation: screenE=%.4e vs freeE=%.4e (%.1f dB)",
                     totalEnergy, freeShadowEnergy, 10.0 * log10(totalEnergy / max(freeShadowEnergy, 1e-30))))
        #expect(totalEnergy < freeShadowEnergy * 0.70,
                "Rigid screen must shadow the outer receiver even at reflectivity=0 (screenE=\(totalEnergy) vs freeE=\(freeShadowEnergy))")

        // - On reflective inner side (-z, w_inner = 1): H_refl must carry significant specular reflection energy,
        //   and H_dir + 1.0 * H_refl must equal total scattered field!
        let reflInner = Array(cq.reflectFIR(zone: 0, mic: 1))
        let dirInner = Array(cq.directFIR(zone: 0, mic: 1))
        let reflInnerEnergy = reflInner.map { $0 * $0 }.reduce(0, +)
        let dirInnerEnergy = dirInner.map { $0 * $0 }.reduce(0, +)
        #expect(reflInnerEnergy > dirInnerEnergy * 0.01, "Reflective inner side must contain non-trivial H_refl energy")

        // 2C) Load into lock-free RT-safe BEM.OpenScreenConvolver, verify impulse response + reflectivity modulation + clickless update
        let conv = try #require(BEM.OpenScreenConvolver(result: cq, reflectivity: 1.0, surfaceBrightness: 1.0))
        var impulse = Array<Float64>(repeating: 0.0, count: 128)
        impulse[0] = 1.0
        var outR1 = Array<Float64>(repeating: 0.0, count: 2 * 128)
        conv.processBlock(zoneVolumeAccelerations: impulse, outputPlanar: &outR1, channelCount: 2, stride: 128, frameCount: 128)

        // Modulate reflectivity smoothly down to 0 and let the 4 ms slew settle on silence before firing the next impulse
        conv.reset()
        conv.setSurfaceCharacter(reflectivity: 0.0, surfaceBrightness: 1.0)
        let silence = Array<Float64>(repeating: 0.0, count: 512)
        var settle = Array<Float64>(repeating: 0.0, count: 2 * 512)
        conv.processBlock(zoneVolumeAccelerations: silence, outputPlanar: &settle, channelCount: 2, stride: 512, frameCount: 512)
        var outR0 = Array<Float64>(repeating: 0.0, count: 2 * 128)
        conv.processBlock(zoneVolumeAccelerations: impulse, outputPlanar: &outR0, channelCount: 2, stride: 128, frameCount: 128)

        // Shadow mic (ch 0) is invariant to reflectivity (since H_refl ≈ 0), while inner mic (ch 1) changes when reflectivity drops to 0
        let ch0Diff = zip(outR1[0..<128], outR0[0..<128]).map { abs($0 - $1) }.max() ?? 0
        let ch1Diff = zip(outR1[128..<256], outR0[128..<256]).map { abs($0 - $1) }.max() ?? 0
        #expect(ch0Diff < 1e-9, "Shadow mic output must not change with reflectivity: diff=\(ch0Diff)")
        #expect(ch1Diff > 1e-3, "Inner reflective mic output must respond to reflectivity change: diff=\(ch1Diff)")

        // Stage an update & process seamlessly
        #expect(conv.stageUpdate(cq, reflectivity: 0.5, surfaceBrightness: 0.6))
        var outStage = Array<Float64>(repeating: 0.0, count: 2 * 128)
        conv.processBlock(zoneVolumeAccelerations: impulse, outputPlanar: &outStage, channelCount: 2, stride: 128, frameCount: 128)
        let stageFinite = outStage.allSatisfy(\.isFinite)
        #expect(stageFinite)
    }

    // MARK: - 3. Sparse Block Lanczos Eigensolver vs Dense LAPACK `dsygvd_`

    @Test
    func sparseBlockLanczosMatchesDenseLAPACKAndCertifiesResiduals() throws {
        // Build a 48 × 48 symmetric positive definite lower-triangle CSC pair (K, M) (2D-like banded 5-point stiffness + consistent mass)
        let n = 48
        var denseK = Array<Float64>(repeating: 0.0, count: n * n)
        var denseM = Array<Float64>(repeating: 0.0, count: n * n)

        func setSym(_ mat: inout [Float64], _ r: Int, _ c: Int, _ v: Float64) {
            mat[c * n + r] = v
            mat[r * n + c] = v
        }
        for i in 0..<n {
            setSym(&denseK, i, i, 4.0 + 0.05 * Float64(i))
            setSym(&denseM, i, i, 1.0 + 0.02 * Float64(i % 7))
            if i + 1 < n {
                setSym(&denseK, i + 1, i, -1.2)
                setSym(&denseM, i + 1, i, 0.15)
            }
            if i + 6 < n {
                setSym(&denseK, i + 6, i, -0.7)
                setSym(&denseM, i + 6, i, 0.05)
            }
        }

        // Pack lower triangle into CSC
        var colStarts = Array<Int>(repeating: 0, count: n + 1)
        var rowIndices: Array<Int32> = []
        var kVals: Array<Float64> = []
        var mVals: Array<Float64> = []
        for c in 0..<n {
            colStarts[c] = rowIndices.count
            for r in c..<n {
                let kv = denseK[c * n + r]
                let mv = denseM[c * n + r]
                if kv != 0 || mv != 0 {
                    rowIndices.append(Int32(r))
                    kVals.append(kv)
                    mVals.append(mv)
                }
            }
        }
        colStarts[n] = rowIndices.count

        // Solve reference eigenvalues via LAPACK `dsygvd_`
        var aMat = denseK
        var bMat = denseM
        var wRef = Array<Float64>(repeating: 0.0, count: n)
        var itype: __LAPACK_int = 1
        var nLap: __LAPACK_int = __LAPACK_int(n)
        var lda = nLap, ldb = nLap
        var lwork: __LAPACK_int = 1 + 6 * nLap + 2 * nLap * nLap
        var liwork: __LAPACK_int = 3 + 5 * nLap
        var work = Array<Float64>(repeating: 0.0, count: Int(lwork))
        var iwork = Array<__LAPACK_int>(repeating: 0, count: Int(liwork))
        var info: __LAPACK_int = 0
        var jobz = CChar(UnicodeScalar("V").value)
        var uplo = CChar(UnicodeScalar("L").value)
        dsygvd_(&itype, &jobz, &uplo, &nLap, &aMat, &lda, &bMat, &ldb, &wRef, &work, &lwork, &iwork, &liwork, &info)
        #expect(info == 0)

        // Solve lowest 12 eigenpairs with our Sparse Block Lanczos solver
        let want = 12
        let res = FEM.lowestEigenpairs(
            dimension: n,
            columnStarts: colStarts,
            rowIndices: rowIndices,
            stiffness: kVals,
            mass: mVals,
            maxCount: want
        )

        #expect(res.status == .ok)
        #expect(res.count == want)
        #expect(res.maxResidual < 1e-8, "Block Lanczos certificate residual too high: \(res.maxResidual)")

        // Verify eigenvalue parity, eigenvector cosine parity, and M-orthonormality
        for i in 0..<want {
            let relLamErr = abs(res.eigenvalues[i] - wRef[i]) / max(abs(wRef[i]), 1e-12)
            #expect(relLamErr < 1e-10, "Eigenvalue \(i) mismatch: \(res.eigenvalues[i]) vs \(wRef[i])")

            // M-orthonormality against all j
            let vi = Array(res.eigenvector(i))
            for j in 0..<want {
                let vj = Array(res.eigenvector(j))
                var mDot = 0.0
                for r in 0..<n {
                    var rowSum = 0.0
                    for c in 0..<n { rowSum += denseM[c * n + r] * vj[c] }
                    mDot += vi[r] * rowSum
                }
                let expected = (i == j) ? 1.0 : 0.0
                #expect(abs(mDot - expected) < 1e-9, "M-orthonormality failed at (\(i),\(j)): \(mDot)")
            }
        }

        // Also verify shifted solve on a positive semi-definite free-free 1D chain (zero rigid-body mode λ_0 = 0)
        var cs2 = Array<Int>(repeating: 0, count: 13)
        var ri2: Array<Int32> = []
        var k2: Array<Float64> = []
        var m2: Array<Float64> = []
        for c in 0..<12 {
            cs2[c] = ri2.count
            ri2.append(Int32(c))
            k2.append((c == 0 || c == 11) ? 1.0 : 2.0)
            m2.append(1.0)
            if c + 1 < 12 {
                ri2.append(Int32(c + 1))
                k2.append(-1.0)
                m2.append(0.0)
            }
        }
        cs2[12] = ri2.count
        let shifted = FEM.lowestEigenpairs(dimension: 12, columnStarts: cs2, rowIndices: ri2,
                                           stiffness: k2, mass: m2, maxCount: 4, shift: 1.0)
        try #require(shifted.status == .ok && shifted.count == 4)
        #expect(abs(shifted.eigenvalues[0]) < 1e-10, "Free-free rigid-body mode must recover λ_0 = 0, got \(shifted.eigenvalues[0])")

        // Verify (K + shift*M)^-1 energy-norm certificate rejects severely ill-conditioned SPD pencil (cond ~ 2e13)
        // where Euclidean L2 residual appears tiny while K^-1 energy error blows up!
        let startsIll: Array<Int> = [0, 2, 3, 4, 5, 6, 7]
        let rowsIll: Array<Int32> = [0, 1, 1, 2, 3, 4, 5]
        let kIllCond: Array<Float64> = [1.0 + 1e-13, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        let mIll: Array<Float64> = [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        let illRes = FEM.lowestEigenpairs(
            dimension: 6,
            columnStarts: startsIll,
            rowIndices: rowsIll,
            stiffness: kIllCond,
            mass: mIll,
            maxCount: 2
        )
        #expect(illRes.count == 0, "Ill-conditioned pencil must return 0 certified modes, got \(illRes.count)")
        #expect(illRes.status == .verificationFailed, "Expected .verificationFailed, got \(illRes.status)")
    }

    // MARK: - 4. Non-Rectangular 2-Port `FEM.GeneralPlate2D` + Passive Foster Continuum

    @Test
    func nonRectangularTwoPortPlateAndFosterContinuumPassivityAndStability() throws {
        // Trapezoidal oblique-boundary planform (instrument-agnostic polygon!)
        let width = 1.10
        let length = 0.85
        let trapezoid: [SIMD2<Float64>] = [
            SIMD2(0.00, 0.00),
            SIMD2(width, 0.00),
            SIMD2(width * 0.92, length * 0.58),
            SIMD2(width * 0.35, length),
            SIMD2(0.00, length * 0.92),
        ]
        let planform = FEM.PlatePlanform.polygon(width: width, length: length, vertices: trapezoid)

        var params = PSPPlateParamsSI()
        params.width_x_m = width
        params.length_y_m = length
        params.center_thickness_m = 0.0085
        params.edge_thickness_m = 0.0060
        params.density_kg_m3 = 410.0
        params.Ex_Pa = 12.0e9
        params.Ey_Pa = 0.85e9
        params.Gxy_Pa = 0.72e9
        params.poisson_xy = 0.37
        params.rib_stiffness_factor = 0.0 // Explicitly modeled via discrete 1D ribs below
        params.rib_mass_ratio = 0.0
        params.bridge_mass_kg_m = 0.55
        params.rim_rot_stiffness = 12_000.0
        params.crown_arch_stiffness = 1.5e5
        params.wood_loss_factor = 0.025

        // Discrete 1D scalloped ribs + curved torsional bridge
        let rib1 = FEM.PlateStiffener1D(
            points: [SIMD2(0.15, 0.10), SIMD2(0.35, 0.45), SIMD2(0.50, 0.78)],
            flexuralEI: [8.0, 22.0, 8.0],
            linearMass: [0.06, 0.11, 0.06]
        )
        let curvedBridge = FEM.PlateStiffener1D(
            points: [SIMD2(0.20, 0.25), SIMD2(0.50, 0.38), SIMD2(0.82, 0.32)],
            uniformEI: 45.0,
            uniformGJ: 18.0,
            uniformLinearMass: 0.55,
            uniformRotaryInertia: 2.5e-4
        )
        let pins = [
            FEM.PlatePin2D(position: SIMD2(0.28, 0.29), direction: SIMD2(0.1, -1.0)),
            FEM.PlatePin2D(position: SIMD2(0.52, 0.37), direction: SIMD2(0.0, -1.0)),
            FEM.PlatePin2D(position: SIMD2(0.76, 0.33), direction: SIMD2(-0.1, -1.0)),
        ]

        let plate = try #require(FEM.GeneralPlate2D(
            params: params,
            planform: planform,
            grainAngleRadians: 38.0 * .pi / 180.0,
            nx: 14,
            ny: 12,
            stiffeners: [rib1, curvedBridge],
            pins: pins,
            zoneCount: 4,
            maxModes: 64,
            maxModalFreqHz: 2200.0,
            airDensity: 1.204,
            speedOfSound: 343.0,
            sampleRate: 48_000.0,
            visGridSize: SIMD2(16, 12)
        ))

        #expect(plate.solveStatus == .ok)
        #expect(plate.modeCount >= 16)
        #expect(plate.maxCertificateResidual < 1e-5)
        #expect(plate.areaMetersSquared > 0.45 && plate.areaMetersSquared < width * length)
        #expect(plate.gramPhiSquared.allSatisfy { $0 > 0 })
        #expect(plate.gramSlopeSquared.allSatisfy { $0 > 0 })

        // Verify visualization grid is non-zero inside polygon & zero outside corner (top-right corner is cut out)
        let vis = try #require(plate.visualizationBasis)
        #expect(vis.width == 16 && vis.height == 12)
        let topRightCell = (11 * 16 + 15) * plate.modeCount
        let topRightMag = vis.values[topRightCell..<(topRightCell + plate.modeCount)].map(abs).max() ?? 0
        #expect(topRightMag == 0.0, "Visualization basis outside polygon cutout must be zero")

        // Compare fundamental frequency against vacuum (airDensity = 0) -> air added mass must lower frequency!
        let plateVac = try #require(FEM.GeneralPlate2D(
            params: params, planform: planform, grainAngleRadians: 38.0 * .pi / 180.0,
            nx: 14, ny: 12, stiffeners: [rib1, curvedBridge], pins: pins, zoneCount: 4,
            maxModes: 16, maxModalFreqHz: 2200.0, airDensity: 0.0, sampleRate: 48_000.0
        ))
        #expect(plate.eigenfrequenciesHz[0] < plateVac.eigenfrequenciesHz[0],
                "Potential-flow air added mass must lower fundamental frequency (\(plate.eigenfrequenciesHz[0]) vs vac \(plateVac.eigenfrequenciesHz[0]))")

        // Build passive Foster above-band continuum bank
        let continuum = try #require(FEM.PlateContinuum(
            plate: plate,
            poleCount: 8,
            beamEI: 45.0,
            beamGJ: 18.0,
            beamLinearMass: 0.55,
            beamRotaryInertia: 2.5e-4,
            airDensity: 1.204,
            speedOfSound: 343.0,
            pinEndDistancesMeters: [0.10, 0.35, 0.12]
        ))
        #expect(continuum.poleCount == 8)
        #expect(continuum.staticResidualCompliancePort0.allSatisfy { $0 > 0 })
        #expect(continuum.staticResidualComplianceSlope.allSatisfy { $0 > 0 })

        // Verify strict 2-port passivity Re Y(ω) >= 0 across 20 Hz .. 16 kHz for plate + continuum combined!
        for p in 0..<pins.count {
            for fHz in stride(from: 20.0, through: 16_000.0, by: 113.0) {
                let w = 2.0 * .pi * fHz
                let yp = plate.drivingPointAdmittanceReal(pin: p, omega: w)
                let yc = continuum.drivingPointAdmittanceReal(pin: p, omega: w)
                #expect(yp.transverse >= 0.0 && yp.slope >= 0.0)
                #expect(yc.transverse >= 0.0 && yc.slope >= 0.0)
                #expect((yp.transverse + yc.transverse) > 0.0)
                #expect((yp.slope + yc.slope) > 0.0)
            }
        }

        // Long-term 2-port impulse stability (48,000 samples = 1.0 s): energy must decay cleanly without divergence
        var forces = Array<Float64>(repeating: 0.0, count: 2 * pins.count)
        var vels = Array<Float64>(repeating: 0.0, count: 2 * pins.count)
        var zAcc = Array<Float64>(repeating: 0.0, count: plate.zoneCount)

        forces[2] = 10.0  // 10 N transverse impulse at pin 1
        forces[3] = 0.5   // 0.5 N*m slope moment impulse at pin 1
        plate.stepPortsSample(portForces: forces, portVelocities: &vels, zoneVolumeAccelerations: &zAcc)
        continuum.stepPortsSample(portForces: forces, portVelocities: &vels, zoneVolumeAccelerations: &zAcc)
        let eInitialPlate = plate.energyJoules
        let eInitialCont = continuum.energyJoules
        #expect(eInitialPlate > 0 && eInitialCont > 0)

        forces[2] = 0.0
        forces[3] = 0.0
        var maxSample = 0.0
        for _ in 1..<48_000 {
            plate.stepPortsSample(portForces: forces, portVelocities: &vels, zoneVolumeAccelerations: &zAcc)
            continuum.stepPortsSample(portForces: forces, portVelocities: &vels, zoneVolumeAccelerations: &zAcc)
            for v in zAcc {
                #expect(v.isFinite)
                maxSample = max(maxSample, abs(v))
            }
        }
        #expect(maxSample > 0 && maxSample < 1e6)
        #expect(plate.energyJoules < eInitialPlate * 0.05, "Plate energy must decay monotonically")
        #expect(continuum.energyJoules < eInitialCont * 1e-4, "Continuum energy must decay rapidly")
    }

    // MARK: - 5. GA MIMO Room Processor (SI Scaling, advanceSeconds, Directivity, Shelf, Obstacles, Clickless Crossfade)

    @Test
    func gaMIMORoomScalingAdvanceDirectivityShelfObstaclesAndCrossfade() throws {
        let fs = 48_000.0
        let c0 = 343.0
        let rho0 = 1.204
        let roomSize = SIMD3<Float64>(10.0, 12.0, 6.0)

        // 5A) Free-field ρ₀ / (4π r) scaling + advanceSeconds timing alignment + polar directivity (omni vs front/rear cardioid)
        let anechoicBox = GA.ImageSource3D(
            roomSize: roomSize,
            medium: .lossless,
            options: .init(maxOrder: 0, includeDirect: true)
        ) { _ in .open }
        let mimo = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 4, crossfadeSeconds: 0.01))

        let emitter = GA.Transducer3D(position: SIMD3(5.0, 4.0, 2.0))
        let rDist = 2.0
        let micOmni  = GA.Transducer3D(position: SIMD3(5.0, 4.0 + rDist, 2.0), direction: SIMD3(0, -1, 0), cardioid: 0.0)
        let micFront = GA.Transducer3D(position: SIMD3(5.0, 4.0 + rDist, 2.0), direction: SIMD3(0, -1, 0), cardioid: 1.0)
        let micRear  = GA.Transducer3D(position: SIMD3(5.0, 4.0 + rDist, 2.0), direction: SIMD3(0,  1, 0), cardioid: 1.0)

        #expect(mimo.prepare(imageSource: anechoicBox,
                             emitters: [emitter],
                             receivers: [micOmni, micFront, micRear],
                             directPath: .freeField,
                             includeFDN: false))

        let nFrames = 512
        var impulse = Array<Float64>(repeating: 0.0, count: nFrames)
        impulse[0] = 1.0
        var out = Array<Float64>(repeating: 0.0, count: 3 * nFrames)
        mimo.render(acceleration: impulse, pressure: &out, frames: nFrames, channels: 3, stride: nFrames, accumulate: false)

        // Exact expected arrival sample and physical SI pressure integral ρ₀ / (4π r)
        let expectedSample = (rDist / c0) * fs // ≈ 279.88
        let expectedGain = rho0 / (4.0 * .pi * rDist)
        let ch0 = Array(out[0..<nFrames])
        let ch1 = Array(out[nFrames..<(2 * nFrames)])
        let ch2 = Array(out[(2 * nFrames)..<(3 * nFrames)])

        let peakIdx0 = ch0.indices.max(by: { abs(ch0[$0]) < abs(ch0[$1]) }) ?? 0
        let sum0 = ch0.reduce(0, +)
        let sum1 = ch1.reduce(0, +)
        let maxRear = ch2.map(abs).max() ?? 0

        #expect(abs(Double(peakIdx0) - expectedSample) <= 1.0, "Direct arrival index \(peakIdx0) vs expected \(expectedSample)")
        #expect(abs(sum0 - expectedGain) / expectedGain < 1e-2, "SI ρ₀/(4πr) scaling mismatch: \(sum0) vs \(expectedGain)")
        #expect(abs(sum1 - expectedGain) / expectedGain < 1e-2, "On-axis cardioid must match omni gain")
        #expect(maxRear < 1e-9, "Rear-facing cardioid must have null pickup, got \(maxRear)")

        // 5B) Verify `advanceSeconds` shifts arrival sample by exact offset on reflected path
        let refBox = GA.ImageSource3D(
            roomSize: roomSize,
            medium: .init(speedOfSound: c0, airDensity: rho0, airAbsorption: .standard),
            options: .init(maxOrder: 1, includeDirect: true)
        ) { face in face == 5 ? .plaster : .carpet }
        let mimoAdv0 = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 1))
        let mimoAdvS = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 1))
        let advSec = 0.005 // 240 samples exactly at 48 kHz
        #expect(mimoAdv0.prepare(imageSource: refBox, emitters: [emitter], receivers: [micOmni],
                                 directPath: .external(advanceSeconds: 0.0), includeFDN: false))
        #expect(mimoAdvS.prepare(imageSource: refBox, emitters: [emitter], receivers: [micOmni],
                                 directPath: .external(advanceSeconds: advSec), includeFDN: false))

        let lenRef = 2048
        var imp2 = Array<Float64>(repeating: 0.0, count: lenRef); imp2[0] = 1.0
        var p0 = Array<Float64>(repeating: 0.0, count: lenRef)
        var pS = Array<Float64>(repeating: 0.0, count: lenRef)
        mimoAdv0.render(acceleration: imp2, pressure: &p0, frames: lenRef, channels: 1, stride: lenRef, accumulate: false)
        mimoAdvS.render(acceleration: imp2, pressure: &pS, frames: lenRef, channels: 1, stride: lenRef, accumulate: false)

        let idx0 = p0.indices.max(by: { abs(p0[$0]) < abs(p0[$1]) }) ?? 0
        let idxS = pS.indices.max(by: { abs(pS[$0]) < abs(pS[$1]) }) ?? 0
        let expectedShift = Int(round(advSec * fs))
        #expect(abs((idx0 - idxS) - expectedShift) <= 1, "advanceSeconds shift \(idx0 - idxS) vs expected \(expectedShift)")

        // 5C) Verify octave-band shelf filtering on carpeted room: LF energy > HF energy in early reflections
        var lfSum = 0.0, hfSum = 0.0
        for (n, v) in p0.enumerated() {
            lfSum += v // DC sum
            hfSum += (n % 2 == 0 ? v : -v) // Nyquist alternating sum
        }
        #expect(abs(lfSum) > abs(hfSum) * 1.3, "Carpeted room early taps must attenuate HF relative to LF (DC=\(lfSum), Nyq=\(hfSum))")

        // 5D) Verify movable 3D obstacle screen occlusion (vertical plane at y = 5.0 between emitter y=4 and mic y=6)
        let screenVerts = [
            SIMD3<Float64>(3.5, 5.0, 0.5),
            SIMD3<Float64>(6.5, 5.0, 0.5),
            SIMD3<Float64>(6.5, 5.0, 3.5),
            SIMD3<Float64>(3.5, 5.0, 3.5),
        ]
        let vertScreen = Geometry3D.Mesh(vertices: screenVerts, indices: [SIMD3(0, 1, 2), SIMD3(0, 2, 3)])
        let mimoBlocked = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 1))
        #expect(mimoBlocked.prepare(imageSource: anechoicBox,
                                    emitters: [emitter],
                                    receivers: [micOmni],
                                    obstacles: [GA.ObstacleScreen3D(mesh: vertScreen, reflectivity: 0.9, transmission: 0.2)],
                                    directPath: .freeField,
                                    includeFDN: false))
        var pBlocked = Array<Float64>(repeating: 0.0, count: nFrames)
        mimoBlocked.render(acceleration: impulse, pressure: &pBlocked, frames: nFrames, channels: 1, stride: nFrames, accumulate: false)
        let sumBlocked = pBlocked.reduce(0, +)
        #expect(abs(sumBlocked - expectedGain * 0.2) / expectedGain < 0.03,
                "Interposed obstacle screen must attenuate direct path by transmission=0.2 (got \(sumBlocked / expectedGain))")

        // 5E) Clickless scene crossfade under continuous sine excitation (no sample-to-sample jump)
        let mimoX = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 2, maxReceiverCount: 2, crossfadeSeconds: 0.02))
        let ems2 = [
            GA.Transducer3D(position: SIMD3(4.5, 4.0, 1.5)),
            GA.Transducer3D(position: SIMD3(5.5, 4.0, 1.5)),
        ]
        let rxs2 = [
            GA.Transducer3D(position: SIMD3(4.2, 7.0, 1.7)),
            GA.Transducer3D(position: SIMD3(5.8, 7.0, 1.7)),
        ]
        let roomA = GA.ImageSource3D(roomSize: SIMD3(9, 10, 4), medium: .init(), options: .init(maxOrder: 1)) { _ in .plaster }
        let roomB = GA.ImageSource3D(roomSize: SIMD3(14, 16, 7), medium: .init(), options: .init(maxOrder: 1)) { _ in .carpet }
        #expect(mimoX.prepare(imageSource: roomA, emitters: ems2, receivers: rxs2, directPath: .freeField, includeFDN: true))

        let totalF = 4096
        var sineIn = Array<Float64>(repeating: 0.0, count: totalF * 2)
        for i in 0..<totalF {
            let s = sin(2.0 * .pi * 220.0 * Float64(i) / fs)
            sineIn[2 * i + 0] = s
            sineIn[2 * i + 1] = 0.7 * s
        }
        var outX = Array<Float64>(repeating: 0.0, count: 2 * totalF)
        let block = 128
        for start in stride(from: 0, to: totalF, by: block) {
            if start == 1024 {
                #expect(mimoX.prepare(imageSource: roomB, emitters: ems2, receivers: rxs2, directPath: .freeField, includeFDN: true))
            }
            sineIn.withUnsafeBufferPointer { inBuf in
                outX.withUnsafeMutableBufferPointer { outBuf in
                    mimoX.render(acceleration: inBuf.baseAddress!.advanced(by: start * 2),
                                 pressure: outBuf.baseAddress!.advanced(by: start),
                                 frames: block,
                                 channels: 2,
                                 stride: totalF,
                                 accumulate: false)
                }
            }
        }
        // Check smoothness across the crossfade transition [1024 ..< 2500] compared to steady-state max derivative
        let steadyMaxJump = (512..<1024).map { abs(outX[$0] - outX[$0 - 1]) }.max() ?? 1e-6
        let fadeMaxJump = (1024..<2500).map { abs(outX[$0] - outX[$0 - 1]) }.max() ?? 0
        #expect(fadeMaxJump < steadyMaxJump * 4.0 + 1e-5,
                "Crossfade produced discontinuity: fadeMaxJump=\(fadeMaxJump) vs steadyMaxJump=\(steadyMaxJump)")
    }

    // MARK: - 6. Metal 4 Transient Compiler Non-Retention & External Queue Serializer Invocation

    @Test
    func metal4TransientCompilerReleasedAndExternalSerializerInvoked() throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing else { return }

        let extQueue = try #require(device.makeMTL4CommandQueue())
        let lock = Mutex<Int>(0)
        let serializer = Metal4QueueSerializer { body in
            lock.withLock { count in
                count += 1
                body(extQueue)
            }
        }

        let sphere = Geometry3D.Mesh.sphere(radius: 0.6, subdivisions: 2, equalArea: true) // 320 tris
        let room = Geometry3D.Mesh.box(origin: .zero, size: SIMD3(6, 5, 3.5), maxEdgeLength: 1.5)

        weak var weakCompiler: AnyObject?
        let (bem, rt): (BEM.Direct3D<BEM.GMRES>, GA.RayTrace3D) = try autoreleasepool {
            let desc = MTL4CompilerDescriptor()
            desc.label = "Pipeline.Transient.Compiler"
            let comp = try device.makeCompiler(descriptor: desc)
            weakCompiler = comp

            let b = try BEM.Direct3D(
                wavenumber: Complex128(real: 1.5, imag: 0.3),
                mesh: sphere,
                condition: .rigid,
                solver: .hybrid(tolerance: 1e-4, on: extQueue, serializer: serializer, with: comp)
            )
            let r = GA.RayTrace3D(
                mesh: room,
                medium: .lossless,
                options: .init(rayCount: 2000, maxBounces: 20, receiverRadius: 0.35, backend: .metal),
                on: extQueue,
                serializer: serializer,
                with: comp
            ) { _ in GA.Material(absorption: 0.25, scattering: 0.5) }
            return (b, r)
        }

        #expect(weakCompiler == nil, "Transient MTL4Compiler must be released immediately after initialization")

        // Run GPU work on both solvers and verify external serializer guarded every submission
        _ = bem.multiply(Array(repeating: Complex128(real: 1, imag: 0), count: sphere.triangleCount))
        _ = rt.traceEchogram(source: SIMD3(2, 2, 1.5), receiver: SIMD3(4, 3, 1.5))

        let serializedCalls = lock.withLock { $0 }
        #expect(serializedCalls >= 4, "External Metal4QueueSerializer must guard all queue submissions (calls=\(serializedCalls))")
    }

    // MARK: - 7. `GeneralPlate2D` Custom Zone Callback, Pin Thickness, `PSPPlateFEM` Export & Continuum Getters

    @Test
    func generalPlateCustomZonePinThicknessExportAndContinuumGetters() throws {
        var params = PSPPlateParamsSI()
        params.width_x_m = 0.90
        params.length_y_m = 0.75
        params.center_thickness_m = 0.0080
        params.edge_thickness_m = 0.0080 // Flat base params so any thickness difference comes strictly from `thickness` callback!
        params.density_kg_m3 = 420.0
        params.Ex_Pa = 11.5e9
        params.Ey_Pa = 0.90e9
        params.Gxy_Pa = 0.70e9
        params.poisson_xy = 0.36
        params.rib_stiffness_factor = 4.0
        params.rib_mass_ratio = 0.15
        params.rim_rot_stiffness = 10_000.0
        params.crown_arch_stiffness = 1.0e5
        params.wood_loss_factor = 0.022

        let pins = [
            FEM.PlatePin2D(position: SIMD2(0.25, 0.55), direction: SIMD2(0.0, 1.0)), // x < y -> zone 1, thin (5 mm)
            FEM.PlatePin2D(position: SIMD2(0.65, 0.25), direction: SIMD2(1.0, 0.0)), // x > y -> zone 2, thick (12 mm)
        ]

        let cfg = FEM.GeneralPlate2D.Config(
            params: params,
            nx: 10,
            ny: 8,
            pins: pins,
            zoneCount: 4,
            maxModes: 48,
            maxModalFreqHz: 1800.0,
            sampleRate: 48_000.0,
            visGridSize: SIMD2(8, 6),
            thickness: { pt in pt.x > pt.y ? 0.0120 : 0.0050 },
            zoneFunction: { pt in pt.x > pt.y ? 2 : 1 }
        )
        let plate = try #require(FEM.GeneralPlate2D(config: cfg))
        #expect(plate.modeCount >= 8)

        // Zones 0 and 3 receive zero quadrature area because zoneFunction maps everywhere to 1 or 2!
        let zMat = plate.modeToZoneArea
        let mCount = plate.modeCount
        let z0Max = (0..<mCount).map { abs(zMat[0 * mCount + $0]) }.max() ?? 0.0
        let z1Max = (0..<mCount).map { abs(zMat[1 * mCount + $0]) }.max() ?? 0.0
        let z2Max = (0..<mCount).map { abs(zMat[2 * mCount + $0]) }.max() ?? 0.0
        let z3Max = (0..<mCount).map { abs(zMat[3 * mCount + $0]) }.max() ?? 0.0
        #expect(z0Max == 0.0 && z3Max == 0.0)
        #expect(z1Max > 1e-4 && z2Max > 1e-4)

        // Continuum must honor custom `zoneFunction` (`pinZone == [1, 2]`), custom `pin_thickness_m` (thin pin 0 more mobile than thick pin 1),
        // and `totalBeamMass` in `PlateContinuum.Config`!
        let contLight = try #require(FEM.PlateContinuum(plate: plate, config: .init(poleCount: 6, totalBeamMass: 0.0)))
        let contHeavy = try #require(FEM.PlateContinuum(plate: plate, config: .init(poleCount: 6, totalBeamMass: 3.5)))
        #expect(contLight.pinZone == [1, 2])
        #expect(contLight.gramPort0Squared[0] > contLight.gramPort0Squared[1] * 2.0,
                "Thin 5 mm pin must have much higher Foster mobility than thick 12 mm pin")
        #expect(contLight.omega.count == 12 && contLight.sigma.count == 12)
        #expect(contLight.rotCos.count == 12 && contLight.rotSin.count == 12)
        #expect(contLight.b0.count == 12 && contLight.bSlope.count == 12 && contLight.zoneArea.count == 12)
        let areaSumLight = contLight.zoneArea.reduce(0.0, +)
        let areaSumHeavy = contHeavy.zoneArea.reduce(0.0, +)
        #expect(areaSumHeavy < areaSumLight, "Positive totalBeamMass must reduce SEA modal radiation area")

        // Export to heap-allocated fixed-capacity `PSPPlateFEM` (~340 KB; avoid stack overflow on 512 KB worker threads!)
        let femPtr = UnsafeMutablePointer<PSPPlateFEM>.allocate(capacity: 1)
        defer { femPtr.deallocate() }
        let stride = 64
        let visCells = 8 * 6
        var slpExport = Array<Float64>(repeating: -1.0, count: pins.count * stride)
        var visExport = Array<Float32>(repeating: -1.0, count: visCells * stride)
        plate.export(to: femPtr, slopeToMode: &slpExport, maxModesStride: stride, visPhi: &visExport, visCells: visCells)

        #expect(Int(femPtr.pointee.num_pins) == 2 && Int(femPtr.pointee.num_zones) == 4 && Int(femPtr.pointee.num_modes) == mCount)
        let slpRef = plate.slopeToMode
        for p in 0..<pins.count {
            for m in 0..<mCount {
                #expect(abs(slpExport[p * stride + m] - slpRef[p * mCount + m]) < 1e-15)
            }
            for m in mCount..<stride {
                #expect(slpExport[p * stride + m] == 0.0)
            }
        }
        let visRef = try #require(plate.visualizationBasis)
        for c in 0..<visCells {
            for m in 0..<mCount {
                #expect(visExport[c * stride + m] == visRef.values[c * mCount + m])
            }
        }

        // Low `maxModalFreqHz` below fundamental must still retain at least mode 0 cleanly
        let plateLowCut = try #require(FEM.GeneralPlate2D(params: params, nx: 8, ny: 6, pins: pins, maxModes: 8, maxModalFreqHz: 5.0))
        #expect(plateLowCut.modeCount == 1)

        // Buckled/indefinite `crown_arch_stiffness < 0` must NOT be clamped to 0: must fail Cholesky with `PSP_EIGS_FACTORIZATION_FAILED`
        var cCfg = PSPGeneralPlateConfig()
        cCfg.base = params
        cCfg.base.crown_arch_stiffness = -1.0e9
        cCfg.nx = 8
        cCfg.ny = 6
        cCfg.max_modes = 8
        cCfg.max_modal_freq_hz = 1800.0
        cCfg.sample_rate_hz = 48_000.0
        var cPin = PSPPlatePinSpec(x_m: 0.45, y_m: 0.35, dir_x: 0.0, dir_y: 1.0)
        var buckledStatus = PSP_EIGS_OK
        let buckledPtr = psp_general_plate_create(&cCfg, nil, 0, &cPin, 1, nil, 4, 0.80, &buckledStatus)
        #expect(buckledPtr == nil)
        #expect(buckledStatus == PSP_EIGS_FACTORIZATION_FAILED)

        cCfg.base.crown_arch_stiffness = .nan
        var nanStatus = PSP_EIGS_OK
        let nanPtr = psp_general_plate_create(&cCfg, nil, 0, &cPin, 1, nil, 4, 0.80, &nanStatus)
        #expect(nanPtr == nil)
        #expect(nanStatus == PSP_EIGS_INVALID_ARGUMENT)

        // Verify 2D 64-angle orthotropic SEA continuum radiation has zero 1D-sinc notches across high treble (e.g. C8 = 4186 Hz)
        let contTreble = try #require(FEM.PlateContinuum(plate: plate, config: .init(poleCount: 12, cutoffHz: 1800.0, maxFrequencyHz: 12_000.0)))
        let pCountT = contTreble.poleCount
        let omT = contTreble.omega
        let sgT = contTreble.sigma
        let b0T = contTreble.b0
        let zaT = contTreble.zoneArea
        func continuumAccelMag(pin: Int, freqHz: Float64) -> Float64 {
            let w = 2.0 * .pi * freqHz
            let w2 = w * w
            var re = 0.0, im = 0.0
            let base = pin * pCountT
            for j in 0..<pCountT {
                let dr = omT[base + j] * omT[base + j] + sgT[base + j] * sgT[base + j] - w2
                let di = -2.0 * sgT[base + j] * w
                let den = max(1e-18, dr * dr + di * di)
                let sc = (-w2 * b0T[base + j] * zaT[base + j]) / den
                re += dr * sc
                im += di * sc
            }
            return hypot(re, im)
        }
        let magC8 = continuumAccelMag(pin: 0, freqHz: 4186.0)
        let mag3k = continuumAccelMag(pin: 0, freqHz: 3000.0)
        let mag6k = continuumAccelMag(pin: 0, freqHz: 6000.0)
        #expect(magC8 > 0.35 * min(mag3k, mag6k), "High-treble C8 (4186 Hz) radiation must remain smooth without 1D sinc notch")
    }

    @Test
    func kspHookRegistrationAndNavierOrthotropicPlateParityViaMUSELinAlgEigs() throws {
        // Verify both `dlsym` fallback (after clearing atomic hook) and explicit `FEM.installKSPHooks()`
        var params = PSPPlateParamsSI()
        let lx = 0.64, ly = 0.52, h = 0.006, rho = 440.0
        let ex = 11.0e9, ey = 1.1e9, gxy = 0.75e9, nuXY = 0.32
        params.width_x_m = lx
        params.length_y_m = ly
        params.center_thickness_m = h
        params.edge_thickness_m = h
        params.density_kg_m3 = rho
        params.Ex_Pa = ex
        params.Ey_Pa = ey
        params.Gxy_Pa = gxy
        params.poisson_xy = nuXY
        params.wood_loss_factor = 0.01

        psp_general_plate_register_eigs_hook(nil)
        var cCfg = PSPGeneralPlateConfig()
        cCfg.base = params
        cCfg.nx = 8
        cCfg.ny = 8
        cCfg.max_modes = 6
        cCfg.max_modal_freq_hz = 4000.0
        cCfg.air_density_kg_m3 = 0.0
        cCfg.speed_of_sound_m_s = 343.0
        cCfg.sample_rate_hz = 48_000.0
        var cPin = PSPPlatePinSpec(x_m: 0.25, y_m: 0.21, dir_x: 0.0, dir_y: 1.0)
        var dlsymStatus = PSP_EIGS_INVALID_ARGUMENT
        let dlsymPtr = psp_general_plate_create(&cCfg, nil, 0, &cPin, 1, nil, 2, 0.80, &dlsymStatus)
        #expect(dlsymPtr != nil && dlsymStatus == PSP_EIGS_OK)
        if let dlsymPtr { psp_general_plate_destroy(dlsymPtr) }

        FEM.installKSPHooks()
        let plate = try #require(FEM.GeneralPlate2D(
            params: params,
            nx: 14,
            ny: 14,
            pins: [FEM.PlatePin2D(position: SIMD2(0.25, 0.21))],
            zoneCount: 2,
            maxModes: 8,
            maxModalFreqHz: 4000.0,
            airDensity: 0.0,
            sampleRate: 48_000.0
        ))
        #expect(plate.solveStatus == .ok)
        #expect(plate.modeCount >= 6)
        #expect(plate.maxCertificateResidual < 1e-9)

        let nuYX = nuXY * (ey / ex)
        let denom = 1.0 - nuXY * nuYX
        let ih = (h * h * h) / 12.0
        let d11 = ih * ex / denom
        let d22 = ih * ey / denom
        let d12 = ih * nuXY * ey / denom
        let d66 = ih * gxy
        var navierHz: [Float64] = []
        for m in 1...8 {
            for n in 1...8 {
                let kx = Float64(m) * .pi / lx
                let ky = Float64(n) * .pi / ly
                let om2 = (d11 * pow(kx, 4) + 2.0 * (d12 + 2.0 * d66) * kx * kx * ky * ky + d22 * pow(ky, 4)) / (rho * h)
                navierHz.append(om2.squareRoot() / (2.0 * .pi))
            }
        }
        navierHz.sort()
        for idx in 0..<6 {
            let relErr = abs(plate.eigenfrequenciesHz[idx] - navierHz[idx]) / navierHz[idx]
            #expect(relErr < 1e-3, "Navier orthotropic plate mode \(idx) mismatch: got \(plate.eigenfrequenciesHz[idx]) vs \(navierHz[idx])")
        }
    }
}

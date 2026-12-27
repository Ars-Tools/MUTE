//
//  BEMIndirectTests.swift
//  MUTE — Verification Suite for Generic Indirect BEM (`BEM.Indirect<Geometry2D / Geometry3D, Solver>`)
//         Covers closed scatterers (Mie + irregular frequency + Direct parity),
//         zero-thickness open thin screens (rigid Double-Layer & soft Single-Layer),
//         and SolverStrategy parity (`BEM.LU` vs `BEM.GMRES(0 / 1e-4 / .infinity)`).
//
import Foundation
import Numerics
import Testing
import simd
@testable import PSP

@Suite
struct BEMIndirectTestCases {

    private static func scale(_ z: Complex128, _ s: Float64) -> Complex128 {
        Complex128(real: z.real * s, imag: z.imag * s)
    }

    private static func relativeL2Error(_ actual: Array<Complex128>, _ expected: Array<Complex128>) -> Float64 {
        precondition(actual.count == expected.count)
        var num = 0.0
        var den = 0.0
        for (a, e) in zip(actual, expected) {
            num += (a - e).magnitudeSquared
            den += e.magnitudeSquared
        }
        return sqrt(num / max(den, 1e-30))
    }

    private static func mieCylinder2D(k: Float64, radius a: Float64,
                                      receiver: SIMD2<Float64>,
                                      rigid: Bool, maxOrder: Int = 25) -> Complex128 {
        let r = length(receiver)
        let theta = atan2(receiver.y, receiver.x)
        let ka = k * a
        let kr = k * r
        let pInc = Complex128(real: cos(k * receiver.x), imag: sin(k * receiver.x))

        var pScat = Complex128.zero
        var iPowM = Complex128(real: 1, imag: 0)
        for m in 0...maxOrder {
            let eps: Float64 = (m == 0) ? 1.0 : 2.0
            let jm_ka = jn(Int32(m), ka)
            let ym_ka = yn(Int32(m), ka)
            let jm_kr = jn(Int32(m), kr)
            let ym_kr = yn(Int32(m), kr)
            let hm_kr = Complex128(real: jm_kr, imag: ym_kr)

            let coeff: Complex128
            if rigid {
                let jp_ka = (Float64(m) / ka) * jm_ka - jn(Int32(m + 1), ka)
                let yp_ka = (Float64(m) / ka) * ym_ka - yn(Int32(m + 1), ka)
                let hp_ka = Complex128(real: jp_ka, imag: yp_ka)
                coeff = scale(hp_ka.conj, jp_ka / hp_ka.magnitudeSquared)
            } else {
                let hm_ka = Complex128(real: jm_ka, imag: ym_ka)
                coeff = scale(hm_ka.conj, jm_ka / hm_ka.magnitudeSquared)
            }

            let term = scale(iPowM * coeff * hm_kr, eps * cos(Float64(m) * theta))
            pScat = pScat - term
            iPowM = iPowM * Complex128(real: 0, imag: 1)
        }
        return pInc + pScat
    }

    private static func sphericalBessel(maxN: Int, z: Float64) -> (j: Array<Float64>, y: Array<Float64>) {
        var y = Array<Float64>(repeating: 0, count: maxN + 2)
        y[0] = -cos(z) / z
        y[1] = -cos(z) / (z * z) - sin(z) / z
        for n in 1...maxN {
            y[n + 1] = Float64(2 * n + 1) / z * y[n] - y[n - 1]
        }

        let mStart = maxN + 32
        var jRaw = Array<Float64>(repeating: 0, count: mStart + 2)
        jRaw[mStart] = 1.0
        for n in stride(from: mStart, through: 1, by: -1) {
            jRaw[n - 1] = Float64(2 * n + 1) / z * jRaw[n] - jRaw[n + 1]
        }
        let j0Exact = sin(z) / z
        let j1Exact = sin(z) / (z * z) - cos(z) / z
        let scale = abs(j0Exact) >= abs(j1Exact)
            ? (j0Exact / jRaw[0])
            : (j1Exact / jRaw[1])
        var j = Array<Float64>(repeating: 0, count: maxN + 2)
        for n in 0...(maxN + 1) {
            j[n] = jRaw[n] * scale
        }
        return (j, y)
    }

    private static func mieSphere3D(k: Float64, radius a: Float64,
                                    receiver: SIMD3<Float64>,
                                    rigid: Bool, maxOrder: Int = 20) -> Complex128 {
        let r = length(receiver)
        let cosTheta = receiver.z / r
        let ka = k * a
        let kr = k * r
        let pInc = Complex128(real: cos(k * receiver.z), imag: sin(k * receiver.z))

        let (jKa, yKa) = sphericalBessel(maxN: maxOrder, z: ka)
        let (jKr, yKr) = sphericalBessel(maxN: maxOrder, z: kr)

        var p0 = 1.0
        var p1 = cosTheta
        var pScat = Complex128.zero
        var iPowN = Complex128(real: 1, imag: 0)

        for n in 0...maxOrder {
            let pn: Float64
            if n == 0 {
                pn = p0
            } else if n == 1 {
                pn = p1
            } else {
                pn = (Float64(2 * n - 1) * cosTheta * p1 - Float64(n - 1) * p0) / Float64(n)
                p0 = p1
                p1 = pn
            }

            let hnKr = Complex128(real: jKr[n], imag: yKr[n])
            let coeff: Complex128
            if rigid {
                let jpKa = (Float64(n) / ka) * jKa[n] - jKa[n + 1]
                let ypKa = (Float64(n) / ka) * yKa[n] - yKa[n + 1]
                let hpKa = Complex128(real: jpKa, imag: ypKa)
                coeff = scale(hpKa.conj, jpKa / hpKa.magnitudeSquared)
            } else {
                let hnKa = Complex128(real: jKa[n], imag: yKa[n])
                coeff = scale(hnKa.conj, jKa[n] / hnKa.magnitudeSquared)
            }

            let term = scale(iPowN * coeff * hnKr, Float64(2 * n + 1) * pn)
            pScat = pScat - term
            iPowN = iPowN * Complex128(real: 0, imag: 1)
        }
        return pInc + pScat
    }

    // MARK: - 2D Closed Scatterers & Irregular Frequencies

    @Test
    func rigidAndSoftCylinder2DIndirectMie() throws {
        let k = 2.0
        let radius = 1.0
        let mesh = Geometry2D.Mesh.circle(radius: radius, segments: 120)
        let receivers = (0..<8).map { i -> SIMD2<Float64> in
            let th = Float64(i) * .pi / 4.0
            return SIMD2(2.5 * cos(th), 2.5 * sin(th))
        }
        let expRigid = receivers.map { Self.mieCylinder2D(k: k, radius: radius, receiver: $0, rigid: true) }
        let expSoft  = receivers.map { Self.mieCylinder2D(k: k, radius: radius, receiver: $0, rigid: false) }

        // Rigid cylinder: Single-Layer and Combined (GMRES & LU)
        for form in [BEM.IndirectFormulation.singleLayer, .combined] {
            let opts = BEM.IndirectOptions(formulation: form, normalOrientation: .intoDomain)
            let gm = try BEM.Indirect2D(wavenumber: k, boundaries: mesh, condition: .rigid, options: opts,
                                        solver: .cpu(rtol: 1e-9))
            let lu = try BEM.Indirect2D(wavenumber: k, boundaries: mesh, condition: .rigid, options: opts,
                                        solver: .lu)
            let pGM = try gm.evaluate(receivers: receivers, planeWaveDirection: SIMD2(1, 0))
            let pLU = try lu.evaluate(receivers: receivers, planeWaveDirection: SIMD2(1, 0))
            let errGM = Self.relativeL2Error(pGM, expRigid)
            let diffLU = Self.relativeL2Error(pGM, pLU)
            #expect(errGM < 1.5e-2, "2D Indirect rigid cylinder (\(form)) Mie error: \(errGM)")
            #expect(diffLU < 1e-7, "2D Indirect rigid cylinder (\(form)) GMRES vs LU mismatch: \(diffLU)")
        }

        // Soft cylinder: Double-Layer and Combined (GMRES & LU)
        for form in [BEM.IndirectFormulation.doubleLayer, .combined] {
            let opts = BEM.IndirectOptions(formulation: form, normalOrientation: .intoDomain)
            let gm = try BEM.Indirect2D(wavenumber: k, boundaries: mesh, condition: .soft, options: opts,
                                        solver: .cpu(rtol: 1e-9))
            let lu = try BEM.Indirect2D(wavenumber: k, boundaries: mesh, condition: .soft, options: opts,
                                        solver: .lu)
            let pGM = try gm.evaluate(receivers: receivers, planeWaveDirection: SIMD2(1, 0))
            let pLU = try lu.evaluate(receivers: receivers, planeWaveDirection: SIMD2(1, 0))
            let errGM = Self.relativeL2Error(pGM, expSoft)
            let diffLU = Self.relativeL2Error(pGM, pLU)
            #expect(errGM < 1.5e-2, "2D Indirect soft cylinder (\(form)) Mie error: \(errGM)")
            #expect(diffLU < 1e-7, "2D Indirect soft cylinder (\(form)) GMRES vs LU mismatch: \(diffLU)")
        }
    }

    @Test
    func cylinder2DIndirectCombinedAtIrregularFrequency() throws {
        // First interior Dirichlet eigenvalue of the unit disk: j_{0,1} = 2.4048255576957727
        let k = 2.4048255576957727
        let mesh = Geometry2D.Mesh.circle(radius: 1.0, segments: 120)
        let receivers = (0..<8).map { i -> SIMD2<Float64> in
            let th = Float64(i) * .pi / 4.0
            return SIMD2(2.5 * cos(th), 2.5 * sin(th))
        }
        let opts = BEM.IndirectOptions(formulation: .combined, normalOrientation: .intoDomain)

        let rigid = try BEM.Indirect2D(wavenumber: k, boundaries: mesh, condition: .rigid, options: opts,
                                       solver: .cpu(rtol: 1e-8))
        let pRigid = try rigid.evaluate(receivers: receivers, planeWaveDirection: SIMD2(1, 0))
        let expRigid = receivers.map { Self.mieCylinder2D(k: k, radius: 1.0, receiver: $0, rigid: true) }
        #expect(Self.relativeL2Error(pRigid, expRigid) < 1.5e-2, "2D Indirect combined rigid at j_{0,1}")

        let soft = try BEM.Indirect2D(wavenumber: k, boundaries: mesh, condition: .soft, options: opts,
                                      solver: .cpu(rtol: 1e-8))
        let pSoft = try soft.evaluate(receivers: receivers, planeWaveDirection: SIMD2(1, 0))
        let expSoft = receivers.map { Self.mieCylinder2D(k: k, radius: 1.0, receiver: $0, rigid: false) }
        #expect(Self.relativeL2Error(pSoft, expSoft) < 1.5e-2, "2D Indirect combined soft at j_{0,1}")
    }

    // MARK: - 2D Zero-Thickness Open Thin Screens (Baffles)

    @Test
    func openThinScreen2DRigidAndSoft() throws {
        // Zero-thickness baffle along x = 0, y ∈ [-1, 1]
        let k = 3.0
        let baffle = Geometry2D.Mesh.line(from: SIMD2(0, -1), to: SIMD2(0, 1), maxEdgeLength: 2.0 / 80.0)

        // Symmetric front/back observation points across the screen
        let front = [SIMD2<Float64>(-1.0, 0.0), SIMD2<Float64>(-1.5, 0.4), SIMD2<Float64>(-0.8, -0.5)]
        let back  = [SIMD2<Float64>( 1.0, 0.0), SIMD2<Float64>( 1.5, 0.4), SIMD2<Float64>( 0.8, -0.5)]

        // 1) Open Rigid Thin Screen (Double-Layer: H μ = -∂p_inc/∂n)
        let rigidOpts = BEM.IndirectOptions(formulation: .doubleLayer)
        let rigidGM = try BEM.Indirect2D(wavenumber: k, boundaries: baffle, condition: .rigid, options: rigidOpts,
                                         solver: .cpu(rtol: 1e-9))
        let rigidLU = try BEM.Indirect2D(wavenumber: k, boundaries: baffle, condition: .rigid, options: rigidOpts,
                                         solver: .lu)

        let solRigidGM = try rigidGM.solve(planeWaveDirection: SIMD2(1, 0))
        let solRigidLU = try rigidLU.solve(planeWaveDirection: SIMD2(1, 0))
        let scatFront = rigidGM.evaluateScattered(receivers: front, solution: solRigidGM)
        let scatBack  = rigidGM.evaluateScattered(receivers: back,  solution: solRigidGM)
        let scatFrontLU = rigidLU.evaluateScattered(receivers: front, solution: solRigidLU)

        // Double-layer potential of a flat screen is strictly antisymmetric across the screen plane: p_s(+x,y) = -p_s(-x,y)
        let antisymErr = Self.relativeL2Error(scatBack, scatFront.map { -$0 })
        #expect(antisymErr < 1e-10, "2D rigid thin screen antisymmetry error: \(antisymErr)")
        #expect(Self.relativeL2Error(scatFront, scatFrontLU) < 1e-7, "2D rigid thin screen GMRES vs LU")

        // Shadow behind rigid baffle should be noticeably attenuated relative to unit incident wave
        let pShadow = try rigidGM.evaluate(receivers: [SIMD2(0.5, 0.0)], planeWaveDirection: SIMD2(1, 0))[0]
        #expect(pShadow.magnitude < 0.75, "2D rigid baffle should cast an acoustic shadow: |p| = \(pShadow.magnitude)")

        // Acoustic reciprocity across the thin rigid screen: p(x2; x1) == p(x1; x2)
        let s1 = SIMD2<Float64>(-1.3, 0.35)
        let s2 = SIMD2<Float64>( 1.6, -0.45)
        let fieldR = try rigidGM.evaluate(receivers: [s1, s2], sources: [s1, s2])
        let recipR = (fieldR[1] - fieldR[2]).magnitude / max(fieldR[2].magnitude, 1e-12)
        #expect(recipR < 1e-4, "2D rigid thin screen reciprocity error: \(recipR)")

        // 2) Open Soft Thin Screen (Single-Layer: V σ = -p_inc)
        let softOpts = BEM.IndirectOptions(formulation: .singleLayer)
        let softGM = try BEM.Indirect2D(wavenumber: k, boundaries: baffle, condition: .soft, options: softOpts,
                                        solver: .cpu(rtol: 1e-9))
        let softLU = try BEM.Indirect2D(wavenumber: k, boundaries: baffle, condition: .soft, options: softOpts,
                                        solver: .lu)

        let solSoftGM = try softGM.solve(planeWaveDirection: SIMD2(1, 0))
        let solSoftLU = try softLU.solve(planeWaveDirection: SIMD2(1, 0))
        let softFront = softGM.evaluateScattered(receivers: front, solution: solSoftGM)
        let softBack  = softGM.evaluateScattered(receivers: back,  solution: solSoftGM)
        let softFrontLU = softLU.evaluateScattered(receivers: front, solution: solSoftLU)

        // Single-layer potential of a flat screen is strictly symmetric across the screen plane: p_s(+x,y) = +p_s(-x,y)
        let symErr = Self.relativeL2Error(softBack, softFront)
        #expect(symErr < 1e-10, "2D soft thin screen symmetry error: \(symErr)")
        #expect(Self.relativeL2Error(softFront, softFrontLU) < 1e-7, "2D soft thin screen GMRES vs LU")

        let fieldS = try softGM.evaluate(receivers: [s1, s2], sources: [s1, s2])
        let recipS = (fieldS[1] - fieldS[2]).magnitude / max(fieldS[2].magnitude, 1e-12)
        #expect(recipS < 1e-4, "2D soft thin screen reciprocity error: \(recipS)")
    }

    // MARK: - 3D Closed Scatterers, Direct Parity & Irregular Frequency

    @Test
    func sphere3DIndirectMieIrregularAndDirectParity() throws {
        let mesh = Geometry3D.Mesh.sphere(radius: 1.0, subdivisions: 2, equalArea: true) // 320 tris
        let receivers = [
            SIMD3<Float64>(0, 0,  2.5),
            SIMD3<Float64>(0, 0, -2.5),
            SIMD3<Float64>(2.5, 0, 0),
            SIMD3<Float64>(1.5, 1.5, 1.5),
        ]
        let opts = BEM.IndirectOptions(formulation: .combined, normalOrientation: .intoDomain)

        // 1) Rigid sphere at k = 1.8 (GMRES vs LU vs Mie)
        let k = 1.8
        let expRigid = receivers.map { Self.mieSphere3D(k: k, radius: 1.0, receiver: $0, rigid: true) }
        let indRigidGM = try BEM.Indirect3D(wavenumber: k, mesh: mesh, condition: .rigid, options: opts,
                                            solver: .cpu(rtol: 1e-8))
        let indRigidLU = try BEM.Indirect(wavenumber: k, mesh: mesh, condition: .rigid, options: opts,
                                          solver: .lu)
        let pGM = try indRigidGM.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        let pLU = try indRigidLU.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        #expect(Self.relativeL2Error(pGM, expRigid) < 2.5e-2, "3D Indirect rigid sphere Mie error")
        #expect(Self.relativeL2Error(pGM, pLU) < 1e-6, "3D Indirect rigid sphere GMRES vs LU")

        // 2) Soft sphere at k = 1.8
        let expSoft = receivers.map { Self.mieSphere3D(k: k, radius: 1.0, receiver: $0, rigid: false) }
        let indSoft = try BEM.Indirect3D(wavenumber: k, mesh: mesh, condition: .soft, options: opts,
                                         solver: .cpu(rtol: 1e-8))
        let pSoft = try indSoft.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        #expect(Self.relativeL2Error(pSoft, expSoft) < 2.5e-2, "3D Indirect soft sphere Mie error")

        // 3) Absorbing / Impedance sphere: Direct BEM vs Indirect BEM cross-check
        let impBC = BEM.BoundaryCondition.impedance(wavenumber: k, admittance: Complex128(real: 0.4, imag: 0.2))
        let directImp = try BEM.Direct3D(wavenumber: k, mesh: mesh, condition: impBC,
                                         options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
                                         solver: .cpu(rtol: 1e-8))
        let indirectImp = try BEM.Indirect3D(wavenumber: k, mesh: mesh, condition: impBC,
                                             options: opts,
                                             solver: .cpu(rtol: 1e-8))
        let pDir = try directImp.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        let pInd = try indirectImp.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        let diffImp = Self.relativeL2Error(pDir, pInd)
        #expect(diffImp < 2.5e-2, "3D Impedance sphere Direct vs Indirect mismatch: \(diffImp)")

        // 4) Irregular frequency k = π (first interior Dirichlet eigenvalue of unit sphere)
        let kPi = Float64.pi
        let expPi = receivers.map { Self.mieSphere3D(k: kPi, radius: 1.0, receiver: $0, rigid: true) }
        let indPi = try BEM.Indirect3D(wavenumber: kPi, mesh: mesh, condition: .rigid, options: opts,
                                       solver: .cpu(rtol: 1e-7))
        let pPi = try indPi.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        #expect(Self.relativeL2Error(pPi, expPi) < 4.0e-2, "3D Indirect combined at irregular frequency k=pi")
    }

    // MARK: - 3D Zero-Thickness Open Thin Screens

    @Test
    func openThinScreen3DRigidAndSoft() throws {
        // Zero-thickness square baffle [-1, 1] x [-1, 1] in z = 0 plane (200 triangles)
        let k = 2.5
        let plate = Geometry3D.Mesh.quad(origin: SIMD3(-1, -1, 0),
                                         u: SIMD3(2, 0, 0),
                                         v: SIMD3(0, 2, 0),
                                         nu: 10, nv: 10)
        let front = [SIMD3<Float64>(0.0, 0.0, -1.2), SIMD3<Float64>(0.4, -0.3, -1.5)]
        let back  = [SIMD3<Float64>(0.0, 0.0,  1.2), SIMD3<Float64>(0.4, -0.3,  1.5)]

        // 1) Open Rigid Thin Screen (Double-Layer)
        let rigidOpts = BEM.IndirectOptions(formulation: .doubleLayer)
        let rigidGM = try BEM.Indirect3D(wavenumber: k, mesh: plate, condition: .rigid, options: rigidOpts,
                                         solver: .cpu(rtol: 1e-8))
        let rigidLU = try BEM.Indirect(wavenumber: k, mesh: plate, condition: .rigid, options: rigidOpts,
                                       solver: .lu)

        let solRGM = try rigidGM.solve(planeWaveDirection: SIMD3(0, 0, 1))
        let solRLU = try rigidLU.solve(planeWaveDirection: SIMD3(0, 0, 1))
        let scatFront = rigidGM.evaluateScattered(receivers: front, solution: solRGM)
        let scatBack  = rigidGM.evaluateScattered(receivers: back,  solution: solRGM)
        let scatFrontLU = rigidLU.evaluateScattered(receivers: front, solution: solRLU)

        let antisymErr = Self.relativeL2Error(scatBack, scatFront.map { -$0 })
        #expect(antisymErr < 1e-10, "3D rigid thin plate antisymmetry error: \(antisymErr)")
        #expect(Self.relativeL2Error(scatFront, scatFrontLU) < 1e-6, "3D rigid thin plate GMRES vs LU")

        // Close behind the rigid plate (within geometric shadow, before the far Poisson/Arago diffraction spot)
        // pressure is attenuated, while immediately in front of the rigid plate reflection boosts pressure > 1.
        // Cross-verify zero-thickness Indirect Double-Layer plate against a thin closed 3D rigid box (thickness 0.04)
        // solved independently with Direct Burton-Miller BEM (captures exact Poisson/Arago axis diffraction!)
        let thinBox = Geometry3D.Mesh.box(min: SIMD3(-1, -1, -0.02), max: SIMD3(1, 1, 0.02), maxEdgeLength: 0.35)
        let boxDirect = try BEM.Direct3D(wavenumber: k, mesh: thinBox, condition: .rigid,
                                         options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
                                         solver: .cpu(rtol: 1e-7))
        let probes = [SIMD3<Float64>(0, 0, -0.4), SIMD3<Float64>(0, 0, 0.4),
                      SIMD3<Float64>(0.5, -0.3, -1.0), SIMD3<Float64>(0.5, -0.3, 1.0)]
        let pPlate = try rigidGM.evaluate(receivers: probes, planeWaveDirection: SIMD3(0, 0, 1))
        let pBox   = try boxDirect.evaluate(receivers: probes, planeWaveDirection: SIMD3(0, 0, 1))
        let thinLimitDiff = Self.relativeL2Error(pPlate, pBox)
        #expect(thinLimitDiff < 0.08, "3D zero-thickness Indirect plate vs Direct thin box mismatch: \(thinLimitDiff)")

        // Reciprocity across 3D thin rigid plate (P0 collocation O(h^2) on h = 0.2 mesh)
        let s1 = SIMD3<Float64>( 0.3, -0.2, -1.4)
        let s2 = SIMD3<Float64>(-0.4,  0.5,  1.6)
        let fieldR = try rigidGM.evaluate(receivers: [s1, s2], sources: [s1, s2])
        let recipR = (fieldR[1] - fieldR[2]).magnitude / max(fieldR[2].magnitude, 1e-12)
        #expect(recipR < 2e-3, "3D rigid thin plate reciprocity error: \(recipR)")

        // 2) Open Soft Thin Screen (Single-Layer)
        let softOpts = BEM.IndirectOptions(formulation: .singleLayer)
        let softGM = try BEM.Indirect3D(wavenumber: k, mesh: plate, condition: .soft, options: softOpts,
                                        solver: .cpu(rtol: 1e-8))
        let solSGM = try softGM.solve(planeWaveDirection: SIMD3(0, 0, 1))
        let softFront = softGM.evaluateScattered(receivers: front, solution: solSGM)
        let softBack  = softGM.evaluateScattered(receivers: back,  solution: solSGM)
        let symErr = Self.relativeL2Error(softBack, softFront)
        #expect(symErr < 1e-10, "3D soft thin plate symmetry error: \(symErr)")

        let fieldS = try softGM.evaluate(receivers: [s1, s2], sources: [s1, s2])
        let recipS = (fieldS[1] - fieldS[2]).magnitude / max(fieldS[2].magnitude, 1e-12)
        #expect(recipS < 2e-3, "3D soft thin plate reciprocity error: \(recipS)")
    }

    // MARK: - 3D Indirect BEM Metal / Hybrid Parity & Speedup

    @Test
    func indirect3DMetalAndHybridParityAndSpeedup() throws {
        let k = 2.0
        let mesh = Geometry3D.Mesh.sphere(radius: 1.0, subdivisions: 3, equalArea: true) // 1280 triangles
        let receivers = [
            SIMD3<Float64>(0, 0,  2.5),
            SIMD3<Float64>(0, 0, -2.5),
            SIMD3<Float64>(2.5, 0, 0),
            SIMD3<Float64>(1.5, 1.5, 1.5),
        ]
        let expected = receivers.map { Self.mieSphere3D(k: k, radius: 1.0, receiver: $0, rigid: true) }
        let opts = BEM.IndirectOptions(formulation: .combined,
                                       normalOrientation: .intoDomain,
                                       quadrature: .adaptive(tolerance: 1e-4, maxDepth: 4))

        let t0 = CFAbsoluteTimeGetCurrent()
        let bemCPU = try BEM.Indirect(wavenumber: k, mesh: mesh, condition: .rigid, options: opts,
                                      solver: .gmres(tolerance: 0, rtol: 1e-6))
        let pCPU = try bemCPU.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        let dtCPU = CFAbsoluteTimeGetCurrent() - t0

        let t1 = CFAbsoluteTimeGetCurrent()
        let bemHybrid = try BEM.Indirect(wavenumber: k, mesh: mesh, condition: .rigid, options: opts,
                                         solver: .gmres(tolerance: 1e-4, rtol: 1e-6))
        let pHybrid = try bemHybrid.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        let dtHybrid = CFAbsoluteTimeGetCurrent() - t1

        let t2 = CFAbsoluteTimeGetCurrent()
        let bemMetal = try BEM.Indirect(wavenumber: k, mesh: mesh, condition: .rigid, options: opts,
                                        solver: .gmres(tolerance: .infinity, rtol: 1e-6))
        let pMetal = try bemMetal.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        let dtMetal = CFAbsoluteTimeGetCurrent() - t2

        let errCPU    = Self.relativeL2Error(pCPU, expected)
        let errHybrid = Self.relativeL2Error(pHybrid, expected)
        let errMetal  = Self.relativeL2Error(pMetal, expected)
        let diffHybridVsCPU = Self.relativeL2Error(pHybrid, pCPU)

        let ones = Array<Complex128>(repeating: 1, count: mesh.triangleCount)
        let mvDiff = Self.relativeL2Error(bemHybrid.multiply(ones), bemCPU.multiply(ones))

        print(String(format: "Indirect 3D N=%d (tile=%d): GMRES(0)=%.3fs (Mie=%.4f) | GMRES(1e-4)=%.3fs (Mie=%.4f, vsCPU=%.2e, mvDiff=%.2e) | GMRES(inf)=%.3fs (Mie=%.4f)",
                     mesh.triangleCount,
                     bemHybrid.linearOperator.metalEngine?.activeTileSize ?? 0,
                     dtCPU, errCPU, dtHybrid, errHybrid, diffHybridVsCPU, mvDiff, dtMetal, errMetal))

        #expect(errCPU < 1.5e-2)
        #expect(errHybrid < 1.5e-2)
        #expect(diffHybridVsCPU < 2.0e-3, "Indirect Hybrid vs CPU field mismatch: \(diffHybridVsCPU)")
        #expect(mvDiff < 2.0e-3, "Indirect Hybrid vs CPU matvec mismatch: \(mvDiff)")
        #expect(errMetal < 5.0e-2, "Indirect Standalone Metal Mie error: \(errMetal)")
    }
}

//
//  BEMDirectTests.swift
//  MUTE — Analytical Verification Suite for Matrix-Free BEM.Direct<Geometry2D / Geometry3D>
//
import Foundation
import Numerics
import Testing
import simd
@testable import PSP

@Suite
struct BEMDirectTestCases {

    // MARK: - Analytical Reference Helpers

    private static func scale(_ z: Complex128, _ s: Float64) -> Complex128 {
        Complex128(real: z.real * s, imag: z.imag * s)
    }

    /// 2D cylinder mesh of radius `a` centered at origin.
    /// Segments ordered CCW so raw normal (dy, -dx) points OUTWARD from cylinder (i.e. `.intoDomain` for exterior Ω).
    private static func cylinderMesh2D(radius a: Float64, segments n: Int) -> Array<BEM.Segment2D> {
        (0..<n).map { i in
            let th0 = 2.0 * .pi * Float64(i) / Float64(n)
            let th1 = 2.0 * .pi * Float64(i + 1) / Float64(n)
            return BEM.Segment2D(p0: SIMD2(a * cos(th0), a * sin(th0)),
                                 p1: SIMD2(a * cos(th1), a * sin(th1)))
        }
    }

    /// 2D Mie scattering of plane wave exp(i k x) by a cylinder of radius `a`.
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
                // J'_m(z) = (m/z) J_m(z) - J_{m+1}(z), same for Y'_m(z)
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

    /// Geodesic icosphere mesh of radius `a` with outward-pointing normals (`.intoDomain` for exterior Ω).
    private static func icosphereMesh3D(radius a: Float64, subdivisions: Int) -> Array<BEM.Triangle3D> {
        let phi = (1.0 + sqrt(5.0)) * 0.5
        var verts: Array<SIMD3<Float64>> = [
            SIMD3(-1,  phi, 0), SIMD3( 1,  phi, 0), SIMD3(-1, -phi, 0), SIMD3( 1, -phi, 0),
            SIMD3( 0, -1,  phi), SIMD3( 0,  1,  phi), SIMD3( 0, -1, -phi), SIMD3( 0,  1, -phi),
            SIMD3( phi, 0, -1), SIMD3( phi, 0,  1), SIMD3(-phi, 0, -1), SIMD3(-phi, 0,  1),
        ].map { normalize($0) }

        var faces: Array<(Int, Int, Int)> = [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
            (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
            (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
            (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
        ]

        for _ in 0..<subdivisions {
            var midpointCache: Dictionary<UInt64, Int> = [:]
            func midpoint(_ i: Int, _ j: Int) -> Int {
                let lo = UInt64(min(i, j))
                let hi = UInt64(max(i, j))
                let key = (lo << 32) | hi
                if let cached = midpointCache[key] { return cached }
                let idx = verts.count
                verts.append(normalize(verts[i] + verts[j]))
                midpointCache[key] = idx
                return idx
            }

            var nextFaces: Array<(Int, Int, Int)> = []
            nextFaces.reserveCapacity(faces.count * 4)
            for (i0, i1, i2) in faces {
                let m01 = midpoint(i0, i1)
                let m12 = midpoint(i1, i2)
                let m20 = midpoint(i2, i0)
                nextFaces.append((i0, m01, m20))
                nextFaces.append((i1, m12, m01))
                nextFaces.append((i2, m20, m12))
                nextFaces.append((m01, m12, m20))
            }
            faces = nextFaces
        }

        // Scale to equal-surface-area radius so piecewise-flat icosphere matches sphere area 4*pi*a^2
        let rawTris = faces.map { (i0, i1, i2) in
            BEM.Triangle3D(v0: verts[i0] * a, v1: verts[i1] * a, v2: verts[i2] * a)
        }
        let meshArea = rawTris.reduce(0.0) { acc, t in
            acc + 0.5 * length(cross(t.v1 - t.v0, t.v2 - t.v0))
        }
        let scale = sqrt((4.0 * .pi * a * a) / meshArea)
        return rawTris.map { t in
            BEM.Triangle3D(v0: t.v0 * scale, v1: t.v1 * scale, v2: t.v2 * scale)
        }
    }

    /// Spherical Bessel functions j_n(z), y_n(z) for n = 0...maxN via upward/Miller recurrence.
    private static func sphericalBessel(maxN: Int, z: Float64) -> (j: Array<Float64>, y: Array<Float64>) {
        // y_n is stable upward
        var y = Array<Float64>(repeating: 0, count: maxN + 2)
        y[0] = -cos(z) / z
        y[1] = -cos(z) / (z * z) - sin(z) / z
        for n in 1...maxN {
            y[n + 1] = Float64(2 * n + 1) / z * y[n] - y[n - 1]
        }

        // j_n via downward Miller recurrence (stable for all n and z)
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

    /// 3D Mie scattering of plane wave exp(i k z) by a sphere of radius `a`.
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
                // j'_n(z) = (n/z) j_n(z) - j_{n+1}(z), same for y'_n(z)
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

    // MARK: - 2D Verification Tests

    @Test
    func rigidCylinder2DMieScattering() throws {
        let k = 2.0
        let radius = 1.0
        let mesh = Self.cylinderMesh2D(radius: radius, segments: 96)
        let receivers = (0..<8).map { i -> SIMD2<Float64> in
            let th = Float64(i) * .pi / 4.0
            return SIMD2(2.5 * cos(th), 2.5 * sin(th))
        }
        let expected = receivers.map { Self.mieCylinder2D(k: k, radius: radius, receiver: $0, rigid: true) }

        for formulation in [BEM.Formulation.standard, BEM.Formulation.burtonMiller] {
            let options = BEM.DirectOptions(formulation: formulation,
                                            normalOrientation: .intoDomain)
            let bem = try BEM.Direct2D(wavenumber: k,
                                       boundaries: mesh,
                                       condition: .rigid,
                                       options: options,
                                       solver: .cpu(rtol: 1e-8))
            let actual = try bem.evaluate(receivers: receivers,
                                          planeWaveDirection: SIMD2(1, 0))
            let err = Self.relativeL2Error(actual, expected)
            #expect(err < 1.5e-2, "2D rigid cylinder Mie error (\(formulation)): \(err)")
        }
    }

    @Test
    func softCylinder2DMieScattering() throws {
        let k = 2.0
        let radius = 1.0
        let mesh = Self.cylinderMesh2D(radius: radius, segments: 96)
        let receivers = (0..<8).map { i -> SIMD2<Float64> in
            let th = Float64(i) * .pi / 4.0
            return SIMD2(2.5 * cos(th), 2.5 * sin(th))
        }
        let expected = receivers.map { Self.mieCylinder2D(k: k, radius: radius, receiver: $0, rigid: false) }

        for formulation in [BEM.Formulation.standard, BEM.Formulation.burtonMiller] {
            let options = BEM.DirectOptions(formulation: formulation,
                                            normalOrientation: .intoDomain)
            let bem = try BEM.Direct2D(wavenumber: k,
                                       boundaries: mesh,
                                       condition: .soft,
                                       options: options,
                                       solver: .cpu(rtol: 1e-8))
            let actual = try bem.evaluate(receivers: receivers,
                                          planeWaveDirection: SIMD2(1, 0))
            let err = Self.relativeL2Error(actual, expected)
            #expect(err < 1.5e-2, "2D soft cylinder Mie error (\(formulation)): \(err)")
        }
    }

    @Test
    func cylinder2DBurtonMillerAtIrregularFrequency() throws {
        // First interior Dirichlet eigenvalue of the unit disk: j_{0,1} = 2.4048255576957727
        let k = 2.4048255576957727
        let radius = 1.0
        let mesh = Self.cylinderMesh2D(radius: radius, segments: 120)
        let receivers = (0..<8).map { i -> SIMD2<Float64> in
            let th = Float64(i) * .pi / 4.0
            return SIMD2(2.5 * cos(th), 2.5 * sin(th))
        }
        let expected = receivers.map { Self.mieCylinder2D(k: k, radius: radius, receiver: $0, rigid: true) }

        let options = BEM.DirectOptions(formulation: .burtonMiller,
                                        normalOrientation: .intoDomain)
        let bem = try BEM.Direct2D(wavenumber: k,
                                   boundaries: mesh,
                                   condition: .rigid,
                                   options: options,
                                   solver: .cpu(rtol: 1e-8))
        let actual = try bem.evaluate(receivers: receivers,
                                      planeWaveDirection: SIMD2(1, 0))
        let err = Self.relativeL2Error(actual, expected)
        #expect(err < 1.5e-2, "2D Burton-Miller at irregular frequency j_{0,1} error: \(err)")
    }

    @Test
    func mixedBoundaryConditions2DRadiation() throws {
        // Exact exterior monopole solution p(r) = (i/4) H_0^(1)(kr) outside radius a.
        // With n pointing into cylinder (outward from exterior Ω), q = dp/dn = -dp/dr = (ik/4) H_1^(1)(ka).
        let k = 2.2
        let a = 1.0
        let mesh = Self.cylinderMesh2D(radius: a, segments: 120)
        let pOnBoundary = Complex128(real: -0.25 * y0(k * a), imag: 0.25 * j0(k * a))
        let qOnBoundary = Complex128(real: -0.25 * k * y1(k * a), imag: 0.25 * k * j1(k * a))

        let boundaries = mesh.map { seg -> (BEM.Segment2D, BEM.BoundaryCondition) in
            let midY = 0.5 * (seg.p0.y + seg.p1.y)
            return midY >= 0
                ? (seg, .dirichlet(pOnBoundary))
                : (seg, .neumann(qOnBoundary))
        }

        let options = BEM.DirectOptions(formulation: .burtonMiller,
                                        normalOrientation: .intoDomain)
        let bem = try BEM.Direct2D(wavenumber: k,
                                   boundaries: boundaries,
                                   options: options,
                                   solver: .cpu(rtol: 1e-8))
        let solution = try bem.solveRadiation()
        let receivers = (0..<8).map { i -> SIMD2<Float64> in
            let th = Float64(i) * .pi / 4.0 + 0.1
            return SIMD2(2.2 * cos(th), 2.2 * sin(th))
        }
        let actual = bem.evaluateScattered(receivers: receivers, solution: solution)
        let expected = receivers.map { rVec -> Complex128 in
            let r = length(rVec)
            return Complex128(real: -0.25 * y0(k * r), imag: 0.25 * j0(k * r))
        }
        let err = Self.relativeL2Error(actual, expected)
        #expect(err < 1.5e-2, "2D mixed Dirichlet+Neumann radiation error: \(err)")
    }

    // MARK: - 3D Verification Tests

    @Test
    func rigidSphere3DMieScattering() throws {
        let k = 1.8
        let radius = 1.0
        let mesh = Self.icosphereMesh3D(radius: radius, subdivisions: 2) // 320 triangles
        let receivers = [
            SIMD3<Float64>(0, 0,  2.5),
            SIMD3<Float64>(0, 0, -2.5),
            SIMD3<Float64>(2.5, 0, 0),
            SIMD3<Float64>(1.5, 1.5, 1.5),
            SIMD3<Float64>(-1.5, 1.0, -1.5),
        ]
        let expected = receivers.map { Self.mieSphere3D(k: k, radius: radius, receiver: $0, rigid: true) }

        let options = BEM.DirectOptions(formulation: .burtonMiller,
                                        normalOrientation: .intoDomain)
        let bem = try BEM.Direct3D(wavenumber: k,
                                   boundaries: mesh,
                                   condition: .rigid,
                                   options: options,
                                   solver: .cpu(rtol: 1e-7))
        let actual = try bem.evaluate(receivers: receivers,
                                      planeWaveDirection: SIMD3(0, 0, 1))
        let err = Self.relativeL2Error(actual, expected)
        #expect(err < 2.5e-2, "3D rigid sphere Mie error: \(err)")
    }

    @Test
    func softSphere3DMieScattering() throws {
        let k = 1.8
        let radius = 1.0
        let mesh = Self.icosphereMesh3D(radius: radius, subdivisions: 2) // 320 triangles
        let receivers = [
            SIMD3<Float64>(0, 0,  2.5),
            SIMD3<Float64>(0, 0, -2.5),
            SIMD3<Float64>(2.5, 0, 0),
            SIMD3<Float64>(1.5, 1.5, 1.5),
            SIMD3<Float64>(-1.5, 1.0, -1.5),
        ]
        let expected = receivers.map { Self.mieSphere3D(k: k, radius: radius, receiver: $0, rigid: false) }

        let options = BEM.DirectOptions(formulation: .burtonMiller,
                                        normalOrientation: .intoDomain)
        let bem = try BEM.Direct3D(wavenumber: k,
                                   boundaries: mesh,
                                   condition: .soft,
                                   options: options,
                                   solver: .cpu(rtol: 1e-7))
        let actual = try bem.evaluate(receivers: receivers,
                                      planeWaveDirection: SIMD3(0, 0, 1))
        let err = Self.relativeL2Error(actual, expected)
        #expect(err < 2.5e-2, "3D soft sphere Mie error: \(err)")
    }

    @Test
    func sphere3DBurtonMillerAtIrregularFrequency() throws {
        // First interior Dirichlet eigenvalue of the unit sphere: k*a = pi
        let k = Float64.pi
        let radius = 1.0
        let mesh = Self.icosphereMesh3D(radius: radius, subdivisions: 2) // 320 triangles
        let receivers = [
            SIMD3<Float64>(0, 0,  2.5),
            SIMD3<Float64>(0, 0, -2.5),
            SIMD3<Float64>(2.5, 0, 0),
            SIMD3<Float64>(1.5, 1.5, 1.5),
        ]
        let expected = receivers.map { Self.mieSphere3D(k: k, radius: radius, receiver: $0, rigid: true) }

        let options = BEM.DirectOptions(formulation: .burtonMiller,
                                        normalOrientation: .intoDomain)
        let bem = try BEM.Direct3D(wavenumber: k,
                                   boundaries: mesh,
                                   condition: .rigid,
                                   options: options,
                                   solver: .cpu(rtol: 1e-7))
        let actual = try bem.evaluate(receivers: receivers,
                                      planeWaveDirection: SIMD3(0, 0, 1))
        let err = Self.relativeL2Error(actual, expected)
        #expect(err < 4.0e-2, "3D Burton-Miller at irregular frequency pi error: \(err)")
    }

    @Test
    func mixedBoundaryConditions3DRadiationAndReciprocity() throws {
        let k = 1.6
        let a = 1.0
        let mesh = Self.icosphereMesh3D(radius: a, subdivisions: 2)

        let boundaries = mesh.map { tri -> (BEM.Triangle3D, BEM.BoundaryCondition) in
            let c = (tri.v0 + tri.v1 + tri.v2) / 3.0
            let r = length(c)
            let wave = Complex128(real: cos(k * r), imag: sin(k * r))
            let pC = Self.scale(wave, 1.0 / (4.0 * .pi * r))
            // Outward normal of sphere is nOut; interior-pointing domain-outward normal is -nOut.
            // dp/dn_domain_outward = (dp/dr) * (r_hat . (-nOut)) = -(dp/dr) * (r_hat . nOut)
            let nOut = normalize(cross(tri.v1 - tri.v0, tri.v2 - tri.v0))
            let cosAngle = dot(c / r, nOut)
            let qC = Self.scale(wave * Complex128(real: 1.0, imag: -k * r), cosAngle / (4.0 * .pi * r * r))
            return c.z >= 0
                ? (tri, .dirichlet(pC))
                : (tri, .neumann(qC))
        }

        let options = BEM.DirectOptions(formulation: .burtonMiller,
                                        normalOrientation: .intoDomain)
        let bem = try BEM.Direct3D(wavenumber: k,
                                   boundaries: boundaries,
                                   options: options,
                                   solver: .cpu(rtol: 1e-7))
        let solution = try bem.solveRadiation()
        let receivers = [
            SIMD3<Float64>(0, 0,  2.4),
            SIMD3<Float64>(0, 0, -2.4),
            SIMD3<Float64>(2.4, 0, 0),
            SIMD3<Float64>(1.5, -1.5, 1.2),
        ]
        let actual = bem.evaluateScattered(receivers: receivers, solution: solution)
        let expected = receivers.map { x -> Complex128 in
            let r = length(x)
            return Self.scale(Complex128(real: cos(k * r), imag: sin(k * r)), 1.0 / (4.0 * .pi * r))
        }
        let radErr = Self.relativeL2Error(actual, expected)
        #expect(radErr < 5.0e-2, "3D mixed Dirichlet+Neumann radiation error (Burton-Miller, coarse sub=2): \(radErr)")

        // Same mixed-BC test with standard BIE (O(h^2) on curved sphere)
        let stdOptions = BEM.DirectOptions(formulation: .standard,
                                           normalOrientation: .intoDomain)
        let stdBem = try BEM.Direct3D(wavenumber: k,
                                      boundaries: boundaries,
                                      options: stdOptions,
                                      solver: .cpu(rtol: 1e-7))
        let stdSol = try stdBem.solveRadiation()
        let stdActual = stdBem.evaluateScattered(receivers: receivers, solution: stdSol)
        let stdErr = Self.relativeL2Error(stdActual, expected)
        #expect(stdErr < 1.5e-2, "3D mixed Dirichlet+Neumann radiation error (standard, sub=2): \(stdErr)")

        // Multi-RHS point source reciprocity on rigid sphere: p(x2; x1) == p(x1; x2)
        let rigidBem = try BEM.Direct3D(wavenumber: k,
                                        boundaries: mesh,
                                        condition: .rigid,
                                        options: options,
                                        solver: .cpu(rtol: 1e-7))
        let p1 = SIMD3<Float64>(2.2, 0.3, -0.5)
        let p2 = SIMD3<Float64>(-1.8, 1.4, 1.1)
        let field = try rigidBem.evaluate(receivers: [p1, p2], sources: [p1, p2])
        // Column-major 2x2: field[row + col * 2] = p(receiver[row]; source[col])
        let p21 = field[1 + 0 * 2]
        let p12 = field[0 + 1 * 2]
        let recipErr = (p21 - p12).magnitude / max(p12.magnitude, 1e-12)
        #expect(recipErr < 1e-2, "3D acoustic reciprocity error: \(recipErr)")
    }

    @Test
    func flatBox3DMixedBCBurtonMillerAndLaplaceIdentities() throws {
        // 1) Verify Laplace identities K_0 * 1 = +0.5 and H_0 * 1 = 0 on closed polyhedron
        let mesh = Self.icosphereMesh3D(radius: 1.0, subdivisions: 2)
        let ones = Array<Complex128>(repeating: 1, count: mesh.count)
        let stdBem = try BEM.Direct3D(
            wavenumber: 1e-5,
            boundaries: mesh,
            condition: .rigid,
            options: .init(formulation: .standard, normalOrientation: .intoDomain)
        )
        let stdOut = stdBem.multiply(ones)
        let kErr = stdOut.map { ($0 - 1).magnitude }.max() ?? 0
        #expect(kErr < 1e-3, "3D Laplace identity (0.5 + K_0)*1 = 1 error: \(kErr)")

        let hBem = try BEM.Direct3D(
            wavenumber: 1e-5,
            boundaries: mesh,
            condition: .rigid,
            options: .init(formulation: .combined(beta: Complex128(real: 1, imag: 0)), normalOrientation: .intoDomain)
        )
        let hOut = hBem.multiply(ones)
        let hErr = zip(hOut, stdOut).map { ($0 - $1).magnitude }.max() ?? 0
        #expect(hErr < 1e-2, "3D Laplace identity H_0*1 = 0 error: \(hErr)")

        // 2) Verify flat-walled cube [-1, 1]^3 with mixed Dirichlet+Neumann BCs under Burton-Miller
        let nDiv = 6
        var cubeTris: Array<BEM.Triangle3D> = []
        let faceSpecs: [(origin: SIMD3<Float64>, u: SIMD3<Float64>, v: SIMD3<Float64>)] = [
            (SIMD3(-1, -1,  1), SIMD3( 2, 0, 0), SIMD3(0, 2, 0)), // +Z
            (SIMD3( 1, -1, -1), SIMD3(-2, 0, 0), SIMD3(0, 2, 0)), // -Z
            (SIMD3( 1, -1,  1), SIMD3( 0, 0,-2), SIMD3(0, 2, 0)), // +X
            (SIMD3(-1, -1, -1), SIMD3( 0, 0, 2), SIMD3(0, 2, 0)), // -X
            (SIMD3(-1,  1,  1), SIMD3( 2, 0, 0), SIMD3(0, 0,-2)), // +Y
            (SIMD3(-1, -1, -1), SIMD3( 2, 0, 0), SIMD3(0, 0, 2)), // -Y
        ]
        for spec in faceSpecs {
            for iy in 0..<nDiv {
                for ix in 0..<nDiv {
                    let u0 = Float64(ix) / Float64(nDiv)
                    let u1 = Float64(ix + 1) / Float64(nDiv)
                    let v0 = Float64(iy) / Float64(nDiv)
                    let v1 = Float64(iy + 1) / Float64(nDiv)
                    let p00 = spec.origin + spec.u * u0 + spec.v * v0
                    let p10 = spec.origin + spec.u * u1 + spec.v * v0
                    let p11 = spec.origin + spec.u * u1 + spec.v * v1
                    let p01 = spec.origin + spec.u * u0 + spec.v * v1
                    cubeTris.append(BEM.Triangle3D(v0: p00, v1: p10, v2: p11))
                    cubeTris.append(BEM.Triangle3D(v0: p00, v1: p11, v2: p01))
                }
            }
        }

        let k = 1.7
        let boundaries = cubeTris.map { tri -> (BEM.Triangle3D, BEM.BoundaryCondition) in
            let c = (tri.v0 + tri.v1 + tri.v2) / 3.0
            let r = length(c)
            let wave = Complex128(real: cos(k * r), imag: sin(k * r))
            let pC = Self.scale(wave, 1.0 / (4.0 * .pi * r))
            let nOut = normalize(cross(tri.v1 - tri.v0, tri.v2 - tri.v0))
            let cosA = dot(c / r, nOut)
            let qC = Self.scale(wave * Complex128(real: 1.0, imag: -k * r), cosA / (4.0 * .pi * r * r))
            return c.z >= 0 ? (tri, .dirichlet(pC)) : (tri, .neumann(qC))
        }

        let cubeBem = try BEM.Direct3D(
            wavenumber: k,
            boundaries: boundaries,
            options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
            solver: .cpu(rtol: 1e-7)
        )
        let sol = try cubeBem.solveRadiation()
        let receivers = [
            SIMD3<Float64>(0, 0,  3.0),
            SIMD3<Float64>(0, 0, -3.0),
            SIMD3<Float64>(3.0, 0, 0),
            SIMD3<Float64>(2.0, -2.0, 1.5),
        ]
        let actual = cubeBem.evaluateScattered(receivers: receivers, solution: sol)
        let expected = receivers.map { x -> Complex128 in
            let r = length(x)
            return Self.scale(Complex128(real: cos(k * r), imag: sin(k * r)), 1.0 / (4.0 * .pi * r))
        }
        let boxErr = Self.relativeL2Error(actual, expected)
        #expect(boxErr < 3.0e-2, "3D flat-walled cube mixed-BC Burton-Miller error: \(boxErr)")
    }

    @Test
    func solverStrategyLUvsGMRESParity() throws {
        // 1) 2D rigid cylinder: BEM.LU vs BEM.GMRES(tolerance: 0)
        let k2 = 2.0
        let mesh2 = Self.cylinderMesh2D(radius: 1.0, segments: 96)
        let rec2 = [SIMD2<Float64>(2.5, 0), SIMD2<Float64>(-2.5, 0), SIMD2<Float64>(0, 2.5)]
        let opts2 = BEM.DirectOptions(formulation: .burtonMiller, normalOrientation: .intoDomain)

        let lu2 = try BEM.Direct<Geometry2D, BEM.LU>(wavenumber: k2, boundaries: mesh2, condition: .rigid, options: opts2, solver: .lu)
        let gm2 = try BEM.Direct<Geometry2D, BEM.GMRES>(wavenumber: k2, boundaries: mesh2, condition: .rigid, options: opts2, solver: .gmres(tolerance: 0, rtol: 1e-10))
        let pLU2 = try lu2.evaluate(receivers: rec2, planeWaveDirection: SIMD2(1, 0))
        let pGM2 = try gm2.evaluate(receivers: rec2, planeWaveDirection: SIMD2(1, 0))
        let diff2 = Self.relativeL2Error(pLU2, pGM2)
        #expect(diff2 < 1e-8, "2D Direct BEM.LU vs BEM.GMRES(0) mismatch: \(diff2)")

        // 2) 3D rigid sphere (N=320): BEM.LU vs BEM.GMRES(tolerance: 0) vs BEM.GMRES(tolerance: 1e-4)
        let k3 = 1.8
        let mesh3 = Geometry3D.Mesh.sphere(radius: 1.0, subdivisions: 2, equalArea: true)
        let rec3 = [SIMD3<Float64>(0, 0, 2.5), SIMD3<Float64>(0, 0, -2.5), SIMD3<Float64>(2.5, 0, 0)]
        let opts3 = BEM.DirectOptions(formulation: .burtonMiller, normalOrientation: .intoDomain)

        let lu3 = try BEM.Direct(wavenumber: k3, mesh: mesh3, condition: .rigid, options: opts3, solver: .lu)
        let gmCPU3 = try BEM.Direct(wavenumber: k3, mesh: mesh3, condition: .rigid, options: opts3, solver: .gmres(tolerance: 0, rtol: 1e-9))
        let gmHyb3 = try BEM.Direct(wavenumber: k3, mesh: mesh3, condition: .rigid, options: opts3, solver: .gmres(tolerance: 1e-4, rtol: 1e-7))

        let pLU3 = try lu3.evaluate(receivers: rec3, planeWaveDirection: SIMD3(0, 0, 1))
        let pCPU3 = try gmCPU3.evaluate(receivers: rec3, planeWaveDirection: SIMD3(0, 0, 1))
        let pHyb3 = try gmHyb3.evaluate(receivers: rec3, planeWaveDirection: SIMD3(0, 0, 1))

        let diffLUCPU3 = Self.relativeL2Error(pLU3, pCPU3)
        let diffLUHyb3 = Self.relativeL2Error(pLU3, pHyb3)
        #expect(diffLUCPU3 < 1e-7, "3D Direct BEM.LU vs BEM.GMRES(0) mismatch: \(diffLUCPU3)")
        #expect(diffLUHyb3 < 1e-3, "3D Direct BEM.LU vs BEM.GMRES(1e-4) mismatch: \(diffLUHyb3)")
    }

    @Test
    func metalAndHybridBackendParityAndSpeedup3D() throws {
        let k = 2.0
        let mesh = Geometry3D.Mesh.sphere(radius: 1.0, subdivisions: 3, equalArea: true) // 1280 triangles
        let receivers = [
            SIMD3<Float64>(0, 0,  2.5),
            SIMD3<Float64>(0, 0, -2.5),
            SIMD3<Float64>(2.5, 0, 0),
            SIMD3<Float64>(1.5, 1.5, 1.5),
        ]
        let expected = receivers.map { Self.mieSphere3D(k: k, radius: 1.0, receiver: $0, rigid: true) }

        let opts = BEM.DirectOptions(formulation: .burtonMiller,
                                     normalOrientation: .intoDomain,
                                     quadrature: .adaptive(tolerance: 1e-4, maxDepth: 4))

        let t0 = CFAbsoluteTimeGetCurrent()
        let bemCPU = try BEM.Direct(wavenumber: k, mesh: mesh, condition: .rigid, options: opts,
                                    solver: .gmres(tolerance: 0, rtol: 1e-6))
        let pCPU = try bemCPU.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        let dtCPU = CFAbsoluteTimeGetCurrent() - t0

        let t1 = CFAbsoluteTimeGetCurrent()
        let bemHybrid = try BEM.Direct(wavenumber: k, mesh: mesh, condition: .rigid, options: opts,
                                       solver: .gmres(tolerance: 1e-4, rtol: 1e-6))
        let pHybrid = try bemHybrid.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        let dtHybrid = CFAbsoluteTimeGetCurrent() - t1

        let t2 = CFAbsoluteTimeGetCurrent()
        let bemMetal = try BEM.Direct(wavenumber: k, mesh: mesh, condition: .rigid, options: opts,
                                      solver: .gmres(tolerance: .infinity, rtol: 1e-6))
        let pMetal = try bemMetal.evaluate(receivers: receivers, planeWaveDirection: SIMD3(0, 0, 1))
        let dtMetal = CFAbsoluteTimeGetCurrent() - t2

        let errCPU    = Self.relativeL2Error(pCPU, expected)
        let errHybrid = Self.relativeL2Error(pHybrid, expected)
        let errMetal  = Self.relativeL2Error(pMetal, expected)
        let diffHybridVsCPU = Self.relativeL2Error(pHybrid, pCPU)

        // Direct matvec operator parity check: y_hybrid vs y_cpu
        let ones = Array<Complex128>(repeating: 1, count: mesh.triangleCount)
        let mvDiff = Self.relativeL2Error(bemHybrid.multiply(ones), bemCPU.multiply(ones))

        print(String(format: "Direct 3D N=%d (tile=%d): GMRES(0)=%.3fs (Mie=%.4f) | GMRES(1e-4)=%.3fs (Mie=%.4f, vsCPU=%.2e, mvDiff=%.2e) | GMRES(inf)=%.3fs (Mie=%.4f)",
                     mesh.triangleCount,
                     bemHybrid.linearOperator.metalEngine?.activeTileSize ?? 0,
                     dtCPU, errCPU, dtHybrid, errHybrid, diffHybridVsCPU, mvDiff, dtMetal, errMetal))

        #expect(errCPU < 1.5e-2)
        #expect(errHybrid < 1.5e-2)
        #expect(diffHybridVsCPU < 2.0e-3, "Hybrid vs CPU field mismatch: \(diffHybridVsCPU)")
        #expect(mvDiff < 2.0e-3, "Hybrid vs CPU matvec mismatch: \(mvDiff)")
        #expect(errMetal < 5.0e-2, "Standalone Metal Mie error: \(errMetal)")
    }
}

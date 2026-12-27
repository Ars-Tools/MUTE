//
//  ClosedDomainFEMvsBEMTests.swift
//  MUTE — Cross-Verification of Closed-Domain Accuracy: FEM.Helmholtz<Geometry> vs BEM.Direct<Geometry> vs Exact
//
import Foundation
import Numerics
import Testing
import simd
@testable import PSP

@Suite
struct ClosedDomainFEMvsBEMTestCases {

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

    /// Exact 2D rigid-wall rectangular room Green's function for `-∇²p - k²p = δ(x - xs)` via cosine modal expansion.
    private static func exactRoom2D(lx: Float64, ly: Float64, k: Float64,
                                    source xs: SIMD2<Float64>, receiver xr: SIMD2<Float64>,
                                    maxMode: Int = 60) -> Complex128 {
        var sum = 0.0
        let area = lx * ly
        let k2 = k * k
        for m in 0...maxMode {
            let em: Float64 = (m == 0) ? 1.0 : 2.0
            let km = Float64(m) * .pi / lx
            let cx = cos(km * xs.x) * cos(km * xr.x)
            for n in 0...maxMode {
                let en: Float64 = (n == 0) ? 1.0 : 2.0
                let kn = Float64(n) * .pi / ly
                let cy = cos(kn * xs.y) * cos(kn * xr.y)
                let denom = km * km + kn * kn - k2
                sum += (em * en * cx * cy) / denom
            }
        }
        return Complex128(real: sum / area, imag: 0)
    }

    /// Exact 3D rigid-wall rectangular room Green's function for `-∇²p - k²p = δ(x - xs)` via cosine modal expansion.
    private static func exactRoom3D(lx: Float64, ly: Float64, lz: Float64, k: Float64,
                                    source xs: SIMD3<Float64>, receiver xr: SIMD3<Float64>,
                                    maxMode: Int = 32) -> Complex128 {
        var sum = 0.0
        let vol = lx * ly * lz
        let k2 = k * k
        for l in 0...maxMode {
            let el: Float64 = (l == 0) ? 1.0 : 2.0
            let kl = Float64(l) * .pi / lx
            let cx = cos(kl * xs.x) * cos(kl * xr.x)
            for m in 0...maxMode {
                let em: Float64 = (m == 0) ? 1.0 : 2.0
                let km = Float64(m) * .pi / ly
                let cy = cos(km * xs.y) * cos(km * xr.y)
                for n in 0...maxMode {
                    let en: Float64 = (n == 0) ? 1.0 : 2.0
                    let kn = Float64(n) * .pi / lz
                    let cz = cos(kn * xs.z) * cos(kn * xr.z)
                    let denom = kl * kl + km * km + kn * kn - k2
                    sum += (el * em * en * cx * cy * cz) / denom
                }
            }
        }
        return Complex128(real: sum / vol, imag: 0)
    }

    @Test
    func compare2DClosedWaveguideFEMvsBEM() throws {
        // Domain [0, 2.0] x [0, 0.5]: Dirichlet p=1 at x=0, Absorbing Robin q=i*k*p at x=2, Rigid on y=0, 0.5
        let k = 4.0
        let h = 1.0 / 32.0 // ~ 50 elements per wavelength
        let receivers = [
            SIMD2<Float64>(0.3, 0.15),
            SIMD2<Float64>(0.8, 0.35),
            SIMD2<Float64>(1.3, 0.25),
            SIMD2<Float64>(1.7, 0.40),
        ]
        let exact = receivers.map { p in Complex128(real: cos(k * p.x), imag: sin(k * p.x)) }

        // FEM
        let femMesh = Geometry2D.Triangulation.rectangle(min: SIMD2(0, 0), max: SIMD2(2.0, 0.5), maxEdgeLength: h)
        let fem = try FEM.Helmholtz<Geometry2D>(wavenumber: k, mesh: femMesh) { edge in
            switch edge.tag {
            case 0: return .dirichlet(1)
            case 1: return .impedance(wavenumber: k, admittance: 1)
            default: return .rigid
            }
        }
        let pFEM = fem.evaluate(receivers: receivers, solution: fem.solveBoundaryDriven())

        // BEM (CCW rectangle -> outward normal from interior domain Ω)
        let bemSegs = Geometry2D.Mesh.rectangle(min: SIMD2(0, 0), max: SIMD2(2.0, 0.5), maxEdgeLength: h)
        let bemBounds = bemSegs.map { seg -> (Geometry2D.Segment, BEM.BoundaryCondition) in
            let c = seg.centroid
            if abs(c.x - 0.0) < 1e-9 { return (seg, .dirichlet(1)) }
            if abs(c.x - 2.0) < 1e-9 { return (seg, .robin(alpha: Complex128(real: 0, imag: k), value: .zero)) }
            return (seg, .rigid)
        }
        let bem = try BEM.Direct2D(
            wavenumber: k,
            boundaries: bemBounds,
            options: .init(formulation: .standard, normalOrientation: .outwardFromDomain),
            solver: .cpu(rtol: 1e-8)
        )
        let pBEM = bem.evaluateScattered(receivers: receivers, solution: try bem.solveRadiation())

        let errFEM = Self.relativeL2Error(pFEM, exact)
        let errBEM = Self.relativeL2Error(pBEM, exact)
        let diffFB = Self.relativeL2Error(pFEM, pBEM)
        print(String(format: "2D Waveguide (k=%.1f, h=%.4f): FEM=%.2e (DOFs=%d) | BEM=%.2e (DOFs=%d) | FEM-vs-BEM=%.2e",
                     k, h, errFEM, fem.nodeCount, errBEM, bem.elementCount, diffFB))

        #expect(errFEM < 1.5e-2)
        #expect(errBEM < 1.5e-2)
        #expect(diffFB < 1.5e-2)
    }

    @Test
    func compare2DClosedRigidRoomPointSourceFEMvsBEM() throws {
        // Closed rigid room [0, 1.0] x [0, 0.7], non-resonant k = 2.0 (first mode k_10 = pi ≈ 3.1416)
        let lx = 1.0, ly = 0.7, k = 2.0
        let source = SIMD2<Float64>(0.3, 0.25)
        let receivers = [
            SIMD2<Float64>(0.7, 0.45),
            SIMD2<Float64>(0.8, 0.20),
            SIMD2<Float64>(0.25, 0.55),
            SIMD2<Float64>(0.55, 0.35),
        ]
        let exact = receivers.map { Self.exactRoom2D(lx: lx, ly: ly, k: k, source: source, receiver: $0) }

        let h = 1.0 / 30.0
        let femMesh = Geometry2D.Triangulation.rectangle(min: SIMD2(0, 0), max: SIMD2(lx, ly), maxEdgeLength: h)
        let fem = try FEM.Helmholtz<Geometry2D>(wavenumber: k, mesh: femMesh) { _ in .rigid }
        let pFEM = try fem.evaluate(receivers: receivers, sources: [source])

        let bemSegs = Geometry2D.Mesh.rectangle(min: SIMD2(0, 0), max: SIMD2(lx, ly), maxEdgeLength: h)
        let bem = try BEM.Direct2D(
            wavenumber: k,
            boundaries: bemSegs,
            condition: .rigid,
            options: .init(formulation: .standard, normalOrientation: .outwardFromDomain),
            solver: .cpu(rtol: 1e-8)
        )
        let pBEM = try bem.evaluate(receivers: receivers, sources: [source])

        let errFEM = Self.relativeL2Error(pFEM, exact)
        let errBEM = Self.relativeL2Error(pBEM, exact)
        let diffFB = Self.relativeL2Error(pFEM, pBEM)
        print(String(format: "2D Rigid Room Point Source (k=%.1f): FEM=%.2e (DOFs=%d) | BEM=%.2e (DOFs=%d) | FEM-vs-BEM=%.2e",
                     k, errFEM, fem.nodeCount, errBEM, bem.elementCount, diffFB))

        #expect(errFEM < 1.5e-2)
        #expect(errBEM < 1.5e-2)
        #expect(diffFB < 1.5e-2)
    }

    @Test
    func compare3DClosedDuctFEMvsBEM() throws {
        // 3D duct [0, 0.4] x [0, 0.4] x [0, 1.2]: Dirichlet p=1 at z=0, Absorbing q=i*k*p at z=1.2, Rigid sides
        let k = 3.0
        let receivers = [
            SIMD3<Float64>(0.2, 0.2, 0.25),
            SIMD3<Float64>(0.15, 0.25, 0.60),
            SIMD3<Float64>(0.25, 0.15, 0.95),
        ]
        let exact = receivers.map { p in Complex128(real: cos(k * p.z), imag: sin(k * p.z)) }

        // FEM
        let femMesh = Geometry3D.TetrahedralMesh.box(min: SIMD3(0, 0, 0), max: SIMD3(0.4, 0.4, 1.2), nx: 6, ny: 6, nz: 18)
        let fem = try FEM.Helmholtz<Geometry3D>(wavenumber: k, mesh: femMesh) { face in
            switch face.tag {
            case 4: return .dirichlet(1)
            case 5: return .impedance(wavenumber: k, admittance: 1)
            default: return .rigid
            }
        }
        let pFEM = fem.evaluate(receivers: receivers, solution: fem.solveBoundaryDriven())

        // BEM (outward normals from interior duct Ω)
        let bemMesh = Geometry3D.Mesh.box(min: SIMD3(0, 0, 0), max: SIMD3(0.4, 0.4, 1.2), maxEdgeLength: 0.1)
        let bemBounds = bemMesh.triangles.map { tri -> (Geometry3D.Triangle, BEM.BoundaryCondition) in
            let c = tri.centroid
            if abs(c.z - 0.0) < 1e-9 { return (tri, .dirichlet(1)) }
            if abs(c.z - 1.2) < 1e-9 { return (tri, .robin(alpha: Complex128(real: 0, imag: k), value: .zero)) }
            return (tri, .rigid)
        }
        let bem = try BEM.Direct3D(
            wavenumber: k,
            boundaries: bemBounds,
            options: .init(formulation: .standard, normalOrientation: .outwardFromDomain),
            solver: .hybrid(tolerance: 1e-4, rtol: 1e-7)
        )
        let pBEM = bem.evaluateScattered(receivers: receivers, solution: try bem.solveRadiation())

        let errFEM = Self.relativeL2Error(pFEM, exact)
        let errBEM = Self.relativeL2Error(pBEM, exact)
        let diffFB = Self.relativeL2Error(pFEM, pBEM)
        print(String(format: "3D Duct (k=%.1f): FEM=%.2e (DOFs=%d) | BEM=%.2e (DOFs=%d) | FEM-vs-BEM=%.2e",
                     k, errFEM, fem.nodeCount, errBEM, bem.elementCount, diffFB))

        #expect(errFEM < 2.0e-2)
        #expect(errBEM < 2.5e-2)
        #expect(diffFB < 3.0e-2)
    }

    @Test
    func compare3DClosedRigidRoomPointSourceFEMvsBEM() throws {
        // 3D closed rigid box [0, 1.0] x [0, 0.8] x [0, 0.6], non-resonant k = 2.0 (first mode k_100 = pi ≈ 3.1416)
        let lx = 1.0, ly = 0.8, lz = 0.6, k = 2.0
        let source = SIMD3<Float64>(0.28, 0.31, 0.22)
        let receivers = [
            SIMD3<Float64>(0.72, 0.51, 0.39),
            SIMD3<Float64>(0.65, 0.25, 0.42),
            SIMD3<Float64>(0.35, 0.60, 0.40),
        ]
        let exact = receivers.map { Self.exactRoom3D(lx: lx, ly: ly, lz: lz, k: k, source: source, receiver: $0) }

        let femMesh = Geometry3D.TetrahedralMesh.box(min: SIMD3(0, 0, 0), max: SIMD3(lx, ly, lz), nx: 14, ny: 12, nz: 10)
        let fem = try FEM.Helmholtz<Geometry3D>(wavenumber: k, mesh: femMesh) { _ in .rigid }
        let pFEM = try fem.evaluate(receivers: receivers, sources: [source])

        let bemMesh = Geometry3D.Mesh.box(min: SIMD3(0, 0, 0), max: SIMD3(lx, ly, lz), maxEdgeLength: 0.16)
        let bem = try BEM.Direct3D(
            wavenumber: k,
            mesh: bemMesh,
            condition: .rigid,
            options: .init(formulation: .standard, normalOrientation: .outwardFromDomain),
            solver: .hybrid(tolerance: 1e-4, rtol: 1e-7)
        )
        let pBEM = try bem.evaluate(receivers: receivers, sources: [source])

        let errFEM = Self.relativeL2Error(pFEM, exact)
        let errBEM = Self.relativeL2Error(pBEM, exact)
        let diffFB = Self.relativeL2Error(pFEM, pBEM)
        print(String(format: "3D Rigid Room Point Source (k=%.1f): FEM=%.2e (DOFs=%d) | BEM=%.2e (DOFs=%d) | FEM-vs-BEM=%.2e",
                     k, errFEM, fem.nodeCount, errBEM, bem.elementCount, diffFB))

        #expect(errFEM < 5.0e-2)
        #expect(errBEM < 3.0e-2)
        #expect(diffFB < 5.0e-2)
    }
}

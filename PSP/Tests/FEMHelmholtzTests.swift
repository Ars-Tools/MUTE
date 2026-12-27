//
//  FEMHelmholtzTests.swift
//  MUTE — Analytical Verification Suite for `FEM.Helmholtz<Geometry2D / Geometry3D>`
//
import Foundation
import Numerics
import Testing
import simd
@testable import PSP

@Suite
struct FEMHelmholtzTestCases {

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
    func waveguide2DPlaneWaveDirichletAndNeumannInlet() throws {
        let k = 4.0
        let mesh = Geometry2D.Triangulation.rectangle(min: SIMD2(0, 0),
                                                      max: SIMD2(2.0, 0.5),
                                                      nx: 64, ny: 16)
        #expect(abs(mesh.totalArea - 1.0) < 1e-12)

        let receivers = [
            SIMD2<Float64>(0.25, 0.15),
            SIMD2<Float64>(0.75, 0.35),
            SIMD2<Float64>(1.25, 0.25),
            SIMD2<Float64>(1.85, 0.40),
        ]
        let expected = receivers.map { p in
            Complex128(real: cos(k * p.x), imag: sin(k * p.x))
        }

        // Case 1: Dirichlet inlet (p = 1 at x = 0) + Absorbing outlet (dp/dx = i k p at x = L) + Rigid side walls
        let femDir = try FEM.Helmholtz<Geometry2D>(wavenumber: k, mesh: mesh) { edge in
            switch edge.tag {
            case 0: return .dirichlet(1)
            case 1: return .impedance(wavenumber: k, admittance: 1)
            default: return .rigid
            }
        }
        let solDir = femDir.solveBoundaryDriven()
        let actDir = femDir.evaluate(receivers: receivers, solution: solDir)
        let errDir = Self.relativeL2Error(actDir, expected)
        #expect(errDir < 1.5e-2, "2D waveguide (Dirichlet+Robin+Rigid) error: \(errDir)")

        // Case 2: Neumann inlet (dp/dn = -dp/dx = -i k at x = 0) + Absorbing outlet + Rigid side walls
        let femNeu = try FEM.Helmholtz<Geometry2D>(wavenumber: k, mesh: mesh) { edge in
            switch edge.tag {
            case 0: return .neumann(Complex128(real: 0, imag: -k))
            case 1: return .impedance(wavenumber: k, admittance: 1)
            default: return .rigid
            }
        }
        let solNeu = femNeu.solveBoundaryDriven()
        let actNeu = femNeu.evaluate(receivers: receivers, solution: solNeu)
        let errNeu = Self.relativeL2Error(actNeu, expected)
        #expect(errNeu < 1.5e-2, "2D waveguide (Neumann+Robin+Rigid) error: \(errNeu)")
    }

    @Test
    func cavity2DManufacturedSolutionAndEigenmodes() throws {
        let lx = 1.0
        let ly = 0.7
        let mesh = Geometry2D.Triangulation.rectangle(min: SIMD2(0, 0),
                                                      max: SIMD2(lx, ly),
                                                      nx: 32, ny: 24)
        // 1) Manufactured solution p(x,y) = cos(pi*x/lx)*cos(pi*y/ly) with rigid walls
        let kx = Float64.pi / lx
        let ky = Float64.pi / ly
        let lambda11 = kx * kx + ky * ky
        let k = 2.0
        let coeff = lambda11 - k * k

        let fem = try FEM.Helmholtz<Geometry2D>(wavenumber: k, mesh: mesh) { _ in .rigid }
        let sol = fem.solve { pt in
            Complex128(real: coeff * cos(kx * pt.x) * cos(ky * pt.y), imag: 0)
        }
        let receivers = [
            SIMD2<Float64>(0.2, 0.2),
            SIMD2<Float64>(0.5, 0.35),
            SIMD2<Float64>(0.8, 0.55),
        ]
        let actual = fem.evaluate(receivers: receivers, solution: sol)
        let expected = receivers.map { pt in
            Complex128(real: cos(kx * pt.x) * cos(ky * pt.y), imag: 0)
        }
        let err = Self.relativeL2Error(actual, expected)
        #expect(err < 1.0e-2, "2D rigid cavity manufactured solution error: \(err)")

        // 2) Rigid-wall cavity eigenmode near k_10 = pi
        let mode10 = try FEM.Helmholtz<Geometry2D>.eigenmode(mesh: mesh,
                                                             boundaryCondition: { _ in .rigid },
                                                             around: 3.1)
        #expect(abs(mode10.wavenumber - Float64.pi) / Float64.pi < 5e-3,
                "2D k_10 eigenmode error: got \(mode10.wavenumber), expected \(Float64.pi)")

        // 3) Soft-wall (Dirichlet) cavity fundamental eigenmode k_11 = sqrt(kx^2 + ky^2)
        let exact11 = sqrt(lambda11)
        let mode11 = try FEM.Helmholtz<Geometry2D>.eigenmode(mesh: mesh,
                                                             boundaryCondition: { _ in .soft },
                                                             around: exact11 * 0.98)
        #expect(abs(mode11.wavenumber - exact11) / exact11 < 5e-3,
                "2D Dirichlet k_11 eigenmode error: got \(mode11.wavenumber), expected \(exact11)")
    }

    // MARK: - 3D Verification Tests

    @Test
    func duct3DPlaneWaveDirichletRobinAndRigid() throws {
        let k = 3.5
        let mesh = Geometry3D.TetrahedralMesh.box(min: SIMD3(0, 0, 0),
                                                  max: SIMD3(0.4, 0.4, 1.5),
                                                  nx: 4, ny: 4, nz: 24)
        #expect(abs(mesh.totalVolume - 0.24) < 1e-12)

        let receivers = [
            SIMD3<Float64>(0.2, 0.2, 0.25),
            SIMD3<Float64>(0.15, 0.25, 0.75),
            SIMD3<Float64>(0.25, 0.15, 1.15),
            SIMD3<Float64>(0.2, 0.2, 1.40),
        ]
        let expected = receivers.map { p in
            Complex128(real: cos(k * p.z), imag: sin(k * p.z))
        }

        // -Z (tag 4): Dirichlet p=1, +Z (tag 5): Absorbing Robin, side walls: Rigid
        let fem = try FEM.Helmholtz<Geometry3D>(wavenumber: k, mesh: mesh) { face in
            switch face.tag {
            case 4: return .dirichlet(1)
            case 5: return .impedance(wavenumber: k, admittance: 1)
            default: return .rigid
            }
        }
        let sol = fem.solveBoundaryDriven()
        let actual = fem.evaluate(receivers: receivers, solution: sol)
        let err = Self.relativeL2Error(actual, expected)
        #expect(err < 2.5e-2, "3D duct plane wave error: \(err)")
    }

    @Test
    func room3DManufacturedSolutionReciprocityAndEigenmodes() throws {
        let lx = 1.0, ly = 0.8, lz = 0.6
        let mesh = Geometry3D.TetrahedralMesh.box(min: SIMD3(0, 0, 0),
                                                  max: SIMD3(lx, ly, lz),
                                                  nx: 14, ny: 12, nz: 10)
        #expect(abs(mesh.totalVolume - lx * ly * lz) < 1e-12)

        // 1) Manufactured 3D rigid-room mode p(x,y,z) = cos(pi*x/lx)*cos(pi*y/ly)*cos(pi*z/lz)
        let kx = Float64.pi / lx
        let ky = Float64.pi / ly
        let kz = Float64.pi / lz
        let lambda111 = kx * kx + ky * ky + kz * kz
        let k = 2.5
        let coeff = lambda111 - k * k

        let fem = try FEM.Helmholtz<Geometry3D>(wavenumber: k, mesh: mesh) { _ in .rigid }
        let sol = fem.solve { pt in
            Complex128(real: coeff * cos(kx * pt.x) * cos(ky * pt.y) * cos(kz * pt.z), imag: 0)
        }
        let receivers = [
            SIMD3<Float64>(0.25, 0.2, 0.15),
            SIMD3<Float64>(0.65, 0.5, 0.40),
            SIMD3<Float64>(0.85, 0.65, 0.45),
        ]
        let actual = fem.evaluate(receivers: receivers, solution: sol)
        let expected = receivers.map { pt in
            Complex128(real: cos(kx * pt.x) * cos(ky * pt.y) * cos(kz * pt.z), imag: 0)
        }
        let manErr = Self.relativeL2Error(actual, expected)
        #expect(manErr < 4.0e-2, "3D rigid room manufactured solution error: \(manErr)")

        // 2) Multi-RHS point-source reciprocity in a damped closed room: p(x2; x1) == p(x1; x2)
        let dampedRoom = try FEM.Helmholtz<Geometry3D>(
            wavenumber: Complex128(real: 4.5, imag: 0.15),
            mesh: mesh
        ) { face in
            face.tag == 5 ? .impedance(wavenumber: 4.5, admittance: Complex128(real: 0.2, imag: 0)) : .rigid
        }
        let p1 = SIMD3<Float64>(0.23, 0.31, 0.19)
        let p2 = SIMD3<Float64>(0.77, 0.53, 0.41)
        let transfer = try dampedRoom.evaluate(receivers: [p1, p2], sources: [p1, p2])
        let p21 = transfer[1 + 0 * 2]
        let p12 = transfer[0 + 1 * 2]
        let recipErr = (p21 - p12).magnitude / max(p12.magnitude, 1e-12)
        #expect(recipErr < 1e-10, "3D FEM acoustic reciprocity error: \(recipErr)")

        // 3) 3D rigid room eigenmode k_100 = pi / lx = pi
        let mode100 = try FEM.Helmholtz<Geometry3D>.eigenmode(mesh: mesh,
                                                              boundaryCondition: { _ in .rigid },
                                                              around: 3.1)
        #expect(abs(mode100.wavenumber - Float64.pi) / Float64.pi < 1.5e-2,
                "3D rigid room k_100 error: got \(mode100.wavenumber), expected \(Float64.pi)")

        // 4) 3D soft-wall (Dirichlet) fundamental eigenmode k_111 = sqrt(kx^2 + ky^2 + kz^2)
        let exact111 = sqrt(lambda111)
        let mode111 = try FEM.Helmholtz<Geometry3D>.eigenmode(mesh: mesh,
                                                              boundaryCondition: { _ in .soft },
                                                              around: exact111 * 0.98)
        #expect(abs(mode111.wavenumber - exact111) / exact111 < 3.0e-2,
                "3D soft room k_111 error: got \(mode111.wavenumber), expected \(exact111)")
    }
}

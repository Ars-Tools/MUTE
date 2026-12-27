//
//  FEM+Helmholtz3D.swift
//  MUTE — 3D P1 Tetrahedral Helmholtz FEM (`Geometry3D: FEM.Space`)
//
import Acoustica
import Numerics
import simd

extension Geometry3D: FEM.Space {
    public typealias DomainMesh = Geometry3D.TetrahedralMesh
    public typealias BoundaryFacet = Geometry3D.BoundaryFace

    public static func vertexCount(in mesh: Geometry3D.TetrahedralMesh) -> Int {
        mesh.vertexCount
    }

    public static func vertex(at index: Int, in mesh: Geometry3D.TetrahedralMesh) -> SIMD3<Float64> {
        mesh.vertices[index]
    }

    public static func assembleVolumeMatrices(mesh: Geometry3D.TetrahedralMesh) -> (
        rows: Array<Int32>,
        cols: Array<Int32>,
        stiffness: Array<Float64>,
        mass: Array<Float64>
    ) {
        let count = mesh.tetrahedra.count
        let total = count * 16
        var rows = Array<Int32>(repeating: 0, count: total)
        var cols = Array<Int32>(repeating: 0, count: total)
        var stiffness = Array<Float64>(repeating: 0, count: total)
        var mass = Array<Float64>(repeating: 0, count: total)
        guard count > 0 else { return (rows, cols, stiffness, mass) }

        mesh.vertices.withUnsafeBufferPointer { vBuf in
            mesh.tetrahedra.withUnsafeBufferPointer { tBuf in
                rows.withUnsafeMutableBufferPointer { rBuf in
                    cols.withUnsafeMutableBufferPointer { cBuf in
                        stiffness.withUnsafeMutableBufferPointer { kBuf in
                            mass.withUnsafeMutableBufferPointer { mBuf in
                                psp_fem_3d_assemble_p1(
                                    vBuf.baseAddress.unsafelyUnwrapped,
                                    tBuf.baseAddress.unsafelyUnwrapped,
                                    count,
                                    rBuf.baseAddress.unsafelyUnwrapped,
                                    cBuf.baseAddress.unsafelyUnwrapped,
                                    kBuf.baseAddress.unsafelyUnwrapped,
                                    mBuf.baseAddress.unsafelyUnwrapped
                                )
                            }
                        }
                    }
                }
            }
        }
        return (rows, cols, stiffness, mass)
    }

    public static func assembleBoundaryContributions(
        mesh: Geometry3D.TetrahedralMesh,
        boundaryCondition: (Geometry3D.BoundaryFace) -> FEM.BoundaryCondition
    ) -> (
        robinRows: Array<Int32>,
        robinCols: Array<Int32>,
        robinValues: Array<Complex128>,
        boundaryRHS: Array<Complex128>,
        dirichletNodes: Dictionary<Int, Complex128>
    ) {
        let n = mesh.vertexCount
        var robinRows: Array<Int32> = []
        var robinCols: Array<Int32> = []
        var robinValues: Array<Complex128> = []
        var boundaryRHS = Array<Complex128>(repeating: .zero, count: n)
        var dirichletNodes: Dictionary<Int, Complex128> = [:]

        for face in mesh.boundaryFaces {
            let ids = [Int(face.i0), Int(face.i1), Int(face.i2)]
            let bc = boundaryCondition(face)
            switch bc {
            case .dirichlet(let pBar):
                for id in ids { dirichletNodes[id] = pBar }

            case .neumann(let qBar):
                if qBar.real != 0 || qBar.imag != 0 {
                    let v0 = mesh.vertices[ids[0]]
                    let v1 = mesh.vertices[ids[1]]
                    let v2 = mesh.vertices[ids[2]]
                    let area = 0.5 * simd.length(simd.cross(v1 - v0, v2 - v0))
                    let load = qBar * Complex128(real: area / 3.0, imag: 0)
                    for id in ids {
                        boundaryRHS[id] = boundaryRHS[id] + load
                    }
                }

            case .robin(let alpha, let value):
                let v0 = mesh.vertices[ids[0]]
                let v1 = mesh.vertices[ids[1]]
                let v2 = mesh.vertices[ids[2]]
                let area = 0.5 * simd.length(simd.cross(v1 - v0, v2 - v0))
                if alpha.real != 0 || alpha.imag != 0 {
                    // Weak form LHS term: -∫ alpha * Ni * Nj dΓ
                    let diag = -alpha * Complex128(real: area / 6.0, imag: 0)
                    let off  = -alpha * Complex128(real: area / 12.0, imag: 0)
                    for a in 0..<3 {
                        for b in 0..<3 {
                            robinRows.append(Int32(ids[a]))
                            robinCols.append(Int32(ids[b]))
                            robinValues.append(a == b ? diag : off)
                        }
                    }
                }
                if value.real != 0 || value.imag != 0 {
                    let load = value * Complex128(real: area / 3.0, imag: 0)
                    for id in ids {
                        boundaryRHS[id] = boundaryRHS[id] + load
                    }
                }
            }
        }
        return (robinRows, robinCols, robinValues, boundaryRHS, dirichletNodes)
    }

    public static func interpolate(mesh: Geometry3D.TetrahedralMesh,
                                   nodalValues: UnsafePointer<Complex128>, ld: Int,
                                   columns: Int,
                                   at receivers: Array<SIMD3<Float64>>) -> Array<Complex128> {
        let nr = receivers.count
        guard nr > 0, columns > 0 else { return [] }
        var out = Array<Complex128>(repeating: .zero, count: nr * columns)
        for (r, pt) in receivers.enumerated() {
            guard let loc = mesh.locate(pt) else { continue }
            let tet = mesh.tetrahedra[loc.element]
            let i0 = Int(tet.x), i1 = Int(tet.y), i2 = Int(tet.z), i3 = Int(tet.w)
            let w0 = Complex128(real: loc.weights.x, imag: 0)
            let w1 = Complex128(real: loc.weights.y, imag: 0)
            let w2 = Complex128(real: loc.weights.z, imag: 0)
            let w3 = Complex128(real: loc.weights.w, imag: 0)
            for c in 0..<columns {
                let col = nodalValues.advanced(by: c * ld)
                out[r + c * nr] = w0 * col[i0] + w1 * col[i1] + w2 * col[i2] + w3 * col[i3]
            }
        }
        return out
    }

    @discardableResult
    public static func addPointSourceLoad(mesh: Geometry3D.TetrahedralMesh,
                                          source: SIMD3<Float64>,
                                          amplitude: Complex128,
                                          into rhs: UnsafeMutablePointer<Complex128>) -> Bool {
        guard let loc = mesh.locate(source) else { return false }
        let tet = mesh.tetrahedra[loc.element]
        rhs[Int(tet.x)] = rhs[Int(tet.x)] + amplitude * Complex128(real: loc.weights.x, imag: 0)
        rhs[Int(tet.y)] = rhs[Int(tet.y)] + amplitude * Complex128(real: loc.weights.y, imag: 0)
        rhs[Int(tet.z)] = rhs[Int(tet.z)] + amplitude * Complex128(real: loc.weights.z, imag: 0)
        rhs[Int(tet.w)] = rhs[Int(tet.w)] + amplitude * Complex128(real: loc.weights.w, imag: 0)
        return true
    }

    public static func assembleVolumeLoad(mesh: Geometry3D.TetrahedralMesh,
                                          source: (SIMD3<Float64>) -> Complex128,
                                          into rhs: UnsafeMutablePointer<Complex128>) {
        // 4-point degree-2 symmetric Gauss rule on tetrahedron
        let a = (5.0 + 3.0 * sqrt(5.0)) / 20.0
        let b = (5.0 - sqrt(5.0)) / 20.0
        let bary: [(Float64, Float64, Float64, Float64)] = [
            (a, b, b, b),
            (b, a, b, b),
            (b, b, a, b),
            (b, b, b, a),
        ]
        for tet in mesh.tetrahedra {
            let i0 = Int(tet.x), i1 = Int(tet.y), i2 = Int(tet.z), i3 = Int(tet.w)
            let v0 = mesh.vertices[i0]
            let v1 = mesh.vertices[i1]
            let v2 = mesh.vertices[i2]
            let v3 = mesh.vertices[i3]
            let vol = abs(simd.dot(v1 - v0, simd.cross(v2 - v0, v3 - v0))) / 6.0
            let w = vol * 0.25
            for (l0, l1, l2, l3) in bary {
                let pt = v0 * l0 + v1 * l1 + v2 * l2 + v3 * l3
                let f = source(pt)
                rhs[i0] = rhs[i0] + f * Complex128(real: w * l0, imag: 0)
                rhs[i1] = rhs[i1] + f * Complex128(real: w * l1, imag: 0)
                rhs[i2] = rhs[i2] + f * Complex128(real: w * l2, imag: 0)
                rhs[i3] = rhs[i3] + f * Complex128(real: w * l3, imag: 0)
            }
        }
    }
}

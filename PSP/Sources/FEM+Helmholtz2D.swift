//
//  FEM+Helmholtz2D.swift
//  MUTE — 2D P1 Triangular Helmholtz FEM (`Geometry2D: FEM.Space`)
//
import Acoustica
import Numerics
import simd

extension Geometry2D: FEM.Space {
    public typealias DomainMesh = Geometry2D.Triangulation
    public typealias BoundaryFacet = Geometry2D.BoundaryEdge

    public static func vertexCount(in mesh: Geometry2D.Triangulation) -> Int {
        mesh.vertexCount
    }

    public static func vertex(at index: Int, in mesh: Geometry2D.Triangulation) -> SIMD2<Float64> {
        mesh.vertices[index]
    }

    public static func assembleVolumeMatrices(mesh: Geometry2D.Triangulation) -> (
        rows: Array<Int32>,
        cols: Array<Int32>,
        stiffness: Array<Float64>,
        mass: Array<Float64>
    ) {
        let count = mesh.triangles.count
        let total = count * 9
        var rows = Array<Int32>(repeating: 0, count: total)
        var cols = Array<Int32>(repeating: 0, count: total)
        var stiffness = Array<Float64>(repeating: 0, count: total)
        var mass = Array<Float64>(repeating: 0, count: total)
        guard count > 0 else { return (rows, cols, stiffness, mass) }

        mesh.vertices.withUnsafeBufferPointer { vBuf in
            mesh.triangles.withUnsafeBufferPointer { tBuf in
                rows.withUnsafeMutableBufferPointer { rBuf in
                    cols.withUnsafeMutableBufferPointer { cBuf in
                        stiffness.withUnsafeMutableBufferPointer { kBuf in
                            mass.withUnsafeMutableBufferPointer { mBuf in
                                psp_fem_2d_assemble_p1(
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
        mesh: Geometry2D.Triangulation,
        boundaryCondition: (Geometry2D.BoundaryEdge) -> FEM.BoundaryCondition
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

        for edge in mesh.boundaryEdges {
            let i0 = Int(edge.i0)
            let i1 = Int(edge.i1)
            let bc = boundaryCondition(edge)
            switch bc {
            case .dirichlet(let pBar):
                dirichletNodes[i0] = pBar
                dirichletNodes[i1] = pBar

            case .neumann(let qBar):
                if qBar.real != 0 || qBar.imag != 0 {
                    let len = simd.distance(mesh.vertices[i0], mesh.vertices[i1])
                    let load = qBar * Complex128(real: 0.5 * len, imag: 0)
                    boundaryRHS[i0] = boundaryRHS[i0] + load
                    boundaryRHS[i1] = boundaryRHS[i1] + load
                }

            case .robin(let alpha, let value):
                let len = simd.distance(mesh.vertices[i0], mesh.vertices[i1])
                if alpha.real != 0 || alpha.imag != 0 {
                    // Weak form LHS term: -∫ alpha * Ni * Nj dΓ
                    let diag = -alpha * Complex128(real: len / 3.0, imag: 0)
                    let off  = -alpha * Complex128(real: len / 6.0, imag: 0)
                    robinRows.append(Int32(i0)); robinCols.append(Int32(i0)); robinValues.append(diag)
                    robinRows.append(Int32(i0)); robinCols.append(Int32(i1)); robinValues.append(off)
                    robinRows.append(Int32(i1)); robinCols.append(Int32(i0)); robinValues.append(off)
                    robinRows.append(Int32(i1)); robinCols.append(Int32(i1)); robinValues.append(diag)
                }
                if value.real != 0 || value.imag != 0 {
                    let load = value * Complex128(real: 0.5 * len, imag: 0)
                    boundaryRHS[i0] = boundaryRHS[i0] + load
                    boundaryRHS[i1] = boundaryRHS[i1] + load
                }
            }
        }
        return (robinRows, robinCols, robinValues, boundaryRHS, dirichletNodes)
    }

    public static func interpolate(mesh: Geometry2D.Triangulation,
                                   nodalValues: UnsafePointer<Complex128>, ld: Int,
                                   columns: Int,
                                   at receivers: Array<SIMD2<Float64>>) -> Array<Complex128> {
        let nr = receivers.count
        guard nr > 0, columns > 0 else { return [] }
        var out = Array<Complex128>(repeating: .zero, count: nr * columns)
        for (r, pt) in receivers.enumerated() {
            guard let loc = mesh.locate(pt) else { continue }
            let tri = mesh.triangles[loc.element]
            let i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z)
            let w0 = Complex128(real: loc.weights.x, imag: 0)
            let w1 = Complex128(real: loc.weights.y, imag: 0)
            let w2 = Complex128(real: loc.weights.z, imag: 0)
            for c in 0..<columns {
                let col = nodalValues.advanced(by: c * ld)
                out[r + c * nr] = w0 * col[i0] + w1 * col[i1] + w2 * col[i2]
            }
        }
        return out
    }

    @discardableResult
    public static func addPointSourceLoad(mesh: Geometry2D.Triangulation,
                                          source: SIMD2<Float64>,
                                          amplitude: Complex128,
                                          into rhs: UnsafeMutablePointer<Complex128>) -> Bool {
        guard let loc = mesh.locate(source) else { return false }
        let tri = mesh.triangles[loc.element]
        rhs[Int(tri.x)] = rhs[Int(tri.x)] + amplitude * Complex128(real: loc.weights.x, imag: 0)
        rhs[Int(tri.y)] = rhs[Int(tri.y)] + amplitude * Complex128(real: loc.weights.y, imag: 0)
        rhs[Int(tri.z)] = rhs[Int(tri.z)] + amplitude * Complex128(real: loc.weights.z, imag: 0)
        return true
    }

    public static func assembleVolumeLoad(mesh: Geometry2D.Triangulation,
                                          source: (SIMD2<Float64>) -> Complex128,
                                          into rhs: UnsafeMutablePointer<Complex128>) {
        // 3-point degree-2 midpoint rule on each triangle (exact for linear f * linear N_i)
        let bary: [(Float64, Float64, Float64)] = [
            (0.5, 0.5, 0.0),
            (0.0, 0.5, 0.5),
            (0.5, 0.0, 0.5),
        ]
        for tri in mesh.triangles {
            let i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z)
            let v0 = mesh.vertices[i0]
            let v1 = mesh.vertices[i1]
            let v2 = mesh.vertices[i2]
            let e1 = v1 - v0
            let e2 = v2 - v0
            let area = 0.5 * abs(e1.x * e2.y - e1.y * e2.x)
            let w = area / 3.0
            for (l0, l1, l2) in bary {
                let pt = v0 * l0 + v1 * l1 + v2 * l2
                let f = source(pt)
                rhs[i0] = rhs[i0] + f * Complex128(real: w * l0, imag: 0)
                rhs[i1] = rhs[i1] + f * Complex128(real: w * l1, imag: 0)
                rhs[i2] = rhs[i2] + f * Complex128(real: w * l2, imag: 0)
            }
        }
    }
}

//
//  Geometry3D+TetrahedralMesh.swift
//  MUTE — 3D Volumetric Tetrahedral Mesh (pure geometry for FEM/FVM)
//
import Foundation
import simd

extension Geometry3D {
    /// Tagged boundary triangle face referencing vertex indices `(i0, i1, i2)` with outward CCW normal.
    public struct BoundaryFace: Sendable, Hashable {
        public let i0: UInt32
        public let i1: UInt32
        public let i2: UInt32
        public let tag: Int

        @inlinable
        public init(i0: UInt32, i1: UInt32, i2: UInt32, tag: Int = 0) {
            self.i0 = i0
            self.i1 = i1
            self.i2 = i2
            self.tag = tag
        }
    }

    /// 3D volumetric tetrahedral mesh with vertices, positively-oriented tetrahedra, and tagged boundary faces.
    public struct TetrahedralMesh: Sendable, Hashable {
        public var vertices: Array<SIMD3<Float64>>
        public var tetrahedra: Array<SIMD4<UInt32>>
        public var boundaryFaces: Array<BoundaryFace>

        public init(vertices: Array<SIMD3<Float64>>,
                    tetrahedra: Array<SIMD4<UInt32>>,
                    boundaryFaces: Array<BoundaryFace>? = nil) {
            self.vertices = vertices
            self.tetrahedra = tetrahedra
            if let boundaryFaces {
                self.boundaryFaces = boundaryFaces
            } else {
                self.boundaryFaces = Self.extractBoundaryFaces(vertices: vertices, tetrahedra: tetrahedra)
            }
        }

        @inlinable
        public var vertexCount: Int { vertices.count }

        @inlinable
        public var elementCount: Int { tetrahedra.count }

        public var totalVolume: Float64 {
            tetrahedra.reduce(0.0) { acc, t in
                let v0 = vertices[Int(t.x)]
                let v1 = vertices[Int(t.y)]
                let v2 = vertices[Int(t.z)]
                let v3 = vertices[Int(t.w)]
                return acc + abs(simd.dot(v1 - v0, simd.cross(v2 - v0, v3 - v0))) / 6.0
            }
        }

        /// Automatically detect boundary faces (faces belonging to only 1 tetrahedron), oriented outward.
        public static func extractBoundaryFaces(vertices: Array<SIMD3<Float64>>,
                                                tetrahedra: Array<SIMD4<UInt32>>,
                                                defaultTag: Int = 0) -> Array<BoundaryFace> {
            struct FaceKey: Hashable {
                let a: UInt32
                let b: UInt32
                let c: UInt32
                init(_ i: UInt32, _ j: UInt32, _ k: UInt32) {
                    var x = i, y = j, z = k
                    if x > y { swap(&x, &y) }
                    if y > z { swap(&y, &z) }
                    if x > y { swap(&x, &y) }
                    self.a = x; self.b = y; self.c = z
                }
            }
            var counts: Dictionary<FaceKey, (count: Int, face: (UInt32, UInt32, UInt32), opp: UInt32)> = [:]
            counts.reserveCapacity(tetrahedra.count * 2)
            for t in tetrahedra {
                let tetFaces: [(UInt32, UInt32, UInt32, UInt32)] = [
                    (t.x, t.z, t.y, t.w),
                    (t.x, t.y, t.w, t.z),
                    (t.y, t.z, t.w, t.x),
                    (t.z, t.x, t.w, t.y),
                ]
                for (i0, i1, i2, opp) in tetFaces {
                    let key = FaceKey(i0, i1, i2)
                    if var entry = counts[key] {
                        entry.count += 1
                        counts[key] = entry
                    } else {
                        counts[key] = (1, (i0, i1, i2), opp)
                    }
                }
            }
            var result: Array<BoundaryFace> = []
            for entry in counts.values where entry.count == 1 {
                let (i0, i1, i2) = entry.face
                let v0 = vertices[Int(i0)]
                let v1 = vertices[Int(i1)]
                let v2 = vertices[Int(i2)]
                let vOpp = vertices[Int(entry.opp)]
                let n = simd.cross(v1 - v0, v2 - v0)
                // Outward normal points away from the opposite interior vertex vOpp
                if simd.dot(n, v0 - vOpp) >= 0 {
                    result.append(BoundaryFace(i0: i0, i1: i1, i2: i2, tag: defaultTag))
                } else {
                    result.append(BoundaryFace(i0: i0, i1: i2, i2: i1, tag: defaultTag))
                }
            }
            return result
        }

        /// Locate the tetrahedron containing `point` and return `(tetIndex, barycentricWeights)`.
        public func locate(_ point: SIMD3<Float64>, tolerance: Float64 = 1e-9) -> (element: Int, weights: SIMD4<Float64>)? {
            guard !tetrahedra.isEmpty else { return nil }
            var bestIdx = -1
            var bestMinBary = -Float64.infinity
            var bestWeights = SIMD4<Float64>.zero

            for (idx, t) in tetrahedra.enumerated() {
                let v0 = vertices[Int(t.x)]
                let v1 = vertices[Int(t.y)]
                let v2 = vertices[Int(t.z)]
                let v3 = vertices[Int(t.w)]
                let m = simd_double3x3(v1 - v0, v2 - v0, v3 - v0)
                let det = simd_determinant(m)
                guard abs(det) > 1e-18 else { continue }
                let rhs = point - v0
                // Solve m * [w1, w2, w3]^T = rhs via Cramer's rule
                let w1 = simd.dot(rhs, simd.cross(m.columns.1, m.columns.2)) / det
                let w2 = simd.dot(m.columns.0, simd.cross(rhs, m.columns.2)) / det
                let w3 = simd.dot(m.columns.0, simd.cross(m.columns.1, rhs)) / det
                let w0 = 1.0 - w1 - w2 - w3
                let minW = min(min(w0, w1), min(w2, w3))
                if minW >= -tolerance {
                    return (idx, SIMD4(w0, w1, w2, w3))
                }
                if minW > bestMinBary {
                    bestMinBary = minW
                    bestIdx = idx
                    bestWeights = SIMD4(w0, w1, w2, w3)
                }
            }
            return bestIdx >= 0 ? (bestIdx, bestWeights) : nil
        }

        /// Structured conforming Kuhn 6-tetrahedron-per-cell mesh on axis-aligned box `[min, max]`.
        /// Boundary tags: `0: -X, 1: +X, 2: -Y, 3: +Y, 4: -Z, 5: +Z`.
        public static func box(min lo: SIMD3<Float64>,
                               max hi: SIMD3<Float64>,
                               nx: Int,
                               ny: Int,
                               nz: Int) -> Self {
            let sx = max(1, nx)
            let sy = max(1, ny)
            let sz = max(1, nz)
            var verts: Array<SIMD3<Float64>> = []
            verts.reserveCapacity((sx + 1) * (sy + 1) * (sz + 1))

            for iz in 0...sz {
                let tz = Float64(iz) / Float64(sz)
                let z = lo.z + (hi.z - lo.z) * tz
                for iy in 0...sy {
                    let ty = Float64(iy) / Float64(sy)
                    let y = lo.y + (hi.y - lo.y) * ty
                    for ix in 0...sx {
                        let tx = Float64(ix) / Float64(sx)
                        let x = lo.x + (hi.x - lo.x) * tx
                        verts.append(SIMD3(x, y, z))
                    }
                }
            }

            let strideY = UInt32(sx + 1)
            let strideZ = UInt32((sx + 1) * (sy + 1))
            @inline(__always)
            func vid(_ ix: Int, _ iy: Int, _ iz: Int) -> UInt32 {
                UInt32(iz) * strideZ + UInt32(iy) * strideY + UInt32(ix)
            }

            // Conforming Kuhn triangulation of every cube along main diagonal v000 -> v111:
            // All 6 permutations of (X, Y, Z) yield 6 positive-volume tets whose face diagonals
            // match across all neighboring cubes!
            var tets: Array<SIMD4<UInt32>> = []
            tets.reserveCapacity(sx * sy * sz * 6)
            for iz in 0..<sz {
                for iy in 0..<sy {
                    for ix in 0..<sx {
                        let v000 = vid(ix,     iy,     iz)
                        let v100 = vid(ix + 1, iy,     iz)
                        let v010 = vid(ix,     iy + 1, iz)
                        let v110 = vid(ix + 1, iy + 1, iz)
                        let v001 = vid(ix,     iy,     iz + 1)
                        let v101 = vid(ix + 1, iy,     iz + 1)
                        let v011 = vid(ix,     iy + 1, iz + 1)
                        let v111 = vid(ix + 1, iy + 1, iz + 1)

                        tets.append(SIMD4(v000, v100, v110, v111))
                        tets.append(SIMD4(v000, v110, v010, v111))
                        tets.append(SIMD4(v000, v010, v011, v111))
                        tets.append(SIMD4(v000, v011, v001, v111))
                        tets.append(SIMD4(v000, v001, v101, v111))
                        tets.append(SIMD4(v000, v101, v100, v111))
                    }
                }
            }

            // Matching face diagonals for Kuhn decomposition (every face splits along its (0,0)->(1,1) diagonal):
            var bFaces: Array<BoundaryFace> = []
            bFaces.reserveCapacity(2 * (sx * sy + sy * sz + sz * sx) * 2)

            // -Z (iz = 0, tag 4, outward -Z) & +Z (iz = sz, tag 5, outward +Z)
            for iy in 0..<sy {
                for ix in 0..<sx {
                    let a0 = vid(ix, iy, 0), b0 = vid(ix + 1, iy, 0), c0 = vid(ix + 1, iy + 1, 0), d0 = vid(ix, iy + 1, 0)
                    bFaces.append(BoundaryFace(i0: a0, i1: c0, i2: b0, tag: 4))
                    bFaces.append(BoundaryFace(i0: a0, i1: d0, i2: c0, tag: 4))

                    let a1 = vid(ix, iy, sz), b1 = vid(ix + 1, iy, sz), c1 = vid(ix + 1, iy + 1, sz), d1 = vid(ix, iy + 1, sz)
                    bFaces.append(BoundaryFace(i0: a1, i1: b1, i2: c1, tag: 5))
                    bFaces.append(BoundaryFace(i0: a1, i1: c1, i2: d1, tag: 5))
                }
            }
            // -Y (iy = 0, tag 2, outward -Y) & +Y (iy = sy, tag 3, outward +Y)
            for iz in 0..<sz {
                for ix in 0..<sx {
                    let a0 = vid(ix, 0, iz), b0 = vid(ix + 1, 0, iz), c0 = vid(ix + 1, 0, iz + 1), d0 = vid(ix, 0, iz + 1)
                    bFaces.append(BoundaryFace(i0: a0, i1: b0, i2: c0, tag: 2))
                    bFaces.append(BoundaryFace(i0: a0, i1: c0, i2: d0, tag: 2))

                    let a1 = vid(ix, sy, iz), b1 = vid(ix + 1, sy, iz), c1 = vid(ix + 1, sy, iz + 1), d1 = vid(ix, sy, iz + 1)
                    bFaces.append(BoundaryFace(i0: a1, i1: c1, i2: b1, tag: 3))
                    bFaces.append(BoundaryFace(i0: a1, i1: d1, i2: c1, tag: 3))
                }
            }
            // -X (ix = 0, tag 0, outward -X) & +X (ix = sx, tag 1, outward +X)
            for iz in 0..<sz {
                for iy in 0..<sy {
                    let a0 = vid(0, iy, iz), b0 = vid(0, iy + 1, iz), c0 = vid(0, iy + 1, iz + 1), d0 = vid(0, iy, iz + 1)
                    bFaces.append(BoundaryFace(i0: a0, i1: c0, i2: b0, tag: 0))
                    bFaces.append(BoundaryFace(i0: a0, i1: d0, i2: c0, tag: 0))

                    let a1 = vid(sx, iy, iz), b1 = vid(sx, iy + 1, iz), c1 = vid(sx, iy + 1, iz + 1), d1 = vid(sx, iy, iz + 1)
                    bFaces.append(BoundaryFace(i0: a1, i1: b1, i2: c1, tag: 1))
                    bFaces.append(BoundaryFace(i0: a1, i1: c1, i2: d1, tag: 1))
                }
            }

            return Self(vertices: verts, tetrahedra: tets, boundaryFaces: bFaces)
        }

        /// Structured conforming tetrahedral mesh on box `[min, max]` with grid spacing <= `maxEdgeLength`.
        public static func box(min lo: SIMD3<Float64>,
                               max hi: SIMD3<Float64>,
                               maxEdgeLength: Float64) -> Self {
            let size = hi - lo
            let nx = max(1, Int(ceil(size.x / max(maxEdgeLength, 1e-9))))
            let ny = max(1, Int(ceil(size.y / max(maxEdgeLength, 1e-9))))
            let nz = max(1, Int(ceil(size.z / max(maxEdgeLength, 1e-9))))
            return box(min: lo, max: hi, nx: nx, ny: ny, nz: nz)
        }

        /// Structured conforming tetrahedral mesh on box specified by center and size.
        public static func box(center: SIMD3<Float64> = .zero,
                               size: SIMD3<Float64>,
                               maxEdgeLength: Float64) -> Self {
            let half = 0.5 * size
            return box(min: center - half, max: center + half, maxEdgeLength: maxEdgeLength)
        }
    }
}

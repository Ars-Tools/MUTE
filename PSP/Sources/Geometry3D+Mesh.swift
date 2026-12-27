//
//  Geometry3D+Mesh.swift
//  MUTE — Double-precision 3D triangles, watertight mesh primitives, refinement, transforms, and OBJ loader
//
import Foundation
import simd

extension Geometry3D {
    /// Flat 3D triangle in double precision with CCW winding `(v0, v1, v2)`.
    public struct Triangle: Sendable, Hashable {
        public let v0: SIMD3<Float64>
        public let v1: SIMD3<Float64>
        public let v2: SIMD3<Float64>

        @inlinable
        public init(v0: SIMD3<Float64>, v1: SIMD3<Float64>, v2: SIMD3<Float64>) {
            self.v0 = v0
            self.v1 = v1
            self.v2 = v2
        }

        @inlinable
        public init(_ face: any Geometry3D.Face) {
            self.v0 = face.sample(at: .init(0, 0)).position
            self.v1 = face.sample(at: .init(1, 0)).position
            self.v2 = face.sample(at: .init(0, 1)).position
        }

        @inlinable
        public var centroid: SIMD3<Float64> {
            (v0 + v1 + v2) / 3.0
        }

        @inlinable
        public var area: Float64 {
            0.5 * simd.length(simd.cross(v1 - v0, v2 - v0))
        }

        @inlinable
        public var normal: SIMD3<Float64> {
            let c = simd.cross(v1 - v0, v2 - v0)
            let l = simd.length(c)
            return l > 0 ? c / l : .zero
        }

        @inlinable
        public var maxEdgeLength: Float64 {
            max(simd.distance(v0, v1), max(simd.distance(v1, v2), simd.distance(v2, v0)))
        }

        @inlinable
        public var diameter: Float64 {
            let c = centroid
            return 2.0 * max(simd.distance(v0, c), max(simd.distance(v1, c), simd.distance(v2, c)))
        }

        @inlinable
        public var reversed: Self {
            .init(v0: v0, v1: v2, v2: v1)
        }

        /// Midpoint 4-way subdivision into 4 congruent triangles preserving winding.
        public func subdivided() -> Array<Self> {
            let m01 = 0.5 * (v0 + v1)
            let m12 = 0.5 * (v1 + v2)
            let m20 = 0.5 * (v2 + v0)
            return [
                Self(v0: v0,  v1: m01, v2: m20),
                Self(v0: m01, v1: v1,  v2: m12),
                Self(v0: m20, v1: m12, v2: v2),
                Self(v0: m01, v1: m12, v2: m20),
            ]
        }

        public func refined(maxEdgeLength limit: Float64) -> Array<Self> {
            guard limit > 0, maxEdgeLength > limit else { return [self] }
            var current = [self]
            while current.contains(where: { $0.maxEdgeLength > limit }) {
                current = current.flatMap { $0.maxEdgeLength > limit ? $0.subdivided() : [$0] }
            }
            return current
        }

        @inlinable
        public func translated(by offset: SIMD3<Float64>) -> Self {
            .init(v0: v0 + offset, v1: v1 + offset, v2: v2 + offset)
        }

        @inlinable
        public func scaled(by factor: Float64) -> Self {
            .init(v0: v0 * factor, v1: v1 * factor, v2: v2 * factor)
        }

        @inlinable
        public func scaled(by factor: SIMD3<Float64>) -> Self {
            .init(v0: v0 * factor, v1: v1 * factor, v2: v2 * factor)
        }

        @inlinable
        public func transformed(by matrix: simd_double4x4) -> Self {
            func apply(_ p: SIMD3<Float64>) -> SIMD3<Float64> {
                let v = matrix * SIMD4<Float64>(p, 1.0)
                return SIMD3<Float64>(v.x, v.y, v.z)
            }
            return .init(v0: apply(v0), v1: apply(v1), v2: apply(v2))
        }
    }

    /// Indexed 3D triangular surface mesh in double precision with optional per-face tags.
    public struct Mesh: Sendable, Hashable {
        public var vertices: Array<SIMD3<Float64>>
        public var indices: Array<SIMD3<UInt32>>
        public var faceTags: Array<Int>

        @inlinable
        public init(vertices: Array<SIMD3<Float64>>,
                    indices: Array<SIMD3<UInt32>>,
                    faceTags: Array<Int>? = nil) {
            self.vertices = vertices
            self.indices = indices
            if let faceTags, faceTags.count == indices.count {
                self.faceTags = faceTags
            } else {
                self.faceTags = Array<Int>(repeating: 0, count: indices.count)
            }
        }

        public init(triangles: some Sequence<Triangle>, tag: Int = 0) {
            var verts: Array<SIMD3<Float64>> = []
            var inds: Array<SIMD3<UInt32>> = []
            for t in triangles {
                let base = UInt32(verts.count)
                verts.append(t.v0)
                verts.append(t.v1)
                verts.append(t.v2)
                inds.append(SIMD3(base, base + 1, base + 2))
            }
            self.vertices = verts
            self.indices = inds
            self.faceTags = Array<Int>(repeating: tag, count: inds.count)
        }

        public var taggedTriangles: Array<(triangle: Triangle, tag: Int)> {
            indices.enumerated().map { idx, f in
                let tri = Triangle(v0: vertices[Int(f.x)],
                                   v1: vertices[Int(f.y)],
                                   v2: vertices[Int(f.z)])
                let tag = idx < faceTags.count ? faceTags[idx] : 0
                return (tri, tag)
            }
        }

        @inlinable
        public var triangleCount: Int { indices.count }

        public var triangles: Array<Triangle> {
            indices.map { idx in
                Triangle(v0: vertices[Int(idx.x)],
                         v1: vertices[Int(idx.y)],
                         v2: vertices[Int(idx.z)])
            }
        }

        public var surfaceArea: Float64 {
            indices.reduce(0.0) { acc, idx in
                let v0 = vertices[Int(idx.x)]
                let v1 = vertices[Int(idx.y)]
                let v2 = vertices[Int(idx.z)]
                return acc + 0.5 * simd.length(simd.cross(v1 - v0, v2 - v0))
            }
        }

        public var maxEdgeLength: Float64 {
            indices.reduce(0.0) { acc, idx in
                let v0 = vertices[Int(idx.x)]
                let v1 = vertices[Int(idx.y)]
                let v2 = vertices[Int(idx.z)]
                return max(acc, max(simd.distance(v0, v1), max(simd.distance(v1, v2), simd.distance(v2, v0))))
            }
        }

        public var boundingBox: (min: SIMD3<Float64>, max: SIMD3<Float64>) {
            guard let first = vertices.first else { return (.zero, .zero) }
            var lo = first
            var hi = first
            for v in vertices.dropFirst() {
                lo = simd.min(lo, v)
                hi = simd.max(hi, v)
            }
            return (lo, hi)
        }

        public var centroid: SIMD3<Float64> {
            var areaSum = 0.0
            var weighted = SIMD3<Float64>.zero
            for idx in indices {
                let v0 = vertices[Int(idx.x)]
                let v1 = vertices[Int(idx.y)]
                let v2 = vertices[Int(idx.z)]
                let a = 0.5 * simd.length(simd.cross(v1 - v0, v2 - v0))
                weighted += ((v0 + v1 + v2) / 3.0) * a
                areaSum += a
            }
            return areaSum > 0 ? weighted / areaSum : .zero
        }

        /// Reverse triangle winding (flips all element normals).
        public var reversed: Self {
            Self(vertices: vertices,
                 indices: indices.map { SIMD3($0.x, $0.z, $0.y) },
                 faceTags: faceTags)
        }

        /// Uniform midpoint 4-way subdivision preserving shared vertices (watertight) and face tags.
        public func subdivided(levels: Int = 1) -> Self {
            guard levels > 0 else { return self }
            var verts = vertices
            var faces = indices
            var tags = faceTags.count == indices.count ? faceTags : Array<Int>(repeating: 0, count: indices.count)
            for _ in 0..<levels {
                var cache: Dictionary<UInt64, UInt32> = [:]
                func midpoint(_ a: UInt32, _ b: UInt32) -> UInt32 {
                    let lo = UInt64(min(a, b))
                    let hi = UInt64(max(a, b))
                    let key = (lo << 32) | hi
                    if let cached = cache[key] { return cached }
                    let idx = UInt32(verts.count)
                    verts.append(0.5 * (verts[Int(a)] + verts[Int(b)]))
                    cache[key] = idx
                    return idx
                }

                var next: Array<SIMD3<UInt32>> = []
                var nextTags: Array<Int> = []
                next.reserveCapacity(faces.count * 4)
                nextTags.reserveCapacity(faces.count * 4)
                for (fIdx, f) in faces.enumerated() {
                    let t = tags[fIdx]
                    let m01 = midpoint(f.x, f.y)
                    let m12 = midpoint(f.y, f.z)
                    let m20 = midpoint(f.z, f.x)
                    next.append(SIMD3(f.x, m01, m20))
                    next.append(SIMD3(m01, f.y, m12))
                    next.append(SIMD3(m20, m12, f.z))
                    next.append(SIMD3(m01, m12, m20))
                    nextTags.append(t); nextTags.append(t); nextTags.append(t); nextTags.append(t)
                }
                faces = next
                tags = nextTags
            }
            return Self(vertices: verts, indices: faces, faceTags: tags)
        }

        /// Subdivide uniformly until `maxEdgeLength <= limit` (watertight).
        public func refined(maxEdgeLength limit: Float64) -> Self {
            guard limit > 0 else { return self }
            var mesh = self
            while mesh.maxEdgeLength > limit {
                mesh = mesh.subdivided(levels: 1)
            }
            return mesh
        }

        public func translated(by offset: SIMD3<Float64>) -> Self {
            Self(vertices: vertices.map { $0 + offset }, indices: indices, faceTags: faceTags)
        }

        public func scaled(by factor: Float64) -> Self {
            let flipped = factor < 0
            let nextIndices = flipped ? indices.map { SIMD3($0.x, $0.z, $0.y) } : indices
            return Self(vertices: vertices.map { $0 * factor }, indices: nextIndices, faceTags: faceTags)
        }

        public func scaled(by factor: SIMD3<Float64>) -> Self {
            let det = factor.x * factor.y * factor.z
            let nextIndices = det < 0 ? indices.map { SIMD3($0.x, $0.z, $0.y) } : indices
            return Self(vertices: vertices.map { $0 * factor }, indices: nextIndices, faceTags: faceTags)
        }

        /// Rotate around a unit (or non-zero) axis by `radians` using Rodrigues' rotation formula.
        public func rotated(angle radians: Float64, axis: SIMD3<Float64>) -> Self {
            let axisLen = simd.length(axis)
            guard axisLen > 1e-15 else { return self }
            let u = axis / axisLen
            let c = cos(radians)
            let s = sin(radians)
            let oneMinusC = 1.0 - c
            return Self(vertices: vertices.map { v in
                v * c + simd.cross(u, v) * s + u * (simd.dot(u, v) * oneMinusC)
            }, indices: indices, faceTags: faceTags)
        }

        public func transformed(by matrix: simd_double4x4) -> Self {
            let upper3 = simd_double3x3(
                SIMD3(matrix.columns.0.x, matrix.columns.0.y, matrix.columns.0.z),
                SIMD3(matrix.columns.1.x, matrix.columns.1.y, matrix.columns.1.z),
                SIMD3(matrix.columns.2.x, matrix.columns.2.y, matrix.columns.2.z)
            )
            let flipped = simd_determinant(upper3) < 0
            let nextIndices = flipped ? indices.map { SIMD3($0.x, $0.z, $0.y) } : indices
            let nextVerts = vertices.map { p -> SIMD3<Float64> in
                let r = matrix * SIMD4<Float64>(p, 1.0)
                return SIMD3<Float64>(r.x, r.y, r.z)
            }
            return Self(vertices: nextVerts, indices: nextIndices, faceTags: faceTags)
        }

        public func merging(_ other: Self) -> Self {
            Self.merged([self, other])
        }

        public static func merged(_ meshes: Array<Self>) -> Self {
            var verts: Array<SIMD3<Float64>> = []
            var inds: Array<SIMD3<UInt32>> = []
            var tags: Array<Int> = []
            verts.reserveCapacity(meshes.reduce(0) { $0 + $1.vertices.count })
            inds.reserveCapacity(meshes.reduce(0) { $0 + $1.indices.count })
            tags.reserveCapacity(meshes.reduce(0) { $0 + $1.indices.count })
            for m in meshes {
                let base = UInt32(verts.count)
                verts.append(contentsOf: m.vertices)
                for (i, f) in m.indices.enumerated() {
                    inds.append(SIMD3(f.x + base, f.y + base, f.z + base))
                    tags.append(i < m.faceTags.count ? m.faceTags[i] : 0)
                }
            }
            return Self(vertices: verts, indices: inds, faceTags: tags)
        }
    }
}

extension Geometry3D.Triangle: Geometry3D.Face {
    @inlinable
    public func sample(at ξ: SIMD2<Float64>) -> Geometry3D.Sample {
        let u = v1 - v0
        let v = v2 - v0
        return .init(position: v0 + u * ξ.x + v * ξ.y,
                     tangentU: u,
                     tangentV: v,
                     accelerationUU: .zero,
                     accelerationUV: .zero,
                     accelerationVV: .zero)
    }
}

// MARK: - 3D Mesh Primitives (Consistent Outward-Facing CCW Normals)

extension Geometry3D.Mesh {
    /// Subdivided flat rectangular quad `origin + u*s + v*t`, `(s, t) in [0, 1]^2`.
    /// Normal points along `normalize(cross(u, v))`.
    public static func quad(origin: SIMD3<Float64>,
                            u: SIMD3<Float64>,
                            v: SIMD3<Float64>,
                            nu: Int = 1,
                            nv: Int = 1,
                            tag: Int = 0) -> Self {
        let su = max(1, nu)
        let sv = max(1, nv)
        var verts: Array<SIMD3<Float64>> = []
        verts.reserveCapacity((su + 1) * (sv + 1))
        for iy in 0...sv {
            let tv = Float64(iy) / Float64(sv)
            for ix in 0...su {
                let tu = Float64(ix) / Float64(su)
                verts.append(origin + u * tu + v * tv)
            }
        }
        var inds: Array<SIMD3<UInt32>> = []
        inds.reserveCapacity(su * sv * 2)
        let rowStride = UInt32(su + 1)
        for iy in 0..<sv {
            for ix in 0..<su {
                let p00 = UInt32(iy) * rowStride + UInt32(ix)
                let p10 = p00 + 1
                let p01 = p00 + rowStride
                let p11 = p01 + 1
                inds.append(SIMD3(p00, p10, p11))
                inds.append(SIMD3(p00, p11, p01))
            }
        }
        return Self(vertices: verts, indices: inds, faceTags: Array<Int>(repeating: tag, count: inds.count))
    }

    /// Closed axis-aligned box `[min, max]` with outward-facing normals.
    /// Face tags match `Geometry3D.TetrahedralMesh.box` (`0: -X, 1: +X, 2: -Y, 3: +Y, 4: -Z, 5: +Z`).
    /// Useful for thick walls, baffles, cabinets, or rooms.
    public static func box(min lo: SIMD3<Float64>,
                           max hi: SIMD3<Float64>,
                           maxEdgeLength: Float64? = nil) -> Self {
        let size = hi - lo
        let nx = maxEdgeLength.map { max(1, Int(ceil(size.x / max($0, 1e-9)))) } ?? 1
        let ny = maxEdgeLength.map { max(1, Int(ceil(size.y / max($0, 1e-9)))) } ?? 1
        let nz = maxEdgeLength.map { max(1, Int(ceil(size.z / max($0, 1e-9)))) } ?? 1

        let dx = SIMD3<Float64>(size.x, 0, 0)
        let dy = SIMD3<Float64>(0, size.y, 0)
        let dz = SIMD3<Float64>(0, 0, size.z)

        let faces = [
            quad(origin: SIMD3(lo.x, lo.y, hi.z), u:  dx, v:  dy, nu: nx, nv: ny, tag: 5), // +Z (ceiling)
            quad(origin: SIMD3(hi.x, lo.y, lo.z), u: -dx, v:  dy, nu: nx, nv: ny, tag: 4), // -Z (floor)
            quad(origin: SIMD3(hi.x, lo.y, hi.z), u: -dz, v:  dy, nu: nz, nv: ny, tag: 1), // +X
            quad(origin: SIMD3(lo.x, lo.y, lo.z), u:  dz, v:  dy, nu: nz, nv: ny, tag: 0), // -X
            quad(origin: SIMD3(lo.x, hi.y, hi.z), u:  dx, v: -dz, nu: nx, nv: nz, tag: 3), // +Y
            quad(origin: SIMD3(lo.x, lo.y, lo.z), u:  dx, v:  dz, nu: nx, nv: nz, tag: 2), // -Y
        ]
        return Self.merged(faces)
    }

    /// Closed axis-aligned box specified by center and size (outward-facing normals).
    public static func box(center: SIMD3<Float64> = .zero,
                           size: SIMD3<Float64>,
                           maxEdgeLength: Float64? = nil) -> Self {
        let half = 0.5 * size
        return box(min: center - half, max: center + half, maxEdgeLength: maxEdgeLength)
    }

    /// Closed geodesic icosphere with outward-facing normals.
    /// When `equalArea` is true, scales vertex radius slightly so total mesh area equals `4 * pi * radius^2`.
    public static func sphere(center: SIMD3<Float64> = .zero,
                              radius: Float64,
                              subdivisions: Int = 2,
                              equalArea: Bool = true) -> Self {
        let phi = (1.0 + sqrt(5.0)) * 0.5
        var verts: Array<SIMD3<Float64>> = [
            SIMD3(-1,  phi, 0), SIMD3( 1,  phi, 0), SIMD3(-1, -phi, 0), SIMD3( 1, -phi, 0),
            SIMD3( 0, -1,  phi), SIMD3( 0,  1,  phi), SIMD3( 0, -1, -phi), SIMD3( 0,  1, -phi),
            SIMD3( phi, 0, -1), SIMD3( phi, 0,  1), SIMD3(-phi, 0, -1), SIMD3(-phi, 0,  1),
        ].map { simd.normalize($0) }

        var faces: Array<SIMD3<UInt32>> = [
            SIMD3(0, 11, 5), SIMD3(0, 5, 1), SIMD3(0, 1, 7), SIMD3(0, 7, 10), SIMD3(0, 10, 11),
            SIMD3(1, 5, 9), SIMD3(5, 11, 4), SIMD3(11, 10, 2), SIMD3(10, 7, 6), SIMD3(7, 1, 8),
            SIMD3(3, 9, 4), SIMD3(3, 4, 2), SIMD3(3, 2, 6), SIMD3(3, 6, 8), SIMD3(3, 8, 9),
            SIMD3(4, 9, 5), SIMD3(2, 4, 11), SIMD3(6, 2, 10), SIMD3(8, 6, 7), SIMD3(9, 8, 1),
        ]

        for _ in 0..<max(0, subdivisions) {
            var cache: Dictionary<UInt64, UInt32> = [:]
            func midpoint(_ a: UInt32, _ b: UInt32) -> UInt32 {
                let lo = UInt64(min(a, b))
                let hi = UInt64(max(a, b))
                let key = (lo << 32) | hi
                if let cached = cache[key] { return cached }
                let idx = UInt32(verts.count)
                verts.append(simd.normalize(verts[Int(a)] + verts[Int(b)]))
                cache[key] = idx
                return idx
            }

            var next: Array<SIMD3<UInt32>> = []
            next.reserveCapacity(faces.count * 4)
            for f in faces {
                let m01 = midpoint(f.x, f.y)
                let m12 = midpoint(f.y, f.z)
                let m20 = midpoint(f.z, f.x)
                next.append(SIMD3(f.x, m01, m20))
                next.append(SIMD3(f.y, m12, m01))
                next.append(SIMD3(f.z, m20, m12))
                next.append(SIMD3(m01, m12, m20))
            }
            faces = next
        }

        var rScale = radius
        if equalArea {
            let unitArea = faces.reduce(0.0) { acc, f in
                let v0 = verts[Int(f.x)]
                let v1 = verts[Int(f.y)]
                let v2 = verts[Int(f.z)]
                return acc + 0.5 * simd.length(simd.cross(v1 - v0, v2 - v0))
            }
            if unitArea > 0 {
                rScale = radius * sqrt((4.0 * .pi) / unitArea)
            }
        }
        return Self(vertices: verts.map { $0 * rScale + center }, indices: faces)
    }

    /// Closed geodesic icosphere refined until edge length <= `maxEdgeLength`.
    public static func sphere(center: SIMD3<Float64> = .zero,
                              radius: Float64,
                              maxEdgeLength: Float64,
                              equalArea: Bool = true) -> Self {
        // Base icosahedron edge length on unit sphere is ~1.05146; each subdivision halves edge length.
        let baseEdge = 1.0514622242382672 * radius
        let ratio = max(1.0, baseEdge / max(maxEdgeLength, 1e-9))
        let levels = max(0, Int(ceil(log2(ratio))))
        return sphere(center: center, radius: radius, subdivisions: levels, equalArea: equalArea)
    }

    /// Closed (or open) cylinder aligned along the Z axis, centered at `center`, with outward normals.
    public static func cylinder(center: SIMD3<Float64> = .zero,
                                radius: Float64,
                                height: Float64,
                                radialSegments: Int = 24,
                                heightSegments: Int = 4,
                                capped: Bool = true) -> Self {
        let nr = max(3, radialSegments)
        let nh = max(1, heightSegments)
        let zLo = center.z - 0.5 * height
        let zHi = center.z + 0.5 * height

        var verts: Array<SIMD3<Float64>> = []
        var inds: Array<SIMD3<UInt32>> = []
        var tags: Array<Int> = []

        // Side rings: (nh + 1) rings of nr vertices
        for iz in 0...nh {
            let tz = Float64(iz) / Float64(nh)
            let z = zLo + (zHi - zLo) * tz
            for ir in 0..<nr {
                let th = 2.0 * .pi * Float64(ir) / Float64(nr)
                verts.append(SIMD3(center.x + radius * cos(th),
                                   center.y + radius * sin(th),
                                   z))
            }
        }

        for iz in 0..<nh {
            let row0 = UInt32(iz * nr)
            let row1 = UInt32((iz + 1) * nr)
            for ir in 0..<nr {
                let next = UInt32((ir + 1) % nr)
                let curr = UInt32(ir)
                let a = row0 + curr
                let b = row0 + next
                let c = row1 + next
                let d = row1 + curr
                inds.append(SIMD3(a, b, c)); tags.append(0)
                inds.append(SIMD3(a, c, d)); tags.append(0)
            }
        }

        if capped {
            let bottomCenter = UInt32(verts.count)
            verts.append(SIMD3(center.x, center.y, zLo))
            let topCenter = UInt32(verts.count)
            verts.append(SIMD3(center.x, center.y, zHi))

            let bottomRing: UInt32 = 0
            let topRing = UInt32(nh * nr)
            for ir in 0..<nr {
                let curr = UInt32(ir)
                let next = UInt32((ir + 1) % nr)
                // Bottom cap (-Z normal, tag 1)
                inds.append(SIMD3(bottomCenter, bottomRing + next, bottomRing + curr)); tags.append(1)
                // Top cap (+Z normal, tag 2)
                inds.append(SIMD3(topCenter, topRing + curr, topRing + next)); tags.append(2)
            }
        }

        return Self(vertices: verts, indices: inds, faceTags: tags)
    }

    /// Closed (or open) cylinder along Z axis with edge lengths approximately <= `maxEdgeLength`.
    public static func cylinder(center: SIMD3<Float64> = .zero,
                                radius: Float64,
                                height: Float64,
                                maxEdgeLength: Float64,
                                capped: Bool = true) -> Self {
        let nr = max(8, Int(ceil(2.0 * .pi * radius / max(maxEdgeLength, 1e-9))))
        let nh = max(1, Int(ceil(height / max(maxEdgeLength, 1e-9))))
        return cylinder(center: center, radius: radius, height: height,
                        radialSegments: nr, heightSegments: nh, capped: capped)
    }

    // MARK: - Wavefront OBJ Loader

    public enum OBJError: Swift.Error, Sendable {
        case invalidIndex(String)
        case emptyMesh
    }

    /// Parse a Wavefront `.obj` string (supports `v`, `f` with `v`, `v/vt`, `v//vn`, `v/vt/vn`, negative indices, n-gons).
    public static func parseOBJ(_ text: String) throws -> Self {
        var verts: Array<SIMD3<Float64>> = []
        var inds: Array<SIMD3<UInt32>> = []

        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }

            let parts = line.split(whereSeparator: \.isWhitespace)
            guard let head = parts.first else { continue }

            if head == "v", parts.count >= 4,
               let x = Float64(parts[1]),
               let y = Float64(parts[2]),
               let z = Float64(parts[3]) {
                verts.append(SIMD3(x, y, z))
            } else if head == "f", parts.count >= 4 {
                var faceIndices: Array<UInt32> = []
                faceIndices.reserveCapacity(parts.count - 1)
                for token in parts.dropFirst() {
                    let vToken = token.split(separator: "/", omittingEmptySubsequences: false).first ?? token
                    guard let rawIdx = Int(vToken), rawIdx != 0 else {
                        throw OBJError.invalidIndex(String(token))
                    }
                    let resolved = rawIdx > 0 ? (rawIdx - 1) : (verts.count + rawIdx)
                    guard resolved >= 0, resolved < verts.count else {
                        throw OBJError.invalidIndex(String(token))
                    }
                    faceIndices.append(UInt32(resolved))
                }
                // Fan triangulation for triangles and convex n-gons
                for k in 1..<(faceIndices.count - 1) {
                    inds.append(SIMD3(faceIndices[0], faceIndices[k], faceIndices[k + 1]))
                }
            }
        }

        guard !inds.isEmpty else { throw OBJError.emptyMesh }
        return Self(vertices: verts, indices: inds)
    }

    /// Load a Wavefront `.obj` mesh from disk.
    public static func loadOBJ(from url: URL) throws -> Self {
        let content = try String(contentsOf: url, encoding: .utf8)
        return try parseOBJ(content)
    }

    // MARK: - 3D Spatial Receiver Grids & Slices

    /// 3D regular grid of receiver points (x fastest, then y, then z).
    public static func grid(x: ClosedRange<Float64>, nx: Int,
                            y: ClosedRange<Float64>, ny: Int,
                            z: ClosedRange<Float64>, nz: Int) -> Array<SIMD3<Float64>> {
        guard nx > 0, ny > 0, nz > 0 else { return [] }
        var pts: Array<SIMD3<Float64>> = []
        pts.reserveCapacity(nx * ny * nz)
        for iz in 0..<nz {
            let tz = nz > 1 ? Float64(iz) / Float64(nz - 1) : 0.5
            let pz = z.lowerBound + (z.upperBound - z.lowerBound) * tz
            for iy in 0..<ny {
                let ty = ny > 1 ? Float64(iy) / Float64(ny - 1) : 0.5
                let py = y.lowerBound + (y.upperBound - y.lowerBound) * ty
                for ix in 0..<nx {
                    let tx = nx > 1 ? Float64(ix) / Float64(nx - 1) : 0.5
                    let px = x.lowerBound + (x.upperBound - x.lowerBound) * tx
                    pts.append(SIMD3(px, py, pz))
                }
            }
        }
        return pts
    }

    /// 2D horizontal slice in the XY plane at constant `z`.
    public static func sliceXY(x: ClosedRange<Float64>, nx: Int,
                               y: ClosedRange<Float64>, ny: Int,
                               z: Float64 = 0) -> Array<SIMD3<Float64>> {
        grid(x: x, nx: nx, y: y, ny: ny, z: z...z, nz: 1)
    }

    /// 2D vertical slice in the XZ plane at constant `y`.
    public static func sliceXZ(x: ClosedRange<Float64>, nx: Int,
                               z: ClosedRange<Float64>, nz: Int,
                               y: Float64 = 0) -> Array<SIMD3<Float64>> {
        grid(x: x, nx: nx, y: y...y, ny: 1, z: z, nz: nz)
    }

    /// 2D vertical slice in the YZ plane at constant `x`.
    public static func sliceYZ(y: ClosedRange<Float64>, ny: Int,
                               z: ClosedRange<Float64>, nz: Int,
                               x: Float64 = 0) -> Array<SIMD3<Float64>> {
        grid(x: x...x, nx: 1, y: y, ny: ny, z: z, nz: nz)
    }
}

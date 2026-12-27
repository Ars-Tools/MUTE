//
//  Geometry3D+Design.swift
//  MUTE — High-level 3D Geometry Design Tools for BEM & FEM
//         Includes room/box/sphere/ellipsoid/cylinder/L-shaped/extruded-floorplan meshing,
//         arbitrary parametric surfaces, thin circular disks, and FEM<->BEM bridges.
//
import Foundation
import simd

// MARK: - 3D Standard Face Tag Constants

extension Geometry3D {
    /// Standard boundary face tag indices for axis-aligned boxes & shoebox rooms
    /// (shared consistently between `Geometry3D.Mesh.box` and `Geometry3D.TetrahedralMesh.box`).
    public enum BoxFace {
        public static let minX    = 0
        public static let maxX    = 1
        public static let minY    = 2
        public static let maxY    = 3
        public static let minZ    = 4
        public static let maxZ    = 5
        public static let floor   = minZ
        public static let ceiling = maxZ
    }
}

// MARK: - 3D Surface Mesh Design Builders (`Geometry3D.Mesh`)

extension Geometry3D.Mesh {
    /// Closed axis-aligned box specified by `origin` (min corner) and `size = (width, depth, height)`
    /// with edge length <= `maxEdgeLength`. Face tags follow `Geometry3D.BoxFace`.
    public static func box(origin: SIMD3<Float64>,
                           size: SIMD3<Float64>,
                           maxEdgeLength: Float64? = nil) -> Self {
        box(min: origin, max: origin + size, maxEdgeLength: maxEdgeLength)
    }

    /// Subdivided flat rectangular quad `origin + u*s + v*t` with edge length <= `maxEdgeLength`.
    public static func quad(origin: SIMD3<Float64>,
                            u: SIMD3<Float64>,
                            v: SIMD3<Float64>,
                            maxEdgeLength: Float64,
                            tag: Int = 0) -> Self {
        let h = max(maxEdgeLength, 1e-9)
        let nu = max(1, Int(ceil(simd.length(u) / h)))
        let nv = max(1, Int(ceil(simd.length(v) / h)))
        return quad(origin: origin, u: u, v: v, nu: nu, nv: nv, tag: tag)
    }

    /// Flat circular disk in 3D space (e.g. speaker diaphragm, circular thin baffle for Indirect BEM)
    /// centered at `center`, oriented along `normal`, with element size <= `maxEdgeLength`.
    public static func disk(center: SIMD3<Float64> = .zero,
                            normal: SIMD3<Float64> = SIMD3(0, 0, 1),
                            radius: Float64,
                            maxEdgeLength: Float64,
                            tag: Int = 0) -> Self {
        let n = simd.length_squared(normal) > 1e-24 ? simd.normalize(normal) : SIMD3<Float64>(0, 0, 1)
        let ref: SIMD3<Float64> = abs(n.z) < 0.9 ? SIMD3(0, 0, 1) : SIMD3(1, 0, 0)
        let u = simd.normalize(simd.cross(ref, n))
        let v = simd.cross(n, u)

        let disk2D = Geometry2D.Triangulation.disk(center: .zero, radius: radius, maxEdgeLength: maxEdgeLength)
        let verts3D = disk2D.vertices.map { p in center + u * p.x + v * p.y }
        return Self(vertices: verts3D,
                    indices: disk2D.triangles,
                    faceTags: Array<Int>(repeating: tag, count: disk2D.triangles.count))
    }

    /// UV latitude-longitude sphere with arbitrary `rings` (polar) and `sectors` (azimuthal) resolution.
    public static func uvSphere(center: SIMD3<Float64> = .zero,
                                radius: Float64,
                                rings: Int = 16,
                                sectors: Int = 32,
                                tag: Int = 0) -> Self {
        let nr = max(3, rings)
        let ns = max(4, sectors)
        var verts: Array<SIMD3<Float64>> = []
        verts.reserveCapacity(2 + (nr - 1) * ns)

        let southPole = UInt32(0)
        verts.append(center + SIMD3(0, 0, -radius))
        for ir in 1..<nr {
            let phi = -.pi * 0.5 + .pi * Float64(ir) / Float64(nr)
            let cp = cos(phi)
            let sp = sin(phi)
            for isec in 0..<ns {
                let th = 2.0 * .pi * Float64(isec) / Float64(ns)
                verts.append(center + SIMD3(radius * cp * cos(th), radius * cp * sin(th), radius * sp))
            }
        }
        let northPole = UInt32(verts.count)
        verts.append(center + SIMD3(0, 0, radius))

        var inds: Array<SIMD3<UInt32>> = []
        inds.reserveCapacity(2 * ns + (nr - 2) * ns * 2)

        // South cap (outward -Z)
        for isec in 0..<ns {
            let a = UInt32(1 + isec)
            let b = UInt32(1 + (isec + 1) % ns)
            inds.append(SIMD3(southPole, b, a))
        }
        // Middle bands
        for ir in 0..<(nr - 2) {
            let row0 = UInt32(1 + ir * ns)
            let row1 = UInt32(1 + (ir + 1) * ns)
            for isec in 0..<ns {
                let c = UInt32(isec)
                let nxt = UInt32((isec + 1) % ns)
                inds.append(SIMD3(row0 + c, row0 + nxt, row1 + nxt))
                inds.append(SIMD3(row0 + c, row1 + nxt, row1 + c))
            }
        }
        // North cap (outward +Z)
        let topRow = UInt32(1 + (nr - 2) * ns)
        for isec in 0..<ns {
            let a = topRow + UInt32(isec)
            let b = topRow + UInt32((isec + 1) % ns)
            inds.append(SIMD3(a, b, northPole))
        }

        return Self(vertices: verts, indices: inds, faceTags: Array<Int>(repeating: tag, count: inds.count))
    }

    /// UV sphere with edge length <= `maxEdgeLength`.
    public static func uvSphere(center: SIMD3<Float64> = .zero,
                                radius: Float64,
                                maxEdgeLength: Float64,
                                tag: Int = 0) -> Self {
        let h = max(maxEdgeLength, 1e-9)
        let sectors = max(8, Int(ceil(2.0 * .pi * radius / h)))
        let rings = max(4, Int(ceil(.pi * radius / h)))
        return uvSphere(center: center, radius: radius, rings: rings, sectors: sectors, tag: tag)
    }

    /// Closed ellipsoid centered at `center` with semi-axes `radii = (rx, ry, rz)` and edge length <= `maxEdgeLength`.
    public static func ellipsoid(center: SIMD3<Float64> = .zero,
                                 radii: SIMD3<Float64>,
                                 maxEdgeLength: Float64,
                                 tag: Int = 0) -> Self {
        let maxR = max(abs(radii.x), max(abs(radii.y), abs(radii.z)))
        let unit = sphere(center: .zero, radius: 1.0, maxEdgeLength: maxEdgeLength / max(maxR, 1e-9), equalArea: false)
        let verts = unit.vertices.map { v in center + v * radii }
        let det = radii.x * radii.y * radii.z
        let inds = det < 0 ? unit.indices.map { SIMD3($0.x, $0.z, $0.y) } : unit.indices
        return Self(vertices: verts, indices: inds, faceTags: Array<Int>(repeating: tag, count: inds.count))
    }

    /// Tessellate any parametric 3D surface `(u, v) -> SIMD3<Float64>` into a conforming triangle mesh.
    /// Set `wrapU` / `wrapV` to `true` for periodic coordinates (e.g. cylinder, horn, torus).
    public static func parametric(uRange: ClosedRange<Float64> = 0...1,
                                  vRange: ClosedRange<Float64> = 0...1,
                                  nu: Int,
                                  nv: Int,
                                  wrapU: Bool = false,
                                  wrapV: Bool = false,
                                  tag: Int = 0,
                                  surface: (Float64, Float64) -> SIMD3<Float64>) -> Self {
        let su = max(1, nu)
        let sv = max(1, nv)
        let countU = wrapU ? su : (su + 1)
        let countV = wrapV ? sv : (sv + 1)

        var verts: Array<SIMD3<Float64>> = []
        verts.reserveCapacity(countU * countV)
        let u0 = uRange.lowerBound, uSpan = uRange.upperBound - u0
        let v0 = vRange.lowerBound, vSpan = vRange.upperBound - v0

        for iv in 0..<countV {
            let v = v0 + vSpan * (Float64(iv) / Float64(sv))
            for iu in 0..<countU {
                let u = u0 + uSpan * (Float64(iu) / Float64(su))
                verts.append(surface(u, v))
            }
        }

        @inline(__always)
        func vid(_ iu: Int, _ iv: Int) -> UInt32 {
            let wu = wrapU ? (iu % su) : iu
            let wv = wrapV ? (iv % sv) : iv
            return UInt32(wv * countU + wu)
        }

        var inds: Array<SIMD3<UInt32>> = []
        inds.reserveCapacity(su * sv * 2)
        for iv in 0..<sv {
            for iu in 0..<su {
                let p00 = vid(iu,     iv)
                let p10 = vid(iu + 1, iv)
                let p01 = vid(iu,     iv + 1)
                let p11 = vid(iu + 1, iv + 1)
                // Skip degenerate polar triangles if two corners coincide
                if p00 != p10 && p10 != p11 && p11 != p00 {
                    let vA = verts[Int(p00)], vB = verts[Int(p10)], vC = verts[Int(p11)]
                    if simd.length_squared(simd.cross(vB - vA, vC - vA)) > 1e-24 {
                        inds.append(SIMD3(p00, p10, p11))
                    }
                }
                if p00 != p11 && p11 != p01 && p01 != p00 {
                    let vA = verts[Int(p00)], vB = verts[Int(p11)], vC = verts[Int(p01)]
                    if simd.length_squared(simd.cross(vB - vA, vC - vA)) > 1e-24 {
                        inds.append(SIMD3(p00, p11, p01))
                    }
                }
            }
        }
        return Self(vertices: verts, indices: inds, faceTags: Array<Int>(repeating: tag, count: inds.count))
    }

    /// Extrude a 2D floorplan (`Geometry2D.Triangulation`) into a closed watertight 3D surface mesh (for BEM).
    /// - Wall faces inherit `BoundaryEdge.tag` from the 2D floorplan.
    /// - Floor (`zBottom`) gets tag `floorTag` (default: `maxWallTag + 1`).
    /// - Ceiling (`zTop`) gets tag `ceilingTag` (default: `maxWallTag + 2`).
    public static func extrude(_ floorPlan: Geometry2D.Triangulation,
                               zBottom: (SIMD2<Float64>) -> Float64,
                               zTop: (SIMD2<Float64>) -> Float64,
                               maxEdgeLength: Float64,
                               floorTag: Int? = nil,
                               ceilingTag: Int? = nil) -> Self {
        let tet = Geometry3D.TetrahedralMesh.extrude(floorPlan,
                                                     zBottom: zBottom,
                                                     zTop: zTop,
                                                     maxEdgeLength: maxEdgeLength,
                                                     floorTag: floorTag,
                                                     ceilingTag: ceilingTag)
        return tet.boundaryMesh
    }

    /// Extrude a 2D floorplan (`Geometry2D.Triangulation`) uniformly from `z0` to `z0 + height` into a closed 3D surface mesh.
    public static func extrude(_ floorPlan: Geometry2D.Triangulation,
                               height: Float64,
                               z0: Float64 = 0,
                               maxEdgeLength: Float64,
                               floorTag: Int? = nil,
                               ceilingTag: Int? = nil) -> Self {
        extrude(floorPlan,
                zBottom: { _ in z0 },
                zTop: { _ in z0 + height },
                maxEdgeLength: maxEdgeLength,
                floorTag: floorTag,
                ceilingTag: ceilingTag)
    }

    /// Extrude a 2D polygon (with optional interior holes/pillars) directly into a closed 3D room surface mesh.
    public static func extrude(polygon outer: Array<SIMD2<Float64>>,
                               holes: Array<Array<SIMD2<Float64>>> = [],
                               height: Float64,
                               z0: Float64 = 0,
                               maxEdgeLength: Float64) -> Self {
        let floorPlan = Geometry2D.Triangulation.polygon(outer, holes: holes, maxEdgeLength: maxEdgeLength)
        return extrude(floorPlan, height: height, z0: z0, maxEdgeLength: maxEdgeLength)
    }

    /// Closed L-shaped 3D room surface mesh (for BEM) matching `TetrahedralMesh.lShapedRoom` tags.
    public static func lShapedRoom(width: Float64,
                                   depth: Float64,
                                   cutoutWidth: Float64,
                                   cutoutDepth: Float64,
                                   height: Float64,
                                   origin: SIMD3<Float64> = .zero,
                                   maxEdgeLength: Float64) -> Self {
        let floor = Geometry2D.Triangulation.lShapedRoom(
            width: width, depth: depth,
            cutoutWidth: cutoutWidth, cutoutDepth: cutoutDepth,
            origin: SIMD2(origin.x, origin.y),
            maxEdgeLength: maxEdgeLength
        )
        return extrude(floor, height: height, z0: origin.z, maxEdgeLength: maxEdgeLength)
    }
}

// MARK: - 3D Volumetric Design Builders (`Geometry3D.TetrahedralMesh`)

extension Geometry3D.TetrahedralMesh {
    /// Extract a compacted, watertight `Geometry3D.Mesh` from this tetrahedral mesh's boundary faces,
    /// preserving outward normals and all `BoundaryFace.tag` values — directly consumable by `BEM.Direct` / `BEM.Indirect`.
    public var boundaryMesh: Geometry3D.Mesh {
        var remap: Dictionary<UInt32, UInt32> = [:]
        remap.reserveCapacity(boundaryFaces.count)
        var bVerts: Array<SIMD3<Float64>> = []
        var bInds: Array<SIMD3<UInt32>> = []
        var bTags: Array<Int> = []
        bInds.reserveCapacity(boundaryFaces.count)
        bTags.reserveCapacity(boundaryFaces.count)

        @inline(__always)
        func mapVertex(_ oldIdx: UInt32) -> UInt32 {
            if let existing = remap[oldIdx] { return existing }
            let newIdx = UInt32(bVerts.count)
            bVerts.append(vertices[Int(oldIdx)])
            remap[oldIdx] = newIdx
            return newIdx
        }

        for f in boundaryFaces {
            let i0 = mapVertex(f.i0)
            let i1 = mapVertex(f.i1)
            let i2 = mapVertex(f.i2)
            bInds.append(SIMD3(i0, i1, i2))
            bTags.append(f.tag)
        }
        return Geometry3D.Mesh(vertices: bVerts, indices: bInds, faceTags: bTags)
    }

    public func translated(by offset: SIMD3<Float64>) -> Self {
        Self(vertices: vertices.map { $0 + offset },
             tetrahedra: tetrahedra,
             boundaryFaces: boundaryFaces)
    }

    public func scaled(by factor: Float64) -> Self {
        let sVerts = vertices.map { $0 * factor }
        if factor < 0 {
            return Self(vertices: sVerts,
                        tetrahedra: tetrahedra.map { SIMD4($0.x, $0.z, $0.y, $0.w) },
                        boundaryFaces: boundaryFaces.map { .init(i0: $0.i0, i1: $0.i2, i2: $0.i1, tag: $0.tag) })
        }
        return Self(vertices: sVerts, tetrahedra: tetrahedra, boundaryFaces: boundaryFaces)
    }

    public func scaled(by factor: SIMD3<Float64>) -> Self {
        let sVerts = vertices.map { $0 * factor }
        let det = factor.x * factor.y * factor.z
        if det < 0 {
            return Self(vertices: sVerts,
                        tetrahedra: tetrahedra.map { SIMD4($0.x, $0.z, $0.y, $0.w) },
                        boundaryFaces: boundaryFaces.map { .init(i0: $0.i0, i1: $0.i2, i2: $0.i1, tag: $0.tag) })
        }
        return Self(vertices: sVerts, tetrahedra: tetrahedra, boundaryFaces: boundaryFaces)
    }

    public func rotated(angle radians: Float64, axis: SIMD3<Float64>) -> Self {
        let axisLen = simd.length(axis)
        guard axisLen > 1e-15 else { return self }
        let u = axis / axisLen
        let c = cos(radians)
        let s = sin(radians)
        let oneMinusC = 1.0 - c
        let rVerts = vertices.map { v in
            v * c + simd.cross(u, v) * s + u * (simd.dot(u, v) * oneMinusC)
        }
        return Self(vertices: rVerts, tetrahedra: tetrahedra, boundaryFaces: boundaryFaces)
    }

    /// Conforming tetrahedral mesh on a box/room specified by `origin` (min corner) and `size` with spacing `maxEdgeLength`.
    /// Boundary tags follow `Geometry3D.BoxFace` (`0:-X, 1:+X, 2:-Y, 3:+Y, 4:-Z/floor, 5:+Z/ceiling`).
    public static func box(origin: SIMD3<Float64>,
                           size: SIMD3<Float64>,
                           maxEdgeLength: Float64) -> Self {
        box(min: origin, max: origin + size, maxEdgeLength: maxEdgeLength)
    }

    /// Conforming tetrahedral mesh of a solid sphere centered at `center` with `divisions` cells per axis.
    /// Uses the smooth analytical Elliptical Grid Cube-to-Sphere mapping on a Kuhn 6-tet cube grid:
    /// - Strictly positive element Jacobians everywhere (no center pole singularity)
    /// - Exact spherical outer surface (`||x - center|| == radius` for every boundary vertex)
    /// - All boundary faces carry tag `0`
    public static func sphere(center: SIMD3<Float64> = .zero,
                              radius: Float64,
                              divisions n: Int) -> Self {
        let m = max(2, n)
        let cube = box(min: SIMD3(-1, -1, -1), max: SIMD3(1, 1, 1), nx: m, ny: m, nz: m)
        let mappedVerts = cube.vertices.map { p -> SIMD3<Float64> in
            let x2 = p.x * p.x
            let y2 = p.y * p.y
            let z2 = p.z * p.z
            let sx = p.x * sqrt(max(0.0, 1.0 - 0.5 * y2 - 0.5 * z2 + (y2 * z2) / 3.0))
            let sy = p.y * sqrt(max(0.0, 1.0 - 0.5 * z2 - 0.5 * x2 + (z2 * x2) / 3.0))
            let sz = p.z * sqrt(max(0.0, 1.0 - 0.5 * x2 - 0.5 * y2 + (x2 * y2) / 3.0))
            return center + SIMD3(sx, sy, sz) * radius
        }
        let bFaces = cube.boundaryFaces.map { Geometry3D.BoundaryFace(i0: $0.i0, i1: $0.i1, i2: $0.i2, tag: 0) }
        return Self(vertices: mappedVerts, tetrahedra: cube.tetrahedra, boundaryFaces: bFaces)
    }

    /// Conforming tetrahedral mesh of a solid sphere with edge length approximately <= `maxEdgeLength`.
    public static func sphere(center: SIMD3<Float64> = .zero,
                              radius: Float64,
                              maxEdgeLength: Float64) -> Self {
        let h = max(maxEdgeLength, 1e-9)
        // Great-circle arc across one cube face spans ~pi/2 * radius
        let divs = max(4, Int(ceil((0.5 * .pi * radius) / h)))
        return sphere(center: center, radius: radius, divisions: divs)
    }

    /// Conforming tetrahedral mesh of a solid ellipsoid centered at `center` with semi-axes `radii`.
    public static func ellipsoid(center: SIMD3<Float64> = .zero,
                                 radii: SIMD3<Float64>,
                                 maxEdgeLength: Float64) -> Self {
        let maxR = max(abs(radii.x), max(abs(radii.y), abs(radii.z)))
        let unit = sphere(center: .zero, radius: 1.0, maxEdgeLength: maxEdgeLength / max(maxR, 1e-9))
        return unit.scaled(by: radii).translated(by: center)
    }

    /// Conforming tetrahedral mesh of a solid cylinder aligned along the Z axis, centered at `center`.
    /// Boundary tags: `0: side wall`, `1: bottom (-Z)`, `2: top (+Z)`.
    public static func cylinder(center: SIMD3<Float64> = .zero,
                                radius: Float64,
                                height: Float64,
                                maxEdgeLength: Float64) -> Self {
        let disk = Geometry2D.Triangulation.disk(center: SIMD2(center.x, center.y),
                                                 radius: radius,
                                                 maxEdgeLength: maxEdgeLength)
        return extrude(disk,
                       height: height,
                       z0: center.z - 0.5 * height,
                       maxEdgeLength: maxEdgeLength,
                       floorTag: 1,
                       ceilingTag: 2)
    }

    /// Extrude any 2D `Geometry2D.Triangulation` into a 100% conforming 3D tetrahedral mesh using
    /// Dompierre's global-index prism-to-3-tetrahedra subdivision.
    ///
    /// Supports arbitrary floor/ceiling height profiles `zBottom(x, y)` and `zTop(x, y)`
    /// (e.g. sloped ceilings, raked concert-hall floors, stepped stages).
    /// - Wall faces inherit `BoundaryEdge.tag` from `floorPlan`.
    /// - Floor faces get `floorTag` (defaults to `maxWallTag + 1`).
    /// - Ceiling faces get `ceilingTag` (defaults to `maxWallTag + 2`).
    public static func extrude(_ floorPlan: Geometry2D.Triangulation,
                               zBottom: (SIMD2<Float64>) -> Float64,
                               zTop: (SIMD2<Float64>) -> Float64,
                               maxEdgeLength: Float64,
                               floorTag: Int? = nil,
                               ceilingTag: Int? = nil) -> Self {
        let nv2 = floorPlan.vertices.count
        guard nv2 > 0, !floorPlan.triangles.isEmpty else {
            return Self(vertices: [], tetrahedra: [], boundaryFaces: [])
        }
        let h = max(maxEdgeLength, 1e-9)

        var zLo = Array<Float64>(repeating: 0, count: nv2)
        var zHi = Array<Float64>(repeating: 0, count: nv2)
        var maxThickness = 0.0
        for i in 0..<nv2 {
            let p = floorPlan.vertices[i]
            let lo = zBottom(p)
            let hi = max(lo + 1e-6, zTop(p))
            zLo[i] = lo
            zHi[i] = hi
            maxThickness = max(maxThickness, hi - lo)
        }
        let nz = max(1, Int(ceil(maxThickness / h)))

        var verts3D: Array<SIMD3<Float64>> = []
        verts3D.reserveCapacity(nv2 * (nz + 1))
        for k in 0...nz {
            let t = Float64(k) / Float64(nz)
            for i in 0..<nv2 {
                let p = floorPlan.vertices[i]
                let z = zLo[i] + (zHi[i] - zLo[i]) * t
                verts3D.append(SIMD3(p.x, p.y, z))
            }
        }

        @inline(__always)
        func vid(_ i2: UInt32, _ layer: Int) -> UInt32 {
            UInt32(layer * nv2) + i2
        }

        // Normalize every 2D triangle to CCW and rotate indices so `a = min(a, b, c)`.
        // Dompierre's rule guarantees every shared prism side face (u, v) splits along
        // the diagonal (min(u, v)@bottom -> max(u, v)@top), yielding 100% conforming tets.
        var tets: Array<SIMD4<UInt32>> = []
        tets.reserveCapacity(floorPlan.triangles.count * nz * 3)

        for rawTri in floorPlan.triangles {
            var a = rawTri.x, b = rawTri.y, c = rawTri.z
            let pa = floorPlan.vertices[Int(a)]
            let pb = floorPlan.vertices[Int(b)]
            let pc = floorPlan.vertices[Int(c)]
            if (pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x) < 0 {
                swap(&b, &c)
            }
            // Cyclic rotation preserving CCW so `a` is the smallest vertex index
            if b < a && b < c {
                let tmp = a; a = b; b = c; c = tmp
            } else if c < a && c < b {
                let tmp = c; c = b; b = a; a = tmp
            }

            for k in 0..<nz {
                let a0 = vid(a, k),     b0 = vid(b, k),     c0 = vid(c, k)
                let a1 = vid(a, k + 1), b1 = vid(b, k + 1), c1 = vid(c, k + 1)
                if b < c {
                    tets.append(SIMD4(a0, b0, c0, c1))
                    tets.append(SIMD4(a0, b0, c1, b1))
                    tets.append(SIMD4(a0, b1, c1, a1))
                } else {
                    tets.append(SIMD4(a0, b0, c0, b1))
                    tets.append(SIMD4(a0, b1, c0, c1))
                    tets.append(SIMD4(a0, b1, c1, a1))
                }
            }
        }

        let maxWallTag = floorPlan.boundaryEdges.map(\.tag).max() ?? -1
        let fTag = floorTag ?? (maxWallTag + 1)
        let cTag = ceilingTag ?? (maxWallTag + 2)

        var bFaces: Array<Geometry3D.BoundaryFace> = []
        bFaces.reserveCapacity(floorPlan.triangles.count * 2 + floorPlan.boundaryEdges.count * nz * 2)

        // Bottom cap (outward -Z: reverse CCW -> CW) & Top cap (outward +Z: CCW)
        for rawTri in floorPlan.triangles {
            var a = rawTri.x, b = rawTri.y, c = rawTri.z
            let pa = floorPlan.vertices[Int(a)]
            let pb = floorPlan.vertices[Int(b)]
            let pc = floorPlan.vertices[Int(c)]
            if (pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x) < 0 {
                swap(&b, &c)
            }
            bFaces.append(.init(i0: vid(a, 0),  i1: vid(c, 0),  i2: vid(b, 0),  tag: fTag))
            bFaces.append(.init(i0: vid(a, nz), i1: vid(b, nz), i2: vid(c, nz), tag: cTag))
        }

        // Side walls matching exact Dompierre diagonals: (min(u, v)@k -> max(u, v)@(k+1))
        // For CCW boundary edge (u -> v), outward normal is (v - u) x (+z).
        for edge in floorPlan.boundaryEdges {
            let u = edge.i0
            let v = edge.i1
            for k in 0..<nz {
                let u0 = vid(u, k),     v0 = vid(v, k)
                let u1 = vid(u, k + 1), v1 = vid(v, k + 1)
                if u < v {
                    // Diagonal u0 -> v1
                    bFaces.append(.init(i0: u0, i1: v0, i2: v1, tag: edge.tag))
                    bFaces.append(.init(i0: u0, i1: v1, i2: u1, tag: edge.tag))
                } else {
                    // Diagonal v0 -> u1
                    bFaces.append(.init(i0: u0, i1: v0, i2: u1, tag: edge.tag))
                    bFaces.append(.init(i0: v0, i1: v1, i2: u1, tag: edge.tag))
                }
            }
        }

        return Self(vertices: verts3D, tetrahedra: tets, boundaryFaces: bFaces)
    }

    /// Extrude a 2D `Geometry2D.Triangulation` uniformly from `z0` to `z0 + height`.
    public static func extrude(_ floorPlan: Geometry2D.Triangulation,
                               height: Float64,
                               z0: Float64 = 0,
                               maxEdgeLength: Float64,
                               floorTag: Int? = nil,
                               ceilingTag: Int? = nil) -> Self {
        extrude(floorPlan,
                zBottom: { _ in z0 },
                zTop: { _ in z0 + height },
                maxEdgeLength: maxEdgeLength,
                floorTag: floorTag,
                ceilingTag: ceilingTag)
    }

    /// Extrude a 2D polygon (with optional interior holes/pillars) into a 3D volumetric tetrahedral room mesh.
    public static func extrude(polygon outer: Array<SIMD2<Float64>>,
                               holes: Array<Array<SIMD2<Float64>>> = [],
                               height: Float64,
                               z0: Float64 = 0,
                               maxEdgeLength: Float64) -> Self {
        let floorPlan = Geometry2D.Triangulation.polygon(outer, holes: holes, maxEdgeLength: maxEdgeLength)
        return extrude(floorPlan, height: height, z0: z0, maxEdgeLength: maxEdgeLength)
    }

    /// L-shaped 3D room volumetric tetrahedral mesh ready for `FEM.Helmholtz<Geometry3D>`
    /// (and via `.boundaryMesh` for `BEM.Direct3D`).
    /// Wall tags are `0...5` (CCW around the L-contour), floor is `6`, ceiling is `7`.
    public static func lShapedRoom(width: Float64,
                                   depth: Float64,
                                   cutoutWidth: Float64,
                                   cutoutDepth: Float64,
                                   height: Float64,
                                   origin: SIMD3<Float64> = .zero,
                                   maxEdgeLength: Float64) -> Self {
        let floor = Geometry2D.Triangulation.lShapedRoom(
            width: width, depth: depth,
            cutoutWidth: cutoutWidth, cutoutDepth: cutoutDepth,
            origin: SIMD2(origin.x, origin.y),
            maxEdgeLength: maxEdgeLength
        )
        return extrude(floor, height: height, z0: origin.z, maxEdgeLength: maxEdgeLength)
    }
}

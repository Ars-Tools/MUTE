//
//  Geometry2D+Design.swift
//  MUTE — High-level 2D Geometry Design Tools for BEM & FEM
//         Includes rectangle/disk/ring/L-shaped/arbitrary-polygon (with holes) meshing,
//         Constrained Delaunay Triangulation (CDT), parametric curves, and FEM<->BEM bridges.
//
import Foundation
import simd

// MARK: - 2D Boundary Tag Constants

extension Geometry2D {
    /// Standard boundary edge tag indices for axis-aligned rectangles (`Triangulation.rectangle` / `Mesh.taggedRectangle`).
    public enum RectEdge {
        public static let minX = 0
        public static let maxX = 1
        public static let minY = 2
        public static let maxY = 3
    }
}

// MARK: - 2D Surface / Contour Design Builders (`Geometry2D.Mesh`)

extension Geometry2D.Mesh {
    /// Closed CCW rectangle specified by origin (bottom-left) and size `(width, height)` with mesh width `maxEdgeLength`.
    public static func rectangle(origin: SIMD2<Float64>,
                                 size: SIMD2<Float64>,
                                 maxEdgeLength: Float64? = nil) -> Array<Geometry2D.Segment> {
        rectangle(min: origin, max: origin + size, maxEdgeLength: maxEdgeLength)
    }

    /// Tagged closed CCW rectangle with edge tags matching `Geometry2D.RectEdge` (`0:-X, 1:+X, 2:-Y, 3:+Y`).
    public static func taggedRectangle(origin: SIMD2<Float64> = .zero,
                                       size: SIMD2<Float64>,
                                       maxEdgeLength: Float64) -> Array<(segment: Geometry2D.Segment, tag: Int)> {
        let lo = origin
        let hi = origin + size
        let edges: [(SIMD2<Float64>, SIMD2<Float64>, Int)] = [
            (SIMD2(lo.x, lo.y), SIMD2(hi.x, lo.y), Geometry2D.RectEdge.minY),
            (SIMD2(hi.x, lo.y), SIMD2(hi.x, hi.y), Geometry2D.RectEdge.maxX),
            (SIMD2(hi.x, hi.y), SIMD2(lo.x, hi.y), Geometry2D.RectEdge.maxY),
            (SIMD2(lo.x, hi.y), SIMD2(lo.x, lo.y), Geometry2D.RectEdge.minX),
        ]
        var result: Array<(segment: Geometry2D.Segment, tag: Int)> = []
        for (p0, p1, tag) in edges {
            for seg in Geometry2D.Segment(p0: p0, p1: p1).refined(maxEdgeLength: maxEdgeLength) {
                result.append((seg, tag))
            }
        }
        return result
    }

    /// Closed CCW ellipse centered at `center` with semi-axes `radii = (rx, ry)` and segment length <= `maxEdgeLength`.
    public static func ellipse(center: SIMD2<Float64> = .zero,
                               radii: SIMD2<Float64>,
                               maxEdgeLength: Float64) -> Array<Geometry2D.Segment> {
        // Ramanujan perimeter approximation
        let a = max(abs(radii.x), 1e-9)
        let b = max(abs(radii.y), 1e-9)
        let h = ((a - b) * (a - b)) / ((a + b) * (a + b))
        let perimeter = .pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + sqrt(4.0 - 3.0 * h)))
        let n = max(12, Int(ceil(perimeter / max(maxEdgeLength, 1e-9))))
        let verts = (0..<n).map { i -> SIMD2<Float64> in
            let th = 2.0 * .pi * Float64(i) / Float64(n)
            return center + SIMD2(a * cos(th), b * sin(th))
        }
        return polygon(vertices: verts, closed: true)
    }

    /// L-shaped 2D room contour (CCW, outward normals) spanning `[0, width] x [0, depth]`
    /// with the top-right corner `[width - cutoutWidth, width] x [depth - cutoutDepth, depth]` removed.
    public static func lShapedRoom(width: Float64,
                                   depth: Float64,
                                   cutoutWidth: Float64,
                                   cutoutDepth: Float64,
                                   origin: SIMD2<Float64> = .zero,
                                   maxEdgeLength: Float64? = nil) -> Array<Geometry2D.Segment> {
        let verts = lShapedVertices(width: width, depth: depth,
                                    cutoutWidth: cutoutWidth, cutoutDepth: cutoutDepth,
                                    origin: origin)
        return polygon(vertices: verts, closed: true, maxEdgeLength: maxEdgeLength)
    }

    /// Discretize any parametric 2D curve `t -> SIMD2<Float64>` over `range` into `segments` flat line segments.
    public static func parametric(range: ClosedRange<Float64> = 0...1,
                                  segments count: Int,
                                  closed: Bool = false,
                                  curve: (Float64) -> SIMD2<Float64>) -> Array<Geometry2D.Segment> {
        let n = max(1, count)
        let lo = range.lowerBound
        let span = range.upperBound - lo
        var pts: Array<SIMD2<Float64>> = []
        pts.reserveCapacity(n + 1)
        for i in 0..<n {
            let t = lo + span * (Float64(i) / Float64(n))
            pts.append(curve(t))
        }
        if !closed {
            pts.append(curve(range.upperBound))
        }
        return polygon(vertices: pts, closed: closed)
    }

    /// Discretize a sequence of parametric `Geometry2D.Edge` curves (`Line`, `Arc`, `Segment`, etc.)
    /// into flat `Geometry2D.Segment` elements with length <= `maxEdgeLength`.
    public static func fromEdges(_ edges: some Sequence<any Geometry2D.Edge>,
                                 maxEdgeLength: Float64) -> Array<Geometry2D.Segment> {
        let h = max(maxEdgeLength, 1e-9)
        var result: Array<Geometry2D.Segment> = []
        for edge in edges {
            let count = max(1, Int(ceil(edge.length / h)))
            for i in 0..<count {
                let t0 = Float64(i) / Float64(count)
                let t1 = Float64(i + 1) / Float64(count)
                let p0 = edge.sample(at: t0).position
                let p1 = edge.sample(at: t1).position
                if simd.distance_squared(p0, p1) > 1e-24 {
                    result.append(Geometry2D.Segment(p0: p0, p1: p1))
                }
            }
        }
        return result
    }
}

private func lShapedVertices(width: Float64,
                             depth: Float64,
                             cutoutWidth: Float64,
                             cutoutDepth: Float64,
                             origin: SIMD2<Float64>) -> Array<SIMD2<Float64>> {
    let cw = min(max(cutoutWidth, 1e-6), width - 1e-6)
    let cd = min(max(cutoutDepth, 1e-6), depth - 1e-6)
    return [
        origin + SIMD2(0, 0),
        origin + SIMD2(width, 0),
        origin + SIMD2(width, depth - cd),
        origin + SIMD2(width - cw, depth - cd),
        origin + SIMD2(width - cw, depth),
        origin + SIMD2(0, depth),
    ]
}

// MARK: - 2D Volumetric Design Builders (`Geometry2D.Triangulation`)

extension Geometry2D.Triangulation {
    /// Extract flat `Geometry2D.Segment` boundary elements directly for `BEM.Direct2D` / `BEM.Indirect2D`.
    public var boundarySegments: Array<Geometry2D.Segment> {
        boundaryEdges.map { e in
            Geometry2D.Segment(p0: vertices[Int(e.i0)], p1: vertices[Int(e.i1)])
        }
    }

    /// Extract tagged `Geometry2D.Segment` boundary elements preserving `BoundaryEdge.tag`.
    public var taggedBoundarySegments: Array<(segment: Geometry2D.Segment, tag: Int)> {
        boundaryEdges.map { e in
            (Geometry2D.Segment(p0: vertices[Int(e.i0)], p1: vertices[Int(e.i1)]), e.tag)
        }
    }

    public func translated(by offset: SIMD2<Float64>) -> Self {
        Self(vertices: vertices.map { $0 + offset },
             triangles: triangles,
             boundaryEdges: boundaryEdges)
    }

    public func scaled(by factor: Float64) -> Self {
        let sVerts = vertices.map { $0 * factor }
        if factor < 0 {
            return Self(vertices: sVerts,
                        triangles: triangles.map { SIMD3($0.x, $0.z, $0.y) },
                        boundaryEdges: boundaryEdges.map { .init(i0: $0.i1, i1: $0.i0, tag: $0.tag) })
        }
        return Self(vertices: sVerts, triangles: triangles, boundaryEdges: boundaryEdges)
    }

    public func rotated(by radians: Float64) -> Self {
        let c = cos(radians)
        let s = sin(radians)
        let rVerts = vertices.map { p in SIMD2<Float64>(c * p.x - s * p.y, s * p.x + c * p.y) }
        return Self(vertices: rVerts, triangles: triangles, boundaryEdges: boundaryEdges)
    }

    /// Structured triangular mesh on a rectangle defined by `origin` (bottom-left) and `size` with mesh width `maxEdgeLength`.
    /// Boundary tags: `0: -X, 1: +X, 2: -Y, 3: +Y`.
    public static func rectangle(origin: SIMD2<Float64> = .zero,
                                 size: SIMD2<Float64>,
                                 maxEdgeLength: Float64) -> Self {
        rectangle(min: origin, max: origin + size, maxEdgeLength: maxEdgeLength)
    }

    /// Structured triangular mesh on a rectangle defined by `center` and `size` with mesh width `maxEdgeLength`.
    public static func rectangle(center: SIMD2<Float64>,
                                 size: SIMD2<Float64>,
                                 maxEdgeLength: Float64) -> Self {
        let half = 0.5 * size
        return rectangle(min: center - half, max: center + half, maxEdgeLength: maxEdgeLength)
    }

    /// High-quality triangular mesh on a circular disk of radius `radius` with element size <= `maxEdgeLength`.
    /// Uses an analytical Square-to-Disk mapping (uniformly well-shaped triangles, zero center singularity).
    /// Outer boundary edges carry tag `0`.
    public static func disk(center: SIMD2<Float64> = .zero,
                            radius: Float64,
                            maxEdgeLength: Float64) -> Self {
        let h = max(maxEdgeLength, 1e-9)
        // Quarter circumference is (pi/2)*radius; n grid cells per side gives boundary edge <= (pi/2)*R / n.
        let n = max(4, Int(ceil((0.5 * .pi * radius) / h)))
        var verts: Array<SIMD2<Float64>> = []
        verts.reserveCapacity((n + 1) * (n + 1))

        for iy in 0...n {
            let v = -1.0 + 2.0 * Float64(iy) / Float64(n)
            for ix in 0...n {
                let u = -1.0 + 2.0 * Float64(ix) / Float64(n)
                // Analytical elliptical grid mapping from [-1, 1]^2 to unit disk
                let x = u * sqrt(max(0.0, 1.0 - 0.5 * v * v))
                let y = v * sqrt(max(0.0, 1.0 - 0.5 * u * u))
                verts.append(center + SIMD2(x * radius, y * radius))
            }
        }

        let rowStride = UInt32(n + 1)
        var tris: Array<SIMD3<UInt32>> = []
        tris.reserveCapacity(n * n * 2)
        for iy in 0..<n {
            for ix in 0..<n {
                let p00 = UInt32(iy) * rowStride + UInt32(ix)
                let p10 = p00 + 1
                let p01 = p00 + rowStride
                let p11 = p01 + 1
                // Split along diagonal matching radial symmetry (avoids obtuse corner triangles)
                let d01 = simd.distance_squared(verts[Int(p00)], verts[Int(p11)])
                let d10 = simd.distance_squared(verts[Int(p10)], verts[Int(p01)])
                if d01 <= d10 {
                    tris.append(SIMD3(p00, p10, p11))
                    tris.append(SIMD3(p00, p11, p01))
                } else {
                    tris.append(SIMD3(p00, p10, p01))
                    tris.append(SIMD3(p10, p11, p01))
                }
            }
        }

        var bEdges: Array<Geometry2D.BoundaryEdge> = []
        bEdges.reserveCapacity(4 * n)
        for ix in 0..<n {
            let a = UInt32(ix)
            bEdges.append(.init(i0: a, i1: a + 1, tag: 0))
        }
        for iy in 0..<n {
            let a = UInt32(iy) * rowStride + UInt32(n)
            bEdges.append(.init(i0: a, i1: a + rowStride, tag: 0))
        }
        for ix in stride(from: n, to: 0, by: -1) {
            let a = UInt32(n) * rowStride + UInt32(ix)
            bEdges.append(.init(i0: a, i1: a - 1, tag: 0))
        }
        for iy in stride(from: n, to: 0, by: -1) {
            let a = UInt32(iy) * rowStride
            bEdges.append(.init(i0: a, i1: a - rowStride, tag: 0))
        }

        return Self(vertices: verts, triangles: tris, boundaryEdges: bEdges)
    }

    /// Structured triangular mesh on a circular annulus (ring) between `innerRadius` and `outerRadius`.
    /// Boundary tags: `0: outer boundary`, `1: inner boundary`.
    public static func ring(center: SIMD2<Float64> = .zero,
                            innerRadius: Float64,
                            outerRadius: Float64,
                            maxEdgeLength: Float64) -> Self {
        let rIn = max(1e-6, min(innerRadius, outerRadius))
        let rOut = max(rIn + 1e-6, max(innerRadius, outerRadius))
        let h = max(maxEdgeLength, 1e-9)
        let nr = max(1, Int(ceil((rOut - rIn) / h)))
        let na = max(12, Int(ceil(2.0 * .pi * rOut / h)))

        var verts: Array<SIMD2<Float64>> = []
        verts.reserveCapacity((nr + 1) * na)
        for ir in 0...nr {
            let r = rIn + (rOut - rIn) * Float64(ir) / Float64(nr)
            for ia in 0..<na {
                let th = 2.0 * .pi * Float64(ia) / Float64(na)
                verts.append(center + SIMD2(r * cos(th), r * sin(th)))
            }
        }

        var tris: Array<SIMD3<UInt32>> = []
        tris.reserveCapacity(nr * na * 2)
        for ir in 0..<nr {
            let inner = UInt32(ir * na)
            let outer = UInt32((ir + 1) * na)
            for ia in 0..<na {
                let c = UInt32(ia)
                let nxt = UInt32((ia + 1) % na)
                tris.append(SIMD3(inner + c, outer + c, outer + nxt))
                tris.append(SIMD3(inner + c, outer + nxt, inner + nxt))
            }
        }

        var bEdges: Array<Geometry2D.BoundaryEdge> = []
        bEdges.reserveCapacity(2 * na)
        let outerBase = UInt32(nr * na)
        for ia in 0..<na {
            let c = UInt32(ia)
            let nxt = UInt32((ia + 1) % na)
            // Outer boundary: CCW (outward normal points radially outward)
            bEdges.append(.init(i0: outerBase + c, i1: outerBase + nxt, tag: 0))
            // Inner boundary: CW (outward from domain points radially inward into hole)
            bEdges.append(.init(i0: nxt, i1: c, tag: 1))
        }
        return Self(vertices: verts, triangles: tris, boundaryEdges: bEdges)
    }

    /// L-shaped 2D room volumetric triangular mesh ready for FEM (and via `.boundarySegments` for BEM).
    /// Boundary tags correspond to the 6 wall indices `0...5` in CCW order starting from the bottom wall.
    public static func lShapedRoom(width: Float64,
                                   depth: Float64,
                                   cutoutWidth: Float64,
                                   cutoutDepth: Float64,
                                   origin: SIMD2<Float64> = .zero,
                                   maxEdgeLength: Float64) -> Self {
        let verts = lShapedVertices(width: width, depth: depth,
                                    cutoutWidth: cutoutWidth, cutoutDepth: cutoutDepth,
                                    origin: origin)
        return polygon(verts, holes: [], maxEdgeLength: maxEdgeLength)
    }

    /// Triangulate an arbitrary simple 2D polygon (with optional interior holes, e.g. pillars/obstacles)
    /// into a high-quality conforming mesh of element size ~ `maxEdgeLength`.
    ///
    /// - Outer boundary segments carry their source edge index `0..<outer.count` as `BoundaryEdge.tag`.
    /// - Hole `k` boundary segments carry tag `outer.count + k`.
    /// - Winding of `outer` and `holes` is normalized automatically (outer CCW, holes CW).
    public static func polygon(_ outer: Array<SIMD2<Float64>>,
                               holes: Array<Array<SIMD2<Float64>>> = [],
                               maxEdgeLength: Float64,
                               smoothingIterations: Int = 4) -> Self {
        guard outer.count >= 3 else {
            return Self(vertices: [], triangles: [], boundaryEdges: [])
        }
        let h = max(maxEdgeLength, 1e-9)

        // Normalize outer loop to CCW and each hole loop to CW
        let outerLoop = signedPolygonArea(outer) >= 0 ? outer : outer.reversed()
        let holeLoops = holes.filter { $0.count >= 3 }.map { loop in
            signedPolygonArea(loop) <= 0 ? loop : loop.reversed()
        }

        // 1) Subdivide all boundary edges to length <= h and record constrained edges + tags
        var points: Array<SIMD2<Float64>> = []
        var constraints: Array<(UInt32, UInt32, Int)> = []
        var boundaryVertexCount = 0

        func addLoop(_ loop: Array<SIMD2<Float64>>, tagForEdge: (Int) -> Int) {
            let startIdx = points.count
            var loopIndices: Array<UInt32> = []
            var edgeTags: Array<Int> = []
            for e in 0..<loop.count {
                let p0 = loop[e]
                let p1 = loop[(e + 1) % loop.count]
                let len = simd.distance(p0, p1)
                let sub = max(1, Int(ceil(len / h)))
                let tag = tagForEdge(e)
                for s in 0..<sub {
                    let t = Float64(s) / Float64(sub)
                    loopIndices.append(UInt32(points.count))
                    points.append(p0 + (p1 - p0) * t)
                    edgeTags.append(tag)
                }
            }
            let m = loopIndices.count
            for i in 0..<m {
                let a = loopIndices[i]
                let b = loopIndices[(i + 1) % m]
                constraints.append((a, b, edgeTags[i]))
            }
            _ = startIdx
        }

        addLoop(outerLoop) { edgeIdx in edgeIdx }
        for (hIdx, hole) in holeLoops.enumerated() {
            let holeTag = outerLoop.count + hIdx
            addLoop(hole) { _ in holeTag }
        }
        boundaryVertexCount = points.count

        // 2) Generate interior hexagonal Steiner lattice points well inside the domain
        var lo = outerLoop[0]
        var hi = outerLoop[0]
        for p in outerLoop {
            lo = simd.min(lo, p)
            hi = simd.max(hi, p)
        }

        let dy = h * sqrt(3.0) * 0.5
        let minClearanceSq = (0.48 * h) * (0.48 * h)
        let nRows = max(1, Int(ceil((hi.y - lo.y) / dy)))
        let nCols = max(1, Int(ceil((hi.x - lo.x) / h)))

        for row in 1..<nRows {
            let y = lo.y + Float64(row) * dy
            let xShift = (row % 2 == 1) ? 0.5 * h : 0.0
            for col in 0...nCols {
                let x = lo.x + Float64(col) * h + xShift
                let pt = SIMD2<Float64>(x, y)
                guard pointInDomain(pt, outer: outerLoop, holes: holeLoops) else { continue }
                // Keep comfortable clearance from all boundary segments so boundary edges are naturally Gabriel
                var tooClose = false
                for (a, b, _) in constraints {
                    if pointSegmentDistanceSquared(pt, points[Int(a)], points[Int(b)]) < minClearanceSq {
                        tooClose = true
                        break
                    }
                }
                if !tooClose {
                    points.append(pt)
                }
            }
        }

        // 3) Build Delaunay triangulation via Bowyer-Watson
        var tris = bowyerWatsonDelaunay(points: points)

        // 4) Enforce every constrained boundary segment via edge-crossing diagonal flips
        let constraintSet = Set(constraints.map { EdgeKey($0.0, $0.1) })
        enforceConstraints(points: points, triangles: &tris, constraints: constraints)

        // 5) Filter triangles whose centroid lies inside the domain (inside outer, outside holes)
        tris = tris.filter { t in
            let v0 = points[Int(t.x)]
            let v1 = points[Int(t.y)]
            let v2 = points[Int(t.z)]
            let area2 = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x)
            guard area2 > 1e-18 else { return false }
            let c = (v0 + v1 + v2) / 3.0
            return pointInDomain(c, outer: outerLoop, holes: holeLoops)
        }

        // 6) Smooth interior vertices (area-safe Laplacian relaxation) + constrained Lawson flips
        if smoothingIterations > 0 && points.count > boundaryVertexCount {
            smoothAndFlip(points: &points,
                          triangles: &tris,
                          fixedCount: boundaryVertexCount,
                          constraints: constraintSet,
                          iterations: smoothingIterations)
        }

        let bEdges = constraints.map { Geometry2D.BoundaryEdge(i0: $0.0, i1: $0.1, tag: $0.2) }
        return Self(vertices: points, triangles: tris, boundaryEdges: bEdges)
    }

    /// Triangulate a closed region bounded by parametric `Geometry2D.Edge` curves (`Line`, `Arc`, etc.)
    /// into a conforming 2D FEM/BEM mesh. Each edge index becomes its `BoundaryEdge.tag`.
    public static func fromContour(_ edges: Array<any Geometry2D.Edge>,
                                   maxEdgeLength: Float64) -> Self {
        let h = max(maxEdgeLength, 1e-9)
        var verts: Array<SIMD2<Float64>> = []
        var rawTags: Array<Int> = []
        for (edgeIdx, edge) in edges.enumerated() {
            let sub = max(1, Int(ceil(edge.length / h)))
            for s in 0..<sub {
                let t = Float64(s) / Float64(sub)
                let pt = edge.sample(at: t).position
                if let last = verts.last, simd.distance_squared(last, pt) < 1e-20 { continue }
                verts.append(pt)
                rawTags.append(edgeIdx)
            }
        }
        if verts.count >= 2, simd.distance_squared(verts.first!, verts.last!) < 1e-20 {
            verts.removeLast()
            rawTags.removeLast()
        }
        guard verts.count >= 3 else {
            return Self(vertices: [], triangles: [], boundaryEdges: [])
        }
        let flipped = signedPolygonArea(verts) < 0
        var mesh = polygon(verts, holes: [], maxEdgeLength: maxEdgeLength)
        let nVerts = verts.count
        mesh.boundaryEdges = mesh.boundaryEdges.map { e in
            let origEdge = flipped ? ((nVerts - 2 - e.tag % nVerts + nVerts) % nVerts) : (e.tag % nVerts)
            let tag = (origEdge >= 0 && origEdge < rawTags.count) ? rawTags[origEdge] : 0
            return Geometry2D.BoundaryEdge(i0: e.i0, i1: e.i1, tag: tag)
        }
        return mesh
    }
}

// MARK: - Internal 2D CDT & Geometry Helpers

private struct EdgeKey: Hashable {
    let lo: UInt32
    let hi: UInt32
    @inline(__always)
    init(_ a: UInt32, _ b: UInt32) {
        self.lo = min(a, b)
        self.hi = max(a, b)
    }
}

private func signedPolygonArea(_ verts: Array<SIMD2<Float64>>) -> Float64 {
    guard verts.count >= 3 else { return 0 }
    var sum = 0.0
    for i in 0..<verts.count {
        let a = verts[i]
        let b = verts[(i + 1) % verts.count]
        sum += a.x * b.y - b.x * a.y
    }
    return 0.5 * sum
}

private func pointInPolygon(_ p: SIMD2<Float64>, _ poly: Array<SIMD2<Float64>>) -> Bool {
    var inside = false
    let n = poly.count
    var j = n - 1
    for i in 0..<n {
        let pi = poly[i]
        let pj = poly[j]
        if ((pi.y > p.y) != (pj.y > p.y)) {
            let xIntersect = (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y) + pi.x
            if p.x < xIntersect {
                inside.toggle()
            }
        }
        j = i
    }
    return inside
}

private func pointInDomain(_ p: SIMD2<Float64>,
                           outer: Array<SIMD2<Float64>>,
                           holes: Array<Array<SIMD2<Float64>>>) -> Bool {
    guard pointInPolygon(p, outer) else { return false }
    for hole in holes {
        if pointInPolygon(p, hole) { return false }
    }
    return true
}

private func pointSegmentDistanceSquared(_ p: SIMD2<Float64>,
                                         _ a: SIMD2<Float64>,
                                         _ b: SIMD2<Float64>) -> Float64 {
    let ab = b - a
    let len2 = simd.length_squared(ab)
    if len2 <= 1e-30 { return simd.distance_squared(p, a) }
    let t = min(1.0, max(0.0, simd.dot(p - a, ab) / len2))
    let proj = a + ab * t
    return simd.distance_squared(p, proj)
}

@inline(__always)
private func orient2D(_ a: SIMD2<Float64>, _ b: SIMD2<Float64>, _ c: SIMD2<Float64>) -> Float64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

@inline(__always)
private func inCircumcircle(_ a: SIMD2<Float64>, _ b: SIMD2<Float64>, _ c: SIMD2<Float64>, _ d: SIMD2<Float64>) -> Bool {
    let ad = a - d
    let bd = b - d
    let cd = c - d
    let ad2 = simd.length_squared(ad)
    let bd2 = simd.length_squared(bd)
    let cd2 = simd.length_squared(cd)
    let det = ad.x * (bd.y * cd2 - bd2 * cd.y)
            - ad.y * (bd.x * cd2 - bd2 * cd.x)
            + ad2  * (bd.x * cd.y - bd.y * cd.x)
    return det > 1e-14
}

private func segmentsProperlyIntersect(_ a: SIMD2<Float64>, _ b: SIMD2<Float64>,
                                       _ c: SIMD2<Float64>, _ d: SIMD2<Float64>) -> Bool {
    let o1 = orient2D(a, b, c)
    let o2 = orient2D(a, b, d)
    let o3 = orient2D(c, d, a)
    let o4 = orient2D(c, d, b)
    return (o1 * o2 < -1e-14) && (o3 * o4 < -1e-14)
}

/// Bowyer-Watson incremental Delaunay triangulation of a 2D point set (returns CCW triangles).
private func bowyerWatsonDelaunay(points: Array<SIMD2<Float64>>) -> Array<SIMD3<UInt32>> {
    let n = points.count
    guard n >= 3 else { return [] }

    var lo = points[0]
    var hi = points[0]
    for p in points {
        lo = simd.min(lo, p)
        hi = simd.max(hi, p)
    }
    let center = 0.5 * (lo + hi)
    let span = max(hi.x - lo.x, max(hi.y - lo.y, 1.0)) * 20.0

    var pts = points
    let s0 = UInt32(pts.count); pts.append(center + SIMD2(-span, -span))
    let s1 = UInt32(pts.count); pts.append(center + SIMD2( 3.0 * span, -span))
    let s2 = UInt32(pts.count); pts.append(center + SIMD2(-span,  3.0 * span))

    var tris: Array<SIMD3<UInt32>> = [SIMD3(s0, s1, s2)]

    for i in 0..<n {
        let p = pts[i]
        let pi = UInt32(i)
        var badIndices: Array<Int> = []
        var polygonEdges: Dictionary<EdgeKey, (count: Int, directed: (UInt32, UInt32))> = [:]

        for (tIdx, t) in tris.enumerated() {
            if inCircumcircle(pts[Int(t.x)], pts[Int(t.y)], pts[Int(t.z)], p) {
                badIndices.append(tIdx)
                let edges = [(t.x, t.y), (t.y, t.z), (t.z, t.x)]
                for (a, b) in edges {
                    let key = EdgeKey(a, b)
                    if var entry = polygonEdges[key] {
                        entry.count += 1
                        polygonEdges[key] = entry
                    } else {
                        polygonEdges[key] = (1, (a, b))
                    }
                }
            }
        }

        // Remove bad triangles in reverse order
        for idx in badIndices.reversed() {
            tris.swapAt(idx, tris.count - 1)
            tris.removeLast()
        }

        // Re-triangulate cavity boundary with vertex pi
        for entry in polygonEdges.values where entry.count == 1 {
            let (a, b) = entry.directed
            if orient2D(pts[Int(a)], pts[Int(b)], p) > 0 {
                tris.append(SIMD3(a, b, pi))
            } else {
                tris.append(SIMD3(b, a, pi))
            }
        }
    }

    let limit = UInt32(n)
    return tris.filter { $0.x < limit && $0.y < limit && $0.z < limit }
}

/// Recover any missing constrained boundary edge by flipping strictly-convex intersecting diagonals.
private func enforceConstraints(points: Array<SIMD2<Float64>>,
                                triangles: inout Array<SIMD3<UInt32>>,
                                constraints: Array<(UInt32, UInt32, Int)>) {
    func buildEdgeMap(_ tris: Array<SIMD3<UInt32>>) -> Dictionary<EdgeKey, Array<Int>> {
        var map: Dictionary<EdgeKey, Array<Int>> = [:]
        map.reserveCapacity(tris.count * 2)
        for (idx, t) in tris.enumerated() {
            map[EdgeKey(t.x, t.y), default: []].append(idx)
            map[EdgeKey(t.y, t.z), default: []].append(idx)
            map[EdgeKey(t.z, t.x), default: []].append(idx)
        }
        return map
    }

    func oppositeVertex(_ t: SIMD3<UInt32>, _ a: UInt32, _ b: UInt32) -> UInt32 {
        if t.x != a && t.x != b { return t.x }
        if t.y != a && t.y != b { return t.y }
        return t.z
    }

    var edgeMap = buildEdgeMap(triangles)

    for (ca, cb, _) in constraints {
        let key = EdgeKey(ca, cb)
        if edgeMap[key] != nil { continue }

        let pa = points[Int(ca)]
        let pb = points[Int(cb)]

        // Iteratively flip intersecting diagonals whose surrounding quad is strictly convex
        var maxPasses = 64
        while edgeMap[key] == nil && maxPasses > 0 {
            maxPasses -= 1
            var flippedAny = false
            let intersectingKeys = edgeMap.keys.filter { ek in
                ek.lo != ca && ek.lo != cb && ek.hi != ca && ek.hi != cb
                    && segmentsProperlyIntersect(pa, pb, points[Int(ek.lo)], points[Int(ek.hi)])
            }
            for ek in intersectingKeys {
                guard let adj = edgeMap[ek], adj.count == 2 else { continue }
                let t0 = triangles[adj[0]]
                let t1 = triangles[adj[1]]
                let u = ek.lo
                let v = ek.hi
                let o0 = oppositeVertex(t0, u, v)
                let o1 = oppositeVertex(t1, u, v)
                // Quad (u, o0, v, o1) is strictly convex iff o0-o1 properly intersects u-v
                if segmentsProperlyIntersect(points[Int(u)], points[Int(v)], points[Int(o0)], points[Int(o1)]) {
                    var new0 = SIMD3(o0, o1, u)
                    if orient2D(points[Int(new0.x)], points[Int(new0.y)], points[Int(new0.z)]) < 0 {
                        new0 = SIMD3(o0, u, o1)
                    }
                    var new1 = SIMD3(o0, o1, v)
                    if orient2D(points[Int(new1.x)], points[Int(new1.y)], points[Int(new1.z)]) < 0 {
                        new1 = SIMD3(o0, v, o1)
                    }
                    triangles[adj[0]] = new0
                    triangles[adj[1]] = new1
                    edgeMap = buildEdgeMap(triangles)
                    flippedAny = true
                    break
                }
            }
            if !flippedAny { break }
        }
    }
}

/// Area-safe Laplacian smoothing of interior vertices interleaved with constrained Delaunay edge flips.
private func smoothAndFlip(points: inout Array<SIMD2<Float64>>,
                           triangles: inout Array<SIMD3<UInt32>>,
                           fixedCount: Int,
                           constraints: Set<EdgeKey>,
                           iterations: Int) {
    let n = points.count
    for _ in 0..<iterations {
        // 1) Collect 1-ring neighbor sums for each interior vertex
        var sum = Array<SIMD2<Float64>>(repeating: .zero, count: n)
        var deg = Array<Int>(repeating: 0, count: n)
        var incidentTris = Array<Array<Int>>(repeating: [], count: n)

        for (tIdx, t) in triangles.enumerated() {
            let a = Int(t.x), b = Int(t.y), c = Int(t.z)
            incidentTris[a].append(tIdx)
            incidentTris[b].append(tIdx)
            incidentTris[c].append(tIdx)
            sum[a] += points[b] + points[c]; deg[a] += 2
            sum[b] += points[c] + points[a]; deg[b] += 2
            sum[c] += points[a] + points[b]; deg[c] += 2
        }

        // Move each interior vertex toward neighbor centroid only if all incident triangles stay positive-area
        for v in fixedCount..<n where deg[v] > 0 {
            let oldPos = points[v]
            let target = sum[v] / Float64(deg[v])
            let candidate = oldPos + 0.5 * (target - oldPos)
            points[v] = candidate
            var valid = true
            for tIdx in incidentTris[v] {
                let t = triangles[tIdx]
                if orient2D(points[Int(t.x)], points[Int(t.y)], points[Int(t.z)]) <= 1e-14 {
                    valid = false
                    break
                }
            }
            if !valid {
                points[v] = oldPos
            }
        }

        // 2) Lawson edge flips on non-constrained interior edges
        var edgeMap: Dictionary<EdgeKey, Array<Int>> = [:]
        edgeMap.reserveCapacity(triangles.count * 2)
        for (idx, t) in triangles.enumerated() {
            edgeMap[EdgeKey(t.x, t.y), default: []].append(idx)
            edgeMap[EdgeKey(t.y, t.z), default: []].append(idx)
            edgeMap[EdgeKey(t.z, t.x), default: []].append(idx)
        }

        for (ek, adj) in edgeMap where adj.count == 2 && !constraints.contains(ek) {
            let i0 = adj[0], i1 = adj[1]
            let t0 = triangles[i0], t1 = triangles[i1]
            let u = ek.lo, v = ek.hi
            let o0: UInt32 = (t0.x != u && t0.x != v) ? t0.x : ((t0.y != u && t0.y != v) ? t0.y : t0.z)
            let o1: UInt32 = (t1.x != u && t1.x != v) ? t1.x : ((t1.y != u && t1.y != v) ? t1.y : t1.z)
            // Confirm adjacency is still valid (neither triangle was modified earlier in this pass)
            let has0 = (t0.x == u || t0.y == u || t0.z == u) && (t0.x == v || t0.y == v || t0.z == v)
            let has1 = (t1.x == u || t1.y == u || t1.z == u) && (t1.x == v || t1.y == v || t1.z == v)
            guard has0 && has1 else { continue }

            // Ensure t0 is CCW before circumcircle check
            if inCircumcircle(points[Int(t0.x)], points[Int(t0.y)], points[Int(t0.z)], points[Int(o1)]) {
                guard segmentsProperlyIntersect(points[Int(u)], points[Int(v)], points[Int(o0)], points[Int(o1)]) else {
                    continue
                }
                var n0 = SIMD3(o0, o1, u)
                if orient2D(points[Int(n0.x)], points[Int(n0.y)], points[Int(n0.z)]) < 0 { n0 = SIMD3(o0, u, o1) }
                var n1 = SIMD3(o0, o1, v)
                if orient2D(points[Int(n1.x)], points[Int(n1.y)], points[Int(n1.z)]) < 0 { n1 = SIMD3(o0, v, o1) }
                if orient2D(points[Int(n0.x)], points[Int(n0.y)], points[Int(n0.z)]) > 1e-14,
                   orient2D(points[Int(n1.x)], points[Int(n1.y)], points[Int(n1.z)]) > 1e-14 {
                    triangles[i0] = n0
                    triangles[i1] = n1
                }
            }
        }
    }
}

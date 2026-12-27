//
//  Geometry2D+Segment.swift
//  MUTE — Double-precision 2D flat segments, mesh primitives, and refinement
//
import Foundation
import simd

extension Geometry2D {
    /// Flat 2D boundary line segment in double precision.
    /// Tangent is `p1 - p0`; default normal `(tangent.y, -tangent.x) / length` points to the right of `p0 -> p1`
    /// (i.e. outward for a CCW closed contour).
    public struct Segment: Sendable, Hashable {
        public let p0: SIMD2<Float64>
        public let p1: SIMD2<Float64>

        @inlinable
        public init(p0: SIMD2<Float64>, p1: SIMD2<Float64>) {
            self.p0 = p0
            self.p1 = p1
        }

        @inlinable
        public init(_ edge: any Geometry2D.Edge) {
            self.p0 = edge.sample(at: 0.0).position
            self.p1 = edge.sample(at: 1.0).position
        }

        @inlinable
        public var centroid: SIMD2<Float64> {
            0.5 * (p0 + p1)
        }

        @inlinable
        public var tangent: SIMD2<Float64> {
            p1 - p0
        }

        @inlinable
        public var length: Float64 {
            simd.distance(p0, p1)
        }

        @inlinable
        public var normal: SIMD2<Float64> {
            let t = p1 - p0
            let l = simd.length(t)
            return l > 0 ? SIMD2<Float64>(t.y, -t.x) / l : .zero
        }

        @inlinable
        public var reversed: Self {
            .init(p0: p1, p1: p0)
        }

        @inlinable
        public func translated(by offset: SIMD2<Float64>) -> Self {
            .init(p0: p0 + offset, p1: p1 + offset)
        }

        @inlinable
        public func scaled(by factor: Float64) -> Self {
            .init(p0: p0 * factor, p1: p1 * factor)
        }

        @inlinable
        public func scaled(by factor: SIMD2<Float64>) -> Self {
            .init(p0: p0 * factor, p1: p1 * factor)
        }

        @inlinable
        public func rotated(by radians: Float64) -> Self {
            let c = cos(radians)
            let s = sin(radians)
            return .init(
                p0: SIMD2(c * p0.x - s * p0.y, s * p0.x + c * p0.y),
                p1: SIMD2(c * p1.x - s * p1.y, s * p1.x + c * p1.y)
            )
        }

        public func refined(maxEdgeLength: Float64) -> Array<Self> {
            guard maxEdgeLength > 0 else { return [self] }
            let count = max(1, Int(ceil(length / maxEdgeLength)))
            return refine(for: count)
        }
    }
}

extension Geometry2D.Segment: Geometry2D.Edge {
    @inlinable
    public func sample(at τ: Float64) -> Geometry2D.Sample {
        .init(mix(p0, p1, t: τ), p1 - p0, .zero)
    }

    public func refine(for count: Int) -> Array<Self> {
        let n = max(1, count)
        return (0..<n).map { i in
            let t0 = Float64(i) / Float64(n)
            let t1 = Float64(i + 1) / Float64(n)
            return Self(p0: mix(p0, p1, t: t0), p1: mix(p0, p1, t: t1))
        }
    }

    public func anchors(for count: Int) -> Array<Float64> {
        guard count > 1 else { return [0.0] }
        return (0..<count).map { Float64($0) / Float64(count - 1) }
    }

    @inlinable
    public var revered: Self { reversed }
}

// MARK: - 2D Mesh Builders

extension Geometry2D.Mesh {
    /// Subdivided straight line segment from `start` to `end`.
    public static func line(from start: SIMD2<Float64>,
                            to end: SIMD2<Float64>,
                            maxEdgeLength: Float64) -> Array<Geometry2D.Segment> {
        Geometry2D.Segment(p0: start, p1: end).refined(maxEdgeLength: maxEdgeLength)
    }

    /// Closed CCW polygon (outward normals) with optional edge-length refinement.
    public static func polygon(vertices: Array<SIMD2<Float64>>,
                               closed: Bool = true,
                               maxEdgeLength: Float64? = nil) -> Array<Geometry2D.Segment> {
        guard vertices.count >= 2 else { return [] }
        var segments: Array<Geometry2D.Segment> = []
        let count = closed ? vertices.count : vertices.count - 1
        segments.reserveCapacity(count)
        for i in 0..<count {
            let p0 = vertices[i]
            let p1 = vertices[(i + 1) % vertices.count]
            let seg = Geometry2D.Segment(p0: p0, p1: p1)
            if let maxLen = maxEdgeLength {
                segments.append(contentsOf: seg.refined(maxEdgeLength: maxLen))
            } else {
                segments.append(seg)
            }
        }
        return segments
    }

    /// Closed CCW circle (outward normals) with explicit segment count.
    public static func circle(center: SIMD2<Float64> = .zero,
                              radius: Float64,
                              segments count: Int) -> Array<Geometry2D.Segment> {
        let n = max(3, count)
        let verts = (0..<n).map { i -> SIMD2<Float64> in
            let th = 2.0 * .pi * Float64(i) / Float64(n)
            return center + SIMD2(radius * cos(th), radius * sin(th))
        }
        return polygon(vertices: verts, closed: true)
    }

    /// Closed CCW circle (outward normals) with segment length <= `maxEdgeLength`.
    public static func circle(center: SIMD2<Float64> = .zero,
                              radius: Float64,
                              maxEdgeLength: Float64) -> Array<Geometry2D.Segment> {
        let n = max(8, Int(ceil(2.0 * .pi * radius / max(maxEdgeLength, 1e-9))))
        return circle(center: center, radius: radius, segments: n)
    }

    /// Closed CCW axis-aligned rectangle (outward normals).
    public static func rectangle(min lo: SIMD2<Float64>,
                                 max hi: SIMD2<Float64>,
                                 maxEdgeLength: Float64? = nil) -> Array<Geometry2D.Segment> {
        let verts = [
            SIMD2<Float64>(lo.x, lo.y),
            SIMD2<Float64>(hi.x, lo.y),
            SIMD2<Float64>(hi.x, hi.y),
            SIMD2<Float64>(lo.x, hi.y),
        ]
        return polygon(vertices: verts, closed: true, maxEdgeLength: maxEdgeLength)
    }

    /// Closed CCW rectangle specified by center and size (outward normals).
    public static func rectangle(center: SIMD2<Float64> = .zero,
                                 size: SIMD2<Float64>,
                                 maxEdgeLength: Float64? = nil) -> Array<Geometry2D.Segment> {
        let half = 0.5 * size
        return rectangle(min: center - half, max: center + half, maxEdgeLength: maxEdgeLength)
    }

    /// Regular 2D double-precision receiver grid (x-major: x varies fastest or y-outer, x-inner).
    public static func grid(x: ClosedRange<Float64>, nx: Int,
                            y: ClosedRange<Float64>, ny: Int) -> Array<SIMD2<Float64>> {
        guard nx > 0, ny > 0 else { return [] }
        var points: Array<SIMD2<Float64>> = []
        points.reserveCapacity(nx * ny)
        for iy in 0..<ny {
            let ty = ny > 1 ? Float64(iy) / Float64(ny - 1) : 0.5
            let py = y.lowerBound + (y.upperBound - y.lowerBound) * ty
            for ix in 0..<nx {
                let tx = nx > 1 ? Float64(ix) / Float64(nx - 1) : 0.5
                let px = x.lowerBound + (x.upperBound - x.lowerBound) * tx
                points.append(SIMD2(px, py))
            }
        }
        return points
    }
}

extension Sequence where Element == Geometry2D.Segment {
    public func reversedBoundary() -> Array<Geometry2D.Segment> {
        map(\.reversed).reversed()
    }

    public func refined(maxEdgeLength: Float64) -> Array<Geometry2D.Segment> {
        flatMap { $0.refined(maxEdgeLength: maxEdgeLength) }
    }

    public func translated(by offset: SIMD2<Float64>) -> Array<Geometry2D.Segment> {
        map { $0.translated(by: offset) }
    }

    public func scaled(by factor: Float64) -> Array<Geometry2D.Segment> {
        map { $0.scaled(by: factor) }
    }

    public func rotated(by radians: Float64) -> Array<Geometry2D.Segment> {
        map { $0.rotated(by: radians) }
    }
}

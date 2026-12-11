//
//  Geometry2D+Line.swift
//  MUTE
//
//  Created by Kota on 6/5/26.
//
import func simd.mix
import func simd.simd_mix
import func simd.fma
import func simd.distance
import func simd.__sincospif_stret
import func simd.ceil
import func simd.length
import typealias Accelerate.vDSP
extension Geometry2D {
    public struct Line { // less than 24-bytes for [Existential Container Limit](https://docs.swift.org/compiler/documentation/diagnostics/existential-type/)
        @usableFromInline let pₛ: SIMD2<Float32>
        @usableFromInline let pₜ: SIMD2<Float32>
    }
}
extension Geometry2D.Line: Geometry2D.Edge {
    @inlinable@inline(__always)@_transparent
    public func sample(at τ: Float64) -> Geometry2D.Sample {
        .init(mix(.init(pₛ), .init(pₜ), t: τ), .init(pₜ) - .init(pₛ), .zero)
    }
    @inline(__always)
    public func refine(for count: Int) -> Array<Self> {
        let x = vDSP.ramp(in: .init(uncheckedBounds: (pₛ.x, pₜ.x)), count: count + 1)
        let y = vDSP.ramp(in: .init(uncheckedBounds: (pₛ.y, pₜ.y)), count: count + 1)
        return switch zip(x, y).map(SIMD2<Float32>.init(x:y:)) {
        case let anchor:
            zip(anchor.dropLast(), anchor.dropFirst()).map(Self.init(pₛ:pₜ:))
        }
    }
    @inlinable@inline(__always)@_transparent
    public func anchors(for count: Int) -> Array<Float64> {
        vDSP.ramp(in: 0...1, count: count)
    }
    @inlinable@inline(__always)@_transparent
    public var length: Float64 {
        distance(.init(pₛ), .init(pₜ))
    }
    public var revered: Self {
        .init(pₛ: pₜ, pₜ: pₛ)
    }
}
extension Geometry2D.Line {
    public static func Arc(centre: SIMD2<Float32>, radius: Float32, radian π: ClosedRange<Float32>, segment count: Int) -> Array<Self> {
        let vertices = π.sample(count: count).map {
            let e = __sincospif_stret($0)
            return fma(.init(e.__cosval, e.__sinval), .init(repeating: radius), centre)
        }
        return zip(vertices.dropLast(), vertices.dropFirst()).map(Self.init(pₛ:pₜ:))
    }
    public static func Arc(centre: SIMD2<Float32>, radius: Float32, radian π: ClosedRange<Float32>, interval: Float32) -> Array<Self> {
        Arc(centre: centre, radius: radius, radian: π, segment: .init(ceil(.pi * radius * ( π.upperBound - π.lowerBound ) / interval)))
    }
    public static func Mesh(from start: SIMD2<Float32>, to end: SIMD2<Float32>, segment count: Int) -> Array<Self> {
        let vertices = (0...count).map {
            mix(start, end, t: Float32($0) / Float32(count))
        }
        return zip(vertices.dropLast(), vertices.dropFirst()).map(Self.init(pₛ:pₜ:))
    }
    public static func Mesh(from start: SIMD2<Float32>, to end: SIMD2<Float32>, interval: Float32) -> Array<Self> {
        Mesh(from: start, to: end, segment: .init(ceil(distance(end, start) / interval)))
    }
}
extension Array where Element == Geometry2D.Line {
    public init(polygonizing edge: any Geometry2D.Edge, count: Int) {
        let τ = edge.anchors(for: count + 1).map(edge.sample(at:)).map(\.position).map(SIMD2<Float32>.init)
        self = zip(τ.dropLast(), τ.dropFirst()).map(Geometry2D.Line.init(pₛ:pₜ:))
    }
}

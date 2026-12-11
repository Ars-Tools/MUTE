//
//  Geometry2D+Arc.swift
//  MUTE
//
//  Created by Kota on 7/8/26.
//
import func simd.abs
import func simd.fma
import func simd.simd_mix
import func simd.simd_length
import func simd.__sincospi_stret
import typealias Accelerate.vDSP
extension Geometry2D {
    public struct Arc {
        @usableFromInline let centre: SIMD2<Float32>   // 8
        @usableFromInline let radian: SIMD2<Float32>   // 8, [0, 1)
        @usableFromInline let radius: Float32          // 4
    }
}
extension Geometry2D.Arc {
    public init(x: Float32, y: Float32, r: Float32, θ: ClosedRange<Float32>) {
        centre = .init(x, y)
        radius = r
        radian = .init(θ.lowerBound, θ.upperBound)
    }
}
extension Geometry2D.Arc: Geometry2D.Edge {
    @inlinable@inline(__always)@_transparent
    public var length: Float64 {
        .init(radius * abs(radian.y - radian.x)) * 2.0 * .pi
    }
    @inline(__always)
    public func refine(for count: Int) -> Array<Self> {
        let anchor = vDSP.ramp(in: ClosedRange<Float32>(uncheckedBounds: (radian.x, radian.y)), count: count + 1)
        return zip(anchor.dropLast(), anchor.dropFirst()).map {
            .init(centre: centre, radian: .init($0, $1), radius: radius)
        }
    }
    @inlinable@inline(__always)@_transparent
    public func anchors(for count: Int) -> Array<Float64> {
        vDSP.ramp(in: 0...1, count: count)
    }
    @inlinable@inline(__always)@_transparent
    public func sample(at τ: Float64) -> Geometry2D.Sample {
        let r = switch __sincospi_stret(2.0 * simd_mix(.init(radian.x), .init(radian.y), τ)) {
        case let e:
                .init(e.__cosval, e.__sinval) * .init(radius)
        } as SIMD2<Float64>
        let ω = 2.0 * .pi * .init(radian.y - radian.x)
        return.init(
            r + .init(centre),
            .init(-r.y,  r.x) * ω,
            .init(-r.x, -r.y) * ω * ω,
        )
    }
    @inline(__always)
    public var revered: Self {
        .init(centre: centre, radian: .init(radian.y, radian.x), radius: radius)
    }
}

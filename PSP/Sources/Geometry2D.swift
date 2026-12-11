//
//  Geometry2D.swift
//  MUTE
//
//  Created by Kota on 6/5/26.
//
import func simd.normalize
import func simd.dot
import func simd.length
import func simd.length_squared
import func simd.ceil
public enum Geometry2D: Geometry {
    public typealias Vector = SIMD2<Float64>
    public struct Sample {
        public let position: SIMD2<Float64>
        public let gradient: SIMD2<Float64>
        public let acceleration: SIMD2<Float64>
    }
    public typealias Sampler = @Sendable (Int, UnsafePointer<Float64>, UnsafeMutablePointer<Sample>) -> Void
    public protocol Edge: Sendable, Hashable {
        associatedtype Reversed: Edge
        associatedtype Refined: Collection where Refined.Element: Edge
        // Geometry-Based Rules
        //  τ is in [0, 1]
        @inlinable func sample(at τ: Float64) -> Sample
        @inlinable func refine(for count: Int) -> Refined
        @inlinable func anchors(for count: Int) -> Array<Float64>
        @inlinable var length: Float64 { get }
        @inlinable var revered: Reversed { get }
    }
    public protocol Face: Sendable, Hashable {
        // barycentric coordinate (u, v) ∈ [0, 1]
        @inlinable func position(at τ: SIMD2<Float64>) -> SIMD2<Float64>
        @inlinable func tangents(at τ: SIMD2<Float64>) -> (u: SIMD2<Float64>, v: SIMD2<Float64>)
        @inlinable func jacobian(at τ: SIMD2<Float64>) -> Float64
        @inlinable var quadrature​​Order: SIMD2<Int> { get }
        @inlinable var reversed: Self { get }
    }
}
extension Geometry2D.Sample {
    @inlinable@inline(__always)@_transparent
    init<S: BinaryFloatingPoint & SIMDScalar>(_ p: SIMD2<S>, _ g: SIMD2<S>, _ a: SIMD2<S>) {
        position = .init(p)
        gradient = .init(g)
        acceleration = .init(a)
    }
    @inlinable@inline(__always)@_transparent
    var normal: SIMD2<Float64> {
        normalize(.init(gradient.y, -gradient.x))
    }
    @inlinable@inline(__always)@_transparent
    var jacobian: Float64 {
        length(gradient)
    }
    @inlinable@inline(__always)@_transparent
    var curvature: Float64 {
        dot(normal, acceleration) / length_squared(gradient)
    }
}
extension Geometry2D.Edge {
    @inlinable@inline(__always)@_transparent
    public func refine(Δ interval: Float64) -> Refined {
        refine(for: .init(ceil(length / interval)))
    }
}
extension Geometry2D.Face {
    @inlinable@inline(__always)@_transparent
    public func normal(at τ: SIMD2<Float64>) -> SIMD3<Float64> {
        .init(0, 0, 1)
    }
}
extension BidirectionalCollection where Element: Geometry2D.Edge {
    @inlinable
    public var revered: LazyMapSequence<ReversedCollection<Self>, Element.Reversed> {
        reversed().lazy.map(\.revered)
    }
}

//
//  Geometry3D+Tri.swift
//  MUTE
//
//  Created by Kota on 7/8/26.
//
import func simd.cross
import func simd.length

extension Geometry3D {
    public struct Tri<VBO: RandomAccessCollection & Sendable> where VBO.Element == SIMD3<Float32>, VBO.Index: BinaryInteger {
        @usableFromInline let vbo: VBO
        @usableFromInline let i0: UInt32
        @usableFromInline let i1: UInt32
        @usableFromInline let i2: UInt32

        @inlinable
        public init(vbo: VBO, i0: UInt32, i1: UInt32, i2: UInt32) {
            self.vbo = vbo
            self.i0 = i0
            self.i1 = i1
            self.i2 = i2
        }
    }
}

extension Geometry3D.Tri {
    @inlinable@inline(__always)@_transparent
    public func vertex(_ index: UInt32) -> Geometry3D.Point {
        .init(vbo[vbo.index(vbo.startIndex, offsetBy: Int(index))])
    }

    @inlinable@inline(__always)@_transparent
    public var x₀: Geometry3D.Point { vertex(i0) }

    @inlinable@inline(__always)@_transparent
    public var x₁: Geometry3D.Point { vertex(i1) }

    @inlinable@inline(__always)@_transparent
    public var x₂: Geometry3D.Point { vertex(i2) }

    @inlinable@inline(__always)@_transparent
    public var reversed: Self {
        .init(vbo: vbo, i0: i0, i1: i2, i2: i1)
    }
}

extension Geometry3D.Tri where VBO == Array<SIMD3<Float32>> {
    public init(x₀: Geometry3D.Point,
                x₁: Geometry3D.Point,
                x₂: Geometry3D.Point) {
        self.init(vbo: .init(arrayLiteral: .init(x₀), .init(x₁), .init(x₂)),
                  i0: 0,
                  i1: 1,
                  i2: 2)
    }
}

extension Geometry3D.Tri: Sendable {}
extension Geometry3D.Tri: Equatable where VBO: Equatable {}
extension Geometry3D.Tri: Hashable where VBO: Hashable {}

extension Geometry3D.Tri: Geometry3D.Face where VBO: Hashable {
    @inlinable@inline(__always)@_transparent
    public func sample(at ξ: SIMD2<Float64>) -> Geometry3D.Sample {
        let tangentU = x₁ - x₀
        let tangentV = x₂ - x₀
        return .init(position: x₀ + tangentU * ξ.x + tangentV * ξ.y,
                     tangentU: tangentU,
                     tangentV: tangentV,
                     accelerationUU: .zero,
                     accelerationUV: .zero,
                     accelerationVV: .zero)
    }

    @inlinable@inline(__always)@_transparent
    public var area: Float64 {
        length(cross(x₁ - x₀, x₂ - x₀)) / 2
    }
}

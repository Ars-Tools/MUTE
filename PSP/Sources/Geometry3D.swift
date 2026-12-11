//
//  Geometry3D.swift
//  MUTE
//
//  Created by Kota on 6/5/26.
//
import func simd.cross
import func simd.length
import func simd.normalize

public enum Geometry3D: Geometry {
    public typealias Vector = SIMD3<Float64>
    public typealias Point = SIMD3<Float64>

    public struct Sample: Sendable, Hashable {
        public let position: SIMD3<Float64>
        public let tangentU: SIMD3<Float64>
        public let tangentV: SIMD3<Float64>
        public let accelerationUU: SIMD3<Float64>
        public let accelerationUV: SIMD3<Float64>
        public let accelerationVV: SIMD3<Float64>

        @inlinable
        public init(position: SIMD3<Float64>,
                    tangentU: SIMD3<Float64>,
                    tangentV: SIMD3<Float64>,
                    accelerationUU: SIMD3<Float64>,
                    accelerationUV: SIMD3<Float64>,
                    accelerationVV: SIMD3<Float64>) {
            self.position = position
            self.tangentU = tangentU
            self.tangentV = tangentV
            self.accelerationUU = accelerationUU
            self.accelerationUV = accelerationUV
            self.accelerationVV = accelerationVV
        }
    }

    public protocol Face: Sendable, Hashable {
        @inlinable func sample(at ξ: SIMD2<Float64>) -> Sample
        @inlinable var area: Float64 { get }
    }
}

extension Geometry3D.Sample {
    @inlinable@inline(__always)@_transparent
    public var normal: SIMD3<Float64> {
        normalize(cross(tangentU, tangentV))
    }

    @inlinable@inline(__always)@_transparent
    public var jacobian: Float64 {
        length(cross(tangentU, tangentV))
    }
}

//
//  Extension+ClosedRanges.swift
//  MUTE
//
//  Created by Kota on 6/10/26.
//
import func simd.simd_mix
import func simd.fma
extension ClosedRange where Bound == Float32 {
    @inlinable
    func sample(count: Int) -> Array<Float32> {
        (0...count).map {
            simd_mix(lowerBound, upperBound, .init($0) / .init(count))
        }
    }
}
extension ClosedRange where Bound == Float64 {
    @inlinable
    func sample(count: Int) -> Array<Float64> {
        (0...count).map {
            simd_mix(lowerBound, upperBound, .init($0) / .init(count))
        }
    }
}

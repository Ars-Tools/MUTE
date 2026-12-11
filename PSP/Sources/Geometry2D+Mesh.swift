//
//  Geometry2D+Mesh.swift
//  MUTE
//
//  Created by Kota on 6/10/26.
//
import func simd.fma
import func simd.simd_mix
import func Layout.product
extension Geometry2D {
    public enum Mesh {}
}
import Accelerate
extension Geometry2D.Mesh {
    public static func Point(x: ClosedRange<Float32>, nx: Int,
                             y: ClosedRange<Float32>, ny: Int) -> Array<SIMD2<Float32>> {
        product(x.sample(count: nx), y.sample(count: ny)).map(SIMD2<Float32>.init(x:y:))
    }
}

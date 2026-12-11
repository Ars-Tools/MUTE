//
//  Extension+Complex128.swift
//  MUTE
//
//  Created by Kota on 6/9/26.
//
import func Accelerate.vDSP_mmovD
import func Accelerate.zlacgv_
import typealias Numerics.Complex128
import func simd.fma
import func simd.mix
import func Layout.flatten
import Complex
import MKL
import AltVec
import BLAS
import LAPACK
extension Complex128 {
    @inlinable@inline(__always)@_transparent
    static func*(lhs: Self, rhs: Magnitude) -> Self {
        .init(rawValue: mul(lhs.rawValue, rhs))
    }
    @inlinable@inline(__always)@_transparent
    static func/(lhs: Self, rhs: Magnitude) -> Self {
        .init(rawValue: div(lhs.rawValue, rhs))
    }
}
@inlinable@inline(__always)@_transparent
func fma(_ x: Complex128.Magnitude, _ y: Complex128, _ z: Complex128) -> Complex128 {
    unsafeBitCast(fma(.init(repeating: x),
                      unsafeBitCast(y, to: SIMD2<Complex128.Magnitude>.self),
                      unsafeBitCast(z, to: SIMD2<Complex128.Magnitude>.self)),
                  to: Complex128.self)
}
@inlinable
func mix(_ x: Complex128, _ y: Complex128, τ: Complex128.Magnitude) -> Complex128 {
    unsafeBitCast(mix(unsafeBitCast(x, to: SIMD2<Complex128.Magnitude>.self),
                      unsafeBitCast(y, to: SIMD2<Complex128.Magnitude>.self),
                      t: τ), to: Complex128.self)
}
@inlinable
func mcopy(m: Int, n: Int,
           x: UnsafePointer<Complex128>, ldx: Optional<Int> = .none,
           y: UnsafeMutablePointer<Complex128>, ldy: Optional<Int> = .none) {
    vDSP_mmovD(.init(.init(x)),
               .init(.init(y)),
               2 * .init(m), .init(n),
               2 * .init(ldx ?? m), 2 * .init(ldy ?? m))
}
@inlinable
func mcopy(m: Int, n: Int,
           x: UnsafePointer<Complex128>, ldx: SIMD2<Int>,
           y: UnsafeMutablePointer<Complex128>, ldy: SIMD2<Int>) {
    let (length, stride, offset) = flatten(shape: [m, n],
                                           xs: withUnsafeBytes(of: ldx) { $0.withMemoryRebound(to: Int.self, Array.init) },
                                           ys: withUnsafeBytes(of: ldy) { $0.withMemoryRebound(to: Int.self, Array.init) })
    for offset in offset {
        copy(length,
             UnsafePointer<Complex128.RawValue>(.init(x.advanced(by: offset.x))), stride.x,
             UnsafeMutablePointer<Complex128.RawValue>(.init(y.advanced(by: offset.y))), stride.y)
    }
}
@inlinable
func mconj(m: Int, n: Int,
           x: UnsafePointer<Complex128>, ldx: SIMD2<Int>,
           y: UnsafeMutablePointer<Complex128>, ldy: SIMD2<Int>) {
    let (length, stride, offset) = flatten(shape: [m, n],
                                           xs: withUnsafeBytes(of: ldx) { $0.withMemoryRebound(to: Int.self, Array.init) },
                                           ys: withUnsafeBytes(of: ldy) { $0.withMemoryRebound(to: Int.self, Array.init) })
    for offset in offset {
        copy(length,
             UnsafePointer<Complex128.RawValue>(.init(x.advanced(by: offset.x))), stride.x,
             UnsafeMutablePointer<Complex128.RawValue>(.init(y.advanced(by: offset.y))), stride.y)
        lacgv(length,
              UnsafeMutablePointer<Complex128.RawValue>(.init(y.advanced(by: offset.y))), stride.y)
    }
}
@inlinable@inline(__always)@_transparent
func mm(m: Int, n: Int, k: Int,
             α: Complex128,
             A: UnsafePointer<Complex128>, ld ldA: Int, op opA: op_t,
             B: UnsafePointer<Complex128>, ld ldB: Int, op opB: op_t,
             β: Complex128,
             C: UnsafeMutablePointer<Complex128>, ld ldC: Int) {
    gemm(m, n, k,
         α.rawValue,
         A.pointer(to: \.rawValue).unsafelyUnwrapped, ldA, opA,
         B.pointer(to: \.rawValue).unsafelyUnwrapped, ldB, opB,
         β.rawValue,
         .init(mutating: C.pointer(to: \.rawValue).unsafelyUnwrapped), ldC)
}

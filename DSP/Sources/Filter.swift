//
//  Filter.swift
//  MUTE
//
//  Created by Kota on 9/24/26.
//
@preconcurrency import protocol Accelerate.AccelerateBuffer
public protocol FilterScalar: Numeric, Sendable {}
extension Float16: FilterScalar {}
extension Float32: FilterScalar {}
extension Float64: FilterScalar {}
extension Int: FilterScalar {}
extension Int8: FilterScalar {}
extension Int16: FilterScalar {}
extension Int32: FilterScalar {}
extension Int64: FilterScalar {}
extension UInt: FilterScalar {}
extension UInt8: FilterScalar {}
extension UInt16: FilterScalar {}
extension UInt32: FilterScalar {}
extension UInt64: FilterScalar {}
public enum Filter {
    public protocol TransferFunction<Scalar>: Sendable {
        associatedtype Scalar: Numeric & Sendable
        associatedtype A: AccelerateBuffer<Scalar> & RandomAccessCollection<Scalar> & Sendable where A.Index == Int
        associatedtype B: AccelerateBuffer<Scalar> & RandomAccessCollection<Scalar> & Sendable where B.Index == Int
        associatedtype TransferFunctionCoefficients: Signal<(b: B, a: A)>
        @inlinable func coefficients(for Tₛ: CMTime) -> TransferFunctionCoefficients
        @inlinable var counts: SIMD2<Int> { get }
    }
}
extension CollectionOfOne: @retroactive AccelerateBuffer {
    public func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Element>) throws -> R) rethrows -> R {
        try span.withUnsafeBufferPointer(body)
    }
}
extension Filter {
    public protocol Kernel<Scalar>: TransferFunction where A == CollectionOfOne<Scalar> {
        associatedtype KernelCoefficients: Signal<B>
        @inlinable func coefficient(for Tₛ: CMTime) -> KernelCoefficients
        var count: Int { get }
    }
}
extension Filter.Kernel {
    @inlinable
    public func coefficients(for Tₛ: CMTime) -> MapSignal<KernelCoefficients, (b: B, a: A)> {
        coefficient(for: Tₛ).map {
            (b: $0, a: CollectionOfOne<Scalar>(1))
        }
    }
    @inlinable
    public var counts: SIMD2<Int> {
        .init(count, 1)
    }
}
extension Array: Filter.TransferFunction & Filter.Kernel where Element: FilterScalar {
    public typealias Scalar = Element
    public typealias B = Array<Scalar>
    @inlinable
    public func coefficient(for Tₛ: CMTime) -> JustSignal<B> {
        JustSignal(self)
    }
}
extension ArraySlice: Filter.TransferFunction & Filter.Kernel where Element: FilterScalar {
    public typealias Scalar = Element
    public typealias B = ArraySlice<Scalar>
    @inlinable
    public func coefficient(for Tₛ: CMTime) -> JustSignal<B> {
        JustSignal(self)
    }
}

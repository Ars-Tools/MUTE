//
//  Filter.swift
//  MUTE.DSP — Transfer-Function, FIR Kernel, & Cascaded Biquad Series Protocols
//

@preconcurrency import Accelerate
import CoreMedia
import Foundation
import Signal
import simd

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

extension CollectionOfOne: @retroactive AccelerateBuffer {
	public func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Element>) throws -> R) rethrows -> R {
		try span.withUnsafeBufferPointer(body)
	}
}

extension SIMD2: @retroactive RandomAccessCollection {
	@inlinable public var startIndex: Int { 0 }
	@inlinable public var endIndex: Int { scalarCount }
	@inlinable public var count: Int { scalarCount }
}

extension SIMD3: @retroactive RandomAccessCollection {
	@inlinable public var startIndex: Int { 0 }
	@inlinable public var endIndex: Int { scalarCount }
	@inlinable public var count: Int { scalarCount }
}

extension SIMD2: @retroactive AccelerateBuffer {
	public func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Scalar>) throws -> R) rethrows -> R {
		try Swift.withUnsafeBytes(of: self) { try $0.withMemoryRebound(to: Scalar.self, body) }
	}
}

extension SIMD3: @retroactive AccelerateBuffer {
	public func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Scalar>) throws -> R) rethrows -> R {
		try Swift.withUnsafeBytes(of: self) { try $0.withMemoryRebound(to: Scalar.self, body) }
	}
}

@inlinable
@inline(__always)
public func sampleIntervalCMTime(sampleRate: Float64) -> CMTime {
	let scale = Int32(clamping: Int(sampleRate.rounded()))
	if Swift.abs(sampleRate - Float64(scale)) < 1e-6 && scale > 0 {
		return CMTime(value: 1, timescale: scale)
	}
	return CMTime(seconds: 1.0 / sampleRate, preferredTimescale: 1_000_000_000)
}

public enum Filter {
	public protocol TransferFunction<Scalar>: Sendable {
		associatedtype Scalar: Numeric & Sendable
		associatedtype A: AccelerateBuffer<Scalar> & RandomAccessCollection<Scalar> & Sendable where A.Index == Int
		associatedtype B: AccelerateBuffer<Scalar> & RandomAccessCollection<Scalar> & Sendable where B.Index == Int
		associatedtype TransferFunctionCoefficients: Signal<(b: B, a: A)>
		@inlinable func coefficients(for Tₛ: CMTime) -> TransferFunctionCoefficients
		@inlinable var counts: SIMD2<Int> { get }
	}

	public protocol Kernel<Scalar>: TransferFunction where A == CollectionOfOne<Scalar> {
		associatedtype KernelCoefficients: Signal<B>
		@inlinable func coefficient(for Tₛ: CMTime) -> KernelCoefficients
		var count: Int { get }
	}

	public protocol BiquadSeries<Scalar>: TransferFunction where Scalar: SIMDScalar, SIMD3<Scalar>: Sendable {
		associatedtype BiquadSeriesCollection: Collection<(b: SIMD3<Scalar>, a: SIMD3<Scalar>)> & Sendable
		associatedtype BiquadSeriesCoefficients: Signal<(Range<Int>, BiquadSeriesCollection)>
		@inlinable func coefficients(for Tₛ: CMTime) -> BiquadSeriesCoefficients
		@inlinable var count: Int { get }
	}
}

extension Filter.TransferFunction {
	@inlinable
	public func coefficients(sampleRate: Float64) -> TransferFunctionCoefficients {
		coefficients(for: sampleIntervalCMTime(sampleRate: sampleRate))
	}
}

extension Filter.Kernel {
	@inlinable
	public func coefficients(for Tₛ: CMTime) -> MapSignal<KernelCoefficients, (b: B, a: A)> {
		coefficient(for: Tₛ).map { (b: $0, a: CollectionOfOne<Scalar>(1)) }
	}

	@inlinable
	public func coefficient(sampleRate: Float64) -> KernelCoefficients {
		coefficient(for: sampleIntervalCMTime(sampleRate: sampleRate))
	}

	@inlinable
	public var counts: SIMD2<Int> {
		SIMD2<Int>(count, 1)
	}
}

extension Filter.BiquadSeries {
	@inlinable
	public var counts: SIMD2<Int> {
		SIMD2<Int>(1 + 2 * count, 1 + 2 * count)
	}

	@inlinable
	func scan(for Tₛ: CMTime) -> ScanSignal<BiquadSeriesCoefficients, [(b: SIMD3<Scalar>, a: SIMD3<Scalar>)]> {
		coefficients(for: Tₛ).scan(Array(repeating: (
			b: SIMD3<Scalar>(1, 0, 0),
			a: SIMD3<Scalar>(1, 0, 0)
		), count: count)) { acc, update in
			var y = acc
			y.replaceSubrange(update.0.clamped(to: y.startIndex..<y.endIndex), with: update.1)
			return y
		}
	}
}

extension Filter.BiquadSeries where Scalar == Float64 {
	@inlinable
	public func coefficients(for Tₛ: CMTime) -> MapSignal<ScanSignal<BiquadSeriesCoefficients, [(b: SIMD3<Scalar>, a: SIMD3<Scalar>)]>, (b: [Scalar], a: [Scalar])> {
		scan(for: Tₛ).map { sections in
			sections.reduce(([1.0], [1.0])) { acc, sec in
				let (B, A) = acc
				var nextB = [Float64](repeating: 0.0, count: B.count + 2)
				var nextA = [Float64](repeating: 0.0, count: A.count + 2)
				for (tau, k) in sec.b.enumerated() {
					for i in 0..<B.count { nextB[tau + i] += B[i] * k }
				}
				for (tau, k) in sec.a.enumerated() {
					for i in 0..<A.count { nextA[tau + i] += A[i] * k }
				}
				return (nextB, nextA)
			}
		}
	}
}

extension Filter.BiquadSeries where Scalar == Float32 {
	@inlinable
	public func coefficients(for Tₛ: CMTime) -> MapSignal<ScanSignal<BiquadSeriesCoefficients, [(b: SIMD3<Scalar>, a: SIMD3<Scalar>)]>, (b: [Scalar], a: [Scalar])> {
		scan(for: Tₛ).map { sections in
			sections.reduce(([Float32(1.0)], [Float32(1.0)])) { acc, sec in
				let (B, A) = acc
				var nextB = [Float32](repeating: 0.0, count: B.count + 2)
				var nextA = [Float32](repeating: 0.0, count: A.count + 2)
				for (tau, k) in sec.b.enumerated() {
					for i in 0..<B.count { nextB[tau + i] += B[i] * k }
				}
				for (tau, k) in sec.a.enumerated() {
					for i in 0..<A.count { nextA[tau + i] += A[i] * k }
				}
				return (nextB, nextA)
			}
		}
	}
}

extension Array: Filter.TransferFunction & Filter.Kernel where Element: FilterScalar {
	public typealias Scalar = Element
	public typealias B = [Scalar]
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

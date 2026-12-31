//
//  Protocol+Frequency.swift
//  MUTE.DSP — Physical (Hz) & Normalized (Cycles/Sample) Frequency Protocol
//

import CoreMedia
import Numerics
import Synchronization

public protocol Frequency: Sendable, Comparable, Equatable, AdditiveArithmetic {
	@inlinable func multiply(time: CMTime) -> CMTime
	@inlinable func increment(for time: CMTime) -> Float64
	@inlinable func increment(sampleRate: Float64) -> Float64
}

extension Frequency {
	@inlinable
	@inline(__always)
	public func increment(for time: CMTime) -> Float64 {
		CMTimeGetSeconds(multiply(time: time))
	}
}

extension Int32: Frequency {
	@inlinable
	@inline(__always)
	public func multiply(time: CMTime) -> CMTime {
		CMTimeMultiply(time, multiplier: self)
	}

	@inlinable
	@inline(__always)
	public func increment(sampleRate: Float64) -> Float64 {
		Float64(self) / sampleRate
	}
}

extension Int: Frequency {
	@inlinable
	@inline(__always)
	public func multiply(time: CMTime) -> CMTime {
		CMTimeMultiply(time, multiplier: Int32(clamping: self))
	}

	@inlinable
	@inline(__always)
	public func increment(sampleRate: Float64) -> Float64 {
		Float64(self) / sampleRate
	}
}

extension Rational64: Frequency {
	@inlinable
	@inline(__always)
	public func multiply(time: CMTime) -> CMTime {
		CMTimeMultiplyByRatio(time, multiplier: numerator, divisor: denominator)
	}

	@inlinable
	@inline(__always)
	public func increment(sampleRate: Float64) -> Float64 {
		(Float64(numerator) / Float64(denominator)) / sampleRate
	}
}

extension Float64: Frequency {
	@inlinable
	@inline(__always)
	public func multiply(time: CMTime) -> CMTime {
		CMTimeMultiplyByFloat64(time, multiplier: self)
	}

	@inlinable
	@inline(__always)
	public func increment(sampleRate: Float64) -> Float64 {
		self / sampleRate
	}
}

extension Float32: Frequency {
	@inlinable
	@inline(__always)
	public func multiply(time: CMTime) -> CMTime {
		CMTimeMultiplyByFloat64(time, multiplier: Float64(self))
	}

	@inlinable
	@inline(__always)
	public func increment(sampleRate: Float64) -> Float64 {
		Float64(self) / sampleRate
	}
}

/// Sample-rate-independent normalized frequency (cycles per sample).
public struct AngularFrequency: RawRepresentable, Sendable, BitwiseCopyable, Equatable, Hashable, AtomicRepresentable {
	public let rawValue: Rational128

	@inlinable
	public init(rawValue value: Rational128) {
		rawValue = value
	}

	@inlinable
	public init(numerator: some BinaryInteger, denominator: some BinaryInteger) {
		rawValue = .init(numerator: .init(numerator), denominator: .init(denominator))
	}
}

extension AngularFrequency: AdditiveArithmetic, Comparable {
	public static let zero = AngularFrequency(rawValue: .zero)

	@inlinable @inline(__always) public static func + (lhs: Self, rhs: Self) -> Self { .init(rawValue: lhs.rawValue + rhs.rawValue) }
	@inlinable @inline(__always) public static func - (lhs: Self, rhs: Self) -> Self { .init(rawValue: lhs.rawValue - rhs.rawValue) }
	@inlinable @inline(__always) public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }
}

extension AngularFrequency: Frequency {
	@inlinable
	@inline(__always)
	public func multiply(time: CMTime) -> CMTime {
		.init(value: .init(rawValue.numerator), timescale: .init(rawValue.denominator))
	}

	@inlinable
	@inline(__always)
	public func increment(sampleRate: Float64) -> Float64 {
		Float64(rawValue.numerator) / Float64(rawValue.denominator)
	}
}

// MARK: - Unit Scaling Nodes (`Ne` — Structural / Sample-Rate Factor)

public enum FrequencyUnit {
	public struct HzToNormalized: Sendable {
		public init() {}
	}
	public struct NormalizedToHz: Sendable {
		public init() {}
	}

	public struct Ne<Source: Stream, Direction: Sendable>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let factor: Float64
		public let isForward: Bool

		public init(source: Source, factor: Float64 = 1.0, isForward: Bool) {
			self.source = source
			self.factor = factor
			self.isForward = isForward
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let chCount = upstream.count
			let scale = Element(isForward ? (factor / sampleRate) : (factor * sampleRate))
			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: upstream.workspaceByteCount
			) { ctx, out in
				upstream.render(ctx, out)
				let n = ctx.frameCount
				for ch in 0..<chCount {
					let ptr = out.channelPointer(ch)
					Element.Scale(x: ptr, inc: 1, y: scale, z: ptr, inc: 1, length: n)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), factor: factor, isForward: isForward)
		}
	}
}

public func θ<S: Stream>(hz source: S) -> FrequencyUnit.Ne<S, FrequencyUnit.HzToNormalized> {
	FrequencyUnit.Ne(source: source, factor: 1.0, isForward: true)
}

public func hz<S: Stream>(θ source: S) -> FrequencyUnit.Ne<S, FrequencyUnit.NormalizedToHz> {
	FrequencyUnit.Ne(source: source, factor: 1.0, isForward: false)
}

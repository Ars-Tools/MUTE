//
//  Protocol+Duration.swift
//  MUTE.DSP — Sample-Count & Time-Interval Duration Protocol
//

import CLK
import CoreMedia
import Numerics
import Synchronization

public protocol Duration: Sendable, Comparable, Equatable, AdditiveArithmetic {
	@inlinable func divide(by time: CMTime) -> (quotient: Int, remainder: CMTime)
	@inlinable func samples(for duration: CMTime) -> Int
	@inlinable func samples(sampleRate: Float64) -> Int
	@inlinable func exactSamples(sampleRate: Float64) -> Float64
}

extension Duration {
	@inlinable
	public func samples(for duration: CMTime) -> Int {
		if !duration.isNumeric || duration.value == 0 {
			return samples(sampleRate: 1.0)
		}
		let (q, r) = divide(by: duration)
		return q + Int(r.convertScale(1, method: .roundHalfAwayFromZero).value)
	}

	@inlinable
	public func samples(sampleRate: Float64) -> Int {
		Int(exactSamples(sampleRate: sampleRate).rounded(.toNearestOrAwayFromZero))
	}
}

extension CMTime: Duration {
	@inlinable
	public func divide(by time: CMTime) -> (quotient: Int, remainder: CMTime) {
		times(of: time, rounding: .none)
	}

	@inlinable
	public func exactSamples(sampleRate: Float64) -> Float64 {
		guard isNumeric else { return 0 }
		return CMTimeGetSeconds(self) * sampleRate
	}
}

extension Swift.Duration: Duration {
	@inlinable
	public func divide(by time: CMTime) -> (quotient: Int, remainder: CMTime) {
		CMTime(duration: self).divide(by: time)
	}

	@inlinable
	public func exactSamples(sampleRate: Float64) -> Float64 {
		let c = components
		let secs = Float64(c.seconds) + Float64(c.attoseconds) * 1e-18
		return secs * sampleRate
	}
}

extension Float64: Duration {
	@inlinable
	public func divide(by time: CMTime) -> (quotient: Int, remainder: CMTime) {
		CMTime(seconds: self, preferredTimescale: max(1, time.timescale)).divide(by: time)
	}

	@inlinable
	public func exactSamples(sampleRate: Float64) -> Float64 {
		self * sampleRate
	}
}

/// Sample-rate-independent discrete sample count.
@frozen
public struct Samples: RawRepresentable, Sendable, BitwiseCopyable, Equatable, Hashable, AtomicRepresentable {
	public let rawValue: Int

	@inlinable
	@inline(__always)
	public init(rawValue value: Int) {
		rawValue = value
	}

	@inlinable
	@inline(__always)
	public init(_ value: Int) {
		rawValue = value
	}
}

extension Samples: AdditiveArithmetic, Comparable {
	public static let zero = Samples(rawValue: 0)

	@inlinable @inline(__always) public static func + (lhs: Self, rhs: Self) -> Self { .init(rawValue: lhs.rawValue + rhs.rawValue) }
	@inlinable @inline(__always) public static func - (lhs: Self, rhs: Self) -> Self { .init(rawValue: lhs.rawValue - rhs.rawValue) }
	@inlinable @inline(__always) public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }
}

extension Samples: Duration {
	@inlinable
	@inline(__always)
	public func divide(by time: CMTime) -> (quotient: Int, remainder: CMTime) {
		(rawValue, .zero)
	}

	@inlinable
	@inline(__always)
	public func samples(for duration: CMTime) -> Int {
		rawValue
	}

	@inlinable
	@inline(__always)
	public func samples(sampleRate: Float64) -> Int {
		rawValue
	}

	@inlinable
	@inline(__always)
	public func exactSamples(sampleRate: Float64) -> Float64 {
		Float64(rawValue)
	}
}

extension Samples: ExpressibleByIntegerLiteral {
	@inlinable
	@inline(__always)
	public init(integerLiteral value: Int) {
		rawValue = value
	}
}

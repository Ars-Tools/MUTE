//
//  Error.swift
//  MUTE.DSP
//

import Foundation

/// Errors thrown exclusively during single-pass `Stream.callAsFunction(sampleRate:capacity:)` validation.
/// Symbolic graph construction (`init`, operators, `@resultBuilder` DSLs) never throws.
public enum DSPError: Swift.Error, Equatable, Sendable {
	case invalidChannelCount(Int)
	case incompatibleChannelBroadcast(lhs: Int, rhs: Int)
	case invalidSampleRate(Float64)
	case invalidCapacity(Int)
	case unboundSource
	case unbufferedFeedbackCycle
	case allocationFailed(String)
	case invalidConfiguration(String)
}

@inlinable
@inline(__always)
public func validateStreamSetup(sampleRate: Float64, capacity: Int) throws {
	guard sampleRate.isFinite && sampleRate > 0 else {
		throw DSPError.invalidSampleRate(sampleRate)
	}
	guard capacity > 0 else {
		throw DSPError.invalidCapacity(capacity)
	}
}

/// Strict `1/N` channel broadcast rule:
/// - `1 × 1 -> 1`
/// - `N × 1 -> N`
/// - `1 × N -> N`
/// - `N × N -> N`
/// Any `<= 0` count throws `.invalidChannelCount`; any `M × N` (`M != N`, `M > 1`, `N > 1`) throws `.incompatibleChannelBroadcast`.
@inlinable
@inline(__always)
public func strictBroadcast(lhs: Int, rhs: Int) throws -> Int {
	guard lhs > 0 else { throw DSPError.invalidChannelCount(lhs) }
	guard rhs > 0 else { throw DSPError.invalidChannelCount(rhs) }
	if lhs == rhs { return lhs }
	if lhs == 1 { return rhs }
	if rhs == 1 { return lhs }
	throw DSPError.incompatibleChannelBroadcast(lhs: lhs, rhs: rhs)
}

@inlinable
@inline(__always)
public func strictBroadcast(_ a: Int, _ b: Int, _ c: Int) throws -> Int {
	let ab = try strictBroadcast(lhs: a, rhs: b)
	return try strictBroadcast(lhs: ab, rhs: c)
}

/// Non-throwing symbolic channel count preview used by `Stream.count` prior to instantiation.
/// Any invalid mismatch is deterministically caught and thrown by `strictBroadcast` during `callAsFunction(sampleRate:capacity:)`.
@inlinable
@inline(__always)
public func previewBroadcastCount(_ lhs: Int, _ rhs: Int) -> Int {
	if lhs <= 0 || rhs <= 0 { return 0 }
	if lhs == rhs { return lhs }
	if lhs == 1 { return rhs }
	if rhs == 1 { return lhs }
	return max(lhs, rhs)
}

@inlinable
@inline(__always)
public func previewBroadcastCount(_ a: Int, _ b: Int, _ c: Int) -> Int {
	previewBroadcastCount(previewBroadcastCount(a, b), c)
}

@inlinable
@inline(__always)
public func align64(_ byteCount: Int) -> Int {
	(max(0, byteCount) + 63) & ~63
}

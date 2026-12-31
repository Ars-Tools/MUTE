//
//  Adaptive.swift
//  MUTE.FSP — Shared Helpers for Adaptive & State-Space Filters
//

import Accelerate
import DSP
import Signal

extension Sequence where Element: Sendable {
	@inlinable
	@_transparent
	func fspPrefixSignal(count: Int) -> SequenceSignal<Array<(Int, Element)>> {
		Array(prefix(count).enumerated().map { ($0.offset, $0.element) }).signal
	}
}

@inlinable
func fspPreviewBroadcast(_ lhs: Int, _ rhs: Int) -> Int {
	if lhs == rhs { return lhs }
	if lhs == 1 { return rhs }
	if rhs == 1 { return lhs }
	return max(lhs, rhs)
}

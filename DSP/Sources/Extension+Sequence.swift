//
//  Extension+Sequence.swift
//  MUTE.DSP — Sequence Helpers & Indexed Signal Adapter
//

import Signal

extension Sequence where Element: Sendable {
	@inlinable
	@_transparent
	package func indexedSignal() -> SequenceSignal<Array<(Int, Element)>> {
		Array(enumerated().map { ($0.offset, $0.element) }).signal
	}

	@inlinable
	@_transparent
	package func prefix(count: Int) -> SequenceSignal<Array<(Int, Element)>> {
		Array(prefix(count).enumerated().map { ($0.offset, $0.element) }).signal
	}
}

extension Sequence where Element: Numeric {
	@inlinable
	@_transparent
	package var cumulative: some Sequence<Element> {
		sequence(state: (makeIterator(), Element.zero)) { state in
			state.0.next().map { element in
				defer { state.1 += element }
				return state.1
			}
		}
	}
}

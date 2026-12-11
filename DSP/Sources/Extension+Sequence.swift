//
//  Extension+Sequence.swift
//  MUTE
//
//  Created by Kota on 7/10/R7.
//
import func Layout.concat
extension Sequence {
    @inlinable@_transparent
	func roll(head count: Int) -> some Sequence<Element> {
		concat(dropFirst(count), prefix(count))
	}
    @inlinable@_transparent
	func roll(tail count: Int) -> some Sequence<Element> {
		concat(suffix(count), dropLast(count))
	}
}
extension Sequence where Element: Sendable {
    @inlinable@_transparent
	package func prefix(count: Int) -> SequenceSignal<Array<(Int, Element)>> {
		Array(prefix(count).enumerated().map { ($0.offset, $0.element) }).signal
	}
}
extension Sequence where Element: Numeric {
    @inlinable@_transparent
	package var cumulative: some Sequence<Element> {
		sequence(state: (makeIterator(), Element.zero)) { state in
			state.0.next().map { element in
				defer { state.1 += element }
				return state.1
			}
		}
	}
}
extension Sequence where Element: BinaryInteger {
    @inlinable@_transparent
    package var cumulatedRanges: some Sequence<Range<Element>> {
        sequence(state: (makeIterator(), Element.zero)) { state in
            state.0.next().map { element in
                defer { state.1 += element }
                return state.1..<state.1 + element
            }
        }
    }
}

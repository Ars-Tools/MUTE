//
//  Generator+Const.swift
//  MUTE.DSP — Static (`Const.He`) & Control-Rate (`Const.Kr`) Constant Generators
//

import Foundation
import Signal

public enum Const {
	public struct He<Element: DSPScalar>: Stream, _GraphRewrite, Sendable {
		public let values: [Element]

		@inlinable
		public init(_ values: [Element]) {
			self.values = values
		}

		@inlinable
		public var count: Int { values.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let chCount = values.count
			guard chCount > 0 else { throw DSPError.invalidChannelCount(chCount) }
			let vals = values
			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				let n = ctx.frameCount
				for ch in 0..<chCount {
					Element.Fill(x: vals[ch], y: out.channelPointer(ch), inc: 1, length: n)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {}
		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self { self }
	}

	public struct Kr<Element: DSPScalar, Sig: Signal>: Stream, _GraphRewrite, Sendable {
		public let signal: Sig
		public let count: Int
		public let extract: @Sendable (Sig.Element) -> (Int, Element)

		@inlinable
		public init(
			signal: Sig,
			count: Int,
			extract: @escaping @Sendable (Sig.Element) -> (Int, Element)
		) {
			self.signal = signal
			self.count = count
			self.extract = extract
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let chCount = count
			let binding = KrChannelBinding<Element>(signal: signal, channelCount: chCount, initial: .zero, transform: extract)
			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				let n = ctx.frameCount
				binding.withValues { vals, stride in
					for ch in 0..<chCount {
						Element.Fill(x: vals[ch * stride], y: out.channelPointer(ch), inc: 1, length: n)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {}
		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self { self }
	}
}

@inlinable
public func const<Element: DSPScalar, Sig: Signal>(_ signal: Sig, count: Int) -> Const.Kr<Element, Sig>
where Sig.Element == (Int, Element) {
	Const.Kr(signal: signal, count: count) { $0 }
}

@inlinable
public func const<Element: DSPScalar, Sig: Signal>(_ signal: Sig, count: Int = 1) -> Const.Kr<Element, Sig>
where Sig.Element == Element {
	if count == 1 {
		return Const.Kr(signal: signal, count: 1) { (0, $0) }
	}
	return Const.Kr(signal: signal, count: count) { (0, $0) }
}

@inlinable
public func const<Element: DSPScalar>(_ values: [Element]) -> Const.He<Element> {
	Const.He(values)
}

@inlinable
public func const<C: Collection>(_ values: C) -> Const.He<C.Element> where C.Element: DSPScalar {
	Const.He(Array(values))
}

@inlinable
public func const<S: Sequence>(_ values: S, count: Int) -> Const.He<S.Element> where S.Element: DSPScalar {
	Const.He(Array(values.prefix(count)))
}

@_disfavoredOverload
@inlinable
public func const<Element: DSPScalar>(_ values: Element...) -> Const.He<Element> {
	Const.He(values)
}

@inlinable
public func const(_ values: Float64...) -> Const.He<Float64> {
	Const.He(values)
}

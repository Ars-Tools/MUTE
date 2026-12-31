//
//  Route+Stack.swift
//  MUTE.DSP — Multi-Channel Vertical Concatenation (`stack` & `@StackBuilder`) (`Ne`)
//

import Foundation

public enum RouteStack {
	/// Binary pair concatenation node shared identically between `stack(a, b, ...)` and `Stack { a; b; ... }`.
	public struct PairNe<LHS: Stream, RHS: Stream>: Stream, _GraphRewrite where LHS.Element == RHS.Element {
		public typealias Element = LHS.Element
		public let lhs: LHS
		public let rhs: RHS

		@inlinable
		public init(lhs: LHS, rhs: RHS) {
			self.lhs = lhs
			self.rhs = rhs
		}

		@inlinable
		public var count: Int { lhs.count + rhs.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let lk = try lhs(sampleRate: sampleRate, capacity: capacity)
			let rk = try rhs(sampleRate: sampleRate, capacity: capacity)
			let lc = lk.count
			let rc = rk.count
			let outCh = lc + rc
			guard lc > 0, rc > 0 else { throw DSPError.invalidChannelCount(min(lc, rc)) }

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: max(lk.workspaceByteCount, rk.workspaceByteCount)
			) { ctx, out in
				lk.render(ctx, out.sliceChannels(0..<lc))
				rk.render(ctx, out.sliceChannels(lc..<outCh))
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(lhs, into: &anchors)
			_collectStreamAnchors(rhs, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				lhs: _weakenStreamBackEdges(lhs, targeting: ids),
				rhs: _weakenStreamBackEdges(rhs, targeting: ids)
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(lhs, targeting: ids) || _streamContainsDirectClassAnchor(rhs, targeting: ids) {
				return PairNe<AnyStream<Element>, AnyStream<Element>>(
					lhs: _weakenChildErased(lhs, targeting: ids),
					rhs: _weakenChildErased(rhs, targeting: ids)
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// Dynamic collection concatenation node (`stack(collection)`).
	public struct ListNe<Element: DSPScalar>: Stream, _GraphRewrite, Sendable {
		public let streams: [AnyStream<Element>]

		public init<C: Sequence>(_ sources: C) where C.Element: Stream, C.Element.Element == Element {
			self.streams = sources.map { AnyStream($0) }
		}

		public init(erased sources: [any Stream<Element>]) {
			self.streams = sources.map { AnyStream(erasing: $0) }
		}

		@inlinable
		public var count: Int {
			streams.reduce(0) { $0 + $1.count }
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard !streams.isEmpty else { throw DSPError.invalidChannelCount(0) }
			let kernels = try streams.map { try $0(sampleRate: sampleRate, capacity: capacity) }
			let outCh = kernels.reduce(0) { $0 + $1.count }
			guard outCh > 0 else { throw DSPError.invalidChannelCount(outCh) }
			let maxWS = kernels.map(\.workspaceByteCount).max() ?? 0

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: maxWS
			) { ctx, out in
				var offset = 0
				for k in kernels {
					k.render(ctx, out.sliceChannels(offset..<(offset + k.count)))
					offset += k.count
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			for s in streams { s._collectAnchors(into: &anchors) }
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(streams.map { $0._weakeningBackEdges(targeting: ids) })
		}
	}
}

@inlinable
public func stack<A: Stream, B: Stream>(_ a: A, _ b: B) -> RouteStack.PairNe<A, B> where A.Element == B.Element {
	RouteStack.PairNe(lhs: a, rhs: b)
}

@inlinable
public func stack<A: Stream, B: Stream, C: Stream>(_ a: A, _ b: B, _ c: C) -> RouteStack.PairNe<RouteStack.PairNe<A, B>, C>
where A.Element == B.Element, B.Element == C.Element {
	RouteStack.PairNe(lhs: RouteStack.PairNe(lhs: a, rhs: b), rhs: c)
}

@inlinable
public func stack<A: Stream, B: Stream, C: Stream, D: Stream>(
	_ a: A, _ b: B, _ c: C, _ d: D
) -> RouteStack.PairNe<RouteStack.PairNe<RouteStack.PairNe<A, B>, C>, D>
where A.Element == B.Element, B.Element == C.Element, C.Element == D.Element {
	RouteStack.PairNe(lhs: RouteStack.PairNe(lhs: RouteStack.PairNe(lhs: a, rhs: b), rhs: c), rhs: d)
}

@_disfavoredOverload
public func stack<C: Sequence>(_ source: C, parallel: Bool = false) -> RouteStack.ListNe<C.Element.Element>
where C.Element: Stream {
	RouteStack.ListNe(source)
}

@_disfavoredOverload
public func stack(_ source: (any Stream<Float64>)..., parallel: Bool = false) -> RouteStack.ListNe<Float64> {
	RouteStack.ListNe(erased: source)
}

@_disfavoredOverload
public func stack(_ source: [any Stream<Float64>], parallel: Bool = false) -> RouteStack.ListNe<Float64> {
	RouteStack.ListNe(erased: source)
}

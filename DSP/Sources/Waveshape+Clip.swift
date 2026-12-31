//
//  Waveshape+Clip.swift
//  MUTE.DSP — Hard Clipping, NaN Sanitization, `maximum`, `minimum` & `Clip` PipeStage
//

import Foundation
import Signal
import simd

public enum ClipOps {
	public enum FixNaNOp<Element: DSPScalar>: UnaryKernelOp {
		@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			KSPDispatch.clipFixNaN(x: x, y: y, length: count)
		}
	}

	public enum MaxOp<Element: DSPScalar>: BinaryKernelOp {
		@inlinable public static var defaultScalar: Element { .zero }
		@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.Max(x: lhs, inc: 1, y: rhs, inc: 1, z: out, inc: 1, length: count)
		}
		@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.Clip(x: lhs, inc: 1, low: rhs, high: Element.greatestFiniteMagnitude, z: out, inc: 1, length: count)
		}
		@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
			applyVS(lhs: rhs, rhs: lhs, into: out, count: count)
		}
	}

	public enum MinOp<Element: DSPScalar>: BinaryKernelOp {
		@inlinable public static var defaultScalar: Element { .zero }
		@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.Min(x: lhs, inc: 1, y: rhs, inc: 1, z: out, inc: 1, length: count)
		}
		@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.Clip(x: lhs, inc: 1, low: -Element.greatestFiniteMagnitude, high: rhs, z: out, inc: 1, length: count)
		}
		@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
			applyVS(lhs: rhs, rhs: lhs, into: out, count: count)
		}
	}

	public struct RangeHe<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let low: Element
		public let high: Element

		@inlinable
		public init(source: Source, low: Element, high: Element) {
			self.source = source
			self.low = low
			self.high = high
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try source(sampleRate: sampleRate, capacity: capacity)
			let chCount = xk.count
			let lo = low
			let hi = high
			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: xk.workspaceByteCount) { ctx, out in
				xk.render(ctx, out)
				let n = ctx.frameCount
				guard n > 0 else { return }
				for ch in 0..<chCount {
					let p = out.channelPointer(ch)
					Element.Clip(x: UnsafePointer(p), inc: 1, low: lo, high: hi, z: p, inc: 1, length: n)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), low: low, high: high)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return RangeHe<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), low: low, high: high)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	public struct RangeKr<Source: Stream, Sig: Signal>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let bounds: Sig
		public let boundsCount: Int
		public let inverted: Bool
		public let extract: @Sendable (Sig.Element) -> (Int, SIMD2<Float64>)

		public init(
			source: Source,
			bounds: Sig,
			boundsCount: Int,
			inverted: Bool = false,
			extract: @escaping @Sendable (Sig.Element) -> (Int, SIMD2<Float64>)
		) {
			self.source = source
			self.bounds = bounds
			self.boundsCount = boundsCount
			self.inverted = inverted
			self.extract = extract
		}

		@inlinable
		public var count: Int { previewBroadcastCount(source.count, boundsCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try source(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let bc = boundsCount
			let outCh = try strictBroadcast(lhs: xc, rhs: bc)
			let box = TripleBufferMailbox<SIMD2<Float64>>(count: bc, repeating: SIMD2<Float64>(-1.0, 1.0))
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(bounds.subscribe { [box] raw in
				let (idx, b) = ext(raw)
				box.writeElement(at: idx, value: b)
			})
			let inv = inverted

			return Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: xk.workspaceByteCount) { ctx, out in
				let n = ctx.frameCount
				guard n > 0 else { return }
				if xc == outCh {
					xk.render(ctx, out)
				} else {
					xk.render(ctx, out.sliceChannels(0..<1))
					let ch0 = UnsafePointer(out.channelPointer(0))
					for ch in 1..<outCh { Element.Copy(x: ch0, inc: 1, y: out.channelPointer(ch), inc: 1, length: n) }
				}
				withExtendedLifetime(bag) {
					let bPtr = box.readPointer()
					for ch in 0..<outCh {
						let b = bPtr[bc == 1 ? 0 : ch]
						let lo = Element(b.x)
						let hi = Element(b.y)
						let p = out.channelPointer(ch)
						if inv {
							KSPDispatch.clipInverted(x: UnsafePointer(p), lo: lo, hi: hi, y: p, length: n)
						} else {
							Element.Clip(x: UnsafePointer(p), inc: 1, low: lo, high: hi, z: p, inc: 1, length: n)
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), bounds: bounds, boundsCount: boundsCount, inverted: inverted, extract: extract)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return RangeKr<AnyStream<Element>, Sig>(source: _weakenChildErased(source, targeting: ids), bounds: bounds, boundsCount: boundsCount, inverted: inverted, extract: extract)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

@inlinable
public func clip<S: Stream>(_ source: S, range: ClosedRange<S.Element>) -> ClipOps.RangeHe<S> {
	ClipOps.RangeHe(source: source, low: range.lowerBound, high: range.upperBound)
}

public func clip<S: Stream, Sig: Signal>(_ source: S, range signal: Sig) -> ClipOps.RangeKr<S, Sig>
where Sig.Element == ClosedRange<Float64> {
	ClipOps.RangeKr(source: source, bounds: signal, boundsCount: 1) { (0, SIMD2<Float64>($0.lowerBound, $0.upperBound)) }
}

public func clip<S: Stream, Sig: Signal>(_ source: S, range signal: Sig) -> ClipOps.RangeKr<S, Sig>
where Sig.Element == (Int, ClosedRange<Float64>) {
	ClipOps.RangeKr(source: source, bounds: signal, boundsCount: source.count) { ($0.0, SIMD2<Float64>($0.1.lowerBound, $0.1.upperBound)) }
}

@inlinable public func clip<S: Stream>(_ source: S, sup: S.Element) -> BinaryOp.ScalarHe<ClipOps.MinOp<S.Element>, S> { minimum(source, sup) }
@inlinable public func clip<S: Stream>(_ source: S, inf: S.Element) -> BinaryOp.ScalarHe<ClipOps.MaxOp<S.Element>, S> { maximum(source, inf) }

public func clip<S: Stream>(_ source: S, inv range: ClosedRange<Float64>) -> ClipOps.RangeKr<S, JustSignal<ClosedRange<Float64>>> {
	ClipOps.RangeKr(source: source, bounds: JustSignal(range), boundsCount: 1, inverted: true) { (0, SIMD2<Float64>($0.lowerBound, $0.upperBound)) }
}

@inlinable public func fixnan<S: Stream>(_ source: S) -> UnaryOp.He<ClipOps.FixNaNOp<S.Element>, S> { UnaryOp.He(operand: source) }
@inlinable public func maximum<A: Stream, B: Stream>(_ a: A, _ b: B) -> BinaryOp.Ar<ClipOps.MaxOp<A.Element>, A, B> where A.Element == B.Element { BinaryOp.Ar(lhs: a, rhs: b) }
@inlinable public func minimum<A: Stream, B: Stream>(_ a: A, _ b: B) -> BinaryOp.Ar<ClipOps.MinOp<A.Element>, A, B> where A.Element == B.Element { BinaryOp.Ar(lhs: a, rhs: b) }
@inlinable public func maximum<S: Stream>(_ a: S, _ b: S.Element) -> BinaryOp.ScalarHe<ClipOps.MaxOp<S.Element>, S> { BinaryOp.ScalarHe(stream: a, scalar: b, scalarIsLHS: false) }
@inlinable public func minimum<S: Stream>(_ a: S, _ b: S.Element) -> BinaryOp.ScalarHe<ClipOps.MinOp<S.Element>, S> { BinaryOp.ScalarHe(stream: a, scalar: b, scalarIsLHS: false) }

/// `@PipeBuilder` stage applying `clip(input, range: low...high)` with the exact same `ClipOps.RangeHe` AST type.
public struct Clip<Scalar: DSPScalar>: Sendable {
	public let range: ClosedRange<Scalar>
	@inlinable public init(_ range: ClosedRange<Scalar>) { self.range = range }
	@inlinable @inline(__always)
	public func apply<Input: Stream>(to input: Input) -> ClipOps.RangeHe<Input> where Input.Element == Scalar {
		clip(input, range: range)
	}
}

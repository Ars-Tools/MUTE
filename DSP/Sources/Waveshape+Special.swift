//
//  Waveshape+Special.swift
//  MUTE.DSP — Bessel, Error & Gamma Special-Function Waveshapers (`He` & `Kr`, Delegated to `MUSE.AltVec`)
//

import Foundation
import Signal

public enum SpecialWaveshapers {
	public enum J0Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.j0(x, 1, y, 1, count) } }
	public enum J1Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.j1(x, 1, y, 1, count) } }
	public enum Y0Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.y0(x, 1, y, 1, count) } }
	public enum Y1Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.y1(x, 1, y, 1, count) } }
	public enum I0Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.besselI0(x, 1, y, 1, count) } }
	public enum ErfOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.erf(x, 1, y, 1, count) } }
	public enum ErfcOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.erfc(x, 1, y, 1, count) } }
	public enum GammaOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.tgamma(x, 1, y, 1, count) } }
	public enum LGammaOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.lgamma(x, 1, y, 1, count) } }

	public struct BesselOrderKr<Source: Stream, Sig: Signal>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let order: Sig
		public let orderCount: Int
		public let secondKind: Bool
		public let extract: @Sendable (Sig.Element) -> (Int, Int32)

		public init(
			source: Source,
			order: Sig,
			orderCount: Int,
			secondKind: Bool,
			extract: @escaping @Sendable (Sig.Element) -> (Int, Int32)
		) {
			self.source = source
			self.order = order
			self.orderCount = orderCount
			self.secondKind = secondKind
			self.extract = extract
		}

		@inlinable
		public var count: Int { previewBroadcastCount(source.count, orderCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try source(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let oc = orderCount
			let outCh = try strictBroadcast(lhs: xc, rhs: oc)
			let box = TripleBufferMailbox<Int32>(repeating: 0, count: oc)
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(order.subscribe { [box] raw in
				let (idx, n) = ext(raw)
				box.writeElement(at: idx, n)
			})
			let isY = secondKind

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
					let ordPtr = box.readPointer()
					for ch in 0..<outCh {
						let ord = Int(ordPtr[oc == 1 ? 0 : ch])
						let p = out.channelPointer(ch)
						if isY {
							Element.yn(ord, UnsafePointer(p), 1, p, 1, n)
						} else {
							Element.jn(ord, UnsafePointer(p), 1, p, 1, n)
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), order: order, orderCount: orderCount, secondKind: secondKind, extract: extract)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return BesselOrderKr<AnyStream<Element>, Sig>(source: _weakenChildErased(source, targeting: ids), order: order, orderCount: orderCount, secondKind: secondKind, extract: extract)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

@inlinable public func j₀<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.J0Op<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func j₁<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.J1Op<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func y₀<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.Y0Op<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func y₁<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.Y1Op<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func i₀<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.I0Op<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func erf<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.ErfOp<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func erfc<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.ErfcOp<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func Γ<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.GammaOp<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func lnΓ<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.LGammaOp<S.Element>, S> { UnaryOp.He(operand: stream) }

public func jₙ<S: Stream, B: BinaryInteger & Sendable>(_ stream: S, order: B) -> SpecialWaveshapers.BesselOrderKr<S, JustSignal<Int32>> {
	SpecialWaveshapers.BesselOrderKr(source: stream, order: JustSignal(Int32(order)), orderCount: 1, secondKind: false) { (0, $0) }
}

public func yₙ<S: Stream, B: BinaryInteger & Sendable>(_ stream: S, order: B) -> SpecialWaveshapers.BesselOrderKr<S, JustSignal<Int32>> {
	SpecialWaveshapers.BesselOrderKr(source: stream, order: JustSignal(Int32(order)), orderCount: 1, secondKind: true) { (0, $0) }
}

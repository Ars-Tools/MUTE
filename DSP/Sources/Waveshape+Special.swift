//
//  Waveshape+Special.swift
//  MUTE.DSP — Bessel, Error & Gamma Special-Function Waveshapers (`He` & `Kr`)
//

import Darwin
import Foundation
import Signal

public enum SpecialWaveshapers {
	public enum J0Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { for i in 0..<count { y[i] = Element(Darwin.j0(x[i].float64Value)) } } }
	public enum J1Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { for i in 0..<count { y[i] = Element(Darwin.j1(x[i].float64Value)) } } }
	public enum Y0Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { for i in 0..<count { y[i] = Element(Darwin.y0(x[i].float64Value)) } } }
	public enum Y1Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { for i in 0..<count { y[i] = Element(Darwin.y1(x[i].float64Value)) } } }
	public enum ErfOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { for i in 0..<count { y[i] = Element(Darwin.erf(x[i].float64Value)) } } }
	public enum ErfcOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { for i in 0..<count { y[i] = Element(Darwin.erfc(x[i].float64Value)) } } }
	public enum GammaOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { for i in 0..<count { y[i] = Element(Darwin.tgamma(x[i].float64Value)) } } }
	public enum LGammaOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { for i in 0..<count { y[i] = Element(Darwin.lgamma(x[i].float64Value)) } } }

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
			let box = TripleBufferMailbox<Int32>(count: oc, repeating: 0)
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(order.subscribe { [box] raw in
				let (idx, n) = ext(raw)
				box.writeElement(at: idx, value: n)
			})
			let isY = secondKind

			return Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: xk.workspaceByteCount) { ctx, out in
				let n = ctx.frameCount
				if xc == outCh {
					xk.render(ctx, out)
				} else {
					xk.render(ctx, out.sliceChannels(0..<1))
					let ch0 = UnsafePointer(out.channelPointer(0))
					for ch in 1..<outCh { Element.copy(from: ch0, to: out.channelPointer(ch), count: n) }
				}
				withExtendedLifetime(bag) {
					let ordPtr = box.readPointer()
					for ch in 0..<outCh {
						let ord = ordPtr[oc == 1 ? 0 : ch]
						let p = out.channelPointer(ch)
						for i in 0..<n {
							let x = p[i].float64Value
							p[i] = Element(isY ? Darwin.yn(ord, x) : Darwin.jn(ord, x))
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
	}
}

@inlinable public func j₀<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.J0Op<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func j₁<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.J1Op<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func y₀<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.Y0Op<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func y₁<S: Stream>(_ stream: S) -> UnaryOp.He<SpecialWaveshapers.Y1Op<S.Element>, S> { UnaryOp.He(operand: stream) }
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

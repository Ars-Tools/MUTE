//
//  Waveshape+Power.swift
//  MUTE.DSP — Power, Exponential, Logarithmic & Vandermonde Basis Waveshapers (`He`, `Kr`, `Ar`, `Xe`)
//

import Foundation
import Signal

public enum PowerOps {
	public enum LogOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.log(x, 1, y, 1, count) } }
	public enum Log2Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.log2(x, 1, y, 1, count) } }
	public enum Log10Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.log10(x, 1, y, 1, count) } }
	public enum Log1pOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.log1p(x, 1, y, 1, count) } }
	public enum ExpOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.exp(x, 1, y, 1, count) } }
	public enum Exp2Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.exp2(x, 1, y, 1, count) } }
	public enum Exp10Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.exp10(x, 1, y, 1, count) } }
	public enum Expm1Op<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.expm1(x, 1, y, 1, count) } }
	public enum SqrtOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.sqrt(x, 1, y, 1, count) } }
}

public enum Pow {
	public struct Kr<Source: Stream, Sig: Signal>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let sign: Bool
		public let significand: Source
		public let exponent: Sig
		public let expCount: Int
		public let extract: @Sendable (Sig.Element) -> (Int, Element)

		public init(
			sign: Bool,
			significand: Source,
			exponent: Sig,
			expCount: Int,
			extract: @escaping @Sendable (Sig.Element) -> (Int, Element)
		) {
			self.sign = sign
			self.significand = significand
			self.exponent = exponent
			self.expCount = expCount
			self.extract = extract
		}

		@inlinable
		public var count: Int { previewBroadcastCount(significand.count, expCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try significand(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let outCh = try strictBroadcast(lhs: xc, rhs: expCount)
			let binding = KrChannelBinding<Element>(signal: exponent, channelCount: expCount, initial: 1, transform: extract)
			let keepSign = sign
			let scratchBytes = keepSign ? align64(capacity * MemoryLayout<Element>.stride) : 0

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + xk.workspaceByteCount
			) { ctx, out in
				let n = ctx.frameCount
				guard n > 0 else { return }
				let subCtx = ctx.advancingWorkspace(by: scratchBytes)
				if xc == outCh {
					xk.render(subCtx, out)
				} else {
					xk.render(subCtx, out.sliceChannels(0..<1))
					let ch0 = UnsafePointer(out.channelPointer(0))
					for ch in 1..<outCh { Element.Copy(x: ch0, inc: 1, y: out.channelPointer(ch), inc: 1, length: n) }
				}
				binding.withValues { ev, es in
					for ch in 0..<outCh {
						let e = ev[ch * es]
						let p = out.channelPointer(ch)
						if keepSign, let ws = ctx.workspace {
							let mag = ws.assumingMemoryBound(to: Element.self)
							Element.Abs(x: UnsafePointer(p), inc: 1, y: mag, inc: 1, length: n)
							Element.pows(UnsafePointer(mag), 1, e, mag, 1, n)
							Element.copysign(UnsafePointer(mag), 1, UnsafePointer(p), 1, p, 1, n)
						} else {
							Element.pows(UnsafePointer(p), 1, e, p, 1, n)
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(significand, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				sign: sign,
				significand: _weakenStreamBackEdges(significand, targeting: ids),
				exponent: exponent,
				expCount: expCount,
				extract: extract
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(significand, targeting: ids) {
				return Kr<AnyStream<Element>, Sig>(
					sign: sign,
					significand: _weakenChildErased(significand, targeting: ids),
					exponent: exponent,
					expCount: expCount,
					extract: extract
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	public struct Ar<BaseStream: Stream, ExpStream: Stream>: Stream, _GraphRewrite
	where BaseStream.Element == ExpStream.Element {
		public typealias Element = BaseStream.Element
		public let sign: Bool
		public let significand: BaseStream
		public let exponent: ExpStream

		public init(sign: Bool, significand: BaseStream, exponent: ExpStream) {
			self.sign = sign
			self.significand = significand
			self.exponent = exponent
		}

		@inlinable
		public var count: Int { previewBroadcastCount(significand.count, exponent.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try significand(sampleRate: sampleRate, capacity: capacity)
			let ek = try exponent(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let ec = ek.count
			let outCh = try strictBroadcast(lhs: xc, rhs: ec)
			let keepSign = sign
			let xBytes = align64(xc * capacity * MemoryLayout<Element>.stride)
			let eBytes = align64((ec + (keepSign ? 1 : 0)) * capacity * MemoryLayout<Element>.stride)
			let totalScratch = xBytes + eBytes
			let childWS = max(xk.workspaceByteCount, ek.workspaceByteCount)

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + childWS
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				guard n > 0 else { return }
				let subCtx = ctx.advancingWorkspace(by: totalScratch)
				let xBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: xc, frameCount: n, stride: n)
				let eBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: xBytes, channelCount: ec + (keepSign ? 1 : 0), frameCount: n, stride: n)
				xk.render(subCtx, xBuf)
				ek.render(subCtx, eBuf.sliceChannels(0..<ec))
				for ch in 0..<outCh {
					let xp = UnsafePointer(xBuf.channelPointer(xc == 1 ? 0 : ch))
					let ep = UnsafePointer(eBuf.channelPointer(ec == 1 ? 0 : ch))
					let dst = out.channelPointer(ch)
					if keepSign {
						let mag = eBuf.channelPointer(ec)
						Element.Abs(x: xp, inc: 1, y: mag, inc: 1, length: n)
						Element.pow(UnsafePointer(mag), 1, ep, 1, mag, 1, n)
						Element.copysign(UnsafePointer(mag), 1, xp, 1, dst, 1, n)
					} else {
						Element.pow(xp, 1, ep, 1, dst, 1, n)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(significand, into: &anchors)
			_collectStreamAnchors(exponent, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				sign: sign,
				significand: _weakenStreamBackEdges(significand, targeting: ids),
				exponent: _weakenStreamBackEdges(exponent, targeting: ids)
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(significand, targeting: ids)
				|| _streamContainsDirectClassAnchor(exponent, targeting: ids) {
				return Ar<AnyStream<Element>, AnyStream<Element>>(
					sign: sign,
					significand: _weakenChildErased(significand, targeting: ids),
					exponent: _weakenChildErased(exponent, targeting: ids)
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// 1-to-`count` Vandermonde polynomial basis expansion (`[1, x, x^2, ..., x^(count-1)]`) (`Pow.Xe`).
	public struct Xe<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let significand: Source
		public let count: Int

		public init(significand: Source, count: Int) {
			self.significand = significand
			self.count = count
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let xk = try significand(sampleRate: sampleRate, capacity: capacity)
			guard xk.count == 1 else {
				throw DSPError.incompatibleChannelBroadcast(lhs: xk.count, rhs: 1)
			}
			let deg = count
			return Kernel(
				count: deg,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: xk.workspaceByteCount
			) { ctx, out in
				let n = ctx.frameCount
				guard n > 0 else { return }
				Element.Fill(x: 1, y: out.channelPointer(0), inc: 1, length: n)
				if deg > 1 {
					xk.render(ctx, out.sliceChannels(1..<2))
					let x = UnsafePointer(out.channelPointer(1))
					for k in 2..<deg {
						Element.Mul(x: x, inc: 1, y: UnsafePointer(out.channelPointer(k - 1)), inc: 1, z: out.channelPointer(k), inc: 1, length: n)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(significand, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(significand: _weakenStreamBackEdges(significand, targeting: ids), count: count)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(significand, targeting: ids) {
				return Xe<AnyStream<Element>>(significand: _weakenChildErased(significand, targeting: ids), count: count)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func pow<S: Stream, Sig: Signal>(_ significand: S, _ exponent: Sig, sign: Bool = false) -> Pow.Kr<S, Sig>
where Sig.Element == (Int, S.Element) {
	Pow.Kr(sign: sign, significand: significand, exponent: exponent, expCount: significand.count) { $0 }
}

public func pow<S: Stream, Sig: Signal>(_ significand: S, _ exponent: Sig, sign: Bool = false) -> Pow.Kr<S, Sig>
where Sig.Element == S.Element {
	Pow.Kr(sign: sign, significand: significand, exponent: exponent, expCount: 1) { (0, $0) }
}

public func pow<S: Stream>(_ significand: S, _ exponent: S.Element, sign: Bool = false) -> Pow.Kr<S, JustSignal<S.Element>> {
	Pow.Kr(sign: sign, significand: significand, exponent: JustSignal(exponent), expCount: 1) { (0, $0) }
}

public func pow<B: Stream, E: Stream>(_ significand: B, _ exponent: E, sign: Bool = false) -> Pow.Ar<B, E>
where B.Element == E.Element {
	Pow.Ar(sign: sign, significand: significand, exponent: exponent)
}

public func vandermonde<S: Stream>(of vector: S, degree count: Int) -> Pow.Xe<S> {
	Pow.Xe(significand: vector, count: count)
}

@inlinable public func sqrt<S: Stream>(_ source: S) -> UnaryOp.He<PowerOps.SqrtOp<S.Element>, S> { UnaryOp.He(operand: source) }
@inlinable public func log<S: Stream>(_ source: S) -> UnaryOp.He<PowerOps.LogOp<S.Element>, S> { UnaryOp.He(operand: source) }
@inlinable public func log2<S: Stream>(_ source: S) -> UnaryOp.He<PowerOps.Log2Op<S.Element>, S> { UnaryOp.He(operand: source) }
@inlinable public func log10<S: Stream>(_ source: S) -> UnaryOp.He<PowerOps.Log10Op<S.Element>, S> { UnaryOp.He(operand: source) }
@inlinable public func log1p<S: Stream>(_ source: S) -> UnaryOp.He<PowerOps.Log1pOp<S.Element>, S> { UnaryOp.He(operand: source) }
@inlinable public func exp<S: Stream>(_ source: S) -> UnaryOp.He<PowerOps.ExpOp<S.Element>, S> { UnaryOp.He(operand: source) }
@inlinable public func exp2<S: Stream>(_ source: S) -> UnaryOp.He<PowerOps.Exp2Op<S.Element>, S> { UnaryOp.He(operand: source) }
@inlinable public func exp10<S: Stream>(_ source: S) -> UnaryOp.He<PowerOps.Exp10Op<S.Element>, S> { UnaryOp.He(operand: source) }
@inlinable public func expm1<S: Stream>(_ source: S) -> UnaryOp.He<PowerOps.Expm1Op<S.Element>, S> { UnaryOp.He(operand: source) }

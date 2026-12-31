//
//  Operator+Ternary.swift
//  MUTE.DSP — Immutable Generic Ternary Operators (`Ar` & `Kr`) with Workspace Arena Scratch
//

import Foundation
import Signal

public protocol TernaryKernelOp<Element>: Sendable {
	associatedtype Element: DSPScalar
	static var defaultY: Element { get }
	static var defaultZ: Element { get }
	static func applyVVV(x: UnsafePointer<Element>, y: UnsafePointer<Element>, z: UnsafePointer<Element>, into w: UnsafeMutablePointer<Element>, count: Int)
	static func applyVVS(x: UnsafePointer<Element>, y: UnsafePointer<Element>, z: Element, into w: UnsafeMutablePointer<Element>, count: Int)
	static func applyVSV(x: UnsafePointer<Element>, y: Element, z: UnsafePointer<Element>, into w: UnsafeMutablePointer<Element>, count: Int)
	static func applyVSS(x: UnsafePointer<Element>, y: Element, z: Element, into w: UnsafeMutablePointer<Element>, count: Int)
}

public enum TernaryOp {
	/// Audio-rate `(Stream, Stream, Stream)` ternary operator (`Ar`), enforcing strict `1/N` broadcasting
	/// and carving all temporary buffers out of `RenderContext.workspace`.
	public struct Ar<Op: TernaryKernelOp, X: Stream, Y: Stream, Z: Stream>: Stream, _GraphRewrite
	where Op.Element == X.Element, X.Element == Y.Element, Y.Element == Z.Element {
		public typealias Element = X.Element
		public let x: X
		public let y: Y
		public let z: Z

		@inlinable
		public init(x: X, y: Y, z: Z) {
			self.x = x
			self.y = y
			self.z = z
		}

		@inlinable
		public var count: Int { previewBroadcastCount(x.count, y.count, z.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try x(sampleRate: sampleRate, capacity: capacity)
			let yk = try y(sampleRate: sampleRate, capacity: capacity)
			let zk = try z(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let yc = yk.count
			let zc = zk.count
			let outCh = try strictBroadcast(xc, yc, zc)

			let xBytes = align64(xc * capacity * MemoryLayout<Element>.stride)
			let yBytes = align64(yc * capacity * MemoryLayout<Element>.stride)
			let zBytes = align64(zc * capacity * MemoryLayout<Element>.stride)
			let totalScratch = xBytes + yBytes + zBytes
			let childWS = max(xk.workspaceByteCount, max(yk.workspaceByteCount, zk.workspaceByteCount))

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + childWS
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let subCtx = ctx.advancingWorkspace(by: totalScratch)
				let xBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: xc, frameCount: n, stride: n)
				let yBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: xBytes, channelCount: yc, frameCount: n, stride: n)
				let zBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: xBytes + yBytes, channelCount: zc, frameCount: n, stride: n)
				xk.render(subCtx, xBuf)
				yk.render(subCtx, yBuf)
				zk.render(subCtx, zBuf)
				for ch in 0..<outCh {
					let xp = UnsafePointer(xBuf.channelPointer(xc == 1 ? 0 : ch))
					let yp = UnsafePointer(yBuf.channelPointer(yc == 1 ? 0 : ch))
					let zp = UnsafePointer(zBuf.channelPointer(zc == 1 ? 0 : ch))
					Op.applyVVV(x: xp, y: yp, z: zp, into: out.channelPointer(ch), count: n)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(x, into: &anchors)
			_collectStreamAnchors(y, into: &anchors)
			_collectStreamAnchors(z, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				x: _weakenStreamBackEdges(x, targeting: ids),
				y: _weakenStreamBackEdges(y, targeting: ids),
				z: _weakenStreamBackEdges(z, targeting: ids)
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(x, targeting: ids)
				|| _streamContainsDirectClassAnchor(y, targeting: ids)
				|| _streamContainsDirectClassAnchor(z, targeting: ids) {
				return Ar<Op, AnyStream<Element>, AnyStream<Element>, AnyStream<Element>>(
					x: _weakenChildErased(x, targeting: ids),
					y: _weakenChildErased(y, targeting: ids),
					z: _weakenChildErased(z, targeting: ids)
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// `(Stream, Signal, Signal)` control-rate ternary operator (`Kr`).
	public struct KrSS<Op: TernaryKernelOp, X: Stream, YSig: Signal, ZSig: Signal>: Stream, _GraphRewrite
	where Op.Element == X.Element {
		public typealias Element = X.Element
		public let x: X
		public let y: YSig
		public let yCount: Int
		public let extractY: @Sendable (YSig.Element) -> (Int, Element)
		public let z: ZSig
		public let zCount: Int
		public let extractZ: @Sendable (ZSig.Element) -> (Int, Element)

		public init(
			x: X,
			y: YSig, yCount: Int, extractY: @escaping @Sendable (YSig.Element) -> (Int, Element),
			z: ZSig, zCount: Int, extractZ: @escaping @Sendable (ZSig.Element) -> (Int, Element)
		) {
			self.x = x
			self.y = y
			self.yCount = yCount
			self.extractY = extractY
			self.z = z
			self.zCount = zCount
			self.extractZ = extractZ
		}

		@inlinable
		public var count: Int { previewBroadcastCount(x.count, yCount, zCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try x(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let outCh = try strictBroadcast(xc, yCount, zCount)
			let yBind = KrChannelBinding<Element>(signal: y, channelCount: yCount, initial: Op.defaultY, transform: extractY)
			let zBind = KrChannelBinding<Element>(signal: z, channelCount: zCount, initial: Op.defaultZ, transform: extractZ)

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: xk.workspaceByteCount
			) { ctx, out in
				let n = ctx.frameCount
				if xc == outCh {
					xk.render(ctx, out)
					yBind.withValues { yv, ys in
						zBind.withValues { zv, zs in
							for ch in 0..<outCh {
								let p = out.channelPointer(ch)
								Op.applyVSS(x: UnsafePointer(p), y: yv[ch * ys], z: zv[ch * zs], into: p, count: n)
							}
						}
					}
				} else {
					xk.render(ctx, out.sliceChannels(0..<1))
					let ch0 = UnsafePointer(out.channelPointer(0))
					yBind.withValues { yv, ys in
						zBind.withValues { zv, zs in
							for ch in (0..<outCh).reversed() {
								Op.applyVSS(x: ch0, y: yv[ch * ys], z: zv[ch * zs], into: out.channelPointer(ch), count: n)
							}
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(x, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				x: _weakenStreamBackEdges(x, targeting: ids),
				y: y, yCount: yCount, extractY: extractY,
				z: z, zCount: zCount, extractZ: extractZ
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(x, targeting: ids) {
				return KrSS<Op, AnyStream<Element>, YSig, ZSig>(
					x: _weakenChildErased(x, targeting: ids),
					y: y, yCount: yCount, extractY: extractY,
					z: z, zCount: zCount, extractZ: extractZ
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// `(Stream, Signal, Stream)` (`yIsSignal == true`) or `(Stream, Stream, Signal)` (`yIsSignal == false`) ternary operator (`Kr`).
	public struct KrAS<Op: TernaryKernelOp, X: Stream, Other: Stream, Sig: Signal>: Stream, _GraphRewrite
	where Op.Element == X.Element, X.Element == Other.Element {
		public typealias Element = X.Element
		public let x: X
		public let other: Other
		public let signal: Sig
		public let signalCount: Int
		public let yIsSignal: Bool
		public let extract: @Sendable (Sig.Element) -> (Int, Element)

		public init(
			x: X,
			other: Other,
			signal: Sig,
			signalCount: Int,
			yIsSignal: Bool,
			extract: @escaping @Sendable (Sig.Element) -> (Int, Element)
		) {
			self.x = x
			self.other = other
			self.signal = signal
			self.signalCount = signalCount
			self.yIsSignal = yIsSignal
			self.extract = extract
		}

		@inlinable
		public var count: Int { previewBroadcastCount(x.count, other.count, signalCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try x(sampleRate: sampleRate, capacity: capacity)
			let ok = try other(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let oc = ok.count
			let outCh = try strictBroadcast(xc, oc, signalCount)
			let initial = yIsSignal ? Op.defaultY : Op.defaultZ
			let bind = KrChannelBinding<Element>(signal: signal, channelCount: signalCount, initial: initial, transform: extract)

			let xBytes = align64(xc * capacity * MemoryLayout<Element>.stride)
			let oBytes = align64(oc * capacity * MemoryLayout<Element>.stride)
			let totalScratch = xBytes + oBytes
			let childWS = max(xk.workspaceByteCount, ok.workspaceByteCount)
			let isY = yIsSignal

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + childWS
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let subCtx = ctx.advancingWorkspace(by: totalScratch)
				let xBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: xc, frameCount: n, stride: n)
				let oBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: xBytes, channelCount: oc, frameCount: n, stride: n)
				xk.render(subCtx, xBuf)
				ok.render(subCtx, oBuf)
				bind.withValues { sv, ss in
					for ch in 0..<outCh {
						let xp = UnsafePointer(xBuf.channelPointer(xc == 1 ? 0 : ch))
						let op = UnsafePointer(oBuf.channelPointer(oc == 1 ? 0 : ch))
						let sc = sv[ch * ss]
						let dst = out.channelPointer(ch)
						if isY {
							Op.applyVSV(x: xp, y: sc, z: op, into: dst, count: n)
						} else {
							Op.applyVVS(x: xp, y: op, z: sc, into: dst, count: n)
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(x, into: &anchors)
			_collectStreamAnchors(other, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				x: _weakenStreamBackEdges(x, targeting: ids),
				other: _weakenStreamBackEdges(other, targeting: ids),
				signal: signal,
				signalCount: signalCount,
				yIsSignal: yIsSignal,
				extract: extract
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(x, targeting: ids) || _streamContainsDirectClassAnchor(other, targeting: ids) {
				return KrAS<Op, AnyStream<Element>, AnyStream<Element>, Sig>(
					x: _weakenChildErased(x, targeting: ids),
					other: _weakenChildErased(other, targeting: ids),
					signal: signal,
					signalCount: signalCount,
					yIsSignal: yIsSignal,
					extract: extract
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

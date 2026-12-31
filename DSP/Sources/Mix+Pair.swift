//
//  Mix+Pair.swift
//  MUTE.DSP — Crossfade Pair Mixer (`mix(a, b, ratio:mode:)`) (`Kr` & `Ar`)
//

import Foundation
import Signal
import simd

public enum Pair {
	public enum Mode: Sendable {
		case linear
		case power
	}

	public struct Kr<A: Stream, B: Stream, WeightSig: Signal>: Stream, _GraphRewrite
	where A.Element == B.Element {
		public typealias Element = A.Element
		public let a: A
		public let b: B
		public let ratio: WeightSig
		public let ratioCount: Int
		public let mode: Mode
		public let extract: @Sendable (WeightSig.Element) -> (Int, Float64)

		public init(
			a: A, b: B,
			ratio: WeightSig, ratioCount: Int,
			mode: Mode = .linear,
			extract: @escaping @Sendable (WeightSig.Element) -> (Int, Float64)
		) {
			self.a = a
			self.b = b
			self.ratio = ratio
			self.ratioCount = ratioCount
			self.mode = mode
			self.extract = extract
		}

		@inlinable
		public var count: Int { previewBroadcastCount(a.count, b.count, ratioCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let ak = try a(sampleRate: sampleRate, capacity: capacity)
			let bk = try b(sampleRate: sampleRate, capacity: capacity)
			let ac = ak.count
			let bc = bk.count
			let outCh = try strictBroadcast(ac, bc, ratioCount)

			let binding = KrChannelBinding<Element>(signal: ratio, channelCount: ratioCount, initial: .zero) {
				let (idx, raw) = extract($0)
				return (idx, Element(raw))
			}
			let aBytes = align64(ac * capacity * MemoryLayout<Element>.stride)
			let bBytes = align64(bc * capacity * MemoryLayout<Element>.stride)
			let totalScratch = aBytes + bBytes
			let childWS = max(ak.workspaceByteCount, bk.workspaceByteCount)
			let m = mode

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
				let aBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: ac, frameCount: n, stride: n)
				let bBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: aBytes, channelCount: bc, frameCount: n, stride: n)
				ak.render(subCtx, aBuf)
				bk.render(subCtx, bBuf)
				binding.withValues { rv, rs in
					for ch in 0..<outCh {
						let t = min(1.0, max(0.0, rv[ch * rs].float64))
						let wa: Element
						let wb: Element
						switch m {
						case .linear:
							wa = Element(1.0 - t)
							wb = Element(t)
						case .power:
							let cs = __sincospi_stret(0.5 * t)
							wa = Element(cs.__cosval)
							wb = Element(cs.__sinval)
						}
						let ap = UnsafePointer(aBuf.channelPointer(ac == 1 ? 0 : ch))
						let bp = UnsafePointer(bBuf.channelPointer(bc == 1 ? 0 : ch))
						let dst = out.channelPointer(ch)
						Element.Scale(x: ap, inc: 1, y: wa, z: dst, inc: 1, length: n)
						Element.FMA(x: bp, inc: 1, scalarY: wb, z: UnsafePointer(dst), inc: 1, w: dst, inc: 1, length: n)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(a, into: &anchors)
			_collectStreamAnchors(b, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				a: _weakenStreamBackEdges(a, targeting: ids),
				b: _weakenStreamBackEdges(b, targeting: ids),
				ratio: ratio,
				ratioCount: ratioCount,
				mode: mode,
				extract: extract
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(a, targeting: ids)
				|| _streamContainsDirectClassAnchor(b, targeting: ids) {
				return Kr<AnyStream<Element>, AnyStream<Element>, WeightSig>(
					a: _weakenChildErased(a, targeting: ids),
					b: _weakenChildErased(b, targeting: ids),
					ratio: ratio,
					ratioCount: ratioCount,
					mode: mode,
					extract: extract
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	public struct Ar<A: Stream, B: Stream, R: Stream>: Stream, _GraphRewrite
	where A.Element == B.Element, B.Element == R.Element {
		public typealias Element = A.Element
		public let a: A
		public let b: B
		public let ratio: R
		public let mode: Mode

		public init(a: A, b: B, ratio: R, mode: Mode = .linear) {
			self.a = a
			self.b = b
			self.ratio = ratio
			self.mode = mode
		}

		@inlinable
		public var count: Int { previewBroadcastCount(a.count, b.count, ratio.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let ak = try a(sampleRate: sampleRate, capacity: capacity)
			let bk = try b(sampleRate: sampleRate, capacity: capacity)
			let rk = try ratio(sampleRate: sampleRate, capacity: capacity)
			let ac = ak.count
			let bc = bk.count
			let rc = rk.count
			let outCh = try strictBroadcast(ac, bc, rc)

			let aBytes = align64(ac * capacity * MemoryLayout<Element>.stride)
			let bBytes = align64(bc * capacity * MemoryLayout<Element>.stride)
			let rBytes = align64((rc + 2) * capacity * MemoryLayout<Element>.stride)
			let totalScratch = aBytes + bBytes + rBytes
			let childWS = max(ak.workspaceByteCount, max(bk.workspaceByteCount, rk.workspaceByteCount))
			let m = mode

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
				let aBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: ac, frameCount: n, stride: n)
				let bBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: aBytes, channelCount: bc, frameCount: n, stride: n)
				let rBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: aBytes + bBytes, channelCount: rc + 2, frameCount: n, stride: n)
				ak.render(subCtx, aBuf)
				bk.render(subCtx, bBuf)
				rk.render(subCtx, rBuf.sliceChannels(0..<rc))
				let waTmp = rBuf.channelPointer(rc)
				let wbTmp = rBuf.channelPointer(rc + 1)

				for ch in 0..<outCh {
					let rp = UnsafePointer(rBuf.channelPointer(rc == 1 ? 0 : ch))
					Element.Clip(x: rp, inc: 1, low: .zero, high: 1, z: wbTmp, inc: 1, length: n)
					switch m {
					case .linear:
						Element.Sub(scalar: 1, y: UnsafePointer(wbTmp), inc: 1, z: waTmp, inc: 1, length: n)
					case .power:
						Element.Scale(x: UnsafePointer(wbTmp), inc: 1, y: Element(0.5), z: wbTmp, inc: 1, length: n)
						Element.cosπ(UnsafePointer(wbTmp), 1, waTmp, 1, n)
						Element.sinπ(UnsafePointer(wbTmp), 1, wbTmp, 1, n)
					}
					let ap = UnsafePointer(aBuf.channelPointer(ac == 1 ? 0 : ch))
					let bp = UnsafePointer(bBuf.channelPointer(bc == 1 ? 0 : ch))
					let dst = out.channelPointer(ch)
					Element.Mul(x: ap, inc: 1, y: UnsafePointer(waTmp), inc: 1, z: dst, inc: 1, length: n)
					Element.FMA(x: bp, inc: 1, y: UnsafePointer(wbTmp), inc: 1, z: UnsafePointer(dst), inc: 1, w: dst, inc: 1, length: n)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(a, into: &anchors)
			_collectStreamAnchors(b, into: &anchors)
			_collectStreamAnchors(ratio, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				a: _weakenStreamBackEdges(a, targeting: ids),
				b: _weakenStreamBackEdges(b, targeting: ids),
				ratio: _weakenStreamBackEdges(ratio, targeting: ids),
				mode: mode
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(a, targeting: ids)
				|| _streamContainsDirectClassAnchor(b, targeting: ids)
				|| _streamContainsDirectClassAnchor(ratio, targeting: ids) {
				return Ar<AnyStream<Element>, AnyStream<Element>, AnyStream<Element>>(
					a: _weakenChildErased(a, targeting: ids),
					b: _weakenChildErased(b, targeting: ids),
					ratio: _weakenChildErased(ratio, targeting: ids),
					mode: mode
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func mix<A: Stream, B: Stream, Sig: Signal>(_ a: A, _ b: B, ratio z: Sig, mode: Pair.Mode = .linear) -> Pair.Kr<A, B, Sig>
where A.Element == B.Element, Sig.Element == (Int, Float64) {
	Pair.Kr(a: a, b: b, ratio: z, ratioCount: previewBroadcastCount(a.count, b.count), mode: mode) { $0 }
}

public func mix<A: Stream, B: Stream, Sig: Signal>(_ a: A, _ b: B, ratio z: Sig, mode: Pair.Mode = .linear) -> Pair.Kr<A, B, Sig>
where A.Element == B.Element, Sig.Element == Float64 {
	Pair.Kr(a: a, b: b, ratio: z, ratioCount: 1, mode: mode) { (0, $0) }
}

public func mix<A: Stream, B: Stream>(_ a: A, _ b: B, ratio z: Float64, mode: Pair.Mode = .linear) -> Pair.Kr<A, B, JustSignal<Float64>>
where A.Element == B.Element {
	Pair.Kr(a: a, b: b, ratio: JustSignal(z), ratioCount: 1, mode: mode) { (0, $0) }
}

public func mix<A: Stream, B: Stream, R: Stream>(_ a: A, _ b: B, ratio z: R, mode: Pair.Mode = .linear) -> Pair.Ar<A, B, R>
where A.Element == B.Element, B.Element == R.Element {
	Pair.Ar(a: a, b: b, ratio: z, mode: mode)
}

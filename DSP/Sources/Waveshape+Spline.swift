//
//  Waveshape+Spline.swift
//  MUTE.DSP — Piecewise Linear & Monotone Cubic Hermite Spline Waveshaper (`Spline.Kr`)
//

import Foundation
import Signal
import simd

public enum Spline {
	public enum Interpolation: Sendable {
		case linear
		case cubic
	}

	@usableFromInline
	struct Knot: BitwiseCopyable, Sendable {
		var x: Float64
		var y: Float64
		var m: Float64
	}

	public struct Kr<Source: Stream, Sig: Signal>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let phasor: Source
		public let anchors: Sig
		public let anchorChannels: Int
		public let maxKnots: Int
		public let mode: Interpolation
		public let extract: @Sendable (Sig.Element) -> (Int, [Float64: Float64])

		public init(
			phasor: Source,
			anchors: Sig,
			anchorChannels: Int,
			maxKnots: Int = 64,
			mode: Interpolation = .linear,
			extract: @escaping @Sendable (Sig.Element) -> (Int, [Float64: Float64])
		) {
			self.phasor = phasor
			self.anchors = anchors
			self.anchorChannels = anchorChannels
			self.maxKnots = max(2, maxKnots)
			self.mode = mode
			self.extract = extract
		}

		@inlinable
		public var count: Int { previewBroadcastCount(phasor.count, anchorChannels) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try phasor(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let ac = anchorChannels
			let outCh = try strictBroadcast(lhs: xc, rhs: ac)
			let capKnots = maxKnots
			let stridePerCh = capKnots + 1 // slot 0 stores `knotCount` in `.x`
			let box = TripleBufferMailbox<Knot>(count: ac * stridePerCh, repeating: Knot(x: 0, y: 0, m: 0))
			let bag = SubscriptionBag()
			let ext = extract
			let interp = mode

			bag.insert(anchors.subscribe { [box] raw in
				let (chIdx, dict) = ext(raw)
				guard chIdx >= 0 && chIdx < ac else { return }
				let sorted = dict.sorted { $0.key < $1.key }.prefix(capKnots)
				let kCount = sorted.count
				let xs = sorted.map(\.key)
				let ys = sorted.map(\.value)
				var ms = [Float64](repeating: 0.0, count: kCount)
				if kCount >= 2 {
					var deltas = [Float64](repeating: 0.0, count: kCount - 1)
					for i in 0..<(kCount - 1) {
						let dx = max(1e-12, xs[i + 1] - xs[i])
						deltas[i] = (ys[i + 1] - ys[i]) / dx
					}
					ms[0] = deltas[0]
					ms[kCount - 1] = deltas[kCount - 2]
					for i in 1..<(kCount - 1) {
						ms[i] = (deltas[i - 1] * deltas[i] <= 0) ? 0.0 : 0.5 * (deltas[i - 1] + deltas[i])
					}
				}
				box.writeBatch { staging in
					let base = chIdx * stridePerCh
					staging[base] = Knot(x: Float64(kCount), y: 0, m: 0)
					for i in 0..<kCount {
						staging[base + 1 + i] = Knot(x: xs[i], y: ys[i], m: ms[i])
					}
				}
			})

			return Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: xk.workspaceByteCount) { ctx, out in
				let n = ctx.frameCount
				if xc == outCh {
					xk.render(ctx, out)
				} else {
					xk.render(ctx, out.sliceChannels(0..<1))
					let ch0 = UnsafePointer(out.channelPointer(0))
					for ch in 1..<outCh { Element.Copy(x: ch0, inc: 1, y: out.channelPointer(ch), inc: 1, length: n) }
				}
				withExtendedLifetime(bag) {
					let kBase = box.readPointer()
					for ch in 0..<outCh {
						let table = kBase.advanced(by: (ac == 1 ? 0 : ch) * stridePerCh)
						let kCount = Int(table[0].x)
						let p = out.channelPointer(ch)
						guard kCount > 0 else {
							Element.Zero(x: p, inc: 1, length: n)
							continue
						}
						if kCount == 1 {
							Element.Fill(x: Element(table[1].y), y: p, inc: 1, length: n)
							continue
						}
						for i in 0..<n {
							let x = p[i].float64
							if x <= table[1].x {
								p[i] = Element(table[1].y)
							} else if x >= table[kCount].x {
								p[i] = Element(table[kCount].y)
							} else {
								var lo = 1
								var hi = kCount
								while lo + 1 < hi {
									let mid = (lo + hi) >> 1
									if table[mid].x <= x { lo = mid } else { hi = mid }
								}
								let k0 = table[lo]
								let k1 = table[lo + 1]
								let h = max(1e-12, k1.x - k0.x)
								let t = (x - k0.x) / h
								switch interp {
								case .linear:
									p[i] = Element(k0.y + t * (k1.y - k0.y))
								case .cubic:
									let t2 = t * t
									let t3 = t2 * t
									let h00 = 2 * t3 - 3 * t2 + 1
									let h10 = t3 - 2 * t2 + t
									let h01 = -2 * t3 + 3 * t2
									let h11 = t3 - t2
									p[i] = Element(h00 * k0.y + h10 * h * k0.m + h01 * k1.y + h11 * h * k1.m)
								}
							}
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(phasor, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(phasor: _weakenStreamBackEdges(phasor, targeting: ids), anchors: anchors, anchorChannels: anchorChannels, maxKnots: maxKnots, mode: mode, extract: extract)
		}
	}
}

public func spline<S: Stream, Sig: Signal>(_ phasor: S, spline anchor: Sig, mode: Spline.Interpolation = .linear) -> Spline.Kr<S, Sig>
where Sig.Element == (Int, [Float64: Float64]) {
	Spline.Kr(phasor: phasor, anchors: anchor, anchorChannels: phasor.count, mode: mode) { $0 }
}

public func spline<S: Stream, Sig: Signal>(_ phasor: S, spline anchor: Sig, mode: Spline.Interpolation = .linear) -> Spline.Kr<S, Sig>
where Sig.Element == [Float64: Float64] {
	Spline.Kr(phasor: phasor, anchors: anchor, anchorChannels: 1, mode: mode) { (0, $0) }
}

public func spline<S: Stream>(_ phasor: S, spline anchor: [Float64: Float64], mode: Spline.Interpolation = .linear) -> Spline.Kr<S, JustSignal<[Float64: Float64]>> {
	Spline.Kr(phasor: phasor, anchors: JustSignal(anchor), anchorChannels: 1, mode: mode) { (0, $0) }
}

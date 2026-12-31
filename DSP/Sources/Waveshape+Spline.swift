//
//  Waveshape+Spline.swift
//  MUTE.DSP — Linear, Quadratic & Monotone Cubic Hermite Spline Waveshaper (`Spline.Kr`, `MUSE.AltVec`)
//

import Foundation
import Signal

public enum Spline {
	public enum Interpolation: Sendable {
		case linear
		case quadratic
		case cubic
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
			// Planar POD per channel: `[knotCount, uniformInvStep, xs[0..<capKnots], ys[0..<capKnots], slopes[0..<capKnots]]`
			let stridePerCh = 2 + 3 * capKnots
			let box = TripleBufferMailbox<Element>(repeating: .zero, count: ac * stridePerCh)
			let bag = SubscriptionBag()
			let ext = extract
			let interp = mode

			bag.insert(anchors.subscribe { [box] raw in
				let (chIdx, dict) = ext(raw)
				guard chIdx >= 0 && chIdx < ac else { return }
				let sorted = dict.sorted { $0.key < $1.key }.prefix(capKnots)
				let kCount = sorted.count
				box.write { staging in
					guard let basePtr = staging.baseAddress?.advanced(by: chIdx * stridePerCh) else { return }
					Element.Zero(x: basePtr, inc: 1, length: stridePerCh)
					basePtr[0] = Element(Float64(kCount))
					guard kCount > 0 else { return }
					let xsPtr = basePtr.advanced(by: 2)
					let ysPtr = xsPtr.advanced(by: capKnots)
					let msPtr = ysPtr.advanced(by: capKnots)
					for (i, kv) in sorted.enumerated() {
						xsPtr[i] = Element(kv.key)
						ysPtr[i] = Element(kv.value)
					}
					if kCount >= 2 {
						Element.ComputeMonotoneCubicSlopes(
							xs: UnsafePointer(xsPtr),
							ys: UnsafePointer(ysPtr),
							slopes: msPtr,
							count: kCount
						)
						let span = xsPtr[kCount - 1].float64 - xsPtr[0].float64
						if span > 1e-12 {
							let step = span / Float64(kCount - 1)
							var uniform = true
							for i in 1..<kCount {
								let dx = (xsPtr[i].float64 - xsPtr[0].float64) - Float64(i) * step
								if Swift.abs(dx) > 1e-5 * span {
									uniform = false
									break
								}
							}
							if uniform {
								basePtr[1] = Element(1.0 / step)
							}
						}
					}
				}
			})

			let scratchBytes = align64(capacity * MemoryLayout<Element>.stride)

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + xk.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				guard n > 0 else { return }
				let subCtx = ctx.advancingWorkspace(by: scratchBytes)
				let xTmp = ws.assumingMemoryBound(to: Element.self)

				if xc == outCh {
					xk.render(subCtx, out)
				} else {
					xk.render(subCtx, out.sliceChannels(0..<1))
					let ch0 = UnsafePointer(out.channelPointer(0))
					for ch in 1..<outCh { Element.Copy(x: ch0, inc: 1, y: out.channelPointer(ch), inc: 1, length: n) }
				}

				withExtendedLifetime(bag) {
					let kBase = box.readPointer()
					for ch in 0..<outCh {
						let table = kBase.advanced(by: (ac == 1 ? 0 : ch) * stridePerCh)
						let kCount = Int(table[0].float64)
						let uniformInvStep = table[1]
						let xsPtr = table.advanced(by: 2)
						let ysPtr = xsPtr.advanced(by: capKnots)
						let msPtr = ysPtr.advanced(by: capKnots)
						let p = out.channelPointer(ch)

						guard kCount > 0 else {
							Element.Zero(x: p, inc: 1, length: n)
							continue
						}
						if kCount == 1 {
							Element.Fill(x: ysPtr[0], y: p, inc: 1, length: n)
							continue
						}

						Element.Copy(x: UnsafePointer(p), inc: 1, y: xTmp, inc: 1, length: n)
						switch interp {
						case .cubic:
							Element.EvaluateCubicHermite(
								xs: xsPtr,
								ys: ysPtr,
								slopes: msPtr,
								knotCount: kCount,
								x: UnsafePointer(xTmp),
								inc: 1,
								y: p,
								inc: 1,
								length: n
							)
						case .quadratic:
							if uniformInvStep > .zero && kCount >= 3 {
								Element.FMA(
									x: UnsafePointer(xTmp), inc: 1,
									scalarY: uniformInvStep,
									scalarZ: -xsPtr[0] * uniformInvStep,
									w: xTmp, inc: 1, length: n
								)
								Element.Clip(
									x: UnsafePointer(xTmp), inc: 1,
									low: .zero, high: Element(Float64(kCount - 2)),
									z: xTmp, inc: 1, length: n
								)
								Element.QuadraticInterpolate(
									table: ysPtr,
									tableLength: kCount,
									indices: UnsafePointer(xTmp),
									inc: 1,
									result: p,
									inc: 1,
									length: n
								)
							} else {
								Element.EvaluateCubicHermite(
									xs: xsPtr, ys: ysPtr, slopes: msPtr, knotCount: kCount,
									x: UnsafePointer(xTmp), inc: 1, y: p, inc: 1, length: n
								)
							}
						case .linear:
							if kCount == 2 {
								Element.EvaluateCubicHermite(
									xs: xsPtr, ys: ysPtr, slopes: msPtr, knotCount: 2,
									x: UnsafePointer(xTmp), inc: 1, y: p, inc: 1, length: n
								)
							} else if uniformInvStep > .zero {
								Element.FMA(
									x: UnsafePointer(xTmp), inc: 1,
									scalarY: uniformInvStep,
									scalarZ: -xsPtr[0] * uniformInvStep,
									w: xTmp, inc: 1, length: n
								)
								Element.Clip(
									x: UnsafePointer(xTmp), inc: 1,
									low: .zero, high: Element(Float64(kCount - 1)),
									z: xTmp, inc: 1, length: n
								)
								Element.LinearInterpolate(
									table: ysPtr,
									tableLength: kCount,
									indices: UnsafePointer(xTmp),
									inc: 1,
									result: p,
									inc: 1,
									length: n
								)
							} else {
								for i in 0..<n {
									let x = xTmp[i]
									if x <= xsPtr[0] {
										p[i] = ysPtr[0]
									} else if x >= xsPtr[kCount - 1] {
										p[i] = ysPtr[kCount - 1]
									} else {
										var lo = 0
										var hi = kCount - 1
										while lo + 1 < hi {
											let mid = (lo + hi) >> 1
											if xsPtr[mid] <= x { lo = mid } else { hi = mid }
										}
										let h = max(Element(1e-12), xsPtr[lo + 1] - xsPtr[lo])
										let t = (x - xsPtr[lo]) / h
										p[i] = ysPtr[lo] + t * (ysPtr[lo + 1] - ysPtr[lo])
									}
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

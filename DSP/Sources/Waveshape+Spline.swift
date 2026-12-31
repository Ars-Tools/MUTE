//
//  Waveshape+Spline.swift
//  MUTE.DSP — Linear, Quadratic & Monotone Cubic Hermite Spline Waveshaper (`Spline.Kr`) via `KSP.spline_interpolation` & `MUSE.AltVec`
//

import Auxiliary
import Foundation
import KSP
import Signal
import simd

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
			let maxSegs = max(1, capKnots - 1)
			let ext = extract
			let interp = mode
			let scratchBytes = align64(capacity * MemoryLayout<Element>.stride)

			switch MemoryLayout<Element>.size {
			case 8:
				// Per channel: `[kCount, uniformInvStep, x0, ys[0..<capKnots], spline_anchor_t[0..<maxSegs] as 8 Float64s each]`
				let headerLen = 3 + capKnots
				let stridePerCh = headerLen + 8 * maxSegs
				let box = TripleBufferMailbox<Float64>(repeating: 0.0, count: ac * stridePerCh)
				let bag = SubscriptionBag()

				bag.insert(anchors.subscribe { [box] raw in
					let (chIdx, dict) = ext(raw)
					guard chIdx >= 0 && chIdx < ac else { return }
					let sorted = dict.sorted { $0.key < $1.key }.prefix(capKnots)
					let kCount = sorted.count
					var xs = [Float64](repeating: 0.0, count: max(1, kCount))
					var ys = [Float64](repeating: 0.0, count: max(1, kCount))
					var ms = [Float64](repeating: 0.0, count: max(1, kCount))
					for (i, kv) in sorted.enumerated() {
						xs[i] = kv.key
						ys[i] = kv.value
					}
					if kCount >= 2 && interp != .linear {
						xs.withUnsafeBufferPointer { xb in
							ys.withUnsafeBufferPointer { yb in
								ms.withUnsafeMutableBufferPointer { mb in
									Float64.ComputeMonotoneCubicSlopes(
										xs: xb.baseAddress!, ys: yb.baseAddress!, slopes: mb.baseAddress!, count: kCount
									)
								}
							}
						}
					}
					box.write { staging in
						guard let base = staging.baseAddress?.advanced(by: chIdx * stridePerCh) else { return }
						Float64.Zero(x: base, inc: 1, length: stridePerCh)
						base[0] = Float64(kCount)
						guard kCount > 0 else { return }
						base[2] = xs[0]
						let ysDst = base.advanced(by: 3)
						for i in 0..<kCount { ysDst[i] = ys[i] }
						guard kCount >= 2 else { return }

						let span = xs[kCount - 1] - xs[0]
						if span > 1e-12 {
							let step = span / Float64(kCount - 1)
							var uniform = true
							for i in 1..<kCount {
								if Swift.abs((xs[i] - xs[0]) - Float64(i) * step) > 1e-5 * span {
									uniform = false
									break
								}
							}
							if uniform { base[1] = 1.0 / step }
						}

						let segPtr = UnsafeMutableRawPointer(base.advanced(by: headerLen)).assumingMemoryBound(to: spline_anchor_t.self)
						for s in 0..<(kCount - 1) {
							let x0 = xs[s], x1 = xs[s + 1]
							let y0 = ys[s], y1 = ys[s + 1]
							let dx = max(1e-12, x1 - x0)
							let dy = y1 - y0
							let zx = 1.0 / dx
							let zy = -x0 * zx
							let wz = (interp == .linear) ? 0.0 : fma(ms[s], dx, -dy)
							let ww = (interp == .linear) ? 0.0 : fma(-ms[s + 1], dx, dy)
							segPtr[s] = spline_anchor_t(
								x: SIMD4<Float64>(x0, x1, zx, zy),
								y: SIMD4<Float64>(y0, y1, wz, ww)
							)
						}
					}
				})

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
					let xTmp = ws.assumingMemoryBound(to: Float64.self)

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
							let kCount = Int(table[0])
							let uniformInvStep = table[1]
							let x0 = table[2]
							let ysPtr = table.advanced(by: 3)
							let segPtr = UnsafeRawPointer(table.advanced(by: headerLen)).assumingMemoryBound(to: spline_anchor_t.self)
							let p = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float64.self)

							if kCount <= 0 {
								Float64.Zero(x: p, inc: 1, length: n)
							} else if kCount == 1 {
								Float64.Fill(x: ysPtr[0], y: p, inc: 1, length: n)
							} else if interp == .quadratic && uniformInvStep > 0.0 && kCount >= 3 {
								Float64.FMA(x: UnsafePointer(p), inc: 1, scalarY: uniformInvStep, scalarZ: -x0 * uniformInvStep, w: xTmp, inc: 1, length: n)
								Float64.Clip(x: UnsafePointer(xTmp), inc: 1, low: 0.0, high: Float64(kCount - 2), z: xTmp, inc: 1, length: n)
								Float64.QuadraticInterpolate(table: ysPtr, tableLength: kCount, indices: UnsafePointer(xTmp), inc: 1, result: p, inc: 1, length: n)
							} else {
								Float64.Copy(x: UnsafePointer(p), inc: 1, y: xTmp, inc: 1, length: n)
								KSP.spline_interpolation(UnsafePointer(xTmp), p, segPtr, kCount - 1, n)
							}
						}
					}
				}

			case 4:
				let headerLen = 3 + capKnots
				let stridePerCh = headerLen + 8 * maxSegs
				let box = TripleBufferMailbox<Float32>(repeating: 0.0, count: ac * stridePerCh)
				let bag = SubscriptionBag()

				bag.insert(anchors.subscribe { [box] raw in
					let (chIdx, dict) = ext(raw)
					guard chIdx >= 0 && chIdx < ac else { return }
					let sorted = dict.sorted { $0.key < $1.key }.prefix(capKnots)
					let kCount = sorted.count
					var xs = [Float32](repeating: 0.0, count: max(1, kCount))
					var ys = [Float32](repeating: 0.0, count: max(1, kCount))
					var ms = [Float32](repeating: 0.0, count: max(1, kCount))
					for (i, kv) in sorted.enumerated() {
						xs[i] = Float32(kv.key)
						ys[i] = Float32(kv.value)
					}
					if kCount >= 2 && interp != .linear {
						xs.withUnsafeBufferPointer { xb in
							ys.withUnsafeBufferPointer { yb in
								ms.withUnsafeMutableBufferPointer { mb in
									Float32.ComputeMonotoneCubicSlopes(
										xs: xb.baseAddress!, ys: yb.baseAddress!, slopes: mb.baseAddress!, count: kCount
									)
								}
							}
						}
					}
					box.write { staging in
						guard let base = staging.baseAddress?.advanced(by: chIdx * stridePerCh) else { return }
						Float32.Zero(x: base, inc: 1, length: stridePerCh)
						base[0] = Float32(kCount)
						guard kCount > 0 else { return }
						base[2] = xs[0]
						let ysDst = base.advanced(by: 3)
						for i in 0..<kCount { ysDst[i] = ys[i] }
						guard kCount >= 2 else { return }

						let span = Float64(xs[kCount - 1] - xs[0])
						if span > 1e-12 {
							let step = span / Float64(kCount - 1)
							var uniform = true
							for i in 1..<kCount {
								if Swift.abs(Float64(xs[i] - xs[0]) - Float64(i) * step) > 1e-4 * span {
									uniform = false
									break
								}
							}
							if uniform { base[1] = Float32(1.0 / step) }
						}

						let segPtr = UnsafeMutableRawPointer(base.advanced(by: headerLen)).assumingMemoryBound(to: spline_anchor_f32_t.self)
						for s in 0..<(kCount - 1) {
							let x0 = xs[s], x1 = xs[s + 1]
							let y0 = ys[s], y1 = ys[s + 1]
							let dx = max(Float32(1e-9), x1 - x0)
							let dy = y1 - y0
							let zx = 1.0 / dx
							let zy = -x0 * zx
							let wz = (interp == .linear) ? Float32.zero : fma(ms[s], dx, -dy)
							let ww = (interp == .linear) ? Float32.zero : fma(-ms[s + 1], dx, dy)
							segPtr[s] = spline_anchor_f32_t(
								x: SIMD4<Float32>(x0, x1, zx, zy),
								y: SIMD4<Float32>(y0, y1, wz, ww)
							)
						}
					}
				})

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
					let xTmp = ws.assumingMemoryBound(to: Float32.self)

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
							let kCount = Int(table[0])
							let uniformInvStep = table[1]
							let x0 = table[2]
							let ysPtr = table.advanced(by: 3)
							let segPtr = UnsafeRawPointer(table.advanced(by: headerLen)).assumingMemoryBound(to: spline_anchor_f32_t.self)
							let p = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float32.self)

							if kCount <= 0 {
								Float32.Zero(x: p, inc: 1, length: n)
							} else if kCount == 1 {
								Float32.Fill(x: ysPtr[0], y: p, inc: 1, length: n)
							} else if interp == .quadratic && uniformInvStep > 0.0 && kCount >= 3 {
								Float32.FMA(x: UnsafePointer(p), inc: 1, scalarY: uniformInvStep, scalarZ: -x0 * uniformInvStep, w: xTmp, inc: 1, length: n)
								Float32.Clip(x: UnsafePointer(xTmp), inc: 1, low: 0.0, high: Float32(kCount - 2), z: xTmp, inc: 1, length: n)
								Float32.QuadraticInterpolate(table: ysPtr, tableLength: kCount, indices: UnsafePointer(xTmp), inc: 1, result: p, inc: 1, length: n)
							} else {
								Float32.Copy(x: UnsafePointer(p), inc: 1, y: xTmp, inc: 1, length: n)
								KSP.spline_interpolation(UnsafePointer(xTmp), p, segPtr, kCount - 1, n)
							}
						}
					}
				}

			default:
				preconditionFailure("Unsupported DSPScalar")
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(phasor, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(phasor: _weakenStreamBackEdges(phasor, targeting: ids), anchors: anchors, anchorChannels: anchorChannels, maxKnots: maxKnots, mode: mode, extract: extract)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(phasor, targeting: ids) {
				return Kr<AnyStream<Element>, Sig>(phasor: _weakenChildErased(phasor, targeting: ids), anchors: anchors, anchorChannels: anchorChannels, maxKnots: maxKnots, mode: mode, extract: extract)
			}
			return _weakeningBackEdges(targeting: ids)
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

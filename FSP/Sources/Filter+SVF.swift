//
//  Filter+SVF.swift
//  MUTE.FSP — Chamberlin / Topology-Preserving State-Variable Filter (`Filter.SVF.Kr` & `Filter.SVF.Ar`)
//

import Accelerate
import Auxiliary
import CoreMedia
import DSP
import KSP
import Signal

extension DSP.Filter {
	public enum SVF {
		public struct Kr<Source: DSP.Stream, Cutoff: Signal, Factor: Signal>: DSP.Stream, _GraphRewrite
		where Cutoff.Element == (Int, any DSP.Frequency), Factor.Element == (Int, Float64) {
			public typealias Element = Source.Element
			public let source: Source
			public let cutoff: Cutoff
			public let cutoffChannels: Int
			public let factor: Factor
			public let factorChannels: Int

			public init(
				source: Source,
				cutoff: Cutoff,
				cutoffChannels: Int? = nil,
				factor: Factor,
				factorChannels: Int? = nil
			) {
				self.source = source
				self.cutoff = cutoff
				self.cutoffChannels = cutoffChannels ?? source.count
				self.factor = factor
				self.factorChannels = factorChannels ?? source.count
			}

			@inlinable
			public var count: Int {
				fspPreviewBroadcast(fspPreviewBroadcast(source.count, cutoffChannels), factorChannels) * 3
			}

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let xk = try source(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let wc = try strictBroadcast(lhs: try strictBroadcast(lhs: xc, rhs: cutoffChannels), rhs: factorChannels)
				let cc = cutoffChannels
				let qc = factorChannels

				let pqBox = TripleBufferMailbox<SIMD2<Float64>>(
					count: wc,
					repeating: SIMD2<Float64>(0.0, 0.5.squareRoot())
				)
				let bag = SubscriptionBag()
				bag.insert(cutoff.subscribe { [pqBox] pair in
					let (idx, freq) = pair
					let inc = freq.increment(sampleRate: sampleRate)
					pqBox.writeBatch { buf in
						if cc == 1 {
							for ch in 0..<wc { buf[ch].x = inc }
						} else if idx >= 0 && idx < wc {
							buf[idx].x = inc
						}
					}
				})
				bag.insert(factor.subscribe { [pqBox] pair in
					let (idx, q) = pair
					pqBox.writeBatch { buf in
						if qc == 1 {
							for ch in 0..<wc { buf[ch].y = q }
						} else if idx >= 0 && idx < wc {
							buf[idx].y = q
						}
					}
				})

				let state = Autorelease.Memory(repeating: SIMD2<Float64>.zero, count: wc)
				let elemBytes = align64(xc * capacity * MemoryLayout<Element>.stride)
				let f64Bytes = align64((xc + 3 * wc) * capacity * MemoryLayout<Float64>.stride)
				let totalScratch = elemBytes + f64Bytes

				return DSP.Kernel(
					count: 3 * wc,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + xk.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					let stPtr = state.start.assumingMemoryBound(to: SIMD2<Float64>.self)
					if ctx.flags.contains(.reset) {
						for ch in 0..<wc { stPtr[ch] = .zero }
					}
					let pqPtr = withExtendedLifetime(bag) { pqBox.readPointer() }
					let xBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: xc, frameCount: n, stride: n)
					xk.render(ctx.advancingWorkspace(by: totalScratch), xBuf)

					let xF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let yF64 = xF64.advanced(by: xc * n)
					for ch in 0..<xc {
						let s = xBuf.channelPointer(ch)
						let d = xF64.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}

					let xs = xc == 1 ? 0 : n
					let ldy = wc * n
					for ch in 0..<wc {
						let pq = pqPtr[ch]
						state_variable_filter_static(
							xF64.advanced(by: ch * xs),
							yF64.advanced(by: ch * n),
							ldy,
							pq.x,
							pq.y,
							stPtr.advanced(by: ch),
							n
						)
					}
					for ch in 0..<(3 * wc) {
						let s = yF64.advanced(by: ch * n)
						let d = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					source: _weakenStreamBackEdges(source, targeting: ids),
					cutoff: cutoff,
					cutoffChannels: cutoffChannels,
					factor: factor,
					factorChannels: factorChannels
				)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Kr<AnyStream<Element>, Cutoff, Factor>(
						source: _weakenChildErased(source, targeting: ids),
						cutoff: cutoff,
						cutoffChannels: cutoffChannels,
						factor: factor,
						factorChannels: factorChannels
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}

		public struct Ar<Source: DSP.Stream, Cutoff: DSP.Stream, Factor: DSP.Stream>: DSP.Stream, _GraphRewrite
		where Source.Element == Cutoff.Element, Cutoff.Element == Factor.Element {
			public typealias Element = Source.Element
			public let source: Source
			public let cutoff: Cutoff
			public let factor: Factor

			public init(source: Source, cutoff: Cutoff, factor: Factor) {
				self.source = source
				self.cutoff = cutoff
				self.factor = factor
			}

			@inlinable
			public var count: Int {
				fspPreviewBroadcast(fspPreviewBroadcast(source.count, cutoff.count), factor.count) * 3
			}

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let xk = try source(sampleRate: sampleRate, capacity: capacity)
				let yk = try cutoff(sampleRate: sampleRate, capacity: capacity)
				let zk = try factor(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let yc = yk.count
				let zc = zk.count
				let wc = try strictBroadcast(lhs: try strictBroadcast(lhs: xc, rhs: yc), rhs: zc)
				let dt = 1.0 / sampleRate

				let state = Autorelease.Memory(repeating: SIMD2<Float64>.zero, count: wc)
				let elemBytes = align64((xc + yc + zc) * capacity * MemoryLayout<Element>.stride)
				let f64Bytes = align64((xc + yc + zc + 3 * wc) * capacity * MemoryLayout<Float64>.stride)
				let totalScratch = elemBytes + f64Bytes
				let childWS = max(xk.workspaceByteCount, max(yk.workspaceByteCount, zk.workspaceByteCount))

				return DSP.Kernel(
					count: 3 * wc,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + childWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					let stPtr = state.start.assumingMemoryBound(to: SIMD2<Float64>.self)
					if ctx.flags.contains(.reset) {
						for ch in 0..<wc { stPtr[ch] = .zero }
					}
					let subCtx = ctx.advancingWorkspace(by: totalScratch)
					let elemStride = capacity * MemoryLayout<Element>.stride
					let xBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: xc, frameCount: n, stride: n)
					let yBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: xc * elemStride, channelCount: yc, frameCount: n, stride: n)
					let zBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: (xc + yc) * elemStride, channelCount: zc, frameCount: n, stride: n)
					xk.render(subCtx, xBuf)
					yk.render(subCtx, yBuf)
					zk.render(subCtx, zBuf)

					let xF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let pF64 = xF64.advanced(by: xc * n)
					let qF64 = pF64.advanced(by: yc * n)
					let outF64 = qF64.advanced(by: zc * n)

					for ch in 0..<xc {
						let s = xBuf.channelPointer(ch)
						let d = xF64.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
					for ch in 0..<yc {
						let s = UnsafePointer(yBuf.channelPointer(ch))
						let d = pF64.advanced(by: ch * n)
						if n > 0 {
							Element.Copy(x: s, inc: 1, y: d, inc: 1, length: n)
							Float64.Scale(x: UnsafePointer(d), inc: 1, y: dt, z: d, inc: 1, length: n)
						}
					}
					for ch in 0..<zc {
						let s = zBuf.channelPointer(ch)
						let d = qF64.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}

					let xs = xc == 1 ? 0 : n
					let ps = yc == 1 ? 0 : n
					let qs = zc == 1 ? 0 : n
					let ldy = wc * n
					for ch in 0..<wc {
						state_variable_filter_active(
							xF64.advanced(by: ch * xs),
							outF64.advanced(by: ch * n),
							ldy,
							pF64.advanced(by: ch * ps),
							qF64.advanced(by: ch * qs),
							stPtr.advanced(by: ch),
							n
						)
					}
					for ch in 0..<(3 * wc) {
						let s = outF64.advanced(by: ch * n)
						let d = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
				_collectStreamAnchors(cutoff, into: &anchors)
				_collectStreamAnchors(factor, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					source: _weakenStreamBackEdges(source, targeting: ids),
					cutoff: _weakenStreamBackEdges(cutoff, targeting: ids),
					factor: _weakenStreamBackEdges(factor, targeting: ids)
				)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids)
					|| _streamContainsDirectClassAnchor(cutoff, targeting: ids)
					|| _streamContainsDirectClassAnchor(factor, targeting: ids) {
					return Ar<AnyStream<Element>, AnyStream<Element>, AnyStream<Element>>(
						source: _weakenChildErased(source, targeting: ids),
						cutoff: _weakenChildErased(cutoff, targeting: ids),
						factor: _weakenChildErased(factor, targeting: ids)
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

public func filter<S: DSP.Stream, Freq: DSP.Frequency, CSig: Signal<(Int, Freq)>, QSig: Signal<(Int, Float64)>>(
	_ source: S,
	svf: (ω₀: CSig, quality: QSig)
) -> DSP.Filter.SVF.Kr<S, MapSignal<CSig, (Int, any DSP.Frequency)>, QSig> {
	DSP.Filter.SVF.Kr(
		source: source,
		cutoff: svf.ω₀.map { ($0.0, $0.1 as any DSP.Frequency) },
		cutoffChannels: source.count,
		factor: svf.quality,
		factorChannels: source.count
	)
}

public func filter<S: DSP.Stream, Freq: DSP.Frequency, CSig: Signal<Freq>, QSig: Signal<Float64>>(
	_ source: S,
	svf: (ω₀: CSig, quality: QSig)
) -> DSP.Filter.SVF.Kr<S, MapSignal<CSig, (Int, any DSP.Frequency)>, MapSignal<QSig, (Int, Float64)>> {
	DSP.Filter.SVF.Kr(
		source: source,
		cutoff: svf.ω₀.map { (0, $0 as any DSP.Frequency) },
		cutoffChannels: 1,
		factor: svf.quality.map { (0, $0) },
		factorChannels: 1
	)
}

public func filter<S: DSP.Stream, Freq: DSP.Frequency>(
	_ source: S,
	svf: (ω₀: Freq, quality: Float64)
) -> DSP.Filter.SVF.Kr<S, JustSignal<(Int, any DSP.Frequency)>, JustSignal<(Int, Float64)>> {
	DSP.Filter.SVF.Kr(
		source: source,
		cutoff: JustSignal((0, svf.ω₀ as any DSP.Frequency)),
		cutoffChannels: 1,
		factor: JustSignal((0, svf.quality)),
		factorChannels: 1
	)
}

public func filter<S: DSP.Stream, C: DSP.Stream, Q: DSP.Stream>(
	_ source: S,
	svf: (ω₀: C, quality: Q)
) -> DSP.Filter.SVF.Ar<S, C, Q> where S.Element == C.Element, C.Element == Q.Element {
	DSP.Filter.SVF.Ar(source: source, cutoff: svf.ω₀, factor: svf.quality)
}

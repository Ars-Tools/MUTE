//
//  Filter+Lattice.swift
//  MUTE.FSP — All-Pole / PARCOR Lattice Filter (`Filter.Lattice.Kr` & `Filter.Lattice.Ar`)
//

import Accelerate
import Auxiliary
import CoreMedia
import DSP
import KSP
import Signal

extension DSP.Filter {
	public enum Lattice {
		public struct Kr<Source: DSP.Stream, Sig: Signal, K: DSP.Filter.Kernel<Float64>>: DSP.Stream, _GraphRewrite
		where Sig.Element == (Int, K) {
			public typealias Element = Source.Element
			public let x₀: Source
			public let p₀: Sig
			public let filterChannels: Int
			public let order: Int

			public init(x₀: Source, p₀: Sig, filterChannels: Int? = nil, order: Int) {
				self.x₀ = x₀
				self.p₀ = p₀
				self.filterChannels = filterChannels ?? x₀.count
				self.order = order
			}

			@inlinable
			public var count: Int { fspPreviewBroadcast(x₀.count, filterChannels) }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let xk = try x₀(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let fc = filterChannels
				let outCh = try strictBroadcast(lhs: xc, rhs: fc)
				let ord = max(1, order)
				let interval = CMTime(value: 1, timescale: CMTimeScale(clamping: Int(sampleRate.rounded())))

				let obj = Autorelease.Object(object: lattice_filter_create(ord, outCh)) { lattice_filter_destroy($0) }
				let parcorBox = TripleBufferMailbox<Float64>(count: outCh * ord, repeating: 0.0)
				let bag = SubscriptionBag()

				let flat = p₀.flatMap { pair -> MapSignal<K.KernelCoefficients, (Int, K.B)> in
					let (idx, k) = pair
					return k.coefficient(for: interval).map { (idx, $0) }
				}
				bag.insert(flat.subscribe { [parcorBox] pair in
					let (idx, coeffs) = pair
					parcorBox.writeBatch { buf in
						if fc == 1 {
							for ch in 0..<outCh {
								let base = ch * ord
								var j = 0
								for v in coeffs.prefix(ord) { buf[base + j] = v; j += 1 }
								while j < ord { buf[base + j] = 0.0; j += 1 }
							}
						} else if idx >= 0 && idx < outCh {
							let base = idx * ord
							var j = 0
							for v in coeffs.prefix(ord) { buf[base + j] = v; j += 1 }
							while j < ord { buf[base + j] = 0.0; j += 1 }
						}
					}
				})

				let elemBytes = align64(xc * capacity * MemoryLayout<Element>.stride)
				let f64Bytes = align64(outCh * capacity * MemoryLayout<Float64>.stride)
				let totalScratch = elemBytes + f64Bytes

				return DSP.Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + xk.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { lattice_filter_reset(obj.reference) }
					let n = ctx.frameCount
					let pPtr = withExtendedLifetime(bag) { parcorBox.readPointer() }
					let xBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: xc, frameCount: n, stride: n)
					xk.render(ctx.advancingWorkspace(by: totalScratch), xBuf)

					let f64Mem = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					for ch in 0..<outCh {
						let src = xBuf.channelPointer(xc == 1 ? 0 : ch)
						let dst = f64Mem.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
					lattice_filter_static(obj.reference, pPtr, ord, f64Mem, n, f64Mem, n, n)
					for ch in 0..<outCh {
						let src = f64Mem.advanced(by: ch * n)
						let dst = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(x₀, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(x₀: _weakenStreamBackEdges(x₀, targeting: ids), p₀: p₀, filterChannels: filterChannels, order: order)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
				if _streamContainsDirectClassAnchor(x₀, targeting: ids) {
					return Kr<AnyStream<Element>, Sig, K>(x₀: _weakenChildErased(x₀, targeting: ids), p₀: p₀, filterChannels: filterChannels, order: order)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}

		public struct Ar<Source: DSP.Stream, ParcorStream: DSP.Stream>: DSP.Stream, _GraphRewrite
		where Source.Element == ParcorStream.Element {
			public typealias Element = Source.Element
			public let x₀: Source
			public let p₀: ParcorStream

			public init(x₀: Source, p₀: ParcorStream) {
				self.x₀ = x₀
				self.p₀ = p₀
			}

			@inlinable
			public var count: Int { x₀.count }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let xk = try x₀(sampleRate: sampleRate, capacity: capacity)
				let pk = try p₀(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let pc = pk.count
				guard xc > 0, pc > 0 else { throw DSPError.invalidChannelCount(min(xc, pc)) }

				let obj = Autorelease.Object(object: lattice_filter_create(pc, xc)) { lattice_filter_destroy($0) }
				let elemBytes = align64(pc * capacity * MemoryLayout<Element>.stride)
				let f64Bytes = align64((xc + pc) * capacity * MemoryLayout<Float64>.stride)
				let totalScratch = elemBytes + f64Bytes
				let childWS = max(xk.workspaceByteCount, pk.workspaceByteCount)

				return DSP.Kernel(
					count: xc,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + childWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { lattice_filter_reset(obj.reference) }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: totalScratch)
					xk.render(subCtx, out)
					let pBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: pc, frameCount: n, stride: n)
					pk.render(subCtx, pBuf)

					let xF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let pF64 = xF64.advanced(by: xc * n)
					for ch in 0..<xc {
						let s = out.channelPointer(ch)
						let d = xF64.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
					for ch in 0..<pc {
						let s = pBuf.channelPointer(ch)
						let d = pF64.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
					lattice_filter_active(obj.reference, pF64, n, xF64, n, xF64, n, n)
					for ch in 0..<xc {
						let s = xF64.advanced(by: ch * n)
						let d = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(x₀, into: &anchors)
				_collectStreamAnchors(p₀, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(x₀: _weakenStreamBackEdges(x₀, targeting: ids), p₀: _weakenStreamBackEdges(p₀, targeting: ids))
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
				if _streamContainsDirectClassAnchor(x₀, targeting: ids)
					|| _streamContainsDirectClassAnchor(p₀, targeting: ids) {
					return Ar<AnyStream<Element>, AnyStream<Element>>(
						x₀: _weakenChildErased(x₀, targeting: ids),
						p₀: _weakenChildErased(p₀, targeting: ids)
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

public func filter<S: DSP.Stream, K: DSP.Filter.Kernel<Float64>, Sig: Signal<(Int, K)>>(
	_ source: S,
	stg pₙ: Sig,
	order: Int
) -> DSP.Filter.Lattice.Kr<S, Sig, K> {
	DSP.Filter.Lattice.Kr(x₀: source, p₀: pₙ, filterChannels: source.count, order: order)
}

public func filter<S: DSP.Stream, K: DSP.Filter.Kernel<Float64>, Sig: Signal<K>>(
	_ source: S,
	stg pₙ: Sig,
	order: Int
) -> DSP.Filter.Lattice.Kr<S, MapSignal<Sig, (Int, K)>, K> {
	DSP.Filter.Lattice.Kr(x₀: source, p₀: pₙ.map { (0, $0) }, filterChannels: 1, order: order)
}

public func filter<S: DSP.Stream, K: DSP.Filter.Kernel<Float64>, C: Collection<K>>(
	_ source: S,
	stg pₙ: C,
	order: Int
) -> DSP.Filter.Lattice.Kr<S, SequenceSignal<Array<(Int, K)>>, K> where C: Sendable {
	let indexed = Array(pₙ.enumerated().map { ($0.offset, $0.element) }).signal
	return DSP.Filter.Lattice.Kr(x₀: source, p₀: indexed, filterChannels: pₙ.count, order: order)
}

public func filter<S: DSP.Stream, K: DSP.Filter.Kernel<Float64>>(
	_ source: S,
	stg pₙ: K
) -> DSP.Filter.Lattice.Kr<S, JustSignal<(Int, K)>, K> {
	DSP.Filter.Lattice.Kr(x₀: source, p₀: JustSignal((0, pₙ)), filterChannels: 1, order: pₙ.count)
}

@_disfavoredOverload
public func filter<S: DSP.Stream>(_ source: S, stg pₙ: Float64...) -> DSP.Filter.Lattice.Kr<S, JustSignal<(Int, [Float64])>, [Float64]> {
	filter(source, stg: pₙ)
}

public func filter<S: DSP.Stream, P: DSP.Stream>(_ source: S, stg parcor: P) -> DSP.Filter.Lattice.Ar<S, P>
where S.Element == P.Element {
	DSP.Filter.Lattice.Ar(x₀: source, p₀: parcor)
}

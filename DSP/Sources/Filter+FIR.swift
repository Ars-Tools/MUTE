//
//  Filter+FIR.swift
//  MUTE.DSP — Strict-Broadcast Lock-Free FIR Filtering (`Filter.FIR.Kr` & `Filter.FIR.Ar`) via `AltVec.Convolve` & `KSP.transversal_filter_active`
//

import Accelerate
import Auxiliary
import CoreMedia
import Foundation
import KSP
import Signal

extension Filter {
	public enum FIR {
		public enum Domain: Sendable {
			case time
			case freq

			@inlinable
			public init(auto count: Int) {
				self = count < 128 ? .time : .freq
			}
		}

		/// Control-rate FIR filter (`Kr`) supporting `Float32` & `Float64`, lock-free `TripleBufferMailbox` tap updates,
		/// and strict `1/N` channel broadcasting (`1×1 -> 1`, `N×1 -> N`, `1×N -> N`, `N×N -> N`, `2×3 -> throws`).
		public struct Kr<Source: Stream, Sig: Signal, K: Filter.Kernel>: Stream, _GraphRewrite
		where K.Scalar: BinaryFloatingPoint {
			public typealias Element = Source.Element
			public let source: Source
			public let kernels: Sig
			public let filterChannels: Int
			public let tapCount: Int
			public let domain: Domain
			public let extract: @Sendable (Sig.Element) -> (Int, K)

			public init(
				source: Source,
				kernels: Sig,
				filterChannels: Int,
				tapCount: Int,
				domain: Domain = .time,
				extract: @escaping @Sendable (Sig.Element) -> (Int, K)
			) {
				self.source = source
				self.kernels = kernels
				self.filterChannels = filterChannels
				self.tapCount = tapCount
				self.domain = domain
				self.extract = extract
			}

			@inlinable
			public var count: Int { previewBroadcastCount(source.count, filterChannels) }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard tapCount > 0 else {
					throw DSPError.invalidConfiguration("FIR tap count must be >= 1")
				}
				let xk = try source(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let fc = filterChannels
				let outCh = try strictBroadcast(lhs: xc, rhs: fc)

				let bLen = tapCount
				let overlap = bLen - 1
				let mailbox = TripleBufferMailbox<Element>(repeating: .zero, count: fc * bLen)
				mailbox.write { staging in
					for c in 0..<fc {
						staging[c * bLen] = 1
					}
				}
				let bag = SubscriptionBag()
				let ts = sampleIntervalCMTime(sampleRate: sampleRate)
				let ext = extract
				let flatSig = kernels.flatMap { raw -> MapSignal<K.KernelCoefficients, (Int, K.B)> in
					let (idx, kern) = ext(raw)
					return kern.coefficient(for: ts).map { (idx, $0) }
				}
				bag.insert(flatSig.subscribe { [mailbox] chIdx, taps in
					guard chIdx >= 0 && chIdx < fc else { return }
					mailbox.write { staging in
						guard let basePtr = staging.baseAddress?.advanced(by: chIdx * bLen) else { return }
						Element.Zero(x: basePtr, inc: 1, length: bLen)
						let validCount = min(bLen, taps.count)
						for k in 0..<validCount {
							basePtr[k] = Element(Float64(taps[k]))
						}
					}
				})

				let state = Oversample.OverlapHistory<Element>(channels: xc, overlap: overlap)
				let rowStride = overlap + capacity
				let scratchBytes = align64(xc * rowStride * MemoryLayout<Element>.stride)

				return DSP.Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: scratchBytes + xk.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) {
						state.reset()
					}
					let n = ctx.frameCount
					guard n > 0 else { return }
					let workBase = ws.assumingMemoryBound(to: Element.self)
					if overlap > 0 {
						for ch in 0..<xc {
							Element.Copy(
								x: UnsafePointer(state.history.advanced(by: ch * overlap)), inc: 1,
								y: workBase.advanced(by: ch * rowStride), inc: 1,
								length: overlap
							)
						}
					}
					let srcOut = PlanarMutableBuffer<Element>.strided(
						base: workBase.advanced(by: overlap),
						channelCount: xc,
						frameCount: n,
						stride: rowStride
					)
					xk.render(ctx.advancingWorkspace(by: scratchBytes), srcOut)

					withExtendedLifetime(bag) {
						let tapsBase = mailbox.readPointer()
						for ch in 0..<outCh {
							let inCh = (xc == 1) ? 0 : ch
							let fltCh = (fc == 1) ? 0 : ch
							let sigRow = UnsafePointer(workBase.advanced(by: inCh * rowStride))
							let tapsEnd = tapsBase.advanced(by: fltCh * bLen + (bLen - 1))
							Element.Convolve(
								signal: sigRow, inc: 1,
								filterEnd: tapsEnd, filterInc: -1,
								result: out.channelPointer(ch), inc: 1,
								resultLength: n, filterLength: bLen
							)
						}
					}

					if overlap > 0 {
						for ch in 0..<xc {
							let sigRow = UnsafePointer(workBase.advanced(by: ch * rowStride))
							Element.Copy(
								x: sigRow.advanced(by: n), inc: 1,
								y: state.history.advanced(by: ch * overlap), inc: 1,
								length: overlap
							)
						}
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					source: _weakenStreamBackEdges(source, targeting: ids),
					kernels: kernels,
					filterChannels: filterChannels,
					tapCount: tapCount,
					domain: domain,
					extract: extract
				)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Kr<AnyStream<Element>, Sig, K>(
						source: _weakenChildErased(source, targeting: ids),
						kernels: kernels,
						filterChannels: filterChannels,
						tapCount: tapCount,
						domain: domain,
						extract: extract
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}

		/// Audio-rate time-varying FIR filter (`Ar`) via `KSP` `transversal_filter_active`,
		/// where `taps` channels encode `[b_0, b_1, ..., b_{M-1}]`.
		public struct Ar<Source: Stream, TapStream: Stream>: Stream, _GraphRewrite
		where Source.Element == TapStream.Element {
			public typealias Element = Source.Element
			public let source: Source
			public let taps: TapStream

			public init(source: Source, taps: TapStream) {
				self.source = source
				self.taps = taps
			}

			@inlinable
			public var count: Int { source.count }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let xk = try source(sampleRate: sampleRate, capacity: capacity)
				let bk = try taps(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let bLen = bk.count
				guard bLen > 0 else { throw DSPError.invalidChannelCount(bLen) }

				// `(bLen + 1) * capacity` scratch: `[ones[0..<n], b[0..<bLen * n]]`
				let totalScratch = align64((bLen + 1) * capacity * MemoryLayout<Element>.stride)
				let childWS = max(xk.workspaceByteCount, bk.workspaceByteCount)

				switch MemoryLayout<Element>.size {
				case 8:
					let filters = (0..<xc).map { _ in
						Autorelease.Object(object: KSP.transversal_filter_create(bLen, 1)) {
							KSP.transversal_filter_destroy($0)
						}
					}
					return DSP.Kernel(
						count: xc,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: totalScratch + childWS
					) { ctx, out in
						guard let ws = ctx.workspace else { return }
						if ctx.flags.contains(.reset) {
							for f in filters { KSP.transversal_filter_reset(f.reference) }
						}
						let n = ctx.frameCount
						guard n > 0 else { return }
						let subCtx = ctx.advancingWorkspace(by: totalScratch)
						xk.render(subCtx, out)
						let onesPtr = ws.assumingMemoryBound(to: Float64.self)
						Float64.Fill(x: 1.0, y: onesPtr, inc: 1, length: n)
						let bBase = onesPtr.advanced(by: n)
						let bBuf = PlanarMutableBuffer<Element>.strided(
							base: ws.assumingMemoryBound(to: Element.self).advanced(by: n),
							channelCount: bLen,
							frameCount: n,
							stride: n
						)
						bk.render(subCtx, bBuf)
						for ch in 0..<xc {
							let p = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float64.self)
							KSP.transversal_filter_active(
								filters[ch].reference,
								UnsafePointer(bBase), n,
								UnsafePointer(onesPtr), n,
								UnsafePointer(p),
								p,
								n
							)
						}
					}

				case 4:
					let filters = (0..<xc).map { _ in
						Autorelease.Object(object: KSP.transversal_filter_create_f32(bLen, 1)) {
							KSP.transversal_filter_destroy($0)
						}
					}
					return DSP.Kernel(
						count: xc,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: totalScratch + childWS
					) { ctx, out in
						guard let ws = ctx.workspace else { return }
						if ctx.flags.contains(.reset) {
							for f in filters { KSP.transversal_filter_reset(f.reference) }
						}
						let n = ctx.frameCount
						guard n > 0 else { return }
						let subCtx = ctx.advancingWorkspace(by: totalScratch)
						xk.render(subCtx, out)
						let onesPtr = ws.assumingMemoryBound(to: Float32.self)
						Float32.Fill(x: 1.0, y: onesPtr, inc: 1, length: n)
						let bBase = onesPtr.advanced(by: n)
						let bBuf = PlanarMutableBuffer<Element>.strided(
							base: ws.assumingMemoryBound(to: Element.self).advanced(by: n),
							channelCount: bLen,
							frameCount: n,
							stride: n
						)
						bk.render(subCtx, bBuf)
						for ch in 0..<xc {
							let p = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float32.self)
							KSP.transversal_filter_active(
								filters[ch].reference,
								UnsafePointer(bBase), n,
								UnsafePointer(onesPtr), n,
								UnsafePointer(p),
								p,
								n
							)
						}
					}

				default:
					preconditionFailure("Unsupported DSPScalar")
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
				_collectStreamAnchors(taps, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					source: _weakenStreamBackEdges(source, targeting: ids),
					taps: _weakenStreamBackEdges(taps, targeting: ids)
				)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids)
					|| _streamContainsDirectClassAnchor(taps, targeting: ids) {
					return Ar<AnyStream<Element>, AnyStream<Element>>(
						source: _weakenChildErased(source, targeting: ids),
						taps: _weakenChildErased(taps, targeting: ids)
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

// MARK: - Public `filter(_:fir:...)` Overloads & `FIR` PipeStage

public func filter<S: Stream, Sig: Signal, K: Filter.Kernel>(
	_ source: S,
	fir kernel: Sig,
	count: Int,
	filterChannels: Int? = nil,
	domain: Filter.FIR.Domain? = nil
) -> Filter.FIR.Kr<S, Sig, K> where Sig.Element == (Int, K), K.Scalar: BinaryFloatingPoint {
	Filter.FIR.Kr(
		source: source,
		kernels: kernel,
		filterChannels: filterChannels ?? source.count,
		tapCount: count,
		domain: domain ?? .init(auto: count)
	) { $0 }
}

public func filter<S: Stream, Sig: Signal, K: Filter.Kernel>(
	_ source: S,
	fir kernel: Sig,
	count: Int,
	domain: Filter.FIR.Domain? = nil
) -> Filter.FIR.Kr<S, Sig, K> where Sig.Element == K, K.Scalar: BinaryFloatingPoint {
	Filter.FIR.Kr(
		source: source,
		kernels: kernel,
		filterChannels: 1,
		tapCount: count,
		domain: domain ?? .init(auto: count)
	) { (0, $0) }
}

public func filter<S: Stream, K: Filter.Kernel>(
	_ source: S,
	fir kernel: K,
	domain: Filter.FIR.Domain? = nil
) -> Filter.FIR.Kr<S, JustSignal<K>, K> where K.Scalar: BinaryFloatingPoint {
	Filter.FIR.Kr(
		source: source,
		kernels: JustSignal(kernel),
		filterChannels: 1,
		tapCount: max(1, kernel.count),
		domain: domain ?? .init(auto: kernel.count)
	) { (0, $0) }
}

@_disfavoredOverload
public func filter<S: Stream, C: Collection>(
	_ source: S,
	fir kernels: C,
	count: Int? = nil,
	domain: Filter.FIR.Domain? = nil
) -> Filter.FIR.Kr<S, SequenceSignal<Array<(Int, C.Element)>>, C.Element>
where C.Element: Filter.Kernel, C.Element.Scalar: BinaryFloatingPoint, C: Sendable {
	let n = count ?? kernels.map(\.count).max() ?? 1
	return Filter.FIR.Kr(
		source: source,
		kernels: kernels.indexedSignal(),
		filterChannels: kernels.count,
		tapCount: max(1, n),
		domain: domain ?? .init(auto: n)
	) { $0 }
}

@_disfavoredOverload
public func filter<S: Stream, K: Filter.Kernel>(
	_ source: S,
	fir kernels: K...,
	domain: Filter.FIR.Domain? = nil
) -> Filter.FIR.Kr<S, SequenceSignal<Array<(Int, K)>>, K> where K.Scalar: BinaryFloatingPoint {
	filter(source, fir: kernels, domain: domain)
}

public func filter<S: Stream, Taps: Stream>(_ source: S, fir kernel: Taps) -> Filter.FIR.Ar<S, Taps>
where S.Element == Taps.Element {
	Filter.FIR.Ar(source: source, taps: kernel)
}

/// `@PipeBuilder` FIR filter stage compiling to the exact same `Filter.FIR.Kr` AST struct.
public struct FIRStage<K: Filter.Kernel>: Sendable where K.Scalar: BinaryFloatingPoint {
	public let kernel: K
	@inlinable public init(_ kernel: K) { self.kernel = kernel }
	@inlinable @inline(__always)
	public func apply<Input: Stream>(to input: Input) -> Filter.FIR.Kr<Input, JustSignal<K>, K> {
		filter(input, fir: kernel)
	}
}

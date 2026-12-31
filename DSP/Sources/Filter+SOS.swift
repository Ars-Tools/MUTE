//
//  Filter+SOS.swift
//  MUTE.DSP — Strict-Broadcast Lock-Free Second-Order Sections (`Filter.SOS.Kr` & `Filter.SOS.Ar`) via `KSP` C11 Division-Last Kernels
//

import Auxiliary
import CoreMedia
import Darwin
import Foundation
import KSP
import Signal
import simd

extension Filter {
	public enum SOS {
		/// Control-rate cascaded biquad filter (`SOS.Kr`) supporting `Float32` & `Float64` via `KSP` C11 DF-I kernels
		/// (`biquad_filter_convolve_static`, **strict division-last `/ a0`**, zero `1 / a0` pre-division!),
		/// lock-free `TripleBufferMailbox` section updates, and strict `1/N` channel broadcasting
		/// (`1×1 -> 1`, `N×1 -> N`, `1×N -> N`, `N×N -> N`, `2×3 -> throws`).
		public struct Kr<Source: Stream, Sig: Signal, Bq: Filter.BiquadSeries>: Stream, _GraphRewrite
		where Bq.Scalar: BinaryFloatingPoint {
			public typealias Element = Source.Element
			public let source: Source
			public let design: Sig
			public let filterChannels: Int
			public let stages: Int
			public let extract: @Sendable (Sig.Element) -> (Int, Bq)

			public init(
				source: Source,
				design: Sig,
				filterChannels: Int,
				stages: Int,
				extract: @escaping @Sendable (Sig.Element) -> (Int, Bq)
			) {
				self.source = source
				self.design = design
				self.filterChannels = filterChannels
				self.stages = stages
				self.extract = extract
			}

			@inlinable
			public var count: Int { previewBroadcastCount(source.count, filterChannels) }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard stages > 0 else {
					throw DSPError.invalidConfiguration("SOS stage count must be >= 1")
				}
				let xk = try source(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let fc = filterChannels
				let outCh = try strictBroadcast(lhs: xc, rhs: fc)

				let numStages = stages
				let ts = sampleIntervalCMTime(sampleRate: sampleRate)
				let ext = extract
				let monoScratchBytes = (xc == 1 && outCh > 1) ? align64(capacity * MemoryLayout<Element>.stride) : 0

				let flatSig = design.flatMap { raw -> MapSignal<Bq.BiquadSeriesCoefficients, (Int, (Range<Int>, Bq.BiquadSeriesCollection))> in
					let (idx, bq) = ext(raw)
					return bq.coefficients(for: ts).map { (idx, $0) }
				}

				switch MemoryLayout<Element>.size {
				case 8:
					let stridePerFltCh = 2 * numStages
					let mailbox = TripleBufferMailbox<SIMD3<Float64>>(
						repeating: SIMD3<Float64>(1, 0, 0),
						count: fc * stridePerFltCh
					)
					let bag = SubscriptionBag()
					bag.insert(flatSig.subscribe { [mailbox] chIdx, update in
						guard chIdx >= 0 && chIdx < fc else { return }
						let (range, collection) = update
						mailbox.write { staging in
							let bBase = chIdx * stridePerFltCh
							let aBase = bBase + numStages
							var stageIdx = range.lowerBound
							for sec in collection {
								if stageIdx >= 0 && stageIdx < numStages && stageIdx < range.upperBound {
									staging[bBase + stageIdx] = SIMD3<Float64>(
										Float64(sec.b.x), Float64(sec.b.y), Float64(sec.b.z)
									)
									staging[aBase + stageIdx] = SIMD3<Float64>(
										Float64(sec.a.x), Float64(sec.a.y), Float64(sec.a.z)
									)
								}
								stageIdx += 1
							}
						}
					})

					let stateMem = Autorelease.Memory(repeating: SIMD4<Float64>.zero, count: outCh * numStages)
					let stateBytes = outCh * numStages * MemoryLayout<SIMD4<Float64>>.stride

					return DSP.Kernel(
						count: outCh,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: monoScratchBytes + xk.workspaceByteCount
					) { [stateMem] ctx, out in
						let statePtr = stateMem.assumingMemoryBound(to: SIMD4<Float64>.self)
						if ctx.flags.contains(.reset) {
							Darwin.memset(statePtr, 0, stateBytes)
						}
						let n = ctx.frameCount
						guard n > 0 else { return }
						let subCtx = ctx.advancingWorkspace(by: monoScratchBytes)
						let monoSrc: UnsafePointer<Float64>?
						if xc == 1 && outCh > 1, let ws = ctx.workspace {
							let monoBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: n, stride: n)
							xk.render(subCtx, monoBuf)
							monoSrc = UnsafeRawPointer(monoBuf.channelPointer(0)).assumingMemoryBound(to: Float64.self)
						} else {
							xk.render(subCtx, out)
							monoSrc = nil
						}

						withExtendedLifetime(bag) {
							let secBase = mailbox.readPointer()
							for ch in 0..<outCh {
								let fltCh = (fc == 1) ? 0 : ch
								let bPtr = secBase.advanced(by: fltCh * stridePerFltCh)
								let aPtr = bPtr.advanced(by: numStages)
								let zBase = statePtr.advanced(by: ch * numStages)
								let dst = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float64.self)
								let src = monoSrc ?? UnsafePointer(dst)
								KSP.biquad_filter_convolve_static(bPtr, aPtr, src, dst, zBase, numStages, n)
							}
						}
					}

				case 4:
					let stridePerFltCh = 2 * numStages
					let mailbox = TripleBufferMailbox<SIMD3<Float32>>(
						repeating: SIMD3<Float32>(1, 0, 0),
						count: fc * stridePerFltCh
					)
					let bag = SubscriptionBag()
					bag.insert(flatSig.subscribe { [mailbox] chIdx, update in
						guard chIdx >= 0 && chIdx < fc else { return }
						let (range, collection) = update
						mailbox.write { staging in
							let bBase = chIdx * stridePerFltCh
							let aBase = bBase + numStages
							var stageIdx = range.lowerBound
							for sec in collection {
								if stageIdx >= 0 && stageIdx < numStages && stageIdx < range.upperBound {
									staging[bBase + stageIdx] = SIMD3<Float32>(
										Float32(sec.b.x), Float32(sec.b.y), Float32(sec.b.z)
									)
									staging[aBase + stageIdx] = SIMD3<Float32>(
										Float32(sec.a.x), Float32(sec.a.y), Float32(sec.a.z)
									)
								}
								stageIdx += 1
							}
						}
					})

					let stateMem = Autorelease.Memory(repeating: SIMD4<Float32>.zero, count: outCh * numStages)
					let stateBytes = outCh * numStages * MemoryLayout<SIMD4<Float32>>.stride

					return DSP.Kernel(
						count: outCh,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: monoScratchBytes + xk.workspaceByteCount
					) { [stateMem] ctx, out in
						let statePtr = stateMem.assumingMemoryBound(to: SIMD4<Float32>.self)
						if ctx.flags.contains(.reset) {
							Darwin.memset(statePtr, 0, stateBytes)
						}
						let n = ctx.frameCount
						guard n > 0 else { return }
						let subCtx = ctx.advancingWorkspace(by: monoScratchBytes)
						let monoSrc: UnsafePointer<Float32>?
						if xc == 1 && outCh > 1, let ws = ctx.workspace {
							let monoBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: n, stride: n)
							xk.render(subCtx, monoBuf)
							monoSrc = UnsafeRawPointer(monoBuf.channelPointer(0)).assumingMemoryBound(to: Float32.self)
						} else {
							xk.render(subCtx, out)
							monoSrc = nil
						}

						withExtendedLifetime(bag) {
							let secBase = mailbox.readPointer()
							for ch in 0..<outCh {
								let fltCh = (fc == 1) ? 0 : ch
								let bPtr = secBase.advanced(by: fltCh * stridePerFltCh)
								let aPtr = bPtr.advanced(by: numStages)
								let zBase = statePtr.advanced(by: ch * numStages)
								let dst = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float32.self)
								let src = monoSrc ?? UnsafePointer(dst)
								KSP.biquad_filter_convolve_static(bPtr, aPtr, src, dst, zBase, numStages, n)
							}
						}
					}

				default:
					preconditionFailure("Unsupported DSPScalar")
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					source: _weakenStreamBackEdges(source, targeting: ids),
					design: design,
					filterChannels: filterChannels,
					stages: stages,
					extract: extract
				)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Kr<AnyStream<Element>, Sig, Bq>(
						source: _weakenChildErased(source, targeting: ids),
						design: design,
						filterChannels: filterChannels,
						stages: stages,
						extract: extract
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}

		/// Audio-rate time-varying cascaded biquads (`SOS.Ar`) via `KSP`'s 5-stage wavefront DF-I `biquad_filterbank`,
		/// where each stream in `design` has `6 * K` channels laid out as `[b0, b1, b2, a0, a1, a2]` per section.
		public struct Ar<Source: Stream>: Stream, _GraphRewrite {
			public typealias Element = Source.Element
			public let source: Source
			public let design: [AnyStream<Element>]

			public init<C: Sequence>(source: Source, design: C) where C.Element: Stream, C.Element.Element == Element {
				self.source = source
				self.design = design.map { AnyStream($0) }
			}

			@inlinable
			public var count: Int { source.count }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let xk = try source(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let dKernels = try design.map { dk -> (DSP.Kernel<Element>, Int) in
					let k = try dk(sampleRate: sampleRate, capacity: capacity)
					guard k.count > 0 && k.count % 6 == 0 else {
						throw DSPError.invalidConfiguration("SOS.Ar design stream channel count (\(k.count)) must be a positive multiple of 6")
					}
					return (k, k.count / 6)
				}
				let maxDesignCh = dKernels.map { $0.0.count }.max() ?? 6
				let maxChildWS = max(xk.workspaceByteCount, dKernels.map { $0.0.workspaceByteCount }.max() ?? 0)
				let dScratchBytes = align64(maxDesignCh * capacity * MemoryLayout<Element>.stride)

				switch MemoryLayout<Element>.size {
				case 8:
					let batches = dKernels.map { dk, stagesInBatch in
						let perChannelBanks = (0..<xc).map { _ in
							Autorelease.Object(object: KSP.biquad_filter_create(stagesInBatch, 1)) {
								KSP.biquad_filter_destroy($0)
							}
						}
						return (dk, perChannelBanks)
					}
					return DSP.Kernel(
						count: xc,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: dScratchBytes + maxChildWS
					) { ctx, out in
						guard let ws = ctx.workspace else { return }
						if ctx.flags.contains(.reset) {
							for (_, banks) in batches {
								for bank in banks { KSP.biquad_filter_reset(bank.reference) }
							}
						}
						let n = ctx.frameCount
						guard n > 0 else { return }
						let subCtx = ctx.advancingWorkspace(by: dScratchBytes)
						xk.render(subCtx, out)

						let secStride = 6 * n
						for (dk, banks) in batches {
							let dBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: dk.count, frameCount: n, stride: n)
							dk.render(subCtx, dBuf)
							let theta = ws.assumingMemoryBound(to: Float64.self)
							let b0 = UnsafePointer(theta.advanced(by: 0 * n))
							let b1 = UnsafePointer(theta.advanced(by: 1 * n))
							let b2 = UnsafePointer(theta.advanced(by: 2 * n))
							let a0 = UnsafePointer(theta.advanced(by: 3 * n))
							let a1 = UnsafePointer(theta.advanced(by: 4 * n))
							let a2 = UnsafePointer(theta.advanced(by: 5 * n))
							for ch in 0..<xc {
								let p = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float64.self)
								KSP.biquad_filter_active(
									banks[ch].reference,
									b0, secStride,
									b1, secStride,
									b2, secStride,
									a0, secStride,
									a1, secStride,
									a2, secStride,
									UnsafePointer(p), n,
									p, n,
									n
								)
							}
						}
					}

				case 4:
					let batches = dKernels.map { dk, stagesInBatch in
						let perChannelBanks = (0..<xc).map { _ in
							Autorelease.Object(object: KSP.biquad_filter_create_f32(stagesInBatch, 1)) {
								KSP.biquad_filter_destroy($0)
							}
						}
						return (dk, perChannelBanks)
					}
					return DSP.Kernel(
						count: xc,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: dScratchBytes + maxChildWS
					) { ctx, out in
						guard let ws = ctx.workspace else { return }
						if ctx.flags.contains(.reset) {
							for (_, banks) in batches {
								for bank in banks { KSP.biquad_filter_reset(bank.reference) }
							}
						}
						let n = ctx.frameCount
						guard n > 0 else { return }
						let subCtx = ctx.advancingWorkspace(by: dScratchBytes)
						xk.render(subCtx, out)

						let secStride = 6 * n
						for (dk, banks) in batches {
							let dBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: dk.count, frameCount: n, stride: n)
							dk.render(subCtx, dBuf)
							let theta = ws.assumingMemoryBound(to: Float32.self)
							let b0 = UnsafePointer(theta.advanced(by: 0 * n))
							let b1 = UnsafePointer(theta.advanced(by: 1 * n))
							let b2 = UnsafePointer(theta.advanced(by: 2 * n))
							let a0 = UnsafePointer(theta.advanced(by: 3 * n))
							let a1 = UnsafePointer(theta.advanced(by: 4 * n))
							let a2 = UnsafePointer(theta.advanced(by: 5 * n))
							for ch in 0..<xc {
								let p = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float32.self)
								KSP.biquad_filter_active(
									banks[ch].reference,
									b0, secStride,
									b1, secStride,
									b2, secStride,
									a0, secStride,
									a1, secStride,
									a2, secStride,
									UnsafePointer(p), n,
									p, n,
									n
								)
							}
						}
					}

				default:
					preconditionFailure("Unsupported DSPScalar")
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
				for d in design { d._collectAnchors(into: &anchors) }
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					source: _weakenStreamBackEdges(source, targeting: ids),
					design: design.map { $0._weakeningBackEdges(targeting: ids) }
				)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Ar<AnyStream<Element>>(
						source: _weakenChildErased(source, targeting: ids),
						design: design.map { $0._weakeningBackEdges(targeting: ids) }
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

// MARK: - Public `filter(_:sos:...)` Overloads & `SOSStage`

public func filter<S: Stream, Sig: Signal, Bq: Filter.BiquadSeries>(
	_ source: S,
	sos biquad: Sig,
	count stages: Int,
	filterChannels: Int? = nil
) -> Filter.SOS.Kr<S, Sig, Bq> where Sig.Element == (Int, Bq), Bq.Scalar: BinaryFloatingPoint {
	Filter.SOS.Kr(
		source: source,
		design: biquad,
		filterChannels: filterChannels ?? source.count,
		stages: stages
	) { $0 }
}

public func filter<S: Stream, Sig: Signal, Bq: Filter.BiquadSeries>(
	_ source: S,
	sos biquad: Sig,
	count stages: Int
) -> Filter.SOS.Kr<S, Sig, Bq> where Sig.Element == Bq, Bq.Scalar: BinaryFloatingPoint {
	Filter.SOS.Kr(source: source, design: biquad, filterChannels: 1, stages: stages) { (0, $0) }
}

public func filter<S: Stream, Bq: Filter.BiquadSeries>(
	_ source: S,
	sos biquad: Bq
) -> Filter.SOS.Kr<S, JustSignal<Bq>, Bq> where Bq.Scalar: BinaryFloatingPoint {
	Filter.SOS.Kr(source: source, design: JustSignal(biquad), filterChannels: 1, stages: max(1, biquad.count)) { (0, $0) }
}

@_disfavoredOverload
public func filter<S: Stream, C: Collection>(
	_ source: S,
	sos biquads: C,
	count stages: Int? = nil
) -> Filter.SOS.Kr<S, SequenceSignal<Array<(Int, C.Element)>>, C.Element>
where C.Element: Filter.BiquadSeries, C.Element.Scalar: BinaryFloatingPoint, C: Sendable {
	let stg = stages ?? biquads.map(\.count).max() ?? 1
	return Filter.SOS.Kr(
		source: source,
		design: biquads.indexedSignal(),
		filterChannels: biquads.count,
		stages: max(1, stg)
	) { $0 }
}

@_disfavoredOverload
public func filter<S: Stream, Bq: Filter.BiquadSeries>(
	_ source: S,
	sos biquads: Bq...
) -> Filter.SOS.Kr<S, SequenceSignal<Array<(Int, Bq)>>, Bq> where Bq.Scalar: BinaryFloatingPoint {
	filter(source, sos: biquads)
}

public func filter<S: Stream, C: Sequence>(
	_ source: S,
	sos design: C
) -> Filter.SOS.Ar<S> where C.Element: Stream, C.Element.Element == S.Element {
	Filter.SOS.Ar(source: source, design: design)
}

@_disfavoredOverload
public func filter<S: Stream, D: Stream>(
	_ source: S,
	sos design: D...
) -> Filter.SOS.Ar<S> where S.Element == D.Element {
	Filter.SOS.Ar(source: source, design: design)
}

public struct SOSStage<Input: Stream, Bq: Filter.BiquadSeries>: PipeStage where Bq.Scalar: BinaryFloatingPoint {
	public typealias Output = Filter.SOS.Kr<Input, JustSignal<Bq>, Bq>
	public let biquad: Bq
	public init(_ biquad: Bq) { self.biquad = biquad }
	@inlinable public func apply(to input: Input) -> Output { filter(input, sos: biquad) }
}

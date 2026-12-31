//
//  Filter+SOS.swift
//  MUTE.DSP — Strict-Broadcast Lock-Free Second-Order Sections (Cascaded Biquads) (`Filter.SOS.Kr` & `Filter.SOS.Ar`) + `SOSStage`
//

import CoreMedia
import Foundation
import Signal
import simd

extension Filter {
	public enum SOS {
		/// Normalized biquad section POD `(b0, b1, b2, a1, a2)` (with `a0 == 1`).
		@usableFromInline
		struct NormalizedSection: BitwiseCopyable, Sendable {
			var b0: Float64
			var b1: Float64
			var b2: Float64
			var a1: Float64
			var a2: Float64

			@usableFromInline
			static let identity = NormalizedSection(b0: 1, b1: 0, b2: 0, a1: 0, a2: 0)
		}

		@usableFromInline
		final class BiquadStateBank: @unchecked Sendable {
			@usableFromInline let states: UnsafeMutablePointer<SIMD2<Float64>>
			@usableFromInline let totalSections: Int

			@usableFromInline
			init(channels: Int, stages: Int) {
				let total = max(1, channels * max(1, stages))
				let ptr = UnsafeMutablePointer<SIMD2<Float64>>.allocate(capacity: total)
				ptr.initialize(repeating: .zero, count: total)
				self.states = ptr
				self.totalSections = total
			}

			deinit {
				states.deallocate()
			}

			@inlinable
			func reset() {
				for i in 0..<totalSections { states[i] = .zero }
			}
		}

		/// Control-rate cascaded biquad filter (`SOS.Kr`) supporting `Float32` & `Float64`,
		/// lock-free `TripleBufferMailbox` section updates, and strict `1/N` channel broadcasting
		/// (`1×1 -> 1`, `N×1 -> N`, `1×N -> N`, `N×N -> N`, `2×3 -> throws`).
		public struct Kr<Source: Stream, Sig: Signal, Bq: Filter.BiquadSeries>: Stream, _GraphRewrite
		where Bq.Scalar == Float64 {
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
				let mailbox = TripleBufferMailbox<NormalizedSection>(count: fc * numStages, repeating: .identity)
				let bag = SubscriptionBag()
				let ts = sampleIntervalCMTime(sampleRate: sampleRate)
				let ext = extract

				let flatSig = design.flatMap { raw -> MapSignal<Bq.BiquadSeriesCoefficients, (Int, (Range<Int>, Bq.BiquadSeriesCollection))> in
					let (idx, bq) = ext(raw)
					return bq.coefficients(for: ts).map { (idx, $0) }
				}
				bag.insert(flatSig.subscribe { [mailbox] chIdx, update in
					guard chIdx >= 0 && chIdx < fc else { return }
					let (range, collection) = update
					mailbox.writeBatch { staging in
						let base = chIdx * numStages
						var stageIdx = range.lowerBound
						for sec in collection {
							guard stageIdx >= 0 && stageIdx < numStages && stageIdx < range.upperBound else {
								stageIdx += 1
								continue
							}
							let a0 = sec.a.x
							let invA0 = (Swift.abs(a0) > 1e-30) ? (1.0 / a0) : 1.0
							staging[base + stageIdx] = NormalizedSection(
								b0: sec.b.x * invA0,
								b1: sec.b.y * invA0,
								b2: sec.b.z * invA0,
								a1: sec.a.y * invA0,
								a2: sec.a.z * invA0
							)
							stageIdx += 1
						}
					}
				})

				// `outCh` independent per-channel cascaded DF-II Transposed delay histories:
				let state = BiquadStateBank(channels: outCh, stages: numStages)
				let monoScratchBytes = (xc == 1 && outCh > 1) ? align64(capacity * MemoryLayout<Element>.stride) : 0

				return DSP.Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: monoScratchBytes + xk.workspaceByteCount
				) { ctx, out in
					if ctx.flags.contains(.reset) {
						state.reset()
					}
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: monoScratchBytes)
					let monoSrc: UnsafePointer<Element>?
					if xc == 1 && outCh > 1, let ws = ctx.workspace {
						let monoBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: n, stride: n)
						xk.render(subCtx, monoBuf)
						monoSrc = UnsafePointer(monoBuf.channelPointer(0))
					} else {
						xk.render(subCtx, out)
						monoSrc = nil
					}

					withExtendedLifetime(bag) {
						let secBase = mailbox.readPointer()
						for ch in 0..<outCh {
							let fltCh = (fc == 1) ? 0 : ch
							let secs = secBase.advanced(by: fltCh * numStages)
							let zBase = state.states.advanced(by: ch * numStages)
							let dst = out.channelPointer(ch)
							let src = monoSrc ?? UnsafePointer(dst)

							for i in 0..<n {
								var sample = src[i].float64Value
								for s in 0..<numStages {
									let c = secs[s]
									var z = zBase[s]
									let y = fma(c.b0, sample, z.x)
									z.x = fma(c.b1, sample, -c.a1 * y + z.y)
									z.y = fma(c.b2, sample, -c.a2 * y)
									zBase[s] = z
									sample = y
								}
								dst[i] = Element(sample)
							}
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
					design: design,
					filterChannels: filterChannels,
					stages: stages,
					extract: extract
				)
			}
		}

		/// Audio-rate time-varying cascaded biquads (`SOS.Ar`), where each stream in `design` has `6 * K` channels
		/// laid out as `[b0, b1, b2, a0, a1, a2]` per section.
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
				let totalStages = max(1, dKernels.reduce(0) { $0 + $1.1 })
				let maxDesignCh = dKernels.map { $0.0.count }.max() ?? 6
				let maxChildWS = max(xk.workspaceByteCount, dKernels.map { $0.0.workspaceByteCount }.max() ?? 0)
				let dScratchBytes = align64(maxDesignCh * capacity * MemoryLayout<Element>.stride)
				let state = BiquadStateBank(channels: xc, stages: totalStages)

				return DSP.Kernel(
					count: xc,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: dScratchBytes + maxChildWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) {
						state.reset()
					}
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: dScratchBytes)
					xk.render(subCtx, out)

					var stageOffset = 0
					for (dk, stagesInBatch) in dKernels {
						let dBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: dk.count, frameCount: n, stride: n)
						dk.render(subCtx, dBuf)
						for ch in 0..<xc {
							let p = out.channelPointer(ch)
							let zBase = state.states.advanced(by: ch * totalStages + stageOffset)
							for i in 0..<n {
								var x = p[i].float64Value
								for s in 0..<stagesInBatch {
									let baseCh = s * 6
									let a0 = dBuf.channelPointer(baseCh + 3)[i].float64Value
									let invA0 = (Swift.abs(a0) > 1e-30) ? (1.0 / a0) : 1.0
									let b0 = dBuf.channelPointer(baseCh + 0)[i].float64Value * invA0
									let b1 = dBuf.channelPointer(baseCh + 1)[i].float64Value * invA0
									let b2 = dBuf.channelPointer(baseCh + 2)[i].float64Value * invA0
									let a1 = dBuf.channelPointer(baseCh + 4)[i].float64Value * invA0
									let a2 = dBuf.channelPointer(baseCh + 5)[i].float64Value * invA0
									var z = zBase[s]
									let y = fma(b0, x, z.x)
									z.x = fma(b1, x, -a1 * y + z.y)
									z.y = fma(b2, x, -a2 * y)
									zBase[s] = z
									x = y
								}
								p[i] = Element(x)
							}
						}
						stageOffset += stagesInBatch
					}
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
		}
	}
}

// MARK: - Public `filter(_:sos:...)` Overloads & `SOSStage`

public func filter<S: Stream, Sig: Signal, Bq: Filter.BiquadSeries>(
	_ source: S,
	sos biquad: Sig,
	count stages: Int,
	filterChannels: Int? = nil
) -> Filter.SOS.Kr<S, Sig, Bq> where Sig.Element == (Int, Bq), Bq.Scalar == Float64 {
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
) -> Filter.SOS.Kr<S, Sig, Bq> where Sig.Element == Bq, Bq.Scalar == Float64 {
	Filter.SOS.Kr(source: source, design: biquad, filterChannels: 1, stages: stages) { (0, $0) }
}

public func filter<S: Stream, Bq: Filter.BiquadSeries>(
	_ source: S,
	sos biquad: Bq
) -> Filter.SOS.Kr<S, JustSignal<Bq>, Bq> where Bq.Scalar == Float64 {
	Filter.SOS.Kr(source: source, design: JustSignal(biquad), filterChannels: 1, stages: max(1, biquad.count)) { (0, $0) }
}

@_disfavoredOverload
public func filter<S: Stream, C: Collection>(
	_ source: S,
	sos biquads: C,
	count stages: Int? = nil
) -> Filter.SOS.Kr<S, SequenceSignal<Array<(Int, C.Element)>>, C.Element>
where C.Element: Filter.BiquadSeries, C.Element.Scalar == Float64, C: Sendable {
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
) -> Filter.SOS.Kr<S, SequenceSignal<Array<(Int, Bq)>>, Bq> where Bq.Scalar == Float64 {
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

public struct SOSStage<Input: Stream, Bq: Filter.BiquadSeries>: PipeStage where Bq.Scalar == Float64 {
	public typealias Output = Filter.SOS.Kr<Input, JustSignal<Bq>, Bq>
	public let biquad: Bq
	public init(_ biquad: Bq) { self.biquad = biquad }
	@inlinable public func apply(to input: Input) -> Output { filter(input, sos: biquad) }
}

//
//  Filter+IIR.swift
//  MUTE.DSP — Strict-Broadcast Lock-Free Direct-Form II Transposed IIR Filter (`Filter.IIR.Kr` & `Filter.IIR.Ar`)
//

import CoreMedia
import Foundation
import Signal
import simd

extension Filter {
	public enum IIR {
		@usableFromInline
		final class StateBank: @unchecked Sendable {
			@usableFromInline let memory: Autorelease.Memory
			@usableFromInline let z: UnsafeMutablePointer<Float64>
			@usableFromInline let channels: Int
			@usableFromInline let stateOrder: Int

			@usableFromInline
			init(channels: Int, stateOrder: Int) {
				let total = max(1, channels * max(1, stateOrder))
				let mem = Autorelease.Memory(repeating: 0.0 as Float64, count: total)
				self.memory = mem
				self.z = mem.assumingMemoryBound(to: Float64.self)
				self.channels = channels
				self.stateOrder = stateOrder
			}

			@inlinable
			func reset() {
				Float64.Zero(x: z, inc: 1, length: max(1, channels * max(1, stateOrder)))
			}
		}

		/// Control-rate IIR filter (`Kr`) supporting `Float32` & `Float64`, lock-free `TripleBufferMailbox`
		/// normalized `(b, a)` updates, and strict `1/N` channel broadcasting (`N×1`, `1×N`, `N×N`, `2×3 -> throws`).
		public struct Kr<Source: Stream, Sig: Signal, Sys: Filter.TransferFunction>: Stream, _GraphRewrite
		where Sys.Scalar: BinaryFloatingPoint {
			public typealias Element = Source.Element
			public let source: Source
			public let systems: Sig
			public let filterChannels: Int
			public let bCount: Int
			public let aCount: Int
			public let extract: @Sendable (Sig.Element) -> (Int, Sys)

			public init(
				source: Source,
				systems: Sig,
				filterChannels: Int,
				bCount: Int,
				aCount: Int,
				extract: @escaping @Sendable (Sig.Element) -> (Int, Sys)
			) {
				self.source = source
				self.systems = systems
				self.filterChannels = filterChannels
				self.bCount = bCount
				self.aCount = aCount
				self.extract = extract
			}

			@inlinable
			public var count: Int { previewBroadcastCount(source.count, filterChannels) }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard bCount > 0 && aCount > 0 else {
					throw DSPError.invalidConfiguration("IIR b/a counts must be >= 1")
				}
				let xk = try source(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let fc = filterChannels
				let outCh = try strictBroadcast(lhs: xc, rhs: fc)

				let order = max(bCount, aCount)
				let stateOrder = max(0, order - 1)
				// Per filter channel: `order` normalized `b` coeffs + `order` normalized `a` coeffs (`a[0] = 1`):
				let stridePerCh = 2 * order
				let mailbox = TripleBufferMailbox<Float64>(count: fc * stridePerCh, repeating: 0.0)
				mailbox.writeBatch { staging in
					for c in 0..<fc {
						staging[c * stridePerCh + 0] = 1.0         // b0 = 1
						staging[c * stridePerCh + order + 0] = 1.0 // a0 = 1
					}
				}

				let bag = SubscriptionBag()
				let ts = sampleIntervalCMTime(sampleRate: sampleRate)
				let ext = extract
				let flatSig = systems.flatMap { raw -> MapSignal<Sys.TransferFunctionCoefficients, (Int, (b: Sys.B, a: Sys.A))> in
					let (idx, sys) = ext(raw)
					return sys.coefficients(for: ts).map { (idx, $0) }
				}
				bag.insert(flatSig.subscribe { [mailbox] chIdx, ba in
					guard chIdx >= 0 && chIdx < fc else { return }
					let a0Raw = ba.a.isEmpty ? 1.0 : Float64(ba.a[0])
					let invA0 = (Swift.abs(a0Raw) > 1e-30) ? (1.0 / a0Raw) : 1.0
					mailbox.writeBatch { staging in
						let bBase = chIdx * stridePerCh
						let aBase = bBase + order
						for k in 0..<order {
							staging[bBase + k] = (k < ba.b.count) ? (Float64(ba.b[k]) * invA0) : 0.0
							staging[aBase + k] = (k < ba.a.count) ? (Float64(ba.a[k]) * invA0) : 0.0
						}
						staging[aBase] = 1.0
					}
				})

				// `outCh` independent state delay histories!
				let state = StateBank(channels: outCh, stateOrder: stateOrder)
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
						let coeffBase = mailbox.readPointer()
						for ch in 0..<outCh {
							let fltCh = (fc == 1) ? 0 : ch
							let bPtr = coeffBase.advanced(by: fltCh * stridePerCh)
							let aPtr = bPtr.advanced(by: order)
							let dst = out.channelPointer(ch)
							let src = monoSrc ?? UnsafePointer(dst)
							let zCh = state.z.advanced(by: ch * max(1, stateOrder))

							if stateOrder == 0 {
								let b0 = Element(bPtr[0])
								Element.Scale(x: src, inc: 1, y: b0, z: dst, inc: 1, length: n)
							} else {
								let b0 = bPtr[0]
								for i in 0..<n {
									let x = src[i].float64
									let y = b0 * x + zCh[0]
									for k in 0..<(stateOrder - 1) {
										zCh[k] = bPtr[k + 1] * x - aPtr[k + 1] * y + zCh[k + 1]
									}
									zCh[stateOrder - 1] = bPtr[stateOrder] * x - aPtr[stateOrder] * y
									dst[i] = Element(y)
								}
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
					systems: systems,
					filterChannels: filterChannels,
					bCount: bCount,
					aCount: aCount,
					extract: extract
				)
			}
		}

		/// Audio-rate time-varying IIR filter (`Ar`) where `design` has `bCount + aCount` channels `[b_0..b_{M-1}, a_0..a_{N-1}]`.
		public struct Ar<Source: Stream, Design: Stream>: Stream, _GraphRewrite
		where Source.Element == Design.Element {
			public typealias Element = Source.Element
			public let source: Source
			public let design: Design
			public let bCount: Int
			public let aCount: Int

			public init(source: Source, design: Design, bCount: Int, aCount: Int) {
				self.source = source
				self.design = design
				self.bCount = bCount
				self.aCount = aCount
			}

			@inlinable
			public var count: Int { source.count }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard bCount > 0 && aCount > 0 else {
					throw DSPError.invalidConfiguration("IIR b/a counts must be >= 1")
				}
				let xk = try source(sampleRate: sampleRate, capacity: capacity)
				let dk = try design(sampleRate: sampleRate, capacity: capacity)
				guard dk.count == bCount + aCount else {
					throw DSPError.incompatibleChannelBroadcast(lhs: dk.count, rhs: bCount + aCount)
				}
				let xc = xk.count
				let dc = dk.count
				let order = max(bCount, aCount)
				let stateOrder = max(0, order - 1)
				let state = StateBank(channels: xc, stateOrder: stateOrder)
				let dBytes = align64(dc * capacity * MemoryLayout<Element>.stride)
				let childWS = max(xk.workspaceByteCount, dk.workspaceByteCount)
				let bc = bCount
				let ac = aCount

				return DSP.Kernel(
					count: xc,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: dBytes + childWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) {
						state.reset()
					}
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: dBytes)
					xk.render(subCtx, out)
					let dBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: dc, frameCount: n, stride: n)
					dk.render(subCtx, dBuf)

					for ch in 0..<xc {
						let p = out.channelPointer(ch)
						let zCh = state.z.advanced(by: ch * max(1, stateOrder))
						for i in 0..<n {
							let x = p[i].float64
							let a0Raw = dBuf.channelPointer(bc)[i].float64
							let invA0 = (Swift.abs(a0Raw) > 1e-30) ? (1.0 / a0Raw) : 1.0
							let b0 = dBuf.channelPointer(0)[i].float64 * invA0
							if stateOrder == 0 {
								p[i] = Element(b0 * x)
							} else {
								let y = b0 * x + zCh[0]
								for k in 0..<(stateOrder - 1) {
									let bk = (k + 1 < bc) ? (dBuf.channelPointer(k + 1)[i].float64 * invA0) : 0.0
									let ak = (k + 1 < ac) ? (dBuf.channelPointer(bc + k + 1)[i].float64 * invA0) : 0.0
									zCh[k] = bk * x - ak * y + zCh[k + 1]
								}
								let bLast = (stateOrder < bc) ? (dBuf.channelPointer(stateOrder)[i].float64 * invA0) : 0.0
								let aLast = (stateOrder < ac) ? (dBuf.channelPointer(bc + stateOrder)[i].float64 * invA0) : 0.0
								zCh[stateOrder - 1] = bLast * x - aLast * y
								p[i] = Element(y)
							}
						}
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
				_collectStreamAnchors(design, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					source: _weakenStreamBackEdges(source, targeting: ids),
					design: _weakenStreamBackEdges(design, targeting: ids),
					bCount: bCount,
					aCount: aCount
				)
			}
		}
	}
}

// MARK: - Public `filter(_:iir:...)` Overloads & `IIRStage`

public func filter<S: Stream, Sig: Signal, Sys: Filter.TransferFunction>(
	_ source: S,
	iir system: Sig,
	counts: SIMD2<Int>,
	filterChannels: Int? = nil
) -> Filter.IIR.Kr<S, Sig, Sys> where Sig.Element == (Int, Sys), Sys.Scalar: BinaryFloatingPoint {
	Filter.IIR.Kr(
		source: source,
		systems: system,
		filterChannels: filterChannels ?? source.count,
		bCount: counts.x,
		aCount: counts.y
	) { $0 }
}

public func filter<S: Stream, Sig: Signal, Sys: Filter.TransferFunction>(
	_ source: S,
	iir system: Sig,
	counts: SIMD2<Int>
) -> Filter.IIR.Kr<S, Sig, Sys> where Sig.Element == Sys, Sys.Scalar: BinaryFloatingPoint {
	Filter.IIR.Kr(source: source, systems: system, filterChannels: 1, bCount: counts.x, aCount: counts.y) { (0, $0) }
}

public func filter<S: Stream, Sys: Filter.TransferFunction>(
	_ source: S,
	iir system: Sys
) -> Filter.IIR.Kr<S, JustSignal<Sys>, Sys> where Sys.Scalar: BinaryFloatingPoint {
	Filter.IIR.Kr(
		source: source,
		systems: JustSignal(system),
		filterChannels: 1,
		bCount: system.counts.x,
		aCount: system.counts.y
	) { (0, $0) }
}

@_disfavoredOverload
public func filter<S: Stream, C: Collection>(
	_ source: S,
	iir systems: C,
	counts: SIMD2<Int>? = nil
) -> Filter.IIR.Kr<S, SequenceSignal<Array<(Int, C.Element)>>, C.Element>
where C.Element: Filter.TransferFunction, C.Element.Scalar: BinaryFloatingPoint, C: Sendable {
	let n = counts ?? systems.reduce(SIMD2<Int>(1, 1)) { simd_max($0, $1.counts) }
	return Filter.IIR.Kr(
		source: source,
		systems: systems.indexedSignal(),
		filterChannels: systems.count,
		bCount: n.x,
		aCount: n.y
	) { $0 }
}

@_disfavoredOverload
public func filter<S: Stream, Sys: Filter.TransferFunction>(
	_ source: S,
	iir systems: Sys...
) -> Filter.IIR.Kr<S, SequenceSignal<Array<(Int, Sys)>>, Sys> where Sys.Scalar: BinaryFloatingPoint {
	filter(source, iir: systems)
}

public func filter<S: Stream, D: Stream>(
	_ source: S,
	iir design: D,
	counts: SIMD2<Int>
) -> Filter.IIR.Ar<S, D> where S.Element == D.Element {
	Filter.IIR.Ar(source: source, design: design, bCount: counts.x, aCount: counts.y)
}

public func filter<S: Stream, B: Stream, A: Stream>(
	_ source: S,
	iir design: (b: B, a: A)
) -> Filter.IIR.Ar<S, RouteStack.PairNe<B, A>> where S.Element == B.Element, B.Element == A.Element {
	Filter.IIR.Ar(source: source, design: stack(design.b, design.a), bCount: design.b.count, aCount: design.a.count)
}

public struct IIRStage<Input: Stream, Sys: Filter.TransferFunction>: PipeStage where Sys.Scalar: BinaryFloatingPoint {
	public typealias Output = Filter.IIR.Kr<Input, JustSignal<Sys>, Sys>
	public let system: Sys
	public init(_ system: Sys) { self.system = system }
	@inlinable public func apply(to input: Input) -> Output { filter(input, iir: system) }
}

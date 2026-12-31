//
//  Filter+IIR.swift
//  MUTE.DSP — Strict-Broadcast Lock-Free Transversal IIR Filter (`Filter.IIR.Kr` & `Filter.IIR.Ar`) via `KSP` C11 Division-Last Kernels
//

import Auxiliary
import CoreMedia
import Foundation
import KSP
import Signal
import simd

extension Filter {
	public enum IIR {
		/// Control-rate IIR filter (`Kr`) supporting `Float32` & `Float64` via `KSP` `transversal_filter_*`
		/// (**strict division-last `/ a0`**, zero `1 / a0` pre-division!), lock-free `TripleBufferMailbox`
		/// raw `(b, a)` updates, and strict `1/N` channel broadcasting (`N×1`, `1×N`, `N×N`, `2×3 -> throws`).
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

				let bc = bCount
				let ac = aCount
				let stridePerCh = bc + ac
				let ts = sampleIntervalCMTime(sampleRate: sampleRate)
				let ext = extract
				let monoScratchBytes = (xc == 1 && outCh > 1) ? align64(capacity * MemoryLayout<Element>.stride) : 0

				let flatSig = systems.flatMap { raw -> MapSignal<Sys.TransferFunctionCoefficients, (Int, (b: Sys.B, a: Sys.A))> in
					let (idx, sys) = ext(raw)
					return sys.coefficients(for: ts).map { (idx, $0) }
				}

				switch MemoryLayout<Element>.size {
				case 8:
					let mailbox = TripleBufferMailbox<Float64>(repeating: 0.0, count: fc * stridePerCh)
					mailbox.write { staging in
						for c in 0..<fc {
							staging[c * stridePerCh + 0] = 1.0
							staging[c * stridePerCh + bc + 0] = 1.0
						}
					}
					let bag = SubscriptionBag()
					bag.insert(flatSig.subscribe { [mailbox] chIdx, ba in
						guard chIdx >= 0 && chIdx < fc else { return }
						mailbox.write { staging in
							let bBase = chIdx * stridePerCh
							let aBase = bBase + bc
							for k in 0..<bc {
								staging[bBase + k] = (k < ba.b.count) ? Float64(ba.b[k]) : 0.0
							}
							for k in 0..<ac {
								staging[aBase + k] = (k < ba.a.count) ? Float64(ba.a[k]) : 0.0
							}
							if ba.a.isEmpty { staging[aBase] = 1.0 }
						}
					})

					let filters = (0..<outCh).map { _ in
						Autorelease.Object(object: KSP.transversal_filter_create(bc, ac)) {
							KSP.transversal_filter_destroy($0)
						}
					}

					return DSP.Kernel(
						count: outCh,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: monoScratchBytes + xk.workspaceByteCount
					) { ctx, out in
						if ctx.flags.contains(.reset) {
							for f in filters { KSP.transversal_filter_reset(f.reference) }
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
							let coeffBase = mailbox.readPointer()
							for ch in 0..<outCh {
								let fltCh = (fc == 1) ? 0 : ch
								let bPtr = coeffBase.advanced(by: fltCh * stridePerCh)
								let aPtr = bPtr.advanced(by: bc)
								let dst = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float64.self)
								let src = monoSrc ?? UnsafePointer(dst)
								KSP.transversal_filter_static(filters[ch].reference, bPtr, aPtr, src, dst, n)
							}
						}
					}

				case 4:
					let mailbox = TripleBufferMailbox<Float32>(repeating: 0.0, count: fc * stridePerCh)
					mailbox.write { staging in
						for c in 0..<fc {
							staging[c * stridePerCh + 0] = 1.0
							staging[c * stridePerCh + bc + 0] = 1.0
						}
					}
					let bag = SubscriptionBag()
					bag.insert(flatSig.subscribe { [mailbox] chIdx, ba in
						guard chIdx >= 0 && chIdx < fc else { return }
						mailbox.write { staging in
							let bBase = chIdx * stridePerCh
							let aBase = bBase + bc
							for k in 0..<bc {
								staging[bBase + k] = (k < ba.b.count) ? Float32(ba.b[k]) : 0.0
							}
							for k in 0..<ac {
								staging[aBase + k] = (k < ba.a.count) ? Float32(ba.a[k]) : 0.0
							}
							if ba.a.isEmpty { staging[aBase] = 1.0 }
						}
					})

					let filters = (0..<outCh).map { _ in
						Autorelease.Object(object: KSP.transversal_filter_create_f32(bc, ac)) {
							KSP.transversal_filter_destroy($0)
						}
					}

					return DSP.Kernel(
						count: outCh,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: monoScratchBytes + xk.workspaceByteCount
					) { ctx, out in
						if ctx.flags.contains(.reset) {
							for f in filters { KSP.transversal_filter_reset(f.reference) }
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
							let coeffBase = mailbox.readPointer()
							for ch in 0..<outCh {
								let fltCh = (fc == 1) ? 0 : ch
								let bPtr = coeffBase.advanced(by: fltCh * stridePerCh)
								let aPtr = bPtr.advanced(by: bc)
								let dst = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float32.self)
								let src = monoSrc ?? UnsafePointer(dst)
								KSP.transversal_filter_static(filters[ch].reference, bPtr, aPtr, src, dst, n)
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
					systems: systems,
					filterChannels: filterChannels,
					bCount: bCount,
					aCount: aCount,
					extract: extract
				)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Kr<AnyStream<Element>, Sig, Sys>(
						source: _weakenChildErased(source, targeting: ids),
						systems: systems,
						filterChannels: filterChannels,
						bCount: bCount,
						aCount: aCount,
						extract: extract
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}

		/// Audio-rate time-varying IIR filter (`Ar`) via `KSP` `transversal_filter_active` (**strict division-last `/ a0`**),
		/// where `design` has `bCount + aCount` channels `[b_0..b_{M-1}, a_0..a_{N-1}]`.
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
				let bc = bCount
				let dBytes = align64(dc * capacity * MemoryLayout<Element>.stride)
				let childWS = max(xk.workspaceByteCount, dk.workspaceByteCount)

				switch MemoryLayout<Element>.size {
				case 8:
					let filters = (0..<xc).map { _ in
						Autorelease.Object(object: KSP.transversal_filter_create(bc, aCount)) {
							KSP.transversal_filter_destroy($0)
						}
					}
					return DSP.Kernel(
						count: xc,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: dBytes + childWS
					) { ctx, out in
						guard let ws = ctx.workspace else { return }
						if ctx.flags.contains(.reset) {
							for f in filters { KSP.transversal_filter_reset(f.reference) }
						}
						let n = ctx.frameCount
						guard n > 0 else { return }
						let subCtx = ctx.advancingWorkspace(by: dBytes)
						xk.render(subCtx, out)
						let dBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: dc, frameCount: n, stride: n)
						dk.render(subCtx, dBuf)
						let bPtr = UnsafePointer(ws.assumingMemoryBound(to: Float64.self))
						let aPtr = bPtr.advanced(by: bc * n)
						for ch in 0..<xc {
							let p = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float64.self)
							KSP.transversal_filter_active(filters[ch].reference, bPtr, n, aPtr, n, UnsafePointer(p), p, n)
						}
					}

				case 4:
					let filters = (0..<xc).map { _ in
						Autorelease.Object(object: KSP.transversal_filter_create_f32(bc, aCount)) {
							KSP.transversal_filter_destroy($0)
						}
					}
					return DSP.Kernel(
						count: xc,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: dBytes + childWS
					) { ctx, out in
						guard let ws = ctx.workspace else { return }
						if ctx.flags.contains(.reset) {
							for f in filters { KSP.transversal_filter_reset(f.reference) }
						}
						let n = ctx.frameCount
						guard n > 0 else { return }
						let subCtx = ctx.advancingWorkspace(by: dBytes)
						xk.render(subCtx, out)
						let dBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: dc, frameCount: n, stride: n)
						dk.render(subCtx, dBuf)
						let bPtr = UnsafePointer(ws.assumingMemoryBound(to: Float32.self))
						let aPtr = bPtr.advanced(by: bc * n)
						for ch in 0..<xc {
							let p = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float32.self)
							KSP.transversal_filter_active(filters[ch].reference, bPtr, n, aPtr, n, UnsafePointer(p), p, n)
						}
					}

				default:
					preconditionFailure("Unsupported DSPScalar")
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

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids)
					|| _streamContainsDirectClassAnchor(design, targeting: ids) {
					return Ar<AnyStream<Element>, AnyStream<Element>>(
						source: _weakenChildErased(source, targeting: ids),
						design: _weakenChildErased(design, targeting: ids),
						bCount: bCount,
						aCount: aCount
					)
				}
				return _weakeningBackEdges(targeting: ids)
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

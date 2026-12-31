//
//  Generator+Sin.swift
//  MUTE.DSP — Sinusoidal Oscillator (`Sin.Kr` & `Sin.Ar`) Over `Float32` & `Float64`
//

import Auxiliary
import Foundation
import KSP
import Signal
import simd

public enum SinPhaseOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }

	@inlinable @inline(__always)
	public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		Element.Sub(x: lhs, inc: 1, y: rhs, inc: 1, z: out, inc: 1, length: count)
		Element.Scale(x: UnsafePointer(out), inc: 1, y: 2, z: out, inc: 1, length: count)
		Element.sinπ(UnsafePointer(out), 1, out, 1, count)
	}

	@inlinable @inline(__always)
	public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		Element.FMA(x: lhs, inc: 1, scalarY: 2, scalarZ: -2 * rhs, w: out, inc: 1, length: count)
		Element.sinπ(UnsafePointer(out), 1, out, 1, count)
	}

	@inlinable @inline(__always)
	public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		Element.FMA(x: rhs, inc: 1, scalarY: -2, scalarZ: 2 * lhs, w: out, inc: 1, length: count)
		Element.sinπ(UnsafePointer(out), 1, out, 1, count)
	}
}

public enum Sin {
	/// Control-rate sinusoidal oscillator (`Sin.Kr`) using lock-free `KrChannelBinding` + `vvSinPi`
	/// with isolated per-instance phase accumulators (`sin(2π * (phase - ratio))` matching legacy convention `cos` at `ratio = 0.25`, `sin` at `ratio = 0.0`).
	public struct Kr<Element: DSPScalar, FreqSig: Signal, RatioSig: Signal>: Stream, _GraphRewrite, Sendable {
		public let freqs: FreqSig
		public let freqCount: Int
		public let extractFreq: @Sendable (FreqSig.Element, Float64) -> (Int, Float64)
		public let ratio: RatioSig
		public let ratioCount: Int
		public let extractRatio: @Sendable (RatioSig.Element) -> (Int, Float64)

		public init(
			freqs: FreqSig, freqCount: Int, extractFreq: @escaping @Sendable (FreqSig.Element, Float64) -> (Int, Float64),
			ratio: RatioSig, ratioCount: Int, extractRatio: @escaping @Sendable (RatioSig.Element) -> (Int, Float64)
		) {
			self.freqs = freqs
			self.freqCount = freqCount
			self.extractFreq = extractFreq
			self.ratio = ratio
			self.ratioCount = ratioCount
			self.extractRatio = extractRatio
		}

		@inlinable
		public var count: Int { previewBroadcastCount(freqCount, ratioCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let outCh = try strictBroadcast(lhs: freqCount, rhs: ratioCount)
			let fc = freqCount
			let rc = ratioCount
			let extF = extractFreq
			let fBind = KrChannelBinding<Float64>(signal: freqs, channelCount: fc, initial: 0.0) { raw in extF(raw, sampleRate) }
			let rBind = KrChannelBinding<Float64>(signal: ratio, channelCount: rc, initial: 0.0, transform: extractRatio)
			let state = Phasor.PhaseAccumulator(count: outCh)

			if outCh >= 8 {
				let planesScratchBytes = align64(outCh * capacity * MemoryLayout<Element>.stride)
				switch MemoryLayout<Element>.size {
				case 8:
					let bundle = Autorelease.Object(object: KSP.sinosc_bundle_create(outCh)) {
						KSP.sinosc_bundle_destroy($0)
					}
					return Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: planesScratchBytes) { ctx, out in
						if ctx.flags.contains(.reset) { state.reset() }
						let n = ctx.frameCount
						guard n > 0 else { return }
						fBind.withValues { fv, fs in
							rBind.withValues { rv, rs in
								let fStride = (fc == 1) ? 0 : fs
								let rStride = (rc == 1) ? 0 : rs
								switch out.storage {
								case .strided(let base, let outStride) where outStride >= n:
									KSP.sinosc_bundle_execute_phase(
										bundle.reference,
										state.phases,
										fv, fStride,
										rv, rStride,
										UnsafeMutableRawPointer(base).assumingMemoryBound(to: Float64.self), outStride,
										n
									)
								default:
									guard let ws = ctx.workspace else { return }
									let tmp = ws.assumingMemoryBound(to: Float64.self)
									KSP.sinosc_bundle_execute_phase(
										bundle.reference,
										state.phases,
										fv, fStride,
										rv, rStride,
										tmp, n,
										n
									)
									for ch in 0..<outCh {
										Float64.Copy(
											x: UnsafePointer(tmp.advanced(by: ch * n)), inc: 1,
											y: UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float64.self), inc: 1,
											length: n
										)
									}
								}
							}
						}
					}
				case 4:
					let bundle = Autorelease.Object(object: KSP.sinosc_bundle_create_f32(outCh)) {
						KSP.sinosc_bundle_destroy($0)
					}
					return Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: planesScratchBytes) { ctx, out in
						if ctx.flags.contains(.reset) { state.reset() }
						let n = ctx.frameCount
						guard n > 0 else { return }
						fBind.withValues { fv, fs in
							rBind.withValues { rv, rs in
								let fStride = (fc == 1) ? 0 : fs
								let rStride = (rc == 1) ? 0 : rs
								switch out.storage {
								case .strided(let base, let outStride) where outStride >= n:
									KSP.sinosc_bundle_execute_phase(
										bundle.reference,
										state.phases,
										fv, fStride,
										rv, rStride,
										UnsafeMutableRawPointer(base).assumingMemoryBound(to: Float32.self), outStride,
										n
									)
								default:
									guard let ws = ctx.workspace else { return }
									let tmp = ws.assumingMemoryBound(to: Float32.self)
									KSP.sinosc_bundle_execute_phase(
										bundle.reference,
										state.phases,
										fv, fStride,
										rv, rStride,
										tmp, n,
										n
									)
									for ch in 0..<outCh {
										Float32.Copy(
											x: UnsafePointer(tmp.advanced(by: ch * n)), inc: 1,
											y: UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float32.self), inc: 1,
											length: n
										)
									}
								}
							}
						}
					}
				default:
					preconditionFailure("Unsupported DSPScalar")
				}
			}

			return Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				if ctx.flags.contains(.reset) {
					state.reset()
				}
				let n = ctx.frameCount
				guard n > 0 else { return }
				fBind.withValues { fv, fs in
					rBind.withValues { rv, rs in
						for ch in 0..<outCh {
							let dt = fv[(fc == 1 ? 0 : ch) * fs]
							let phaseOff = rv[(rc == 1 ? 0 : ch) * rs]
							let ph0 = state.phases[ch]
							let dst = out.channelPointer(ch)
							Element.Ramp(initial: Element(2.0 * (ph0 - phaseOff)), increment: Element(2.0 * dt), result: dst, inc: 1, length: n)
							Element.sinπ(UnsafePointer(dst), 1, dst, 1, n)
							var nextPh = ph0 + Float64(n) * dt
							nextPh -= nextPh.rounded(.down)
							state.phases[ch] = nextPh
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {}
		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self { self }
	}

	public typealias Ar<Phase: Stream, Offset: Stream> = BinaryOp.Ar<SinPhaseOp<Phase.Element>, Phase, Offset>
		where Phase.Element == Offset.Element
}

// MARK: - Phase-Driven `sin(phase:ratio:)` Overloads

@inlinable
public func sin<P: Stream, R: Stream>(phase: P, ratio: R) -> BinaryOp.Ar<SinPhaseOp<P.Element>, P, R>
where P.Element == R.Element {
	BinaryOp.Ar(lhs: phase, rhs: ratio)
}

@inlinable
public func sin<P: Stream>(phase: P, ratio: P.Element = .zero) -> BinaryOp.ScalarHe<SinPhaseOp<P.Element>, P> {
	BinaryOp.ScalarHe(stream: phase, scalar: ratio, scalarIsLHS: false)
}

@inlinable
public func sin<P: Stream, Sig: Signal>(phase: P, ratio: Sig) -> BinaryOp.Kr<SinPhaseOp<P.Element>, P, Sig>
where Sig.Element == P.Element {
	BinaryOp.Kr(stream: phase, control: ratio, controlCount: 1, scalarIsLHS: false) { (0, $0) }
}

@inlinable
public func sin<P: Stream, Sig: Signal>(phase: P, ratio: Sig) -> BinaryOp.Kr<SinPhaseOp<P.Element>, P, Sig>
where Sig.Element == (Int, P.Element) {
	BinaryOp.Kr(stream: phase, control: ratio, controlCount: phase.count, scalarIsLHS: false) { $0 }
}

@inlinable
public func sin<P: Stream, C: Collection>(phase: P, ratio: C) -> BinaryOp.Kr<SinPhaseOp<P.Element>, P, SequenceSignal<Array<(Int, P.Element)>>>
where C.Element == P.Element, C: Sendable {
	BinaryOp.Kr(stream: phase, control: ratio.indexedSignal(), controlCount: ratio.count, scalarIsLHS: false) { $0 }
}

// MARK: - Audio-Rate Frequency `sin(freqs: Stream, ...)` Overloads

@inlinable
public func sin<F: Stream>(freqs: F, ratio: F.Element = .zero) -> BinaryOp.ScalarHe<SinPhaseOp<F.Element>, Phasor.Ar<F>> {
	sin(phase: phasor(freqs: freqs), ratio: ratio)
}

@inlinable
public func sin<F: Stream, R: Stream>(freqs: F, ratio: R) -> BinaryOp.Ar<SinPhaseOp<F.Element>, Phasor.Ar<F>, R>
where F.Element == R.Element {
	sin(phase: phasor(freqs: freqs), ratio: ratio)
}

@inlinable
public func sin<F: Stream, Sig: Signal>(freqs: F, ratio: Sig) -> BinaryOp.Kr<SinPhaseOp<F.Element>, Phasor.Ar<F>, Sig>
where Sig.Element == F.Element {
	sin(phase: phasor(freqs: freqs), ratio: ratio)
}

// MARK: - Control-Rate `Signal` & Constant Frequency `sin(freqs:...)` Overloads

public func sin<Element: DSPScalar, FSig: Signal, F: Frequency>(
	_ type: Element.Type = Float64.self,
	freqs: FSig,
	ratio: Float64 = 0.25,
	count: Int = 1
) -> Sin.Kr<Element, FSig, JustSignal<Float64>> where FSig.Element == F {
	Sin.Kr(
		freqs: freqs, freqCount: 1, extractFreq: { f, sr in (0, f.increment(sampleRate: sr)) },
		ratio: JustSignal(ratio), ratioCount: count, extractRatio: { (0, $0) }
	)
}

public func sin<FSig: Signal>(
	freqs: FSig,
	ratio: Float64 = 0.25,
	count: Int = 1
) -> Sin.Kr<Float64, FSig, JustSignal<Float64>> where FSig.Element == any Frequency {
	Sin.Kr(
		freqs: freqs, freqCount: 1, extractFreq: { f, sr in (0, f.increment(sampleRate: sr)) },
		ratio: JustSignal(ratio), ratioCount: count, extractRatio: { (0, $0) }
	)
}

public func sin<FSig: Signal, RSig: Signal, F: Frequency>(
	freqs: FSig,
	ratio: RSig,
	count: Int = 1
) -> Sin.Kr<Float64, FSig, RSig> where FSig.Element == F, RSig.Element == Float64 {
	Sin.Kr(
		freqs: freqs, freqCount: max(1, count), extractFreq: { f, sr in (0, f.increment(sampleRate: sr)) },
		ratio: ratio, ratioCount: 1, extractRatio: { (0, $0) }
	)
}

public func sin<FSig: Signal, RSig: Signal>(
	freqs: FSig,
	ratio: RSig,
	count: Int = 1
) -> Sin.Kr<Float64, FSig, RSig> where FSig.Element == any Frequency, RSig.Element == Float64 {
	Sin.Kr(
		freqs: freqs, freqCount: max(1, count), extractFreq: { f, sr in (0, f.increment(sampleRate: sr)) },
		ratio: ratio, ratioCount: 1, extractRatio: { (0, $0) }
	)
}

public func sin<FSig: Signal, F: Frequency>(
	freqs: FSig,
	ratio: Float64 = 0.25,
	count: Int
) -> Sin.Kr<Float64, FSig, JustSignal<Float64>> where FSig.Element == (Int, F) {
	Sin.Kr(
		freqs: freqs, freqCount: count, extractFreq: { raw, sr in (raw.0, raw.1.increment(sampleRate: sr)) },
		ratio: JustSignal(ratio), ratioCount: 1, extractRatio: { (0, $0) }
	)
}

public func sin<FSig: Signal, RSig: Signal, F: Frequency>(
	freqs: FSig,
	ratio: RSig,
	count: Int
) -> Sin.Kr<Float64, FSig, RSig> where FSig.Element == (Int, F), RSig.Element == (Int, Float64) {
	Sin.Kr(
		freqs: freqs, freqCount: count, extractFreq: { raw, sr in (raw.0, raw.1.increment(sampleRate: sr)) },
		ratio: ratio, ratioCount: count, extractRatio: { $0 }
	)
}

public func sin<Element: DSPScalar, C: Collection>(
	_ type: Element.Type = Float64.self,
	freqs: C,
	ratio: [Float64] = [0.25]
) -> Sin.Kr<Element, SequenceSignal<Array<(Int, C.Element)>>, SequenceSignal<Array<(Int, Float64)>>>
where C.Element: Frequency {
	Sin.Kr(
		freqs: freqs.indexedSignal(), freqCount: freqs.count, extractFreq: { raw, sr in (raw.0, raw.1.increment(sampleRate: sr)) },
		ratio: ratio.indexedSignal(), ratioCount: ratio.count, extractRatio: { $0 }
	)
}

public func sin(
	freqs: [any Frequency],
	ratio: [Float64] = [0.25]
) -> Sin.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>, SequenceSignal<Array<(Int, Float64)>>> {
	Sin.Kr(
		freqs: freqs.indexedSignal(), freqCount: freqs.count, extractFreq: { raw, sr in (raw.0, raw.1.increment(sampleRate: sr)) },
		ratio: ratio.indexedSignal(), ratioCount: ratio.count, extractRatio: { $0 }
	)
}

@_disfavoredOverload
public func sin(
	freqs: (any Frequency)...,
	ratio: Float64...
) -> Sin.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>, SequenceSignal<Array<(Int, Float64)>>> {
	sin(freqs: freqs, ratio: ratio.isEmpty ? [0.25] : ratio)
}

public func sin<Element: DSPScalar>(
	_ type: Element.Type,
	freqs: Float64...,
	ratio: Float64 = 0.25
) -> Sin.Kr<Element, SequenceSignal<Array<(Int, Float64)>>, SequenceSignal<Array<(Int, Float64)>>> {
	sin(type, freqs: freqs, ratio: [ratio])
}

public func sin<R: Stream>(
	freqs: (any Frequency)...,
	ratio: R
) -> BinaryOp.Ar<SinPhaseOp<Float64>, Phasor.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>>, R>
where R.Element == Float64 {
	sin(phase: phasor(freqs: freqs), ratio: ratio)
}

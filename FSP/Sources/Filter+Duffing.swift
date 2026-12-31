//
//  Filter+Duffing.swift
//  MUTE.FSP — Nonlinear Duffing Oscillator Biquad Cascade (`Filter.Duffing.Kr`)
//

import Auxiliary
import CoreMedia
import DSP
import KSP
import Signal

extension DSP.Filter {
	public enum Duffing {
		@usableFromInline
		struct SectionBA: BitwiseCopyable, Sendable {
			@usableFromInline var b: SIMD3<Float64>
			@usableFromInline var a: SIMD3<Float64>
			@usableFromInline init(b: SIMD3<Float64>, a: SIMD3<Float64>) {
				self.b = b
				self.a = a
			}
		}

		public struct Kr<Source: DSP.Stream, Sig: Signal<SIMD2<Float64>>, Biquad: DSP.Filter.BiquadSeries<Float64>>: DSP.Stream, _GraphRewrite {
			public typealias Element = Source.Element
			public let source: Source
			public let design: Biquad
			public let signal: Sig

			public init(source: Source, design: Biquad, signal: Sig) {
				self.source = source
				self.design = design
				self.signal = signal
			}

			@inlinable
			public var count: Int { source.count }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let upstream = try source(sampleRate: sampleRate, capacity: capacity)
				let chCount = upstream.count
				let stages = max(1, design.count)
				let interval = CMTime(value: 1, timescale: CMTimeScale(clamping: Int(sampleRate.rounded())))

				let coefBox = TripleBufferMailbox<SectionBA>(
					count: stages,
					repeating: SectionBA(b: SIMD3<Float64>(1, 0, 0), a: SIMD3<Float64>(1, 0, 0))
				)
				let abBox = TripleBufferMailbox<SIMD2<Float64>>(count: 1, repeating: SIMD2<Float64>(0, 1))
				let bag = SubscriptionBag()

				bag.insert(design.coefficients(for: interval).subscribe { [coefBox] patch in
					let (range, values) = patch
					coefBox.writeBatch { buf in
						for (offset, ba) in values.enumerated() {
							let idx = range.lowerBound + offset
							if idx >= 0 && idx < stages {
								buf[idx] = SectionBA(b: ba.b, a: ba.a)
							}
						}
					}
				})
				bag.insert(signal.subscribe { [abBox] val in
					abBox.writeElement(at: 0, value: val)
				})

				let state = Autorelease.Memory(repeating: SIMD2<Float64>.zero, count: chCount * stages)
				let f64Bytes = align64(capacity * MemoryLayout<Float64>.stride)

				return DSP.Kernel(
					count: chCount,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: f64Bytes + upstream.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					let stPtr = state.start.assumingMemoryBound(to: SIMD2<Float64>.self)
					if ctx.flags.contains(.reset) {
						Darwin.memset(stPtr, 0, chCount * stages * MemoryLayout<SIMD2<Float64>>.stride)
					}
					let coefPtr = withExtendedLifetime(bag) { coefBox.readPointer() }
					let abVal = abBox.readPointer()[0]

					upstream.render(ctx.advancingWorkspace(by: f64Bytes), out)
					let tmp = ws.assumingMemoryBound(to: Float64.self)
					for ch in 0..<chCount {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: tmp, inc: 1, length: n) }
						for s in 0..<stages {
							let sec = coefPtr[s]
							duffing_filter_convolve_static(
								sec.b,
								sec.a,
								abVal,
								tmp,
								tmp,
								stPtr.advanced(by: ch * stages + s),
								n
							)
						}
						if n > 0 { Element.Copy(x: UnsafePointer(tmp), inc: 1, y: p, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(source: _weakenStreamBackEdges(source, targeting: ids), design: design, signal: signal)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Kr<AnyStream<Element>, Sig, Biquad>(source: _weakenChildErased(source, targeting: ids), design: design, signal: signal)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

public func filter<S: DSP.Stream, B: DSP.Filter.BiquadSeries<Float64>, Sig: Signal<SIMD2<Float64>>>(
	_ source: S,
	sos sections: B,
	duffing αβ: Sig
) -> DSP.Filter.Duffing.Kr<S, Sig, B> {
	DSP.Filter.Duffing.Kr(source: source, design: sections, signal: αβ)
}

public func filter<S: DSP.Stream, B: DSP.Filter.BiquadSeries<Float64>>(
	_ source: S,
	sos sections: B,
	duffing αβ: SIMD2<Float64>
) -> DSP.Filter.Duffing.Kr<S, JustSignal<SIMD2<Float64>>, B> {
	DSP.Filter.Duffing.Kr(source: source, design: sections, signal: JustSignal(αβ))
}

public func filter<S: DSP.Stream, Seq: Sequence<Model.Cascade.Rn.Section>, Sig: Signal<SIMD2<Float64>>>(
	_ source: S,
	sos sections: Seq,
	duffing αβ: Sig
) -> DSP.Filter.Duffing.Kr<S, Sig, Model.Cascade.Rn> {
	filter(source, sos: Model.Cascade.Rn(rawValue: Array(sections)), duffing: αβ)
}

public func filter<S: DSP.Stream, Seq: Sequence<Model.Cascade.Rn.Section>>(
	_ source: S,
	sos sections: Seq,
	duffing αβ: SIMD2<Float64>
) -> DSP.Filter.Duffing.Kr<S, JustSignal<SIMD2<Float64>>, Model.Cascade.Rn> {
	filter(source, sos: Model.Cascade.Rn(rawValue: Array(sections)), duffing: JustSignal(αβ))
}

@_disfavoredOverload
public func filter<S: DSP.Stream, Sig: Signal<SIMD2<Float64>>>(
	_ source: S,
	sos sections: Model.Cascade.Rn.Section...,
	duffing αβ: Sig
) -> DSP.Filter.Duffing.Kr<S, Sig, Model.Cascade.Rn> {
	filter(source, sos: Model.Cascade.Rn(rawValue: sections), duffing: αβ)
}

@_disfavoredOverload
public func filter<S: DSP.Stream>(
	_ source: S,
	sos sections: Model.Cascade.Rn.Section...,
	duffing αβ: SIMD2<Float64>
) -> DSP.Filter.Duffing.Kr<S, JustSignal<SIMD2<Float64>>, Model.Cascade.Rn> {
	filter(source, sos: Model.Cascade.Rn(rawValue: sections), duffing: JustSignal(αβ))
}

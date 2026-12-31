//
//  Generator+Phasor.swift
//  MUTE.DSP — Phase-Continuous Sawtooth / Phasor `[0, 1)` Generator (`He`, `Kr`, `Ar`)
//

import Darwin
import Foundation
import Signal
import simd

public enum Phasor {
	@usableFromInline
	final class PhaseAccumulator: @unchecked Sendable {
		@usableFromInline let memory: Autorelease.Memory
		@usableFromInline let phases: UnsafeMutablePointer<Float64>
		@usableFromInline let count: Int

		@usableFromInline
		init(count: Int) {
			let n = max(1, count)
			let mem = Autorelease.Memory(repeating: 0.0 as Float64, count: n)
			self.memory = mem
			self.phases = mem.assumingMemoryBound(to: Float64.self)
			self.count = count
		}

		@inlinable
		func reset() {
			Float64.Zero(x: phases, inc: 1, length: max(1, count))
		}
	}

	/// Control-rate `MUCE.Signal`-driven `[0, 1)` phasor (`Kr`) with lock-free `KrChannelBinding`
	/// and C0 phase-continuous accumulation across live frequency updates.
	public struct Kr<Element: DSPScalar, Sig: Signal>: Stream, _GraphRewrite, Sendable {
		public let freqs: Sig
		public let count: Int
		public let extract: @Sendable (Sig.Element, Float64) -> (Int, Float64)

		public init(
			freqs: Sig,
			count: Int,
			extract: @escaping @Sendable (Sig.Element, Float64) -> (Int, Float64)
		) {
			self.freqs = freqs
			self.count = count
			self.extract = extract
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let chCount = count
			let ext = extract
			let binding = KrChannelBinding<Float64>(signal: freqs, channelCount: chCount, initial: 0.0) { raw in
				ext(raw, sampleRate)
			}
			let state = PhaseAccumulator(count: chCount)

			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				if ctx.flags.contains(.reset) {
					state.reset()
				}
				let n = ctx.frameCount
				guard n > 0 else { return }
				binding.withValues { incs, incStride in
					for ch in 0..<chCount {
						KSPDispatch.phasorKr(
							phase: state.phases.advanced(by: ch),
							increment: incs[ch * incStride],
							y: out.channelPointer(ch),
							length: n
						)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {}
		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self { self }
	}

	/// Audio-rate `Stream`-modulated `[0, 1)` phasor (`Ar`) integrating instantaneous Hz frequency.
	public struct Ar<FreqStream: Stream>: Stream, _GraphRewrite {
		public typealias Element = FreqStream.Element
		public let freqs: FreqStream

		public init(freqs: FreqStream) {
			self.freqs = freqs
		}

		@inlinable
		public var count: Int { freqs.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let fk = try freqs(sampleRate: sampleRate, capacity: capacity)
			let chCount = fk.count
			let invSR = 1.0 / sampleRate
			let state = PhaseAccumulator(count: chCount)

			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: fk.workspaceByteCount
			) { ctx, out in
				if ctx.flags.contains(.reset) {
					state.reset()
				}
				fk.render(ctx, out)
				let n = ctx.frameCount
				guard n > 0 else { return }
				for ch in 0..<chCount {
					let p = out.channelPointer(ch)
					KSPDispatch.phasorAr(
						phase: state.phases.advanced(by: ch),
						invSR: invSR,
						freqs: UnsafePointer(p),
						y: p,
						length: n
					)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(freqs, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(freqs: _weakenStreamBackEdges(freqs, targeting: ids))
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(freqs, targeting: ids) {
				return Ar<AnyStream<Element>>(freqs: _weakenChildErased(freqs, targeting: ids))
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func phasor<Element: DSPScalar, Sig: Signal, F: Frequency>(
	_ type: Element.Type = Float64.self,
	freqs: Sig,
	count: Int
) -> Phasor.Kr<Element, Sig> where Sig.Element == (Int, F) {
	Phasor.Kr(freqs: freqs, count: count) { raw, sr in (raw.0, raw.1.increment(sampleRate: sr)) }
}

public func phasor<Sig: Signal>(
	freqs: Sig,
	count: Int
) -> Phasor.Kr<Float64, Sig> where Sig.Element == (Int, any Frequency) {
	Phasor.Kr(freqs: freqs, count: count) { raw, sr in (raw.0, raw.1.increment(sampleRate: sr)) }
}

public func phasor<Element: DSPScalar, Sig: Signal, F: Frequency>(
	_ type: Element.Type = Float64.self,
	freqs: Sig
) -> Phasor.Kr<Element, Sig> where Sig.Element == F {
	Phasor.Kr(freqs: freqs, count: 1) { raw, sr in (0, raw.increment(sampleRate: sr)) }
}

public func phasor<Sig: Signal>(
	freqs: Sig
) -> Phasor.Kr<Float64, Sig> where Sig.Element == any Frequency {
	Phasor.Kr(freqs: freqs, count: 1) { raw, sr in (0, raw.increment(sampleRate: sr)) }
}

public func phasor<Seq: AsyncSequence & Sendable, F: Frequency>(
	freqs: Seq,
	count: Int
) -> Phasor.Kr<Float64, AsyncSequenceSignal<Seq>> where Seq.Element == (Int, F), Seq.Failure == Never {
	phasor(Float64.self, freqs: freqs.signal, count: count)
}

public func phasor<Seq: AsyncSequence & Sendable, F: Frequency>(
	freqs: Seq
) -> Phasor.Kr<Float64, AsyncSequenceSignal<Seq>> where Seq.Element == F, Seq.Failure == Never {
	phasor(Float64.self, freqs: freqs.signal)
}

public func phasor<Element: DSPScalar, C: Collection>(
	_ type: Element.Type = Float64.self,
	freqs: C
) -> Phasor.Kr<Element, SequenceSignal<Array<(Int, C.Element)>>> where C.Element: Frequency {
	Phasor.Kr(freqs: freqs.indexedSignal(), count: freqs.count) { raw, sr in (raw.0, raw.1.increment(sampleRate: sr)) }
}

public func phasor(freqs: [any Frequency]) -> Phasor.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>> {
	Phasor.Kr(freqs: freqs.indexedSignal(), count: freqs.count) { raw, sr in (raw.0, raw.1.increment(sampleRate: sr)) }
}

@_disfavoredOverload
public func phasor(freqs: (any Frequency)...) -> Phasor.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>> {
	phasor(freqs: freqs)
}

public func phasor<Element: DSPScalar>(_ type: Element.Type, freqs: Float64...) -> Phasor.Kr<Element, SequenceSignal<Array<(Int, Float64)>>> {
	phasor(type, freqs: freqs)
}

public func phasor<S: Stream>(freqs: S) -> Phasor.Ar<S> {
	Phasor.Ar(freqs: freqs)
}

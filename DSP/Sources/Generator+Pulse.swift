//
//  Generator+Pulse.swift
//  MUTE.DSP — Periodic Unit-Impulse Train Generator (`Pulse.Ar`)
//

import Foundation
import Signal

public enum Pulse {
	/// Detects phase wrap-around (or first sample at phase `0`) on `[0, 1)` phasor to emit a unit impulse (`1.0`).
	public struct Ar<PhaseStream: Stream>: Stream, _GraphRewrite {
		public typealias Element = PhaseStream.Element
		public let phase: PhaseStream

		public init(phase: PhaseStream) {
			self.phase = phase
		}

		@inlinable
		public var count: Int { phase.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let pk = try phase(sampleRate: sampleRate, capacity: capacity)
			let chCount = pk.count
			let state = Phasor.PhaseAccumulator(count: chCount)
			// Initialize previous phase to `1.0` so `phase == 0.0` at Sample 0 emits a clean initial unit impulse:
			Float64.Fill(x: 1.0, y: state.phases, inc: 1, length: chCount)

			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: pk.workspaceByteCount
			) { ctx, out in
				if ctx.flags.contains(.reset) {
					Float64.Fill(x: 1.0, y: state.phases, inc: 1, length: chCount)
				}
				pk.render(ctx, out)
				let n = ctx.frameCount
				guard n > 0 else { return }
				for ch in 0..<chCount {
					let p = out.channelPointer(ch)
					KSPDispatch.pulseFromPhasor(
						prev: state.phases.advanced(by: ch),
						phase: UnsafePointer(p),
						y: p,
						length: n
					)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(phase, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(phase: _weakenStreamBackEdges(phase, targeting: ids))
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(phase, targeting: ids) {
				return Ar<AnyStream<Element>>(phase: _weakenChildErased(phase, targeting: ids))
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

@inlinable
public func pulse<P: Stream>(phase: P) -> Pulse.Ar<P> {
	Pulse.Ar(phase: phase)
}

@inlinable
public func pulse<F: Stream>(freqs: F) -> Pulse.Ar<Phasor.Ar<F>> {
	Pulse.Ar(phase: phasor(freqs: freqs))
}

public func pulse<Sig: Signal, F: Frequency>(freqs: Sig, count: Int) -> Pulse.Ar<Phasor.Kr<Float64, Sig>>
where Sig.Element == (Int, F) {
	Pulse.Ar(phase: phasor(Float64.self, freqs: freqs, count: count))
}

public func pulse<Sig: Signal, F: Frequency>(freqs: Sig) -> Pulse.Ar<Phasor.Kr<Float64, Sig>>
where Sig.Element == F {
	Pulse.Ar(phase: phasor(Float64.self, freqs: freqs))
}

public func pulse<C: Collection>(freqs: C) -> Pulse.Ar<Phasor.Kr<Float64, SequenceSignal<Array<(Int, C.Element)>>>>
where C.Element: Frequency {
	Pulse.Ar(phase: phasor(Float64.self, freqs: freqs))
}

@_disfavoredOverload
public func pulse(freqs: (any Frequency)...) -> Pulse.Ar<Phasor.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>>> {
	Pulse.Ar(phase: phasor(freqs: freqs))
}

public func pulse<Element: DSPScalar>(
	_ type: Element.Type,
	freqs: Float64...
) -> Pulse.Ar<Phasor.Kr<Element, SequenceSignal<Array<(Int, Float64)>>>> {
	Pulse.Ar(phase: phasor(type, freqs: freqs))
}

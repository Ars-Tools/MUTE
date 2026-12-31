//
//  Generator+Tri.swift
//  MUTE.DSP — Variable-Symmetry Triangle / Sawtooth Waveform Generator (`Tri.Kr` & `Tri.Ar`)
//

import Foundation
import Signal

public enum TriPhaseOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { Element(0.5) }

	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		KSPDispatch.triWave(p: lhs, incp: 1, r: rhs, incr: 1, y: out, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		withUnsafePointer(to: rhs) { rPtr in
			KSPDispatch.triWave(p: lhs, incp: 1, r: rPtr, incr: 0, y: out, length: count)
		}
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		withUnsafePointer(to: lhs) { pPtr in
			KSPDispatch.triWave(p: pPtr, incp: 0, r: rhs, incr: 1, y: out, length: count)
		}
	}
}

@inlinable
public func tri<P: Stream, R: Stream>(phase: P, ratio: R) -> BinaryOp.Ar<TriPhaseOp<P.Element>, P, R> where P.Element == R.Element {
	BinaryOp.Ar(lhs: phase, rhs: ratio)
}

@inlinable
public func tri<P: Stream>(phase: P, ratio: P.Element = P.Element(0.5)) -> BinaryOp.ScalarHe<TriPhaseOp<P.Element>, P> {
	BinaryOp.ScalarHe(stream: phase, scalar: ratio, scalarIsLHS: false)
}

@inlinable
public func tri<P: Stream, Sig: Signal>(phase: P, ratio: Sig) -> BinaryOp.Kr<TriPhaseOp<P.Element>, P, Sig> where Sig.Element == P.Element {
	BinaryOp.Kr(stream: phase, control: ratio, controlCount: 1, scalarIsLHS: false) { (0, $0) }
}

@inlinable
public func tri<F: Stream>(freqs: F, ratio: F.Element = F.Element(0.5)) -> BinaryOp.ScalarHe<TriPhaseOp<F.Element>, Phasor.Ar<F>> {
	tri(phase: phasor(freqs: freqs), ratio: ratio)
}

@inlinable
public func tri<F: Stream, R: Stream>(freqs: F, ratio: R) -> BinaryOp.Ar<TriPhaseOp<F.Element>, Phasor.Ar<F>, R> where F.Element == R.Element {
	tri(phase: phasor(freqs: freqs), ratio: ratio)
}

public func tri<FSig: Signal, F: Frequency>(
	freqs: FSig,
	ratio: Float64 = 0.5
) -> BinaryOp.ScalarHe<TriPhaseOp<Float64>, Phasor.Kr<Float64, FSig>> where FSig.Element == F {
	tri(phase: phasor(Float64.self, freqs: freqs), ratio: ratio)
}

public func tri<FSig: Signal, R: Stream, F: Frequency>(
	freqs: FSig,
	ratio: R
) -> BinaryOp.Ar<TriPhaseOp<Float64>, Phasor.Kr<Float64, FSig>, R> where FSig.Element == F, R.Element == Float64 {
	tri(phase: phasor(Float64.self, freqs: freqs), ratio: ratio)
}

@_disfavoredOverload
public func tri(freqs: (any Frequency)..., ratio: Float64 = 0.5) -> BinaryOp.ScalarHe<TriPhaseOp<Float64>, Phasor.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>>> {
	tri(phase: phasor(freqs: freqs), ratio: ratio)
}

public func tri<Element: DSPScalar>(
	_ type: Element.Type,
	freqs: Float64...,
	ratio: Element = Element(0.5)
) -> BinaryOp.ScalarHe<TriPhaseOp<Element>, Phasor.Kr<Element, SequenceSignal<Array<(Int, Float64)>>>> {
	tri(phase: phasor(type, freqs: freqs), ratio: ratio)
}

@_disfavoredOverload
public func tri<R: Stream>(freqs: (any Frequency)..., ratio: R) -> BinaryOp.Ar<TriPhaseOp<Float64>, Phasor.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>>, R>
where R.Element == Float64 {
	tri(phase: phasor(freqs: freqs), ratio: ratio)
}

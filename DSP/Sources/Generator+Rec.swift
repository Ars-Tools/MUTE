//
//  Generator+Rec.swift
//  MUTE.DSP — Pulse-Width Modulated Rectangular Waveform Generator (`Rec.Kr` & `Rec.Ar`)
//

import Foundation
import Signal

public enum RecPhaseOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { Element(0.5) }

	@inlinable
	public static func sample(phase pRaw: Float64, ratio rRaw: Float64) -> Element {
		var p = pRaw - pRaw.rounded(.down)
		if p < 0 { p += 1.0 }
		return (p < rRaw) ? 1 : -1
	}

	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = sample(phase: lhs[i].float64Value, ratio: rhs[i].float64Value) }
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		let r = rhs.float64Value
		for i in 0..<count { out[i] = sample(phase: lhs[i].float64Value, ratio: r) }
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		let p = lhs.float64Value
		for i in 0..<count { out[i] = sample(phase: p, ratio: rhs[i].float64Value) }
	}
}

@inlinable
public func rec<P: Stream, R: Stream>(phase: P, ratio: R) -> BinaryOp.Ar<RecPhaseOp<P.Element>, P, R> where P.Element == R.Element {
	BinaryOp.Ar(lhs: phase, rhs: ratio)
}

@inlinable
public func rec<P: Stream>(phase: P, ratio: P.Element = P.Element(0.5)) -> BinaryOp.ScalarHe<RecPhaseOp<P.Element>, P> {
	BinaryOp.ScalarHe(stream: phase, scalar: ratio, scalarIsLHS: false)
}

@inlinable
public func rec<P: Stream, Sig: Signal>(phase: P, ratio: Sig) -> BinaryOp.Kr<RecPhaseOp<P.Element>, P, Sig> where Sig.Element == P.Element {
	BinaryOp.Kr(stream: phase, control: ratio, controlCount: 1, scalarIsLHS: false) { (0, $0) }
}

@inlinable
public func rec<F: Stream>(freqs: F, ratio: F.Element = F.Element(0.5)) -> BinaryOp.ScalarHe<RecPhaseOp<F.Element>, Phasor.Ar<F>> {
	rec(phase: phasor(freqs: freqs), ratio: ratio)
}

@inlinable
public func rec<F: Stream, R: Stream>(freqs: F, ratio: R) -> BinaryOp.Ar<RecPhaseOp<F.Element>, Phasor.Ar<F>, R> where F.Element == R.Element {
	rec(phase: phasor(freqs: freqs), ratio: ratio)
}

public func rec<FSig: Signal, F: Frequency>(
	freqs: FSig,
	ratio: Float64 = 0.5
) -> BinaryOp.ScalarHe<RecPhaseOp<Float64>, Phasor.Kr<Float64, FSig>> where FSig.Element == F {
	rec(phase: phasor(Float64.self, freqs: freqs), ratio: ratio)
}

@_disfavoredOverload
public func rec(freqs: (any Frequency)..., ratio: Float64 = 0.5) -> BinaryOp.ScalarHe<RecPhaseOp<Float64>, Phasor.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>>> {
	rec(phase: phasor(freqs: freqs), ratio: ratio)
}

@_disfavoredOverload
public func rec<R: Stream>(freqs: (any Frequency)..., ratio: R) -> BinaryOp.Ar<RecPhaseOp<Float64>, Phasor.Kr<Float64, SequenceSignal<Array<(Int, any Frequency)>>>, R>
where R.Element == Float64 {
	rec(phase: phasor(freqs: freqs), ratio: ratio)
}

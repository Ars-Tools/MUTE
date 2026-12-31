//
//  Waveshape+Fold.swift
//  MUTE.DSP — Symmetric & One-Sided Wavefolding (`Fold.Kr` & `Fold.Ar`)
//

import Foundation
import Signal

public enum FoldOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { 1 }

	@inlinable
	public static func foldSymmetric(_ x: Float64, bound rawB: Float64) -> Element {
		let b = Swift.abs(rawB)
		guard b > 1e-12 else { return .zero }
		let p = 4.0 * b
		var u = (x - b).truncatingRemainder(dividingBy: p)
		if u < 0 { u += p }
		return Element(Swift.abs(u - 2.0 * b) - b)
	}

	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = foldSymmetric(lhs[i].float64Value, bound: rhs[i].float64Value) }
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		let b = rhs.float64Value
		for i in 0..<count { out[i] = foldSymmetric(lhs[i].float64Value, bound: b) }
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		let x = lhs.float64Value
		for i in 0..<count { out[i] = foldSymmetric(x, bound: rhs[i].float64Value) }
	}
}

public enum FoldSupOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { 1 }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { let x = lhs[i]; let s = rhs[i]; out[i] = (x > s) ? (2 * s - x) : x }
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { let x = lhs[i]; out[i] = (x > rhs) ? (2 * rhs - x) : x }
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { let s = rhs[i]; out[i] = (lhs > s) ? (2 * s - lhs) : lhs }
	}
}

public enum FoldInfOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { -1 }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { let x = lhs[i]; let s = rhs[i]; out[i] = (x < s) ? (2 * s - x) : x }
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { let x = lhs[i]; out[i] = (x < rhs) ? (2 * rhs - x) : x }
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { let s = rhs[i]; out[i] = (lhs < s) ? (2 * s - lhs) : lhs }
	}
}

@inlinable public func folding<S: Stream, B: Stream>(_ stream: S, bounds: B) -> BinaryOp.Ar<FoldOp<S.Element>, S, B> where S.Element == B.Element { BinaryOp.Ar(lhs: stream, rhs: bounds) }
@inlinable public func folding<S: Stream>(_ stream: S, bounds: S.Element) -> BinaryOp.ScalarHe<FoldOp<S.Element>, S> { BinaryOp.ScalarHe(stream: stream, scalar: bounds, scalarIsLHS: false) }
@inlinable public func folding<S: Stream, Sig: Signal>(_ stream: S, bounds: Sig) -> BinaryOp.Kr<FoldOp<S.Element>, S, Sig> where Sig.Element == S.Element { BinaryOp.Kr(stream: stream, control: bounds, controlCount: 1, scalarIsLHS: false) { (0, $0) } }

@inlinable public func folding<S: Stream, B: Stream>(_ stream: S, sup: B) -> BinaryOp.Ar<FoldSupOp<S.Element>, S, B> where S.Element == B.Element { BinaryOp.Ar(lhs: stream, rhs: sup) }
@inlinable public func folding<S: Stream>(_ stream: S, sup: S.Element) -> BinaryOp.ScalarHe<FoldSupOp<S.Element>, S> { BinaryOp.ScalarHe(stream: stream, scalar: sup, scalarIsLHS: false) }

@inlinable public func folding<S: Stream, B: Stream>(_ stream: S, inf: B) -> BinaryOp.Ar<FoldInfOp<S.Element>, S, B> where S.Element == B.Element { BinaryOp.Ar(lhs: stream, rhs: inf) }
@inlinable public func folding<S: Stream>(_ stream: S, inf: S.Element) -> BinaryOp.ScalarHe<FoldInfOp<S.Element>, S> { BinaryOp.ScalarHe(stream: stream, scalar: inf, scalarIsLHS: false) }

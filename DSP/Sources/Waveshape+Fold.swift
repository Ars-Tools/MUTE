//
//  Waveshape+Fold.swift
//  MUTE.DSP — Symmetric & One-Sided Wavefolding (`Fold.Kr` & `Fold.Ar`) via `KSP.folding_*`
//

import Foundation
import Signal

public enum FoldOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { 1 }

	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		KSPDispatch.foldingBounds(x: lhs, incx: 1, y: out, z: rhs, incz: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		withUnsafePointer(to: rhs) { bPtr in
			KSPDispatch.foldingBounds(x: lhs, incx: 1, y: out, z: bPtr, incz: 0, length: count)
		}
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		withUnsafePointer(to: lhs) { xPtr in
			KSPDispatch.foldingBounds(x: xPtr, incx: 0, y: out, z: rhs, incz: 1, length: count)
		}
	}
}

public enum FoldSupOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { 1 }

	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		KSPDispatch.foldingSup(x: lhs, incx: 1, y: out, z: rhs, incz: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		withUnsafePointer(to: rhs) { sPtr in
			KSPDispatch.foldingSup(x: lhs, incx: 1, y: out, z: sPtr, incz: 0, length: count)
		}
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		withUnsafePointer(to: lhs) { xPtr in
			KSPDispatch.foldingSup(x: xPtr, incx: 0, y: out, z: rhs, incz: 1, length: count)
		}
	}
}

public enum FoldInfOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { -1 }

	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		KSPDispatch.foldingInf(x: lhs, incx: 1, y: out, z: rhs, incz: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		withUnsafePointer(to: rhs) { sPtr in
			KSPDispatch.foldingInf(x: lhs, incx: 1, y: out, z: sPtr, incz: 0, length: count)
		}
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		withUnsafePointer(to: lhs) { xPtr in
			KSPDispatch.foldingInf(x: xPtr, incx: 0, y: out, z: rhs, incz: 1, length: count)
		}
	}
}

@inlinable public func folding<S: Stream, B: Stream>(_ stream: S, bounds: B) -> BinaryOp.Ar<FoldOp<S.Element>, S, B> where S.Element == B.Element { BinaryOp.Ar(lhs: stream, rhs: bounds) }
@inlinable public func folding<S: Stream>(_ stream: S, bounds: S.Element) -> BinaryOp.ScalarHe<FoldOp<S.Element>, S> { BinaryOp.ScalarHe(stream: stream, scalar: bounds, scalarIsLHS: false) }
@inlinable public func folding<S: Stream, Sig: Signal>(_ stream: S, bounds: Sig) -> BinaryOp.Kr<FoldOp<S.Element>, S, Sig> where Sig.Element == S.Element { BinaryOp.Kr(stream: stream, control: bounds, controlCount: 1, scalarIsLHS: false) { (0, $0) } }

@inlinable public func folding<S: Stream, B: Stream>(_ stream: S, sup: B) -> BinaryOp.Ar<FoldSupOp<S.Element>, S, B> where S.Element == B.Element { BinaryOp.Ar(lhs: stream, rhs: sup) }
@inlinable public func folding<S: Stream>(_ stream: S, sup: S.Element) -> BinaryOp.ScalarHe<FoldSupOp<S.Element>, S> { BinaryOp.ScalarHe(stream: stream, scalar: sup, scalarIsLHS: false) }

@inlinable public func folding<S: Stream, B: Stream>(_ stream: S, inf: B) -> BinaryOp.Ar<FoldInfOp<S.Element>, S, B> where S.Element == B.Element { BinaryOp.Ar(lhs: stream, rhs: inf) }
@inlinable public func folding<S: Stream>(_ stream: S, inf: S.Element) -> BinaryOp.ScalarHe<FoldInfOp<S.Element>, S> { BinaryOp.ScalarHe(stream: stream, scalar: inf, scalarIsLHS: false) }

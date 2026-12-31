//
//  Basic+Comparison.swift
//  MUTE.DSP — Sample-by-Sample Comparison Operators (`>`, `<`, `>=`, `<=`) -> `0` or `1`
//

import Foundation
import Signal

public enum GTOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs[i] > rhs[i] ? 1 : .zero }
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs[i] > rhs ? 1 : .zero }
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs > rhs[i] ? 1 : .zero }
	}
}

public enum LTOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs[i] < rhs[i] ? 1 : .zero }
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs[i] < rhs ? 1 : .zero }
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs < rhs[i] ? 1 : .zero }
	}
}

public enum GEOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs[i] >= rhs[i] ? 1 : .zero }
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs[i] >= rhs ? 1 : .zero }
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs >= rhs[i] ? 1 : .zero }
	}
}

public enum LEOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs[i] <= rhs[i] ? 1 : .zero }
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs[i] <= rhs ? 1 : .zero }
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		for i in 0..<count { out[i] = lhs <= rhs[i] ? 1 : .zero }
	}
}

@inlinable public func > <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<GTOp<L.Element>, L, R> where L.Element == R.Element { BinaryOp.Ar(lhs: lhs, rhs: rhs) }
@inlinable public func > <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<GTOp<S.Element>, S> { BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false) }
@inlinable public func > <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<GTOp<S.Element>, S, Sig> where Sig.Element == S.Element { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0) } }
@inlinable public func > <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<GTOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: lhs.count, scalarIsLHS: false) { $0 } }

@inlinable public func < <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<LTOp<L.Element>, L, R> where L.Element == R.Element { BinaryOp.Ar(lhs: lhs, rhs: rhs) }
@inlinable public func < <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<LTOp<S.Element>, S> { BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false) }
@inlinable public func < <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<LTOp<S.Element>, S, Sig> where Sig.Element == S.Element { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0) } }
@inlinable public func < <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<LTOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: lhs.count, scalarIsLHS: false) { $0 } }

@inlinable public func >= <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<GEOp<L.Element>, L, R> where L.Element == R.Element { BinaryOp.Ar(lhs: lhs, rhs: rhs) }
@inlinable public func >= <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<GEOp<S.Element>, S> { BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false) }
@inlinable public func >= <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<GEOp<S.Element>, S, Sig> where Sig.Element == S.Element { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0) } }
@inlinable public func >= <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<GEOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: lhs.count, scalarIsLHS: false) { $0 } }

@inlinable public func <= <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<LEOp<L.Element>, L, R> where L.Element == R.Element { BinaryOp.Ar(lhs: lhs, rhs: rhs) }
@inlinable public func <= <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<LEOp<S.Element>, S> { BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false) }
@inlinable public func <= <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<LEOp<S.Element>, S, Sig> where Sig.Element == S.Element { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0) } }
@inlinable public func <= <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<LEOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: lhs.count, scalarIsLHS: false) { $0 } }

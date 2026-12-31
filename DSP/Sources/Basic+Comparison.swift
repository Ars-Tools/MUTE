//
//  Basic+Comparison.swift
//  MUTE.DSP — SIMD Comparison Operators (`>`, `<`, `>=`, `<=`, `==`, `!=`) -> `0` or `1` (`MUSE.AltVec`)
//

import Foundation
import Signal

public enum GTOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareGT(lhs: lhs, inc: 1, rhs: rhs, inc: 1, out: out, inc: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareGT(lhs: lhs, inc: 1, scalar: rhs, out: out, inc: 1, length: count)
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareLT(lhs: rhs, inc: 1, scalar: lhs, out: out, inc: 1, length: count)
	}
}

public enum LTOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareLT(lhs: lhs, inc: 1, rhs: rhs, inc: 1, out: out, inc: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareLT(lhs: lhs, inc: 1, scalar: rhs, out: out, inc: 1, length: count)
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareGT(lhs: rhs, inc: 1, scalar: lhs, out: out, inc: 1, length: count)
	}
}

public enum GEOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareGE(lhs: lhs, inc: 1, rhs: rhs, inc: 1, out: out, inc: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareGE(lhs: lhs, inc: 1, scalar: rhs, out: out, inc: 1, length: count)
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareLE(lhs: rhs, inc: 1, scalar: lhs, out: out, inc: 1, length: count)
	}
}

public enum LEOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareLE(lhs: lhs, inc: 1, rhs: rhs, inc: 1, out: out, inc: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareLE(lhs: lhs, inc: 1, scalar: rhs, out: out, inc: 1, length: count)
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareGE(lhs: rhs, inc: 1, scalar: lhs, out: out, inc: 1, length: count)
	}
}

public enum EQOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareEQ(lhs: lhs, inc: 1, rhs: rhs, inc: 1, out: out, inc: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareEQ(lhs: lhs, inc: 1, scalar: rhs, out: out, inc: 1, length: count)
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareEQ(lhs: rhs, inc: 1, scalar: lhs, out: out, inc: 1, length: count)
	}
}

public enum NEOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareNE(lhs: lhs, inc: 1, rhs: rhs, inc: 1, out: out, inc: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareNE(lhs: lhs, inc: 1, scalar: rhs, out: out, inc: 1, length: count)
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.CompareNE(lhs: rhs, inc: 1, scalar: lhs, out: out, inc: 1, length: count)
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

@inlinable public func == <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<EQOp<L.Element>, L, R> where L.Element == R.Element { BinaryOp.Ar(lhs: lhs, rhs: rhs) }
@inlinable public func == <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<EQOp<S.Element>, S> { BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false) }
@inlinable public func != <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<NEOp<L.Element>, L, R> where L.Element == R.Element { BinaryOp.Ar(lhs: lhs, rhs: rhs) }
@inlinable public func != <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<NEOp<S.Element>, S> { BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false) }

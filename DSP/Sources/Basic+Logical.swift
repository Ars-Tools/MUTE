//
//  Basic+Logical.swift
//  MUTE.DSP — Sample-by-Sample Logical Operators (`!`, `||`, `&&`, `^`) (`MUSE.AltVec.Logical*`)
//

import Foundation
import Signal

public enum NotOp<Element: DSPScalar>: UnaryKernelOp {
	@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
		Element.LogicalNot(x: x, inc: 1, out: y, inc: 1, length: count)
	}
}

public enum OrOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.LogicalOr(lhs: lhs, inc: 1, rhs: rhs, inc: 1, out: out, inc: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		withUnsafePointer(to: rhs) { rPtr in
			Element.LogicalOr(lhs: lhs, inc: 1, rhs: rPtr, inc: 0, out: out, inc: 1, length: count)
		}
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		applyVS(lhs: rhs, rhs: lhs, into: out, count: count)
	}
}

public enum AndOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { 1 }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.LogicalAnd(lhs: lhs, inc: 1, rhs: rhs, inc: 1, out: out, inc: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		withUnsafePointer(to: rhs) { rPtr in
			Element.LogicalAnd(lhs: lhs, inc: 1, rhs: rPtr, inc: 0, out: out, inc: 1, length: count)
		}
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		applyVS(lhs: rhs, rhs: lhs, into: out, count: count)
	}
}

public enum XorOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		Element.LogicalXor(lhs: lhs, inc: 1, rhs: rhs, inc: 1, out: out, inc: 1, length: count)
	}
	@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
		withUnsafePointer(to: rhs) { rPtr in
			Element.LogicalXor(lhs: lhs, inc: 1, rhs: rPtr, inc: 0, out: out, inc: 1, length: count)
		}
	}
	@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
		applyVS(lhs: rhs, rhs: lhs, into: out, count: count)
	}
}

@inlinable public prefix func ! <S: Stream>(x: S) -> UnaryOp.He<NotOp<S.Element>, S> { UnaryOp.He(operand: x) }

@inlinable public func || <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<OrOp<L.Element>, L, R> where L.Element == R.Element { BinaryOp.Ar(lhs: lhs, rhs: rhs) }
@inlinable public func || <S: Stream>(lhs: S, rhs: Bool) -> BinaryOp.ScalarHe<OrOp<S.Element>, S> { BinaryOp.ScalarHe(stream: lhs, scalar: rhs ? 1 : .zero, scalarIsLHS: false) }
@inlinable public func || <S: Stream>(lhs: Bool, rhs: S) -> BinaryOp.ScalarHe<OrOp<S.Element>, S> { BinaryOp.ScalarHe(stream: rhs, scalar: lhs ? 1 : .zero, scalarIsLHS: true) }
@inlinable public func || <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<OrOp<S.Element>, S, Sig> where Sig.Element == Bool { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0 ? 1 : .zero) } }

@inlinable public func && <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<AndOp<L.Element>, L, R> where L.Element == R.Element { BinaryOp.Ar(lhs: lhs, rhs: rhs) }
@inlinable public func && <S: Stream>(lhs: S, rhs: Bool) -> BinaryOp.ScalarHe<AndOp<S.Element>, S> { BinaryOp.ScalarHe(stream: lhs, scalar: rhs ? 1 : .zero, scalarIsLHS: false) }
@inlinable public func && <S: Stream>(lhs: Bool, rhs: S) -> BinaryOp.ScalarHe<AndOp<S.Element>, S> { BinaryOp.ScalarHe(stream: rhs, scalar: lhs ? 1 : .zero, scalarIsLHS: true) }
@inlinable public func && <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<AndOp<S.Element>, S, Sig> where Sig.Element == Bool { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0 ? 1 : .zero) } }

@inlinable public func ^ <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<XorOp<L.Element>, L, R> where L.Element == R.Element { BinaryOp.Ar(lhs: lhs, rhs: rhs) }
@inlinable public func ^ <S: Stream>(lhs: S, rhs: Bool) -> BinaryOp.ScalarHe<XorOp<S.Element>, S> { BinaryOp.ScalarHe(stream: lhs, scalar: rhs ? 1 : .zero, scalarIsLHS: false) }
@inlinable public func ^ <S: Stream>(lhs: Bool, rhs: S) -> BinaryOp.ScalarHe<XorOp<S.Element>, S> { BinaryOp.ScalarHe(stream: rhs, scalar: lhs ? 1 : .zero, scalarIsLHS: true) }
@inlinable public func ^ <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<XorOp<S.Element>, S, Sig> where Sig.Element == Bool { BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0 ? 1 : .zero) } }

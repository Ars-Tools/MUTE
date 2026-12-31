//
//  Basic+Arithmetic.swift
//  MUTE.DSP — Generic Arithmetic Operators (`-`, `+`, `-`, `*`, `/`) Over `Float32` & `Float64`
//

import Foundation
import Signal

// MARK: - Kernel Operation Descriptors (`He` / `Ar` / `Kr`)

public enum NegOp<Element: DSPScalar>: UnaryKernelOp {
	@inlinable @inline(__always)
	public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		Element.Neg(x: x, inc: 1, y: y, inc: 1, length: count)
	}
}

public enum AddOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable @inline(__always) public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Add(x: lhs, inc: 1, y: rhs, inc: 1, z: out, inc: 1, length: count) }
	@inlinable @inline(__always) public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Add(x: lhs, inc: 1, scalar: rhs, z: out, inc: 1, length: count) }
	@inlinable @inline(__always) public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Add(x: rhs, inc: 1, scalar: lhs, z: out, inc: 1, length: count) }
}

public enum SubOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { .zero }
	@inlinable @inline(__always) public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Sub(x: lhs, inc: 1, y: rhs, inc: 1, z: out, inc: 1, length: count) }
	@inlinable @inline(__always) public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Sub(x: lhs, inc: 1, scalar: rhs, z: out, inc: 1, length: count) }
	@inlinable @inline(__always) public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Sub(scalar: lhs, y: rhs, inc: 1, z: out, inc: 1, length: count) }
}

public enum MulOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { 1 }
	@inlinable @inline(__always) public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Mul(x: lhs, inc: 1, y: rhs, inc: 1, z: out, inc: 1, length: count) }
	@inlinable @inline(__always) public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Scale(x: lhs, inc: 1, y: rhs, z: out, inc: 1, length: count) }
	@inlinable @inline(__always) public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Scale(x: rhs, inc: 1, y: lhs, z: out, inc: 1, length: count) }
}

public enum DivOp<Element: DSPScalar>: BinaryKernelOp {
	@inlinable public static var defaultScalar: Element { 1 }
	@inlinable @inline(__always) public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Div(x: lhs, inc: 1, y: rhs, inc: 1, z: out, inc: 1, length: count) }
	@inlinable @inline(__always) public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Div(x: lhs, inc: 1, scalar: rhs, z: out, inc: 1, length: count) }
	@inlinable @inline(__always) public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) { guard count > 0 else { return }; Element.Div(scalar: lhs, y: rhs, inc: 1, z: out, inc: 1, length: count) }
}

// MARK: - Prefix Negation (`He`)

@inlinable
public prefix func - <S: Stream>(source: S) -> UnaryOp.He<NegOp<S.Element>, S> {
	UnaryOp.He(operand: source)
}

// MARK: - Addition (`+`)

@inlinable
public func + <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<AddOp<L.Element>, L, R> where L.Element == R.Element {
	BinaryOp.Ar(lhs: lhs, rhs: rhs)
}

@inlinable
public func + <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<AddOp<S.Element>, S> {
	BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false)
}

@inlinable
public func + <S: Stream>(lhs: S.Element, rhs: S) -> BinaryOp.ScalarHe<AddOp<S.Element>, S> {
	BinaryOp.ScalarHe(stream: rhs, scalar: lhs, scalarIsLHS: true)
}

@inlinable
public func + <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<AddOp<S.Element>, S, Sig> where Sig.Element == S.Element {
	BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0) }
}

@inlinable
public func + <S: Stream, Sig: Signal>(lhs: Sig, rhs: S) -> BinaryOp.Kr<AddOp<S.Element>, S, Sig> where Sig.Element == S.Element {
	BinaryOp.Kr(stream: rhs, control: lhs, controlCount: 1, scalarIsLHS: true) { (0, $0) }
}

@inlinable
public func + <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<AddOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) {
	BinaryOp.Kr(stream: lhs, control: rhs, controlCount: lhs.count, scalarIsLHS: false) { $0 }
}

@inlinable
public func + <S: Stream, Sig: Signal>(lhs: Sig, rhs: S) -> BinaryOp.Kr<AddOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) {
	BinaryOp.Kr(stream: rhs, control: lhs, controlCount: rhs.count, scalarIsLHS: true) { $0 }
}

@inlinable
public func + <S: Stream, C: Collection>(lhs: S, rhs: C) -> BinaryOp.Kr<AddOp<S.Element>, S, SequenceSignal<Array<(Int, S.Element)>>>
where C.Element == S.Element, C: Sendable {
	BinaryOp.Kr(stream: lhs, control: rhs.indexedSignal(), controlCount: rhs.count, scalarIsLHS: false) { $0 }
}

@inlinable
public func + <S: Stream, C: Collection>(lhs: C, rhs: S) -> BinaryOp.Kr<AddOp<S.Element>, S, SequenceSignal<Array<(Int, S.Element)>>>
where C.Element == S.Element, C: Sendable {
	BinaryOp.Kr(stream: rhs, control: lhs.indexedSignal(), controlCount: lhs.count, scalarIsLHS: true) { $0 }
}

// MARK: - Subtraction (`-`)

@inlinable
public func - <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<SubOp<L.Element>, L, R> where L.Element == R.Element {
	BinaryOp.Ar(lhs: lhs, rhs: rhs)
}

@inlinable
public func - <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<SubOp<S.Element>, S> {
	BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false)
}

@inlinable
public func - <S: Stream>(lhs: S.Element, rhs: S) -> BinaryOp.ScalarHe<SubOp<S.Element>, S> {
	BinaryOp.ScalarHe(stream: rhs, scalar: lhs, scalarIsLHS: true)
}

@inlinable
public func - <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<SubOp<S.Element>, S, Sig> where Sig.Element == S.Element {
	BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0) }
}

@inlinable
public func - <S: Stream, Sig: Signal>(lhs: Sig, rhs: S) -> BinaryOp.Kr<SubOp<S.Element>, S, Sig> where Sig.Element == S.Element {
	BinaryOp.Kr(stream: rhs, control: lhs, controlCount: 1, scalarIsLHS: true) { (0, $0) }
}

@inlinable
public func - <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<SubOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) {
	BinaryOp.Kr(stream: lhs, control: rhs, controlCount: lhs.count, scalarIsLHS: false) { $0 }
}

@inlinable
public func - <S: Stream, Sig: Signal>(lhs: Sig, rhs: S) -> BinaryOp.Kr<SubOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) {
	BinaryOp.Kr(stream: rhs, control: lhs, controlCount: rhs.count, scalarIsLHS: true) { $0 }
}

@inlinable
public func - <S: Stream, C: Collection>(lhs: S, rhs: C) -> BinaryOp.Kr<SubOp<S.Element>, S, SequenceSignal<Array<(Int, S.Element)>>>
where C.Element == S.Element, C: Sendable {
	BinaryOp.Kr(stream: lhs, control: rhs.indexedSignal(), controlCount: rhs.count, scalarIsLHS: false) { $0 }
}

@inlinable
public func - <S: Stream, C: Collection>(lhs: C, rhs: S) -> BinaryOp.Kr<SubOp<S.Element>, S, SequenceSignal<Array<(Int, S.Element)>>>
where C.Element == S.Element, C: Sendable {
	BinaryOp.Kr(stream: rhs, control: lhs.indexedSignal(), controlCount: lhs.count, scalarIsLHS: true) { $0 }
}

// MARK: - Multiplication (`*`)

@inlinable
public func * <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<MulOp<L.Element>, L, R> where L.Element == R.Element {
	BinaryOp.Ar(lhs: lhs, rhs: rhs)
}

@inlinable
public func * <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<MulOp<S.Element>, S> {
	BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false)
}

@inlinable
public func * <S: Stream>(lhs: S.Element, rhs: S) -> BinaryOp.ScalarHe<MulOp<S.Element>, S> {
	BinaryOp.ScalarHe(stream: rhs, scalar: lhs, scalarIsLHS: true)
}

@inlinable
public func * <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<MulOp<S.Element>, S, Sig> where Sig.Element == S.Element {
	BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0) }
}

@inlinable
public func * <S: Stream, Sig: Signal>(lhs: Sig, rhs: S) -> BinaryOp.Kr<MulOp<S.Element>, S, Sig> where Sig.Element == S.Element {
	BinaryOp.Kr(stream: rhs, control: lhs, controlCount: 1, scalarIsLHS: true) { (0, $0) }
}

@inlinable
public func * <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<MulOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) {
	BinaryOp.Kr(stream: lhs, control: rhs, controlCount: lhs.count, scalarIsLHS: false) { $0 }
}

@inlinable
public func * <S: Stream, Sig: Signal>(lhs: Sig, rhs: S) -> BinaryOp.Kr<MulOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) {
	BinaryOp.Kr(stream: rhs, control: lhs, controlCount: rhs.count, scalarIsLHS: true) { $0 }
}

@inlinable
public func * <S: Stream, C: Collection>(lhs: S, rhs: C) -> BinaryOp.Kr<MulOp<S.Element>, S, SequenceSignal<Array<(Int, S.Element)>>>
where C.Element == S.Element, C: Sendable {
	BinaryOp.Kr(stream: lhs, control: rhs.indexedSignal(), controlCount: rhs.count, scalarIsLHS: false) { $0 }
}

@inlinable
public func * <S: Stream, C: Collection>(lhs: C, rhs: S) -> BinaryOp.Kr<MulOp<S.Element>, S, SequenceSignal<Array<(Int, S.Element)>>>
where C.Element == S.Element, C: Sendable {
	BinaryOp.Kr(stream: rhs, control: lhs.indexedSignal(), controlCount: lhs.count, scalarIsLHS: true) { $0 }
}

// MARK: - Division (`/`)

@inlinable
public func / <L: Stream, R: Stream>(lhs: L, rhs: R) -> BinaryOp.Ar<DivOp<L.Element>, L, R> where L.Element == R.Element {
	BinaryOp.Ar(lhs: lhs, rhs: rhs)
}

@inlinable
public func / <S: Stream>(lhs: S, rhs: S.Element) -> BinaryOp.ScalarHe<DivOp<S.Element>, S> {
	BinaryOp.ScalarHe(stream: lhs, scalar: rhs, scalarIsLHS: false)
}

@inlinable
public func / <S: Stream>(lhs: S.Element, rhs: S) -> BinaryOp.ScalarHe<DivOp<S.Element>, S> {
	BinaryOp.ScalarHe(stream: rhs, scalar: lhs, scalarIsLHS: true)
}

@inlinable
public func / <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<DivOp<S.Element>, S, Sig> where Sig.Element == S.Element {
	BinaryOp.Kr(stream: lhs, control: rhs, controlCount: 1, scalarIsLHS: false) { (0, $0) }
}

@inlinable
public func / <S: Stream, Sig: Signal>(lhs: Sig, rhs: S) -> BinaryOp.Kr<DivOp<S.Element>, S, Sig> where Sig.Element == S.Element {
	BinaryOp.Kr(stream: rhs, control: lhs, controlCount: 1, scalarIsLHS: true) { (0, $0) }
}

@inlinable
public func / <S: Stream, Sig: Signal>(lhs: S, rhs: Sig) -> BinaryOp.Kr<DivOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) {
	BinaryOp.Kr(stream: lhs, control: rhs, controlCount: lhs.count, scalarIsLHS: false) { $0 }
}

@inlinable
public func / <S: Stream, Sig: Signal>(lhs: Sig, rhs: S) -> BinaryOp.Kr<DivOp<S.Element>, S, Sig> where Sig.Element == (Int, S.Element) {
	BinaryOp.Kr(stream: rhs, control: lhs, controlCount: rhs.count, scalarIsLHS: true) { $0 }
}

@inlinable
public func / <S: Stream, C: Collection>(lhs: S, rhs: C) -> BinaryOp.Kr<DivOp<S.Element>, S, SequenceSignal<Array<(Int, S.Element)>>>
where C.Element == S.Element, C: Sendable {
	BinaryOp.Kr(stream: lhs, control: rhs.indexedSignal(), controlCount: rhs.count, scalarIsLHS: false) { $0 }
}

@inlinable
public func / <S: Stream, C: Collection>(lhs: C, rhs: S) -> BinaryOp.Kr<DivOp<S.Element>, S, SequenceSignal<Array<(Int, S.Element)>>>
where C.Element == S.Element, C: Sendable {
	BinaryOp.Kr(stream: rhs, control: lhs.indexedSignal(), controlCount: lhs.count, scalarIsLHS: true) { $0 }
}

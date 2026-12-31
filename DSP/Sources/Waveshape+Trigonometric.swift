//
//  Waveshape+Trigonometric.swift
//  MUTE.DSP — Elementary Trigonometric & Hyperbolic Waveshapers (`He` & `Ar`) + `Tanh` PipeStage
//

import Foundation

public enum WaveshapeTrig {
	public enum SinOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvSin(x, into: y, count: count) } }
	public enum CosOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvCos(x, into: y, count: count) } }
	public enum TanOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvTan(x, into: y, count: count) } }
	public enum SinPiOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvSinPi(x, into: y, count: count) } }
	public enum CosPiOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvCosPi(x, into: y, count: count) } }
	public enum TanPiOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvTanPi(x, into: y, count: count) } }
	public enum SinhOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvSinh(x, into: y, count: count) } }
	public enum CoshOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvCosh(x, into: y, count: count) } }
	public enum TanhOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvTanh(x, into: y, count: count) } }
	public enum AsinOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvAsin(x, into: y, count: count) } }
	public enum AcosOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvAcos(x, into: y, count: count) } }
	public enum AtanOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvAtan(x, into: y, count: count) } }
	public enum AsinhOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvAsinh(x, into: y, count: count) } }
	public enum AcoshOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvAcosh(x, into: y, count: count) } }
	public enum AtanhOp<Element: DSPScalar>: UnaryKernelOp { @inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) { Element.vvAtanh(x, into: y, count: count) } }

	public enum Atan2Op<Element: DSPScalar>: BinaryKernelOp {
		@inlinable public static var defaultScalar: Element { 1 }
		@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) { Element.vvAtan2(y: lhs, x: rhs, into: out, count: count) }
		@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
			for i in 0..<count { out[i] = Element(Foundation.atan2(lhs[i].float64Value, rhs.float64Value)) }
		}
		@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
			for i in 0..<count { out[i] = Element(Foundation.atan2(lhs.float64Value, rhs[i].float64Value)) }
		}
	}
}

@inlinable public func sin<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.SinOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func cos<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.CosOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func tan<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.TanOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func sinπ<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.SinPiOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func cosπ<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.CosPiOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func tanπ<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.TanPiOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func sinh<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.SinhOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func cosh<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.CoshOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func tanh<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.TanhOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func asin<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.AsinOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func acos<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.AcosOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func atan<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.AtanOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func asinh<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.AsinhOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func acosh<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.AcoshOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func atanh<S: Stream>(_ x: S) -> UnaryOp.He<WaveshapeTrig.AtanhOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func atan2<Y: Stream, X: Stream>(_ y: Y, _ x: X) -> BinaryOp.Ar<WaveshapeTrig.Atan2Op<Y.Element>, Y, X> where Y.Element == X.Element { BinaryOp.Ar(lhs: y, rhs: x) }

/// `@PipeBuilder` stage applying `tanh(input)` with the exact same `UnaryOp.He<TanhOp, Input>` AST type.
public struct Tanh<Input: Stream>: PipeStage {
	public typealias Output = UnaryOp.He<WaveshapeTrig.TanhOp<Input.Element>, Input>
	@inlinable public init() {}
	@inlinable @inline(__always) public func apply(to input: Input) -> Output { tanh(input) }
}

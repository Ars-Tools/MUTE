//
//  Waveshape+Sign.swift
//  MUTE.DSP — Magnitude & Sign Waveshapers (`abs`, `nabs`, `copysign`)
//

import Foundation

public enum SignOps {
	public enum AbsOp<Element: DSPScalar>: UnaryKernelOp {
		@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
			Element.vAbs(x, into: y, count: count)
		}
	}

	public enum NabsOp<Element: DSPScalar>: UnaryKernelOp {
		@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
			Element.vNabs(x, into: y, count: count)
		}
	}

	public enum CopysignOp<Element: DSPScalar>: BinaryKernelOp {
		@inlinable public static var defaultScalar: Element { 1 }
		@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
			Element.vvCopysign(mag: lhs, sign: rhs, into: out, count: count)
		}
		@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
			if rhs < .zero { Element.vNabs(lhs, into: out, count: count) } else { Element.vAbs(lhs, into: out, count: count) }
		}
		@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
			let m = Swift.abs(lhs)
			for i in 0..<count { out[i] = rhs[i] < .zero ? -m : m }
		}
	}
}

@inlinable public func abs<S: Stream>(_ x: S) -> UnaryOp.He<SignOps.AbsOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func nabs<S: Stream>(_ x: S) -> UnaryOp.He<SignOps.NabsOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func copysign<M: Stream, S: Stream>(magnitudes: M, signs: S) -> BinaryOp.Ar<SignOps.CopysignOp<M.Element>, M, S> where M.Element == S.Element {
	BinaryOp.Ar(lhs: magnitudes, rhs: signs)
}

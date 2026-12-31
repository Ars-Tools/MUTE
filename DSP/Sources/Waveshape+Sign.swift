//
//  Waveshape+Sign.swift
//  MUTE.DSP — Magnitude & Sign Waveshapers (`abs`, `nabs`, `copysign`)
//

import Foundation

public enum SignOps {
	public enum AbsOp<Element: DSPScalar>: UnaryKernelOp {
		@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.Abs(x: x, inc: 1, y: y, inc: 1, length: count)
		}
	}

	public enum NabsOp<Element: DSPScalar>: UnaryKernelOp {
		@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.Nabs(x: x, inc: 1, y: y, inc: 1, length: count)
		}
	}

	public enum CopysignOp<Element: DSPScalar>: BinaryKernelOp {
		@inlinable public static var defaultScalar: Element { 1 }
		@inlinable public static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.copysign(lhs, 1, rhs, 1, out, 1, count)
		}
		@inlinable public static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			if rhs < .zero {
				Element.Nabs(x: lhs, inc: 1, y: out, inc: 1, length: count)
			} else {
				Element.Abs(x: lhs, inc: 1, y: out, inc: 1, length: count)
			}
		}
		@inlinable public static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			KSPDispatch.copysignSV(mag: lhs, signs: rhs, y: out, length: count)
		}
	}
}

@inlinable public func abs<S: Stream>(_ x: S) -> UnaryOp.He<SignOps.AbsOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func nabs<S: Stream>(_ x: S) -> UnaryOp.He<SignOps.NabsOp<S.Element>, S> { UnaryOp.He(operand: x) }
@inlinable public func copysign<M: Stream, S: Stream>(magnitudes: M, signs: S) -> BinaryOp.Ar<SignOps.CopysignOp<M.Element>, M, S> where M.Element == S.Element {
	BinaryOp.Ar(lhs: magnitudes, rhs: signs)
}

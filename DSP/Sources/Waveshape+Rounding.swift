//
//  Waveshape+Rounding.swift
//  MUTE.DSP — Quantization & Unit-Wrap Waveshapers (`floor`, `round`, `ceil`, `wrap`) (`He`)
//

import Foundation

public enum RoundingOps {
	public enum FloorOp<Element: DSPScalar>: UnaryKernelOp {
		@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.floor(x, 1, y, 1, count)
		}
	}

	public enum RoundOp<Element: DSPScalar>: UnaryKernelOp {
		@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.round(x, 1, y, 1, count)
		}
	}

	public enum CeilOp<Element: DSPScalar>: UnaryKernelOp {
		@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
			guard count > 0 else { return }
			Element.ceil(x, 1, y, 1, count)
		}
	}

	public enum WrapOp<Element: DSPScalar>: UnaryKernelOp {
		@inlinable public static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int) {
			for i in 0..<count {
				let v = x[i].float64
				y[i] = Element(v - v.rounded(.down))
			}
		}
	}
}

@inlinable public func floor<S: Stream>(_ stream: S) -> UnaryOp.He<RoundingOps.FloorOp<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func round<S: Stream>(_ stream: S) -> UnaryOp.He<RoundingOps.RoundOp<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func ceil<S: Stream>(_ stream: S) -> UnaryOp.He<RoundingOps.CeilOp<S.Element>, S> { UnaryOp.He(operand: stream) }
@inlinable public func wrap<S: Stream>(_ stream: S) -> UnaryOp.He<RoundingOps.WrapOp<S.Element>, S> { UnaryOp.He(operand: stream) }

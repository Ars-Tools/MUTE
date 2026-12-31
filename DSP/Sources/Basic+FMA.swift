//
//  Basic+FMA.swift
//  MUTE.DSP — Generic Fused Multiply-Add (`fma(x, y, z) = x * y + z`)
//

import Foundation
import Signal

public enum FMAOp<Element: DSPScalar>: TernaryKernelOp {
	@inlinable public static var defaultY: Element { 1 }
	@inlinable public static var defaultZ: Element { .zero }

	@inlinable @inline(__always)
	public static func applyVVV(x: UnsafePointer<Element>, y: UnsafePointer<Element>, z: UnsafePointer<Element>, into w: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		Element.FMA(x: x, inc: 1, y: y, inc: 1, z: z, inc: 1, w: w, inc: 1, length: count)
	}

	@inlinable @inline(__always)
	public static func applyVVS(x: UnsafePointer<Element>, y: UnsafePointer<Element>, z: Element, into w: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		Element.FMA(x: x, inc: 1, y: y, inc: 1, scalarZ: z, w: w, inc: 1, length: count)
	}

	@inlinable @inline(__always)
	public static func applyVSV(x: UnsafePointer<Element>, y: Element, z: UnsafePointer<Element>, into w: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		Element.FMA(x: x, inc: 1, scalarY: y, z: z, inc: 1, w: w, inc: 1, length: count)
	}

	@inlinable @inline(__always)
	public static func applyVSS(x: UnsafePointer<Element>, y: Element, z: Element, into w: UnsafeMutablePointer<Element>, count: Int) {
		guard count > 0 else { return }
		Element.FMA(x: x, inc: 1, scalarY: y, scalarZ: z, w: w, inc: 1, length: count)
	}
}

@inlinable
public func fma<X: Stream, Y: Stream, Z: Stream>(_ x: X, _ y: Y, _ z: Z) -> TernaryOp.Ar<FMAOp<X.Element>, X, Y, Z>
where X.Element == Y.Element, Y.Element == Z.Element {
	TernaryOp.Ar(x: x, y: y, z: z)
}

@inlinable
public func fma<X: Stream>(_ x: X, _ y: X.Element, _ z: X.Element) -> TernaryOp.KrSS<FMAOp<X.Element>, X, JustSignal<X.Element>, JustSignal<X.Element>> {
	TernaryOp.KrSS(x: x, y: JustSignal(y), yCount: 1, extractY: { (0, $0) }, z: JustSignal(z), zCount: 1, extractZ: { (0, $0) })
}

@inlinable
public func fma<X: Stream, Z: Stream>(_ x: X, _ y: X.Element, _ z: Z) -> TernaryOp.KrAS<FMAOp<X.Element>, X, Z, JustSignal<X.Element>>
where X.Element == Z.Element {
	TernaryOp.KrAS(x: x, other: z, signal: JustSignal(y), signalCount: 1, yIsSignal: true) { (0, $0) }
}

@inlinable
public func fma<X: Stream, Y: Stream>(_ x: X, _ y: Y, _ z: X.Element) -> TernaryOp.KrAS<FMAOp<X.Element>, X, Y, JustSignal<X.Element>>
where X.Element == Y.Element {
	TernaryOp.KrAS(x: x, other: y, signal: JustSignal(z), signalCount: 1, yIsSignal: false) { (0, $0) }
}

@inlinable
public func fma<X: Stream, YSig: Signal, Z: Stream>(_ x: X, _ y: YSig, _ z: Z) -> TernaryOp.KrAS<FMAOp<X.Element>, X, Z, YSig>
where X.Element == Z.Element, YSig.Element == X.Element {
	TernaryOp.KrAS(x: x, other: z, signal: y, signalCount: 1, yIsSignal: true) { (0, $0) }
}

@inlinable
public func fma<X: Stream, YSig: Signal, Z: Stream>(_ x: X, _ y: YSig, _ z: Z) -> TernaryOp.KrAS<FMAOp<X.Element>, X, Z, YSig>
where X.Element == Z.Element, YSig.Element == (Int, X.Element) {
	TernaryOp.KrAS(x: x, other: z, signal: y, signalCount: max(x.count, z.count), yIsSignal: true) { $0 }
}

@inlinable
public func fma<X: Stream, Y: Stream, ZSig: Signal>(_ x: X, _ y: Y, _ z: ZSig) -> TernaryOp.KrAS<FMAOp<X.Element>, X, Y, ZSig>
where X.Element == Y.Element, ZSig.Element == X.Element {
	TernaryOp.KrAS(x: x, other: y, signal: z, signalCount: 1, yIsSignal: false) { (0, $0) }
}

@inlinable
public func fma<X: Stream, Y: Stream, ZSig: Signal>(_ x: X, _ y: Y, _ z: ZSig) -> TernaryOp.KrAS<FMAOp<X.Element>, X, Y, ZSig>
where X.Element == Y.Element, ZSig.Element == (Int, X.Element) {
	TernaryOp.KrAS(x: x, other: y, signal: z, signalCount: max(x.count, y.count), yIsSignal: false) { $0 }
}

@inlinable
public func fma<X: Stream, YSig: Signal>(_ x: X, _ y: YSig, _ z: X.Element) -> TernaryOp.KrSS<FMAOp<X.Element>, X, YSig, JustSignal<X.Element>>
where YSig.Element == X.Element {
	TernaryOp.KrSS(x: x, y: y, yCount: 1, extractY: { (0, $0) }, z: JustSignal(z), zCount: 1, extractZ: { (0, $0) })
}

@inlinable
public func fma<X: Stream, ZSig: Signal>(_ x: X, _ y: X.Element, _ z: ZSig) -> TernaryOp.KrSS<FMAOp<X.Element>, X, JustSignal<X.Element>, ZSig>
where ZSig.Element == X.Element {
	TernaryOp.KrSS(x: x, y: JustSignal(y), yCount: 1, extractY: { (0, $0) }, z: z, zCount: 1, extractZ: { (0, $0) })
}

@inlinable
public func fma<X: Stream, YSig: Signal, ZSig: Signal>(_ x: X, _ y: YSig, _ z: ZSig) -> TernaryOp.KrSS<FMAOp<X.Element>, X, YSig, ZSig>
where YSig.Element == X.Element, ZSig.Element == X.Element {
	TernaryOp.KrSS(x: x, y: y, yCount: 1, extractY: { (0, $0) }, z: z, zCount: 1, extractZ: { (0, $0) })
}

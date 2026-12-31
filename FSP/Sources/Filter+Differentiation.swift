//
//  Filter+Differentiation.swift
//  MUTE.FSP — Discrete-Time Differentiation (`∂` & `Δₜ`)
//

import Auxiliary
import CoreMedia
import DSP
import KSP

prefix operator ∂

public prefix func ∂ <S: DSP.Stream>(x: S) -> some DSP.Stream<S.Element> {
	filter(x, sos: Model.Cascade.Rn.Section.raw(b: SIMD3<Float64>(1, -1, 0), a: SIMD3<Float64>(1, 0, 0)))
}

public enum Differentiation {
	public struct Ar<Operand: DSP.Stream, Reset: DSP.Stream>: DSP.Stream, _GraphRewrite
	where Operand.Element == Reset.Element {
		public typealias Element = Operand.Element
		public let operand: Operand
		public let reset: Reset

		public init(operand: Operand, reset: Reset) {
			self.operand = operand
			self.reset = reset
		}

		@inlinable
		public var count: Int { fspPreviewBroadcast(operand.count, reset.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try operand(sampleRate: sampleRate, capacity: capacity)
			let yk = try reset(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let yc = yk.count
			let outCh = try strictBroadcast(lhs: xc, rhs: yc)

			let state = Autorelease.Memory(repeating: SIMD2<Float64>.zero, count: outCh)
			let elemBytes = align64((xc + yc) * capacity * MemoryLayout<Element>.stride)
			let f64Bytes = align64((xc + yc + outCh) * capacity * MemoryLayout<Float64>.stride)
			let totalScratch = elemBytes + f64Bytes
			let childWS = max(xk.workspaceByteCount, yk.workspaceByteCount)

			return DSP.Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + childWS
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let stPtr = state.start.assumingMemoryBound(to: SIMD2<Float64>.self)
				if ctx.flags.contains(.reset) {
					for ch in 0..<outCh { stPtr[ch] = .zero }
				}
				let subCtx = ctx.advancingWorkspace(by: totalScratch)
				let xBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: xc, frameCount: n, stride: n)
				let yBuf = PlanarMutableBuffer<Element>.fromWorkspace(
					ws,
					byteOffset: xc * capacity * MemoryLayout<Element>.stride,
					channelCount: yc,
					frameCount: n,
					stride: n
				)
				xk.render(subCtx, xBuf)
				yk.render(subCtx, yBuf)

				let xF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
				let yF64 = xF64.advanced(by: xc * n)
				let zF64 = yF64.advanced(by: yc * n)
				for ch in 0..<xc {
					let s = xBuf.channelPointer(ch)
					let d = xF64.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
				}
				for ch in 0..<yc {
					let s = yBuf.channelPointer(ch)
					let d = yF64.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
				}

				let xs = xc == 1 ? 0 : n
				let ys = yc == 1 ? 0 : n
				for ch in 0..<outCh {
					calculus_differentiation(
						xF64.advanced(by: ch * xs),
						yF64.advanced(by: ch * ys),
						zF64.advanced(by: ch * n),
						stPtr.advanced(by: ch),
						n
					)
					let dst = out.channelPointer(ch)
					let src = zF64.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(operand, into: &anchors)
			_collectStreamAnchors(reset, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				operand: _weakenStreamBackEdges(operand, targeting: ids),
				reset: _weakenStreamBackEdges(reset, targeting: ids)
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(operand, targeting: ids)
				|| _streamContainsDirectClassAnchor(reset, targeting: ids) {
				return Ar<AnyStream<Element>, AnyStream<Element>>(
					operand: _weakenChildErased(operand, targeting: ids),
					reset: _weakenChildErased(reset, targeting: ids)
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func Δₜ<X: DSP.Stream, R: DSP.Stream>(_ x: X, reset: R) -> Differentiation.Ar<X, R>
where X.Element == R.Element {
	Differentiation.Ar(operand: x, reset: reset)
}

public func Δₜ<X: DSP.Stream>(_ x: X) -> some DSP.Stream<X.Element> {
	Differentiation.Ar(operand: x, reset: φ(X.Element.self, count: 1))
}

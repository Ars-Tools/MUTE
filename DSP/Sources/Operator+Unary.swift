//
//  Operator+Unary.swift
//  MUTE.DSP — Immutable Generic Unary Operators (`He` Static & `Kr` Control-Rate)
//

import Foundation
import Signal

public protocol UnaryKernelOp<Element>: Sendable {
	associatedtype Element: DSPScalar
	static func apply(x: UnsafePointer<Element>, into y: UnsafeMutablePointer<Element>, count: Int)
}

public protocol UnaryParamKernelOp<Element, Parameter>: Sendable {
	associatedtype Element: DSPScalar
	associatedtype Parameter: Sendable
	static func apply(x: UnsafePointer<Element>, param: Parameter, into y: UnsafeMutablePointer<Element>, count: Int)
}

public enum UnaryOp {
	/// Pure static parameterless unary operator (`He`).
	public struct He<Op: UnaryKernelOp, Source: Stream>: Stream, _GraphRewrite where Op.Element == Source.Element {
		public typealias Element = Source.Element
		public let operand: Source

		@inlinable
		public init(operand: Source) {
			self.operand = operand
		}

		@inlinable
		public var count: Int { operand.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try operand(sampleRate: sampleRate, capacity: capacity)
			let chCount = upstream.count
			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: upstream.workspaceByteCount
			) { ctx, out in
				upstream.render(ctx, out)
				let n = ctx.frameCount
				for ch in 0..<chCount {
					let p = out.channelPointer(ch)
					Op.apply(x: UnsafePointer(p), into: p, count: n)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(operand, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(operand: _weakenStreamBackEdges(operand, targeting: ids))
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(operand, targeting: ids) {
				return He<Op, AnyStream<Element>>(operand: _weakenChildErased(operand, targeting: ids))
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// Closure-backed static unary operator (`apply(_:closure:)`).
	public struct ClosureHe<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let operand: Source
		public let closure: @Sendable (UnsafeBufferPointer<Element>, inout UnsafeMutableBufferPointer<Element>) -> Void

		public init(
			operand: Source,
			closure: @escaping @Sendable (UnsafeBufferPointer<Element>, inout UnsafeMutableBufferPointer<Element>) -> Void
		) {
			self.operand = operand
			self.closure = closure
		}

		@inlinable
		public var count: Int { operand.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try operand(sampleRate: sampleRate, capacity: capacity)
			let chCount = upstream.count
			let fn = closure
			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: upstream.workspaceByteCount
			) { ctx, out in
				upstream.render(ctx, out)
				let n = ctx.frameCount
				for ch in 0..<chCount {
					let ptr = out.channelPointer(ch)
					let x = UnsafeBufferPointer(start: UnsafePointer(ptr), count: n)
					var y = UnsafeMutableBufferPointer(start: ptr, count: n)
					fn(x, &y)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(operand, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(operand: _weakenStreamBackEdges(operand, targeting: ids), closure: closure)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(operand, targeting: ids) {
				return ClosureHe<AnyStream<Element>>(operand: _weakenChildErased(operand, targeting: ids), closure: closure)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func apply<S: Stream>(
	_ source: S,
	closure: @escaping @Sendable (UnsafeBufferPointer<S.Element>, inout UnsafeMutableBufferPointer<S.Element>) -> Void
) -> UnaryOp.ClosureHe<S> {
	UnaryOp.ClosureHe(operand: source, closure: closure)
}

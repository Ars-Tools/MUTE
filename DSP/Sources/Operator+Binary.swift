//
//  Operator+Binary.swift
//  MUTE.DSP — Immutable Generic Binary Operators (`Ar` Stream×Stream & `Kr` Stream×Signal)
//

import Foundation
import Signal

public protocol BinaryKernelOp<Element>: Sendable {
	associatedtype Element: DSPScalar
	static var defaultScalar: Element { get }
	static func applyVV(lhs: UnsafePointer<Element>, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int)
	static func applyVS(lhs: UnsafePointer<Element>, rhs: Element, into out: UnsafeMutablePointer<Element>, count: Int)
	static func applySV(lhs: Element, rhs: UnsafePointer<Element>, into out: UnsafeMutablePointer<Element>, count: Int)
}

public enum BinaryOp {
	/// Audio-rate `Stream × Stream` binary operator (`Ar`), enforcing strict `1/N` channel broadcasting
	/// and carving scratch buffers out of `RenderContext.workspace`.
	public struct Ar<Op: BinaryKernelOp, LHS: Stream, RHS: Stream>: Stream, _GraphRewrite
	where Op.Element == LHS.Element, LHS.Element == RHS.Element {
		public typealias Element = LHS.Element
		public let lhs: LHS
		public let rhs: RHS

		@inlinable
		public init(lhs: LHS, rhs: RHS) {
			self.lhs = lhs
			self.rhs = rhs
		}

		@inlinable
		public var count: Int { previewBroadcastCount(lhs.count, rhs.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try lhs(sampleRate: sampleRate, capacity: capacity)
			let yk = try rhs(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let yc = yk.count
			let outCh = try strictBroadcast(lhs: xc, rhs: yc)

			if xc == outCh {
				// Evaluate `lhs` in-place into `out`, and `rhs` into `yc`-channel workspace scratch:
				let rhsBytes = align64(yc * capacity * MemoryLayout<Element>.stride)
				let totalWS = max(xk.workspaceByteCount, rhsBytes + yk.workspaceByteCount)
				return Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					xk.render(ctx, out)
					let rhsBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(ctx.advancingWorkspace(by: rhsBytes), rhsBuf)
					for ch in 0..<outCh {
						let xp = out.channelPointer(ch)
						let yp = rhsBuf.channelPointer(yc == 1 ? 0 : ch)
						Op.applyVV(lhs: UnsafePointer(xp), rhs: UnsafePointer(yp), into: xp, count: n)
					}
				}
			} else {
				// `xc == 1 && yc == outCh`: evaluate `lhs` into 1-ch scratch, and `rhs` in-place into `out`:
				let lhsBytes = align64(capacity * MemoryLayout<Element>.stride)
				let totalWS = lhsBytes + max(xk.workspaceByteCount, yk.workspaceByteCount)
				return Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: lhsBytes)
					let lhsBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: n, stride: n)
					xk.render(subCtx, lhsBuf)
					yk.render(subCtx, out)
					let xp = UnsafePointer(lhsBuf.channelPointer(0))
					for ch in 0..<outCh {
						let yp = out.channelPointer(ch)
						Op.applyVV(lhs: xp, rhs: UnsafePointer(yp), into: yp, count: n)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(lhs, into: &anchors)
			_collectStreamAnchors(rhs, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				lhs: _weakenStreamBackEdges(lhs, targeting: ids),
				rhs: _weakenStreamBackEdges(rhs, targeting: ids)
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(lhs, targeting: ids) || _streamContainsDirectClassAnchor(rhs, targeting: ids) {
				return Ar<Op, AnyStream<Element>, AnyStream<Element>>(
					lhs: _weakenChildErased(lhs, targeting: ids),
					rhs: _weakenChildErased(rhs, targeting: ids)
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// Control-rate `Stream × Signal` (or `Signal × Stream`) binary operator (`Kr`),
	/// backed by lock-free `KrChannelBinding` (`ScalarMailbox` / `TripleBufferMailbox`) with strict `1/N` channel broadcasting.
	public struct Kr<Op: BinaryKernelOp, Source: Stream, Control: Signal>: Stream, _GraphRewrite
	where Op.Element == Source.Element {
		public typealias Element = Source.Element
		public let stream: Source
		public let control: Control
		public let controlCount: Int
		public let scalarIsLHS: Bool
		public let extract: @Sendable (Control.Element) -> (Int, Element)

		@inlinable
		public init(
			stream: Source,
			control: Control,
			controlCount: Int,
			scalarIsLHS: Bool,
			extract: @escaping @Sendable (Control.Element) -> (Int, Element)
		) {
			self.stream = stream
			self.control = control
			self.controlCount = controlCount
			self.scalarIsLHS = scalarIsLHS
			self.extract = extract
		}

		@inlinable
		public var count: Int { previewBroadcastCount(stream.count, controlCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try stream(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let cc = controlCount
			let outCh = try strictBroadcast(lhs: xc, rhs: cc)
			let binding = KrChannelBinding<Element>(
				signal: control,
				channelCount: cc,
				initial: Op.defaultScalar,
				transform: extract
			)
			let isLHS = scalarIsLHS

			if xc == outCh {
				return Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: xk.workspaceByteCount
				) { ctx, out in
					let n = ctx.frameCount
					xk.render(ctx, out)
					binding.withValues { vals, valStride in
						for ch in 0..<outCh {
							let p = out.channelPointer(ch)
							let s = vals[ch * valStride]
							if isLHS {
								Op.applySV(lhs: s, rhs: UnsafePointer(p), into: p, count: n)
							} else {
								Op.applyVS(lhs: UnsafePointer(p), rhs: s, into: p, count: n)
							}
						}
					}
				}
			} else {
				// `xc == 1 && cc == outCh`: evaluate 1-ch stream once into `out[0]`, then apply `N` control scalars:
				return Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: xk.workspaceByteCount
				) { ctx, out in
					let n = ctx.frameCount
					xk.render(ctx, out.sliceChannels(0..<1))
					let ch0 = UnsafePointer(out.channelPointer(0))
					binding.withValues { vals, valStride in
						for ch in (0..<outCh).reversed() {
							let dst = out.channelPointer(ch)
							let s = vals[ch * valStride]
							if isLHS {
								Op.applySV(lhs: s, rhs: ch0, into: dst, count: n)
							} else {
								Op.applyVS(lhs: ch0, rhs: s, into: dst, count: n)
							}
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(stream, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				stream: _weakenStreamBackEdges(stream, targeting: ids),
				control: control,
				controlCount: controlCount,
				scalarIsLHS: scalarIsLHS,
				extract: extract
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(stream, targeting: ids) {
				return Kr<Op, AnyStream<Element>, Control>(
					stream: _weakenChildErased(stream, targeting: ids),
					control: control,
					controlCount: controlCount,
					scalarIsLHS: scalarIsLHS,
					extract: extract
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// Pure static scalar fast-path (`Stream ⊕ scalar` or `scalar ⊕ Stream`), zero mailbox overhead.
	public struct ScalarHe<Op: BinaryKernelOp, Source: Stream>: Stream, _GraphRewrite
	where Op.Element == Source.Element {
		public typealias Element = Source.Element
		public let stream: Source
		public let scalar: Element
		public let scalarIsLHS: Bool

		@inlinable
		public init(stream: Source, scalar: Element, scalarIsLHS: Bool) {
			self.stream = stream
			self.scalar = scalar
			self.scalarIsLHS = scalarIsLHS
		}

		@inlinable
		public var count: Int { stream.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try stream(sampleRate: sampleRate, capacity: capacity)
			let chCount = xk.count
			let s = scalar
			let isLHS = scalarIsLHS
			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: xk.workspaceByteCount
			) { ctx, out in
				xk.render(ctx, out)
				let n = ctx.frameCount
				for ch in 0..<chCount {
					let p = out.channelPointer(ch)
					if isLHS {
						Op.applySV(lhs: s, rhs: UnsafePointer(p), into: p, count: n)
					} else {
						Op.applyVS(lhs: UnsafePointer(p), rhs: s, into: p, count: n)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(stream, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(stream: _weakenStreamBackEdges(stream, targeting: ids), scalar: scalar, scalarIsLHS: scalarIsLHS)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(stream, targeting: ids) {
				return ScalarHe<Op, AnyStream<Element>>(
					stream: _weakenChildErased(stream, targeting: ids),
					scalar: scalar,
					scalarIsLHS: scalarIsLHS
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

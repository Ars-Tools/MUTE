//
//  Edge+Hold.swift
//  MUTE.DSP — Sample-and-Hold Gate (`Edge.Hold.Ar`) & Cross-Domain Edge Detectors (`Rise.Xe` / `Fall.Xe`)
//

import CoreMedia
@preconcurrency import Dispatch
import Foundation
import Signal

public enum Edge {
	@usableFromInline
	final class HoldState<Element: DSPScalar>: @unchecked Sendable {
		@usableFromInline let memory: Autorelease.Memory
		@usableFromInline let held: UnsafeMutablePointer<Element>
		@usableFromInline let count: Int

		@usableFromInline
		init(count: Int) {
			let n = max(1, count)
			let mem = Autorelease.Memory(repeating: Element.zero, count: n)
			self.memory = mem
			self.held = mem.assumingMemoryBound(to: Element.self)
			self.count = count
		}

		@inlinable
		func reset() {
			Element.Zero(x: held, inc: 1, length: max(1, count))
		}
	}

	public enum Hold {
		public struct Ar<GateStream: Stream, SourceStream: Stream>: Stream, _GraphRewrite
		where GateStream.Element == SourceStream.Element {
			public typealias Element = SourceStream.Element
			public let signal: GateStream
			public let source: SourceStream

			public init(signal: GateStream, source: SourceStream) {
				self.signal = signal
				self.source = source
			}

			@inlinable
			public var count: Int { previewBroadcastCount(source.count, signal.count) }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let xk = try source(sampleRate: sampleRate, capacity: capacity)
				let gk = try signal(sampleRate: sampleRate, capacity: capacity)
				let xc = xk.count
				let gc = gk.count
				let outCh = try strictBroadcast(lhs: xc, rhs: gc)

				let xBytes = align64(xc * capacity * MemoryLayout<Element>.stride)
				let gBytes = align64(gc * capacity * MemoryLayout<Element>.stride)
				let totalScratch = xBytes + gBytes
				let childWS = max(xk.workspaceByteCount, gk.workspaceByteCount)
				let state = HoldState<Element>(count: outCh)

				return Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + childWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) {
						state.reset()
					}
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: totalScratch)
					let xBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: xc, frameCount: n, stride: n)
					let gBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: xBytes, channelCount: gc, frameCount: n, stride: n)
					xk.render(subCtx, xBuf)
					gk.render(subCtx, gBuf)
					for ch in 0..<outCh {
						let xp = UnsafePointer(xBuf.channelPointer(xc == 1 ? 0 : ch))
						let gp = UnsafePointer(gBuf.channelPointer(gc == 1 ? 0 : ch))
						let dst = out.channelPointer(ch)
						KSPDispatch.edgeHold(x: xp, g: gp, z: dst, state: state.held.advanced(by: ch), length: n)
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(signal, into: &anchors)
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					signal: _weakenStreamBackEdges(signal, targeting: ids),
					source: _weakenStreamBackEdges(source, targeting: ids)
				)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(signal, targeting: ids)
					|| _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Ar<AnyStream<GateStream.Element>, AnyStream<SourceStream.Element>>(
						signal: _weakenChildErased(signal, targeting: ids),
						source: _weakenChildErased(source, targeting: ids)
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

@inlinable
public func edge<G: Stream, S: Stream>(gate signal: G, hold source: S) -> Edge.Hold.Ar<G, S>
where G.Element == S.Element {
	Edge.Hold.Ar(signal: signal, source: source)
}

//
//  Edge+Rise.swift
//  MUTE.DSP — Cross-Domain Audio-to-Signal Rising-Edge Detector (`Edge.Rise.Xe`) via `KSP.edge_rise`
//

import Auxiliary
import CLK
import CoreMedia
import Darwin
@preconcurrency import Dispatch
import Foundation
import Signal

extension Edge {
	@usableFromInline
	final class BoolChannelState: @unchecked Sendable {
		@usableFromInline let memory: Autorelease.Memory
		@usableFromInline let flags: UnsafeMutablePointer<Bool>
		@usableFromInline let count: Int

		@usableFromInline
		init(count: Int, initial: Bool) {
			let n = max(1, count)
			let mem = Autorelease.Memory(repeating: initial, count: n)
			self.memory = mem
			self.flags = mem.assumingMemoryBound(to: Bool.self)
			self.count = count
		}

		@inlinable
		func reset(to initial: Bool) {
			Darwin.memset(flags, initial ? 1 : 0, max(1, count) * MemoryLayout<Bool>.stride)
		}
	}

	public enum Rise {
		public struct Xe<Source: Stream>: Stream, _GraphRewrite, Sendable {
			public typealias Element = Source.Element
			public let source: Source
			public let events: Relay<CMTime>

			public init(source: Source, events: Relay<CMTime> = .init()) {
				self.source = source
				self.events = events
			}

			@inlinable
			public var count: Int { source.count }

			@inlinable
			public var signal: Relay<CMTime> { events }

			@discardableResult
			public func subscribe(_ yield: @escaping @Sendable (CMTime) -> Void) -> any CancellableToken {
				events.subscribe(yield)
			}

			@discardableResult
			public func sink(_ receiveValue: @escaping @Sendable (CMTime) -> Void) -> any CancellableToken {
				events.subscribe(receiveValue)
			}

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Source.Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let upstream = try source(sampleRate: sampleRate, capacity: capacity)
				let chCount = upstream.count
				let state = BoolChannelState(count: chCount, initial: false)
				let tsBox = ScalarMailbox<Int64>(0)
				let relay = events
				let srInt = max(1, Int32(clamping: Int(sampleRate.rounded())))
				let ds = DispatchSource.makeUserDataReplaceSource()
				ds.setEventHandler { [tsBox] in
					relay.send(CMTime(value: tsBox.read(), timescale: srInt))
				}
				ds.resume()

				return Kernel(
					count: chCount,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: upstream.workspaceByteCount
				) { ctx, out in
					if ctx.flags.contains(.reset) {
						state.reset(to: false)
					}
					upstream.render(ctx, out)
					let n = ctx.frameCount
					guard n > 0 else { return }
					var earliestHit = Int.max
					for ch in 0..<chCount {
						let p = out.channelPointer(ch)
						let hit = KSPDispatch.edgeRise(x: UnsafePointer(p), y: p, state: state.flags.advanced(by: ch), length: n)
						if hit >= 0 && hit < earliestHit {
							earliestHit = hit
						}
					}
					if earliestHit < Int.max {
						tsBox.write(ctx.sampleTime + Int64(earliestHit))
						ds.replace(data: 1)
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(source: _weakenStreamBackEdges(source, targeting: ids), events: events)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Xe<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), events: events)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

public func edge<S: Stream>(rise source: S) -> Edge.Rise.Xe<S> {
	Edge.Rise.Xe(source: source)
}

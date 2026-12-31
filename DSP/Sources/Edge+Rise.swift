//
//  Edge+Rise.swift
//  MUTE.DSP — Cross-Domain Audio-to-Signal Rising-Edge Detector (`Edge.Rise.Xe`)
//

import CLK
import CoreMedia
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
			for i in 0..<count { flags[i] = initial }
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
				let relay = events
				let srInt = Int32(clamping: Int(sampleRate.rounded()))
				let ds = DispatchSource.makeUserDataReplaceSource()
				ds.setEventHandler { [weak ds] in
					guard let ds else { return }
					relay.send(CMTime(value: Int64(ds.data), timescale: max(1, srInt)))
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
					var triggeredSample: Int64? = nil
					for ch in 0..<chCount {
						let p = out.channelPointer(ch)
						var wasHigh = state.flags[ch]
						for i in 0..<n {
							let isHigh = p[i] > .zero
							let rose = isHigh && !wasHigh
							p[i] = rose ? 1 : .zero
							if rose && triggeredSample == nil {
								triggeredSample = ctx.sampleTime + Int64(i)
							}
							wasHigh = isHigh
						}
						state.flags[ch] = wasHigh
					}
					if let ts = triggeredSample, ts >= 0 {
						ds.replace(data: UInt(ts))
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(source: _weakenStreamBackEdges(source, targeting: ids), events: events)
			}
		}
	}
}

public func edge<S: Stream>(rise source: S) -> Edge.Rise.Xe<S> {
	Edge.Rise.Xe(source: source)
}

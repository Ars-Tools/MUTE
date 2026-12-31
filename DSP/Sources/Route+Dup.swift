//
//  Route+Dup.swift
//  MUTE.DSP — Channel Duplication (`dup` / `repeat`) (`Ne`)
//

import Foundation

public enum Dup {
	public enum Layout: Sendable {
		case cluster
		case channel
	}

	public struct Ne<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let factor: Int
		public let layout: Layout

		public init(source: Source, factor: Int, layout: Layout = .cluster) {
			self.source = source
			self.factor = factor
			self.layout = layout
		}

		@inlinable
		public var count: Int { max(0, source.count * factor) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard factor > 0 else { throw DSPError.invalidChannelCount(factor) }
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let srcCh = upstream.count
			let outCh = srcCh * factor
			let rep = factor
			let mode = layout

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: upstream.workspaceByteCount
			) { ctx, out in
				let n = ctx.frameCount
				upstream.render(ctx, out.sliceChannels(0..<srcCh))
				switch mode {
				case .cluster:
					for r in 1..<rep {
						for ch in 0..<srcCh {
							Element.copy(
								from: UnsafePointer(out.channelPointer(ch)),
								to: out.channelPointer(r * srcCh + ch),
								count: n
							)
						}
					}
				case .channel:
					for ch in (0..<srcCh).reversed() {
						let srcPtr = UnsafePointer(out.channelPointer(ch))
						for r in (0..<rep).reversed() {
							Element.copy(from: srcPtr, to: out.channelPointer(ch * rep + r), count: n)
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), factor: factor, layout: layout)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Ne<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), factor: factor, layout: layout)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

@inlinable
public func `repeat`<S: Stream>(_ source: S, count: Int) -> Dup.Ne<S> {
	Dup.Ne(source: source, factor: count)
}

@inlinable
public func dup<S: Stream>(_ source: S, count: Int, layout: Dup.Layout = .cluster) -> Dup.Ne<S> {
	Dup.Ne(source: source, factor: count, layout: layout)
}

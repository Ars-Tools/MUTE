//
//  Route+Split.swift
//  MUTE.DSP — Channel Range Extraction (`stream[0..<2]`, `stream[RangeSet]`) (`Ne`)
//

import Foundation

public enum Split {
	public struct Ne<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let ranges: [Range<Int>]

		public init(source: Source, ranges: [Range<Int>]) {
			self.source = source
			self.ranges = ranges
		}

		@inlinable
		public var count: Int {
			ranges.reduce(0) { $0 + $1.count }
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let srcCh = upstream.count
			let outCh = count
			guard outCh > 0 else { throw DSPError.invalidChannelCount(outCh) }
			for r in ranges {
				guard r.lowerBound >= 0 && r.upperBound <= srcCh else {
					throw DSPError.invalidChannelCount(r.upperBound)
				}
			}
			let srcBytes = align64(srcCh * capacity * MemoryLayout<Element>.stride)
			let slices = ranges

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: srcBytes + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let srcBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: srcCh, frameCount: n, stride: n)
				upstream.render(ctx.advancingWorkspace(by: srcBytes), srcBuf)
				var dstCh = 0
				for r in slices {
					for ch in r {
						Element.copy(
							from: UnsafePointer(srcBuf.channelPointer(ch)),
							to: out.channelPointer(dstCh),
							count: n
						)
						dstCh += 1
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), ranges: ranges)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Ne<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), ranges: ranges)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

extension Stream {
	@_disfavoredOverload
	public subscript(subranges: RangeSet<Int>) -> Split.Ne<Self> {
		Split.Ne(source: self, ranges: Array(subranges.ranges))
	}

	@_disfavoredOverload
	public subscript(bounds: Range<Int>) -> Split.Ne<Self> {
		Split.Ne(source: self, ranges: [bounds])
	}

	@_disfavoredOverload
	public subscript(channel: Int) -> Split.Ne<Self> {
		Split.Ne(source: self, ranges: [channel..<(channel + 1)])
	}
}

//
//  Filter+Median.swift
//  MUTE.FSP — Sliding-Window Median Filter (`Filter.Median.He`)
//

import Auxiliary
import CoreMedia
import DSP
import KSP

extension DSP.Filter {
	public enum Median {
		public struct He<Source: DSP.Stream>: DSP.Stream, _GraphRewrite {
			public typealias Element = Source.Element
			public let source: Source
			public let length: Int

			public init(source: Source, length: Int) {
				self.source = source
				self.length = length
			}

			@inlinable
			public var count: Int { source.count }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let upstream = try source(sampleRate: sampleRate, capacity: capacity)
				let chCount = upstream.count
				let obj = Autorelease.Object(object: median_filter_create(chCount, max(1, length))) {
					median_filter_destroy($0)
				}
				let f64Bytes = align64(chCount * capacity * MemoryLayout<Float64>.stride)

				return DSP.Kernel(
					count: chCount,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: f64Bytes + upstream.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { median_filter_reset(obj.reference) }
					let n = ctx.frameCount
					upstream.render(ctx.advancingWorkspace(by: f64Bytes), out)
					let f64Mem = ws.assumingMemoryBound(to: Float64.self)
					for ch in 0..<chCount {
						let s = out.channelPointer(ch)
						let d = f64Mem.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
					median_filter(obj.reference, f64Mem, n, f64Mem, n, n)
					for ch in 0..<chCount {
						let s = f64Mem.advanced(by: ch * n)
						let d = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(source: _weakenStreamBackEdges(source, targeting: ids), length: length)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return He<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), length: length)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

public func filter<S: DSP.Stream>(_ source: S, median length: Int) -> DSP.Filter.Median.He<S> {
	DSP.Filter.Median.He(source: source, length: length)
}

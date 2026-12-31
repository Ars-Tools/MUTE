//
//  Graph+Resize.swift
//  MUTE.DSP — Fixed Quantum Block Adapter (`Resize.Ne`)
//

import Foundation

public enum Resize {
	@usableFromInline
	final class QuantumFIFO<Element: DSPScalar>: @unchecked Sendable {
		@usableFromInline let ring: SharedRingStorage<Element>
		@usableFromInline var generatedEnd: Int64 = .min

		@usableFromInline
		init(channels: Int, period: Int) throws {
			self.ring = try SharedRingStorage<Element>(channelCount: channels, period: period, backing: .heap)
		}
	}

	public struct Ne<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let quantum: any Duration

		public init(source: Source, quantum: any Duration) {
			self.source = source
			self.quantum = quantum
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let blockLen = max(1, quantum.samples(sampleRate: sampleRate))
			let upstream = try source(sampleRate: sampleRate, capacity: blockLen)
			let chCount = upstream.count
			let ringPeriod = max(capacity + blockLen * 2, blockLen * 4)
			let state = try QuantumFIFO<Element>(channels: chCount, period: ringPeriod)
			let scratchBytes = align64(chCount * blockLen * MemoryLayout<Element>.stride)

			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) {
					state.ring.clearAll()
					state.generatedEnd = .min
				}
				let n = ctx.frameCount
				let reqEnd = ctx.sampleTime + Int64(n)
				if state.generatedEnd == .min || ctx.sampleTime > state.generatedEnd || state.generatedEnd - ctx.sampleTime > Int64(ringPeriod) {
					let q = Int64(blockLen)
					let alignedStart = (ctx.sampleTime / q) * q
					state.generatedEnd = alignedStart
				}
				while state.generatedEnd < reqEnd {
					let blkBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: chCount, frameCount: blockLen, stride: blockLen)
					let subCtx = RenderContext<Element>(
						sampleTime: state.generatedEnd,
						frameCount: blockLen,
						flags: ctx.flags.subtracting(.reset),
						inputs: .empty,
						workspace: ws.advanced(by: scratchBytes)
					)
					upstream.render(subCtx, blkBuf)
					state.ring.writeWindow(startSample: state.generatedEnd, from: PlanarBuffer(blkBuf), frameCount: blockLen)
					state.generatedEnd += Int64(blockLen)
				}
				state.ring.readWindow(startSample: ctx.sampleTime, into: out, frameCount: n)
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), quantum: quantum)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Ne<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), quantum: quantum)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func resize<S: Stream>(_ source: S, resize duration: any Duration) -> Resize.Ne<S> {
	Resize.Ne(source: source, quantum: duration)
}

//
//  Graph+Inject.swift
//  MUTE.DSP — In-Place Block Tap / Side-Inspection Node (`Inject.Ne`)
//

import Accelerate
import CoreMedia
import Foundation

public enum Inject {
	/// Stateless / side-tap in-place block node (`Inject.Ne`).
	public struct Ne<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let body: @Sendable (RenderContext<Element>, PlanarMutableBuffer<Element>) -> Void

		public init(
			source: Source,
			body: @escaping @Sendable (RenderContext<Element>, PlanarMutableBuffer<Element>) -> Void
		) {
			self.source = source
			self.body = body
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let fn = body
			return Kernel(
				count: upstream.count,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: upstream.workspaceByteCount
			) { ctx, out in
				upstream.render(ctx, out)
				fn(ctx, out)
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), body: body)
		}
	}

	/// Per-`Kernel` stateful in-place block processor (`Inject.StatefulNe`) with isolated per-instance state & optional scratch workspace.
	public struct StatefulNe<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let makeKernelStage: @Sendable (
			_ sampleRate: Float64,
			_ capacity: Int,
			_ channelCount: Int
		) throws -> (
			workspaceByteCount: Int,
			process: @Sendable (RenderContext<Element>, PlanarMutableBuffer<Element>) -> Void
		)

		public init(
			source: Source,
			makeKernelStage: @escaping @Sendable (
				_ sampleRate: Float64,
				_ capacity: Int,
				_ channelCount: Int
			) throws -> (
				workspaceByteCount: Int,
				process: @Sendable (RenderContext<Element>, PlanarMutableBuffer<Element>) -> Void
			)
		) {
			self.source = source
			self.makeKernelStage = makeKernelStage
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let stage = try makeKernelStage(sampleRate, capacity, upstream.count)
			let stageBytes = align64(stage.workspaceByteCount)
			let proc = stage.process
			if stageBytes == 0 {
				return Kernel(
					count: upstream.count,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: upstream.workspaceByteCount
				) { ctx, out in
					upstream.render(ctx, out)
					proc(ctx, out)
				}
			}
			return Kernel(
				count: upstream.count,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: max(upstream.workspaceByteCount, stageBytes)
			) { ctx, out in
				upstream.render(ctx, out)
				proc(ctx, out)
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), makeKernelStage: makeKernelStage)
		}
	}
}

public func inject<S: Stream>(
	_ source: S,
	body: @escaping @Sendable (RenderContext<S.Element>, PlanarMutableBuffer<S.Element>) -> Void
) -> Inject.Ne<S> {
	Inject.Ne(source: source, body: body)
}

public func inject<S: Stream>(
	_ source: S,
	makeProcessor: @escaping @Sendable (
		_ sampleRate: Float64,
		_ capacity: Int,
		_ channelCount: Int
	) throws -> @Sendable (RenderContext<S.Element>, PlanarMutableBuffer<S.Element>) -> Void
) -> Inject.StatefulNe<S> {
	Inject.StatefulNe(source: source) { sr, cap, ch in
		(workspaceByteCount: 0, process: try makeProcessor(sr, cap, ch))
	}
}

public func inject<S: Stream>(
	_ source: S,
	makeKernelStage: @escaping @Sendable (
		_ sampleRate: Float64,
		_ capacity: Int,
		_ channelCount: Int
	) throws -> (
		workspaceByteCount: Int,
		process: @Sendable (RenderContext<S.Element>, PlanarMutableBuffer<S.Element>) -> Void
	)
) -> Inject.StatefulNe<S> {
	Inject.StatefulNe(source: source, makeKernelStage: makeKernelStage)
}

/// Legacy signature overload taking `(CMTime, Int, UnsafeMutablePointer<Float64>, Int)` with true runtime `sampleRate`.
public func inject<S: Stream>(
	_ source: S,
	body: @escaping @Sendable (CMTime, Int, UnsafeMutablePointer<Float64>, Int) -> Void
) -> Inject.StatefulNe<S> where S.Element == Float64 {
	Inject.StatefulNe(source: source) { sampleRate, capacity, chCount in
		let srScale = Int32(clamping: max(1, Int(sampleRate.rounded())))
		let scratchBytes = align64(chCount * capacity * MemoryLayout<Float64>.stride)
		return (
			workspaceByteCount: scratchBytes,
			process: { ctx, out in
				let n = ctx.frameCount
				let t = CMTime(value: ctx.sampleTime, timescale: srScale)
				switch out.storage {
				case .strided(let base, let stride):
					body(t, n, base, stride)
				case .planes:
					if chCount == 1 {
						body(t, n, out.channelPointer(0), n)
					} else if let ws = ctx.workspace {
						let contig = PlanarMutableBuffer<Float64>.fromWorkspace(ws, byteOffset: 0, channelCount: chCount, frameCount: n, stride: n)
						contig.copy(from: PlanarBuffer(out), frames: n)
						body(t, n, contig.channelPointer(0), n)
						out.copy(from: PlanarBuffer(contig), frames: n)
					}
				case .empty:
					break
				}
			}
		)
	}
}

// MARK: - Precision Cast Node (`Cast.Ne`, `Float32 <-> Float64` via `vDSP_vspdp` / `vDSP_vdpsp`)

public enum Cast {
	public struct Ne<Source: Stream, Target: DSPScalar>: Stream, _GraphRewrite {
		public typealias Element = Target
		public let source: Source

		public init(source: Source) {
			self.source = source
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Target> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let chCount = upstream.count

			if Source.Element.self == Target.self {
				let srcBytes = align64(chCount * capacity * MemoryLayout<Source.Element>.stride)
				return Kernel(
					count: chCount,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: srcBytes + upstream.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					let tmp = PlanarMutableBuffer<Source.Element>.fromWorkspace(ws, byteOffset: 0, channelCount: chCount, frameCount: n, stride: n)
					let subCtx = RenderContext<Source.Element>(
						sampleTime: ctx.sampleTime,
						frameCount: n,
						flags: ctx.flags,
						workspace: ws.advanced(by: srcBytes)
					)
					upstream.render(subCtx, tmp)
					for ch in 0..<chCount {
						let s = UnsafeRawPointer(tmp.channelPointer(ch)).assumingMemoryBound(to: Target.self)
						Target.copy(from: s, to: out.channelPointer(ch), count: n)
					}
				}
			}

			let srcBytes = align64(chCount * capacity * MemoryLayout<Source.Element>.stride)
			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: srcBytes + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let tmp = PlanarMutableBuffer<Source.Element>.fromWorkspace(ws, byteOffset: 0, channelCount: chCount, frameCount: n, stride: n)
				let subCtx = RenderContext<Source.Element>(
					sampleTime: ctx.sampleTime,
					frameCount: n,
					flags: ctx.flags,
					workspace: ws.advanced(by: srcBytes)
				)
				upstream.render(subCtx, tmp)
				if Source.Element.self == Float32.self && Target.self == Float64.self {
					for ch in 0..<chCount {
						let s = UnsafeRawPointer(tmp.channelPointer(ch)).assumingMemoryBound(to: Float32.self)
						let d = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float64.self)
						vDSP_vspdp(s, 1, d, 1, vDSP_Length(n))
					}
				} else if Source.Element.self == Float64.self && Target.self == Float32.self {
					for ch in 0..<chCount {
						let s = UnsafeRawPointer(tmp.channelPointer(ch)).assumingMemoryBound(to: Float64.self)
						let d = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float32.self)
						vDSP_vdpsp(s, 1, d, 1, vDSP_Length(n))
					}
				} else {
					for ch in 0..<chCount {
						let s = tmp.channelPointer(ch)
						let d = out.channelPointer(ch)
						for i in 0..<n { d[i] = Target(s[i].float64Value) }
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids))
		}
	}
}

public func cast<S: Stream, Target: DSPScalar>(
	_ source: S,
	to type: Target.Type = Target.self
) -> Cast.Ne<S, Target> {
	Cast.Ne(source: source)
}

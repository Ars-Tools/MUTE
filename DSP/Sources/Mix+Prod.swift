//
//  Mix+Prod.swift
//  MUTE.DSP — Multi-Stream Product (`Π`, `Prod.Ne`) with Strict Broadcasting & Workspace Scratch
//

import Foundation

public enum Prod {
	public struct Ne<Element: DSPScalar>: Stream, _GraphRewrite, Sendable {
		public let sources: [AnyStream<Element>]
		public let axis: Sum.Axis

		public init<C: Collection>(_ sources: C, axis: Sum.Axis = .all) where C.Element: Stream, C.Element.Element == Element {
			self.sources = sources.map { AnyStream($0) }
			self.axis = axis
		}

		public init(erased sources: [any Stream<Element>], axis: Sum.Axis = .all) {
			self.sources = sources.map { AnyStream(erasing: $0) }
			self.axis = axis
		}

		@inlinable
		public var count: Int {
			switch axis {
			case .inter:
				return sources.count
			case .term:
				return sources.reduce(1) { previewBroadcastCount($0, $1.count) }
			case .all:
				return 1
			}
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard !sources.isEmpty else { throw DSPError.invalidChannelCount(0) }
			let kernels = try sources.map { try $0(sampleRate: sampleRate, capacity: capacity) }
			let maxSrcCh = kernels.map(\.count).max() ?? 1
			let maxChildWS = kernels.map(\.workspaceByteCount).max() ?? 0
			let scratchBytes = align64(maxSrcCh * capacity * MemoryLayout<Element>.stride)

			switch axis {
			case .inter:
				let outCh = kernels.count
				return Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: scratchBytes + maxChildWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: scratchBytes)
					for (idx, k) in kernels.enumerated() {
						let dst = out.channelPointer(idx)
						Element.Fill(x: 1, y: dst, inc: 1, length: n)
						let tmp = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: k.count, frameCount: n, stride: n)
						k.render(subCtx, tmp)
						for ch in 0..<k.count {
							Element.Mul(x: UnsafePointer(dst), inc: 1, y: UnsafePointer(tmp.channelPointer(ch)), inc: 1, z: dst, inc: 1, length: n)
						}
					}
				}

			case .term:
				var computedOutCh = kernels[0].count
				for k in kernels.dropFirst() {
					computedOutCh = try strictBroadcast(lhs: computedOutCh, rhs: k.count)
				}
				let outCh = computedOutCh
				return Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: scratchBytes + maxChildWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: scratchBytes)
					for ch in 0..<outCh {
						Element.Fill(x: 1, y: out.channelPointer(ch), inc: 1, length: n)
					}
					for k in kernels {
						let tmp = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: k.count, frameCount: n, stride: n)
						k.render(subCtx, tmp)
						for ch in 0..<outCh {
							let dst = out.channelPointer(ch)
							let src = UnsafePointer(tmp.channelPointer(k.count == 1 ? 0 : ch))
							Element.Mul(x: UnsafePointer(dst), inc: 1, y: src, inc: 1, z: dst, inc: 1, length: n)
						}
					}
				}

			case .all:
				return Kernel(
					count: 1,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: scratchBytes + maxChildWS
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: scratchBytes)
					let dst = out.channelPointer(0)
					Element.Fill(x: 1, y: dst, inc: 1, length: n)
					for k in kernels {
						let tmp = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: k.count, frameCount: n, stride: n)
						k.render(subCtx, tmp)
						for ch in 0..<k.count {
							Element.Mul(x: UnsafePointer(dst), inc: 1, y: UnsafePointer(tmp.channelPointer(ch)), inc: 1, z: dst, inc: 1, length: n)
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			for s in sources { s._collectAnchors(into: &anchors) }
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(sources.map { $0._weakeningBackEdges(targeting: ids) }, axis: axis)
		}
	}
}

public func Π<C: Collection>(_ source: C, axis: Sum.Axis = .all) -> Prod.Ne<C.Element.Element>
where C.Element: Stream {
	Prod.Ne(source, axis: axis)
}

@_disfavoredOverload
public func Π(_ source: (any Stream<Float64>)..., axis: Sum.Axis = .all) -> Prod.Ne<Float64> {
	Prod.Ne(erased: source, axis: axis)
}

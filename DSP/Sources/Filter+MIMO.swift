//
//  Filter+MIMO.swift
//  MUTE.DSP — RT-Safe Partitioned MIMO Convolution `Stream` Nodes (Workspace Arena + RAII Signal Unsubscribe)
//

import Foundation
import Signal

extension Filter {
	public enum MIMO {
		public struct SignalNode<Source: Stream, Updates: Signal>: Stream, _GraphRewrite
		where Updates.Element == ([Float64], Int) {
			public typealias Element = Source.Element
			public let source: Source
			public let updates: Updates
			public let outputCount: Int
			public let maxFIRLength: Int
			public let crossfadeSamples: Int

			public init(
				source: Source,
				updates: Updates,
				outputCount: Int,
				maxFIRLength: Int,
				crossfadeSamples: Int
			) {
				self.source = source
				self.updates = updates
				self.outputCount = outputCount
				self.maxFIRLength = maxFIRLength
				self.crossfadeSamples = crossfadeSamples
			}

			@inlinable
			public var count: Int { outputCount }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let upstream = try source(sampleRate: sampleRate, capacity: capacity)
				let inCount = upstream.count
				guard (1...MIMOConvolver.maxInputs).contains(inCount),
					  (1...MIMOConvolver.maxOutputs).contains(outputCount) else {
					throw DSPError.invalidChannelCount(outputCount)
				}
				guard let convolver = MIMOConvolver(
					inputCount: inCount,
					outputCount: outputCount,
					maxFIRLength: maxFIRLength,
					crossfadeSamples: crossfadeSamples
				) else {
					throw DSPError.allocationFailed("MIMOConvolver")
				}
				let bag = SubscriptionBag()
				bag.insert(updates.subscribe { [convolver] irs, firLen in
					_ = convolver.stage(irs: irs, firLength: firLen)
				})

				let outCount = outputCount
				let inElemBytes = align64(inCount * capacity * MemoryLayout<Element>.stride)
				let f64ScratchBytes = align64((inCount + outCount) * capacity * MemoryLayout<Float64>.stride)
				let totalScratch = inElemBytes + f64ScratchBytes

				return DSP.Kernel(
					count: outCount,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + upstream.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) {
						convolver.reset()
					}
					let n = ctx.frameCount
					let inElemBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: inCount, frameCount: n, stride: n)
					upstream.render(ctx.advancingWorkspace(by: totalScratch), inElemBuf)

					let f64Base = ws.advanced(by: inElemBytes).assumingMemoryBound(to: Float64.self)
					let inF64 = f64Base
					let outF64 = f64Base.advanced(by: inCount * n)
					for ch in 0..<inCount {
						let src = inElemBuf.channelPointer(ch)
						let dst = inF64.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}

					withExtendedLifetime(bag) {
						convolver.process(
							inputPlanar: UnsafePointer(inF64),
							inputStride: n,
							outputPlanar: outF64,
							outputChannels: outCount,
							outputStride: n,
							frames: n,
							accumulate: false
						)
					}

					for ch in 0..<outCount {
						let src = outF64.advanced(by: ch * n)
						let dst = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					source: _weakenStreamBackEdges(source, targeting: ids),
					updates: updates,
					outputCount: outputCount,
					maxFIRLength: maxFIRLength,
					crossfadeSamples: crossfadeSamples
				)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return SignalNode<AnyStream<Element>, Updates>(
						source: _weakenChildErased(source, targeting: ids),
						updates: updates,
						outputCount: outputCount,
						maxFIRLength: maxFIRLength,
						crossfadeSamples: crossfadeSamples
					)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}

		public struct BoundSingleNode<Source: Stream>: Stream, _GraphRewrite {
			public typealias Element = Source.Element
			public let source: Source
			public let convolver: MIMOConvolver

			public init(source: Source, convolver: MIMOConvolver) {
				self.source = source
				self.convolver = convolver
			}

			@inlinable
			public var count: Int { convolver.outputCount }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let upstream = try source(sampleRate: sampleRate, capacity: capacity)
				let inCount = convolver.inputCount
				let outCount = convolver.outputCount
				guard upstream.count == inCount || upstream.count == 1 else {
					throw DSPError.incompatibleChannelBroadcast(lhs: upstream.count, rhs: inCount)
				}
				let upCh = upstream.count
				let inElemBytes = align64(upCh * capacity * MemoryLayout<Element>.stride)
				let f64ScratchBytes = align64((inCount + outCount) * capacity * MemoryLayout<Float64>.stride)
				let totalScratch = inElemBytes + f64ScratchBytes
				let conv = convolver

				return DSP.Kernel(
					count: outCount,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + upstream.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { conv.reset() }
					let n = ctx.frameCount
					let inElemBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: upCh, frameCount: n, stride: n)
					upstream.render(ctx.advancingWorkspace(by: totalScratch), inElemBuf)

					let f64Base = ws.advanced(by: inElemBytes).assumingMemoryBound(to: Float64.self)
					let inF64 = f64Base
					let outF64 = f64Base.advanced(by: inCount * n)
					for ch in 0..<inCount {
						let src = inElemBuf.channelPointer(upCh == 1 ? 0 : ch)
						let dst = inF64.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
					conv.process(
						inputPlanar: UnsafePointer(inF64),
						inputStride: n,
						outputPlanar: outF64,
						outputChannels: outCount,
						outputStride: n,
						frames: n,
						accumulate: false
					)
					for ch in 0..<outCount {
						let src = outF64.advanced(by: ch * n)
						let dst = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(source: _weakenStreamBackEdges(source, targeting: ids), convolver: convolver)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return BoundSingleNode<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), convolver: convolver)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}

		public struct BoundDualNode<Source: Stream>: Stream, _GraphRewrite {
			public typealias Element = Source.Element
			public let source: Source
			public let convolver: DualPathMIMOConvolver

			public init(source: Source, convolver: DualPathMIMOConvolver) {
				self.source = source
				self.convolver = convolver
			}

			@inlinable
			public var count: Int { convolver.outputCount }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				let upstream = try source(sampleRate: sampleRate, capacity: capacity)
				let inCount = convolver.inputCount
				let outCount = convolver.outputCount
				guard upstream.count == inCount || upstream.count == 1 else {
					throw DSPError.incompatibleChannelBroadcast(lhs: upstream.count, rhs: inCount)
				}
				let upCh = upstream.count
				let inElemBytes = align64(upCh * capacity * MemoryLayout<Element>.stride)
				let f64ScratchBytes = align64((inCount + outCount) * capacity * MemoryLayout<Float64>.stride)
				let totalScratch = inElemBytes + f64ScratchBytes
				let conv = convolver

				return DSP.Kernel(
					count: outCount,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + upstream.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { conv.reset() }
					let n = ctx.frameCount
					let inElemBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: upCh, frameCount: n, stride: n)
					upstream.render(ctx.advancingWorkspace(by: totalScratch), inElemBuf)

					let f64Base = ws.advanced(by: inElemBytes).assumingMemoryBound(to: Float64.self)
					let inF64 = f64Base
					let outF64 = f64Base.advanced(by: inCount * n)
					for ch in 0..<inCount {
						let src = inElemBuf.channelPointer(upCh == 1 ? 0 : ch)
						let dst = inF64.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
					conv.process(
						inputPlanar: UnsafePointer(inF64),
						inputStride: n,
						outputPlanar: outF64,
						outputChannels: outCount,
						outputStride: n,
						frames: n,
						accumulate: false
					)
					for ch in 0..<outCount {
						let src = outF64.advanced(by: ch * n)
						let dst = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(source: _weakenStreamBackEdges(source, targeting: ids), convolver: convolver)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return BoundDualNode<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), convolver: convolver)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

public func mimoConvolve<S: Stream, Updates: Signal>(
	_ source: S,
	outputCount: Int,
	irs: Updates,
	maxFIRLength: Int,
	crossfadeSamples: Int = 256
) -> Filter.MIMO.SignalNode<S, Updates> where Updates.Element == ([Float64], Int) {
	Filter.MIMO.SignalNode(
		source: source,
		updates: irs,
		outputCount: outputCount,
		maxFIRLength: maxFIRLength,
		crossfadeSamples: crossfadeSamples
	)
}

public func mimoConvolve<S: Stream, Updates: Signal>(
	_ source: S,
	outputCount: Int,
	irs: Updates,
	firLength: Int,
	maxFIRLength: Int? = nil,
	crossfadeSamples: Int = 256
) -> Filter.MIMO.SignalNode<S, MapSignal<Updates, ([Float64], Int)>> where Updates.Element == [Float64] {
	Filter.MIMO.SignalNode(
		source: source,
		updates: irs.map { ($0, firLength) },
		outputCount: outputCount,
		maxFIRLength: maxFIRLength ?? firLength,
		crossfadeSamples: crossfadeSamples
	)
}

public func mimoConvolve<S: Stream>(
	_ source: S,
	outputCount: Int,
	irs: [Float64],
	firLength: Int,
	maxFIRLength: Int? = nil,
	crossfadeSamples: Int = 256
) -> Filter.MIMO.SignalNode<S, JustSignal<([Float64], Int)>> {
	Filter.MIMO.SignalNode(
		source: source,
		updates: JustSignal((irs, firLength)),
		outputCount: outputCount,
		maxFIRLength: maxFIRLength ?? firLength,
		crossfadeSamples: crossfadeSamples
	)
}

public func mimoConvolve<S: Stream>(_ source: S, using convolver: MIMOConvolver) -> Filter.MIMO.BoundSingleNode<S> {
	Filter.MIMO.BoundSingleNode(source: source, convolver: convolver)
}

public func mimoConvolve<S: Stream>(_ source: S, using convolver: DualPathMIMOConvolver) -> Filter.MIMO.BoundDualNode<S> {
	Filter.MIMO.BoundDualNode(source: source, convolver: convolver)
}

//
//  Graph+Oversample.swift
//  MUTE.DSP — Integer-Factor Polyphase Anti-Aliased Oversampling (`Oversample.Ne`)
//

import Auxiliary
import Darwin
import Foundation

public enum Oversample {
	public enum SmoothWindow: Sendable, Hashable {
		case pulse(Int)
		case rect(Int)
		case kaiser(Int, Float64)
		case gauss(Int, Float64)
		case sinc(Int, Float64)
		case raw([Float64])

		public var coefficients: [Float64] {
			switch self {
			case .pulse(let length):
				let n = max(1, length)
				var w = [Float64](repeating: 0.0, count: n)
				w[n / 2] = 1.0
				return w
			case .rect(let length):
				let n = max(1, length)
				return [Float64](repeating: 1.0 / Float64(n), count: n)
			case .kaiser(let length, let factor):
				let n = max(1, length)
				if n == 1 { return [1.0] }
				return [Float64](unsafeUninitializedCapacity: n) { buf, count in
					guard let memory = buf.baseAddress else { count = 0; return }
					Float64.Ramp(initial: -1.0, increment: 2.0 / Float64(n - 1), result: memory, inc: 1, length: n)
					Float64.Mul(x: UnsafePointer(memory), inc: 1, y: UnsafePointer(memory), inc: 1, z: memory, inc: 1, length: n)
					Float64.FMA(x: UnsafePointer(memory), inc: 1, scalarY: -1.0, scalarZ: 1.0, w: memory, inc: 1, length: n)
					Float64.Clip(x: UnsafePointer(memory), inc: 1, low: 0.0, high: .greatestFiniteMagnitude, z: memory, inc: 1, length: n)
					Float64.sqrt(UnsafePointer(memory), 1, memory, 1, n)
					let beta = factor * .pi
					Float64.Scale(x: UnsafePointer(memory), inc: 1, y: beta, z: memory, inc: 1, length: n)
					Float64.besselI0(UnsafePointer(memory), 1, memory, 1, n)
					let invDen = 1.0 / max(1e-12, Float64.besselI0(beta))
					Float64.Scale(x: UnsafePointer(memory), inc: 1, y: invDen, z: memory, inc: 1, length: n)
					let invSum = 1.0 / max(1e-12, Float64.Sum(x: UnsafePointer(memory), inc: 1, length: n))
					Float64.Scale(x: UnsafePointer(memory), inc: 1, y: invSum, z: memory, inc: 1, length: n)
					count = n
				}
			case .gauss(let length, let factor):
				let n = max(1, length)
				return [Float64](unsafeUninitializedCapacity: n) { buf, count in
					guard let memory = buf.baseAddress else { count = 0; return }
					Float64.Ramp(initial: Float64(-n / 2), increment: 1.0, result: memory, inc: 1, length: n)
					Float64.Mul(x: UnsafePointer(memory), inc: 1, y: UnsafePointer(memory), inc: 1, z: memory, inc: 1, length: n)
					Float64.Scale(x: UnsafePointer(memory), inc: 1, y: -.pi * (factor * factor) / Float64(n), z: memory, inc: 1, length: n)
					Float64.exp(UnsafePointer(memory), 1, memory, 1, n)
					let invSum = 1.0 / max(1e-12, Float64.Sum(x: UnsafePointer(memory), inc: 1, length: n))
					Float64.Scale(x: UnsafePointer(memory), inc: 1, y: invSum, z: memory, inc: 1, length: n)
					count = n
				}
			case .sinc(let length, let factor):
				let n = max(1, length)
				return [Float64](unsafeUninitializedCapacity: n) { buf, count in
					guard let memory = buf.baseAddress else { count = 0; return }
					let mid = Float64(n - 1) * 0.5
					for i in 0..<n {
						let u = (Float64(i) - mid) * factor
						memory[i] = (Swift.abs(u) < 1e-12) ? 1.0 : (__sinpi(u) / (.pi * u))
					}
					let invSum = 1.0 / max(1e-12, Float64.Sum(x: UnsafePointer(memory), inc: 1, length: n))
					Float64.Scale(x: UnsafePointer(memory), inc: 1, y: invSum, z: memory, inc: 1, length: n)
					count = n
				}
			case .raw(let k):
				return k.isEmpty ? [1.0] : k
			}
		}
	}

	@usableFromInline
	final class OverlapHistory<Element: DSPScalar>: @unchecked Sendable {
		@usableFromInline let memory: Autorelease.Memory
		@usableFromInline let history: UnsafeMutablePointer<Element>
		@usableFromInline let channels: Int
		@usableFromInline let overlap: Int

		@usableFromInline
		init(channels: Int, overlap: Int) {
			let total = max(1, channels * max(1, overlap))
			let mem = Autorelease.Memory(repeating: Element.zero, count: total)
			self.memory = mem
			self.history = mem.assumingMemoryBound(to: Element.self)
			self.channels = channels
			self.overlap = overlap
		}

		@inlinable
		func reset() {
			if overlap > 0 {
				Element.Zero(x: history, inc: 1, length: channels * overlap)
			}
		}
	}

	public struct Ne<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let factor: Int
		public let window: [Float64]

		public init(source: Source, factor: Int, window: [Float64]) {
			self.source = source
			self.factor = factor
			self.window = window
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard factor >= 1 else { throw DSPError.invalidConfiguration("Oversample factor must be >= 1") }
			guard !window.isEmpty else { throw DSPError.invalidConfiguration("Oversample window must be non-empty") }

			let upRate = sampleRate * Float64(factor)
			let upCap = capacity * factor
			let upstream = try source(sampleRate: upRate, capacity: upCap)
			let chCount = upstream.count
			let fac = factor
			let tapLen = window.count
			let overlap = max(0, tapLen - 1)
			let rowStride = overlap + upCap
			let scratchBytes = align64(chCount * rowStride * MemoryLayout<Element>.stride)
			let reversedKernel = window.reversed().map { Element($0) }
			let state = OverlapHistory<Element>(channels: chCount, overlap: overlap)

			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) {
					state.reset()
				}
				let n = ctx.frameCount
				let upFrames = n * fac
				let workBase = ws.assumingMemoryBound(to: Element.self)

				if overlap > 0 {
					for ch in 0..<chCount {
						Element.Copy(x: UnsafePointer(state.history.advanced(by: ch * overlap)), inc: 1, y: workBase.advanced(by: ch * rowStride), inc: 1, length: overlap)
					}
				}

				let upDest = PlanarMutableBuffer<Element>.strided(
					base: workBase.advanced(by: overlap),
					channelCount: chCount,
					frameCount: upFrames,
					stride: rowStride
				)
				let upCtx = RenderContext<Element>(
					sampleTime: ctx.sampleTime * Int64(fac),
					frameCount: upFrames,
					flags: ctx.flags,
					inputs: .empty,
					workspace: ws.advanced(by: scratchBytes)
				)
				upstream.render(upCtx, upDest)

				reversedKernel.withUnsafeBufferPointer { kBuf in
					let kPtr = kBuf.baseAddress!
					for ch in 0..<chCount {
						let sigRow = UnsafePointer(workBase.advanced(by: ch * rowStride))
						let dstRow = out.channelPointer(ch)
						for i in 0..<n {
							var acc: Element = .zero
							let baseIdx = i * fac
							for k in 0..<tapLen {
								acc += sigRow[baseIdx + k] * kPtr[k]
							}
							dstRow[i] = acc
						}
						if overlap > 0 {
							Element.Copy(x: sigRow.advanced(by: upFrames), inc: 1, y: state.history.advanced(by: ch * overlap), inc: 1, length: overlap)
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), factor: factor, window: window)
		}
	}
}

public func oversample<S: Stream, C: Collection>(_ source: S, factor: Int, smooth window: C) -> Oversample.Ne<S>
where C.Element == Float64 {
	Oversample.Ne(source: source, factor: factor, window: Array(window))
}

public func oversample<S: Stream>(_ source: S, factor: Int, smooth window: Oversample.SmoothWindow) -> Oversample.Ne<S> {
	Oversample.Ne(source: source, factor: factor, window: window.coefficients)
}

//
//  Framewise+DCT.swift
//  MUTE.DSP — Windowed Overlap-Add DCT Frame Processor (`Framewise.DCT.Ne`, `MUCE.Auxiliary.Autorelease`)
//

@preconcurrency import Accelerate
import Auxiliary
import CoreMedia
import Foundation
import Numerics

extension Framewise {
	public enum DCT {
		@inline(__always)
		private static func cType(for type: vDSP.DCTTransformType) -> vDSP_DCT_Type {
			switch type {
			case .II: return .II
			case .III: return .III
			case .IV: return .IV
			@unknown default: return .II
			}
		}

		private final class Views: @unchecked Sendable {
			let memory: Autorelease.Memory
			let f32Mem: UnsafeMutablePointer<Float32>
			let inFrames: [UnsafeMutableBufferPointer<Float32>]
			var outFrames: [UnsafeMutableBufferPointer<Float32>]
			init(inCh: Int, outCh: Int, frame: Int) {
				let mem = Autorelease.Memory(repeating: Float32.zero, count: max(1, (inCh + outCh) * frame))
				let ptr = mem.assumingMemoryBound(to: Float32.self)
				self.memory = mem
				self.f32Mem = ptr
				self.inFrames = (0..<inCh).map { UnsafeMutableBufferPointer(start: ptr.advanced(by: $0 * frame), count: frame) }
				self.outFrames = (0..<outCh).map { UnsafeMutableBufferPointer(start: ptr.advanced(by: (inCh + $0) * frame), count: frame) }
			}
		}

		public struct Ne<Source: Stream>: Stream, _GraphRewrite {
			public typealias Element = Source.Element
			public let source: Source
			public let window: Window
			public let stride: Stride
			public let margin: Rational64
			public let forward: vDSP.DCTTransformType
			public let inverse: vDSP.DCTTransformType
			public let count: Int
			public let scale: Float64
			public let value: @Sendable (CMTime, Int) throws -> @Sendable (CMTime, [UnsafeMutableBufferPointer<Float32>], inout [UnsafeMutableBufferPointer<Float32>]) -> Void

			public init(
				source: Source,
				window: Window,
				stride: Stride,
				margin: Rational64,
				forward: vDSP.DCTTransformType,
				inverse: vDSP.DCTTransformType,
				count: Int,
				scale: Float64,
				value: @escaping @Sendable (CMTime, Int) throws -> @Sendable (CMTime, [UnsafeMutableBufferPointer<Float32>], inout [UnsafeMutableBufferPointer<Float32>]) -> Void
			) {
				self.source = source
				self.window = window
				self.stride = stride
				self.margin = margin
				self.forward = forward
				self.inverse = inverse
				self.count = count
				self.scale = scale
				self.value = value
			}

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard count > 0 else { throw DSPError.invalidChannelCount(count) }
				let interval = sampleIntervalCMTime(sampleRate: sampleRate)
				let upstream = try source(sampleRate: sampleRate, capacity: capacity)
				let inCh = upstream.count
				let outCh = count
				let win = window.coefficients(sampleRate: sampleRate)
				let winLen = max(1, win.count)
				let minLen = max(16, (winLen * Int(margin.numerator) - 1) / max(1, Int(margin.denominator)) + 1)
				let frame = [1, 3, 5, 15].compactMap { f in
					(4...20).lazy.map { f * (1 << $0) }.first { minLen <= $0 }
				}.min() ?? minLen

				guard let rawFwd = vDSP_DCT_CreateSetup(nil, vDSP_Length(frame), DCT.cType(for: forward)),
					  let rawInv = vDSP_DCT_CreateSetup(nil, vDSP_Length(frame), DCT.cType(for: inverse)) else {
					throw DSPError.allocationFailed("vDSP_DCT_CreateSetup(\(frame))")
				}
				let fwdSetup = Autorelease.Opaque(pointer: rawFwd) { vDSP_DFT_DestroySetup($0) }
				let invSetup = Autorelease.Opaque(pointer: rawInv) { vDSP_DFT_DestroySetup($0) }

				let normScale = Float32(scale / Float64(frame))
				let hop = stride.hopSamples(windowLength: winLen, sampleRate: sampleRate)
				let worker = try value(interval, frame)

				let period = capacity + frame * 2
				let olaBuffer = Buffer(stream: outCh + inCh, period: period)
				let views = Views(inCh: inCh, outCh: outCh, frame: frame)
				let inElemBytes = align64(inCh * capacity * MemoryLayout<Element>.stride)

				return Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: inElemBytes + upstream.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) {
						Float64.Zero(x: olaBuffer.start, inc: 1, length: olaBuffer.stream * olaBuffer.period)
					}
					let n = ctx.frameCount
					let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: inCh, frameCount: n, stride: n)
					upstream.render(ctx.advancingWorkspace(by: inElemBytes), inBuf)

					let ob = olaBuffer.start
					let ib = ob.advanced(by: outCh * period)
					let cursor = max(0, Int(ctx.sampleTime))

					for ch in 0..<inCh {
						let src = inBuf.channelPointer(ch)
						let wStart = (cursor + winLen) % period
						for i in 0..<n { ib[ch * period + ((wStart + i) % period)] = src[i].float64 }
					}

					let lower = ((cursor - 1) / hop + 1) * hop
					let upper = ((cursor + n - 1) / hop + 1) * hop
					for off in Swift.stride(from: lower, to: upper, by: hop) {
						Float32.Zero(x: views.f32Mem, inc: 1, length: (inCh + outCh) * frame)
						for ch in 0..<inCh {
							let dst = views.inFrames[ch]
							guard let ptr = dst.baseAddress else { continue }
							for k in 0..<winLen { ptr[k] = Float32(ib[ch * period + ((off + k) % period)] * win[k]) }
							vDSP_DCT_Execute(fwdSetup.pointer, UnsafePointer(ptr), ptr)
						}
						worker(CMTimeMultiply(interval, multiplier: Int32(clamping: off)), views.inFrames, &views.outFrames)
						for ch in 0..<outCh {
							let dst = views.outFrames[ch]
							guard let ptr = dst.baseAddress else { continue }
							vDSP_DCT_Execute(invSetup.pointer, UnsafePointer(ptr), ptr)
							for k in 0..<winLen {
								ob[ch * period + ((off + k) % period)] += Float64(ptr[k] * normScale) * win[k]
							}
						}
					}

					for ch in 0..<outCh {
						let dst = out.channelPointer(ch)
						for i in 0..<n {
							let idx = (cursor + i) % period
							dst[i] = Element(ob[ch * period + idx])
							ob[ch * period + idx] = 0.0
						}
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(
					source: _weakenStreamBackEdges(source, targeting: ids),
					window: window,
					stride: stride,
					margin: margin,
					forward: forward,
					inverse: inverse,
					count: count,
					scale: scale,
					value: value
				)
			}
		}
	}
}

public func framewise<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output count: Int,
	margin: Rational64 = 1,
	method types: (vDSP.DCTTransformType, vDSP.DCTTransformType),
	factor scale: Float64 = 1,
	ioproc value: @escaping @Sendable (CMTime, Int) throws -> @Sendable (CMTime, [UnsafeMutableBufferPointer<Float32>], inout [UnsafeMutableBufferPointer<Float32>]) -> Void
) -> Framewise.DCT.Ne<S> {
	Framewise.DCT.Ne(source: source, window: window, stride: stride, margin: margin, forward: types.0, inverse: types.1, count: count, scale: scale, value: value)
}

public func framewise<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output count: Int,
	margin: Rational64 = 1,
	method types: (vDSP.DCTTransformType, vDSP.DCTTransformType),
	factor scale: Float64 = 1,
	ioproc value: @escaping @Sendable (CMTime, [UnsafeMutableBufferPointer<Float32>], inout [UnsafeMutableBufferPointer<Float32>]) -> Void
) -> Framewise.DCT.Ne<S> {
	Framewise.DCT.Ne(source: source, window: window, stride: stride, margin: margin, forward: types.0, inverse: types.1, count: count, scale: scale) { _, _ in value }
}

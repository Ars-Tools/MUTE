//
//  Framewise+RAW.swift
//  MUTE.DSP — Time-Domain Windowed Overlap-Add Frame Processor (`Framewise.RAW.Ne`)
//

import Accelerate
import CoreMedia
import Foundation

extension Framewise {
	public enum RAW {
		private final class Views: @unchecked Sendable {
			let storage: Buffer
			let outSlices: ArraySlice<UnsafeMutableBufferPointer<Float64>>
			let inSlices: ArraySlice<UnsafeMutableBufferPointer<Float64>>
			init(storage: Buffer, outCh: Int, inCh: Int, winLen: Int) {
				self.storage = storage
				let ptrs = (0..<(outCh + inCh)).map { k in
					UnsafeMutableBufferPointer(start: storage.start.advanced(by: k * winLen), count: winLen)
				}
				self.outSlices = ptrs[0..<outCh]
				self.inSlices = ptrs[outCh..<(outCh + inCh)]
			}
		}

		public struct Ne<Source: Stream>: Stream, _GraphRewrite {
			public typealias Element = Source.Element
			public let source: Source
			public let window: Window
			public let stride: Stride
			public let output: Int
			public let ioproc: @Sendable (CMTime, Int) throws -> @Sendable (CMTime, ArraySlice<UnsafeMutableBufferPointer<Float64>>, ArraySlice<UnsafeMutableBufferPointer<Float64>>) -> Void

			public init(
				source: Source,
				window: Window,
				stride: Stride,
				output: Int,
				ioproc: @escaping @Sendable (CMTime, Int) throws -> @Sendable (CMTime, ArraySlice<UnsafeMutableBufferPointer<Float64>>, ArraySlice<UnsafeMutableBufferPointer<Float64>>) -> Void
			) {
				self.source = source
				self.window = window
				self.stride = stride
				self.output = output
				self.ioproc = ioproc
			}

			@inlinable
			public var count: Int { output }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard output > 0 else { throw DSPError.invalidChannelCount(output) }
				let interval = sampleIntervalCMTime(sampleRate: sampleRate)
				let win = window.coefficients(sampleRate: sampleRate)
				let winLen = max(1, win.count)
				let hop = stride.hopSamples(windowLength: winLen, sampleRate: sampleRate)
				let worker = try ioproc(interval, winLen)
				let upstream = try source(sampleRate: sampleRate, capacity: capacity)
				let inCh = upstream.count
				let outCh = output

				let period = capacity + winLen * 2
				let olaBuffer = Buffer(stream: outCh + inCh, period: period)
				let frameStorage = Buffer(stream: outCh + inCh, period: winLen)
				let views = Views(storage: frameStorage, outCh: outCh, inCh: inCh, winLen: winLen)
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
						for i in 0..<n {
							ib[ch * period + ((wStart + i) % period)] = src[i].float64
						}
					}

					let lower = ((cursor - 1) / hop + 1) * hop
					let upper = ((cursor + n - 1) / hop + 1) * hop
					for off in Swift.stride(from: lower, to: upper, by: hop) {
						for ch in 0..<inCh {
							let dst = views.inSlices[outCh + ch]
							for k in 0..<winLen {
								dst[k] = ib[ch * period + ((off + k) % period)] * win[k]
							}
						}
						for ch in 0..<outCh {
							Float64.Zero(x: views.outSlices[ch].baseAddress!, inc: 1, length: winLen)
						}
						worker(CMTimeMultiply(interval, multiplier: Int32(clamping: off)), views.inSlices, views.outSlices)
						for ch in 0..<outCh {
							let src = views.outSlices[ch]
							for k in 0..<winLen {
								ob[ch * period + ((off + k) % period)] += src[k] * win[k]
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
				Self(source: _weakenStreamBackEdges(source, targeting: ids), window: window, stride: stride, output: output, ioproc: ioproc)
			}
		}
	}
}

public func framewise<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output: Int,
	ioproc: @escaping @Sendable (CMTime, Int) throws -> @Sendable (CMTime, ArraySlice<UnsafeMutableBufferPointer<Float64>>, ArraySlice<UnsafeMutableBufferPointer<Float64>>) -> Void
) -> Framewise.RAW.Ne<S> {
	Framewise.RAW.Ne(source: source, window: window, stride: stride, output: output, ioproc: ioproc)
}

public func framewise<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output: Int,
	ioproc: @escaping @Sendable (CMTime, ArraySlice<UnsafeMutableBufferPointer<Float64>>, ArraySlice<UnsafeMutableBufferPointer<Float64>>) -> Void
) -> Framewise.RAW.Ne<S> {
	Framewise.RAW.Ne(source: source, window: window, stride: stride, output: output) { _, _ in ioproc }
}

//
//  Framewise+FFT.swift
//  MUTE.DSP — Radix-2 STFT Overlap-Add Frame Processor (`Framewise.FFT.Ne`)
//

import Accelerate
import CoreMedia
import Foundation
import Numerics

extension Framewise {
	public enum FFT {
		private final class Views: @unchecked Sendable {
			let storage: Buffer
			let irSlice: ArraySlice<UnsafeMutableBufferPointer<Float64>>
			let iiSlice: ArraySlice<UnsafeMutableBufferPointer<Float64>>
			var orSlice: ArraySlice<UnsafeMutableBufferPointer<Float64>>
			var oiSlice: ArraySlice<UnsafeMutableBufferPointer<Float64>>
			init(storage: Buffer, inCh: Int, outCh: Int, frame: Int) {
				self.storage = storage
				let all = (0..<((inCh + outCh) * 2)).map { k in
					UnsafeMutableBufferPointer(start: storage.start.advanced(by: k * frame), count: frame)
				}
				self.irSlice = all[0..<inCh]
				self.iiSlice = all[inCh..<(2 * inCh)]
				self.orSlice = all[(2 * inCh)..<(2 * inCh + outCh)]
				self.oiSlice = all[(2 * inCh + outCh)..<(2 * inCh + 2 * outCh)]
			}
		}

		public struct Ne<Source: Stream>: Stream, _GraphRewrite {
			public typealias Element = Source.Element
			public let source: Source
			public let window: Window
			public let stride: Stride
			public let margin: Rational64
			public let count: Int
			public let scale: Float64
			public let value: @Sendable (CMTime, Int) throws -> @Sendable (
				CMTime,
				ArraySlice<UnsafeMutableBufferPointer<Float64>>,
				ArraySlice<UnsafeMutableBufferPointer<Float64>>,
				inout ArraySlice<UnsafeMutableBufferPointer<Float64>>,
				inout ArraySlice<UnsafeMutableBufferPointer<Float64>>
			) -> Void

			public init(
				source: Source,
				window: Window,
				stride: Stride,
				margin: Rational64,
				count: Int,
				scale: Float64,
				value: @escaping @Sendable (CMTime, Int) throws -> @Sendable (
					CMTime,
					ArraySlice<UnsafeMutableBufferPointer<Float64>>,
					ArraySlice<UnsafeMutableBufferPointer<Float64>>,
					inout ArraySlice<UnsafeMutableBufferPointer<Float64>>,
					inout ArraySlice<UnsafeMutableBufferPointer<Float64>>
				) -> Void
			) {
				self.source = source
				self.window = window
				self.stride = stride
				self.margin = margin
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
				let minFrame = max(4, (winLen * Int(margin.numerator) - 1) / max(1, Int(margin.denominator)) + 1)
				let log2n = Int.bitWidth - (minFrame - 1).leadingZeroBitCount
				let frame = 1 << log2n
				let normScale = scale / Float64(frame)
				let hop = stride.hopSamples(windowLength: winLen, sampleRate: sampleRate)
				let worker = try value(interval, frame)
				guard let fftBox = SpectralFilter.FFTSetupBox(log2n: log2n) else {
					throw DSPError.allocationFailed("vDSP_create_fftsetupD(\(log2n))")
				}

				let period = capacity + frame * 2
				let olaBuffer = Buffer(stream: outCh + inCh, period: period)
				let splitPlanes = (inCh + outCh + 1) * 2
				let fftStorage = Buffer(stream: splitPlanes, period: frame)
				let views = Views(storage: fftStorage, inCh: inCh, outCh: outCh, frame: frame)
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

					let memory = views.storage.start
					let ob = olaBuffer.start
					let ib = ob.advanced(by: outCh * period)
					let cursor = max(0, Int(ctx.sampleTime))

					for ch in 0..<inCh {
						let src = inBuf.channelPointer(ch)
						let wStart = (cursor + winLen) % period
						for i in 0..<n { ib[ch * period + ((wStart + i) % period)] = src[i].float64 }
					}

					var workSplit = DSPDoubleSplitComplex(
						realp: memory.advanced(by: (2 * inCh + 2 * outCh) * frame),
						imagp: memory.advanced(by: (2 * inCh + 2 * outCh + 1) * frame)
					)

					let lower = ((cursor - 1) / hop + 1) * hop
					let upper = ((cursor + n - 1) / hop + 1) * hop
					for off in Swift.stride(from: lower, to: upper, by: hop) {
						Float64.Zero(x: memory, inc: 1, length: splitPlanes * frame)
						for ch in 0..<inCh {
							let dst = views.irSlice[ch]
							for k in 0..<winLen { dst[k] = ib[ch * period + ((off + k) % period)] * win[k] }
						}
						var pIn = DSPDoubleSplitComplex(realp: memory, imagp: memory.advanced(by: inCh * frame))
						vDSP_fftm_ziptD(fftBox.setup, &pIn, 1, vDSP_Stride(frame), &workSplit, fftBox.log2n, vDSP_Length(inCh), FFTDirection(kFFTDirection_Forward))
						worker(CMTimeMultiply(interval, multiplier: Int32(clamping: off)), views.irSlice, views.iiSlice, &views.orSlice, &views.oiSlice)
						var pOut = DSPDoubleSplitComplex(
							realp: memory.advanced(by: 2 * inCh * frame),
							imagp: memory.advanced(by: (2 * inCh + outCh) * frame)
						)
						vDSP_fftm_ziptD(fftBox.setup, &pOut, 1, vDSP_Stride(frame), &workSplit, fftBox.log2n, vDSP_Length(outCh), FFTDirection(kFFTDirection_Inverse))
						for ch in 0..<outCh {
							let src = views.orSlice[2 * inCh + ch]
							for k in 0..<winLen {
								ob[ch * period + ((off + k) % period)] += src[k] * normScale * win[k]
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
				Self(source: _weakenStreamBackEdges(source, targeting: ids), window: window, stride: stride, margin: margin, count: count, scale: scale, value: value)
			}
		}
	}
}

public func fft<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output count: Int,
	margin: Rational64 = 1,
	factor scale: Float64 = 1,
	ioproc value: @escaping @Sendable (CMTime, Int) throws -> @Sendable (
		CMTime,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>
	) -> Void
) -> Framewise.FFT.Ne<S> {
	Framewise.FFT.Ne(source: source, window: window, stride: stride, margin: margin, count: count, scale: scale, value: value)
}

public func fft<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output count: Int,
	margin: Rational64 = 1,
	factor scale: Float64 = 1,
	ioproc value: @escaping @Sendable (
		CMTime,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>
	) -> Void
) -> Framewise.FFT.Ne<S> {
	Framewise.FFT.Ne(source: source, window: window, stride: stride, margin: margin, count: count, scale: scale) { _, _ in value }
}

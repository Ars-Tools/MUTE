//
//  Framewise+DFT.swift
//  MUTE.DSP — General-Length (`{1, 3, 5, 15} * 2^k`) STFT Overlap-Add Frame Processor (`Framewise.DFT.Ne`)
//

import Accelerate
import Auxiliary
import CoreMedia
import Foundation
import Numerics

extension Framewise {
	public enum DFT {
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
				let minLen = max(16, (winLen * Int(margin.numerator) - 1) / max(1, Int(margin.denominator)) + 1)
				let frame = [1, 3, 5, 15].compactMap { f in
					(4...20).lazy.map { f * (1 << $0) }.first { minLen <= $0 }
				}.min() ?? (1 << (Int.bitWidth - (minLen - 1).leadingZeroBitCount))

				guard let rawFwd = vDSP_DFT_zop_CreateSetupD(nil, vDSP_Length(frame), .FORWARD),
					  let rawInv = vDSP_DFT_zop_CreateSetupD(rawFwd, vDSP_Length(frame), .INVERSE) else {
					throw DSPError.allocationFailed("vDSP_DFT_zop_CreateSetupD(\(frame))")
				}
				let fwdSetup = Autorelease.Opaque(pointer: rawFwd) { vDSP_DFT_DestroySetupD($0) }
				let invSetup = Autorelease.Opaque(pointer: rawInv) { vDSP_DFT_DestroySetupD($0) }

				let normScale = scale / Float64(frame)
				let synthWin = win.map { $0 * normScale }
				let hop = stride.hopSamples(windowLength: winLen, sampleRate: sampleRate)
				let worker = try value(interval, frame)

				let period = capacity + frame * 2
				let olaBuffer = Buffer(stream: outCh + inCh, period: period)
				let splitPlanes = (inCh + outCh) * 2
				let dftStorage = Buffer(stream: splitPlanes, period: frame)
				let views = Views(storage: dftStorage, inCh: inCh, outCh: outCh, frame: frame)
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
					guard n > 0 else { return }
					let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: inCh, frameCount: n, stride: n)
					upstream.render(ctx.advancingWorkspace(by: inElemBytes), inBuf)

					let memory = views.storage.start
					let ob = olaBuffer.start
					let ib = ob.advanced(by: outCh * period)
					let cursor = max(0, Int(ctx.sampleTime))

					for ch in 0..<inCh {
						Framewise.Ring.writeInput(
							from: UnsafePointer(inBuf.channelPointer(ch)),
							into: ib.advanced(by: ch * period),
							period: period,
							startIndex: cursor + winLen,
							count: n
						)
					}

					let lower = ((cursor - 1) / hop + 1) * hop
					let upper = ((cursor + n - 1) / hop + 1) * hop
					win.withUnsafeBufferPointer { winBuf in
						synthWin.withUnsafeBufferPointer { sWinBuf in
							let winPtr = winBuf.baseAddress!
							let sWinPtr = sWinBuf.baseAddress!
							for off in Swift.stride(from: lower, to: upper, by: hop) {
								Float64.Zero(x: memory, inc: 1, length: splitPlanes * frame)
								for ch in 0..<inCh {
									guard let ir = views.irSlice[ch].baseAddress,
										  let ii = views.iiSlice[inCh + ch].baseAddress else { continue }
									Framewise.Ring.gatherWindowedF64(
										from: UnsafePointer(ib.advanced(by: ch * period)),
										period: period,
										startIndex: off,
										window: winPtr,
										into: ir,
										winLen: winLen
									)
									vDSP_DFT_ExecuteD(fwdSetup.pointer, UnsafePointer(ir), UnsafePointer(ii), ir, ii)
								}
								worker(CMTimeMultiply(interval, multiplier: Int32(clamping: off)), views.irSlice, views.iiSlice, &views.orSlice, &views.oiSlice)
								for ch in 0..<outCh {
									guard let orPtr = views.orSlice[2 * inCh + ch].baseAddress,
										  let oiPtr = views.oiSlice[2 * inCh + outCh + ch].baseAddress else { continue }
									vDSP_DFT_ExecuteD(invSetup.pointer, UnsafePointer(orPtr), UnsafePointer(oiPtr), orPtr, oiPtr)
									Framewise.Ring.overlapAddF64(
										from: UnsafePointer(orPtr),
										synthWindow: sWinPtr,
										into: ob.advanced(by: ch * period),
										period: period,
										startIndex: off,
										winLen: winLen
									)
								}
							}
						}
					}

					for ch in 0..<outCh {
						Framewise.Ring.drainAndClear(
							from: ob.advanced(by: ch * period),
							period: period,
							startIndex: cursor,
							into: out.channelPointer(ch),
							count: n
						)
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(source: _weakenStreamBackEdges(source, targeting: ids), window: window, stride: stride, margin: margin, count: count, scale: scale, value: value)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Ne<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), window: window, stride: stride, margin: margin, count: count, scale: scale, value: value)
				}
				return _weakeningBackEdges(targeting: ids)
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
	factor scale: Float64 = 1,
	ioproc value: @escaping @Sendable (CMTime, Int) throws -> @Sendable (
		CMTime,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>
	) -> Void
) -> Framewise.DFT.Ne<S> {
	Framewise.DFT.Ne(source: source, window: window, stride: stride, margin: margin, count: count, scale: scale, value: value)
}

public func framewise<S: Stream>(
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
) -> Framewise.DFT.Ne<S> {
	Framewise.DFT.Ne(source: source, window: window, stride: stride, margin: margin, count: count, scale: scale) { _, _ in value }
}

//
//  PitchShift.swift
//  MUTE.BSP — Real-Time Phase-Vocoder Pitch Shifter (`PitchShift.Kr`)
//

import Accelerate.vecLib
import CoreMedia
import DSP
import Foundation
import Signal
import Synchronization

public enum PitchShift {
	private final class FFTSetupHolder: @unchecked Sendable {
		let setup: FFTSetupD
		let log2n: vDSP_Length

		init?(log2n: Int) {
			guard let s = vDSP_create_fftsetupD(vDSP_Length(log2n), FFTRadix(kFFTRadix2)) else { return nil }
			self.setup = s
			self.log2n = vDSP_Length(log2n)
		}

		deinit {
			vDSP_destroy_fftsetupD(setup)
		}
	}

	public struct Kr<Source: DSP.Stream, Rate: Signal<Float64>>: DSP.Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let window: Framewise.Window
		public let span: Float64
		public let rate: Rate

		public init(source: Source, window: Framewise.Window, span: Float64, rate: Rate) {
			self.source = source
			self.window = window
			self.span = span
			self.rate = rate
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let chCount = upstream.count
			let log2n = 12
			let frame = 1 << log2n
			let shift = 1 << (log2n - 4)
			var win = [Float64](repeating: 0.0, count: frame)
			vDSP.formWindow(usingSequence: .hanningDenormalized, result: &win, isHalfWindow: false)
			let winConst = win

			guard let dft = FFTSetupHolder(log2n: log2n) else {
				throw DSPError.allocationFailed("PitchShift FFTSetupD")
			}

			let iRing = Buffer(stream: chCount, period: capacity + frame)
			let oRing = Buffer(stream: chCount, period: capacity + frame)

			let factorBox = ScalarMailbox<Float64>(initial: 1.0)
			let bag = SubscriptionBag()
			bag.insert(rate.subscribe { [factorBox] val in
				factorBox.write(max(0.5, min(2.0, val)))
			})

			let inF64Bytes = align64(chCount * capacity * MemoryLayout<Float64>.stride)
			let fftWorkBytes = align64((3 * chCount + 4) * frame * MemoryLayout<Float64>.stride)
			let totalScratch = inF64Bytes + fftWorkBytes

			return DSP.Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) {
					Float64.Zero(x: iRing.start, inc: 1, length: iRing.stream * iRing.period)
					Float64.Zero(x: oRing.start, inc: 1, length: oRing.stream * oRing.period)
				}
				let n = ctx.frameCount
				let factor = withExtendedLifetime(bag) { factorBox.read() }
				let offset = Int(ctx.sampleTime)
				let subCtx = ctx.advancingWorkspace(by: totalScratch)

				upstream.render(subCtx, out)

				let f64Block = ws.assumingMemoryBound(to: Float64.self)
				for ch in 0..<chCount {
					let src = out.channelPointer(ch)
					let dst = f64Block.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
				}
				iRing.copy(cursor: offset + frame, length: n, source: UnsafePointer(f64Block), stride: n)

				let workBase = ws.advanced(by: inF64Bytes).assumingMemoryBound(to: Float64.self)
				var z = DSPDoubleSplitComplex(
					realp: workBase,
					imagp: workBase.advanced(by: chCount * frame)
				)
				let lambda = workBase.advanced(by: 2 * chCount * frame)
				var w = DSPDoubleSplitComplex(
					realp: workBase.advanced(by: 3 * chCount * frame),
					imagp: workBase.advanced(by: (3 * chCount + 2) * frame)
				)

				let remain = offset + shift - 1
				let startCur = remain - ((remain % shift + shift) % shift)
				let totalBins = chCount * frame
				for cur in Swift.stride(from: startCur, to: offset + n, by: shift) {
					Float64.Ramp(initial: Float64(cur), increment: factor, result: lambda, inc: 1, length: frame)

					iRing.read(cursor: UnsafePointer(lambda), length: frame, target: z.realp, stride: frame)
					winConst.withUnsafeBufferPointer { winBuf in
						let wp = winBuf.baseAddress!
						for ch in 0..<chCount {
							let r = z.realp.advanced(by: ch * frame)
							Float64.Mul(x: UnsafePointer(r), inc: 1, y: wp, inc: 1, z: r, inc: 1, length: frame)
						}
					}
					Float64.Zero(x: z.imagp, inc: 1, length: totalBins)
					vDSP_fftm_ziptD(dft.setup, &z, 1, vDSP_Stride(frame), &w, dft.log2n, vDSP_Length(chCount), FFTDirection(kFFTDirection_Forward))
					vDSP_zvabsD(&z, 1, lambda, 1, vDSP_Length(totalBins))

					oRing.copy(cursor: cur, length: frame, target: z.realp, stride: frame)
					winConst.withUnsafeBufferPointer { winBuf in
						let wp = winBuf.baseAddress!
						for ch in 0..<chCount {
							let r = z.realp.advanced(by: ch * frame)
							Float64.Mul(x: UnsafePointer(r), inc: 1, y: wp, inc: 1, z: r, inc: 1, length: frame)
						}
					}
					Float64.Zero(x: z.imagp, inc: 1, length: totalBins)
					vDSP_fftm_ziptD(dft.setup, &z, 1, vDSP_Stride(frame), &w, dft.log2n, vDSP_Length(chCount), FFTDirection(kFFTDirection_Forward))
					vDSP_zvphasD(&z, 1, z.imagp, 1, vDSP_Length(totalBins))

					Float64.sincos(UnsafePointer(z.imagp), 1, z.imagp, 1, z.realp, 1, totalBins)
					Float64.Mul(x: UnsafePointer(lambda), inc: 1, y: UnsafePointer(z.realp), inc: 1, z: z.realp, inc: 1, length: totalBins)
					Float64.Mul(x: UnsafePointer(lambda), inc: 1, y: UnsafePointer(z.imagp), inc: 1, z: z.imagp, inc: 1, length: totalBins)
					vDSP_fftm_ziptD(dft.setup, &z, 1, vDSP_Stride(frame), &w, dft.log2n, vDSP_Length(chCount), FFTDirection(kFFTDirection_Inverse))
					Float64.Scale(x: UnsafePointer(z.realp), inc: 1, y: 1.0 / Float64(frame), z: z.realp, inc: 1, length: totalBins)
					winConst.withUnsafeBufferPointer { winBuf in
						oRing.merge(cursor: cur, length: frame, window: winBuf.baseAddress!, source: UnsafePointer(z.realp), stride: frame)
					}
				}

				oRing.copy(cursor: offset, length: n, target: f64Block, stride: n)
				oRing.flush(cursor: offset, length: n)
				for ch in 0..<chCount {
					let src = f64Block.advanced(by: ch * n)
					let dst = out.channelPointer(ch)
					if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), window: window, span: span, rate: rate)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Kr<AnyStream<Element>, Rate>(source: _weakenChildErased(source, targeting: ids), window: window, span: span, rate: rate)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func pitchshift<S: DSP.Stream, Rate: Signal<Float64>>(
	_ source: S,
	rate: Rate
) -> PitchShift.Kr<S, Rate> {
	PitchShift.Kr(source: source, window: .hanning(4096 as Samples), span: 1.0, rate: rate)
}

public func pitchshift<S: DSP.Stream>(
	_ source: S,
	rate: Float64
) -> PitchShift.Kr<S, JustSignal<Float64>> {
	pitchshift(source, rate: JustSignal(rate))
}

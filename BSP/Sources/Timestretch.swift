//
//  Timestretch.swift
//  MUTE.BSP — Phase-Locked Overlap-Add Time Stretcher (`Timestretch.He` & `Buffer.timestretch`)
//

import Accelerate.vecLib
import CoreMedia
import DSP
import Foundation
import Numerics

public enum Timestretch {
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

	public struct He<Source: BufferReadable, Factor: RationalNumber & Sendable>: DSP.Stream, _GraphRewrite {
		public typealias Element = Source.Sample
		public let source: Source
		public let factor: Factor

		public init(source: Source, factor: Factor) {
			self.source = source
			self.factor = factor
		}

		@inlinable
		public var count: Int { source.streamCount }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let (chCount, srcRing, prepare) = try source._compileRingReader(sampleRate: sampleRate, capacity: capacity)
			let log2n = 13
			let frame = 1 << log2n
			let shift = 1 << (log2n - 3)
			guard let dft = FFTSetupHolder(log2n: log2n) else {
				throw DSPError.allocationFailed("Timestretch FFTSetupD")
			}

			var win = [Float64](repeating: 0.0, count: frame)
			vDSP.formWindow(usingSequence: .hanningDenormalized, result: &win[0..<(frame / 2)], isHalfWindow: false)
			let winConst = win

			let target = Buffer(stream: chCount, period: capacity + frame)
			let num = max(1, Int(factor.numerator))
			let den = max(1, Int(factor.denominator))

			let framePlanesBytes = align64(chCount * frame * MemoryLayout<Element>.stride)
			let f64BlockBytes = align64(chCount * capacity * MemoryLayout<Float64>.stride)
			let fftWorkBytes = align64((3 * chCount + 4) * frame * MemoryLayout<Float64>.stride)
			let totalScratch = framePlanesBytes + f64BlockBytes + fftWorkBytes

			return DSP.Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) {
					Float64.Zero(x: target.start, inc: 1, length: target.stream * target.period)
				}
				let n = ctx.frameCount
				let cursor = Int(ctx.sampleTime)
				let remain = cursor + shift - 1
				let startOff = remain - ((remain % shift + shift) % shift)

				let elemFrameBuf = PlanarMutableBuffer<Element>.fromWorkspace(
					ws,
					byteOffset: 0,
					channelCount: chCount,
					frameCount: frame,
					stride: frame
				)
				let f64OutBlock = ws.advanced(by: framePlanesBytes).assumingMemoryBound(to: Float64.self)
				let workBase = ws.advanced(by: framePlanesBytes + f64BlockBytes).assumingMemoryBound(to: Float64.self)

				var z = DSPDoubleSplitComplex(
					realp: workBase,
					imagp: workBase.advanced(by: chCount * frame)
				)
				let lambda = workBase.advanced(by: 2 * chCount * frame)
				var w = DSPDoubleSplitComplex(
					realp: workBase.advanced(by: 3 * chCount * frame),
					imagp: workBase.advanced(by: (3 * chCount + 2) * frame)
				)

				for off in Swift.stride(from: startOff, to: cursor + n, by: shift) {
					let convey = (off * den) / num
					let prepCtx = RenderContext<Element>(
						sampleTime: Int64(convey + frame - capacity),
						frameCount: capacity,
						flags: ctx.flags
					)
					prepare(prepCtx)
					srcRing.readWindow(startSample: Int64(convey), into: elemFrameBuf, frameCount: frame)

					winConst.withUnsafeBufferPointer { winBuf in
						let wp = winBuf.baseAddress!
						for ch in 0..<chCount {
							let s = UnsafePointer(elemFrameBuf.channelPointer(ch))
							let d = z.realp.advanced(by: ch * frame)
							Element.Copy(x: s, inc: 1, y: d, inc: 1, length: frame)
							Float64.Mul(x: UnsafePointer(d), inc: 1, y: wp, inc: 1, z: d, inc: 1, length: frame)
						}
					}
					vDSP_vclrD(z.imagp, 1, vDSP_Length(chCount * frame))
					vDSP_fftm_ziptD(dft.setup, &z, 1, vDSP_Stride(frame), &w, dft.log2n, vDSP_Length(chCount), FFTDirection(kFFTDirection_Forward))
					vDSP_zvabsD(&z, 1, lambda, 1, vDSP_Length(chCount * frame))

					target.copy(cursor: off, length: frame, target: z.realp, stride: frame)
					winConst.withUnsafeBufferPointer { winBuf in
						let wp = winBuf.baseAddress!
						for ch in 0..<chCount {
							let d = z.realp.advanced(by: ch * frame)
							Float64.Mul(x: UnsafePointer(d), inc: 1, y: wp, inc: 1, z: d, inc: 1, length: frame)
						}
					}
					vDSP_vclrD(z.imagp, 1, vDSP_Length(chCount * frame))
					vDSP_fftm_ziptD(dft.setup, &z, 1, vDSP_Stride(frame), &w, dft.log2n, vDSP_Length(chCount), FFTDirection(kFFTDirection_Forward))
					vDSP_zvphasD(&z, 1, z.imagp, 1, vDSP_Length(chCount * frame))

					let totalBins = chCount * frame
					Float64.sincos(UnsafePointer(z.imagp), 1, z.imagp, 1, z.realp, 1, totalBins)
					Float64.Mul(x: UnsafePointer(lambda), inc: 1, y: UnsafePointer(z.realp), inc: 1, z: z.realp, inc: 1, length: totalBins)
					Float64.Mul(x: UnsafePointer(lambda), inc: 1, y: UnsafePointer(z.imagp), inc: 1, z: z.imagp, inc: 1, length: totalBins)
					vDSP_fftm_ziptD(dft.setup, &z, 1, vDSP_Stride(frame), &w, dft.log2n, vDSP_Length(chCount), FFTDirection(kFFTDirection_Inverse))

					Float64.Scale(x: UnsafePointer(z.realp), inc: 1, y: 1.0 / Float64(frame), z: z.realp, inc: 1, length: totalBins)
					winConst.withUnsafeBufferPointer { winBuf in
						target.blend(cursor: off, length: frame, weight: winBuf.baseAddress!, source: UnsafePointer(z.realp), stride: frame)
					}
				}

				target.copy(cursor: cursor, length: n, target: f64OutBlock, stride: n)
				target.flush(cursor: cursor, length: n)
				for ch in 0..<chCount {
					let src = f64OutBlock.advanced(by: ch * n)
					let dst = out.channelPointer(ch)
					if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			if let rw = source as? any _GraphRewrite {
				rw._collectAnchors(into: &anchors)
			}
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			if let rw = source as? any _GraphRewrite,
			   let same = rw._weakeningBackEdges(targeting: ids) as? Source {
				return Self(source: same, factor: factor)
			}
			return self
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if let lazy = source as? Buffer.Lazy<Element>, ids.contains(lazy._anchorID) {
				return He<Buffer.Tap<Element>, Factor>(source: lazy.tap, factor: factor)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func timestretch<Source: BufferReadable, Factor: RationalNumber & Sendable>(
	_ source: Source,
	rate factor: Factor
) -> Timestretch.He<Source, Factor> {
	Timestretch.He(source: source, factor: factor)
}

@_disfavoredOverload
public func timestretch<Source: BufferReadable>(
	_ source: Source,
	rate factor: Rational128
) -> Timestretch.He<Source, Rational128> {
	Timestretch.He(source: source, factor: factor)
}

extension Buffer {
	@inlinable
	public func timestretch(ratio: some RationalNumber<some Numeric>, to target: Buffer, log2n: Int = 14) {
		let frame = 1 << log2n
		let shift = 1 << (log2n - 4)
		let chCount = Swift.min(stream, target.stream)
		guard let dft = vDSP_create_fftsetupD(vDSP_Length(log2n), FFTRadix(kFFTRadix2)) else { return }
		defer { vDSP_destroy_fftsetupD(dft) }
		target.flush(cursor: 0, length: target.period)

		withUnsafeTemporaryAllocation(of: Float64.self, capacity: (3 * chCount + 5) * frame) { buf in
			let base = buf.baseAddress!
			var x = DSPDoubleSplitComplex(
				realp: base,
				imagp: base.advanced(by: chCount * frame)
			)
			let z = base.advanced(by: 2 * chCount * frame)
			var y = DSPDoubleSplitComplex(
				realp: base.advanced(by: 3 * chCount * frame),
				imagp: base.advanced(by: (3 * chCount + 2) * frame)
			)
			let w = base.advanced(by: (3 * chCount + 4) * frame)

			vDSP_vclrD(w, 1, vDSP_Length(frame))
			vDSP_hann_windowD(w, vDSP_Length(frame / 4), Int32(vDSP_HANN_DENORM))

			for cursor in Swift.stride(from: 0, to: Swift.max(0, target.period - frame), by: shift) {
				let lower = Swift.min((cursor * Int(ratio.denominator)) / Swift.max(1, Int(ratio.numerator)), period)
				let upper = Swift.min(lower + frame, period)
				let fetchRange = lower..<upper
				let clearRange = fetchRange.count..<frame

				copy(cursor: fetchRange.lowerBound, length: fetchRange.count, target: x.realp, stride: frame)
				for r in Swift.stride(from: x.realp, to: x.realp.advanced(by: chCount * frame), by: frame) {
					if !clearRange.isEmpty {
						vDSP_vclrD(r.advanced(by: clearRange.lowerBound), 1, vDSP_Length(clearRange.count))
					}
					vDSP_vmulD(r, 1, w, 1, r, 1, vDSP_Length(frame))
				}
				vDSP_vclrD(x.imagp, 1, vDSP_Length(chCount * frame))
				vDSP_fftm_ziptD(dft, &x, 1, vDSP_Stride(frame), &y, vDSP_Length(log2n), vDSP_Length(chCount), FFTDirection(kFFTDirection_Forward))
				vDSP_zvabsD(&x, 1, z, 1, vDSP_Length(chCount * frame))

				target.copy(cursor: cursor, length: frame, target: x.realp, stride: frame)
				for r in Swift.stride(from: x.realp, to: x.realp.advanced(by: chCount * frame), by: frame) {
					vDSP_vmulD(r, 1, w, 1, r, 1, vDSP_Length(frame))
				}
				vDSP_vclrD(x.imagp, 1, vDSP_Length(chCount * frame))
				vDSP_fftm_ziptD(dft, &x, 1, vDSP_Stride(frame), &y, vDSP_Length(log2n), vDSP_Length(chCount), FFTDirection(kFFTDirection_Forward))
				vDSP_zvphasD(&x, 1, x.imagp, 1, vDSP_Length(chCount * frame))

				let totalBins = chCount * frame
				Float64.sincos(UnsafePointer(x.imagp), 1, x.imagp, 1, x.realp, 1, totalBins)
				Float64.Mul(x: UnsafePointer(z), inc: 1, y: UnsafePointer(x.realp), inc: 1, z: x.realp, inc: 1, length: totalBins)
				Float64.Mul(x: UnsafePointer(z), inc: 1, y: UnsafePointer(x.imagp), inc: 1, z: x.imagp, inc: 1, length: totalBins)
				vDSP_fftm_ziptD(dft, &x, 1, vDSP_Stride(frame), &y, vDSP_Length(log2n), vDSP_Length(chCount), FFTDirection(kFFTDirection_Inverse))
				Float64.Scale(x: UnsafePointer(x.realp), inc: 1, y: 1.0 / Float64(frame), z: x.realp, inc: 1, length: totalBins)
				target.blend(cursor: cursor, length: frame, weight: UnsafePointer(w), source: UnsafePointer(x.realp), stride: frame)
			}
		}
	}
}

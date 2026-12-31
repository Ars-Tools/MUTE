//
//  Filter+Spectral.swift
//  MUTE.DSP — Overlap-Save Frequency-Domain Complex Transfer Filter (`SpectralFilter.Kr`)
//

import Accelerate
import Darwin
import Foundation
import Numerics
import Signal

public enum SpectralFilter {
	@usableFromInline
	final class FFTSetupBox: @unchecked Sendable {
		@usableFromInline let setup: FFTSetupD
		@usableFromInline let log2n: vDSP_Length
		@usableFromInline let frame: Int

		@usableFromInline
		init?(log2n: Int) {
			guard let s = vDSP_create_fftsetupD(vDSP_Length(log2n), FFTRadix(kFFTRadix2)) else { return nil }
			self.setup = s
			self.log2n = vDSP_Length(log2n)
			self.frame = 1 << log2n
		}

		deinit {
			vDSP_destroy_fftsetupD(setup)
		}
	}

	public struct Kr<Source: Stream, Spectrum: AccelerateBuffer & Collection & Sendable, Updates: Signal>: Stream, _GraphRewrite
	where Spectrum.Element == Complex128, Updates.Element == (Int, Spectrum) {
		public typealias Element = Source.Element
		public let source: Source
		public let spectrum: Updates
		public let extent: SIMD2<Int>

		public init(source: Source, spectrum: Updates, extent: SIMD2<Int>) {
			self.source = source
			self.spectrum = spectrum
			self.extent = extent
		}

		@inlinable
		public var count: Int { previewBroadcastCount(source.count, extent.x) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let fr = extent.x
			let fc = max(1, extent.y)
			let xk = try source(sampleRate: sampleRate, capacity: capacity)
			let sr = xk.count
			let rr = try strictBroadcast(lhs: sr, rhs: fr)

			let overlap = max(0, fc - 1)
			let minLen = max(4, capacity + overlap)
			let log2n = Int.bitWidth - (minLen - 1).leadingZeroBitCount
			let frame = 1 << log2n
			guard let fftBox = FFTSetupBox(log2n: log2n) else {
				throw DSPError.allocationFailed("vDSP_create_fftsetupD(\(log2n))")
			}

			let nyquist = frame / 2
			let scale = 1.0 / Float64(frame)
			// Packed real/imag per filter channel (`fr * 2 * frame`):
			let mailbox = TripleBufferMailbox<Float64>(count: fr * 2 * frame, repeating: 0.0)
			let bag = SubscriptionBag()
			bag.insert(spectrum.subscribe { [mailbox] chIdx, spec in
				guard chIdx >= 0 && chIdx < fr else { return }
				mailbox.writeBatch { staging in
					let rBase = chIdx * 2 * frame
					let iBase = rBase + frame
					for k in 0..<(2 * frame) { staging[rBase + k] = 0.0 }
					let posCount = min(spec.count, nyquist + 1)
					spec.withUnsafeBufferPointer { buf in
						for k in 0..<posCount {
							staging[rBase + k] = buf[k].real * scale
							staging[iBase + k] = buf[k].imag * scale
						}
					}
					staging[iBase] = 0.0
					staging[iBase + nyquist] = 0.0
					for k in 1..<nyquist {
						staging[rBase + frame - k] = staging[rBase + k]
						staging[iBase + frame - k] = -staging[iBase + k]
					}
				}
			})

			let history = Oversample.OverlapHistory<Float64>(channels: sr, overlap: overlap)
			// Workspace: `[srcBuf(sr * capacity Element)] + [splitComplex scratch (6 * frame Float64)]`:
			let srcBytes = align64(sr * capacity * MemoryLayout<Element>.stride)
			let fftScratchBytes = align64(6 * frame * MemoryLayout<Float64>.stride)
			let totalScratch = srcBytes + fftScratchBytes

			return Kernel(
				count: rr,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + xk.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) {
					history.reset()
				}
				let n = ctx.frameCount
				let srcBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: sr, frameCount: n, stride: n)
				xk.render(ctx.advancingWorkspace(by: totalScratch), srcBuf)

				let dWork = ws.advanced(by: srcBytes).assumingMemoryBound(to: Float64.self)
				let tr = dWork.advanced(by: 0 * frame)
				let ti = dWork.advanced(by: 1 * frame)
				let frp = dWork.advanced(by: 2 * frame)
				let fip = dWork.advanced(by: 3 * frame)
				let wr = dWork.advanced(by: 4 * frame)
				let wi = dWork.advanced(by: 5 * frame)

				withExtendedLifetime(bag) {
					let hSpecBase = mailbox.readPointer()
					for ch in 0..<rr {
						let inCh = (sr == 1) ? 0 : ch
						let fltCh = (fr == 1) ? 0 : ch
						Float64.Zero(x: tr, inc: 1, length: frame)
						Float64.Zero(x: ti, inc: 1, length: frame)
						if overlap > 0 {
							Float64.Copy(x: UnsafePointer(history.history.advanced(by: inCh * overlap)), inc: 1, y: tr, inc: 1, length: overlap)
						}
						let inPtr = srcBuf.channelPointer(inCh)
						for i in 0..<n { tr[overlap + i] = inPtr[i].float64 }

						var timeSplit = DSPDoubleSplitComplex(realp: tr, imagp: ti)
						var freqSplit = DSPDoubleSplitComplex(realp: frp, imagp: fip)
						var workSplit = DSPDoubleSplitComplex(realp: wr, imagp: wi)
						vDSP_fft_zoptD(fftBox.setup, &timeSplit, 1, &freqSplit, 1, &workSplit, fftBox.log2n, FFTDirection(kFFTDirection_Forward))

						let hr = UnsafeMutablePointer(mutating: hSpecBase.advanced(by: fltCh * 2 * frame))
						let hi = UnsafeMutablePointer(mutating: hr.advanced(by: frame))
						var hSplit = DSPDoubleSplitComplex(realp: hr, imagp: hi)
						vDSP_zvmulD(&freqSplit, 1, &hSplit, 1, &freqSplit, 1, vDSP_Length(frame), 1)
						vDSP_fft_ziptD(fftBox.setup, &freqSplit, 1, &workSplit, fftBox.log2n, FFTDirection(kFFTDirection_Inverse))

						let dst = out.channelPointer(ch)
						for i in 0..<n { dst[i] = Element(frp[overlap + i]) }
					}
				}

				if overlap > 0 {
					for inCh in 0..<sr {
						let histPtr = history.history.advanced(by: inCh * overlap)
						let srcPtr = srcBuf.channelPointer(inCh)
						if n >= overlap {
							for k in 0..<overlap { histPtr[k] = srcPtr[n - overlap + k].float64 }
						} else {
							let keep = overlap - n
							Darwin.memmove(histPtr, histPtr.advanced(by: n), keep * MemoryLayout<Float64>.stride)
							for k in 0..<n { histPtr[keep + k] = srcPtr[k].float64 }
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), spectrum: spectrum, extent: extent)
		}
	}
}

public func filter<S: Stream, Spectrum, Updates>(
	_ source: S,
	spectrum: Updates,
	extent: SIMD2<Int>
) -> SpectralFilter.Kr<S, Spectrum, Updates>
where Spectrum: AccelerateBuffer & Collection & Sendable, Spectrum.Element == Complex128, Updates: Signal<(Int, Spectrum)> {
	SpectralFilter.Kr(source: source, spectrum: spectrum, extent: extent)
}

public func filter<S: Stream, Spectra, Spectrum>(
	_ source: S,
	spectrum: Spectra,
	length: Int
) -> SpectralFilter.Kr<S, Spectrum, SequenceSignal<Array<(Int, Spectrum)>>>
where Spectra: Collection & Sendable, Spectra.Element == Spectrum, Spectrum: AccelerateBuffer & Collection & Sendable, Spectrum.Element == Complex128 {
	SpectralFilter.Kr(source: source, spectrum: spectrum.indexedSignal(), extent: SIMD2<Int>(spectrum.count, length))
}

public func filter<S: Stream, Spectrum>(
	_ source: S,
	spectrum: Spectrum,
	length: Int
) -> SpectralFilter.Kr<S, Spectrum, SequenceSignal<Array<(Int, Spectrum)>>>
where Spectrum: AccelerateBuffer & Collection & Sendable, Spectrum.Element == Complex128 {
	filter(source, spectrum: CollectionOfOne(spectrum), length: length)
}

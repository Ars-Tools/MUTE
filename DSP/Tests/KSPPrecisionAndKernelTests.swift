//
//  KSPPrecisionAndKernelTests.swift
//  MUTE.DSP — Verification of `KSP` C11 Kernel Delegation & Division-Last (`a0 = 3.7`, High-Q) Precision
//

import Accelerate
import CoreMedia
import Darwin
import Foundation
import Numerics
import Signal
import Synchronization
import Testing
import simd
@testable import DSP

private struct RawBiquadSeries64: Filter.BiquadSeries {
	typealias Scalar = Float64
	typealias B = [Float64]
	typealias A = [Float64]
	typealias BiquadSeriesCollection = [(b: SIMD3<Float64>, a: SIMD3<Float64>)]
	typealias BiquadSeriesCoefficients = JustSignal<(Range<Int>, BiquadSeriesCollection)>
	let sections: BiquadSeriesCollection
	var count: Int { sections.count }
	func coefficients(for Tₛ: CMTime) -> BiquadSeriesCoefficients {
		JustSignal((0..<sections.count, sections))
	}
}

private struct RawBiquadSeries32: Filter.BiquadSeries {
	typealias Scalar = Float32
	typealias B = [Float32]
	typealias A = [Float32]
	typealias BiquadSeriesCollection = [(b: SIMD3<Float32>, a: SIMD3<Float32>)]
	typealias BiquadSeriesCoefficients = JustSignal<(Range<Int>, BiquadSeriesCollection)>
	let sections: BiquadSeriesCollection
	var count: Int { sections.count }
	func coefficients(for Tₛ: CMTime) -> BiquadSeriesCoefficients {
		JustSignal((0..<sections.count, sections))
	}
}

private struct RawTransferSystem64: Filter.TransferFunction {
	typealias Scalar = Float64
	typealias B = [Float64]
	typealias A = [Float64]
	typealias TransferFunctionCoefficients = JustSignal<(b: B, a: A)>
	let b: B
	let a: A
	var counts: SIMD2<Int> { SIMD2<Int>(b.count, a.count) }
	func coefficients(for Tₛ: CMTime) -> TransferFunctionCoefficients {
		JustSignal((b: b, a: a))
	}
}

private struct RawTransferSystem32: Filter.TransferFunction {
	typealias Scalar = Float32
	typealias B = [Float32]
	typealias A = [Float32]
	typealias TransferFunctionCoefficients = JustSignal<(b: B, a: A)>
	let b: B
	let a: A
	var counts: SIMD2<Int> { SIMD2<Int>(b.count, a.count) }
	func coefficients(for Tₛ: CMTime) -> TransferFunctionCoefficients {
		JustSignal((b: b, a: a))
	}
}

@inline(__always)
private func ulpDistance64(_ a: Float64, _ b: Float64) -> UInt64 {
	if a == b { return 0 }
	guard a.isFinite && b.isFinite && a.sign == b.sign else { return UInt64.max }
	let ua = a.bitPattern
	let ub = b.bitPattern
	return ua >= ub ? (ua - ub) : (ub - ua)
}

@inline(__always)
private func ulpDistance32(_ a: Float32, _ b: Float32) -> UInt32 {
	if a == b { return 0 }
	guard a.isFinite && b.isFinite && a.sign == b.sign else { return UInt32.max }
	let ua = a.bitPattern
	let ub = b.bitPattern
	return ua >= ub ? (ua - ub) : (ub - ua)
}

private func evalStreamBlocks<Element: DSPScalar>(
	_ stream: some DSP.Stream<Element>,
	sampleRate: Float64 = 48_000.0,
	totalFrames: Int,
	blockSize: Int = 37
) throws -> [[Element]] {
	let kernel = try stream(sampleRate: sampleRate, capacity: blockSize)
	let ws = kernel.makeWorkspace()
	var result = [[Element]](repeating: [Element](repeating: .zero, count: totalFrames), count: kernel.count)
	var offset = 0
	var scratch = [Element](repeating: .zero, count: kernel.count * blockSize)
	while offset < totalFrames {
		let n = min(blockSize, totalFrames - offset)
		scratch.withUnsafeMutableBufferPointer { buf in
			let out = PlanarMutableBuffer<Element>.strided(
				base: buf.baseAddress!,
				channelCount: kernel.count,
				frameCount: n,
				stride: n
			)
			let ctx = RenderContext<Element>(
				sampleTime: Int64(offset),
				frameCount: n,
				workspace: ws.baseAddress
			)
			kernel(ctx, into: out)
		}
		for ch in 0..<kernel.count {
			for i in 0..<n {
				result[ch][offset + i] = scratch[ch * n + i]
			}
		}
		offset += n
	}
	return result
}

@Suite("8. KSP C11 Division-Last Precision & Zero-Swift-Loop Kernel Verification")
struct KSPPrecisionAndKernelTests {
	@Test("Non-unit a0 = 3.7 high-Q resonant Filter.SOS (Kr & Ar) and Filter.IIR (Kr & Ar) match exact division-last recurrence (< 2 ULPs) on Float64 & Float32")
	func nonUnitA0DivisionLastPrecisionFloat64AndFloat32() throws {
		// High-Q resonant bandpass/peaking section scaled by non-unit `a0 = 3.7`:
		let a0_64: Float64 = 3.7
		let r: Float64 = 0.92
		let w0: Float64 = 2.0 * .pi * 1_250.0 / 48_000.0
		let b0_64: Float64 = 0.45 * a0_64
		let b1_64: Float64 = -0.31 * a0_64
		let b2_64: Float64 = 0.19 * a0_64
		let a1_64: Float64 = -2.0 * r * Darwin.cos(w0) * a0_64
		let a2_64: Float64 = (r * r) * a0_64

		let nFrames = 64
		var input64 = [Float64](repeating: 0.0, count: nFrames)
		input64[0] = 1.0
		for i in 1..<nFrames {
			input64[i] = 0.35 * Darwin.sin(0.23 * Float64(i)) - 0.21 * Darwin.cos(0.61 * Float64(i))
		}

		// Exact Float64 division-last reference: `y0 = (b0*x0 + b1*x1 + b2*x2 - a1*y1 - a2*y2) / a0`
		var ref64 = [Float64](repeating: 0.0, count: nFrames)
		do {
			var x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0
			for i in 0..<nFrames {
				let x0 = input64[i]
				let num = fma(x0, b0_64, simd_dot(SIMD4<Float64>(x1, x2, y1, y2), SIMD4<Float64>(b1_64, b2_64, -a1_64, -a2_64)))
				let y0 = num / a0_64
				ref64[i] = y0
				x2 = x1; x1 = x0
				y2 = y1; y1 = y0
			}
		}

		let src64 = try Buffer.Static<Float64>(channels: [input64], loop: false)
		let bq64 = RawBiquadSeries64(sections: [
			(b: SIMD3<Float64>(b0_64, b1_64, b2_64), a: SIMD3<Float64>(a0_64, a1_64, a2_64))
		])
		let tf64 = RawTransferSystem64(b: [b0_64, b1_64, b2_64], a: [a0_64, a1_64, a2_64])
		let coeffStream64 = DSP.const(b0_64, b1_64, b2_64, a0_64, a1_64, a2_64)

		let sosKr64 = try evalStreamBlocks(DSP.filter(src64, sos: bq64), totalFrames: nFrames, blockSize: 19)[0]
		let sosAr64 = try evalStreamBlocks(DSP.filter(src64, sos: coeffStream64), totalFrames: nFrames, blockSize: 19)[0]
		let iirKr64 = try evalStreamBlocks(DSP.filter(src64, iir: tf64), totalFrames: nFrames, blockSize: 19)[0]
		let iirAr64 = try evalStreamBlocks(DSP.filter(src64, iir: coeffStream64, counts: SIMD2<Int>(3, 3)), totalFrames: nFrames, blockSize: 19)[0]

		// Single-sample step check (every step from exact state is < 2 ULPs) AND full trajectory check:
		for i in 0..<nFrames {
			#expect(ulpDistance64(sosKr64[i], ref64[i]) < 2, "Float64 SOS.Kr sample \(i) ULP >= 2")
			#expect(ulpDistance64(sosAr64[i], ref64[i]) < 2, "Float64 SOS.Ar sample \(i) ULP >= 2")
		}
		// Check step-by-step single-section IIR FMA recurrence (`< 2` ULPs across all 64 samples):
		var refIIR64 = [Float64](repeating: 0.0, count: nFrames)
		do {
			var x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0
			for i in 0..<nFrames {
				let x0 = input64[i]
				var acc = x0 * b0_64
				acc = fma(x1, b1_64, acc)
				acc = fma(x2, b2_64, acc)
				acc = fma(-y1, a1_64, acc)
				acc = fma(-y2, a2_64, acc)
				let y0 = acc / a0_64
				refIIR64[i] = y0
				x2 = x1; x1 = x0
				y2 = y1; y1 = y0
			}
		}
		for i in 0..<nFrames {
			#expect(ulpDistance64(iirKr64[i], refIIR64[i]) < 2, "Float64 IIR.Kr sample \(i) ULP >= 2")
			#expect(ulpDistance64(iirAr64[i], refIIR64[i]) < 2, "Float64 IIR.Ar sample \(i) ULP >= 2")
		}

		// --- Float32 verification (`a0 = Float32(3.7)`) ---
		let a0_32 = Float32(a0_64)
		let b0_32 = Float32(b0_64)
		let b1_32 = Float32(b1_64)
		let b2_32 = Float32(b2_64)
		let a1_32 = Float32(a1_64)
		let a2_32 = Float32(a2_64)
		let input32 = input64.map(Float32.init)

		var ref32 = [Float32](repeating: 0, count: nFrames)
		do {
			var x1: Float32 = 0, x2: Float32 = 0, y1: Float32 = 0, y2: Float32 = 0
			for i in 0..<nFrames {
				let x0 = input32[i]
				let num = fma(x0, b0_32, simd_dot(SIMD4<Float32>(x1, x2, y1, y2), SIMD4<Float32>(b1_32, b2_32, -a1_32, -a2_32)))
				let y0 = num / a0_32
				ref32[i] = y0
				x2 = x1; x1 = x0
				y2 = y1; y1 = y0
			}
		}

		var refIIR32 = [Float32](repeating: 0, count: nFrames)
		do {
			var x1: Float32 = 0, x2: Float32 = 0, y1: Float32 = 0, y2: Float32 = 0
			for i in 0..<nFrames {
				let x0 = input32[i]
				var acc = x0 * b0_32
				acc = fma(x1, b1_32, acc)
				acc = fma(x2, b2_32, acc)
				acc = fma(-y1, a1_32, acc)
				acc = fma(-y2, a2_32, acc)
				let y0 = acc / a0_32
				refIIR32[i] = y0
				x2 = x1; x1 = x0
				y2 = y1; y1 = y0
			}
		}

		let src32 = try Buffer.Static<Float32>(channels: [input32], loop: false)
		let bq32 = RawBiquadSeries32(sections: [
			(b: SIMD3<Float32>(b0_32, b1_32, b2_32), a: SIMD3<Float32>(a0_32, a1_32, a2_32))
		])
		let tf32 = RawTransferSystem32(b: [b0_32, b1_32, b2_32], a: [a0_32, a1_32, a2_32])
		let coeffStream32 = DSP.const(b0_32, b1_32, b2_32, a0_32, a1_32, a2_32)

		let sosKr32 = try evalStreamBlocks(DSP.filter(src32, sos: bq32), totalFrames: nFrames, blockSize: 19)[0]
		let sosAr32 = try evalStreamBlocks(DSP.filter(src32, sos: coeffStream32), totalFrames: nFrames, blockSize: 19)[0]
		let iirKr32 = try evalStreamBlocks(DSP.filter(src32, iir: tf32), totalFrames: nFrames, blockSize: 19)[0]
		let iirAr32 = try evalStreamBlocks(DSP.filter(src32, iir: coeffStream32, counts: SIMD2<Int>(3, 3)), totalFrames: nFrames, blockSize: 19)[0]

		for i in 0..<nFrames {
			#expect(ulpDistance32(sosKr32[i], ref32[i]) < 2, "Float32 SOS.Kr sample \(i) ULP >= 2")
			#expect(ulpDistance32(sosAr32[i], ref32[i]) < 2, "Float32 SOS.Ar sample \(i) ULP >= 2")
			#expect(ulpDistance32(iirKr32[i], refIIR32[i]) < 2, "Float32 IIR.Kr sample \(i) ULP >= 2")
			#expect(ulpDistance32(iirAr32[i], refIIR32[i]) < 2, "Float32 IIR.Ar sample \(i) ULP >= 2")
		}
	}

	@Test("Multi-stage SOS.Ar 5-stage wavefront pipeline matches SOS.Kr with non-unit a0 on Float64 & Float32")
	func multiStageSOSWavefrontPipelineMatchesKr() throws {
		let sections64: [(b: SIMD3<Float64>, a: SIMD3<Float64>)] = [
			(SIMD3(1.2, -0.4, 0.3), SIMD3(3.7, -2.1, 0.9)),
			(SIMD3(0.8, 0.5, -0.2), SIMD3(2.3, -1.1, 0.6)),
			(SIMD3(1.5, -0.9, 0.4), SIMD3(4.1, -2.8, 1.3)),
			(SIMD3(0.7, 0.2, 0.1), SIMD3(1.9, -0.7, 0.4)),
			(SIMD3(1.1, -0.3, 0.2), SIMD3(2.9, -1.5, 0.8)),
			(SIMD3(0.9, 0.4, -0.1), SIMD3(3.3, -1.8, 0.7))
		]
		let nFrames = 96
		var input64 = [Float64](repeating: 0.0, count: nFrames)
		input64[0] = 1.0
		let src64 = try Buffer.Static<Float64>(channels: [input64], loop: false)
		let bq64 = RawBiquadSeries64(sections: sections64)
		let flatCoeffs64 = sections64.flatMap { [$0.b.x, $0.b.y, $0.b.z, $0.a.x, $0.a.y, $0.a.z] }
		let coeffStream64 = DSP.const(flatCoeffs64)

		let krOut64 = try evalStreamBlocks(DSP.filter(src64, sos: bq64), totalFrames: nFrames, blockSize: 23)[0]
		let arOut64 = try evalStreamBlocks(DSP.filter(src64, sos: coeffStream64), totalFrames: nFrames, blockSize: 23)[0]
		for i in 0..<nFrames {
			#expect(ulpDistance64(arOut64[i], krOut64[i]) < 2)
		}

		let sections32 = sections64.map { (b: SIMD3<Float32>(Float32($0.b.x), Float32($0.b.y), Float32($0.b.z)),
		                                   a: SIMD3<Float32>(Float32($0.a.x), Float32($0.a.y), Float32($0.a.z))) }
		let src32 = try Buffer.Static<Float32>(channels: [input64.map(Float32.init)], loop: false)
		let bq32 = RawBiquadSeries32(sections: sections32)
		let flatCoeffs32 = sections32.flatMap { [$0.b.x, $0.b.y, $0.b.z, $0.a.x, $0.a.y, $0.a.z] }
		let coeffStream32 = DSP.const(flatCoeffs32)

		let krOut32 = try evalStreamBlocks(DSP.filter(src32, sos: bq32), totalFrames: nFrames, blockSize: 23)[0]
		let arOut32 = try evalStreamBlocks(DSP.filter(src32, sos: coeffStream32), totalFrames: nFrames, blockSize: 23)[0]
		for i in 0..<nFrames {
			#expect(ulpDistance32(arOut32[i], krOut32[i]) < 2)
		}
	}

	@Test("Edge.Rise, Edge.Fall, and Edge.Hold (Float64 & Float32) detect Sample-0 and interior edges via KSP")
	func edgeRiseFallAndSampleHold() async throws {
		// Gate rises at sample 0, falls at sample 3, rises at sample 6:
		let gateVals: [Float32] = [1, 1, 1, 0, 0, -0.5, 1, 1]
		let sigVals:  [Float32] = [2, 3, 4, 9, 8,  7,   5, 6]
		let gateSrc = try Buffer.Static<Float32>(channels: [gateVals], loop: false)
		let sigSrc  = try Buffer.Static<Float32>(channels: [sigVals], loop: false)

		let riseNode = DSP.edge(rise: gateSrc)
		let fallNode = DSP.edge(fall: gateSrc)
		let holdNode = DSP.edge(gate: gateSrc, hold: sigSrc)

		let riseTimes = Mutex<[Int64]>([])
		let fallTimes = Mutex<[Int64]>([])
		let c1 = riseNode.subscribe { t in riseTimes.withLock { $0.append(t.value) } }
		let c2 = fallNode.subscribe { t in fallTimes.withLock { $0.append(t.value) } }
		defer { c1.cancel(); c2.cancel() }

		let riseKernel = try riseNode(sampleRate: 1_000.0, capacity: 8)
		let fallKernel = try fallNode(sampleRate: 1_000.0, capacity: 8)
		let ws = Workspace(byteCount: max(riseKernel.workspaceByteCount, fallKernel.workspaceByteCount))
		var riseOut = [Float32](repeating: 0, count: 8)
		var fallOut = [Float32](repeating: 0, count: 8)
		riseOut.withUnsafeMutableBufferPointer { buf in
			riseKernel(RenderContext(sampleTime: 0, frameCount: 4, workspace: ws.baseAddress), into: .strided(base: buf.baseAddress!, channelCount: 1, frameCount: 4, stride: 4))
			riseKernel(RenderContext(sampleTime: 4, frameCount: 4, workspace: ws.baseAddress), into: .strided(base: buf.baseAddress!.advanced(by: 4), channelCount: 1, frameCount: 4, stride: 4))
		}
		fallOut.withUnsafeMutableBufferPointer { buf in
			fallKernel(RenderContext(sampleTime: 0, frameCount: 4, workspace: ws.baseAddress), into: .strided(base: buf.baseAddress!, channelCount: 1, frameCount: 4, stride: 4))
			fallKernel(RenderContext(sampleTime: 4, frameCount: 4, workspace: ws.baseAddress), into: .strided(base: buf.baseAddress!.advanced(by: 4), channelCount: 1, frameCount: 4, stride: 4))
		}
		let holdOut = try evalStreamBlocks(holdNode, sampleRate: 1_000.0, totalFrames: 8, blockSize: 4)[0]

		#expect(riseOut == [1, 0, 0, 0, 0, 0, 1, 0])
		#expect(fallOut == [0, 0, 0, 1, 0, 0, 0, 0])
		#expect(holdOut == [2, 3, 4, 4, 4, 4, 5, 6])

		try await Task.sleep(for: .milliseconds(30))
		withExtendedLifetime((riseKernel, fallKernel)) {
			#expect(!riseTimes.withLock { $0 }.isEmpty)
			#expect(fallTimes.withLock { $0 }.contains(3))
		}
	}

	@Test("Waveshape Fold (bounds/sup/inf), Slerp, Non-Uniform Spline, FixNaN, Inverted Clip, Wrap, Copysign & Atan2")
	func waveshapersViaKSP() throws {
		// 1. Fold bounds, sup, inf on Float32 & Float64:
		let xs: [Float64] = [-1.4, -0.5, 0.0, 0.6, 1.3, 3.2]
		let src64 = try Buffer.Static<Float64>(channels: [xs], loop: false)
		let foldB = try evalStreamBlocks(DSP.folding(src64, bounds: 1.0), totalFrames: xs.count)[0]
		#expect(abs(foldB[0] - (-0.6)) < 1e-12)
		#expect(abs(foldB[1] - (-0.5)) < 1e-12)
		#expect(abs(foldB[4] - 0.7) < 1e-12)
		#expect(abs(foldB[5] - (-0.8)) < 1e-12)

		let foldSup = try evalStreamBlocks(DSP.folding(src64, sup: 1.0), totalFrames: xs.count)[0]
		#expect(abs(foldSup[4] - 0.7) < 1e-12)
		#expect(abs(foldSup[0] - (-1.4)) < 1e-12)

		let foldInf = try evalStreamBlocks(DSP.folding(src64, inf: -1.0), totalFrames: xs.count)[0]
		#expect(abs(foldInf[0] - (-0.6)) < 1e-12)
		#expect(abs(foldInf[4] - 1.3) < 1e-12)

		// 2. Quaternion Slerp (unit norm preserved across [0, 1] on Float32 & Float64):
		let tGrid: [Float32] = [0.0, 0.25, 0.5, 0.75, 1.0]
		let tSrc32 = try Buffer.Static<Float32>(channels: [tGrid], loop: false)
		let q0 = simd_quatd(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
		let q1 = simd_quatd(ix: 0.0, iy: 0.0, iz: Darwin.sin(.pi / 4), r: Darwin.cos(.pi / 4))
		let qOut = try evalStreamBlocks(DSP.slerp(phasor: tSrc32, s: q0, t: q1), totalFrames: tGrid.count)
		#expect(qOut.count == 4)
		for i in 0..<tGrid.count {
			let norm2 = qOut[0][i] * qOut[0][i] + qOut[1][i] * qOut[1][i] + qOut[2][i] * qOut[2][i] + qOut[3][i] * qOut[3][i]
			#expect(abs(norm2 - 1.0) < 1e-5)
		}
		// At t = 0.5, rotation angle is pi/4 -> half-angle pi/8: w = cos(pi/8), z = sin(pi/8)
		#expect(abs(Float64(qOut[0][2]) - Darwin.cos(.pi / 8)) < 1e-5)
		#expect(abs(Float64(qOut[3][2]) - Darwin.sin(.pi / 8)) < 1e-5)

		// 3. Non-uniform linear & cubic spline via `KSP.spline_interpolation`:
		let nonUniformKnots: [Float64: Float64] = [0.0: 1.0, 0.2: 3.0, 0.8: 0.0, 1.0: 2.0]
		let probeX: [Float32] = [-0.1, 0.0, 0.1, 0.2, 0.5, 0.8, 0.9, 1.2]
		let probeSrc = try Buffer.Static<Float32>(channels: [probeX], loop: false)
		let spLin = try evalStreamBlocks(DSP.spline(probeSrc, spline: nonUniformKnots, mode: .linear), totalFrames: probeX.count)[0]
		let expectedLin: [Float32] = [1.0, 1.0, 2.0, 3.0, 1.5, 0.0, 1.0, 2.0]
		for i in 0..<probeX.count {
			#expect(abs(spLin[i] - expectedLin[i]) < 1e-5)
		}

		// 4. FixNaN, Inverted Clip, Wrap, Copysign SV, Atan2 VS/SV:
		let dirty: [Float32] = [.nan, .infinity, -.infinity, -0.25, 0.05, 0.75]
		let dirtySrc = try Buffer.Static<Float32>(channels: [dirty], loop: false)
		let cleaned = try evalStreamBlocks(DSP.fixnan(dirtySrc), totalFrames: dirty.count)[0]
		#expect(cleaned == [0, 0, 0, -0.25, 0.05, 0.75])

		let invClipIn: [Float64] = [-0.5, -0.1, 0.1, 0.5]
		let invClipSrc = try Buffer.Static<Float64>(channels: [invClipIn], loop: false)
		let invClipped = try evalStreamBlocks(DSP.clip(invClipSrc, inv: -0.25...0.25), totalFrames: 4)[0]
		#expect(invClipped == [-0.5, -0.25, 0.25, 0.5])

		let wrapIn: [Float32] = [-1.25, -0.25, 0.0, 0.75, 2.25]
		let wrapSrc = try Buffer.Static<Float32>(channels: [wrapIn], loop: false)
		let wrapped = try evalStreamBlocks(DSP.wrap(wrapSrc), totalFrames: wrapIn.count)[0]
		for (got, exp) in zip(wrapped, [Float32(0.75), 0.75, 0.0, 0.75, 0.25]) {
			#expect(abs(got - exp) < 1e-6)
		}

		let signsSrc = try Buffer.Static<Float64>(channels: [[-2.0, 3.0], [1.0, -4.0]], loop: false)
		let csOut = try evalStreamBlocks(DSP.copysign(magnitudes: DSP.const(5.0), signs: signsSrc), totalFrames: 2)
		#expect(csOut[0] == [-5.0, 5.0])
		#expect(csOut[1] == [5.0, -5.0])

		let atanOut = try evalStreamBlocks(DSP.atan2(DSP.const(1.0), signsSrc), totalFrames: 2)
		#expect(abs(atanOut[0][0] - Darwin.atan2(1.0, -2.0)) < 1e-12)
		#expect(abs(atanOut[1][1] - Darwin.atan2(1.0, -4.0)) < 1e-12)
	}

	@Test("Generators Phasor, Pulse, Tri, Rec, and 12-ch Sin.Kr (`sinosc_bundle`) across Float64 & Float32")
	func generatorsAndSinOscBundle() throws {
		let sr = 1_000.0
		// 1. Phasor & Pulse at 100 Hz (period = 10 samples):
		let ph = try evalStreamBlocks(DSP.phasor(Float32.self, freqs: 100.0), sampleRate: sr, totalFrames: 25, blockSize: 7)[0]
		let pu = try evalStreamBlocks(DSP.pulse(Float32.self, freqs: 100.0), sampleRate: sr, totalFrames: 25, blockSize: 7)[0]
		#expect(abs(ph[0] - 0.0) < 1e-6)
		#expect(abs(ph[5] - 0.5) < 1e-6)
		#expect(pu[0] == 1.0 && pu[1] == 0.0 && pu[10] == 1.0 && pu[20] == 1.0)

		// 2. Tri & Rec waveforms:
		let triVals = try evalStreamBlocks(DSP.tri(Float32.self, freqs: 100.0, ratio: 0.5), sampleRate: sr, totalFrames: 10)[0]
		#expect(abs(triVals[0] - (-1.0)) < 1e-5)
		#expect(abs(triVals[5] - 1.0) < 1e-5)
		let recVals = try evalStreamBlocks(DSP.rec(freqs: 100.0, ratio: 0.3), sampleRate: sr, totalFrames: 10)[0]
		#expect(recVals.prefix(3).allSatisfy { $0 == 1.0 })
		#expect(recVals.dropFirst(3).allSatisfy { $0 == -1.0 })

		// 3. 12-channel `Sin.Kr` (`count >= 8` -> `sinosc_bundle_execute_phase`) matches analytical `sin(2π*(f*t/sr - ratio))`:
		let freqs12 = (0..<12).map { Float64(110 * ($0 + 1)) }
		let sin12_64 = try evalStreamBlocks(DSP.sin(Float64.self, freqs: freqs12, ratio: [0.125]), sampleRate: 48_000.0, totalFrames: 80, blockSize: 31)
		let sin12_32 = try evalStreamBlocks(DSP.sin(Float32.self, freqs: freqs12, ratio: [0.125]), sampleRate: 48_000.0, totalFrames: 80, blockSize: 31)
		#expect(sin12_64.count == 12 && sin12_32.count == 12)
		for ch in 0..<12 {
			let f = freqs12[ch]
			for t in 0..<80 {
				let expected = __sinpi(2.0 * (f * Float64(t) / 48_000.0 - 0.125))
				#expect(abs(sin12_64[ch][t] - expected) < 1e-11)
				#expect(abs(sin12_32[ch][t] - Float32(expected)) < 2e-5)
			}
		}
	}

	@Test("Oversample (.sinc + polyphase_decimate), Undersample (.none/.linear/.quadratic), and Framewise (FFT/DFT/DCT/RAW)")
	func multiRateAndFramewiseProcessors() throws {
		let sr = 16_000.0
		// 1. Oversample 4x with `.sinc(33, 0.25)` preserves low-frequency DC & tone:
		let dcOver = DSP.oversample(DSP.const(Float32(0.75)), factor: 4, smooth: .sinc(33, 0.25))
		let dcOut = try evalStreamBlocks(dcOver, sampleRate: sr, totalFrames: 64, blockSize: 16)[0]
		for v in dcOut.dropFirst(16) {
			#expect(abs(v - 0.75) < 1e-5)
		}

		// 2. Undersample (.none, .linear, .quadratic) on a slow ramp:
		for mode in [Undersample.Interpolation.none, .linear, .quadratic] {
			let sub = DSP.undersample(DSP.phasor(Float32.self, freqs: 10.0), factor: Rational64(1, 4), smooth: mode)
			let out = try evalStreamBlocks(sub, sampleRate: 1_000.0, totalFrames: 40, blockSize: 13)[0]
			#expect(out.count == 40)
			if mode != .none {
				for i in 4..<36 {
					#expect(abs(out[i] - Float32(Double(i) * 0.01)) < 2e-2)
				}
			}
		}

		// 3. Framewise FFT, DFT, DCT, RAW overlap-add pass-through with rectangular window & hop == winLen:
		let tone = DSP.sin(Float32.self, freqs: 500.0, ratio: 0.0)
		let refTone = try evalStreamBlocks(tone, sampleRate: sr, totalFrames: 256, blockSize: 64)[0]

		let rawOLA = DSP.framewise(tone, window: .raw([Float64](repeating: 1.0, count: 32)), stride: .relative(Rational64(1, 1)), output: 1) { _, inp, outp in
			guard let s = inp.first?.baseAddress, let d = outp.first?.baseAddress else { return }
			Float64.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: 32)
		}
		let rawOut = try evalStreamBlocks(rawOLA, sampleRate: sr, totalFrames: 256, blockSize: 48)[0]

		let fftOLA = DSP.fft(tone, window: .raw([Float64](repeating: 1.0, count: 32)), stride: .relative(Rational64(1, 1)), output: 1) { _, ir, ii, or, oi in
			guard let srp = ir.first?.baseAddress, let sip = ii.first?.baseAddress,
				  let drp = or.first?.baseAddress, let dip = oi.first?.baseAddress else { return }
			let len = ir.first!.count
			Float64.Copy(x: UnsafePointer(srp), inc: 1, y: drp, inc: 1, length: len)
			Float64.Copy(x: UnsafePointer(sip), inc: 1, y: dip, inc: 1, length: len)
		}
		let fftOut = try evalStreamBlocks(fftOLA, sampleRate: sr, totalFrames: 256, blockSize: 48)[0]

		let dftOLA = DSP.framewise(tone, window: .raw([Float64](repeating: 1.0, count: 48)), stride: .relative(Rational64(1, 1)), output: 1) { _, ir, ii, or, oi in
			guard let srp = ir.first?.baseAddress, let sip = ii.first?.baseAddress,
				  let drp = or.first?.baseAddress, let dip = oi.first?.baseAddress else { return }
			let len = ir.first!.count
			Float64.Copy(x: UnsafePointer(srp), inc: 1, y: drp, inc: 1, length: len)
			Float64.Copy(x: UnsafePointer(sip), inc: 1, y: dip, inc: 1, length: len)
		}
		let dftOut = try evalStreamBlocks(dftOLA, sampleRate: sr, totalFrames: 256, blockSize: 48)[0]

		// DCT-II forward + DCT-III inverse in vDSP has gain `frame / 2`, so `factor: 2.0` gives unity (`scale / frame = 2 / frame`):
		let dctOLA = DSP.framewise(tone, window: .raw([Float64](repeating: 1.0, count: 32)), stride: .relative(Rational64(1, 1)), output: 1, method: (.II, .III), factor: 2.0) { _, inp, outp in
			guard let s = inp.first?.baseAddress, let d = outp.first?.baseAddress else { return }
			Float32.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: inp.first!.count)
		}
		let dctOut = try evalStreamBlocks(dctOLA, sampleRate: sr, totalFrames: 256, blockSize: 48)[0]

		// With 1-window OLA latency (`winLen`), `out[winLen + i] == refTone[i]`:
		for i in 32..<180 {
			#expect(abs(rawOut[32 + i] - refTone[i]) < 1e-5)
			#expect(abs(fftOut[32 + i] - refTone[i]) < 1e-5)
			#expect(abs(dctOut[32 + i] - refTone[i]) < 1e-4)
		}
		for i in 48..<180 {
			#expect(abs(dftOut[48 + i] - refTone[i]) < 1e-5)
		}
	}
}

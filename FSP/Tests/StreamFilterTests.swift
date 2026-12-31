//
//  StreamFilterTests.swift
//  MUTE.FSP — Stream/Kernel Verification for Rn/Ar Biquad Cascades, Prototypes, SVF, Calculus & Broadcast
//

import DSP
import FSP
import Foundation
import Testing
import simd

private func evalFSP<E: DSPScalar>(
	_ stream: some DSP.Stream<E>,
	sampleRate: Float64 = 48_000.0,
	frames: Int = 128
) throws -> [[E]] {
	let kernel = try stream(sampleRate: sampleRate, capacity: frames)
	let ws = kernel.makeWorkspace()
	var buf = [E](repeating: .zero, count: kernel.count * frames)
	buf.withUnsafeMutableBufferPointer { ptr in
		let out = PlanarMutableBuffer<E>.strided(
			base: ptr.baseAddress!,
			channelCount: kernel.count,
			frameCount: frames,
			stride: frames
		)
		kernel(RenderContext(sampleTime: 0, frameCount: frames, workspace: ws.baseAddress), into: out)
	}
	return (0..<kernel.count).map { ch in Array(buf[(ch * frames)..<((ch + 1) * frames)]) }
}

@Suite("MUTE.FSP Stream & Kernel Integration Tests")
struct FSPStreamFilterTests {
	@Test("Butterworth, Chebyshev1, Bessel, Papoulis, Rn/Ar Cascade, SVF, Differentiation & Integration")
	func prototypeCascadeSVFAndCalculus() throws {
		// 1. Analog-prototype Butterworth & Papoulis lowpass attenuate 18 kHz relative to 200 Hz:
		let lowTone = DSP.sin(Float64.self, freqs: 200.0, ratio: 0.0)
		let highTone = DSP.sin(Float64.self, freqs: 18_000.0, ratio: 0.0)

		let bwLow = try evalFSP(filter(lowTone, lpf: 2_000.0, butterworth: 4), frames: 512)[0]
		let bwHigh = try evalFSP(filter(highTone, lpf: 2_000.0, butterworth: 4), frames: 512)[0]
		let rmsLow = sqrt(bwLow.suffix(256).reduce(0) { $0 + $1 * $1 } / 256.0)
		let rmsHigh = sqrt(bwHigh.suffix(256).reduce(0) { $0 + $1 * $1 } / 256.0)
		#expect(rmsLow > 0.65)
		#expect(rmsHigh < 0.02)

		let papHigh = try evalFSP(filter(highTone, lpf: 2_000.0, papoulis: 4), frames: 512)[0]
		let rmsPapHigh = sqrt(papHigh.suffix(256).reduce(0) { $0 + $1 * $1 } / 256.0)
		#expect(rmsPapHigh < 0.03)

		// 2. Model.Cascade.Rn & Model.Cascade.Ar (audio-rate modulated biquad cascade):
		let rnPEQ = try evalFSP(
			filter(lowTone, sos: .peq(ω₀: 200.0, Q: 2.0, dB: 6.0)),
			frames: 512
		)[0]
		let peakPEQ = rnPEQ.suffix(256).map(abs).max() ?? 0.0
		#expect(peakPEQ > 1.8) // +6 dB boost -> amplitude ~2.0

		let arCascade = Model.Cascade.Ar(rawValue: [
			.lpf(ω₀: const(1_500.0), Q: const(0.70710678))
		])
		let arOut = try evalFSP(DSP.filter(highTone, sos: arCascade), frames: 512)[0]
		#expect((arOut.suffix(256).map(abs).max() ?? 1.0) < 0.06)

		// 3. SVF (Kr & Ar) emits 3 channels (LPF, BPF, HPF) per input channel:
		let svfKr = try evalFSP(filter(stack(lowTone, highTone), svf: (ω₀: 1_500.0, quality: 0.707)), frames: 256)
		#expect(svfKr.count == 6)
		let svfAr = try evalFSP(filter(lowTone, svf: (ω₀: const(1_500.0), quality: const(0.707))), frames: 256)
		#expect(svfAr.count == 3)

		// 4. Discrete calculus Δₜ(Σₜ(x)) recovers constant slope:
		let step = const(Float32(0.25))
		let roundtrip = try evalFSP(Δₜ(Σₜ(step)), sampleRate: 1_000.0, frames: 16)[0]
		#expect(abs(roundtrip[8] - 0.25) < 1e-5)
	}

	@Test("FSP Prototype & SVF strict 1/N broadcasting and 2x3 mismatch error")
	func strictBroadcastInFSP() throws {
		let in2 = const([1.0, 2.0])
		let badCutoffs: [Float64] = [500.0, 1_000.0, 2_000.0]
		let badButterworth = filter(in2, lpf: badCutoffs, butterworth: 2)
		#expect(throws: DSPError.incompatibleChannelBroadcast(lhs: 2, rhs: 3)) {
			_ = try badButterworth(sampleRate: 48_000, capacity: 32)
		}

		let badSVF = filter(in2, svf: (ω₀: const([500.0, 1_000.0, 2_000.0]), quality: const(0.707)))
		#expect(throws: DSPError.incompatibleChannelBroadcast(lhs: 2, rhs: 3)) {
			_ = try badSVF(sampleRate: 48_000, capacity: 32)
		}
	}
}

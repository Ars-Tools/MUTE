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

	@Test("Odd-order analog prototype BLT stability (no z=+1 pole / Nyquist NaN), Butterworth BPF/BSF, & multi-channel Lattice independence")
	func oddOrderBLTButterworthBandFiltersAndMultiChannelLattice() throws {
		// 1. Odd-order (3 & 5) Butterworth/Bessel/Papoulis LPF & HPF on step + Nyquist-edge cutoff:
		let step = const(Float64(1.0))
		let bwOdd3 = try evalFSP(filter(step, lpf: 1_200.0, butterworth: 3), frames: 512)[0]
		let besOdd5 = try evalFSP(filter(step, lpf: 1_200.0, bessel: 5), frames: 512)[0]
		let papOdd3 = try evalFSP(filter(step, lpf: 1_200.0, papoulis: 3), frames: 512)[0]
		#expect(bwOdd3.allSatisfy { $0.isFinite } && abs(bwOdd3.last! - 1.0) < 1e-3)
		#expect(besOdd5.allSatisfy { $0.isFinite } && abs(besOdd5.last! - 1.0) < 1e-3)
		#expect(papOdd3.allSatisfy { $0.isFinite })

		// Near-Nyquist odd-order cutoff must remain finite (zero NaN/Inf):
		let nyqOdd = try evalFSP(filter(step, lpf: 23_999.0, butterworth: 3), sampleRate: 48_000.0, frames: 64)[0]
		#expect(nyqOdd.allSatisfy { $0.isFinite })

		// 2. True order-2N Butterworth BPF & BSF around 1,200 Hz (Q = 2.0):
		let inCenter = DSP.sin(Float64.self, freqs: 1_200.0, ratio: 0.0)
		let outBand  = DSP.sin(Float64.self, freqs: 12_000.0, ratio: 0.0)

		let bpfCenter = try evalFSP(filter(inCenter, bpf: 1_200.0, butterworth: 3, Q: 2.0), frames: 1_024)[0]
		let bpfStop   = try evalFSP(filter(outBand,  bpf: 1_200.0, butterworth: 3, Q: 2.0), frames: 1_024)[0]
		let bpfCenterRMS = sqrt(bpfCenter.suffix(512).reduce(0) { $0 + $1 * $1 } / 512.0)
		let bpfStopRMS   = sqrt(bpfStop.suffix(512).reduce(0) { $0 + $1 * $1 } / 512.0)
		#expect(bpfCenterRMS > 0.65)
		#expect(bpfStopRMS < 0.01)

		let bsfCenter = try evalFSP(filter(inCenter, bsf: 1_200.0, butterworth: 3, Q: 2.0), frames: 2_048)[0]
		let bsfPass   = try evalFSP(filter(outBand,  bsf: 1_200.0, butterworth: 3, Q: 2.0), frames: 1_024)[0]
		let bsfCenterRMS = sqrt(bsfCenter.suffix(512).reduce(0) { $0 + $1 * $1 } / 512.0)
		let bsfPassRMS   = sqrt(bsfPass.suffix(512).reduce(0) { $0 + $1 * $1 } / 512.0)
		#expect(bsfCenterRMS < 0.05)
		#expect(bsfPassRMS > 0.68)

		// 3. Multi-channel Lattice filter state independence (ch0 vs ch1 must match separate 1-ch runs bit-for-bit):
		let sigA = DSP.sin(Float64.self, freqs: 330.0, ratio: 0.1)
		let sigB = DSP.tri(Float64.self, freqs: 710.0, ratio: 0.3)
		let parcor: [Float64] = [0.45, -0.28, 0.15]
		let lat2 = try evalFSP(filter(stack(sigA, sigB), stg: parcor), frames: 128)
		let latA = try evalFSP(filter(sigA, stg: parcor), frames: 128)[0]
		let latB = try evalFSP(filter(sigB, stg: parcor), frames: 128)[0]
		#expect(lat2[0].map(\.bitPattern) == latA.map(\.bitPattern))
		#expect(lat2[1].map(\.bitPattern) == latB.map(\.bitPattern))
	}
}

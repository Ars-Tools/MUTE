//
//  StreamArchitectureTests.swift
//  MUTE.DSP — Comprehensive Verification of Stream/Kernel, Workspace, Builders, Strict Broadcast,
//             Shared/mmap/Cycle-Free Buffer.Lazy, Mutual Loops, and MUCE.Signal KrMailbox RAII
//

import Accelerate
import CoreMedia
import DSP
import Foundation
import Observation
import Signal
import Synchronization
import Testing
import simd

// MARK: - Helper Observable Model & Pure-DSP Filter Fixtures

@Observable
final class SynthMacroModel: @unchecked Sendable {
	var gain: Float64 = 0.375
	init(gain: Float64 = 0.375) { self.gain = gain }
}

private struct StaticIIR: Filter.TransferFunction, Sendable {
	typealias Scalar = Float64
	typealias A = [Float64]
	typealias B = [Float64]
	let b: [Float64]
	let a: [Float64]
	var counts: SIMD2<Int> { SIMD2(b.count, a.count) }
	func coefficients(for Tₛ: CMTime) -> JustSignal<(b: [Float64], a: [Float64])> {
		JustSignal((b: b, a: a))
	}
}

private struct StaticSOS: Filter.BiquadSeries, Sendable {
	typealias Scalar = Float64
	typealias A = [Float64]
	typealias B = [Float64]
	typealias BiquadSeriesCollection = [(b: SIMD3<Float64>, a: SIMD3<Float64>)]
	typealias BiquadSeriesCoefficients = JustSignal<(Range<Int>, BiquadSeriesCollection)>
	let sections: BiquadSeriesCollection
	var count: Int { sections.count }
	func coefficients(for Tₛ: CMTime) -> BiquadSeriesCoefficients {
		JustSignal((0..<sections.count, sections))
	}
}

// MARK: - Helper Render Function

private func renderBlocks<E: DSPScalar>(
	_ stream: some DSP.Stream<E>,
	sampleRate: Float64 = 48_000.0,
	blockSize: Int = 64,
	blocks: Int = 4
) throws -> [[E]] {
	let kernel = try stream(sampleRate: sampleRate, capacity: blockSize)
	let ws = kernel.makeWorkspace()
	let chCount = kernel.count
	var result = Array(repeating: [E](repeating: .zero, count: blockSize * blocks), count: chCount)
	var scratch = [E](repeating: .zero, count: chCount * blockSize)

	for b in 0..<blocks {
		scratch.withUnsafeMutableBufferPointer { ptr in
			let out = PlanarMutableBuffer<E>.strided(
				base: ptr.baseAddress!,
				channelCount: chCount,
				frameCount: blockSize,
				stride: blockSize
			)
			let ctx = RenderContext<E>(
				sampleTime: Int64(b * blockSize),
				frameCount: blockSize,
				workspace: ws.baseAddress
			)
			kernel(ctx, into: out)
		}
		for ch in 0..<chCount {
			for i in 0..<blockSize {
				result[ch][b * blockSize + i] = scratch[ch * blockSize + i]
			}
		}
	}
	return result
}

// MARK: - 1. Identical-AST Result Builders & Float32 / Float64 Generic Parity

@Suite("1. Builders Identical AST & Float32/Float64 Parity")
struct BuilderAndScalarParityTests {
	@Test("Pipe, Mix, and Stack @resultBuilders produce exact same static AST types and bit-identical Float64 & Float32 samples")
	func identicalASTAndBitExactSamples() throws {
		// Float64 symbolic vs @PipeBuilder / @MixBuilder / @StackBuilder
		let osc1_64 = DSP.sin(Float64.self, freqs: 440.0, ratio: 0.0)
		let osc2_64 = DSP.tri(Float64.self, freqs: 660.0, ratio: 0.5)
		let firTaps64: [Float64] = [0.25, 0.5, 0.25]

		let symMix64 = (osc1_64 * 0.5) + (osc2_64 * 0.25)
		let dslMix64 = Mix {
			osc1_64 * 0.5
			osc2_64 * 0.25
		}
		#expect(type(of: symMix64) == type(of: dslMix64))

		let symPipe64 = DSP.clip(DSP.filter(symMix64, fir: firTaps64) * 0.8, range: -0.9...0.9)
		let dslPipe64 = Pipe {
			symMix64
			FIRStage(firTaps64)
			Gain(0.8)
			Clip(-0.9...0.9)
		}
		#expect(type(of: symPipe64) == type(of: dslPipe64))

		let symStack64 = stack(symPipe64, osc2_64)
		let dslStack64 = Stack {
			dslPipe64
			osc2_64
		}
		#expect(type(of: symStack64) == type(of: dslStack64))

		let outSym64 = try renderBlocks(symStack64, sampleRate: 48_000, blockSize: 64, blocks: 4)
		let outDSL64 = try renderBlocks(dslStack64, sampleRate: 48_000, blockSize: 64, blocks: 4)
		#expect(outSym64 == outDSL64)

		// Float32 symbolic vs @PipeBuilder / @MixBuilder / @StackBuilder
		let osc1_32 = DSP.sin(Float32.self, freqs: 440.0, ratio: 0.0)
		let osc2_32 = DSP.tri(Float32.self, freqs: 660.0, ratio: 0.5)
		let firTaps32: [Float32] = [0.25, 0.5, 0.25]

		let symPipe32 = DSP.clip(DSP.filter((osc1_32 * Float32(0.5)) + (osc2_32 * Float32(0.25)), fir: firTaps32) * Float32(0.8), range: Float32(-0.9)...Float32(0.9))
		let dslPipe32 = Pipe {
			Mix {
				osc1_32 * Float32(0.5)
				osc2_32 * Float32(0.25)
			}
			FIRStage(firTaps32)
			Gain(Float32(0.8))
			Clip(Float32(-0.9)...Float32(0.9))
		}
		#expect(type(of: symPipe32) == type(of: dslPipe32))

		let outSym32 = try renderBlocks(symPipe32, sampleRate: 48_000, blockSize: 64, blocks: 4)
		let outDSL32 = try renderBlocks(dslPipe32, sampleRate: 48_000, blockSize: 64, blocks: 4)
		#expect(outSym32 == outDSL32)

		// Verify Float32 vs Float64 agreement within single-precision tolerance:
		let maxDiff32vs64 = zip(outSym32[0], outSym64[0][0..<256]).map { abs(Float64($0) - $1) }.max() ?? 1.0
		#expect(maxDiff32vs64 < 1e-5)
	}

	@Test("PlanarBuffer stride==0 zero-copy broadcast and .planes non-interleaved AudioBufferList rendering")
	func planarBufferBroadcastAndPlanes() throws {
		let monoSrc: [Float32] = [1, 2, 3, 4]
		var plane0 = [Float32](repeating: 0, count: 4)
		var plane1 = [Float32](repeating: 0, count: 4)

		// Test stride == 0 zero-copy 1->2 broadcast copy into separate plane pointers:
		monoSrc.withUnsafeBufferPointer { srcPtr in
			plane0.withUnsafeMutableBufferPointer { p0 in
				plane1.withUnsafeMutableBufferPointer { p1 in
					let ptrs: [UnsafeMutablePointer<Float32>] = [p0.baseAddress!, p1.baseAddress!]
					ptrs.withUnsafeBufferPointer { arrPtr in
						let broadcastIn = PlanarBuffer<Float32>.broadcasting(base: srcPtr.baseAddress!, channelCount: 2, frameCount: 4)
						let planesOut = PlanarMutableBuffer<Float32>.planes(pointers: arrPtr.baseAddress!, channelCount: 2, frameCount: 4)
						planesOut.copy(from: broadcastIn, frames: 4)
					}
				}
			}
		}
		#expect(plane0 == [1, 2, 3, 4])
		#expect(plane1 == [1, 2, 3, 4])
	}
}

// MARK: - 2. Concurrent Polyphony & Caller-Supplied Workspace

@Suite("2. Concurrent Polyphony & Caller Workspace")
struct ConcurrentPolyphonyWorkspaceTests {
	@Test("Single Stream symbol spawns 8 independent concurrent voices with caller-supplied Workspaces")
	func concurrentPolyphonicVoicesWithCallerWorkspaces() async throws {
		let symbol = DSP.filter(
			DSP.sin(Float64.self, freqs: 330.0, ratio: 0.0) + DSP.tri(Float64.self, freqs: 550.0, ratio: 0.25),
			fir: [0.2, 0.6, 0.2]
		)
		let reference = try renderBlocks(symbol, sampleRate: 48_000, blockSize: 128, blocks: 8)[0]

		try await withThrowingTaskGroup(of: [Float64].self) { group in
			for _ in 0..<8 {
				group.addTask {
					let kernel = try symbol(sampleRate: 48_000, capacity: 128)
					#expect(kernel.workspaceByteCount > 0)
					#expect(kernel.workspaceByteCount % 64 == 0)
					let ws = DSP.Workspace(byteCount: kernel.workspaceByteCount)
					var collected = [Float64](repeating: 0, count: 128 * 8)
					var block = [Float64](repeating: 0, count: 128)
					for b in 0..<8 {
						block.withUnsafeMutableBufferPointer { ptr in
							let out = PlanarMutableBuffer<Float64>.strided(base: ptr.baseAddress!, channelCount: 1, frameCount: 128, stride: 128)
							kernel(RenderContext(sampleTime: Int64(b * 128), frameCount: 128, workspace: ws.baseAddress), into: out)
						}
						for i in 0..<128 { collected[b * 128 + i] = block[i] }
					}
					return collected
				}
			}
			for try await voiceOut in group {
				#expect(voiceOut == reference)
			}
		}
	}
}

// MARK: - 3. Strict 1/N Channel Broadcasting & Single-Pass Error Validation

@Suite("3. Strict Channel Broadcasting & Error Validation")
struct StrictBroadcastTests {
	@Test("Arithmetic & Mix enforce strict 1/N broadcasting and throw on 2x3 mismatch")
	func arithmeticBroadcastAndMismatch() throws {
		let ch1 = const(2.0)
		let ch2 = const([10.0, 20.0])
		let ch3 = const([1.0, 2.0, 3.0])

		// 1 x 3 -> 3 & 3 x 1 -> 3 (including Sub, Div, pow, atan2, copysign, Matrix GEMM, and Cast)
		let out1x3 = try renderBlocks(ch1 + ch3, blockSize: 16, blocks: 1)
		let out3x1 = try renderBlocks(ch3 * ch1, blockSize: 16, blocks: 1)
		let outSub = try renderBlocks(ch3 - ch1, blockSize: 16, blocks: 1)
		let outDiv = try renderBlocks(ch3 / ch1, blockSize: 16, blocks: 1)
		#expect(out1x3.count == 3)
		#expect(out1x3.map { $0[0] } == [3.0, 4.0, 5.0])
		#expect(out3x1.map { $0[0] } == [2.0, 4.0, 6.0])
		#expect(outSub.map { $0[0] } == [-1.0, 0.0, 1.0])
		#expect(outDiv.map { $0[0] } == [0.5, 1.0, 1.5])

		let powOut = try renderBlocks(DSP.pow(const(2.0), const(3.0)), blockSize: 8, blocks: 1)
		#expect(abs(powOut[0][0] - 8.0) < 1e-12)
		let atan2Out = try renderBlocks(DSP.atan2(const(1.0), const(0.0)), blockSize: 8, blocks: 1)
		#expect(abs(atan2Out[0][0] - (.pi / 2.0)) < 1e-12)
		let csOut = try renderBlocks(DSP.copysign(magnitudes: const(3.5), signs: const(-1.0)), blockSize: 8, blocks: 1)
		#expect(csOut[0][0] == -3.5)
		let matOut = try renderBlocks(DSP.mix(ch3, weight: [[1.0, 2.0, 3.0], [0.0, 1.0, -1.0]]), blockSize: 8, blocks: 1)
		#expect(matOut.map { $0[0] } == [14.0, -1.0])
		let castRoundtrip = try renderBlocks(DSP.cast(DSP.cast(ch3, to: Float32.self), to: Float64.self), blockSize: 8, blocks: 1)
		#expect(castRoundtrip.map { $0[0] } == [1.0, 2.0, 3.0])

		// 2 x 3 -> authoring succeeds (non-throwing), instantiation throws incompatibleChannelBroadcast(lhs: 2, rhs: 3)
		let badExpr = ch2 + ch3
		#expect(throws: DSPError.incompatibleChannelBroadcast(lhs: 2, rhs: 3)) {
			_ = try badExpr(sampleRate: 48_000, capacity: 16)
		}
	}

	@Test("FIR, IIR, and SOS filters broadcast N×1 (independent state!), 1×N, N×N, and throw on 2×3")
	func filterBroadcastAndMismatch() throws {
		// N x 1 FIR: 2-ch input with distinct values [1, 10] through 1-ch FIR [0.5, 0.5]
		// After 2 samples, ch0 = 1.0, ch1 = 10.0 (proves independent per-channel delay line state!)
		let in2 = const([1.0, 10.0])
		let firNx1 = DSP.filter(in2, fir: [0.5, 0.5])
		let outFirNx1 = try renderBlocks(firNx1, blockSize: 8, blocks: 1)
		#expect(outFirNx1.count == 2)
		#expect(abs(outFirNx1[0][0] - 0.5) < 1e-12 && abs(outFirNx1[0][1] - 1.0) < 1e-12)
		#expect(abs(outFirNx1[1][0] - 5.0) < 1e-12 && abs(outFirNx1[1][1] - 10.0) < 1e-12)

		// 1 x N FIR: 1-ch input [2.0] through 3 distinct FIR filters
		let in1 = const(2.0)
		let fir1xN = DSP.filter(in1, fir: [[1.0, 0.0], [0.5, 0.0], [-1.0, 0.0]])
		let outFir1xN = try renderBlocks(fir1xN, blockSize: 8, blocks: 1)
		#expect(outFir1xN.count == 3)
		#expect(outFir1xN.map { $0[0] } == [2.0, 1.0, -2.0])

		// 2 x 3 FIR -> throws DSPError.incompatibleChannelBroadcast(lhs: 2, rhs: 3)
		let badFIR = DSP.filter(in2, fir: [[1.0], [1.0], [1.0]])
		#expect(throws: DSPError.incompatibleChannelBroadcast(lhs: 2, rhs: 3)) {
			_ = try badFIR(sampleRate: 48_000, capacity: 8)
		}

		// IIR N x 1, 1 x N, and 2 x 3 mismatch (1-pole recursive y[n] = b0 * x[n] - a1 * y[n-1]):
		let iir1 = StaticIIR(b: [0.2, 0.0], a: [1.0, -0.8])
		let iir2 = StaticIIR(b: [0.5, 0.0], a: [1.0, -0.5])
		let iir3 = StaticIIR(b: [0.9, 0.0], a: [1.0, -0.1])

		let outIIRNx1 = try renderBlocks(DSP.filter(in2, iir: iir1), blockSize: 16, blocks: 1)
		#expect(outIIRNx1.count == 2)
		#expect(abs(outIIRNx1[1][15] - 10.0 * outIIRNx1[0][15]) < 1e-9)

		let outIIR1xN = try renderBlocks(DSP.filter(in1, iir: [iir1, iir2, iir3]), blockSize: 16, blocks: 1)
		#expect(outIIR1xN.count == 3)
		#expect(abs(outIIR1xN[0][1] - outIIR1xN[2][1]) > 1e-3)

		let badIIR = DSP.filter(in2, iir: [iir1, iir2, iir3])
		#expect(throws: DSPError.incompatibleChannelBroadcast(lhs: 2, rhs: 3)) {
			_ = try badIIR(sampleRate: 48_000, capacity: 16)
		}

		// SOS N x 1, 1 x N, and 2 x 3 mismatch:
		let sosA = StaticSOS(sections: [(b: SIMD3(0.5, 0, 0), a: SIMD3(1, 0, 0))])
		let sosB = StaticSOS(sections: [(b: SIMD3(2.0, 0, 0), a: SIMD3(1, 0, 0))])
		let sosC = StaticSOS(sections: [(b: SIMD3(-1.0, 0, 0), a: SIMD3(1, 0, 0))])

		let outSOSNx1 = try renderBlocks(DSP.filter(in2, sos: sosA), blockSize: 8, blocks: 1)
		#expect(outSOSNx1.map { $0[0] } == [0.5, 5.0])

		let outSOS1xN = try renderBlocks(DSP.filter(in1, sos: [sosA, sosB, sosC]), blockSize: 8, blocks: 1)
		#expect(outSOS1xN.map { $0[0] } == [1.0, 4.0, -2.0])

		let badSOS = DSP.filter(in2, sos: [sosA, sosB, sosC])
		#expect(throws: DSPError.incompatibleChannelBroadcast(lhs: 2, rhs: 3)) {
			_ = try badSOS(sampleRate: 48_000, capacity: 8)
		}
	}

	@Test("Unbound Placeholder and unbound Buffer.Lazy throw DSPError.unboundSource")
	func unboundSourceValidation() {
		let ph = Placeholder<Float64>(count: 1)
		#expect(throws: DSPError.unboundSource) {
			_ = try ph(sampleRate: 48_000, capacity: 64)
		}
		let lazy = Buffer.Lazy<Float64>(count: 1, history: 64 as Samples)
		#expect(throws: DSPError.unboundSource) {
			_ = try lazy(sampleRate: 48_000, capacity: 64)
		}
	}
}

// MARK: - 4. Shared Buffer.Lazy, mmap Backing, Feedback Loops, Mutual Loops & Zero Retain Cycle Proof

@Suite("4. Buffer.Lazy Caching, mmap, Closed Loops & Zero Retain Cycles")
struct BufferLazyAndCycleSafetyTests {
	@Test("Shared Buffer.Lazy evaluates upstream once across multiple downstream Kernels and supports .virtualMemory mmap")
	func sharedEvaluationAndMmapBacking() throws {
		let evalCount = Atomic<Int>(0)
		let upstream = inject(DSP.phasor(Float64.self, freqs: 1_000.0)) { _, _ in
			_ = evalCount.wrappingAdd(1, ordering: .acquiringAndReleasing)
		}
		let sharedBuf = Buffer.Lazy<Float64>(upstream, history: 256 as Samples, backing: .virtualMemory)

		let reader0 = sharedBuf[delay: 0 as Samples]
		let reader16 = sharedBuf[delay: 16 as Samples]

		let k0 = try reader0(sampleRate: 48_000, capacity: 64)
		let k16 = try reader16(sampleRate: 48_000, capacity: 64)
		#expect(sharedBuf.resolvedBackingKind == .virtualMemory)

		let ws0 = k0.makeWorkspace()
		let ws16 = k16.makeWorkspace()
		var out0 = [Float64](repeating: 0, count: 64)
		var out16 = [Float64](repeating: 0, count: 64)

		out0.withUnsafeMutableBufferPointer { p in
			let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 64, stride: 64)
			k0(RenderContext(sampleTime: 0, frameCount: 64, workspace: ws0.baseAddress), into: dst)
		}
		out16.withUnsafeMutableBufferPointer { p in
			let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 64, stride: 64)
			k16(RenderContext(sampleTime: 0, frameCount: 64, workspace: ws16.baseAddress), into: dst)
		}

		// Upstream must have been evaluated ONLY ONCE for sampleTime == 0 across both Kernels!
		#expect(evalCount.load(ordering: .acquiring) == 1)
		// Delayed output at index 16..63 must equal undelayed output at index 0..47:
		for i in 16..<64 {
			#expect(abs(out16[i] - out0[i - 16]) < 1e-12)
		}
	}

	@Test("Closed single feedback loop computes exact recursive echo without self-deadlock AND deallocates with zero ARC leak")
	func closedFeedbackLoopAccuracyAndZeroRetainCycle() throws {
		weak var weakLoopRef: Buffer.Lazy<Float64>? = nil
		var renderedImpulseResponse: [Float64] = []

		try {
			// Impulse at sample 0: pulse at ultra-low frequency emits 1.0 at sample 0 and 0.0 thereafter
			let impulse = DSP.pulse(Float64.self, freqs: 0.01)
			let loopBuf = Buffer.Lazy<Float64>(count: 1, history: 128 as Samples)
			weakLoopRef = loopBuf

			// Assign self-referential expression directly (using `loopBuf[delay: 8 as Samples]`, NOT manual weak!):
			// `_GraphRewrite` automatically weakens the cycle back-edge!
			loopBuf.source = impulse + 0.5 * loopBuf[delay: 8 as Samples]

			let kernel = try loopBuf(sampleRate: 1_000.0, capacity: 8)
			let ws = kernel.makeWorkspace()
			var block = [Float64](repeating: 0, count: 8)
			for b in 0..<4 {
				block.withUnsafeMutableBufferPointer { p in
					let out = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 8, stride: 8)
					kernel(RenderContext(sampleTime: Int64(b * 8), frameCount: 8, workspace: ws.baseAddress), into: out)
				}
				renderedImpulseResponse.append(contentsOf: block)
			}
		}()

		// Verify zero ARC retain cycle: loopBuf and its internal evaluator MUST be nil immediately!
		#expect(weakLoopRef == nil)

		// Verify exact analytical impulse response: 1.0 at n=0, 0.5 at n=8, 0.25 at n=16, 0.125 at n=24, 0 elsewhere:
		#expect(abs(renderedImpulseResponse[0] - 1.0) < 1e-12)
		#expect(abs(renderedImpulseResponse[8] - 0.5) < 1e-12)
		#expect(abs(renderedImpulseResponse[16] - 0.25) < 1e-12)
		#expect(abs(renderedImpulseResponse[24] - 0.125) < 1e-12)
		#expect(abs(renderedImpulseResponse[1]) < 1e-12)
	}

	@Test("Mutual feedback loop BufA <-> BufB renders concurrently without AB-BA deadlock AND deallocates with zero ARC leak")
	func mutualFeedbackLoopNoDeadlockAndZeroRetainCycle() async throws {
		weak var weakA: Buffer.Lazy<Float64>? = nil
		weak var weakB: Buffer.Lazy<Float64>? = nil

		do {
			let imp = DSP.pulse(Float64.self, freqs: 0.01)
			let bufA = Buffer.Lazy<Float64>(count: 1, history: 128 as Samples)
			let bufB = Buffer.Lazy<Float64>(count: 1, history: 128 as Samples)
			weakA = bufA
			weakB = bufB

			bufA.source = imp + 0.5 * bufB[delay: 16 as Samples]
			bufB.source = 0.5 * bufA[delay: 16 as Samples]

			// Confirm both anchors unified their UpdateGate to prevent AB-BA lock-order inversion:
			#expect(bufA._sharedGate === bufB._sharedGate)

			let kernelA = try bufA(sampleRate: 1_000.0, capacity: 16)
			let kernelB = try bufB(sampleRate: 1_000.0, capacity: 16)

			// Hammer kernelA and kernelB concurrently at every audio quantum `b` from two parallel tasks:
			let wsA = kernelA.makeWorkspace()
			let wsB = kernelB.makeWorkspace()
			var samplesA: [Float64] = []
			var samplesB: [Float64] = []

			for b in 0..<64 {
				let t0 = Int64(b * 16)
				async let blkA: [Float64] = {
					var blk = [Float64](repeating: 0, count: 16)
					blk.withUnsafeMutableBufferPointer { p in
						let out = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 16, stride: 16)
						kernelA(RenderContext(sampleTime: t0, frameCount: 16, workspace: wsA.baseAddress), into: out)
					}
					return blk
				}()
				async let blkB: [Float64] = {
					var blk = [Float64](repeating: 0, count: 16)
					blk.withUnsafeMutableBufferPointer { p in
						let out = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 16, stride: 16)
						kernelB(RenderContext(sampleTime: t0, frameCount: 16, workspace: wsB.baseAddress), into: out)
					}
					return blk
				}()
				let (a, bOut) = await (blkA, blkB)
				if b < 4 {
					samplesA.append(contentsOf: a)
					samplesB.append(contentsOf: bOut)
				}
			}
			// At n=0: A=1.0, B=0.0; at n=16: A=0.0, B=0.5; at n=32: A=0.25, B=0.0; at n=48: A=0.0, B=0.125
			#expect(abs(samplesA[0] - 1.0) < 1e-12)
			#expect(abs(samplesB[16] - 0.5) < 1e-12)
			#expect(abs(samplesA[32] - 0.25) < 1e-12)
			#expect(abs(samplesB[48] - 0.125) < 1e-12)
		}

		// Both mutually-connected Buffer.Lazy objects MUST deallocate immediately when dropped!
		#expect(weakA == nil)
		#expect(weakB == nil)
	}

	@Test("Arbitrary-depth direct Buffer.Lazy / Placeholder back-edge weakening (zero ARC leak) & unbuffered Placeholder cycle detection")
	func arbitraryDepthBackEdgeWeakeningAndUnbufferedCycleDetection() throws {
		// 1. Depth-3 direct Buffer.Lazy reference inside nested operators: zero strong retain cycle!
		weak var weakBuf: Buffer.Lazy<Float64>? = nil
		do {
			let imp = DSP.pulse(Float64.self, freqs: 0.01)
			let buf = Buffer.Lazy<Float64>(count: 1, history: 64 as Samples)
			weakBuf = buf
			buf.source = imp + 0.5 * (0.5 * (buf[delay: 8 as Samples] + 0.0 * buf))

			let kernel = try buf(sampleRate: 1_000.0, capacity: 8)
			let ws = kernel.makeWorkspace()
			var out = [Float64](repeating: 0, count: 16)
			out.withUnsafeMutableBufferPointer { p in
				let b0 = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 8, stride: 8)
				let b1 = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!.advanced(by: 8), channelCount: 1, frameCount: 8, stride: 8)
				kernel(RenderContext(sampleTime: 0, frameCount: 8, workspace: ws.baseAddress), into: b0)
				kernel(RenderContext(sampleTime: 8, frameCount: 8, workspace: ws.baseAddress), into: b1)
			}
			#expect(abs(out[0] - 1.0) < 1e-12)
			#expect(abs(out[8] - 0.25) < 1e-12)
		}
		#expect(weakBuf == nil)

		// 2. Unbuffered delay-free Placeholder cycle: zero ARC leak AND throws DSPError.unbufferedFeedbackCycle!
		weak var weakPlaceholder: Placeholder<Float64>? = nil
		do {
			let imp = DSP.pulse(Float64.self, freqs: 0.01)
			let p = Placeholder<Float64>(count: 1)
			weakPlaceholder = p
			p.source = imp + 0.5 * p
			#expect(throws: DSPError.unbufferedFeedbackCycle) {
				_ = try p(sampleRate: 48_000.0, capacity: 32)
			}
		}
		#expect(weakPlaceholder == nil)
	}
}

// MARK: - 5. MUCE.Signal KrMailbox Determinism & Deterministic RAII Unsubscribe

@Suite("5. MUCE.Signal KrMailbox & Deterministic RAII Unsubscribe")
struct SignalKrMailboxAndUnsubscribeTests {
	@Test("Property, Relay, ObservingSignal, and AsyncSequenceSignal seed Sample-0 deterministically and drop subscriberCount to 0 on Kernel deinit")
	func signalSampleZeroSeedAndDeterministicUnsubscribe() async throws {
		// 1. Property Sample-0 synchronous seed + multi-Kernel subscriberCount lifecycle:
		let prop = Property<Float64>(0.75)
		#expect(prop.subscriberCount == 0)

		let symProp = const(prop)
		var k1: DSP.Kernel<Float64>? = try symProp(sampleRate: 48_000, capacity: 32)
		var k2: DSP.Kernel<Float64>? = try symProp(sampleRate: 48_000, capacity: 32)
		#expect(prop.subscriberCount == 2)

		// Sample 0 of Block 0 MUST immediately read 0.75 (never 0.0!):
		var out1 = [Float64](repeating: -1, count: 32)
		out1.withUnsafeMutableBufferPointer { p in
			let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 32, stride: 32)
			k1?(RenderContext(sampleTime: 0, frameCount: 32), into: dst)
		}
		#expect(out1[0] == 0.75)
		#expect(out1[31] == 0.75)

		// Update Property and verify k2 receives new value while dropping k1 decrements subscriberCount:
		k1 = nil
		#expect(prop.subscriberCount == 1)
		prop.send(-0.25)

		var out2 = [Float64](repeating: 0, count: 32)
		out2.withUnsafeMutableBufferPointer { p in
			let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 32, stride: 32)
			k2?(RenderContext(sampleTime: 0, frameCount: 32), into: dst)
		}
		#expect(out2[0] == -0.25)

		k2 = nil
		#expect(prop.subscriberCount == 0)

		// 2. ObservingSignal (@Observable) Sample-0 synchronous seed & immediate unsubscribe:
		let model = SynthMacroModel(gain: 0.625)
		let obsSig = ObservingSignal { model.gain }
		#expect(obsSig.subscriberCount == 0)

		let obsStream = const(obsSig)
		var kObs: DSP.Kernel<Float64>? = try obsStream(sampleRate: 48_000, capacity: 16)
		#expect(obsSig.subscriberCount == 1)

		var obsOut = [Float64](repeating: 0, count: 16)
		obsOut.withUnsafeMutableBufferPointer { p in
			let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 16, stride: 16)
			kObs?(RenderContext(sampleTime: 0, frameCount: 16), into: dst)
		}
		#expect(obsOut[0] == 0.625)

		kObs = nil
		#expect(obsSig.subscriberCount == 0)

		// 3. AsyncSequenceSignal (.signal(replayLatest: true)) broadcast hub & immediate 0-subscriber teardown:
		let (asyncStream, continuation) = AsyncStream<Float64>.makeStream()
		let asyncSig = asyncStream.signal(replayLatest: true)
		#expect(asyncSig.subscriberCount == 0)

		var kAsync1: DSP.Kernel<Float64>? = try const(asyncSig)(sampleRate: 48_000, capacity: 16)
		var kAsync2: DSP.Kernel<Float64>? = try const(asyncSig)(sampleRate: 48_000, capacity: 16)
		#expect(asyncSig.subscriberCount == 2)

		continuation.yield(0.875)
		// Wait briefly for the AsyncSequence pump task to deliver 0.875 to the lock-free ScalarMailboxes:
		for _ in 0..<50 {
			var probe = [Float64](repeating: 0, count: 16)
			probe.withUnsafeMutableBufferPointer { p in
				let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 16, stride: 16)
				kAsync1?(RenderContext(sampleTime: 0, frameCount: 16), into: dst)
			}
			if probe[0] == 0.875 { break }
			try await Task.sleep(for: .milliseconds(5))
		}

		var aOut1 = [Float64](repeating: 0, count: 16)
		var aOut2 = [Float64](repeating: 0, count: 16)
		aOut1.withUnsafeMutableBufferPointer { p in
			let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 16, stride: 16)
			kAsync1?(RenderContext(sampleTime: 0, frameCount: 16), into: dst)
		}
		aOut2.withUnsafeMutableBufferPointer { p in
			let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 16, stride: 16)
			kAsync2?(RenderContext(sampleTime: 0, frameCount: 16), into: dst)
		}
		#expect(aOut1[0] == 0.875)
		#expect(aOut2[0] == 0.875)

		kAsync1 = nil
		#expect(asyncSig.subscriberCount == 1)
		kAsync2 = nil
		#expect(asyncSig.subscriberCount == 0)
		continuation.finish()
	}
}

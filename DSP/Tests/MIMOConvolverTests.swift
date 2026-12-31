//
//  MIMOConvolverTests.swift
//  MUTE
//
import Darwin
import Signal
import Testing
import typealias CoreMedia.CMTime
@testable import DSP

@Suite("MIMOConvolver & DualPathMIMOConvolver RT-Safe Convolution")
struct MIMOConvolverTests {

    private static func makeTestSignals(inputCount U: Int,
                                        outputCount Y: Int,
                                        firLength L: Int,
                                        totalFrames N: Int) -> (input: [Float64], irs: [Float64], reference: [Float64]) {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        func nextUniform() -> Float64 {
            state ^= state >> 12
            state ^= state << 25
            state ^= state >> 27
            let v = state &* 0x2545_F491_4F6C_DD1D
            return Float64(Int64(bitPattern: v) >> 11) * (1.0 / Float64(1 << 52))
        }

        var input = [Float64](repeating: 0.0, count: N * U)
        for i in 0..<(N * U) {
            input[i] = 0.5 * nextUniform()
        }

        var irs = [Float64](repeating: 0.0, count: U * Y * L)
        for u in 0..<U {
            for y in 0..<Y {
                let base = (u * Y + y) * L
                // Leave one pair's late tail partitions identically zero to exercise sparse tail skipping
                let maxActiveSample = (u == 1 && y == 2) ? 128 : L
                for k in 0..<maxActiveSample {
                    let decay = Darwin.exp(-4.5 * Float64(k) / Float64(L))
                    irs[base + k] = 0.35 * decay * nextUniform()
                }
            }
        }

        // Exact naive O(U * Y * N * L) time-domain MIMO reference
        var reference = [Float64](repeating: 0.0, count: Y * N)
        for y in 0..<Y {
            let outBase = y * N
            for n in 0..<N {
                var acc = 0.0
                let kMax = min(n, L - 1)
                for u in 0..<U {
                    let irBase = (u * Y + y) * L
                    for k in 0...kMax {
                        acc += irs[irBase + k] * input[(n - k) * U + u]
                    }
                }
                reference[outBase + n] = acc
            }
        }
        return (input, irs, reference)
    }

    @Test("Exact numerical parity (< 1e-11) across irregular host block sizes [1, 7, 32, 64, 137, 512] & 8 partitions")
    func exactParityIrregularBlockSizes() throws {
        let U = 3
        let Y = 4
        let L = 512
        let N = 1600
        let (input, irs, reference) = Self.makeTestSignals(inputCount: U, outputCount: Y, firLength: L, totalFrames: N)

        let conv = try #require(MIMOConvolver(inputCount: U, outputCount: Y, irs: irs, firLength: L))
        #expect(conv.inputCount == U)
        #expect(conv.outputCount == Y)
        #expect(conv.maxFIRLength == L)
        #expect(conv.activeFIRLength == L)
        // Total possible tail partitions = U * Y * (512/64 - 1) = 3 * 4 * 7 = 84;
        // pair (1, 2) zeroes samples [128..<512] (6 partitions), leaving 78 active tail partitions.
        #expect(conv.activeTailPartitions == 78)

        let blockSizes = [1, 7, 32, 64, 137, 512]
        for blockSize in blockSizes {
            conv.reset()
            let outStride = N + 16 // non-tight stride > N to verify strided planar addressing
            var output = [Float64](repeating: -999.0, count: Y * outStride)

            input.withUnsafeBufferPointer { inBuf in
                output.withUnsafeMutableBufferPointer { outBuf in
                    let inBase = inBuf.baseAddress!
                    let outBase = outBuf.baseAddress!
                    var offset = 0
                    while offset < N {
                        let frames = min(blockSize, N - offset)
                        conv.process(inputInterleaved: inBase.advanced(by: offset * U),
                                     outputPlanar: outBase.advanced(by: offset),
                                     outputChannels: Y,
                                     outputStride: outStride,
                                     frames: frames,
                                     accumulate: false)
                        offset += frames
                    }
                }
            }

            var maxErr = 0.0
            for y in 0..<Y {
                for n in 0..<N {
                    let diff = abs(output[y * outStride + n] - reference[y * N + n])
                    if diff > maxErr { maxErr = diff }
                }
            }
            #expect(maxErr < 1e-11, "Block size \(blockSize) exceeded tolerance: maxErr = \(maxErr)")
        }

        // Also verify mixed cycling block schedule [1, 7, 32, 64, 137, 512] + planar input + accumulate mode
        conv.reset()
        var inputPlanar = [Float64](repeating: 0.0, count: U * N)
        for u in 0..<U {
            for n in 0..<N {
                inputPlanar[u * N + n] = input[n * U + u]
            }
        }
        let bias = 0.25
        var accumOut = [Float64](repeating: bias, count: Y * N)
        inputPlanar.withUnsafeBufferPointer { inPl in
            accumOut.withUnsafeMutableBufferPointer { outBuf in
                var offset = 0
                var idx = 0
                while offset < N {
                    let blk = min(blockSizes[idx % blockSizes.count], N - offset)
                    conv.process(inputPlanar: inPl.baseAddress!.advanced(by: offset),
                                 inputStride: N,
                                 outputPlanar: outBuf.baseAddress!.advanced(by: offset),
                                 outputChannels: Y,
                                 outputStride: N,
                                 frames: blk,
                                 accumulate: true)
                    offset += blk
                    idx += 1
                }
            }
        }
        var maxMixedErr = 0.0
        for y in 0..<Y {
            for n in 0..<N {
                let diff = abs((accumOut[y * N + n] - bias) - reference[y * N + n])
                if diff > maxMixedErr { maxMixedErr = diff }
            }
        }
        #expect(maxMixedErr < 1e-11)
    }

    @Test("Lock-free stage(...) update and C1 raised-cosine crossfade with zero discontinuity")
    func lockFreeStageAndC1Crossfade() throws {
        let U = 2
        let Y = 2
        let xfadeLen = 256

        // Bank A (firLength = 128): output 0 = 1.0 * x0[n] + 0.25 * x0[n - 64], output 1 = -0.5 * x1[n]
        var irA = [Float64](repeating: 0.0, count: U * Y * 128)
        irA[(0 * Y + 0) * 128 + 0] = 1.0
        irA[(0 * Y + 0) * 128 + 64] = 0.25
        irA[(1 * Y + 1) * 128 + 0] = -0.5

        // Bank B (firLength = 256): output 0 = 2.0 * x0[n] + 0.5 * x0[n - 128], output 1 = +0.5 * x1[n]
        var irB = [Float64](repeating: 0.0, count: U * Y * 256)
        irB[(0 * Y + 0) * 256 + 0] = 2.0
        irB[(0 * Y + 0) * 256 + 128] = 0.5
        irB[(1 * Y + 1) * 256 + 0] = 0.5

        let conv = try #require(
            irA.withUnsafeBufferPointer { bufA in
                MIMOConvolver(inputCount: U,
                              outputCount: Y,
                              irs: bufA,
                              firLength: 128,
                              maxFIRLength: 512,
                              crossfadeSamples: xfadeLen)
            }
        )

        // 1. Warm up shared FDL history with constant DC input (x0 = 1.0, x1 = 1.0) over 256 samples
        let warmFrames = 256
        let dcWarm = [Float64](repeating: 1.0, count: warmFrames * U)
        var outWarm = [Float64](repeating: 0.0, count: Y * warmFrames)
        dcWarm.withUnsafeBufferPointer { inB in
            outWarm.withUnsafeMutableBufferPointer { outB in
                conv.process(inputInterleaved: inB.baseAddress!,
                             outputPlanar: outB.baseAddress!,
                             outputChannels: Y,
                             outputStride: warmFrames,
                             frames: warmFrames)
            }
        }
        // Steady-state of Bank A after n >= 64: out0 = 1.25, out1 = -0.5
        #expect(abs(outWarm[warmFrames - 1] - 1.25) < 1e-13)
        #expect(abs(outWarm[warmFrames + warmFrames - 1] - (-0.5)) < 1e-13)

        // 2. Stage Bank B (which reads tap 128 from ALREADY populated shared FDL!) and process across irregular chunks
        #expect(conv.stage(irs: irB, firLength: 256))

        let postFrames = 384
        let dcPost = [Float64](repeating: 1.0, count: postFrames * U)
        var outPost = [Float64](repeating: 0.0, count: Y * postFrames)
        let chunks = [7, 32, 64, 137, 144]
        dcPost.withUnsafeBufferPointer { inB in
            outPost.withUnsafeMutableBufferPointer { outB in
                var offset = 0
                for c in chunks {
                    conv.process(inputInterleaved: inB.baseAddress!.advanced(by: offset * U),
                                 outputPlanar: outB.baseAddress!.advanced(by: offset),
                                 outputChannels: Y,
                                 outputStride: postFrames,
                                 frames: c)
                    offset += c
                }
            }
        }
        #expect(conv.activeFIRLength == 256)

        // Verify exact C1 raised-cosine interpolation from steady-state A (1.25, -0.5) to steady-state B (2.5, +0.5)
        // Notice: because FDL input history is shared across slots, Bank B's tap at 128 is IMMEDIATELY valid at sample 0!
        var maxCurveErr0 = 0.0
        var maxCurveErr1 = 0.0
        var prev0 = 1.25
        var maxStep0 = 0.0

        for i in 0..<postFrames {
            let pos = min(xfadeLen, i + 1)
            let wNew = (pos >= xfadeLen) ? 1.0 : (0.5 * (1.0 - Darwin.cos(.pi * Float64(pos) / Float64(xfadeLen))))
            let exp0 = (1.0 - wNew) * 1.25 + wNew * 2.50
            let exp1 = (1.0 - wNew) * (-0.5) + wNew * 0.5

            let y0 = outPost[i]
            let y1 = outPost[postFrames + i]
            maxCurveErr0 = max(maxCurveErr0, abs(y0 - exp0))
            maxCurveErr1 = max(maxCurveErr1, abs(y1 - exp1))
            maxStep0 = max(maxStep0, abs(y0 - prev0))
            prev0 = y0
        }

        #expect(maxCurveErr0 < 1e-12)
        #expect(maxCurveErr1 < 1e-12)
        // Maximum step of C1 raised cosine of amplitude 1.25 over 256 samples is 1.25 * pi / (2 * 256) ≈ 0.00767
        #expect(maxStep0 < 0.008)
    }

    @Test("DualPathMIMOConvolver auxiliary gain (0.0 vs 1.0), linear slewing, and shelf pole modulation")
    func dualPathGainAndShelfPoleModulation() async throws {
        let U = 2
        let Y = 3
        let L = 512
        let N = 1024
        let (input, irDir, _) = Self.makeTestSignals(inputCount: U, outputCount: Y, firLength: L, totalFrames: N)
        let (_, irAux, _) = Self.makeTestSignals(inputCount: U, outputCount: Y, firLength: L, totalFrames: N + 17)

        var irSum = [Float64](repeating: 0.0, count: U * Y * L)
        for i in 0..<irSum.count {
            irSum[i] = irDir[i] + irAux[i]
        }

        let singleDir = try #require(MIMOConvolver(inputCount: U, outputCount: Y, irs: irDir, firLength: L))
        let singleSum = try #require(MIMOConvolver(inputCount: U, outputCount: Y, irs: irSum, firLength: L))

        // 1) auxGain == 0.0 matches direct-only bank; auxGain == 1.0 (pole == 0.0) matches (direct + auxiliary) sum
        let dualZero = try #require(DualPathMIMOConvolver(inputCount: U,
                                                          outputCount: Y,
                                                          directIRs: irDir,
                                                          auxiliaryIRs: irAux,
                                                          firLength: L,
                                                          slewSamples: 64,
                                                          auxGain: 0.0,
                                                          auxShelfPole: 0.0))
        let dualOne = try #require(DualPathMIMOConvolver(inputCount: U,
                                                         outputCount: Y,
                                                         directIRs: irDir,
                                                         auxiliaryIRs: irAux,
                                                         firLength: L,
                                                         slewSamples: 64,
                                                         auxGain: 1.0,
                                                         auxShelfPole: 0.0))

        var outRefDir = [Float64](repeating: 0.0, count: Y * N)
        var outRefSum = [Float64](repeating: 0.0, count: Y * N)
        var outDual0 = [Float64](repeating: 0.0, count: Y * N)
        var outDual1 = [Float64](repeating: 0.0, count: Y * N)

        let blocks = [7, 32, 64, 137]
        input.withUnsafeBufferPointer { inB in
            outRefDir.withUnsafeMutableBufferPointer { b0 in
                singleDir.process(inputInterleaved: inB.baseAddress!, outputPlanar: b0.baseAddress!, outputChannels: Y, outputStride: N, frames: N)
            }
            outRefSum.withUnsafeMutableBufferPointer { b1 in
                singleSum.process(inputInterleaved: inB.baseAddress!, outputPlanar: b1.baseAddress!, outputChannels: Y, outputStride: N, frames: N)
            }
            outDual0.withUnsafeMutableBufferPointer { d0 in
                outDual1.withUnsafeMutableBufferPointer { d1 in
                    var off = 0
                    var k = 0
                    while off < N {
                        let c = min(blocks[k % blocks.count], N - off)
                        dualZero.process(inputInterleaved: inB.baseAddress!.advanced(by: off * U),
                                         outputPlanar: d0.baseAddress!.advanced(by: off),
                                         outputChannels: Y,
                                         outputStride: N,
                                         frames: c)
                        dualOne.process(inputInterleaved: inB.baseAddress!.advanced(by: off * U),
                                        outputPlanar: d1.baseAddress!.advanced(by: off),
                                        outputChannels: Y,
                                        outputStride: N,
                                        frames: c)
                        off += c
                        k += 1
                    }
                }
            }
        }

        let errZero = zip(outDual0, outRefDir).map { abs($0 - $1) }.max() ?? 1.0
        let errOne = zip(outDual1, outRefSum).map { abs($0 - $1) }.max() ?? 1.0
        #expect(errZero < 1e-13)
        #expect(errOne < 1e-11)

        // 2) Sample-boundary-invariant linear per-sample gain slewing (0.0 -> 1.0 over 128 samples)
        let zeroIR = [Float64](repeating: 0.0, count: 64)
        var unitIR = [Float64](repeating: 0.0, count: 64)
        unitIR[0] = 1.0

        let slewConv = try #require(DualPathMIMOConvolver(inputCount: 1,
                                                          outputCount: 1,
                                                          directIRs: zeroIR,
                                                          auxiliaryIRs: unitIR,
                                                          firLength: 64,
                                                          slewSamples: 128,
                                                          auxGain: 0.0,
                                                          auxShelfPole: 0.0))
        slewConv.auxGain = 1.0
        let ones = [Float64](repeating: 1.0, count: 160)
        var rampOut = [Float64](repeating: 0.0, count: 160)
        let slewChunks = [1, 7, 32, 64, 24, 32]
        ones.withUnsafeBufferPointer { inB in
            rampOut.withUnsafeMutableBufferPointer { outB in
                var off = 0
                for c in slewChunks {
                    slewConv.process(inputInterleaved: inB.baseAddress!.advanced(by: off),
                                     outputPlanar: outB.baseAddress!.advanced(by: off),
                                     outputChannels: 1,
                                     outputStride: 160,
                                     frames: c)
                    off += c
                }
            }
        }
        for i in 0..<128 {
            let expected = Float64(i + 1) / 128.0
            #expect(abs(rampOut[i] - expected) < 1e-13)
        }
        for i in 128..<160 {
            #expect(abs(rampOut[i] - 1.0) < 1e-15)
        }

        // 3) 1-pole shelf/lowpass pole modulation: unity DC vs exact (1 - p)/(1 + p) Nyquist attenuation
        let p = DualPathMIMOConvolver.shelfPole(cutoffHz: 1500.0, sampleRate: 48_000.0)
        #expect(p > 0.80 && p < 0.85)
        slewConv.setAuxiliaryParameters(gain: 1.0, shelfPole: p, highShelfGain: 0.0, immediate: true)
        slewConv.reset()

        // Step response to DC = 1.0 settles to 1.0
        let dcLen = 256
        let dcIn = [Float64](repeating: 1.0, count: dcLen)
        var dcOut = [Float64](repeating: 0.0, count: dcLen)
        dcIn.withUnsafeBufferPointer { inB in
            dcOut.withUnsafeMutableBufferPointer { outB in
                slewConv.process(inputInterleaved: inB.baseAddress!,
                                 outputPlanar: outB.baseAddress!,
                                 outputChannels: 1,
                                 outputStride: dcLen,
                                 frames: dcLen)
            }
        }
        #expect(abs(dcOut[dcLen - 1] - 1.0) < 1e-10)

        // Nyquist alternating (+1, -1) settles to magnitude (1 - p) / (1 + p)
        slewConv.reset()
        let nyqIn = (0..<dcLen).map { ($0 & 1) == 0 ? 1.0 : -1.0 }
        var nyqOut = [Float64](repeating: 0.0, count: dcLen)
        nyqIn.withUnsafeBufferPointer { inB in
            nyqOut.withUnsafeMutableBufferPointer { outB in
                slewConv.process(inputInterleaved: inB.baseAddress!,
                                 outputPlanar: outB.baseAddress!,
                                 outputChannels: 1,
                                 outputStride: dcLen,
                                 frames: dcLen)
            }
        }
        let expectedNyqGain = (1.0 - p) / (1.0 + p)
        #expect(abs(abs(nyqOut[dcLen - 1]) - expectedNyqGain) < 1e-10)

        // High-shelf mode with auxHighShelfGain = 0.25 settles at Nyquist to lp + 0.25 * (1 - (-lp))?
        // Wait: for x[n] = (-1)^n, steady-state s[n] = (-1)^n * (1-p)/(1+p), so s[n] + hf*(x[n] - s[n])
        // has gain (1 - hf) * (1 - p)/(1 + p) + hf.
        let hfFloor = 0.25
        slewConv.setAuxiliaryParameters(gain: 1.0, shelfPole: p, highShelfGain: hfFloor, immediate: true)
        slewConv.reset()
        nyqIn.withUnsafeBufferPointer { inB in
            nyqOut.withUnsafeMutableBufferPointer { outB in
                slewConv.process(inputInterleaved: inB.baseAddress!,
                                 outputPlanar: outB.baseAddress!,
                                 outputChannels: 1,
                                 outputStride: dcLen,
                                 frames: dcLen)
            }
        }
        let expectedShelfNyq = (1.0 - hfFloor) * expectedNyqGain + hfFloor
        #expect(abs(abs(nyqOut[dcLen - 1]) - expectedShelfNyq) < 1e-10)

        // 4) Concurrent control-thread modulation vs RT processing (verifies zero Swift dynamic exclusivity traps)
        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                for step in 0..<200 {
                    let t = Float64(step) / 200.0
                    dualOne.auxGain = 0.2 + 0.8 * t
                    dualOne.auxShelfPole = 0.75 * (1.0 - t)
                    dualOne.auxHighShelfGain = 0.15 * t
                }
            }
            group.addTask {
                var rtOut = [Float64](repeating: 0.0, count: Y * 64)
                input.withUnsafeBufferPointer { inB in
                    rtOut.withUnsafeMutableBufferPointer { outB in
                        for block in 0..<200 {
                            let off = (block * 7) % (N - 64)
                            dualOne.process(inputInterleaved: inB.baseAddress!.advanced(by: off * U),
                                            outputPlanar: outB.baseAddress!,
                                            outputChannels: Y,
                                            outputStride: 64,
                                            frames: 64)
                            #expect(outB[0].isFinite)
                        }
                    }
                }
            }
        }
    }

    @Test("DSP.Stream mimoConvolve integration supports independent polyphonic Signal instances")
    func streamIntegrationPolyphony() throws {
        let interval = CMTime(value: 1, timescale: 48_000)
        let frames = 128

        // 2-channel source stream: ch0 = 1.0, ch1 = 2.0
        let src = stack(const(1.0), const(2.0))
        #expect(src.count == 2)

        // Initial 2 -> 3 IR matrix (firLength = 64):
        // y0 = 1.0 * u0 + 0.5 * u1 = 2.0
        // y1 = 0.0 * u0 + 1.5 * u1 = 3.0
        // y2 = -1.0 * u0 + 1.0 * u1 = 1.0
        var ir0 = [Float64](repeating: 0.0, count: 2 * 3 * 64)
        ir0[(0 * 3 + 0) * 64 + 0] = 1.0
        ir0[(1 * 3 + 0) * 64 + 0] = 0.5
        ir0[(1 * 3 + 1) * 64 + 0] = 1.5
        ir0[(0 * 3 + 2) * 64 + 0] = -1.0
        ir0[(1 * 3 + 2) * 64 + 0] = 1.0

        let irSignal = Property<[Float64]>(ir0)
        let convolved = mimoConvolve(src, outputCount: 3, irs: irSignal, firLength: 64, maxFIRLength: 128, crossfadeSamples: 64)
        #expect(convolved.count == 3)

        let kernel = try convolved(sampleRate: 48_000, capacity: frames)
        let ws = kernel.makeWorkspace()
        var out = [Float64](repeating: 0.0, count: 3 * frames)
        out.withUnsafeMutableBufferPointer { p in
            let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 3, frameCount: frames, stride: frames)
            kernel(RenderContext(sampleTime: 0, frameCount: frames, workspace: ws.baseAddress), into: dst)
        }

        #expect(abs(out[0 * frames + frames - 1] - 2.0) < 1e-12)
        #expect(abs(out[1 * frames + frames - 1] - 3.0) < 1e-12)
        #expect(abs(out[2 * frames + frames - 1] - 1.0) < 1e-12)
    }
}

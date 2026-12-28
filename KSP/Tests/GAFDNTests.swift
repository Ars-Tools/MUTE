//
//  GAFDNTests.swift
//  MUTE — Unit Tests for PSPGAFDN / PSPGAMIMORoom Unitarity & Stability Clamping
//
import Acoustica
import Foundation
import KSP
import Testing

@Suite("KSP GA FDN Unitarity & Safety")
struct GAFDNTests {

    @Test("Hadamard and Householder exact unitarity (n = 4, 8, 16)")
    func fdnFeedbackMatrixUnitarity() {
        for n in [4, 8, 16] {
            for useHadamard in [true, false] {
                var qCols = Array<Double>(repeating: 0.0, count: n * n)
                for col in 0..<n {
                    var v = Array<Double>(repeating: 0.0, count: n)
                    v[col] = 1.0
                    v.withUnsafeMutableBufferPointer { buf in
                        psp_ga_fdn_mix_vector(buf.baseAddress!, Int32(n), useHadamard)
                    }
                    for row in 0..<n {
                        qCols[col * n + row] = v[row]
                    }
                }
                var frobSq = 0.0
                for i in 0..<n {
                    for j in 0..<n {
                        var dot = 0.0
                        for k in 0..<n {
                            dot = fma(qCols[i * n + k], qCols[j * n + k], dot)
                        }
                        let diff = dot - ((i == j) ? 1.0 : 0.0)
                        frobSq = fma(diff, diff, frobSq)
                    }
                }
                let frobErr = frobSq.squareRoot()
                #expect(frobErr < 1e-14, "n=\(n) hadamard=\(useHadamard) ||Q^T Q - I||_F = \(frobErr)")
            }
        }
    }

    @Test("Over-unity loop gains, NaN/Inf inputs, and non-positive tap delays are safely clamped")
    func fdnSafetyClampingPreventsDivergence() {
        let primes16: [Int32] = [1423, 1531, 1657, 1783, 1931, 2081, 2243, 2423,
                                 2617, 2833, 3049, 3299, 3557, 3833, 4139, 4481]

        // 1) Standalone PSPGAFDNState with g_dc = 1.05, NaN/Inf gains/poles, and negative early tap delay
        var fdnCfg = PSPGAFDNConfig()
        fdnCfg.line_count = 16
        fdnCfg.use_hadamard = true
        withUnsafeMutableBytes(of: &fdnCfg.lengths) { lRaw in
            withUnsafeMutableBytes(of: &fdnCfg.g_dc) { dcRaw in
                withUnsafeMutableBytes(of: &fdnCfg.g_hf) { hfRaw in
                    withUnsafeMutableBytes(of: &fdnCfg.pole) { pRaw in
                        withUnsafeMutableBytes(of: &fdnCfg.input_gain) { inRaw in
                            withUnsafeMutableBytes(of: &fdnCfg.output_gain) { outRaw in
                                let lB = lRaw.bindMemory(to: Int32.self)
                                let dcB = dcRaw.bindMemory(to: Double.self)
                                let hfB = hfRaw.bindMemory(to: Double.self)
                                let pB = pRaw.bindMemory(to: Double.self)
                                let inB = inRaw.bindMemory(to: Double.self)
                                let outB = outRaw.bindMemory(to: Double.self)
                                for i in 0..<16 {
                                    lB[i] = primes16[i]
                                    dcB[i] = (i == 3) ? .nan : 1.05
                                    hfB[i] = (i == 5) ? .infinity : -1.08
                                    pB[i] = (i == 7) ? .nan : 1.25
                                    inB[i] = (i == 2) ? .nan : 0.25
                                    outB[i] = (i % 2 == 0) ? 0.25 : -0.25
                                }
                            }
                        }
                    }
                }
            }
        }
        let badEarly = [PSPGAEarlyTap(delay: -5, w: (0.5, .nan, 0.25, .infinity))]
        let stateOpt = badEarly.withUnsafeBufferPointer { eb in
            psp_ga_fdn_create(&fdnCfg, eb.baseAddress, Int32(eb.count))
        }
        guard let state = stateOpt else {
            Issue.record("psp_ga_fdn_create returned nil")
            return
        }
        defer { psp_ga_fdn_destroy(state) }

        let frames = 96_000
        var irStandalone = Array<Double>(repeating: 0.0, count: frames)
        irStandalone.withUnsafeMutableBufferPointer { buf in
            psp_ga_fdn_render_ir(state, buf.baseAddress!, Int32(frames))
        }
        let standaloneFinite = irStandalone.allSatisfy(\.isFinite)
        #expect(standaloneFinite)
        let maxTailStandalone = irStandalone[(frames - 8000)..<frames].map(abs).max() ?? .infinity
        #expect(maxTailStandalone < 2.0, "Clamped standalone FDN must remain bounded (got \(maxTailStandalone))")

        // 2) MIMO room engine with g_dc = 1.05 / NaN inputs and max_delay_samples query
        guard let room = psp_ga_mimo_create(48_000.0, 1, 1, 1.0, 128) else {
            Issue.record("psp_ga_mimo_create returned nil")
            return
        }
        defer { psp_ga_mimo_destroy(room) }
        #expect(psp_ga_mimo_max_delay_samples(room) >= 48_000)

        var mimoCfg = PSPGAMIMOFDNConfig()
        mimoCfg.line_count = 16
        mimoCfg.use_hadamard = true
        mimoCfg.enable_fdn = true
        withUnsafeMutableBytes(of: &mimoCfg.lengths) { lRaw in
            withUnsafeMutableBytes(of: &mimoCfg.g_dc) { dcRaw in
                withUnsafeMutableBytes(of: &mimoCfg.g_hf) { hfRaw in
                    withUnsafeMutableBytes(of: &mimoCfg.pole) { pRaw in
                        withUnsafeMutableBytes(of: &mimoCfg.inject_delay) { idRaw in
                            withUnsafeMutableBytes(of: &mimoCfg.inject_gain) { igRaw in
                                withUnsafeMutableBytes(of: &mimoCfg.output_gain) { ogRaw in
                                    let lB = lRaw.bindMemory(to: Int32.self)
                                    let dcB = dcRaw.bindMemory(to: Double.self)
                                    let hfB = hfRaw.bindMemory(to: Double.self)
                                    let pB = pRaw.bindMemory(to: Double.self)
                                    let idB = idRaw.bindMemory(to: Int32.self)
                                    let igB = igRaw.bindMemory(to: Double.self)
                                    let ogB = ogRaw.bindMemory(to: Double.self)
                                    for i in 0..<16 {
                                        lB[i] = primes16[i]
                                        dcB[i] = (i == 0) ? .nan : 1.05
                                        hfB[i] = -1.05
                                        pB[i] = (i == 1) ? .nan : 1.5
                                        idB[i] = 16
                                        igB[i] = (i == 4) ? .nan : 0.25
                                        ogB[i] = (i == 6) ? .infinity : ((i % 2 == 0) ? 0.25 : -0.25)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let mimoTaps = [PSPGAMIMOTap(emitter: 0, receiver: 0, delay: -3,
                                     w: (1.0, .nan, 0.0, 0.0), g_dc: .nan, g_hf: 0.5, pole: 2.0)]
        let stagedOK = mimoTaps.withUnsafeBufferPointer { tb in
            psp_ga_mimo_stage(room, 1, &mimoCfg, tb.baseAddress, Int32(tb.count))
        }
        #expect(stagedOK)

        var imp = [1.0]
        let zeroChunk = Array<Double>(repeating: 0.0, count: 1024)
        var outChunk = Array<Double>(repeating: 0.0, count: 1024)
        psp_ga_mimo_render(room, &imp, &outChunk, 1, 1, 1, false)
        #expect(outChunk[0].isFinite)
        var maxMIMO = abs(outChunk[0])
        for _ in 0..<180 {
            psp_ga_mimo_render(room, zeroChunk, &outChunk, 1024, 1, 1024, false)
            for v in outChunk {
                #expect(v.isFinite)
                if abs(v) > maxMIMO { maxMIMO = abs(v) }
            }
        }
        #expect(maxMIMO < 2.0, "Clamped MIMO FDN must not diverge (max=\(maxMIMO))")
    }
}

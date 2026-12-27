//
//  KernelSuitesTests.swift
//  MUTE — Unit Tests for KSPMIMOConvolver, KSPModalBank + Nonlinear Junctions,
//         and 3D BEM Oriented Dipoles & SIMD Split Scattered Evaluation
//
import Accelerate
import Acoustica
import Foundation
import KSP
import simd
import Testing

private struct Cplx {
    var re: Double
    var im: Double
    static let zero = Cplx(0, 0)
    init(_ re: Double, _ im: Double = 0.0) { self.re = re; self.im = im }
    init(_ c: PSPDirectBEMComplex) { self.re = c.re; self.im = c.im }
    var norm: Double { hypot(re, im) }
    static prefix func - (a: Cplx) -> Cplx { Cplx(-a.re, -a.im) }
    static func + (a: Cplx, b: Cplx) -> Cplx { Cplx(a.re + b.re, a.im + b.im) }
    static func - (a: Cplx, b: Cplx) -> Cplx { Cplx(a.re - b.re, a.im - b.im) }
    static func * (a: Cplx, b: Cplx) -> Cplx { Cplx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re) }
    static func * (s: Double, a: Cplx) -> Cplx { Cplx(s * a.re, s * a.im) }
    static func / (a: Cplx, s: Double) -> Cplx { Cplx(a.re / s, a.im / s) }
}

@Suite("KSP Reusable Kernel Suites")
struct KernelSuitesTests {

    // MARK: - 1. Generic Zero-Latency Partitioned MIMO Convolver

    @Test("MIMO convolver matches naive time-domain convolution (< 1e-11) across irregular block sizes & sparse partitions")
    func mimoConvolverExactAndSampleBoundaryInvariant() {
        let U = 5
        let Y = 4
        let firLen = 512 // 8 partitions of 64 samples
        let frames = 1450

        guard let conv = ksp_mimo_convolver_create(Int32(U), Int32(Y), Int32(firLen), 128) else {
            Issue.record("Failed to create KSPMIMOConvolver")
            return
        }
        defer { ksp_mimo_convolver_destroy(conv) }

        #expect(ksp_mimo_convolver_num_inputs(conv) == Int32(U))
        #expect(ksp_mimo_convolver_num_outputs(conv) == Int32(Y))
        #expect(ksp_mimo_convolver_max_fir_len(conv) == Int32(firLen))

        // Build mixed sparse & dense MIMO IRs:
        // - Some pairs completely zero
        // - Some pairs head-only (< 64 taps)
        // - Some pairs full 512-tap decaying oscillatory tails
        var hIRs = Array<Double>(repeating: 0.0, count: U * Y * firLen)
        var expectedActiveTailParts = 0
        for u in 0..<U {
            for y in 0..<Y {
                let base = (u * Y + y) * firLen
                if (u + y) % 4 == 0 {
                    // Completely inactive (zero) pair
                    continue
                } else if (u + y) % 4 == 1 {
                    // Head-only pair (taps 5..<42)
                    for n in 5..<42 {
                        hIRs[base + n] = 0.35 * sin(0.27 * Double(n + u + 1)) * exp(-0.04 * Double(n))
                    }
                } else {
                    // Multi-partition pair with active and zero tail partitions
                    for n in 0..<firLen {
                        let part = n / 64
                        if part == 3 || part == 6 { continue } // sparse zero tail holes
                        let env = exp(-0.0045 * Double(n))
                        hIRs[base + n] = (0.22 / Double(1 + u)) * cos(0.11 * Double(n * (y + 1)) + Double(u)) * env
                    }
                    expectedActiveTailParts += 5 // parts 1, 2, 4, 5, 7
                }
            }
        }

        let staged = hIRs.withUnsafeBufferPointer { buf in
            ksp_mimo_convolver_stage(conv, buf.baseAddress!, Int32(firLen))
        }
        #expect(staged)
        #expect(ksp_mimo_convolver_active_fir_len(conv) == Int32(firLen))
        #expect(ksp_mimo_convolver_active_tail_partitions(conv) == Int32(expectedActiveTailParts))

        // Deterministic broadband interleaved input [frames * U]
        var xIn = Array<Double>(repeating: 0.0, count: frames * U)
        for n in 0..<frames {
            for u in 0..<U {
                let t = Double(n)
                xIn[n * U + u] = 0.6 * sin(0.031 * t * Double(u + 1))
                               + 0.3 * cos(0.173 * t + Double(u) * 0.7)
                               + ((n % 97 == u * 13) ? 0.85 : 0.0)
            }
        }

        // Exact naive time-domain MIMO reference
        var yRef = Array<Double>(repeating: 0.0, count: Y * frames)
        for y in 0..<Y {
            for n in 0..<frames {
                var sum = 0.0
                let kMax = min(n + 1, firLen)
                for u in 0..<U {
                    let hBase = (u * Y + y) * firLen
                    for k in 0..<kMax {
                        sum += hIRs[hBase + k] * xIn[(n - k) * U + u]
                    }
                }
                yRef[y * frames + n] = sum
            }
        }

        // Process with irregular co-prime block sizes to exercise all partition boundary crossings
        let blockSizes = [1, 7, 19, 32, 64, 3, 95, 128, 17, 63, 65, 251, 11, 48]
        var yOut = Array<Double>(repeating: -999.0, count: Y * frames)
        var cursor = 0
        var bIdx = 0
        xIn.withUnsafeBufferPointer { xBuf in
            yOut.withUnsafeMutableBufferPointer { yBuf in
                while cursor < frames {
                    let blk = min(blockSizes[bIdx % blockSizes.count], frames - cursor)
                    bIdx += 1
                    // Pass planar pointers offset by `cursor` with full `out_stride = frames`
                    ksp_mimo_convolver_process(conv,
                                               xBuf.baseAddress!.advanced(by: cursor * U),
                                               Int32(U),
                                               yBuf.baseAddress!.advanced(by: cursor),
                                               Int32(Y),
                                               Int32(frames),
                                               Int32(blk),
                                               false)
                    cursor += blk
                }
            }
        }

        var maxErr = 0.0
        for i in 0..<(Y * frames) {
            maxErr = max(maxErr, abs(yOut[i] - yRef[i]))
        }
        #expect(maxErr < 1.0e-11, "Max MIMO convolution error \(maxErr) exceeded 1e-11")

        // Verify accumulate = true adds cleanly onto existing planar buffer
        ksp_mimo_convolver_reset(conv)
        xIn.withUnsafeBufferPointer { xBuf in
            yOut.withUnsafeMutableBufferPointer { yBuf in
                ksp_mimo_convolver_process(conv,
                                           xBuf.baseAddress!,
                                           Int32(U),
                                           yBuf.baseAddress!,
                                           Int32(Y),
                                           Int32(frames),
                                           Int32(frames),
                                           true)
            }
        }
        var maxAccErr = 0.0
        for i in 0..<(Y * frames) {
            maxAccErr = max(maxAccErr, abs(yOut[i] - 2.0 * yRef[i]))
        }
        #expect(maxAccErr < 1.0e-11)
    }

    @Test("MIMO convolver supports 65536 max FIR length, shared FDL history handoff, and C1 raised-cosine crossfade")
    func mimoConvolverCrossfadeAndMaxLength() {
        let U = 3
        let Y = 2
        let maxLen = 65536
        let xfadeLen = 160
        let preFrames = 300   // 300 % 64 == 44 (mid-partition swap!)
        let postFrames = 400
        let totalFrames = preFrames + postFrames

        guard let conv = ksp_mimo_convolver_create(Int32(U), Int32(Y), Int32(maxLen), Int32(xfadeLen)) else {
            Issue.record("Failed to create 65536-tap KSPMIMOConvolver")
            return
        }
        defer { ksp_mimo_convolver_destroy(conv) }

        let len1 = 256
        let len2 = 1024
        var h1 = Array<Double>(repeating: 0.0, count: U * Y * len1)
        var h2 = Array<Double>(repeating: 0.0, count: U * Y * len2)
        for u in 0..<U {
            for y in 0..<Y {
                for n in 0..<len1 {
                    h1[(u * Y + y) * len1 + n] = 0.4 * exp(-0.02 * Double(n)) * cos(0.09 * Double(n + u + y))
                }
                for n in 0..<len2 {
                    h2[(u * Y + y) * len2 + n] = -0.3 * exp(-0.006 * Double(n)) * sin(0.05 * Double(n + 2 * u + y + 1))
                }
            }
        }

        // Smooth continuous input across totalFrames
        var xIn = Array<Double>(repeating: 0.0, count: totalFrames * U)
        for n in 0..<totalFrames {
            for u in 0..<U {
                xIn[n * U + u] = sin(0.04 * Double(n) + Double(u) * 0.5)
            }
        }

        // Reference full-history convolutions for h1 and h2
        func naiveConvolve(_ h: [Double], _ L: Int) -> [Double] {
            var out = Array<Double>(repeating: 0.0, count: Y * totalFrames)
            for y in 0..<Y {
                for n in 0..<totalFrames {
                    var s = 0.0
                    for u in 0..<U {
                        let base = (u * Y + y) * L
                        for k in 0..<min(n + 1, L) {
                            s += h[base + k] * xIn[(n - k) * U + u]
                        }
                    }
                    out[y * totalFrames + n] = s
                }
            }
            return out
        }
        let ref1 = naiveConvolve(h1, len1)
        let ref2 = naiveConvolve(h2, len2)

        #expect(h1.withUnsafeBufferPointer { ksp_mimo_convolver_stage(conv, $0.baseAddress!, Int32(len1)) })

        var yOut = Array<Double>(repeating: 0.0, count: Y * totalFrames)
        xIn.withUnsafeBufferPointer { xBuf in
            yOut.withUnsafeMutableBufferPointer { yBuf in
                // 1) Run preFrames with h1
                ksp_mimo_convolver_process(conv, xBuf.baseAddress!, Int32(U),
                                           yBuf.baseAddress!, Int32(Y), Int32(totalFrames),
                                           Int32(preFrames), false)

                // 2) Stage h2 (longer FIR len2 = 1024 > len1 = 256!) mid-stream and process postFrames in 29-sample chunks
                let ok = h2.withUnsafeBufferPointer { ksp_mimo_convolver_stage(conv, $0.baseAddress!, Int32(len2)) }
                #expect(ok)

                var cur = preFrames
                while cur < totalFrames {
                    let chunk = min(29, totalFrames - cur)
                    ksp_mimo_convolver_process(conv,
                                               xBuf.baseAddress!.advanced(by: cur * U), Int32(U),
                                               yBuf.baseAddress!.advanced(by: cur), Int32(Y), Int32(totalFrames),
                                               Int32(chunk), false)
                    cur += chunk
                }
            }
        }

        // Verify exact match to ref1 before crossfade, exact C1 raised-cosine blend during crossfade,
        // and exact match to full-history ref2 (proving shared FDL history was preserved!) after crossfade.
        var maxPreErr = 0.0
        var maxBlendErr = 0.0
        var maxPostErr = 0.0
        for y in 0..<Y {
            for n in 0..<preFrames {
                maxPreErr = max(maxPreErr, abs(yOut[y * totalFrames + n] - ref1[y * totalFrames + n]))
            }
            for k in 0..<xfadeLen {
                let n = preFrames + k
                let pos = k + 1
                let wNew = (pos >= xfadeLen) ? 1.0 : (0.5 * (1.0 - cos(.pi * Double(pos) / Double(xfadeLen))))
                let expected = wNew * ref2[y * totalFrames + n] + (1.0 - wNew) * ref1[y * totalFrames + n]
                maxBlendErr = max(maxBlendErr, abs(yOut[y * totalFrames + n] - expected))
            }
            for n in (preFrames + xfadeLen)..<totalFrames {
                maxPostErr = max(maxPostErr, abs(yOut[y * totalFrames + n] - ref2[y * totalFrames + n]))
            }
        }
        #expect(maxPreErr < 1.0e-11)
        #expect(maxBlendErr < 1.0e-11)
        #expect(maxPostErr < 1.0e-11)
    }

    // MARK: - 2. Multi-Port Modal + Foster State-Space Bank & Implicit Nonlinear Junctions

    @Test("Modal + Foster bank passivity, exact Schur velocity identity v = v_free + G*f, and block equivalence")
    func modalBankPassivityAndSchurIdentity() {
        let fs = 48_000.0
        let P = 3
        let M = 8
        let L = 4
        let Z = 2

        guard let bank = ksp_modal_bank_create(fs, Int32(P), Int32(M), Int32(L), Int32(Z)),
              let bankBlk = ksp_modal_bank_create(fs, Int32(P), Int32(M), Int32(L), Int32(Z)) else {
            Issue.record("Failed to create KSPModalBank")
            return
        }
        defer {
            ksp_modal_bank_destroy(bank)
            ksp_modal_bank_destroy(bankBlk)
        }

        // Modes spanning 110 Hz up to 18.5 kHz (> fs/4 = 12 kHz!)
        let freqsHz: [Double] = [110, 340, 890, 2150, 5400, 9800, 14200, 18500]
        let omegaM = freqsHz.map { 2.0 * .pi * $0 }
        let sigmaM = freqsHz.map { 0.002 * 2.0 * .pi * $0 }
        var phi = Array<Double>(repeating: 0.0, count: P * M)
        for p in 0..<P {
            for m in 0..<M {
                phi[p * M + m] = 0.45 * sin(Double((p + 1) * (m + 2)) * 0.63)
            }
        }

        // Mix of 1st-order real Foster poles (omega == 0) and 2nd-order complex Foster poles (omega > 0)
        let omegaF: [Double] = [0.0, 0.0, 2.0 * .pi * 16_000.0, 2.0 * .pi * 20_500.0]
        let sigmaF: [Double] = [1200.0, 8500.0, 1800.0, 2600.0]
        var psi = Array<Double>(repeating: 0.0, count: P * L)
        for p in 0..<P {
            for l in 0..<L {
                psi[p * L + l] = 0.18 * cos(Double(p * 3 + l + 1) * 0.8)
            }
        }
        let cRes: [Double] = [1.5e-7, 0.0, 2.2e-7]
        var modeOut = Array<Double>(repeating: 0.0, count: Z * M)
        var fosterOut = Array<Double>(repeating: 0.0, count: Z * L)
        for z in 0..<Z {
            for m in 0..<M { modeOut[z * M + m] = 0.02 * Double(m + z + 1) }
            for l in 0..<L { fosterOut[z * L + l] = 0.01 * Double(l + z + 1) }
        }

        for b in [bank, bankBlk] {
            #expect(ksp_modal_bank_set_modes(b, omegaM, sigmaM, phi))
            #expect(ksp_modal_bank_set_foster_poles(b, omegaF, sigmaF, psi))
            #expect(ksp_modal_bank_set_residual_compliance(b, cRes))
            #expect(ksp_modal_bank_set_output_projection(b, modeOut, fosterOut))
        }

        // Check G symmetry, positive diagonals, and non-negative driving-point Re Y(omega) >= 0
        let GPtr = ksp_modal_bank_mobility_matrix(bank)
        let G = Array(UnsafeBufferPointer(start: GPtr, count: P * P))
        for p in 0..<P {
            #expect(G[p * P + p] > 0.0)
            for q in 0..<P {
                #expect(abs(G[p * P + q] - G[q * P + p]) < 1.0e-15)
            }
            for fTest in stride(from: 0.0, through: 23_000.0, by: 500.0) {
                let reY = ksp_modal_bank_admittance_real(bank, Int32(p), 2.0 * .pi * fTest)
                #expect(reY >= 0.0)
            }
        }

        // Verify exact Schur identity v_committed == v_free + G * f and block stepping equivalence
        let frames = 200
        var forces = Array<Double>(repeating: 0.0, count: frames * P)
        for n in 0..<75 {
            for p in 0..<P {
                forces[n * P + p] = 2.5 * sin(0.19 * Double(n + p)) * exp(-0.03 * Double(n))
            }
        }

        var vSample = Array<Double>(repeating: 0.0, count: frames * P)
        var aSample = Array<Double>(repeating: 0.0, count: frames * Z)
        var vFree = Array<Double>(repeating: 0.0, count: P)
        var maxSchurErr = 0.0
        var prevEnergyAfterForce = Double.infinity

        for n in 0..<frames {
            ksp_modal_bank_predict_port_velocities(bank, &vFree)
            let fRow = Array(forces[(n * P)..<((n + 1) * P)])
            var vCur = Array<Double>(repeating: 0.0, count: P)
            var aCur = Array<Double>(repeating: 0.0, count: Z)
            ksp_modal_bank_commit_port_forces_ex(bank, fRow, &vCur, &aCur)

            for p in 0..<P {
                var gf = 0.0
                for q in 0..<P { gf += G[p * P + q] * fRow[q] }
                maxSchurErr = max(maxSchurErr, abs(vCur[p] - (vFree[p] + gf)))
                vSample[n * P + p] = vCur[p]
            }
            for z in 0..<Z { aSample[n * Z + z] = aCur[z] }

            if n >= 76 {
                let eCur = ksp_modal_bank_energy_J(bank)
                #expect(eCur <= prevEnergyAfterForce + 1.0e-15)
                prevEnergyAfterForce = eCur
            }
        }
        #expect(maxSchurErr < 1.0e-14)

        var vBlock = Array<Double>(repeating: 0.0, count: frames * P)
        var aBlock = Array<Double>(repeating: 0.0, count: frames * Z)
        ksp_modal_bank_step_block(bankBlk, forces, &vBlock, &aBlock, Int32(frames))

        var maxBlkVelErr = 0.0
        var maxBlkAccErr = 0.0
        for i in 0..<(frames * P) { maxBlkVelErr = max(maxBlkVelErr, abs(vBlock[i] - vSample[i])) }
        for i in 0..<(frames * Z) { maxBlkAccErr = max(maxBlkAccErr, abs(aBlock[i] - aSample[i])) }
        #expect(maxBlkVelErr < 1.0e-14)
        #expect(maxBlkAccErr < 1.0e-11)
    }

    @Test("Unilateral Hunt-Crossley contact conserves energy on lossless elastic bounces & bounds energy with damping")
    func unilateralContactBounceEnergyBound() {
        let fs = 48_000.0
        let dt = 1.0 / fs
        guard let bank = ksp_modal_bank_create(fs, 1, 4, 0, 0) else {
            Issue.record("Failed to create lossless modal bank")
            return
        }
        defer { ksp_modal_bank_destroy(bank) }

        // Undamped 4-mode resonator
        let om: [Double] = [2.0 * .pi * 95.0, 2.0 * .pi * 240.0, 2.0 * .pi * 610.0, 2.0 * .pi * 1450.0]
        let sg: [Double] = [0.0, 0.0, 0.0, 0.0]
        let phi: [Double] = [1.0, 0.7, -0.5, 0.35]
        #expect(ksp_modal_bank_set_modes(bank, om, sg, phi))

        // Inject initial kinetic energy with a 1-sample upward impulse toward the unilateral stop
        ksp_modal_bank_commit_port_forces(bank, [6000.0])
        let initialEnergy = ksp_modal_bank_energy_J(bank)
        #expect(initialEnergy > 0.01)

        // 1) Purely elastic Hertzian power-law stop (p = 1.5, c_d = 0.0) placed at small gap 5e-5 m
        var cParams = KSPUnilateralContactParams(stiffness: 4.0e7, exponent: 1.5, damping: 0.0)
        var pen: Double = -5.0e-5
        let GPtr = ksp_modal_bank_mobility_matrix(bank)

        var bounceCount = 0
        var wasInContact = false
        var maxEnergyDrift = 0.0
        var vFree: Double = 0.0
        var fSol: Double = 0.0
        var vSol: Double = 0.0

        for _ in 0..<4000 {
            ksp_modal_bank_predict_port_velocities(bank, &vFree)
            let ok = ksp_junction_solve_unilateral_contact(1, dt, GPtr, &vFree, nil, &cParams, &pen, &fSol, &vSol)
            #expect(ok)
            // Unconditionally non-sticking (repulsive <= 0)
            #expect(fSol <= 0.0)
            #expect(abs(vSol - (vFree + GPtr[0] * fSol)) < 1.0e-13)

            let inContact = (fSol < 0.0)
            if inContact && !wasInContact { bounceCount += 1 }
            wasInContact = inContact

            ksp_modal_bank_commit_port_forces(bank, [fSol])
            let eTot = ksp_modal_bank_energy_J(bank) + ksp_junction_unilateral_potential_energy(1, &cParams, &pen)
            maxEnergyDrift = max(maxEnergyDrift, abs(eTot - initialEnergy) / initialEnergy)
        }
        #expect(bounceCount >= 3, "Expected multiple unilateral impacts/bounces, got \(bounceCount)")
        #expect(maxEnergyDrift < 1.0e-11, "Relative lossless bounce energy drift \(maxEnergyDrift) exceeded 1e-11")

        // 2) Viscoelastic Hunt-Crossley + coupled 2-port buzz-ring chattering: energy strictly non-increasing
        guard let buzzBank = ksp_modal_bank_create(fs, 2, 6, 2, 0) else {
            Issue.record("Failed to create 2-port buzz bank")
            return
        }
        defer { ksp_modal_bank_destroy(buzzBank) }

        let om2 = (0..<6).map { 2.0 * .pi * (120.0 * Double($0 + 1)) }
        let sg2 = (0..<6).map { 0.8 * Double($0 + 1) }
        let phi2: [Double] = [
            0.9, -0.6, 0.4, 0.3, -0.25, 0.2,
            0.5,  0.7, -0.45, 0.35, 0.2, -0.15
        ]
        #expect(ksp_modal_bank_set_modes(buzzBank, om2, sg2, phi2))
        #expect(ksp_modal_bank_set_foster_poles(buzzBank, [0.0, 2.0 * .pi * 9000.0], [3000.0, 900.0], [0.2, 0.1, 0.1, 0.2]))

        ksp_modal_bank_commit_port_forces(buzzBank, [80.0, -50.0])
        let buzzParams = [
            KSPUnilateralContactParams(stiffness: 1.5e7, exponent: 2.2, damping: 1.8),
            KSPUnilateralContactParams(stiffness: 2.5e7, exponent: 1.5, damping: 2.5)
        ]
        var pens: [Double] = [-1.0e-4, -1.5e-4]
        let G2 = ksp_modal_bank_mobility_matrix(buzzBank)
        var prevTot = ksp_modal_bank_energy_J(buzzBank) + ksp_junction_unilateral_potential_energy(2, buzzParams, pens)
        var vf2 = [0.0, 0.0], f2 = [0.0, 0.0], v2 = [0.0, 0.0]

        for _ in 0..<2500 {
            ksp_modal_bank_predict_port_velocities(buzzBank, &vf2)
            #expect(ksp_junction_solve_unilateral_contact(2, dt, G2, vf2, nil, buzzParams, &pens, &f2, &v2))
            #expect(f2[0] <= 0.0 && f2[1] <= 0.0)
            ksp_modal_bank_commit_port_forces(buzzBank, f2)
            let curTot = ksp_modal_bank_energy_J(buzzBank) + ksp_junction_unilateral_potential_energy(2, buzzParams, pens)
            #expect(curTot <= prevTot + 1.0e-13)
            prevTot = curTot
        }
    }

    @Test("Bristle / LuGre friction drives stable bowed-string Helmholtz stick-slip limit cycle")
    func bristleFrictionStickSlipLimitCycle() {
        let fs = 48_000.0
        let dt = 1.0 / fs
        let numModes = 16
        guard let stringBank = ksp_modal_bank_create(fs, 1, Int32(numModes), 0, 0) else {
            Issue.record("Failed to create bowed string modal bank")
            return
        }
        defer { ksp_modal_bank_destroy(stringBank) }

        // 220 Hz violin A-string modal parameters (linear mass mu = 0.0006 kg/m, L = 0.325 m -> M_s = 0.000195 kg)
        let f0 = 220.0
        let stringMass = 0.0006 * 0.325
        let bowRatio = 1.0 / 7.2
        var om = Array<Double>(repeating: 0.0, count: numModes)
        var sg = Array<Double>(repeating: 0.0, count: numModes)
        var phi = Array<Double>(repeating: 0.0, count: numModes)
        for m in 0..<numModes {
            let n = Double(m + 1)
            om[m] = 2.0 * .pi * f0 * n * sqrt(1.0 + 0.00012 * n * n)
            sg[m] = 1.2 + 0.015 * n * n
            phi[m] = sqrt(2.0 / stringMass) * sin(.pi * n * bowRatio)
        }
        #expect(ksp_modal_bank_set_modes(stringBank, om, sg, phi))

        let vBow = 0.22
        let fNormal = 0.75
        var bParams = KSPBristleFrictionParams(
            sigma_0: 1.0e5,
            sigma_1: 1.5,
            sigma_2: 0.05,
            mu_s: 0.85,
            mu_d: 0.30,
            stribeck_vel: 0.10,
            reg_vel: 1.0e-6
        )

        let GPtr = ksp_modal_bank_mobility_matrix(stringBank)
        let zMaxBound = (fNormal * bParams.mu_s / bParams.sigma_0) * 1.02
        var zBristle = 0.0
        var vFree = 0.0, fFric = 0.0, vPort = 0.0
        var vDrive = vBow
        var fn = fNormal

        let totalSamples = 24_000 // 0.5 s (~110 periods)
        let measureStart = 12_000
        var stickSamples = 0
        var slipBackSamples = 0
        var sumSqVel = 0.0
        var maxAbsZ = 0.0
        var maxSchurRes = 0.0

        for n in 0..<totalSamples {
            ksp_modal_bank_predict_port_velocities(stringBank, &vFree)
            let ok = ksp_junction_solve_bristle_friction(1, dt, GPtr, &vFree, &vDrive, &fn,
                                                         &bParams, &zBristle, &fFric, &vPort)
            #expect(ok)
            #expect(vPort.isFinite && fFric.isFinite && zBristle.isFinite)
            maxAbsZ = max(maxAbsZ, abs(zBristle))
            maxSchurRes = max(maxSchurRes, abs(vPort - (vFree + GPtr[0] * fFric)))

            ksp_modal_bank_commit_port_forces(stringBank, [fFric])

            if n >= measureStart {
                sumSqVel += vPort * vPort
                if abs(vPort - vBow) < 0.04 * vBow {
                    stickSamples += 1
                } else if vPort < -0.25 * vBow {
                    slipBackSamples += 1
                }
            }
        }

        let rmsVel = sqrt(sumSqVel / Double(totalSamples - measureStart))
        #expect(maxAbsZ <= zMaxBound)
        #expect(maxSchurRes < 1.0e-12)
        #expect(rmsVel > 0.08 && rmsVel < 5.0, "Unexpected bowed string RMS velocity \(rmsVel)")
        #expect(stickSamples > 2000, "Expected sustained sticking phase, got \(stickSamples) samples")
        #expect(slipBackSamples > 400, "Expected Helmholtz slip-back phase, got \(slipBackSamples) samples")
        #expect(ksp_modal_bank_energy_J(stringBank) < 10.0)
    }

    // MARK: - 3. 3D BEM Oriented Dipoles & SIMD Split Scattered Evaluation

    @Test("3D complex dipole field & incident normal derivatives match 4th-order finite differences & Helmholtz PDE")
    func dipoleIncidentDerivativesAndHelmholtzPDE() {
        let k = PSPDirectBEMComplex(re: 4.25, im: 0.65)
        let kC = Cplx(k)

        let positions: [SIMD3<Double>] = [
            SIMD3(0.12, -0.25, 0.08),
            SIMD3(-0.35, 0.18, -0.22)
        ]
        let moments: [PSPDirectBEMComplex3] = [
            PSPDirectBEMComplex3(
                x: PSPDirectBEMComplex(re: 1.25, im: -0.40),
                y: PSPDirectBEMComplex(re: -0.70, im: 0.95),
                z: PSPDirectBEMComplex(re: 0.55, im: 1.10)
            ),
            PSPDirectBEMComplex3(
                x: PSPDirectBEMComplex(re: -0.60, im: 0.30),
                y: PSPDirectBEMComplex(re: 1.15, im: 0.25),
                z: PSPDirectBEMComplex(re: -0.85, im: -0.50)
            )
        ]

        // Build test boundary element at non-trivial location and orientation
        let v0 = SIMD3<Double>(0.80, 0.40, 0.55)
        let v1 = SIMD3<Double>(0.95, 0.42, 0.50)
        let v2 = SIMD3<Double>(0.83, 0.58, 0.62)
        let centroid = (v0 + v1 + v2) / 3.0
        let cr = simd.cross(v1 - v0, v2 - v0)
        let normal = cr / simd.length(cr)
        let area = 0.5 * simd.length(cr)

        var elNeumann = PSPDirectBEMElement3D(
            v0: v0, v1: v1, v2: v2,
            centroid: centroid, normal: normal, area: area, diameter: 0.25,
            r_safe_far: 10.0, r_safe_mid: 0.5, r_hybrid_sq_f32: 0.25,
            bc_kind: UInt8(PSP_DIRECT_BEM_BC_NEUMANN.rawValue), _pad: (0, 0, 0),
            bc_value: PSPDirectBEMComplex(re: 0, im: 0),
            bc_alpha: PSPDirectBEMComplex(re: 0, im: 0)
        )
        var elRobin = elNeumann
        elRobin.bc_kind = UInt8(PSP_DIRECT_BEM_BC_ROBIN.rawValue)
        elRobin.bc_value = PSPDirectBEMComplex(re: 0.3, im: -0.2)
        elRobin.bc_alpha = PSPDirectBEMComplex(re: 0.7, im: 1.4)

        var params0 = PSPDirectBEMParams(
            wavenumber: k,
            beta: PSPDirectBEMComplex(re: 0.0, im: 0.0),
            near_ratio: 1.5, far_ratio: 3.5, quad_tol: 1e-6, quad_max_depth: 4,
            quad_mode: Int32(PSP_DIRECT_BEM_QUAD_ADAPTIVE.rawValue),
            mesh_scale: 1.0, mesh_center: .zero
        )
        var paramsBeta = params0
        paramsBeta.beta = PSPDirectBEMComplex(re: 0.0, im: 1.0) // beta = i

        let nd = positions.count
        var bDir0 = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: nd)
        var bDirBeta = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: nd)
        var bIndNeu = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: nd)
        var bIndRob = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: nd)

        psp_direct_bem_3d_incident_dipoles(&elNeumann, 1, &params0, positions, moments, nd, &bDir0, 1)
        psp_direct_bem_3d_incident_dipoles(&elNeumann, 1, &paramsBeta, positions, moments, nd, &bDirBeta, 1)
        psp_indirect_bem_3d_incident_dipoles(&elNeumann, 1, &params0, positions, moments, nd, &bIndNeu, 1)
        psp_indirect_bem_3d_incident_dipoles(&elRobin, 1, &params0, positions, moments, nd, &bIndRob, 1)

        // Evaluate 4th-order central finite difference along `normal` and 3D Laplacian around `centroid`
        let h = 1.0e-4
        let stencilPts: [SIMD3<Double>] = [
            centroid,
            centroid - 2.0 * h * normal,
            centroid - 1.0 * h * normal,
            centroid + 1.0 * h * normal,
            centroid + 2.0 * h * normal,
            centroid + SIMD3(h, 0, 0), centroid - SIMD3(h, 0, 0),
            centroid + SIMD3(0, h, 0), centroid - SIMD3(0, h, 0),
            centroid + SIMD3(0, 0, h), centroid - SIMD3(0, 0, h)
        ]
        var fieldVals = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: stencilPts.count * nd)
        psp_direct_bem_3d_dipole_field(k, positions, moments, nd, stencilPts, stencilPts.count, &fieldVals, stencilPts.count)

        for d in 0..<nd {
            let col = d * stencilPts.count
            let p0  = Cplx(fieldVals[col + 0])
            let pm2 = Cplx(fieldVals[col + 1])
            let pm1 = Cplx(fieldVals[col + 2])
            let pp1 = Cplx(fieldVals[col + 3])
            let pp2 = Cplx(fieldVals[col + 4])

            // 1) p_inc matches direct dipole field
            #expect((Cplx(bDir0[d]) - p0).norm < 1.0e-15)

            // 2) Analytical dp/dn matches 4th-order central FD: (pm2 - 8*pm1 + 8*pp1 - pp2) / (12*h)
            let dpdnFD = ((pm2 - 8.0 * pm1) + (8.0 * pp1 - pp2)) / (12.0 * h)
            // From Direct BEM with beta = i: B = p_inc + i * dpdn => dpdn = -i * (B - p_inc)
            let dpdnDirect = Cplx(0.0, -1.0) * (Cplx(bDirBeta[d]) - Cplx(bDir0[d]))
            // From Indirect BEM Neumann with bc_value = 0: B = -dpdn
            let dpdnIndirect = -Cplx(bIndNeu[d])

            #expect((dpdnDirect - dpdnFD).norm < 1.0e-11)
            #expect((dpdnDirect - dpdnIndirect).norm < 1.0e-15)

            // 3) Indirect Robin entry: bc_val - (dpdn - alpha * p_inc)
            let bcVal = Cplx(elRobin.bc_value)
            let alpha = Cplx(elRobin.bc_alpha)
            let expectedRobin = bcVal - (dpdnDirect - alpha * p0)
            #expect((Cplx(bIndRob[d]) - expectedRobin).norm < 1.0e-15)

            // 4) Helmholtz PDE (Laplacian + k^2) p == 0
            let sumX = Cplx(fieldVals[col + 5]) + Cplx(fieldVals[col + 6])
            let sumY = Cplx(fieldVals[col + 7]) + Cplx(fieldVals[col + 8])
            let sumZ = Cplx(fieldVals[col + 9]) + Cplx(fieldVals[col + 10])
            let lap = ((sumX + sumY + sumZ) - 6.0 * p0) / (h * h)
            let k2p0 = (kC * kC) * p0
            let pdeRes = (lap + k2p0).norm / max(1.0, k2p0.norm)
            #expect(pdeRes < 1.0e-6)
        }
    }

    @Test("SIMD split 7-point Dunavant scattered evaluator matches scalar reference (< 1e-13) & sums to total K*mu")
    func simdSplitEvaluateMatchesReference() {
        // Build a 36-triangle curved/tilted open screen (6 x 3 quads = 36 triangles)
        let nx = 6, ny = 3
        var elements: [PSPDirectBEMElement3D] = []
        for iy in 0..<ny {
            for ix in 0..<nx {
                let x0 = 0.22 * Double(ix), x1 = 0.22 * Double(ix + 1)
                let y0 = 0.25 * Double(iy), y1 = 0.25 * Double(iy + 1)
                let p00 = SIMD3(x0, y0, 0.35 * x0 + 0.05 * y0)
                let p10 = SIMD3(x1, y0, 0.35 * x1 + 0.05 * y0)
                let p01 = SIMD3(x0, y1, 0.35 * x0 + 0.05 * y1)
                let p11 = SIMD3(x1, y1, 0.35 * x1 + 0.05 * y1)
                for (a, b, c) in [(p00, p10, p11), (p00, p11, p01)] {
                    let cr = simd.cross(b - a, c - a)
                    let len = simd.length(cr)
                    let centroid = (a + b + c) / 3.0
                    let diam = 2.0 * max(simd.distance(a, centroid), max(simd.distance(b, centroid), simd.distance(c, centroid)))
                    elements.append(PSPDirectBEMElement3D(
                        v0: a, v1: b, v2: c,
                        centroid: centroid, normal: cr / len, area: 0.5 * len, diameter: diam,
                        r_safe_far: .infinity, r_safe_mid: 0.0, r_hybrid_sq_f32: 0.0,
                        bc_kind: UInt8(PSP_DIRECT_BEM_BC_NEUMANN.rawValue), _pad: (0, 0, 0),
                        bc_value: .init(re: 0, im: 0), bc_alpha: .init(re: 0, im: 0)
                    ))
                }
            }
        }

        let count = elements.count
        let nrhs = 3
        let nr = 5
        let k = PSPDirectBEMComplex(re: 21.4, im: 1.35)

        var receivers: [SIMD3<Double>] = []
        for r in 0..<nr {
            receivers.append(SIMD3(0.3 + 0.45 * Double(r), -0.4 + 0.3 * Double(r), -0.25 + 0.35 * Double(r)))
        }

        var density = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: count * nrhs)
        for z in 0..<nrhs {
            for j in 0..<count {
                density[z * count + j] = PSPDirectBEMComplex(
                    re: cos(Double(j * 3 + z + 1) * 0.41),
                    im: sin(Double(j * 5 + z * 2 + 1) * 0.29)
                )
            }
        }

        var wInner = Array<Double>(repeating: 0.0, count: nrhs * nr * count)
        for z in 0..<nrhs {
            for r in 0..<nr {
                for j in 0..<count {
                    let raw = 0.5 + 0.5 * sin(Double((z + 1) * (r + 2) * (j + 1)) * 0.17)
                    wInner[(z * nr + r) * count + j] = (j % 5 == 0) ? 0.0 : ((j % 7 == 0) ? 1.0 : raw)
                }
            }
        }

        var dirOut = Array<PSPDirectBEMComplex>(repeating: .init(re: -1, im: -1), count: nr * nrhs)
        var reflOut = Array<PSPDirectBEMComplex>(repeating: .init(re: -1, im: -1), count: nr * nrhs)
        psp_indirect_bem_3d_evaluate_split_3d(elements, count, k, density, nrhs, receivers, nr, wInner, &dirOut, &reflOut)

        // Exact scalar 7-point Dunavant reference (identical to BEM+OpenScreenCQ.swift)
        let duU: [Double] = [
            1.0 / 3.0,
            0.05971587178976982046, 0.47014206410511508977, 0.47014206410511508977,
            0.79742698535308732240, 0.10128650732345633880, 0.10128650732345633880
        ]
        let duV: [Double] = [
            1.0 / 3.0,
            0.47014206410511508977, 0.05971587178976982046, 0.47014206410511508977,
            0.10128650732345633880, 0.79742698535308732240, 0.10128650732345633880
        ]
        let duW: [Double] = [
            0.22500000000000000000,
            0.13239415278850618074, 0.13239415278850618074, 0.13239415278850618074,
            0.12593918054482715260, 0.12593918054482715260, 0.12593918054482715260
        ]

        var maxDirErr = 0.0
        var maxReflErr = 0.0
        for r in 0..<nr {
            let xm = receivers[r]
            var refDir = Array<Cplx>(repeating: .zero, count: nrhs)
            var refRefl = Array<Cplx>(repeating: .zero, count: nrhs)

            for j in 0..<count {
                let el = elements[j]
                let e1 = el.v1 - el.v0
                let e2 = el.v2 - el.v0
                var Kmj = Cplx.zero
                for g in 0..<7 {
                    let y = el.v0 + e1 * duU[g] + e2 * duV[g]
                    let d = xm - y
                    let r2 = simd.length_squared(d)
                    let dist = r2.squareRoot()
                    let zRe = k.re * dist
                    let zIm = k.im * dist
                    let amp = (el.area * duW[g]) * exp(-zIm) / (4.0 * .pi * dist)
                    let G = Cplx(cos(zRe) * amp, sin(zRe) * amp)
                    let omz = Cplx(1.0 + zIm, -zRe)
                    Kmj = Kmj + (simd.dot(d, el.normal) / r2) * (G * omz)
                }
                for z in 0..<nrhs {
                    let wi = wInner[(z * nr + r) * count + j]
                    let mu = Cplx(density[z * count + j])
                    let c = Kmj * mu
                    refDir[z] = refDir[z] + (1.0 - wi) * c
                    refRefl[z] = refRefl[z] + wi * c
                }
            }

            for z in 0..<nrhs {
                let gotD = Cplx(dirOut[z * nr + r])
                let gotR = Cplx(reflOut[z * nr + r])
                maxDirErr = max(maxDirErr, (gotD - refDir[z]).norm)
                maxReflErr = max(maxReflErr, (gotR - refRefl[z]).norm)
            }
        }
        #expect(maxDirErr < 1.0e-13)
        #expect(maxReflErr < 1.0e-13)

        // Also check sum `p_scat_dir + p_scat_refl` equals `psp_indirect_bem_3d_evaluate_field` (double-layer c_K = 1)
        var params = PSPDirectBEMParams(
            wavenumber: k, beta: .init(re: 0, im: 0),
            near_ratio: 0.0, far_ratio: 1.0e9, quad_tol: 1e-6, quad_max_depth: 0,
            quad_mode: Int32(PSP_DIRECT_BEM_QUAD_FIXED.rawValue),
            mesh_scale: 1.0, mesh_center: .zero
        )
        var ansatz = PSPIndirectBEMAnsatz(c_V: .init(re: 0, im: 0), c_K: .init(re: 1, im: 0))
        var totalField = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: nr * nrhs)
        psp_indirect_bem_3d_evaluate_field(elements, count, &params, &ansatz,
                                           density, count, nrhs, receivers, nr, false, &totalField, nr)
        var maxSumErr = 0.0
        for i in 0..<(nr * nrhs) {
            let sumSplit = Cplx(dirOut[i]) + Cplx(reflOut[i])
            let tot = Cplx(totalField[i])
            maxSumErr = max(maxSumErr, (sumSplit - tot).norm)
        }
        #expect(maxSumErr < 1.0e-13)
    }

    @Test("3D dipole Green's exterior representation identity & concurrent MIMO lock-free staging stress")
    func dipoleGreensIdentityAndConcurrentMIMOStaging() async {
        // 1) Subdivide octahedron twice onto radius R = 0.5 m sphere (128 triangles, normal inward = outward from exterior Ω)
        let R = 0.5
        let octV: [SIMD3<Double>] = [
            SIMD3(1, 0, 0), SIMD3(-1, 0, 0),
            SIMD3(0, 1, 0), SIMD3(0, -1, 0),
            SIMD3(0, 0, 1), SIMD3(0, 0, -1)
        ]
        var faces: [(SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)] = [
            (octV[0], octV[2], octV[4]), (octV[2], octV[1], octV[4]),
            (octV[1], octV[3], octV[4]), (octV[3], octV[0], octV[4]),
            (octV[2], octV[0], octV[5]), (octV[1], octV[2], octV[5]),
            (octV[3], octV[1], octV[5]), (octV[0], octV[3], octV[5])
        ]
        for _ in 0..<3 {
            var next: [(SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)] = []
            for (a, b, c) in faces {
                let ab = simd.normalize(0.5 * (a + b))
                let bc = simd.normalize(0.5 * (b + c))
                let ca = simd.normalize(0.5 * (c + a))
                next.append((a, ab, ca))
                next.append((ab, b, bc))
                next.append((ca, bc, c))
                next.append((ab, bc, ca))
            }
            faces = next
        }

        var sphereEls: [PSPDirectBEMElement3D] = []
        for (ua, ub, uc) in faces {
            // Reverse winding so normal points inward (-r_hat), i.e., outward from exterior domain Ω
            let a = R * ua, b = R * uc, c = R * ub
            let cr = simd.cross(b - a, c - a)
            let len = simd.length(cr)
            let centroid = (a + b + c) / 3.0
            let diam = 2.0 * max(simd.distance(a, centroid), max(simd.distance(b, centroid), simd.distance(c, centroid)))
            sphereEls.append(PSPDirectBEMElement3D(
                v0: a, v1: b, v2: c,
                centroid: centroid, normal: cr / len, area: 0.5 * len, diameter: diam,
                r_safe_far: 0, r_safe_mid: 0, r_hybrid_sq_f32: 0,
                bc_kind: UInt8(PSP_DIRECT_BEM_BC_NEUMANN.rawValue), _pad: (0, 0, 0),
                bc_value: .init(re: 0, im: 0), bc_alpha: .init(re: 0, im: 0)
            ))
        }

        let nSphere = sphereEls.count
        let k = PSPDirectBEMComplex(re: 2.1, im: 0.25)
        var params = PSPDirectBEMParams(
            wavenumber: k, beta: .init(re: 0, im: 0),
            near_ratio: 1.5, far_ratio: 3.5, quad_tol: 1e-6, quad_max_depth: 4,
            quad_mode: Int32(PSP_DIRECT_BEM_QUAD_ADAPTIVE.rawValue),
            mesh_scale: 1.0, mesh_center: .zero
        )
        _ = psp_direct_bem_3d_prepare(&sphereEls, nSphere, &params)

        let dipPos = [SIMD3<Double>(0.08, -0.06, 0.05)]
        let dipMom = [PSPDirectBEMComplex3(
            x: .init(re: 0.9, im: -0.3),
            y: .init(re: -0.4, im: 0.7),
            z: .init(re: 1.1, im: 0.2)
        )]
        var pBdy = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: nSphere)
        var negQBdy = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: nSphere)
        psp_direct_bem_3d_incident_dipoles(sphereEls, nSphere, &params, dipPos, dipMom, 1, &pBdy, nSphere)
        psp_indirect_bem_3d_incident_dipoles(sphereEls, nSphere, &params, dipPos, dipMom, 1, &negQBdy, nSphere)
        let qBdy = negQBdy.map { PSPDirectBEMComplex(re: -$0.re, im: -$0.im) }

        let extReceivers = [SIMD3<Double>(1.8, 0.4, -0.5), SIMD3<Double>(-1.5, 1.1, 0.9)]
        var pGreen = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: extReceivers.count)
        var pExact = Array<PSPDirectBEMComplex>(repeating: .init(re: 0, im: 0), count: extReceivers.count)
        psp_direct_bem_3d_evaluate_field(sphereEls, nSphere, &params,
                                         pBdy, nSphere, qBdy, nSphere, 1,
                                         extReceivers, extReceivers.count, false, &pGreen, extReceivers.count)
        psp_direct_bem_3d_dipole_field(k, dipPos, dipMom, 1, extReceivers, extReceivers.count, &pExact, extReceivers.count)
        for r in 0..<extReceivers.count {
            let relErr = (Cplx(pGreen[r]) - Cplx(pExact[r])).norm / Cplx(pExact[r]).norm
            #expect(relErr < 1.2e-2, "512-tri Green representation relative error \(relErr) too large")
        }

        // 2) Concurrent background staging + RT audio processing stress test
        guard let conv = ksp_mimo_convolver_create(2, 2, 512, 64) else {
            Issue.record("Failed to create KSPMIMOConvolver for concurrent test")
            return
        }
        defer { ksp_mimo_convolver_destroy(conv) }

        nonisolated(unsafe) let rawConv = conv
        await withTaskGroup(of: Bool.self) { group in
            group.addTask {
                for step in 0..<24 {
                    let len = (step % 2 == 0) ? 256 : 512
                    var ir = Array<Double>(repeating: 0.0, count: 4 * len)
                    let gain = 0.5 + 0.2 * sin(Double(step))
                    for c in 0..<4 {
                        ir[c * len + (c % 3)] = gain * 0.25
                        ir[c * len + 70] = gain * 0.1
                    }
                    if !ir.withUnsafeBufferPointer({ ksp_mimo_convolver_stage(rawConv, $0.baseAddress!, Int32(len)) }) {
                        return false
                    }
                }
                return true
            }
            group.addTask {
                var inBuf = Array<Double>(repeating: 0.0, count: 37 * 2)
                var outBuf = Array<Double>(repeating: 0.0, count: 2 * 37)
                for blk in 0..<80 {
                    for f in 0..<37 {
                        let s = sin(0.05 * Double(blk * 37 + f))
                        inBuf[f * 2 + 0] = s
                        inBuf[f * 2 + 1] = 0.5 * s
                    }
                    inBuf.withUnsafeBufferPointer { ib in
                        outBuf.withUnsafeMutableBufferPointer { ob in
                            ksp_mimo_convolver_process(rawConv, ib.baseAddress!, 2, ob.baseAddress!, 2, 37, 37, false)
                        }
                    }
                    for v in outBuf where !v.isFinite || abs(v) > 4.0 {
                        return false
                    }
                }
                return true
            }
            for await ok in group {
                #expect(ok)
            }
        }
    }
}

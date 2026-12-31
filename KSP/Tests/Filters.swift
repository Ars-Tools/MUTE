//
//  Filters.swift
//  MUTE
//
//  Created by Kota on 7/24/R7.
//
import Testing
import KSP
import simd

@Suite
struct FiltersTestCase {
    private let input = [
        0.25, -0.50, 0.75, 1.00, -0.20, 0.40, -0.90, 0.10,
        0.60, -0.30, 0.80, -0.70, 0.05, 0.35, -0.45, 0.95,
    ]

    private let staticB = [0.27, -0.11, 0.04]
    private let staticA = [1.20, -0.42, 0.15]

    private func activeCoefficients(count: Int) -> (b: [[Double]], a: [[Double]]) {
        let time = (0..<count).map(Double.init)
        return (
            b: [
                time.map { 0.22 + 0.0020 * $0 },
                time.map { -0.08 + 0.0010 * $0 },
                time.map { 0.03 - 0.0005 * $0 },
            ],
            a: [
                time.map { 1.10 + 0.0010 * $0 },
                time.map { -0.35 + 0.0020 * $0 },
                time.map { 0.09 - 0.0007 * $0 },
            ]
        )
    }

    /// Coefficients are coefficient-major. A row may contain one static value.
    private func reference(
        _ x: [Double],
        b: [[Double]],
        a: [[Double]]
    ) -> [Double] {
        func coefficient(_ row: [Double], _ time: Int) -> Double {
            row.count == 1 ? row[0] : row[time]
        }

        var y = Array(repeating: 0.0, count: x.count)
        for t in x.indices {
            var value = 0.0
            for j in b.indices where j <= t {
                value += coefficient(b[j], t) * x[t - j]
            }
            for j in a.indices.dropFirst() where j <= t {
                value -= coefficient(a[j], t) * y[t - j]
            }
            y[t] = value / coefficient(a[0], t)
        }
        return y
    }

    private func cascade(
        _ x: [Double],
        sections: [(b: [Double], a: [Double])]
    ) -> [Double] {
        sections.reduce(x) { signal, section in
            reference(signal,
                      b: section.b.map { [$0] },
                      a: section.a.map { [$0] })
        }
    }

    private func expectClose(
        _ actual: [Double],
        _ expected: [Double],
        tolerance: Double = 2e-12
    ) {
        #expect(actual.count == expected.count)
        for (lhs, rhs) in zip(actual, expected) {
            #expect(abs(lhs - rhs) <= tolerance * (1 + abs(rhs)))
        }
    }

    @Test
    func transversalTDFIIStaticMatchesDifferenceEquation() {
        let expected = reference(input,
                                 b: staticB.map { [$0] },
                                 a: staticA.map { [$0] })
        var output = Array(repeating: 0.0, count: input.count)
        var state = Array(repeating: 0.0, count: max(staticB.count, staticA.count))

        transversal_filter_static(staticB, staticB.count,
                                  staticA, staticA.count,
                                  input, &output, &state, input.count)

        expectClose(output, expected)
    }

    @Test
    func transversalSingleChannelStaticPreservesStateAndResets() {
        let object = transversal_filter_create(staticB.count, staticA.count)
        defer { transversal_filter_destroy(object) }

        let split = 7
        let firstInput = Array(input[..<split])
        let secondInput = Array(input[split...])
        var firstOutput = Array(repeating: 0.0, count: firstInput.count)
        var secondOutput = Array(repeating: 0.0, count: secondInput.count)

        transversal_filter_static(object, staticB, staticA,
                                  firstInput, &firstOutput, firstInput.count)
        transversal_filter_static(object, staticB, staticA,
                                  secondInput, &secondOutput, secondInput.count)

        let expected = reference(input,
                                 b: staticB.map { [$0] },
                                 a: staticA.map { [$0] })
        expectClose(firstOutput + secondOutput, expected)

        transversal_filter_reset(object)
        var resetOutput = Array(repeating: 0.0, count: input.count)
        transversal_filter_static(object, staticB, staticA,
                                  input, &resetOutput, input.count)
        expectClose(resetOutput, expected)
    }

    @Test
    func transversalSingleChannelActiveUsesCurrentCoefficientRows() {
        let coefficients = activeCoefficients(count: input.count)
        let object = transversal_filter_create(coefficients.b.count,
                                                coefficients.a.count)
        defer { transversal_filter_destroy(object) }
        var output = Array(repeating: 0.0, count: input.count)
        let b = coefficients.b.flatMap(\.self)
        let a = coefficients.a.flatMap(\.self)

        transversal_filter_active(object,
                                  b, input.count,
                                  a, input.count,
                                  input, &output, input.count)

        expectClose(output, reference(input, b: coefficients.b, a: coefficients.a))
    }

    @Test
    func transversalFilterbankStaticAndActiveKeepChannelsIndependent() {
        let channels = [
            input,
            input.enumerated().map { index, value in
                (index.isMultiple(of: 2) ? -0.75 : 0.50) * value + 0.03
            },
            input.enumerated().map { index, value in value + Double(index) * 0.01 },
        ]
        let channelCount = channels.count
        let length = input.count
        let x = channels.flatMap(\.self)
        let object = transversal_filter_create(staticB.count, staticA.count, channelCount)
        defer { transversal_filter_destroy(object) }

        var staticOutput = Array(repeating: 0.0, count: x.count)
        transversal_filter_static(object,
                                  staticB, staticA,
                                  x, length,
                                  &staticOutput, length,
                                  length)

        let staticExpected = channels.flatMap {
            reference($0,
                      b: staticB.map { [$0] },
                      a: staticA.map { [$0] })
        }
        expectClose(staticOutput, staticExpected)

        transversal_filter_reset(object)
        let coefficients = activeCoefficients(count: length)
        let b = coefficients.b.flatMap(\.self)
        let a = coefficients.a.flatMap(\.self)
        var activeOutput = Array(repeating: 0.0, count: x.count)
        transversal_filter_active(object,
                                  b, length,
                                  a, length,
                                  x, length,
                                  &activeOutput, length,
                                  length)

        let activeExpected = channels.flatMap {
            reference($0, b: coefficients.b, a: coefficients.a)
        }
        expectClose(activeOutput, activeExpected)
    }

    @Test
    func biquadUtilities() {
        let w = SIMD3<Double>(0.50, -0.25, 0.75)
        let power = biquad_power_coefficients(w)
        let delay = biquad_delay_coefficients(w)

        expectClose([power.x, power.y, power.z], [0.125, -0.625, 1.5])
        expectClose([delay.x, delay.y, delay.z], [0.8125, -0.6875, 0.75])
    }

    @Test
    func biquadStaticTDFIIAndDFIMatchDifferenceEquation() {
        let b = SIMD3<Double>(staticB)
        let a = SIMD3<Double>(staticA)
        let expected = reference(input,
                                 b: staticB.map { [$0] },
                                 a: staticA.map { [$0] })
        var tdfOutput = Array(repeating: 0.0, count: input.count)
        var dfOutput = Array(repeating: 0.0, count: input.count)
        var tdfState = SIMD2<Double>.zero
        var dfState = SIMD4<Double>.zero

        biquad_filter_convolve_static(b, a, input, &tdfOutput, &tdfState, input.count)
        biquad_filter_convolve_static(b, a, input, &dfOutput, &dfState, input.count)

        expectClose(tdfOutput, expected)
        expectClose(dfOutput, expected)
    }

    @Test
    func biquadStaticSOSMatchesCascadedDifferenceEquations() {
        let sections: [(b: [Double], a: [Double])] = [
            ([0.30, -0.12, 0.05], [1.10, -0.40, 0.13]),
            ([0.80,  0.07, 0.02], [0.95, -0.22, 0.06]),
        ]
        let b = sections.map { SIMD3<Double>($0.b) }
        let a = sections.map { SIMD3<Double>($0.a) }
        var state = Array(repeating: SIMD4<Double>.zero, count: sections.count)
        var output = Array(repeating: 0.0, count: input.count)

        biquad_filter_convolve_static(b, a, input, &output,
                                      &state, sections.count, input.count)

        expectClose(output, cascade(input, sections: sections))
    }

    @Test
    func biquadStaticRealRootPairsMatchExpandedSections() {
        let zeros = [
            SIMD2<Double>(0.20, -0.10),
            SIMD2<Double>(-0.40, 0.30),
        ]
        let poles = [
            SIMD2<Double>(0.55, 0.25),
            SIMD2<Double>(0.40, -0.20),
        ]
        let sections = zip(zeros, poles).map { zero, pole in
            (
                b: [1.0, -(zero.x + zero.y), zero.x * zero.y],
                a: [1.0, -(pole.x + pole.y), pole.x * pole.y]
            )
        }
        var state = Array(repeating: SIMD2<Double>.zero, count: sections.count)
        var output = Array(repeating: 0.0, count: input.count)

        biquad_filter_convolve_static(zeros, poles, input, &output,
                                      &state, sections.count, input.count)

        expectClose(output, cascade(input, sections: sections))
    }

    @Test
    func biquadActivePackedAndSplitFormsUseCurrentCoefficients() {
        let coefficients = activeCoefficients(count: input.count)
        let expected = reference(input, b: coefficients.b, a: coefficients.a)
        let b = coefficients.b.flatMap(\.self)
        let a = coefficients.a.flatMap(\.self)
        var packedOutput = Array(repeating: 0.0, count: input.count)
        var splitOutput = Array(repeating: 0.0, count: input.count)
        var packedState = SIMD4<Double>.zero
        var splitState = SIMD4<Double>.zero

        biquad_filter_convolve_active(b, input.count,
                                      a, input.count,
                                      input, &packedOutput,
                                      &packedState, input.count)
        biquad_filter_convolve_active(coefficients.b[0], coefficients.b[1], coefficients.b[2],
                                      coefficients.a[0], coefficients.a[1], coefficients.a[2],
                                      input, &splitOutput,
                                      &splitState, input.count)

        expectClose(packedOutput, expected)
        expectClose(splitOutput, expected)
    }

    @Test
    func biquadObjectKeepsChannelStateIndependentAndResets() {
        let channels = [
            input,
            input.enumerated().map { index, value in
                (index.isMultiple(of: 2) ? -0.60 : 0.85) * value
            },
        ]
        let length = input.count
        let coefficients = activeCoefficients(count: length)
        let b = coefficients.b.flatMap(\.self)
        let a = coefficients.a.flatMap(\.self)
        let x = channels.flatMap(\.self)
        let object = biquad_filter_create(channels.count)
        defer { biquad_filter_destroy(object) }
        var output = Array(repeating: 0.0, count: x.count)

        biquad_filter_active(object,
                             b, length,
                             a, length,
                             x, length,
                             &output, length,
                             length)

        let expected = channels.flatMap {
            reference($0, b: coefficients.b, a: coefficients.a)
        }
        expectClose(output, expected)

        biquad_filter_reset(object)
        var resetOutput = Array(repeating: 0.0, count: x.count)
        biquad_filter_active(object,
                             b, length,
                             a, length,
                             x, length,
                             &resetOutput, length,
                             length)
        expectClose(resetOutput, expected)
    }

    @Test
    func biquadFilterbankSharedSOSKeepsChannelsIndependent() {
        let sections: [(b: [Double], a: [Double])] = [
            ([0.30, -0.12, 0.05], [1.10, -0.40, 0.13]),
            ([0.80,  0.07, 0.02], [0.95, -0.22, 0.06]),
        ]
        let channels = [
            input,
            input.enumerated().map { index, value in
                value * (index.isMultiple(of: 2) ? 0.70 : -0.45) + 0.02
            },
        ]
        let length = input.count
        let sectionStride = length
        func rows(_ index: Int, numerator: Bool) -> [Double] {
            sections.flatMap { section in
                Array(repeating: numerator ? section.b[index] : section.a[index],
                      count: length)
            }
        }
        let channelStride = sections.count * sectionStride
        let strides = SIMD2<Int>(channelStride, sectionStride)
        func channelRows(_ index: Int, numerator: Bool) -> [Double] {
            Array(repeating: rows(index, numerator: numerator), count: channels.count)
                .flatMap(\.self)
        }
        let b0 = channelRows(0, numerator: true)
        let b1 = channelRows(1, numerator: true)
        let b2 = channelRows(2, numerator: true)
        let a0 = channelRows(0, numerator: false)
        let a1 = channelRows(1, numerator: false)
        let a2 = channelRows(2, numerator: false)
        let x = channels.flatMap(\.self)
        let object = biquad_filter_create(sections.count, channels.count)
        defer { biquad_filter_destroy(object) }
        var output = Array(repeating: 0.0, count: x.count)

        biquad_filter_active(object,
                             b0, strides,
                             b1, strides,
                             b2, strides,
                             a0, strides,
                             a1, strides,
                             a2, strides,
                             x, length,
                             &output, length,
                             length)

        let expected = channels.flatMap { cascade($0, sections: sections) }
        expectClose(output, expected)

        biquad_filter_reset(object)
        var resetOutput = Array(repeating: 0.0, count: x.count)
        biquad_filter_active(object,
                             b0, strides,
                             b1, strides,
                             b2, strides,
                             a0, strides,
                             a1, strides,
                             a2, strides,
                             x, length,
                             &resetOutput, length,
                             length)
        expectClose(resetOutput, expected)
    }

    @Test
    func biquadFilterbankPackedSOSUsesSectionParameterTimeLayout() {
        let sections: [(b: [Double], a: [Double])] = [
            ([0.30, -0.12, 0.05], [1.10, -0.40, 0.13]),
            ([0.80,  0.07, 0.02], [0.95, -0.22, 0.06]),
        ]
        let length = input.count
        let b = sections.flatMap { section in
            section.b.flatMap { Array(repeating: $0, count: length) }
        }
        let a = sections.flatMap { section in
            section.a.flatMap { Array(repeating: $0, count: length) }
        }
        let object = biquad_filter_create(sections.count, 1)
        defer { biquad_filter_destroy(object) }
        var output = Array(repeating: 0.0, count: length)

        biquad_filter_active(object,
                             b, length,
                             a, length,
                             input, length,
                             &output, length,
                             length)

        expectClose(output, cascade(input, sections: sections))
    }

    @Test(arguments: [1, 2, 3, 4, 5, 6, 9, 10, 13])
    func biquadPipelineMatchesInlineCascade(order: Int) {
        let channels = 3
        let stride = 43
        let row = order * stride
        let sectionStrides = SIMD2<Int>(row, stride)
        let b = (0..<3).map { k in
            (0..<(channels * row)).map { i in
                [0.78, -0.09, 0.04][k] + Double((i + k) % 23) * 0.001
            }
        }
        let a = (0..<3).map { k in
            (0..<(channels * row)).map { i in
                [1.10, -0.31, 0.12][k] + Double((i + k) % 17) * 0.002
            }
        }
        func pack(_ rows: [[Double]]) -> [Double] {
            (0..<(channels * order)).flatMap { section in
                let base = section * stride
                return rows.flatMap { $0[base..<(base + stride)] }
            }
        }
        let packedB = pack(b)
        let packedA = pack(a)
        enum Layout: CaseIterable { case shared, perChannel, packed }
        for layout in Layout.allCases {
            let object = biquad_filter_create(order, channels)
            defer { biquad_filter_destroy(object) }
            var states = Array(repeating: Array(repeating: SIMD4<Double>.zero, count: order), count: channels)
            for length in [1, 4, 5, 37, 0, 2, 17] {
                var signal = (0..<(channels * stride)).map { input[($0 + length) % input.count] }
                var expected = signal
                for c in 0..<channels {
                    let start = c * stride
                    let samples = Array(signal[start..<(start + stride)])
                    var output = samples
                    let offset = layout == .shared ? 0 : c * row
                    if layout == .packed {
                        biquad_filter_convolve_active(Array(packedB.dropFirst(3 * offset)), stride,
                                                      Array(packedA.dropFirst(3 * offset)), stride,
                                                      samples, &output, &states[c], order, length)
                    } else {
                        let bc = b.map { Array($0.dropFirst(offset)) }
                        let ac = a.map { Array($0.dropFirst(offset)) }
                        biquad_filter_convolve_active(bc[0], stride, bc[1], stride, bc[2], stride,
                                                      ac[0], stride, ac[1], stride, ac[2], stride,
                                                      samples, &output, &states[c], order, length)
                    }
                    expected.replaceSubrange(start..<(start + stride), with: output)
                }
                signal.withUnsafeMutableBufferPointer { buffer in
                    let data = buffer.baseAddress!
                    switch layout {
                    case .shared:
                        biquad_filter_active(object, b[0], stride, b[1], stride, b[2], stride,
                                             a[0], stride, a[1], stride, a[2], stride,
                                             data, stride, data, stride, length)
                    case .perChannel:
                        biquad_filter_active(object, b[0], sectionStrides, b[1], sectionStrides, b[2], sectionStrides,
                                             a[0], sectionStrides, a[1], sectionStrides, a[2], sectionStrides,
                                             data, stride, data, stride, length)
                    case .packed:
                        biquad_filter_active(object, packedB, stride, packedA, stride,
                                             data, stride, data, stride, length)
                    }
                }
                #expect(signal.map(\.bitPattern) == expected.map(\.bitPattern))
            }
        }
    }

    @Test("ksp_effects C11 block kernels: soft-knee dynamics, Hermite mod-delay, division-last phaser, & Schroeder reverb")
    func kspEffectsBlockKernelsFloatAndDouble() {
        let N = 64

        // 1. Dynamics detector + soft-knee gain computer (attenuates loud step, unity on quiet signal)
        let loud = [Double](repeating: 1.0, count: N) // 0 dBFS above -12 dB threshold
        var gain64 = [Double](repeating: 0.0, count: N)
        var env64: Double = 0.0
        ksp_dynamics_envelope_gain(loud, &gain64, &env64, N, 0.25, 0.99, -12.0, 4.0, 3.0, 1.0, false)
        #expect(gain64.allSatisfy { $0 > 0.0 && $0 <= 1.0 })
        #expect(gain64[N - 1] < 0.40) // Compressed toward -9 dB (~0.355)

        let loud32 = [Float](repeating: 1.0, count: N)
        var gain32 = [Float](repeating: 0.0, count: N)
        var env32: Float = 0.0
        ksp_dynamics_envelope_gain(loud32, &gain32, &env32, N, 0.25, 0.99, -12.0, 4.0, 3.0, 1.0, false)
        #expect(abs(Double(gain32[N - 1]) - gain64[N - 1]) < 1e-5)

        // 2. 4-point Hermite modulated delay line: integer delay reproduces exact delayed impulse
        var imp = [Double](repeating: 0.0, count: N)
        imp[0] = 1.0
        let dlyConst: Double = 7.0
        var modOut = [Double](repeating: 0.0, count: N)
        var ring = [Double](repeating: 0.0, count: 32)
        var widx: Int = 0
        withUnsafePointer(to: dlyConst) { dPtr in
            ksp_mod_delay_hermite(imp, dPtr, 0, &modOut, &ring, ring.count, &widx, N, 0.5, 0.0, 1.0, false)
        }
        #expect(abs(modOut[7] - 1.0) < 1e-12)
        #expect(abs(modOut[14] - 0.5) < 1e-12)

        // 3. N-stage allpass phaser with 1-sample outer feedback & strict `/ a0` division-last (a0 = 2.5 != 1)
        let a0Val: Double = 2.5
        let a1Val: Double = -1.25 // pole at z = 0.5
        var phaserOut = [Double](repeating: 0.0, count: N)
        var phStates = [SIMD2<Double>](repeating: .zero, count: 2)
        var fbState: Double = 0.0
        withUnsafePointer(to: a0Val) { a0P in
            withUnsafePointer(to: a1Val) { a1P in
                ksp_phaser_allpass_1fb(imp, a0P, a1P, 0, &phaserOut, &phStates, &fbState, 2, N, 0.4, 0.0, 1.0)
            }
        }
        // Manual division-last reference for 2 stages + 1-sample outer feedback:
        var refSt = [SIMD2<Double>](repeating: .zero, count: 2)
        var refFb = 0.0
        for t in 0..<N {
            var u = imp[t] + 0.4 * refFb
            for s in 0..<2 {
                let y = (a1Val * u + a0Val * refSt[s].x - a1Val * refSt[s].y) / a0Val
                refSt[s] = SIMD2(u, y)
                u = y
            }
            refFb = u
            #expect(abs(phaserOut[t] - u) <= 2.0 * Double.ulpOfOne * max(1.0, abs(u)))
        }

        // 4. Moorer damped-comb + true unitary Schroeder allpass reverb tank:
        //    With 0 combs? Let's test 2 combs + 2 Schroeder allpasses for bounded passive tail decay:
        let framesRev = 512
        var revIn = [Double](repeating: 0.0, count: framesRev)
        revIn[0] = 1.0
        var revOut = [Double](repeating: 0.0, count: framesRev)
        let combLens: [Int] = [29, 37]
        var combBuf = [Double](repeating: 0.0, count: 2 * 64)
        var combIdx = [Int](repeating: 0, count: 2)
        var combLP = [Double](repeating: 0.0, count: 2)
        let apLens: [Int] = [11, 17]
        var apBuf = [Double](repeating: 0.0, count: 2 * 32)
        var apIdx = [Int](repeating: 0, count: 2)
        ksp_schroeder_reverb_tank_f64(
            revIn, &revOut,
            &combBuf, 64, combLens, &combIdx, &combLP, 2, 0.75, 0.25,
            &apBuf, 32, apLens, &apIdx, 2, 0.5, framesRev
        )
        let earlyE = revOut.prefix(128).reduce(0.0) { $0 + $1 * $1 }
        let lateE  = revOut.suffix(128).reduce(0.0) { $0 + $1 * $1 }
        #expect(earlyE > 0.05 && lateE < earlyE)
    }
}

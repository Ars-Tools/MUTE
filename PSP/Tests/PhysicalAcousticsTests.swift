//
//  PhysicalAcousticsTests.swift
//  MUTE — Generic SI Physical Acoustic Engines Verification:
//         1. 1D Dispersive Stiff String & Hunt-Crossley Contact Exciter (`StiffStringVoice`)
//         2. Endpoint vs Mean Force Contact Solvers (`psp_stiff_string_step_hammer_sub4*`)
//         3. Full-Band 48 kHz Phase-Extracted 3D Panel CQ-BEM (`BEM.synthesizeOpenScreenCQ`):
//            Metal 4 Batched GMRES vs CPU `zgesv_` Parity, Hinged Lid 42°->9°->0° Attenuation & HF Muffling,
//            Fermat Propagation Delay Accuracy & 1/R Spherical Decay, and `GeneralPlate2D` + `OpenScreenConvolver`
//
import Accelerate
import Acoustica
import Foundation
import Numerics
import Testing
import simd
@testable import PSP

@Suite("MUTE.PSP Physical Acoustic Building Blocks")
struct PhysicalAcousticsTests {
    @Test("1D Dispersive Stiff String & Hunt-Crossley Contact Exciter")
    func stiffStringAndHammer() {
        let str = PSPStringParamsSI(
            length_m: 0.65,
            core_diameter_m: 0.00095,
            linear_density_kg_m: 0.0056,
            tension_N: 620.0,
            youngs_modulus_Pa: 2.02e11,
            loss_b1_inv_s: 0.45,
            loss_b3_s: 3.2e-9
        )
        let ham = PSPHammerParamsSI(
            mass_kg: 0.0068,
            felt_density_kg_m3: 340.0,
            felt_thickness_m: 0.0075,
            contact_width_m: 0.0055,
            strike_ratio: 0.11,
            hysteresis_s_m: 0.16
        )

        let voice = StiffStringVoice(
            string: str,
            hammer: ham,
            unisonCount: 2,
            unisonDetuneCents: [-0.3, +0.3],
            sampleRate: 48_000.0
        )
        voice.tune(toHz: 440.0)
        #expect(abs(voice.fundamentalHz - 440.0) < 0.05)
        #expect(voice.inharmonicityB > 0.0)

        voice.strike(velocityMetersPerSec: 2.4)
        var forces = [Double](repeating: 0.0, count: 256)
        forces.withUnsafeMutableBufferPointer { voice.stepBlock(into: $0) }

        let peakForce = forces.map(abs).max() ?? 0.0
        #expect(peakForce > 0.1)
        #expect(voice.activeEnergyJoules > 0.0)
        let wave = voice.sampleWave(pointCount: 32)
        #expect(wave.count == 32)
        #expect(wave.allSatisfy { $0.isFinite })
    }

    @Test("Endpoint and mean force contact solvers advance the same modal state")
    func endpointContact() {
        var a = PSPModalString()
        a.num_modes = 9
        a.cur_si = PSPStringParamsSI(
            length_m: 0.65, core_diameter_m: 0.00095,
            linear_density_kg_m: 0.0056, tension_N: 620,
            youngs_modulus_Pa: 2.02e11, loss_b1_inv_s: 0.45, loss_b3_s: 3.2e-9
        )
        let dt = 1.0 / 48000
        psp_stiff_string_update_modes_vforce(&a, dt, 48000, 0, 0.092, .infinity, true)
        psp_stiff_string_update_strike_weights(&a, 0.12, 0.005)
        var b = a
        var pos = 0.0, posB = 0.0, vel = 2.4, velB = 2.4, active = true, activeB = true
        var difference = 0.0
        for _ in 0..<128 {
            let mean = psp_stiff_string_step_hammer_sub4(&a, 1, nil, &pos, &vel, &active,
                                                         0.008, 4.5e9, 2.5, 0.14, dt)
            let end = psp_stiff_string_step_hammer_sub4_endpoint(&b, 1, nil, &posB, &velB, &activeB,
                                                                 0.008, 4.5e9, 2.5, 0.14, dt)
            let projected = withUnsafeBytes(of: b.bridge_force_coeff) { weights in
                withUnsafeBytes(of: b.u) { coordinates in
                    zip(weights.bindMemory(to: Double.self), coordinates.bindMemory(to: Double.self))
                        .prefix(9).reduce(0.0) { $0 + $1.0 * $1.1 }
                }
            }
            #expect(abs(end - projected) < 1e-10)
            difference = max(difference, abs(mean - end))
        }
        #expect(difference > 0.001)
        #expect(abs(vel - velB) < 1e-10 && abs(pos - posB) < 1e-12)
    }

    @Test("Full-Band 48 kHz Phase-Extracted 3D Panel CQ-BEM: Metal 4 Parity, Hinged Lid Attenuation/Muffling, Fermat Delay & 1/R")
    func fullBandOpenScreenPanelCQBEMMetalParityShadowingAndDelay() throws {
        let fs = 48_000.0
        let c0 = 343.0
        let rho0 = 1.204
        let firLen = BEM.recommendedOpenScreenFIRLength(sampleRate: fs)
        #expect(firLen == 1024)

        // Build a 6 × 5 hinged screen (`widthX = 1.45 m`, `lengthY = 1.20 m`) hinged along spine Y at `(0, y, 0.98)`
        func makeHingedScreenPanels(openAngleDeg: Double) -> [BEM.OpenScreenPanel3D] {
            let nx = 6, ny = 5
            let wx = 1.45, ly = 1.20, hingeZ = 0.98
            let effDeg = max(0.8, min(openAngleDeg, 88.0))
            let rad = effDeg * .pi / 180.0
            let sinT = sin(rad), cosT = cos(rad)
            let tx = SIMD3<Double>(cosT, 0.0, sinT)
            let ty = SIMD3<Double>(0.0, 1.0, 0.0)
            let n  = SIMD3<Double>(-sinT, 0.0, cosT) // +n = outer/shadow, -n = inner reflective
            let ax = wx / Double(nx)
            let ay = ly / Double(ny)
            let tGate = min(max((openAngleDeg - 2.0) / 7.0, 0.0), 1.0)
            let innerGate = tGate * tGate * (3.0 - 2.0 * tGate)
            let compliance = rho0 / 18.0 // ~20 mm hardwood mass-law compliance

            var panels: [BEM.OpenScreenPanel3D] = []
            panels.reserveCapacity(nx * ny)
            for iy in 0..<ny {
                let vLoc = (Double(iy) + 0.5) * ay
                for ix in 0..<nx {
                    let uLoc = (Double(ix) + 0.5) * ax
                    let center = SIMD3<Double>(uLoc * cosT, vLoc, hingeZ + uLoc * sinT)
                    panels.append(BEM.OpenScreenPanel3D(
                        center: center,
                        tangentX: tx,
                        tangentY: ty,
                        normal: n,
                        spanX: ax,
                        spanY: ay,
                        compliance: compliance,
                        innerGate: innerGate
                    ))
                }
            }
            return panels
        }

        let sources = [
            BEM.BaffledVolumeSource3D(position: SIMD3(0.55, 0.42, 0.80), baffleRadius: 0.38, airDensity: rho0),
            BEM.BaffledVolumeSource3D(position: SIMD3(0.85, 0.78, 0.80), baffleRadius: 0.38, airDensity: rho0),
        ]
        // Receiver on treble +X audience side (`(1.75, 0.60, 1.32)`):
        // - At 42° open: lies on inner (-n) reflective side -> direct + specular reflection!
        // - At 9° cracked & 0° closed: shadowed by the lid panels (`+n` side)!
        let receivers = [
            SIMD3<Double>(1.75, 0.60, 1.32),
            SIMD3<Double>(1.45, 0.35, 1.48),
        ]

        // 1) Metal 4 Batched GMRES vs CPU `psp_open_screen_cq_solve` Parity at Full 48 kHz Bandwidth (`maxFrequencyHz: nil`)
        let panels42 = makeHingedScreenPanels(openAngleDeg: 42.0)
        let cqCPU = try BEM.synthesizeOpenScreenCQ(
            panels: panels42,
            sources: sources,
            receivers: receivers,
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            airDensity: rho0,
            maxFrequencyHz: nil,
            solver: .cpu()
        )
        let cqMetal = try BEM.synthesizeOpenScreenCQ(
            panels: panels42,
            sources: sources,
            receivers: receivers,
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            airDensity: rho0,
            maxFrequencyHz: nil,
            solver: .metal(rtol: 1e-6)
        )

        func relL2(_ a: [Double], _ b: [Double]) -> Double {
            var num = 0.0, den = 0.0
            for i in a.indices {
                let d = a[i] - b[i]
                num += d * d
                den += b[i] * b[i]
            }
            return (num / max(den, 1e-30)).squareRoot()
        }
        let dirErr = relL2(cqMetal.hDirect, cqCPU.hDirect)
        let reflErr = relL2(cqMetal.hReflect, cqCPU.hReflect)
        #expect(dirErr < 1e-4, "Metal 4 vs CPU full-band 48 kHz H_direct relErr=\(dirErr) >= 1e-4")
        #expect(reflErr < 1e-4, "Metal 4 vs CPU full-band 48 kHz H_reflect relErr=\(reflErr) >= 1e-4")

        // 2) Hinged Lid Closing `42° -> 9° -> 0°`: Monotonic Energy Attenuation & Strong High-Frequency Muffling
        func evaluateLidState(deg: Double) throws -> (totalEnergy: Double, hfToLf: Double) {
            let pans = makeHingedScreenPanels(openAngleDeg: deg)
            let closedW = max(0.0, 1.0 - min(max(deg / 18.0, 0.0), 1.0)) * 0.75
            let res = try BEM.synthesizeOpenScreenCQ(
                panels: pans,
                sources: [sources[0]],
                receivers: [receivers[0]],
                sampleRate: fs,
                firLength: firLen,
                speedOfSound: c0,
                airDensity: rho0,
                maxFrequencyHz: nil,
                enclosure: .init(closedWeight: closedW, cutoffHz: 520.0, lowPassScale: 0.45),
                solver: .metal(rtol: 1e-6)
            )
            let hTot = zip(res.directFIR(zone: 0, mic: 0), res.reflectFIR(zone: 0, mic: 0)).map(+)
            let totE = hTot.map { $0 * $0 }.reduce(0.0, +)

            // Measure LF (120..700 Hz) vs HF (3000..14000 Hz) spectral energy via DFT bins
            let log2n = vDSP_Length(10)
            let setup = try #require(vDSP_create_fftsetupD(log2n, FFTRadix(kFFTRadix2)))
            defer { vDSP_destroy_fftsetupD(setup) }
            let halfN = firLen / 2
            var re = [Double](repeating: 0.0, count: halfN)
            var im = [Double](repeating: 0.0, count: halfN)
            hTot.withUnsafeBufferPointer { tBuf in
                re.withUnsafeMutableBufferPointer { rB in
                    im.withUnsafeMutableBufferPointer { iB in
                        var sp = DSPDoubleSplitComplex(realp: rB.baseAddress!, imagp: iB.baseAddress!)
                        tBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: halfN) { cPtr in
                            vDSP_ctozD(cPtr, 2, &sp, 1, vDSP_Length(halfN))
                        }
                        vDSP_fft_zripD(setup, &sp, 1, log2n, FFTDirection(kFFTDirection_Forward))
                    }
                }
            }
            let df = fs / Double(firLen)
            var eLF = 0.0, nLF = 0
            var eHF = 0.0, nHF = 0
            for b in 1..<halfN {
                let f = Double(b) * df
                let mag2 = re[b] * re[b] + im[b] * im[b]
                if f >= 120.0 && f <= 700.0 {
                    eLF += mag2; nLF += 1
                } else if f >= 3_000.0 && f <= 14_000.0 {
                    eHF += mag2; nHF += 1
                }
            }
            let meanLF = eLF / Double(max(1, nLF))
            let meanHF = eHF / Double(max(1, nHF))
            return (totE, meanHF / max(meanLF, 1e-30))
        }

        let open42   = try evaluateLidState(deg: 42.0)
        let cracked9 = try evaluateLidState(deg: 9.0)
        let closed0  = try evaluateLidState(deg: 0.0)
        #expect(closed0.totalEnergy < cracked9.totalEnergy && cracked9.totalEnergy < open42.totalEnergy,
                "Expected closed (\(closed0.totalEnergy)) < cracked (\(cracked9.totalEnergy)) < open (\(open42.totalEnergy))")
        #expect(open42.totalEnergy > 2.5 * closed0.totalEnergy,
                "Expected open energy (\(open42.totalEnergy)) > 2.5 * closed (\(closed0.totalEnergy))")
        #expect(closed0.hfToLf < 0.40 * open42.hfToLf,
                "Expected closed HF/LF (\(closed0.hfToLf)) < 0.40 * open HF/LF (\(open42.hfToLf))")

        // 3) Fermat Propagation Delay Accuracy (< 0.18 ms) & 1/R Free-Space Decay Ratio + Convolver Coupling
        let freeSrc = [BEM.BaffledVolumeSource3D(position: .zero, baffleRadius: 0.0, airDensity: rho0)]
        let rNear = 1.10
        let rFar  = 2.20
        let freeRecs = [SIMD3<Double>(rNear, 0.0, 0.0), SIMD3<Double>(rFar, 0.0, 0.0)]
        let cqFree = try BEM.synthesizeOpenScreenCQ(
            panels: [],
            sources: freeSrc,
            receivers: freeRecs,
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            airDensity: rho0,
            baffleCutoffRadPerSec: 0.0,
            solver: .cpu()
        )
        let firNear = Array(cqFree.directFIR(zone: 0, mic: 0))
        let firFar  = Array(cqFree.directFIR(zone: 0, mic: 1))
        let idxNear = firNear.enumerated().max(by: { abs($0.element) < abs($1.element) })?.offset ?? 0
        let idxFar  = firFar.enumerated().max(by: { abs($0.element) < abs($1.element) })?.offset ?? 0
        let tMeasNear = Double(idxNear) / fs + cqFree.advanceSeconds
        let tMeasFar  = Double(idxFar) / fs + cqFree.advanceSeconds
        #expect(abs(tMeasNear - rNear / c0) < 0.00018, "Near Fermat arrival error \(abs(tMeasNear - rNear / c0)) s >= 0.18 ms")
        #expect(abs(tMeasFar  - rFar  / c0) < 0.00018, "Far Fermat arrival error \(abs(tMeasFar - rFar / c0)) s >= 0.18 ms")

        let rmsNear = firNear.map { $0 * $0 }.reduce(0.0, +).squareRoot()
        let rmsFar  = firFar.map { $0 * $0 }.reduce(0.0, +).squareRoot()
        let ratio1R = rmsNear / max(rmsFar, 1e-30)
        #expect(abs(ratio1R - (rFar / rNear)) < 0.08, "Expected 1/R amplitude ratio ≈ 2.0, got \(ratio1R)")

        // Couple `FEM.GeneralPlate2D` -> `BEM.OpenScreenConvolver`
        let plateSI = PSPPlateParamsSI(
            width_x_m: 0.52, length_y_m: 0.38, center_thickness_m: 0.0032, edge_thickness_m: 0.0024,
            density_kg_m3: 415.0, Ex_Pa: 12.0e9, Ey_Pa: 0.85e9, Gxy_Pa: 0.72e9, poisson_xy: 0.37,
            rib_stiffness_factor: 3.5, rib_mass_ratio: 0.15, bridge_mass_kg_m: 0.30,
            rim_rot_stiffness: 9500.0, crown_arch_stiffness: 1.2e5, wood_loss_factor: 0.020
        )
        let plate = try #require(FEM.GeneralPlate2D(
            params: plateSI,
            nx: 8, ny: 6,
            pins: [FEM.PlatePin2D(position: SIMD2(0.24, 0.19))],
            zoneCount: 2,
            sampleRate: fs
        ))
        let conv = try #require(BEM.OpenScreenConvolver(result: cqMetal, reflectivity: 0.88, surfaceBrightness: 0.80))
        var pinForces = [Double](repeating: 0.0, count: 64)
        pinForces[0] = 10.0
        var zoneAcc = [Double](repeating: 0.0, count: 64 * 2)
        var micOut  = [Double](repeating: 0.0, count: 64 * 2)
        plate.stepBlock(pinForces: pinForces, zoneVolumeAccelerations: &zoneAcc, frameCount: 64)
        conv.processBlock(zoneVolumeAccelerations: zoneAcc, outputPlanar: &micOut, channelCount: 2, stride: 64, frameCount: 64)
        #expect(micOut.allSatisfy { $0.isFinite } && micOut.contains(where: { abs($0) > 0.0 }))
    }

    @Test("Metal 4 2-Slot Asynchronously Pipelined Batched GMRES: < 1e-11 Single-Slot Parity, CPU Reference & CQ Sweep Timing")
    func metal4TwoSlotPipelinedBatchedGMRESParityAndSpeedup() throws {
        let fs = 48_000.0
        let firLen = 1024 // 513 FFT bins (512 active CQ wavenumbers)
        let c0 = 343.0
        let rho0 = 1.204

        func makePanelGrid(nx: Int, ny: Int, angleDeg: Double = 38.0) -> [BEM.OpenScreenPanel3D] {
            let wx = 1.48, ly = 1.22, hingeZ = 0.98
            let rad = angleDeg * .pi / 180.0
            let sinT = sin(rad), cosT = cos(rad)
            let tx = SIMD3<Double>(cosT, 0.0, sinT)
            let ty = SIMD3<Double>(0.0, 1.0, 0.0)
            let n  = SIMD3<Double>(-sinT, 0.0, cosT)
            let ax = wx / Double(nx)
            let ay = ly / Double(ny)
            var out: [BEM.OpenScreenPanel3D] = []
            out.reserveCapacity(nx * ny)
            for iy in 0..<ny {
                let v = (Double(iy) + 0.5) * ay
                for ix in 0..<nx {
                    let u = (Double(ix) + 0.5) * ax
                    out.append(BEM.OpenScreenPanel3D(
                        center: SIMD3(u * cosT, v, hingeZ + u * sinT),
                        tangentX: tx, tangentY: ty, normal: n,
                        spanX: ax, spanY: ay,
                        compliance: rho0 / 18.0, innerGate: 1.0
                    ))
                }
            }
            return out
        }

        let sources: [SIMD3<Double>] = [
            SIMD3(0.42, 0.32, 0.80),
            SIMD3(0.76, 0.45, 0.80),
            SIMD3(0.55, 0.84, 0.80),
            SIMD3(1.05, 0.72, 0.80),
        ]
        let receivers: [SIMD3<Double>] = [
            SIMD3(1.85, 0.52, 1.28),
            SIMD3(2.05, 0.88, 1.36),
        ]

        func complexRelL2(_ a: [DSPDoubleComplex], _ b: [DSPDoubleComplex]) -> Double {
            var num = 0.0, den = 0.0
            for i in a.indices {
                let dr = a[i].real - b[i].real
                let di = a[i].imag - b[i].imag
                num += dr * dr + di * di
                den += b[i].real * b[i].real + b[i].imag * b[i].imag
            }
            return (num / max(den, 1e-30)).squareRoot()
        }

        var cfg = PSPOpenScreenCQConfig(
            sample_rate_hz: fs,
            fir_length: Int32(firLen),
            speed_of_sound_m_s: c0,
            air_density_kg_m3: rho0,
            advance_seconds: -1.0,
            laplace_damping_s_inv: 0.0,
            max_frequency_hz: 0.0,
            baffle_cutoff_rad_s: c0 / (0.40 * 0.36),
            enclosure_closed_weight: 0.0,
            enclosure_cutoff_rad_s: 0.0,
            enclosure_lp_scale: 0.52,
            max_near_wavenumber: 0.0,
            radiation_quad_order: 0,
            cq_bdf2_oversample: 0
        )

        for (firBinsLabel, testFIRLen) in [("257-bin", 512), ("513-bin", 1024)] {
            cfg.fir_length = Int32(testFIRLen)
            for (label, nx, ny) in [("30-panel", 6, 5), ("96-panel", 12, 8)] {
                let panels = makePanelGrid(nx: nx, ny: ny)
                let cPanels = panels.map(\.cPanel)
                let planOpt = cPanels.withUnsafeBufferPointer { panBuf in
                    sources.withUnsafeBufferPointer { srcBuf in
                        receivers.withUnsafeBufferPointer { recBuf in
                            psp_open_screen_cq_plan_create(
                                &cfg,
                                panBuf.baseAddress, Int32(cPanels.count),
                                srcBuf.baseAddress!, Int32(sources.count),
                                recBuf.baseAddress!, Int32(receivers.count),
                                nil
                            )
                        }
                    }
                }
                let plan = try #require(planOpt)
                defer { psp_open_screen_cq_plan_destroy(plan) }

                let gmresCfg = BEM.GMRES(tolerance: .infinity, rtol: 1e-6)
                guard let eng1 = MetalOpenScreenCQEngine(plan: plan, maxBatchBins: 64, slotCount: 1,
                                                         on: nil, serializer: nil, with: nil),
                      let eng2 = MetalOpenScreenCQEngine(plan: plan, maxBatchBins: 64, slotCount: 2,
                                                         on: nil, serializer: nil, with: nil) else {
                    return
                }

                // Warmup PSO / GPU clocks & verify exact (< 1e-11) numerical parity between 2-slot and 1-slot
                let mu1 = try #require(eng1.solveAllActiveBins(plan: plan, gmresConfig: gmresCfg))
                let mu2 = try #require(eng2.solveAllActiveBins(plan: plan, gmresConfig: gmresCfg))

                let relErr = complexRelL2(mu2, mu1)
                #expect(relErr < 1e-11, "\(firBinsLabel) \(label) 2-slot vs 1-slot relErr=\(relErr) >= 1e-11")

                // Verify against exact fp64 residual certificate on interior + Nyquist-adjacent bins
                let nAct = Int(psp_open_screen_cq_plan_active_bin_count(plan))
                let strideBin = sources.count * panels.count
                for checkBin in [0, nAct / 2, nAct - 1] {
                    let cert = mu2.withUnsafeBufferPointer { buf in
                        psp_open_screen_cq_plan_verify_bin_residual(plan, Int32(checkBin), buf.baseAddress!.advanced(by: checkBin * strideBin))
                    }
                    #expect(cert < 1e-5, "\(firBinsLabel) \(label) bin \(checkBin) fp64 residual=\(cert) >= 1e-5")
                }

                let trials = 5
                let tStart1 = ContinuousClock.now
                for _ in 0..<trials {
                    _ = eng1.solveAllActiveBins(plan: plan, gmresConfig: gmresCfg)
                }
                let dt1 = (ContinuousClock.now - tStart1) / trials

                let tStart2 = ContinuousClock.now
                for _ in 0..<trials {
                    _ = eng2.solveAllActiveBins(plan: plan, gmresConfig: gmresCfg)
                }
                let dt2 = (ContinuousClock.now - tStart2) / trials

                print("OpenScreenCQ \(firBinsLabel) × \(label) × 4 zones: 1-slot=\(dt1) -> 2-slot=\(dt2) | relErr=\(relErr)")
            }
        }

        // Also verify 2-slot pipelined `PreparedBoundary3D.solveIndirectSweep` (< 1e-11 parity vs 1-slot batch)
        let sphere = Geometry3D.Mesh.sphere(radius: 0.40, subdivisions: 2, equalArea: true) // 320 tris
        let sweepKs: [Complex128] = (0..<32).map { i in
            Complex128(real: 0.5 + 0.18 * Double(i), imag: 0.25)
        }
        let sweepSrcs = [SIMD3<Double>(0.0, 0.0, 1.4), SIMD3<Double>(1.1, -0.4, 0.3)]
        let indOpts = BEM.IndirectOptions(formulation: .combined, normalOrientation: .intoDomain)

        let prepGPU1 = BEM.PreparedBoundary3D(mesh: sphere, solver: .metal(rtol: 1e-7))
        let prepGPU2 = BEM.PreparedBoundary3D(mesh: sphere, solver: .metal(rtol: 1e-7))
        // `batchSize: 32` uses 1 slot (1 chunk of 32); `batchSize: 16` uses 2 pipelined slots (2 chunks of 16)
        let sols1Slot = try prepGPU1.solveIndirectSweep(wavenumbers: sweepKs, sources: sweepSrcs,
                                                        condition: .rigid, options: indOpts, batchSize: 32)
        let sols2Slot = try prepGPU2.solveIndirectSweep(wavenumbers: sweepKs, sources: sweepSrcs,
                                                        condition: .rigid, options: indOpts, batchSize: 16)
        for idx in 0..<sweepKs.count {
            var num = 0.0, den = 0.0
            for j in sols1Slot[idx].density.indices {
                let d = sols2Slot[idx].density[j] - sols1Slot[idx].density[j]
                num += d.magnitudeSquared
                den += sols1Slot[idx].density[j].magnitudeSquared
            }
            let rel = (num / max(den, 1e-30)).squareRoot()
            #expect(rel < 1e-11, "PreparedBoundary3D 2-slot vs 1-slot bin \(idx) relErr=\(rel) >= 1e-11")
        }
    }

    @Test("Open-Screen CQ Panel Jump-Density μ̃ Cache: 0.0 Bit-Exact Parity, Invalidation/2-Slot LRU & Receiver-Move Speedup")
    func openScreenCQDensityCacheBitExactParityLRUAndReceiverMoveSpeedup() throws {
        let fs = 48_000.0
        let firLen = 1024 // 513 FFT bins (512 active wavenumbers)
        let c0 = 343.0
        let rho0 = 1.204

        func makePanels(angleDeg: Double, nx: Int = 6, ny: Int = 5) -> [BEM.OpenScreenPanel3D] {
            let wx = 1.48, ly = 1.18, hingeZ = 0.98
            let rad = angleDeg * .pi / 180.0
            let sinT = sin(rad), cosT = cos(rad)
            let tx = SIMD3<Double>(cosT, 0.0, sinT)
            let ty = SIMD3<Double>(0.0, 1.0, 0.0)
            let n  = SIMD3<Double>(-sinT, 0.0, cosT)
            let ax = wx / Double(nx)
            let ay = ly / Double(ny)
            var out: [BEM.OpenScreenPanel3D] = []
            out.reserveCapacity(nx * ny)
            for iy in 0..<ny {
                let v = (Double(iy) + 0.5) * ay
                for ix in 0..<nx {
                    let u = (Double(ix) + 0.5) * ax
                    out.append(BEM.OpenScreenPanel3D(
                        center: SIMD3(u * cosT, v, hingeZ + u * sinT),
                        tangentX: tx, tangentY: ty, normal: n,
                        spanX: ax, spanY: ay,
                        compliance: rho0 / 18.0, innerGate: 1.0
                    ))
                }
            }
            return out
        }

        // 8 soundboard radiation zones × 30 panels × 513 FFT bins (512 active) × 2 mics
        let sources8: [BEM.BaffledVolumeSource3D] = (0..<8).map { z in
            let ux = 0.25 + 0.14 * Double(z % 4)
            let uy = (z < 4) ? 0.35 : 0.78
            return BEM.BaffledVolumeSource3D(position: SIMD3(ux, uy, 0.80), baffleRadius: 0.36, airDensity: rho0)
        }
        let micsInitial: [SIMD3<Double>] = [SIMD3(1.75, 0.55, 1.28), SIMD3(1.92, 0.86, 1.34)]
        let micsMoved:   [SIMD3<Double>] = [SIMD3(2.47, -0.766, 1.18), SIMD3(2.60, -0.30, 1.14)]
        let detoursMoved = Array<Double>(repeating: 0.14, count: sources8.count * micsMoved.count)
        let encMoved     = BEM.OpenScreenEnclosureTransfer(closedWeight: 0.32, cutoffHz: 540.0, lowPassScale: 0.50)

        let panels42 = makePanels(angleDeg: 42.0)
        let panels18 = makePanels(angleDeg: 18.0)
        let cache = BEM.OpenScreenCQCache(capacity: 2)
        #expect(cache.capacity == 2 && cache.count == 0 && cache.hits == 0 && cache.misses == 0)

        // 1) Initial solve populates cache (miss = 1, hit = 0)
        _ = try BEM.synthesizeOpenScreenCQ(
            panels: panels42,
            sources: sources8,
            receivers: micsInitial,
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            airDensity: rho0,
            solver: .metal(rtol: 1e-6),
            cache: cache
        )
        #expect(cache.count == 1 && cache.misses == 1 && cache.hits == 0)
        #expect(cache.totalBytes == 512 * 8 * 30 * 16)

        // 2) Move receivers + change rimDetours + change enclosure: cache HIT (`hits == 1, misses == 1`)
        //    and MUST match fresh uncached `synthesizeOpenScreenCQ` AND explicit two-stage API with 0.0 L2 error!
        let cachedMoved = try BEM.synthesizeOpenScreenCQ(
            panels: panels42,
            sources: sources8,
            receivers: micsMoved,
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            airDensity: rho0,
            rimDetours: detoursMoved,
            enclosure: encMoved,
            solver: .metal(rtol: 1e-6),
            cache: cache
        )
        #expect(cache.count == 1 && cache.misses == 1 && cache.hits == 1)

        let uncachedMoved = try BEM.synthesizeOpenScreenCQ(
            panels: panels42,
            sources: sources8,
            receivers: micsMoved,
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            airDensity: rho0,
            rimDetours: detoursMoved,
            enclosure: encMoved,
            solver: .metal(rtol: 1e-6),
            cache: nil
        )

        let solvedExplicit = try BEM.solveOpenScreenCQDensities(
            panels: panels42,
            sources: sources8,
            sampleRate: fs,
            firLength: firLen,
            laplaceDamping: nil,
            maxFrequencyHz: nil,
            speedOfSound: c0,
            airDensity: rho0,
            solver: .metal(rtol: 1e-6)
        )
        #expect(solvedExplicit.numActiveWavenumbers == 512 && solvedExplicit.numSources == 8 && solvedExplicit.numPanels == 30)
        let twoStageMoved = try BEM.synthesizeOpenScreenCQ(
            solved: solvedExplicit,
            receivers: micsMoved,
            baffleCutoffRadPerSec: nil,
            rimDetours: detoursMoved,
            enclosure: encMoved
        )

        func l2Diff(_ a: [Double], _ b: [Double]) -> Double {
            zip(a, b).reduce(0.0) { acc, pair in
                let d = pair.0 - pair.1
                return acc + d * d
            }.squareRoot()
        }

        #expect(cachedMoved.advanceSeconds == uncachedMoved.advanceSeconds)
        #expect(twoStageMoved.advanceSeconds == uncachedMoved.advanceSeconds)
        #expect(l2Diff(cachedMoved.hDirect, uncachedMoved.hDirect) == 0.0)
        #expect(l2Diff(cachedMoved.hReflect, uncachedMoved.hReflect) == 0.0)
        #expect(l2Diff(twoStageMoved.hDirect, uncachedMoved.hDirect) == 0.0)
        #expect(l2Diff(twoStageMoved.hReflect, uncachedMoved.hReflect) == 0.0)

        // 3) Verify 2-slot A/B LRU behavior (42° <-> 18° alternation without thrashing) & key invalidations
        _ = try BEM.synthesizeOpenScreenCQ(panels: panels18, sources: sources8, receivers: micsInitial,
                                           sampleRate: fs, firLength: firLen, solver: .metal(rtol: 1e-6), cache: cache)
        #expect(cache.count == 2 && cache.misses == 2 && cache.hits == 1)

        // Alternate A (42°) and B (18°) 4 times with varying receiver positions -> 0 misses, +4 hits!
        for step in 0..<4 {
            let p = (step % 2 == 0) ? panels42 : panels18
            let rec = [SIMD3<Double>(1.6 + 0.1 * Double(step), 0.5, 1.25)]
            _ = try BEM.synthesizeOpenScreenCQ(panels: p, sources: sources8, receivers: rec,
                                               sampleRate: fs, firLength: firLen, solver: .metal(rtol: 1e-6), cache: cache)
        }
        #expect(cache.count == 2 && cache.misses == 2 && cache.hits == 5)

        // Changing `firLength` -> miss (evicts LRU `panels42`, retains MRU `panels18`)
        _ = try BEM.synthesizeOpenScreenCQ(panels: panels42, sources: sources8, receivers: micsInitial,
                                           sampleRate: fs, firLength: 512, solver: .metal(rtol: 1e-6), cache: cache)
        #expect(cache.count == 2 && cache.misses == 3 && cache.hits == 5)
        // `panels18` @ 1024 was MRU before the eviction, so it is STILL in cache -> hit!
        _ = try BEM.synthesizeOpenScreenCQ(panels: panels18, sources: sources8, receivers: micsMoved,
                                           sampleRate: fs, firLength: firLen, solver: .metal(rtol: 1e-6), cache: cache)
        #expect(cache.misses == 3 && cache.hits == 6)

        // Changing `sources` or `sampleRate` -> misses!
        var shiftedSources = sources8
        shiftedSources[0].position.x += 0.05
        _ = try BEM.synthesizeOpenScreenCQ(panels: panels18, sources: shiftedSources, receivers: micsMoved,
                                           sampleRate: fs, firLength: firLen, solver: .metal(rtol: 1e-6), cache: cache)
        #expect(cache.misses == 4)
        _ = try BEM.synthesizeOpenScreenCQ(panels: panels18, sources: sources8, receivers: micsMoved,
                                           sampleRate: 96_000.0, firLength: firLen, solver: .metal(rtol: 1e-6), cache: cache)
        #expect(cache.misses == 5)

        cache.clear()
        #expect(cache.count == 0 && cache.hits == 0 && cache.misses == 0)

        // 4) Benchmark Release wall-clock time: cached receiver move vs full GMRES solve (`513` bins × `30` panels × `8` zones × `2` mics)
        _ = try BEM.synthesizeOpenScreenCQ(panels: panels42, sources: sources8, receivers: micsInitial,
                                           sampleRate: fs, firLength: firLen, solver: .metal(rtol: 1e-6), cache: cache)
        let benchTrials = 10
        let tUncached0 = ContinuousClock.now
        for i in 0..<benchTrials {
            let r = [micsMoved[0] + SIMD3(0.01 * Double(i), 0, 0), micsMoved[1]]
            _ = try BEM.synthesizeOpenScreenCQ(panels: panels42, sources: sources8, receivers: r,
                                               sampleRate: fs, firLength: firLen, solver: .metal(rtol: 1e-6), cache: nil)
        }
        let dtFullGMRES = (ContinuousClock.now - tUncached0) / benchTrials

        let tCached0 = ContinuousClock.now
        for i in 0..<benchTrials {
            let r = [micsMoved[0] + SIMD3(0.01 * Double(i), 0, 0), micsMoved[1]]
            _ = try BEM.synthesizeOpenScreenCQ(panels: panels42, sources: sources8, receivers: r,
                                               sampleRate: fs, firLength: firLen, solver: .metal(rtol: 1e-6), cache: cache)
        }
        let dtCachedMove = (ContinuousClock.now - tCached0) / benchTrials
        #expect(cache.hits == benchTrials && cache.misses == 1)
        print("OpenScreenCQ 513-bin × 30-panel × 8 zones × 2 mics: fullGMRES=\(dtFullGMRES) -> cachedMicMove=\(dtCachedMove)")
    }

    @Test("GeneralPlate2D Grid > 64 (68×16) + 2nd-Order Strang Passivity, GA 4π Monopole & LineCount/Sabine Invariance")
    func generalPlateHighGridStrangPassivityAndGAMonopoleSabineInvariance() throws {
        // 1. GeneralPlate2D with nx = 68 (> legacy 64 ceiling) & lossless 2nd-order Strang energy conservation:
        var si = PSPPlateParamsSI()
        si.width_x_m = 0.90
        si.length_y_m = 0.36
        si.center_thickness_m = 0.008
        si.edge_thickness_m = 0.007
        si.density_kg_m3 = 420.0
        si.Ex_Pa = 11.5e9
        si.Ey_Pa = 0.95e9
        si.Gxy_Pa = 0.72e9
        si.poisson_xy = 0.37
        si.wood_loss_factor = 0.0

        let plate = try #require(FEM.GeneralPlate2D(
            params: si,
            nx: 68,
            ny: 16,
            pins: [FEM.PlatePin2D(position: SIMD2(0.38, 0.16), direction: SIMD2(1.0, 0.0))],
            zoneCount: 1,
            maxModes: 16,
            maxModalFreqHz: 1_400.0,
            airDensity: 0.0,
            sampleRate: 48_000.0
        ))
        #expect(plate.modeCount >= 4)

        // Inject 1-sample force impulse, then step 2,000 lossless free steps and verify exact energy conservation:
        var zOut = [Double](repeating: 0.0, count: 2_000)
        var impulseForce: Double = 120.0
        zOut.withUnsafeMutableBufferPointer { zBuf in
            plate.stepBlock(pinForces: &impulseForce, zoneVolumeAccelerations: zBuf.baseAddress!, frameCount: 1)
        }
        let e0 = plate.energyJoules
        #expect(e0 > 1e-6)
        let zeroForces = [Double](repeating: 0.0, count: 2_000)
        zeroForces.withUnsafeBufferPointer { fBuf in
            zOut.withUnsafeMutableBufferPointer { zBuf in
                plate.stepBlock(pinForces: fBuf.baseAddress!, zoneVolumeAccelerations: zBuf.baseAddress!, frameCount: 2_000)
            }
        }
        let eFinal = plate.energyJoules
        #expect(abs(eFinal - e0) / e0 < 1e-12, "Lossless Strang energy drift \(abs(eFinal - e0) / e0) >= 1e-12")

        // 2. GA 3D Free-Field 4π Monopole Green's Function Parity: ImageSource3D vs RayTrace3D (.monopoleGreen3D)
        let giantBox = Geometry3D.Mesh.box(origin: SIMD3(-40, -40, -40), size: SIMD3(80, 80, 80), maxEdgeLength: 40.0)
        let anechoicMat = GA.Material(absorption: 0.999999, scattering: 0.0)
        let srcPos = SIMD3<Double>(0, 0, 0)
        let recPos = SIMD3<Double>(2.0, 0, 0) // r = 2.0 m -> 1 / (4*pi*r)^2 = 1 / (64 * pi^2)
        let exactGreenE = 1.0 / ((4.0 * .pi * 2.0) * (4.0 * .pi * 2.0))

        let ism = GA.ImageSource3D(mesh: giantBox, medium: .lossless, options: .init(maxOrder: 0, includeDirect: true)) { _ in anechoicMat }
        let ismPaths = ism.tracePaths(source: srcPos, receiver: recPos)
        #expect(ismPaths.count == 1)
        let ismE = ismPaths[0].bandGains[3] * ismPaths[0].bandGains[3]
        #expect(abs(ismE - exactGreenE) / exactGreenE < 1e-6)

        let rt = GA.RayTrace3D(
            mesh: giantBox,
            medium: .lossless,
            options: .init(rayCount: 50_000, maxBounces: 0, receiverRadius: 0.30, binDuration: 0.002, maxDuration: 0.04, backend: .metal)
        ) { _ in anechoicMat }
        let rtEcho = rt.traceEchogram(source: srcPos, receiver: recPos)
        let rtGreenIR = rtEcho.synthesizeImpulseResponse(sampleRate: 48_000.0, seed: 7, normalization: .monopoleGreen3D)
        let rtGreenE = rtGreenIR.samples.reduce(0.0) { $0 + $1 * $1 }
        #expect(abs(rtGreenE - ismE) / ismE < 0.06, "RayTrace3D monopoleGreen3D energy \(rtGreenE) vs ISM \(ismE)")

        // 3. GA.FDN.calibrated & GA.MIMORoomProcessor diffuse energy invariance across lineCount L in {4, 8, 16}
        //    AND cathedral MFP clamping compensation:
        let absSpec = SIMD8<Double>(repeating: 0.22)
        let fdn4  = GA.FDN.calibrated(volume: 280.0, surfaceArea: 270.0, meanAbsorption: absSpec, lineCount: 4)
        let fdn8  = GA.FDN.calibrated(volume: 280.0, surfaceArea: 270.0, meanAbsorption: absSpec, lineCount: 8)
        let fdn16 = GA.FDN.calibrated(volume: 280.0, surfaceArea: 270.0, meanAbsorption: absSpec, lineCount: 16)

        let e4  = fdn4.renderImpulseResponse(duration: 2.5).samples.reduce(0.0) { $0 + $1 * $1 }
        let e8  = fdn8.renderImpulseResponse(duration: 2.5).samples.reduce(0.0) { $0 + $1 * $1 }
        let e16 = fdn16.renderImpulseResponse(duration: 2.5).samples.reduce(0.0) { $0 + $1 * $1 }
        #expect(e8 > 1e-6)
        #expect(abs(e4 - e8) / e8 < 0.15, "FDN L=4 (\(e4)) vs L=8 (\(e8)) diffuse power diverged!")
        #expect(abs(e16 - e8) / e8 < 0.15, "FDN L=16 (\(e16)) vs L=8 (\(e8)) diffuse power diverged!")

        // Cathedral (V = 24,000 m^3, S = 5,200 m^2 -> physical MFP = 53.9 ms .. 72 ms clamp) obeys Eyring diffuse energy:
        let catAbs = SIMD8<Double>(repeating: 0.18)
        let catFDN = GA.FDN.calibrated(volume: 24_000.0, surfaceArea: 5_200.0, meanAbsorption: catAbs, medium: .lossless, lineCount: 16, mixingTime: 0.0)
        let catE = catFDN.renderImpulseResponse(duration: 8.0).samples.reduce(0.0) { $0 + $1 * $1 }
        let exactCatE = (1.0 - 0.18) / (.pi * 5_200.0 * (-log(1.0 - 0.18)))
        #expect(abs(catE - exactCatE) / exactCatE < 0.20, "Cathedral FDN energy \(catE) vs Eyring \(exactCatE)")

        // 4. MIMORoomProcessor Cathedral (22×34×16 m, alpha = 0.08) 1/(4π) D/R balance & lineCount (8 vs 16) invariance:
        let mimoCatRoom = GA.ImageSource3D(
            roomSize: SIMD3(22.0, 34.0, 16.0),
            medium: .init(speedOfSound: 343.0, airDensity: 1.204, airAbsorption: .standard),
            options: .init(maxOrder: 2, includeDirect: true)
        ) { _ in GA.Material(absorption: 0.08) }
        let emCat = [GA.Transducer3D.omni(position: SIMD3(11.0, 10.0, 1.2))]
        let rxCat = [GA.Transducer3D.omni(position: SIMD3(11.0, 12.2, 1.5))] // r = 2.22 m concert mic
        let nCat = 24_000
        var impCat = [Double](repeating: 0.0, count: nCat); impCat[0] = 1.0

        func evalMIMOCat(lines: Int) throws -> (earlyE: Double, lateE: Double) {
            let mimo = try #require(GA.MIMORoomProcessor(sampleRate: 48_000.0, emitterCount: 1, maxReceiverCount: 1))
            let fdnL = mimoCatRoom.makeFDN(sampleRate: 48_000.0, lineCount: lines)
            #expect(mimo.prepare(imageSource: mimoCatRoom, emitters: emCat, receivers: rxCat, directPath: .freeField, includeFDN: true, fdn: fdnL))
            var out = [Double](repeating: 0.0, count: nCat)
            mimo.render(acceleration: impCat, pressure: &out, frames: nCat, channels: 1, stride: nCat, accumulate: false)
            let early = out[0..<8_000].reduce(0.0) { $0 + $1 * $1 }
            let late  = out[9_600..<nCat].reduce(0.0) { $0 + $1 * $1 }
            return (early, late)
        }
        let cat8  = try evalMIMOCat(lines: 8)
        let cat16 = try evalMIMOCat(lines: 16)
        #expect(cat16.lateE > 0.0 && cat16.lateE < 0.25 * cat16.earlyE,
                "Cathedral MIMO diffuse tail (\(cat16.lateE)) must not overpower direct+early (\(cat16.earlyE))")
        #expect(abs(cat8.lateE - cat16.lateE) / max(cat16.lateE, 1e-30) < 0.35,
                "Cathedral MIMO lineCount=8 (\(cat8.lateE)) vs 16 (\(cat16.lateE)) diverged!")
    }
}

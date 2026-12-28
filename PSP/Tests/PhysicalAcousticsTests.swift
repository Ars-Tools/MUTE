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
}

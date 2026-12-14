//
//  PhysicalAcousticsTests.swift
//  MUTE — Generic SI Physical Acoustic Engines Verification (StiffString, FEM.Plate2D, BEM.OpenScreen3D)
//
import Acoustica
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

    @Test("2D Orthotropic Plate FEM & 3D Open-Screen Multi-Mic BEM Coupling")
    func plateFEMAndOpenScreenBEM() throws {
        let plateSI = PSPPlateParamsSI(
            width_x_m: 0.52,
            length_y_m: 0.38,
            center_thickness_m: 0.0032,
            edge_thickness_m: 0.0024,
            density_kg_m3: 415.0,
            Ex_Pa: 12.0e9,
            Ey_Pa: 0.85e9,
            Gxy_Pa: 0.72e9,
            poisson_xy: 0.37,
            rib_stiffness_factor: 3.5,
            rib_mass_ratio: 0.15,
            bridge_mass_kg_m: 0.30,
            rim_rot_stiffness: 9500.0,
            crown_arch_stiffness: 1.2e5,
            wood_loss_factor: 0.020
        )

        /* Non-piano geometry: 6-pin acoustic guitar/chamber bridge + 2 radiation zones */
        let pinX = [0.35, 0.41, 0.47, 0.53, 0.59, 0.65]
        let pinY = [0.46, 0.47, 0.48, 0.49, 0.50, 0.51]
        let plate = try #require(FEM.Plate2D(
            params: plateSI,
            nx: 6,
            ny: 5,
            pinNormalizedX: pinX,
            pinNormalizedY: pinY,
            zoneCount: 2,
            defaultPlaneZ: 0.40,
            maxModalFreqHz: 2800.0,
            sampleRate: 48_000.0
        ))
        #expect(plate.pinCount == 6)
        #expect(plate.zoneCount == 2)
        #expect(plate.modeCount > 4)

        var bemSI = PSPScreenBEMParamsSI()
        bemSI.screen_width_x_m = 0.52
        bemSI.screen_length_y_m = 0.38
        bemSI.hinge_z_m = 0.55
        bemSI.open_angle_deg = 35.0
        bemSI.air_density_kg_m3 = 1.204
        bemSI.speed_of_sound_m_s = 343.0
        bemSI.num_mics = 3
        bemSI.reflectivity = 0.85
        bemSI.surface_brightness = 0.70
        bemSI.mic_xyz_m.0 = (0.75, 0.10, 0.72)
        bemSI.mic_xyz_m.1 = (0.82, 0.25, 0.74)
        bemSI.mic_xyz_m.2 = (0.78, 0.42, 0.70)

        let bem = try #require(BEM.OpenScreen3D(
            params: bemSI,
            zoneCentersMeters: plate.zoneCentersMeters,
            sampleRate: 48_000.0
        ))
        #expect(bem.zoneCount == 2)
        #expect(bem.micCount == 3)

        let frames = 32
        var pinForces = [Double](repeating: 0.0, count: frames * 6)
        pinForces[0] = 12.0 // Impulse on pin 0 at t = 0
        var zoneAccel = [Double](repeating: 0.0, count: frames * 2)

        var channelEnergy = [Double](repeating: 0.0, count: 3)
        for block in 0..<4 {
            if block > 0 {
                for i in pinForces.indices { pinForces[i] = 0.0 }
            }
            pinForces.withUnsafeBufferPointer { pf in
                zoneAccel.withUnsafeMutableBufferPointer { za in
                    plate.stepBlock(
                        pinForces: pf.baseAddress!,
                        zoneVolumeAccelerations: za.baseAddress!,
                        frameCount: frames
                    )
                }
            }
            zoneAccel.withUnsafeBufferPointer { za in
                bem.stepBlock(
                    zoneVolumeAccelerations: za.baseAddress!,
                    channelCount: 3,
                    frameCount: frames
                ) { ch, samples in
                    for s in samples {
                        #expect(s.isFinite)
                        channelEnergy[ch] += s * s
                    }
                }
            }
        }
        #expect(channelEnergy.allSatisfy { $0 > 0.0 })
        #expect(abs(channelEnergy[0] - channelEnergy[2]) > 0.0)
    }

    @Test("288 plate modes give the same radiation for sample feedback and block stepping")
    func plateFeedback() throws {
        let params = PSPPlateParamsSI(
            width_x_m: 1.48, length_y_m: 1.18, center_thickness_m: 0.0088,
            edge_thickness_m: 0.0062, density_kg_m3: 410, Ex_Pa: 12.5e9,
            Ey_Pa: 0.85e9, Gxy_Pa: 0.75e9, poisson_xy: 0.37,
            rib_stiffness_factor: 6.5, rib_mass_ratio: 0.22, bridge_mass_kg_m: 0.65,
            rim_rot_stiffness: 18_000, crown_arch_stiffness: 2.8e5, wood_loss_factor: 0.022
        )
        let pins = (0..<88).map { 0.2 + Double($0) * 0.68 / 87 }
        let plate = try #require(FEM.Plate2D(params: params, pinNormalizedX: pins, pinNormalizedY: pins,
                                             maxModalFreqHz: 22_000))
        #expect(plate.modeCount == 288)
        // Reproduce the scalar broadband interpolation, including both endpoints.
        var expected = [Double](repeating: 0, count: 4)
        let drive = pins.indices.map { cos(Double($0) * 0.17) }
        for (k, force) in drive.enumerated() {
            let x = Double(k) / Double(pins.count - 1) * 3
            let z = min(Int(x), 2)
            let fraction = x - Double(z)
            expected[z] += force * (1 - fraction)
            expected[z + 1] += force * fraction
        }
        var radiation = [Double](repeating: 0, count: 4)
        plate.stepBlock(pinForces: drive, zoneVolumeAccelerations: &radiation, frameCount: 1)
        withUnsafeBytes(of: plate.rawPointer.pointee.hf_prev_force) { bytes in
            let actual = bytes.bindMemory(to: Double.self)
            for z in 0..<4 { #expect(abs(actual[z] - 0.92 * expected[z]) < 1e-13) }
        }
        plate.reset()
        let frames = 129
        var input = [Double](repeating: 0, count: frames * pins.count)
        for i in 0..<(65 * pins.count) { input[i] = sin(Double(i) * 0.04) }
        var block = [Double](repeating: 0, count: frames * 4)
        var single = block
        plate.stepBlock(pinForces: input, zoneVolumeAccelerations: &block, frameCount: frames)
        plate.reset()
        input.withUnsafeBufferPointer { f in
            single.withUnsafeMutableBufferPointer { y in
                for i in 0..<frames {
                    psp_plate_fem_step_sample(plate.rawPointer, f.baseAddress! + i * pins.count, y.baseAddress! + i * 4)
                }
            }
        }
        let peak = block.map(abs).max() ?? 0
        #expect(peak > 0 && zip(block, single).allSatisfy { abs($0 - $1) < 1e-10 * peak })
    }

    @Test("Endpoint and mean force contact solvers advance the same modal state")
    func endpointContact() {
        var a = PSPModalString()
        a.num_modes = 9
        a.cur_si = PSPStringParamsSI(length_m: 0.65, core_diameter_m: 0.00095,
                                   linear_density_kg_m: 0.0056, tension_N: 620,
                                   youngs_modulus_Pa: 2.02e11, loss_b1_inv_s: 0.45, loss_b3_s: 3.2e-9)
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
}

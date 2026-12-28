//
//  FEMGeneralizationTests.swift
//  MUTE — Comprehensive Analytical, Passivity, Nonlinearity & Vibro-Acoustic Verification Suite for:
//         1. `FEM.Beam1D` (Cantilever Kalimba Tine, Free-Free Marimba Bar, Timoshenko, Buzz-Ring & Plate Coupling)
//         2. `FEM.AcousticDuct1D` (Stopped 1:3:5, Open-Open & Conical 1:2:3 Organ/Reed Bores, End Correction)
//         3. `FEM.Membrane2D`, `FEM.Shell2D` & `FEM.NonlinearMembraneShellBank` (Bessel Zeros, Fluid Mass Shift, Berger Pitch Glide & Exact Energy)
//         4. `FEM.VibroAcousticBody` & `FEM.SoundholeAperture` (Helmholtz 3D/Lumped Parity, Bass-Reflex Splitting, Phase & Dynamic Wah-Hole)
//
import Accelerate
import Acoustica
import Foundation
import Numerics
import PSP
import simd
import Testing

@Suite
struct FEMGeneralizationTests {

    // High-resolution Goertzel / Chirp-DTFT magnitude-squared & complex bin evaluator for accurate peak finding
    private static func dtftComplex(_ signal: Array<Float64>, freqHz: Float64, sampleRate: Float64) -> Complex128 {
        let w = 2.0 * .pi * freqHz / sampleRate
        var re = 0.0
        var im = 0.0
        for (n, x) in signal.enumerated() {
            let ang = w * Float64(n)
            re += x * cos(ang)
            im -= x * sin(ang)
        }
        return Complex128(real: re, imag: im)
    }

    private static func findSpectralPeakHz(
        _ signal: Array<Float64>,
        sampleRate: Float64,
        minHz: Float64,
        maxHz: Float64,
        coarseStepHz: Float64 = 0.5
    ) -> Float64 {
        var bestF = minHz
        var bestMag2 = -1.0
        var f = minHz
        while f <= maxHz {
            let m2 = dtftComplex(signal, freqHz: f, sampleRate: sampleRate).magnitudeSquared
            if m2 > bestMag2 {
                bestMag2 = m2
                bestF = f
            }
            f += coarseStepHz
        }
        // Fine golden/grid refinement around bestF (±coarseStepHz at 0.02 Hz resolution)
        let fineLo = max(minHz, bestF - coarseStepHz)
        let fineHi = min(maxHz, bestF + coarseStepHz)
        var ff = fineLo
        while ff <= fineHi {
            let m2 = dtftComplex(signal, freqHz: ff, sampleRate: sampleRate).magnitudeSquared
            if m2 > bestMag2 {
                bestMag2 = m2
                bestF = ff
            }
            ff += 0.02
        }
        return bestF
    }

    // MARK: - 1. 1D Structural Beams (`FEM.Beam1D`) + `ModalPortBank` + Buzz-Ring & Plate Coupling

    @Test
    func beam1DCantileverAndFreeFreeAnalyticalParity() throws {
        // 1A) Clamped-Free Kalimba Tine (spring steel: L = 65 mm, width = 4.5 mm, thickness = 0.9 mm)
        let L = 0.065
        let b = 0.0045
        let h = 0.0009
        let E = 205.0e9
        let rho = 7850.0
        let A = b * h
        let I = b * (h * h * h) / 12.0

        let tinePorts: [FEM.Beam1D.Port] = [
            .init(position: 0.96 * L, kind: .transverse), // Port 0: Thumb pluck near tip
            .init(position: 0.18 * L, kind: .transverse), // Port 1: Buzz-ring sleeve near bridge
            .init(position: 0.50 * L, kind: .slope),      // Port 2: Mid-span rotational slope port
        ]
        let tine = try #require(FEM.Beam1D(
            length: L,
            width: b,
            thickness: h,
            youngsModulus: E,
            density: rho,
            leftBC: .clamped,
            rightBC: .free,
            ports: tinePorts,
            lossFactor: 0.0008,
            elementCount: 64,
            maxModes: 8,
            maxModalFreqHz: 24_000.0
        ))

        #expect(tine.solveStatus == .ok)
        #expect(tine.rigidBodyModeCount == 0)
        #expect(tine.maxCertificateResidual < 1e-7)
        #expect(tine.modeCount >= 3)

        // Exact Euler-Bernoulli cantilever eigenvalues: β_1 L = 1.87510407, ratios 1 : 6.26689 : 17.54748
        let beta1 = 1.875104068711961
        let f1Analytical = ((beta1 * beta1) / (2.0 * .pi * L * L)) * ((E * I) / (rho * A)).squareRoot()
        let f1Err = abs(tine.eigenfrequenciesHz[0] - f1Analytical) / f1Analytical
        #expect(f1Err < 5e-3, "Cantilever f1 error \(f1Err): got \(tine.eigenfrequenciesHz[0]), expected \(f1Analytical)")

        let ratio21 = tine.eigenfrequenciesHz[1] / tine.eigenfrequenciesHz[0]
        let ratio31 = tine.eigenfrequenciesHz[2] / tine.eigenfrequenciesHz[0]
        #expect(abs(ratio21 - 6.2669) / 6.2669 < 2e-3, "Cantilever f2/f1 mismatch: \(ratio21)")
        #expect(abs(ratio31 - 17.5475) / 17.5475 < 2e-3, "Cantilever f3/f1 mismatch: \(ratio31)")

        // 1B) Free-Free Rosewood Marimba Bar (L = 0.36 m, b = 0.040 m, h = 0.020 m) — shifted solve handles 2 rigid modes cleanly
        let barL = 0.36, barB = 0.040, barH = 0.020
        let barE = 15.5e9, barRho = 820.0
        let freeBar = try #require(FEM.Beam1D(
            length: barL,
            width: barB,
            thickness: barH,
            youngsModulus: barE,
            density: barRho,
            leftBC: .free,
            rightBC: .free,
            ports: [.init(position: 0.50 * barL, kind: .transverse)],
            lossFactor: 0.004,
            elementCount: 64,
            maxModes: 6,
            maxModalFreqHz: 20_000.0
        ))

        #expect(freeBar.solveStatus == .ok)
        #expect(freeBar.rigidBodyModeCount == 2, "Free-free 1D beam must detect & filter 2 rigid-body modes, got \(freeBar.rigidBodyModeCount)")
        #expect(freeBar.modeCount >= 3)

        let betaFF1 = 4.730040744862704
        let barA = barB * barH
        let barI = barB * (barH * barH * barH) / 12.0
        let fFF1Analytical = ((betaFF1 * betaFF1) / (2.0 * .pi * barL * barL)) * ((barE * barI) / (barRho * barA)).squareRoot()
        #expect(abs(freeBar.eigenfrequenciesHz[0] - fFF1Analytical) / fFF1Analytical < 5e-3)

        let ffRatio21 = freeBar.eigenfrequenciesHz[1] / freeBar.eigenfrequenciesHz[0]
        let ffRatio31 = freeBar.eigenfrequenciesHz[2] / freeBar.eigenfrequenciesHz[0]
        #expect(abs(ffRatio21 - 2.7565) / 2.7565 < 2e-3, "Free-free f2/f1 mismatch: \(ffRatio21)")
        #expect(abs(ffRatio31 - 5.4039) / 5.4039 < 2e-3, "Free-free f3/f1 mismatch: \(ffRatio31)")

        // Timoshenko shear + rotary inertia on thick bar must physically lower flexural frequencies relative to Euler-Bernoulli
        let timoBar = try #require(FEM.Beam1D(
            length: barL,
            width: barB,
            thickness: barH,
            youngsModulus: barE,
            density: barRho,
            shearModulus: 1.2e9,
            leftBC: .free,
            rightBC: .free,
            elementCount: 64,
            maxModes: 4
        ))
        #expect(timoBar.eigenfrequenciesHz[0] < freeBar.eigenfrequenciesHz[0])
        #expect(timoBar.eigenfrequenciesHz[2] < freeBar.eigenfrequenciesHz[2] * 0.96,
                "Timoshenko shear deformation must noticeably lower higher modes of a thick rosewood bar")

        // Non-uniform undercut arch Marimba bar increases f2/f1 ratio (> 2.7565, toward 4:1 harmonic tuning!)
        let undercutBar = try #require(FEM.Beam1D(
            length: barL,
            youngsModulus: barE,
            density: barRho,
            area: { x in
                let u = (x - 0.5 * barL) / (0.32 * barL)
                let hLocal = abs(u) < 1.0 ? barH * (0.42 + 0.58 * u * u) : barH
                return barB * hLocal
            },
            inertia: { x in
                let u = (x - 0.5 * barL) / (0.32 * barL)
                let hLocal = abs(u) < 1.0 ? barH * (0.42 + 0.58 * u * u) : barH
                return barB * (hLocal * hLocal * hLocal) / 12.0
            },
            leftBC: .free,
            rightBC: .free,
            elementCount: 64,
            maxModes: 4
        ))
        let undercutRatio21 = undercutBar.eigenfrequenciesHz[1] / undercutBar.eigenfrequenciesHz[0]
        #expect(undercutRatio21 > 3.4, "Parabolic marimba undercut must raise f2/f1 ratio above 3.4 (got \(undercutRatio21))")

        // 1C) Export Kalimba tine to `ModalPortBank` + attach `ModalJunction.UnilateralContact` buzz-ring
        let fs = 48_000.0
        let bankClean = try #require(tine.makeModalPortBank(sampleRate: fs, includeAreaOutput: true))
        let bankBuzz  = try #require(tine.makeModalPortBank(sampleRate: fs, includeAreaOutput: true))
        let buzzRing = try #require(ModalJunction.UnilateralContact(
            port: 1,
            params: .init(stiffness: 1.2e7, exponent: 1.5, damping: 0.01),
            initialPenetration: -1.5e-5 // 15 µm clearance gap before buzzing
        ))

        let nFrames = 2048
        var extF = [Float64](repeating: 0.0, count: 3)
        var vClean = [Float64](repeating: 0.0, count: 3)
        var vBuzz = [Float64](repeating: 0.0, count: 3)
        var outClean = [Float64](repeating: 0.0, count: nFrames)
        var outBuzz = [Float64](repeating: 0.0, count: nFrames)
        var fContact: Float64 = 0.0
        var buzzActivated = false
        var prevTotalEnergy = Float64.infinity

        for n in 0..<nFrames {
            // Half-sine 1.2 ms thumb release pluck at tip port 0
            extF[0] = (n < 58) ? (1.8 * sin(.pi * Float64(n) / 58.0)) : 0.0
            var auxC = 0.0
            var auxB = 0.0
            bankClean.stepSampleWithExternalForces(extF, portVelocities: &vClean, auxiliaryOutputs: &auxC)
            #expect(buzzRing.step(bank: bankBuzz, externalForces: extF, outContactForces: &fContact,
                                  portVelocities: &vBuzz, auxiliaryOutputs: &auxB))
            #expect(fContact <= 0.0, "Unilateral buzz-ring contact force must never pull (> 0)")
            if fContact < -1e-4 { buzzActivated = true }
            outClean[n] = auxC
            outBuzz[n] = auxB

            if n >= 60 {
                let totE = bankBuzz.energyJoules + buzzRing.potentialEnergyJoules
                #expect(totE <= prevTotalEnergy + 1e-12, "Bank + contact energy increased during unforced ringdown")
                prevTotalEnergy = totE
            }
        }
        #expect(buzzActivated, "Kalimba buzz-ring must engage during tine oscillation")

        // Verify buzz-ring injects upper-harmonic spectral brightness during free ringdown (n >= 120, after thumb release)
        var hfClean = 0.0, hfBuzz = 0.0
        for n in 120..<nFrames {
            let dC = outClean[n] - outClean[n - 1]
            let dB = outBuzz[n] - outBuzz[n - 1]
            hfClean += dC * dC
            hfBuzz += dB * dB
        }
        #expect(hfBuzz > hfClean * 2.0, "Buzz-ring must enrich high-frequency spectral energy (hfBuzz=\(hfBuzz) vs hfClean=\(hfClean))")

        // 1D) Also verify `GeneralPlate2D.makeModalPortBank()` + `LinearPortCoupler` coupling beam <-> soundboard!
        var pParams = PSPPlateParamsSI()
        pParams.width_x_m = 0.16; pParams.length_y_m = 0.20
        pParams.center_thickness_m = 0.003; pParams.edge_thickness_m = 0.003
        pParams.density_kg_m3 = 450.0; pParams.Ex_Pa = 10.0e9; pParams.Ey_Pa = 1.0e9
        pParams.Gxy_Pa = 0.7e9; pParams.poisson_xy = 0.35; pParams.wood_loss_factor = 0.02
        let soundboard = try #require(FEM.GeneralPlate2D(
            params: pParams, nx: 8, ny: 10,
            pins: [FEM.PlatePin2D(position: SIMD2(0.08, 0.10))],
            zoneCount: 2, maxModes: 24, maxModalFreqHz: 4000.0, sampleRate: fs
        ))
        let plateBank = try #require(soundboard.makeModalPortBank(sampleRate: fs))
        let elasticBridgeTine = try #require(FEM.Beam1D(
            length: L, width: b, thickness: h, youngsModulus: E, density: rho,
            leftBC: .elastic(translationalStiffness: 5.0e5, rotationalStiffness: 200.0),
            rightBC: .free,
            ports: [.init(position: 0.0, kind: .transverse), .init(position: 0.95 * L, kind: .transverse)],
            elementCount: 32, maxModes: 8
        ))
        let tineBridgeBank = try #require(elasticBridgeTine.makeModalPortBank(sampleRate: fs))
        let coupler = try #require(ModalJunction.LinearPortCoupler(
            portA: 0, portB: 0, params: .springDamper(stiffness: 2.0e6, damping: 1.5)
        ))

        var fTine = [0.0, 2.0]
        var zOutPlate = [0.0, 0.0]
        #expect(coupler.step(bankA: tineBridgeBank, bankB: plateBank, externalForcesA: fTine, auxiliaryOutputsB: &zOutPlate))
        fTine[1] = 0.0
        for _ in 1..<256 {
            #expect(coupler.step(bankA: tineBridgeBank, bankB: plateBank, externalForcesA: fTine, auxiliaryOutputsB: &zOutPlate))
        }
        #expect(plateBank.energyJoules > 0.0, "Plucking tine must transfer energy through bridge coupler into soundboard")
    }

    // MARK: - 2. 1D Variable-Area Acoustic Ducts (`FEM.AcousticDuct1D`)

    @Test
    func acousticDuct1DOpenStoppedAndConical() throws {
        let L = 0.85
        let c0 = 343.0
        let rho0 = 1.204
        let radius = 0.022

        // 2A) Stopped cylindrical organ pipe (Gedackt: closed at x=0, ideal open at x=L) -> 1 : 3 : 5 : 7 odd harmonics!
        let stoppedPipe = try #require(FEM.AcousticDuct1D(
            length: L,
            profile: .cylindricalRadius(radius),
            leftBC: .closed,
            rightBC: .openIdeal,
            ports: [.init(position: 0.0, kind: .pressure)],
            speedOfSound: c0,
            airDensity: rho0,
            includeRadiationDamping: false,
            elementOrder: .p2,
            elementCount: 48,
            maxModes: 8
        ))
        let f1StoppedExpected = c0 / (4.0 * L)
        #expect(abs(stoppedPipe.eigenfrequenciesHz[0] - f1StoppedExpected) / f1StoppedExpected < 5e-4)
        #expect(abs(stoppedPipe.eigenfrequenciesHz[1] / stoppedPipe.eigenfrequenciesHz[0] - 3.0) < 1e-3,
                "Stopped pipe f2/f1 must be 3.0, got \(stoppedPipe.eigenfrequenciesHz[1] / stoppedPipe.eigenfrequenciesHz[0])")
        #expect(abs(stoppedPipe.eigenfrequenciesHz[2] / stoppedPipe.eigenfrequenciesHz[0] - 5.0) < 1.5e-3,
                "Stopped pipe f3/f1 must be 5.0, got \(stoppedPipe.eigenfrequenciesHz[2] / stoppedPipe.eigenfrequenciesHz[0])")
        #expect(abs(stoppedPipe.eigenfrequenciesHz[3] / stoppedPipe.eigenfrequenciesHz[0] - 7.0) < 2e-3)

        // Verify flanged open-end inertance lowers fundamental frequency to ~ c0 / (4 * (L + Δℓ))
        let stoppedFlanged = try #require(FEM.AcousticDuct1D(
            length: L,
            profile: .cylindricalRadius(radius),
            leftBC: .closed,
            rightBC: .openFlanged(radius: radius),
            speedOfSound: c0,
            airDensity: rho0,
            elementOrder: .p2,
            elementCount: 48,
            maxModes: 6
        ))
        let dL = (8.0 / (3.0 * .pi)) * radius
        let f1FlangedApprox = c0 / (4.0 * (L + dL))
        #expect(stoppedFlanged.eigenfrequenciesHz[0] < stoppedPipe.eigenfrequenciesHz[0])
        #expect(abs(stoppedFlanged.eigenfrequenciesHz[0] - f1FlangedApprox) / f1FlangedApprox < 3e-3)

        // 2B) Open-open cylindrical pipe -> 1 : 2 : 3 : 4 full harmonic series (f_n = n * c0 / (2 L))
        let openPipe = try #require(FEM.AcousticDuct1D(
            length: L,
            profile: .cylindricalRadius(radius),
            leftBC: .openIdeal,
            rightBC: .openIdeal,
            speedOfSound: c0,
            airDensity: rho0,
            includeRadiationDamping: false,
            elementOrder: .p2,
            elementCount: 48,
            maxModes: 6
        ))
        let f1OpenExpected = c0 / (2.0 * L)
        #expect(abs(openPipe.eigenfrequenciesHz[0] - f1OpenExpected) / f1OpenExpected < 5e-4)
        #expect(abs(openPipe.eigenfrequenciesHz[1] / openPipe.eigenfrequenciesHz[0] - 2.0) < 1e-3)
        #expect(abs(openPipe.eigenfrequenciesHz[2] / openPipe.eigenfrequenciesHz[0] - 3.0) < 1.5e-3)

        // 2C) Conical bore (open-open frustum AND stopped narrow-throat reed cone) -> 1 : 2 : 3 full harmonic series!
        let openCone = try #require(FEM.AcousticDuct1D(
            length: L,
            profile: .conical(throatRadius: 0.008, mouthRadius: 0.038),
            leftBC: .openIdeal,
            rightBC: .openIdeal,
            speedOfSound: c0,
            airDensity: rho0,
            includeRadiationDamping: false,
            elementOrder: .p2,
            elementCount: 48,
            maxModes: 6
        ))
        // Exact Webster analytical theorem: an open-open truncated cone of length L has identical f_n = n*c0/(2L) to cylinder!
        #expect(abs(openCone.eigenfrequenciesHz[0] - f1OpenExpected) / f1OpenExpected < 1e-3)
        #expect(abs(openCone.eigenfrequenciesHz[1] / openCone.eigenfrequenciesHz[0] - 2.0) < 1.5e-3)
        #expect(abs(openCone.eigenfrequenciesHz[2] / openCone.eigenfrequenciesHz[0] - 3.0) < 2e-3)

        // Stopped-throat conical reed pipe (tiny throat r0 << r1, closed at reed x=0, open at bell x=L) -> ~1 : 2 : 3!
        let reedCone = try #require(FEM.AcousticDuct1D(
            length: L,
            profile: .conical(throatRadius: 0.0008, mouthRadius: 0.040),
            leftBC: .closed,
            rightBC: .openIdeal,
            ports: [.init(position: 0.0, kind: .pressure)],
            speedOfSound: c0,
            airDensity: rho0,
            lossFactor: 0.003,
            elementOrder: .p2,
            elementCount: 64,
            maxModes: 6
        ))
        let coneR21 = reedCone.eigenfrequenciesHz[1] / reedCone.eigenfrequenciesHz[0]
        let coneR31 = reedCone.eigenfrequenciesHz[2] / reedCone.eigenfrequenciesHz[0]
        #expect(abs(coneR21 - 2.0) < 0.04, "Stopped conical reed bore must overblow at octave ~2.0 (got \(coneR21))")
        #expect(abs(coneR31 - 3.0) < 0.07, "Stopped conical reed bore f3/f1 must be ~3.0 (got \(coneR31))")

        // 2D) Export to `ModalPortBank` in both `.impedance` (U -> p) and `.admittance` (p -> U + ∂U/∂t)
        let boreBankImp = try #require(reedCone.makeModalPortBank(sampleRate: 48_000.0, representation: .impedance))
        let boreBankAdm = try #require(stoppedFlanged.makeModalPortBank(
            sampleRate: 48_000.0,
            ports: [.init(position: 0.05 * L, kind: .pressure)],
            representation: .admittance,
            includeOpenEndOutputs: true
        ))
        for fHz in stride(from: 40.0, through: 8_000.0, by: 137.0) {
            #expect(boreBankImp.admittanceReal(port: 0, omega: 2.0 * .pi * fHz) >= 0.0)
            #expect(boreBankAdm.admittanceReal(port: 0, omega: 2.0 * .pi * fHz) >= 0.0)
        }
    }

    // MARK: - 3. 2D Membranes, Shallow Shells & Energy-Bounded Berger Tension Pitch Glide

    @Test
    func membrane2DAndBergerNonlinearPitchGlide() throws {
        // 3A) Circular ideal drum membrane matching Bessel zeros j_{0,1}=2.4048, j_{1,1}=3.8317, j_{2,1}=5.1356
        let R = 0.16
        let T0 = 2800.0     // [N/m]
        let mu0 = 0.26      // [kg/m²] Mylar drumhead
        let diskMesh = Geometry2D.Triangulation.disk(radius: R, radialRings: 22, angularSegments: 72)

        let vacDrum = try #require(FEM.Membrane2D(
            mesh: diskMesh,
            tensionX: T0,
            arealDensity: mu0,
            rimCondition: { _ in .fixed },
            fluidLoading: .none,
            pins: [SIMD2(0.05, 0.02)],
            zoneCount: 4,
            lossFactor: 0.002,
            maxModes: 12
        ))
        #expect(vacDrum.solveStatus == .ok)
        #expect(vacDrum.modeCount >= 6)

        let cWave = (T0 / mu0).squareRoot()
        let f01Exact = (2.4048255577 / (2.0 * .pi * R)) * cWave
        let f11Exact = (3.8317059702 / (2.0 * .pi * R)) * cWave
        let f21Exact = (5.1356223018 / (2.0 * .pi * R)) * cWave
        let f02Exact = (5.5200781103 / (2.0 * .pi * R)) * cWave

        // Modes in vacuum: [0]=(0,1), [1,2]=(1,1) doublet, [3,4]=(2,1) doublet, [5]=(0,2)
        let f01Vac = vacDrum.eigenfrequenciesHz[0]
        let f11Vac = 0.5 * (vacDrum.eigenfrequenciesHz[1] + vacDrum.eigenfrequenciesHz[2])
        let f21Vac = 0.5 * (vacDrum.eigenfrequenciesHz[3] + vacDrum.eigenfrequenciesHz[4])
        let f02Vac = vacDrum.eigenfrequenciesHz[5]

        #expect(abs(f01Vac - f01Exact) / f01Exact < 6e-3, "Drum (0,1) Bessel error: got \(f01Vac) vs \(f01Exact)")
        #expect(abs(f11Vac - f11Exact) / f11Exact < 8e-3, "Drum (1,1) Bessel error: got \(f11Vac) vs \(f11Exact)")
        #expect(abs(f21Vac - f21Exact) / f21Exact < 1.2e-2, "Drum (2,1) Bessel error: got \(f21Vac) vs \(f21Exact)")
        #expect(abs(f02Vac - f02Exact) / f02Exact < 1.5e-2, "Drum (0,2) Bessel error: got \(f02Vac) vs \(f02Exact)")

        // 3B) Potential-flow air mass loading lowers frequencies AND shifts f_{11}/f_{01} ratio upward!
        let airMesh = Geometry2D.Triangulation.disk(radius: R, radialRings: 10, angularSegments: 36)
        let vacCoarse = try #require(FEM.Membrane2D(
            mesh: airMesh, tensionX: T0, arealDensity: mu0, fluidLoading: .none, maxModes: 8
        ))
        let airLoaded = try #require(FEM.Membrane2D(
            mesh: airMesh,
            tensionX: T0,
            arealDensity: mu0,
            fluidLoading: .potentialFlowBaffled(airDensity: 1.204, speedOfSound: 343.0, sides: 2),
            pins: [SIMD2(0.05, 0.02)],
            maxModes: 8
        ))
        #expect(airLoaded.eigenfrequenciesHz[0] < vacCoarse.eigenfrequenciesHz[0] * 0.88,
                "Air added mass must substantially lower thin drumhead fundamental (\(airLoaded.eigenfrequenciesHz[0]) vs \(vacCoarse.eigenfrequenciesHz[0]))")
        let vacRatio11_01 = vacCoarse.eigenfrequenciesHz[1] / vacCoarse.eigenfrequenciesHz[0]
        let airRatio11_01 = airLoaded.eigenfrequenciesHz[1] / airLoaded.eigenfrequenciesHz[0]
        #expect(airRatio11_01 > vacRatio11_01 + 0.05,
                "Fluid mass loading must increase f_11/f_01 ratio (\(airRatio11_01) vs vac \(vacRatio11_01))")

        // Verify `ModalPortBank` export on `Membrane2D` + anisotropic hexagonal Erhu python skin with eccentric bridge mass
        let memBank = try #require(airLoaded.makeModalPortBank(sampleRate: 48_000.0))
        #expect(memBank.admittanceReal(port: 0, omega: 2.0 * .pi * airLoaded.eigenfrequenciesHz[0]) > 0.0)

        let hexMesh = Geometry2D.Triangulation.disk(radius: 0.044, radialRings: 6, angularSegments: 6)
        let erhuBare = try #require(FEM.Membrane2D(
            mesh: hexMesh, tensionX: 1100.0, tensionY: 850.0, tensionXY: 120.0, arealDensity: 0.42,
            bending: .init(thickness: 0.00055, youngsModulusX: 1.4e9, youngsModulusY: 0.7e9),
            pins: [SIMD2(0.008, 0.0)], maxModes: 8
        ))
        let erhuWithBridge = try #require(FEM.Membrane2D(
            mesh: hexMesh, tensionX: 1100.0, tensionY: 850.0, tensionXY: 120.0, arealDensity: 0.42,
            bending: .init(thickness: 0.00055, youngsModulusX: 1.4e9, youngsModulusY: 0.7e9),
            massLoadings: [.point(position: SIMD2(0.008, 0.0), mass: 0.0022)],
            pins: [SIMD2(0.008, 0.0)], maxModes: 8
        ))
        #expect(erhuWithBridge.eigenfrequenciesHz[0] < erhuBare.eigenfrequenciesHz[0] * 0.92,
                "Eccentric Erhu bridge mass must lower hexagonal python-skin fundamental")

        // 3C) Shallow Curved Dome / Cymbal (`FEM.Shell2D`) + Nonlinear Berger Pitch Glide & Exact Energy Conservation
        let shellMesh = Geometry2D.Triangulation.disk(radius: 0.15, radialRings: 7, angularSegments: 24)
        let flatShell = try #require(FEM.Shell2D(
            mesh: shellMesh, thickness: 0.0011, youngsModulus: 110.0e9, poissonRatio: 0.34, density: 8600.0,
            curvatureX: 0.0, rimCondition: { _ in .fixed }, pins: [SIMD2(0.03, 0.01)], lossFactor: 0.0, maxModes: 16
        ))
        let domedShell = try #require(FEM.Shell2D(
            mesh: shellMesh, thickness: 0.0011, youngsModulus: 110.0e9, poissonRatio: 0.34, density: 8600.0,
            curvatureX: 1.2, rimCondition: { _ in .fixed }, pins: [SIMD2(0.03, 0.01)], lossFactor: 0.0, maxModes: 16
        ))
        #expect(domedShell.eigenfrequenciesHz[0] > flatShell.eigenfrequenciesHz[0] * 1.15,
                "Shallow dome curvature κ > 0 must raise shell stiffness (\(domedShell.eigenfrequenciesHz[0]) vs flat \(flatShell.eigenfrequenciesHz[0]))")

        // Verify machine-precision discrete Hamiltonian conservation on lossless Berger nonlinear shell!
        let fs = 48_000.0
        let losslessNL = try #require(domedShell.makeNonlinearBank(sampleRate: fs, bergerScale: 2.0))
        var strikeForce: Float64 = 180.0
        var zeroForce: Float64 = 0.0
        var zOut = [Float64](repeating: 0.0, count: domedShell.zoneCount)
        losslessNL.stepSample(portForces: &strikeForce, zoneVolumeAccelerations: &zOut)
        let e0 = losslessNL.energyJoules
        #expect(e0 > 1e-4)

        var maxRelEnergyDrift = 0.0
        for _ in 1..<4096 {
            losslessNL.stepSample(portForces: &zeroForce, zoneVolumeAccelerations: &zOut)
            let eNow = losslessNL.energyJoules
            maxRelEnergyDrift = max(maxRelEnergyDrift, abs(eNow - e0) / e0)
        }
        #expect(maxRelEnergyDrift < 1e-12,
                "Lossless SAV Berger integrator must conserve total energy to machine precision, drift=\(maxRelEnergyDrift)")

        // Verify upward pitch glide on hard-struck damped drumhead (early attack pitch > late decayed tail pitch!)
        let glideDrum = try #require(FEM.Membrane2D(
            mesh: airMesh,
            tensionX: 1200.0,
            arealDensity: 0.30,
            rimCondition: { _ in .fixed },
            pins: [SIMD2(0.0, 0.0)], // Center strike excites axisymmetric modes strongly
            zoneCount: 1,
            lossFactor: 0.04,
            maxModes: 10
        ))
        let nlDrum = try #require(glideDrum.makeNonlinearBank(sampleRate: fs, bergerAlpha: 6.0e7))

        let totalSamples = 20_480
        var drumAudio = [Float64](repeating: 0.0, count: totalSamples)
        var prevE = Float64.infinity
        for n in 0..<totalSamples {
            var fIn: Float64 = (n < 36) ? (320.0 * sin(.pi * Float64(n) / 36.0)) : 0.0
            var zAcc: Float64 = 0.0
            nlDrum.stepSample(portForces: &fIn, zoneVolumeAccelerations: &zAcc)
            drumAudio[n] = zAcc
            #expect(zAcc.isFinite)
            if n >= 40 {
                let curE = nlDrum.energyJoules
                #expect(curE <= prevE + 1e-12, "Damped Berger nonlinear energy must decrease monotonically")
                prevE = curE
            }
        }

        let fLin0 = glideDrum.eigenfrequenciesHz[0]
        let attackWindow = Array(drumAudio[64..<2048])
        let tailWindow   = Array(drumAudio[14_000..<20_000])
        let fAttack = Self.findSpectralPeakHz(attackWindow, sampleRate: fs, minHz: fLin0 * 0.85, maxHz: fLin0 * 1.80)
        let fTail   = Self.findSpectralPeakHz(tailWindow,   sampleRate: fs, minHz: fLin0 * 0.85, maxHz: fLin0 * 1.50)

        #expect(fAttack > fTail + 8.0,
                "Hard Berger drum strike must produce upward attack pitch glide (fAttack=\(fAttack) Hz > fTail=\(fTail) Hz, fLin=\(fLin0) Hz)")
        #expect(abs(fTail - fLin0) / fLin0 < 0.03,
                "Decayed tail pitch (\(fTail) Hz) must relax back to linear fundamental (\(fLin0) Hz)")
    }

    // MARK: - 4. Coupled Vibro-Acoustic Body: Helmholtz, Bass-Reflex Splitting & Dynamic Wah-Hole

    @Test
    func vibroAcousticBodyHelmholtzBassReflexSplittingAndDynamicWahHole() throws {
        let fs = 48_000.0
        let c0 = 343.0
        let rho0 = 1.204

        // 4A) Rigid-wall cavity (V_0 = 0.015 m³, circular hole a = 0.045 m, neck t = 0.003 m)
        //     Verify < 2% Helmholtz accuracy on BOTH lumped compliance AND 3D TetrahedralMesh FEM!
        let lx = 0.30, ly = 0.25, lz = 0.20
        let v0 = lx * ly * lz // 0.015 m³
        let holeRadius = 0.045
        let holeNeck = 0.003
        let soundhole = FEM.SoundholeAperture(
            position: SIMD3(0.5 * lx, 0.5 * ly, lz),
            radius: holeRadius,
            neckThickness: holeNeck,
            flangeFactor: FEM.SoundholeAperture.flangedBothSidesFactor,
            initialOpening: 1.0,
            qualityFactor: 45.0
        )
        let fHelmExpected = soundhole.helmholtzFrequencyHz(cavityVolume: v0, speedOfSound: c0, opening: 1.0)

        let tetMesh = Geometry3D.TetrahedralMesh.box(min: .zero, max: SIMD3(lx, ly, lz), nx: 6, ny: 5, nz: 4)
        #expect(abs(tetMesh.totalVolume - v0) < 1e-12)

        for use3DMesh in [false, true] {
            let cavSpec: FEM.VibroAcousticBody.CavitySpec = use3DMesh
                ? .tetrahedralMesh(mesh: tetMesh, maxModes: 6, maxModalFreqHz: 2500.0, lossFactor: 0.005, helmholtzDampingHz: 0.2)
                : .lumped(volume: v0, dampingHz: 0.2)

            let rigidBody = try #require(FEM.VibroAcousticBody(
                sampleRate: fs,
                walls: [],
                cavity: cavSpec,
                apertures: [soundhole],
                airDensity: rho0,
                speedOfSound: c0
            ))
            if use3DMesh {
                #expect(rigidBody.cavityModeCount >= 4)
                #expect(rigidBody.cavityEigenfrequenciesHz[0] == 0.0)
                // First standing wave along longest dimension lx = 0.30 m is c0 / (2 * lx) = 571.7 Hz
                let f100Expected = c0 / (2.0 * lx)
                #expect(abs(rigidBody.cavityEigenfrequenciesHz[1] - f100Expected) / f100Expected < 0.05)
            }

            let irLen = 16_384
            var apOut = [Float64](repeating: 0.0, count: irLen)
            for n in 0..<irLen {
                var pExt: Float64 = (n == 0) ? 100.0 : 0.0
                var uDot: Float64 = 0.0
                rigidBody.stepSample(apertureExternalPressures: &pExt, apertureVolumeAccelerations: &uDot)
                apOut[n] = uDot
            }
            let fMeasured = Self.findSpectralPeakHz(apOut, sampleRate: fs, minHz: fHelmExpected * 0.8, maxHz: fHelmExpected * 1.2)
            let relErr = abs(fMeasured - fHelmExpected) / fHelmExpected
            #expect(relErr < 0.02, "Rigid cavity (3D=\(use3DMesh)) f_H error \(relErr): got \(fMeasured) Hz vs analytical \(fHelmExpected) Hz")
        }

        // 4B) Coupled Flexible Top Plate + Air Cavity + Soundhole: Two-Peak Bass-Reflex Splitting & Phase Opposition!
        let fPlateUnbacked = 122.0
        let omPlate = 2.0 * .pi * fPlateUnbacked
        let sigPlate = 0.012 * omPlate
        let effectiveAreaWeight: Float64 = 0.095 // [m² * kg^-0.5] (realistic light spruce guitar/kalimba top plate)
        let pinPhi: Float64 = 1.15               // [kg^-0.5]

        let topWall = FEM.VibroAcousticBody.StructuralWall(
            omega: [omPlate],
            sigma: [sigPlate],
            portCount: 1,
            portToMode: [pinPhi],
            zoneCount: 1,
            modeToZoneArea: [effectiveAreaWeight],
            zoneCenters: [SIMD3(0.5 * lx, 0.35 * ly, lz)],
            cavityBacked: true
        )
        let guitarHole = FEM.SoundholeAperture(
            position: SIMD3(0.5 * lx, 0.70 * ly, lz),
            radius: 0.044,
            neckThickness: 0.0028,
            flangeFactor: FEM.SoundholeAperture.flangedBothSidesFactor,
            initialOpening: 1.0,
            qualityFactor: 35.0
        )
        let fH = guitarHole.helmholtzFrequencyHz(cavityVolume: v0, speedOfSound: c0, opening: 1.0) // ~118 Hz

        let coupledBody = try #require(FEM.VibroAcousticBody(
            sampleRate: fs,
            walls: [topWall],
            cavity: .tetrahedralMesh(mesh: tetMesh, maxModes: 6, lossFactor: 0.006, helmholtzDampingHz: 0.3),
            apertures: [guitarHole],
            airDensity: rho0,
            speedOfSound: c0,
            apertureSmoothingSeconds: 0.002
        ))

        let irLen = 24_576
        var plateIR = [Float64](repeating: 0.0, count: irLen)
        var holeIR  = [Float64](repeating: 0.0, count: irLen)
        var pinVel: Float64 = 0.0

        for n in 0..<irLen {
            var fPin: Float64 = (n == 0) ? 10.0 : 0.0
            var uDotPlate: Float64 = 0.0
            var uDotHole: Float64 = 0.0
            coupledBody.stepSample(
                portForces: &fPin,
                portVelocities: &pinVel,
                structuralZoneVolumeAccelerations: &uDotPlate,
                apertureVolumeAccelerations: &uDotHole
            )
            plateIR[n] = uDotPlate
            holeIR[n]  = uDotHole
        }
        let totalIR = zip(plateIR, holeIR).map(+)

        let minUncoupled = min(fPlateUnbacked, fH)
        let maxUncoupled = max(fPlateUnbacked, fH)
        let fMinus = Self.findSpectralPeakHz(plateIR, sampleRate: fs, minHz: 45.0, maxHz: minUncoupled - 3.0)
        let fPlus  = Self.findSpectralPeakHz(plateIR, sampleRate: fs, minHz: maxUncoupled + 3.0, maxHz: 260.0)

        // Verify both split peaks are genuine local maxima above the valley at minUncoupled..maxUncoupled
        let magMinus = Self.dtftComplex(plateIR, freqHz: fMinus, sampleRate: fs).magnitude
        let magPlus  = Self.dtftComplex(plateIR, freqHz: fPlus,  sampleRate: fs).magnitude
        let magMid   = Self.dtftComplex(plateIR, freqHz: 0.5 * (fPlateUnbacked + fH), sampleRate: fs).magnitude

        #expect(fMinus < minUncoupled - 5.0, "Lower bass-reflex peak f_- (\(fMinus) Hz) must lie below min(f_p, f_H)=\(minUncoupled) Hz")
        #expect(fPlus  > maxUncoupled + 5.0, "Upper bass-reflex peak f_+ (\(fPlus) Hz) must lie above max(f_p, f_H)=\(maxUncoupled) Hz")
        #expect(magMinus > magMid * 2.5 && magPlus > magMid * 2.5,
                "Split peaks must stand cleanly above inter-resonance notch (mag-=\(magMinus), mid=\(magMid), mag+=\(magPlus))")

        // Verify exact phase opposition below f_- (monopole cancellation) & constructive reinforcement at f_+!
        let pLow = Self.dtftComplex(plateIR, freqHz: 35.0, sampleRate: fs)
        let hLow = Self.dtftComplex(holeIR,  freqHz: 35.0, sampleRate: fs)
        let crossLow = pLow.real * hLow.real + pLow.imag * hLow.imag
        let totLowMag = Self.dtftComplex(totalIR, freqHz: 35.0, sampleRate: fs).magnitude
        #expect(crossLow < 0.0 && totLowMag < pLow.magnitude * 0.65,
                "Below f_H, soundhole and top plate must radiate out of phase (dipole cancellation)")

        let pHigh = Self.dtftComplex(plateIR, freqHz: fPlus, sampleRate: fs)
        let hHigh = Self.dtftComplex(holeIR,  freqHz: fPlus, sampleRate: fs)
        let crossHigh = pHigh.real * hHigh.real + pHigh.imag * hHigh.imag
        let totHighMag = Self.dtftComplex(totalIR, freqHz: fPlus, sampleRate: fs).magnitude
        #expect(crossHigh > 0.0 && totHighMag > pHigh.magnitude * 1.15,
                "At upper coupled peak f_+, soundhole and top plate must radiate constructively in phase")

        // 4C) Sealed Cavity Stiffening (`alpha = 0`) + Dynamic Real-Time Wah-Hole Modulation (`1.0 -> 0.2 -> 0.0 -> 1.0`)
        coupledBody.reset()
        coupledBody.setApertureOpeningImmediate(0.0, index: 0)
        var sealedPlateIR = [Float64](repeating: 0.0, count: 16_384)
        var maxSealedHoleAcc = 0.0
        for n in 0..<16_384 {
            var fPin: Float64 = (n == 0) ? 10.0 : 0.0
            var uP = 0.0, uH = 0.0
            coupledBody.stepSample(portForces: &fPin, structuralZoneVolumeAccelerations: &uP, apertureVolumeAccelerations: &uH)
            sealedPlateIR[n] = uP
            maxSealedHoleAcc = max(maxSealedHoleAcc, abs(uH))
        }
        let fSealed = Self.findSpectralPeakHz(sealedPlateIR, sampleRate: fs, minHz: 80.0, maxHz: 260.0)
        let expectedSealedSq = omPlate * omPlate + (effectiveAreaWeight * effectiveAreaWeight) / coupledBody.cavityCompliance
        let fSealedExpected = expectedSealedSq.squareRoot() / (2.0 * .pi)
        #expect(maxSealedHoleAcc == 0.0, "Sealed soundhole (alpha=0) must emit identically zero aperture volume acceleration")
        #expect(fSealed > fPlateUnbacked + 8.0, "Sealed cavity air spring must stiffen top plate (\(fSealed) Hz > \(fPlateUnbacked) Hz)")
        #expect(abs(fSealed - fSealedExpected) / fSealedExpected < 0.015,
                "Sealed plate frequency \(fSealed) Hz must match analytical air-stiffened frequency \(fSealedExpected) Hz")

        // Real-time continuous modulation `1.0 -> 0.2 -> 0.0 -> 1.0` during active multi-harmonic bridge drive
        coupledBody.reset()
        coupledBody.setApertureOpeningImmediate(1.0, index: 0)
        let modFrames = 12_000
        var modTotalOut = [Float64](repeating: 0.0, count: modFrames)
        for n in 0..<modFrames {
            if n == 2_500 { coupledBody.setApertureOpening(0.2, index: 0) }
            if n == 5_500 { coupledBody.setApertureOpening(0.0, index: 0) }
            if n == 8_500 { coupledBody.setApertureOpening(1.0, index: 0) }

            let t = Float64(n) / fs
            var fDrive = 2.5 * sin(2.0 * .pi * 110.0 * t) + 1.2 * sin(2.0 * .pi * 165.0 * t)
            var uP = 0.0, uH = 0.0
            coupledBody.stepSample(portForces: &fDrive, structuralZoneVolumeAccelerations: &uP, apertureVolumeAccelerations: &uH)
            #expect(uP.isFinite && uH.isFinite)
            modTotalOut[n] = uP + uH
        }

        // Verify zero click / discontinuity across all 3 real-time aperture transitions
        let steadySlope = (500..<2_400).map { abs(modTotalOut[$0] - modTotalOut[$0 - 1]) }.max() ?? 1e-6
        let allMaxSlope = (500..<modFrames).map { abs(modTotalOut[$0] - modTotalOut[$0 - 1]) }.max() ?? 0.0
        #expect(steadySlope > 0.0 && allMaxSlope < steadySlope * 4.5 + 1e-4,
                "Dynamic soundhole modulation produced click/spike: maxSlope=\(allMaxSlope) vs steadySlope=\(steadySlope)")
        #expect(coupledBody.energyJoules.isFinite && coupledBody.energyJoules < 100.0)

        // Also verify `StructuralWall.fromMembrane` + `stepBlock` parity on a ported drum body
        let drumMesh = Geometry2D.Triangulation.disk(radius: 0.14, radialRings: 6, angularSegments: 24)
        let drumHead = try #require(FEM.Membrane2D(
            mesh: drumMesh, tensionX: 1600.0, arealDensity: 0.28, pins: [.zero], zoneCount: 2, maxModes: 8
        ))
        let portedDrum = try #require(FEM.VibroAcousticBody(
            sampleRate: fs,
            walls: [.fromMembrane(drumHead, planeZ: 0.25)],
            cavity: .lumped(volume: 0.015),
            apertures: [FEM.SoundholeAperture(position: .zero, radius: 0.035, neckThickness: 0.002)]
        ))
        var blkForces = [Float64](repeating: 0.0, count: 64); blkForces[0] = 5.0
        var blkZ = [Float64](repeating: 0.0, count: 64 * 2)
        var blkA = [Float64](repeating: 0.0, count: 64)
        portedDrum.stepBlock(portForces: blkForces, structuralZoneVolumeAccelerations: &blkZ,
                             apertureVolumeAccelerations: &blkA, frameCount: 64)
        #expect(blkZ.allSatisfy(\.isFinite) && blkA.allSatisfy(\.isFinite) && portedDrum.energyJoules > 0.0)
    }

    @Test
    func generalPlateConsistentObliqueRimGLIntegralAndLocalPinSpanContinuum() throws {
        let lx = 1.48, ly = 1.95
        // Tapered oblique wing planform: full length (~0.98 * ly) on bass side (x <= 0.45),
        // tapering linearly along a ~28° bentside down to ~0.48 * ly at treble bout (x = 1.35).
        let planform = FEM.PlatePlanform.custom(width: lx, length: ly) { pt in
            guard pt.x > 0.01 && pt.x < lx - 0.01 && pt.y > 0.01 else { return false }
            let t = min(max((pt.x - 0.45) / (lx - 0.45), 0.0), 1.0)
            let yTop = (0.98 - 0.50 * t) * ly
            return pt.y < yTop
        }
        let pins = [
            FEM.PlatePin2D(position: SIMD2(0.28, 0.70)), // Bass spine: local Y-span ≈ 0.97 * ly
            FEM.PlatePin2D(position: SIMD2(1.32, 0.45)), // Narrow treble bout: local Y-span ≈ 0.50 * ly
        ]

        func makeWing(kRim: Float64) throws -> FEM.GeneralPlate2D {
            let si = PSPPlateParamsSI(
                width_x_m: lx,
                length_y_m: ly,
                center_thickness_m: 0.0085,
                edge_thickness_m: 0.0085,
                density_kg_m3: 410.0,
                Ex_Pa: 11.5e9,
                Ey_Pa: 0.85e9,
                Gxy_Pa: 0.72e9,
                poisson_xy: 0.36,
                rib_stiffness_factor: 8.0,
                rib_mass_ratio: 0.22,
                bridge_mass_kg_m: 0.0,
                rim_rot_stiffness: kRim,
                crown_arch_stiffness: 0.0,
                wood_loss_factor: 0.015
            )
            return try #require(FEM.GeneralPlate2D(
                params: si,
                planform: planform,
                nx: 14,
                ny: 14,
                pins: pins,
                zoneCount: 8,
                maxModes: 24,
                maxModalFreqHz: 1800.0
            ))
        }

        let wingHinged = try makeWing(kRim: 0.0)
        let wingMedium = try makeWing(kRim: 1200.0)
        let wingClamped = try makeWing(kRim: 80_000.0)

        let fHinged = wingHinged.eigenfrequenciesHz
        let fMedium = wingMedium.eigenfrequenciesHz
        let fClamped = wingClamped.eigenfrequenciesHz
        #expect(fHinged.count >= 6 && fMedium.count >= 6 && fClamped.count >= 6)
        for m in 0..<6 {
            #expect(fHinged[m] < fMedium[m] && fMedium[m] < fClamped[m],
                    "Consistent 4-pt GL oblique rim integral must stiffen mode \(m): \(fHinged[m]) < \(fMedium[m]) < \(fClamped[m])")
        }

        // Uniform plate thickness isolates exact per-pin local Y-span scaling in PlateContinuum (Z = 8):
        let cont = try #require(FEM.PlateContinuum(plate: wingMedium))
        let L = cont.poleCount
        #expect(L == 8)
        let areas = cont.zoneArea
        let bassAreaSq = areas[0..<L].map { $0 * $0 }.reduce(0.0, +)
        let trebleAreaSq = areas[L..<(2 * L)].map { $0 * $0 }.reduce(0.0, +)
        #expect(trebleAreaSq < 0.72 * bassAreaSq,
                "Narrow treble bout pin must have smaller continuum radiation area^2 than wide bass pin: treble=\(trebleAreaSq) vs bass=\(bassAreaSq)")
    }

    @Test
    func cSolveEigsDispatchStatusContractsAndDegenerateChainPencils() throws {
        FEM.installKSPHooks()

        let starts6: [Int] = [0, 2, 3, 4, 5, 6, 7]
        let rows6: [Int32] = [0, 1, 1, 2, 3, 4, 5]
        let kValid: [Double] = [2.0, -1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        let kIndef: [Double] = [-2.0, -1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        let kIndefPosDiag: [Double] = [1.0, -2.0, 1.0, 3.0, 4.0, 5.0, 6.0]
        let kIllCond: [Double] = [1.0 + 1.0e-13, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        let mUnit: [Double] = [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        let mZero: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        var lam6 = [Double](repeating: 0.0, count: 6)
        var vec6 = [Double](repeating: 0.0, count: 36)
        var res6 = [Double](repeating: 0.0, count: 6)

        // Case 1: Valid 6x6 SPD solve (`count == n == 6`) -> 6 modes, `PSP_EIGS_OK`
        var status1 = PSP_EIGS_INVALID_ARGUMENT
        let c1 = psp_general_plate_solve_eigs(
            6, starts6, rows6, kValid, mUnit, 6, .infinity, 0.0, 1.0e-9, 1.0e-6,
            &lam6, &vec6, &res6, &status1
        )
        #expect(c1 == 6 && status1 == PSP_EIGS_OK)
        #expect(abs(lam6[0] - 1.0) < 1e-11 && abs(lam6[1] - 3.0) < 1e-11 && abs(lam6[5] - 6.0) < 1e-11)

        // Case 2: Indefinite stiffness (`shift == 0`, strict SPD required) -> 0 modes, `PSP_EIGS_FACTORIZATION_FAILED`
        var status2 = PSP_EIGS_OK
        let c2 = psp_general_plate_solve_eigs(
            6, starts6, rows6, kIndef, mUnit, 6, .infinity, 0.0, 1.0e-9, 1.0e-6,
            &lam6, &vec6, &res6, &status2
        )
        #expect(c2 == 0 && status2 == PSP_EIGS_FACTORIZATION_FAILED)

        var status2b = PSP_EIGS_OK
        let c2b = psp_general_plate_solve_eigs(
            6, starts6, rows6, kIndefPosDiag, mUnit, 6, .infinity, 0.0, 1.0e-9, 1.0e-6,
            &lam6, &vec6, &res6, &status2b
        )
        #expect(c2b == 0 && status2b == PSP_EIGS_FACTORIZATION_FAILED)

        // Case 3: Zero / rank-deficient mass -> 0 modes, `PSP_EIGS_NOT_CONVERGED`
        var status3 = PSP_EIGS_OK
        let c3 = psp_general_plate_solve_eigs(
            6, starts6, rows6, kValid, mZero, 6, .infinity, 0.0, 1.0e-9, 1.0e-6,
            &lam6, &vec6, &res6, &status3
        )
        #expect(c3 == 0 && status3 == PSP_EIGS_NOT_CONVERGED)

        let mRankDef: [Double] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        var status3b = PSP_EIGS_OK
        let c3b = psp_general_plate_solve_eigs(
            6, starts6, rows6, kValid, mRankDef, 6, .infinity, 0.0, 1.0e-9, 1.0e-6,
            &lam6, &vec6, &res6, &status3b
        )
        #expect(c3b == 0 && status3b == PSP_EIGS_NOT_CONVERGED)

        // Case 4: Severely ill-conditioned SPD (`cond ~ 2e13`, `cert_tol = 1e-6`) -> 0 modes, `PSP_EIGS_VERIFICATION_FAILED`
        var status4 = PSP_EIGS_OK
        let c4 = psp_general_plate_solve_eigs(
            6, starts6, rows6, kIllCond, mUnit, 2, .infinity, 0.0, 1.0e-9, 1.0e-6,
            &lam6, &vec6, &res6, &status4
        )
        #expect(c4 == 0 && status4 == PSP_EIGS_VERIFICATION_FAILED)

        // Invalid argument check
        var statusInv = PSP_EIGS_OK
        let cInv = psp_general_plate_solve_eigs(
            6, nil, rows6, kValid, mUnit, 2, .infinity, 0.0, 1.0e-9, 1.0e-6,
            &lam6, &vec6, &res6, &statusInv
        )
        #expect(cInv == 0 && statusInv == PSP_EIGS_INVALID_ARGUMENT)

        // Large `ChainPencil` benchmarks: `(order: 1500, copies: 1)` & `(order: 700, copies: 2)` -> `288` modes!
        func verifyChainPencil(order: Int, copies: Int, wantModes: Int) throws {
            let totalN = order * copies
            var cs = [Int](repeating: 0, count: totalN + 1)
            var ri: [Int32] = []
            var kv: [Double] = []
            var mv: [Double] = []
            ri.reserveCapacity(2 * totalN)
            kv.reserveCapacity(2 * totalN)
            mv.reserveCapacity(2 * totalN)

            let mScale = 1.25
            for cp in 0..<copies {
                let base = cp * order
                for i in 0..<order {
                    let col = base + i
                    cs[col] = ri.count
                    ri.append(Int32(col))
                    kv.append(2.0)
                    mv.append(mScale)
                    if i + 1 < order {
                        ri.append(Int32(col + 1))
                        kv.append(-1.0)
                        mv.append(0.0)
                    }
                }
            }
            cs[totalN] = ri.count

            var exact: [Double] = []
            exact.reserveCapacity(totalN)
            for j in 1...order {
                let s = Darwin.sin(0.5 * Double(j) * .pi / Double(order + 1))
                let lam = (4.0 * s * s) / mScale
                for _ in 0..<copies { exact.append(lam) }
            }
            exact.sort()

            var lamOut = [Double](repeating: 0.0, count: wantModes)
            var vecOut = [Double](repeating: 0.0, count: totalN * wantModes)
            var resOut = [Double](repeating: 0.0, count: wantModes)
            var st = PSP_EIGS_INVALID_ARGUMENT
            let got = psp_general_plate_solve_eigs(
                Int32(totalN), cs, ri, kv, mv, Int32(wantModes), .infinity,
                0.0, 1.0e-9, 1.0e-6, &lamOut, &vecOut, &resOut, &st
            )
            try #require(got == Int32(wantModes) && st == PSP_EIGS_OK)

            var maxRelEig = 0.0
            var maxRes = 0.0
            for m in 0..<wantModes {
                let rel = abs(lamOut[m] - exact[m]) / exact[m]
                if rel > maxRelEig { maxRelEig = rel }
                if resOut[m] > maxRes { maxRes = resOut[m] }
            }
            #expect(maxRelEig < 1e-9, "Chain(\(order)x\(copies)) maxRelEig=\(maxRelEig)")
            #expect(maxRes < 1e-7, "Chain(\(order)x\(copies)) maxRes=\(maxRes)")

            // Check M-Gram error: `Phi^T (mScale * I) Phi - I`
            var gram = [Double](repeating: 0.0, count: wantModes * wantModes)
            cblas_dgemm(
                CblasColMajor, CblasTrans, CblasNoTrans,
                __LAPACK_int(wantModes), __LAPACK_int(wantModes), __LAPACK_int(totalN),
                mScale, vecOut, __LAPACK_int(totalN), vecOut, __LAPACK_int(totalN),
                0.0, &gram, __LAPACK_int(wantModes)
            )
            var maxGramErr = 0.0
            for j in 0..<wantModes {
                for i in 0..<wantModes {
                    let target = (i == j) ? 1.0 : 0.0
                    let err = abs(gram[j * wantModes + i] - target)
                    if err > maxGramErr { maxGramErr = err }
                }
            }
            #expect(maxGramErr < 1e-10, "Chain(\(order)x\(copies)) M-Gram error=\(maxGramErr)")
        }

        try verifyChainPencil(order: 1500, copies: 1, wantModes: 288)
        try verifyChainPencil(order: 700, copies: 2, wantModes: 288)
    }
}

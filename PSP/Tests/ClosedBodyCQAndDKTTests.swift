//
//  ClosedBodyCQAndDKTTests.swift
//  MUTE — Verification for Closed-Body 3D Multi-RHS CQ-BEM + Surface Density Cache
//         and Orthotropic DKT Plate (`FEM.Membrane2D`) Slope Ports & 1D Stiffeners.
//
import Foundation
import Numerics
import Testing
import simd
import PSP

@Suite("Closed-Body CQ-BEM & DKT Slope/Stiffener Tests")
struct ClosedBodyCQAndDKTTests {

    @Test("Closed-Body CQ-BEM: Pulsating sphere matches analytical monopole, polar patterns & proximity effect")
    func pulsatingSphereAnalyticalAndProximity() throws {
        let radius = 0.08
        let rho0 = 1.204
        let c0 = 343.0
        let fs = 16_000.0
        let firLen = 128

        let sphere = Geometry3D.Mesh.sphere(radius: radius, subdivisions: 2, equalArea: true) // 320 tris
        let totalArea = sphere.triangles.reduce(0.0) { acc, tri in
            acc + 0.5 * simd.length(simd.cross(tri.v1 - tri.v0, tri.v2 - tri.v0))
        }
        // Unit volume acceleration Q_dot = 1 m^3/s^2 => uniform normal acceleration psi = 1 / S
        let unitAccelMode = Array<Float64>(repeating: 1.0 / totalArea, count: sphere.triangles.count)

        let boundary = BEM.PreparedBoundary3D(mesh: sphere, solver: .gmres)
        let solved = try boundary.solveClosedBodyCQ(
            accelerationModes: [unitAccelMode],
            sampleRate: fs,
            firLength: firLen,
            speedOfSound: c0,
            airDensity: rho0,
            maxFrequencyHz: 4000.0,
            batchSize: 16
        )

        #expect(solved.accelerationModeCount == 1)
        #expect(solved.dipoleCount == 0)
        #expect(solved.emitterCount == 1)

        // 1) Analytical frequency-domain comparison at r = 0.60 m (omni, cardioid front, cardioid rear, figure-8 side)
        let rFar = 0.60
        let rNear = 0.20
        let receivers: [BEM.AcousticReceiver3D] = [
            .init(position: SIMD3(rFar, 0, 0), direction: SIMD3(-1, 0, 0), cardioid: 0.0),  // 0: Omni at r=0.60
            .init(position: SIMD3(rFar, 0, 0), direction: SIMD3(-1, 0, 0), cardioid: 0.5),  // 1: Cardioid facing sphere
            .init(position: SIMD3(rFar, 0, 0), direction: SIMD3( 1, 0, 0), cardioid: 0.5),  // 2: Cardioid facing away (rear null)
            .init(position: SIMD3(rFar, 0, 0), direction: SIMD3( 0, 1, 0), cardioid: 1.0),  // 3: Figure-8 broadside (null)
            .init(position: SIMD3(rNear, 0, 0), direction: SIMD3(-1, 0, 0), cardioid: 0.0), // 4: Near omni (r=0.20)
            .init(position: SIMD3(rNear, 0, 0), direction: SIMD3(-1, 0, 0), cardioid: 1.0), // 5: Near figure-8 facing sphere
        ]

        let responses = solved.evaluateFrequencyResponses(receivers: receivers, proximityHighPassHz: 0.0)

        // Check analytical monopole p(r, k) = (rho0 / (4 pi r)) * exp(i k (r - a)) / (1 - i k a) across active bins
        var maxRelErr = 0.0
        for b in 0..<solved.activeBinCount {
            let k = solved.wavenumbers[b]
            let dr = rFar - radius
            let zRe = k.real * dr
            let zIm = k.imag * dr
            let expTerm = Complex128(real: cos(zRe) * exp(-zIm), imag: sin(zRe) * exp(-zIm))
            let denom = Complex128(real: 1.0 + k.imag * radius, imag: -k.real * radius)
            let analytical = (Complex128(real: rho0 / (4.0 * .pi * rFar), imag: 0.0) * expTerm) / denom
            let numerical = responses[b][0]
            let relErr = (numerical - analytical).magnitude / max(1e-12, analytical.magnitude)
            maxRelErr = max(maxRelErr, relErr)
        }
        #expect(maxRelErr < 0.05, "Pulsating sphere BEM vs analytical max relative error = \(maxRelErr)")

        // Check far-field cardioid rear rejection & figure-8 broadside null at ~2000 Hz (bin 16, kr >> 1)
        let hfBin = min(solved.activeBinCount - 1, 16)
        let pFrontCard = responses[hfBin][1].magnitude
        let pRearCard = responses[hfBin][2].magnitude
        let pSideFig8 = responses[hfBin][3].magnitude
        #expect(pRearCard / max(1e-12, pFrontCard) < 0.12, "Cardioid rear null ratio = \(pRearCard / pFrontCard)")
        #expect(pSideFig8 / max(1e-12, pFrontCard) < 0.03, "Figure-8 broadside null ratio = \(pSideFig8 / pFrontCard)")

        // Check physical proximity effect at r = 0.20 m, bin 2 (~250 Hz: k*r ~ 0.92 => |1 + i/(kr)| ~ 1.48)
        let lfBin = 2
        let kLF = solved.wavenumbers[lfBin]
        let pNearOmni = responses[lfBin][4]
        let pNearFig8 = responses[lfBin][5]
        let ratioNum = pNearFig8.magnitude / max(1e-12, pNearOmni.magnitude)
        let krNear = Complex128(real: kLF.real * rNear, imag: kLF.imag * rNear)
        let proxComplex = Complex128(real: 1.0, imag: 0.0) + Complex128(real: 0.0, imag: 1.0) / krNear
        let expectedRatio = proxComplex.magnitude
        #expect(ratioNum > 1.25, "Expected physical proximity bass boost > 1.25, got \(ratioNum)")
        #expect(abs(ratioNum - expectedRatio) / expectedRatio < 0.05,
                "Proximity boost mismatch: numerical=\(ratioNum) vs analytical=\(expectedRatio)")

        // 2) Verify causal MIMO FIR arrival sample & DC gain for omni receiver
        let cqResult = solved.synthesizeFIRs(receivers: [receivers[0]], proximityHighPassHz: 20.0)
        let ir = Array(cqResult.ir(emitter: 0, receiver: 0))
        #expect(ir.count == firLen)
        let peakIdx = ir.indices.max(by: { abs(ir[$0]) < abs(ir[$1]) }) ?? 0
        let expectedArrivalSample = ((rFar - radius) / c0 - cqResult.advanceSeconds) * fs
        #expect(abs(Float64(peakIdx) - expectedArrivalSample) <= 2.0,
                "FIR peak at sample \(peakIdx), expected ~\(expectedArrivalSample)")
        let dcSum = ir.reduce(0.0, +)
        let expectedDC = rho0 / (4.0 * .pi * rFar)
        #expect(abs(dcSum - expectedDC) / expectedDC < 0.08,
                "FIR DC sum \(dcSum) vs analytical \(expectedDC)")
    }

    @Test("Closed-Body CQ-BEM: Shared box sweep (acceleration + dipole), cache hit & 0-GMRES relocation")
    func closedBoxSharedSweepAndZeroGMRESRelocation() throws {
        // Kalimba-scale wooden box: 14 cm x 18 cm x 5 cm
        let box = Geometry3D.Mesh.box(
            min: SIMD3(-0.07, -0.09, -0.025),
            max: SIMD3( 0.07,  0.09,  0.025),
            maxEdgeLength: 0.055
        )
        let tris = box.triangles

        // Mode 0: top plate (+z face) radiation; Mode 1: soundhole patch near center of +z face
        var topMode = Array<Float64>(repeating: 0.0, count: tris.count)
        var holeMode = Array<Float64>(repeating: 0.0, count: tris.count)
        var topArea = 0.0, holeArea = 0.0
        for (i, tri) in tris.enumerated() {
            let ctr = (tri.v0 + tri.v1 + tri.v2) / 3.0
            let area = 0.5 * simd.length(simd.cross(tri.v1 - tri.v0, tri.v2 - tri.v0))
            if ctr.z > 0.024 {
                if simd.length(SIMD2(ctr.x, ctr.y)) < 0.045 {
                    holeMode[i] = 1.0
                    holeArea += area
                } else {
                    topMode[i] = 1.0
                    topArea += area
                }
            }
        }
        if topArea > 0 { for i in topMode.indices { topMode[i] /= topArea } }
        if holeArea > 0 { for i in holeMode.indices { holeMode[i] /= holeArea } }

        // Exterior bare-tine dipole 1.2 cm above the top plate
        let tineDipole = BEM.DipoleSource3D(
            position: SIMD3(0.0, 0.04, 0.037),
            direction: SIMD3(0, 0, 1),
            strength: 1.0
        )

        let cache = BEM.ClosedBodyCQCache(capacity: 4)
        let boundary = BEM.PreparedBoundary3D(mesh: box, solver: .gmres)
        let fs = 16_000.0
        let firLen = 64

        let solved1 = try boundary.solveClosedBodyCQ(
            accelerationModes: [topMode, holeMode],
            dipoles: [tineDipole],
            sampleRate: fs,
            firLength: firLen,
            maxFrequencyHz: 4000.0,
            batchSize: 16,
            cache: cache
        )
        #expect(cache.missCount == 1)
        #expect(cache.hitCount == 0)
        #expect(solved1.emitterCount == 3)

        // Second call hits cache with zero GMRES work
        let solved2 = try boundary.solveClosedBodyCQ(
            accelerationModes: [topMode, holeMode],
            dipoles: [tineDipole],
            sampleRate: fs,
            firLength: firLen,
            maxFrequencyHz: 4000.0,
            batchSize: 16,
            cache: cache
        )
        #expect(cache.hitCount == 1)
        #expect(cache.missCount == 1)

        // Verify dipole scattering column in shared sweep matches standalone BEM.Direct3D.evaluate(dipoles:)
        let checkBin = 6
        let kCheck = solved1.wavenumbers[checkBin]
        let micPos = SIMD3<Float64>(0.12, -0.05, 0.45)
        let micRec = BEM.AcousticReceiver3D(position: micPos, direction: SIMD3(0, 0, -1), cardioid: 0.0)
        let sweepResp = solved1.evaluateFrequencyResponses(receivers: [micRec], proximityHighPassHz: 0.0)
        let dipoleSweepVal = sweepResp[checkBin][2] // emitter 2 = tineDipole

        // Standalone direct BEM solve at the exact same complex wavenumber & regularized Burton-Miller beta
        let rChar = 0.09 // 0.5 * 0.18
        let kr = kCheck.magnitude * rChar
        let baseBeta = Complex128(real: 0, imag: -1.0) / kCheck
        let betaCheck: Complex128 = (kr < 2.0)
            ? (baseBeta * Complex128(real: 0.25 * kr * kr, imag: 0.0))
            : baseBeta
        let directSingle = try BEM.Direct3D(
            wavenumber: kCheck,
            mesh: box,
            condition: .rigid,
            options: .init(formulation: .combined(beta: betaCheck), normalOrientation: .intoDomain),
            solver: .gmres
        )
        let dipoleSingleVal = try directSingle.evaluate(receivers: [micPos], dipoles: [tineDipole])[0]
        let dipoleRelDiff = (dipoleSweepVal - dipoleSingleVal).magnitude / max(1e-12, dipoleSingleVal.magnitude)
        #expect(dipoleRelDiff < 1e-3, "Shared-sweep dipole vs single-k BEM diff = \(dipoleRelDiff)")

        // Verify rigid box actually scatters the tine dipole (differs significantly from free-space dipole)
        let freeDipole = tineDipole.pressure(at: micPos, wavenumber: kCheck)
        let scatterDiff = (dipoleSweepVal - freeDipole).magnitude / max(1e-12, freeDipole.magnitude)
        #expect(scatterDiff > 0.15, "Expected significant rigid-box dipole baffle scattering, got \(scatterDiff)")

        // Verify 0-GMRES receiver relocation from cached densities matches fresh synthesis identically
        let movedReceivers: [BEM.AcousticReceiver3D] = [
            .init(position: SIMD3(-0.25, 0.15, 0.50), direction: SIMD3(0.4, -0.2, -0.9), cardioid: 0.5),
            .init(position: SIMD3( 0.25, 0.15, 0.50), direction: SIMD3(-0.4, -0.2, -0.9), cardioid: 0.5),
        ]
        let firsFromCache = solved2.synthesizeFIRs(receivers: movedReceivers, advanceSeconds: 0.001)
        let firsFresh = try boundary.synthesizeClosedBodyCQ(
            accelerationModes: [topMode, holeMode],
            dipoles: [tineDipole],
            receivers: movedReceivers,
            sampleRate: fs,
            firLength: firLen,
            advanceSeconds: 0.001,
            maxFrequencyHz: 4000.0,
            batchSize: 16,
            cache: nil
        )
        #expect(firsFromCache.irs.count == 3 * 2 * firLen)
        var maxIRDiff = 0.0
        for i in firsFromCache.irs.indices {
            maxIRDiff = max(maxIRDiff, abs(firsFromCache.irs[i] - firsFresh.irs[i]))
        }
        #expect(maxIRDiff < 1e-6, "0-GMRES relocated FIRs differ from fresh solve by \(maxIRDiff)")
    }

    @Test("DKT Plate (FEM.Membrane2D): Directional slope ports match analytical Navier & finite-difference modal slopes")
    func dktSlopePortAccuracyWithSoundhole() throws {
        // 1) Exact Navier analytical slope verification on simply-supported rectangular isotropic plate:
        //    phi_11(x, y) = +/- (2 / sqrt(M)) * sin(pi x / Lx) * sin(pi y / Ly)
        //    grad phi_11 / phi_11 = ((pi / Lx) * cot(pi x / Lx), (pi / Ly) * cot(pi y / Ly))
        let lx = 0.14, ly = 0.18
        let rectMesh = Geometry2D.Triangulation.rectangle(size: SIMD2(lx, ly), maxEdgeLength: 0.012)
        let navPins: [FEM.Membrane2D.Pin2D] = [
            .init(position: SIMD2(0.04, 0.05), direction: SIMD2(1, 0)),
            .init(position: SIMD2(0.04, 0.05), direction: SIMD2(0, 1)),
            .init(position: SIMD2(0.09, 0.12), direction: SIMD2(cos(0.7), sin(0.7))),
        ]
        let navPlate = try #require(FEM.Membrane2D(
            mesh: rectMesh,
            tensionX: 0.0,
            arealDensity: 500.0 * 0.004,
            bending: .isotropic(thickness: 0.004, youngsModulus: 10.0e9, poissonRatio: 0.3),
            rimCondition: { _ in .fixed },
            slopePins: navPins,
            maxModes: 6
        ))
        for (p, pin) in navPins.enumerated() {
            let phi0 = navPlate.pinToMode[p * navPlate.modeCount]
            let slope0 = navPlate.slopeToMode[p * navPlate.modeCount]
            let ax = (.pi / lx) / tan(.pi * pin.position.x / lx)
            let ay = (.pi / ly) / tan(.pi * pin.position.y / ly)
            let expectedSlope = phi0 * (pin.direction.x * ax + pin.direction.y * ay)
            let relErr = abs(slope0 - expectedSlope) / max(1e-9, abs(expectedSlope))
            #expect(relErr < 0.03,
                    "Navier analytical slope mismatch at pin \(p): DKT=\(slope0), exact=\(expectedSlope), err=\(relErr)")
        }

        // 2) Orthotropic kalimba top plate (14 cm x 18 cm) with circular soundhole cutout (radius 1.8 cm, free rim)
        let outer: [SIMD2<Float64>] = [
            SIMD2(0.0, 0.0), SIMD2(lx, 0.0), SIMD2(lx, ly), SIMD2(0.0, ly)
        ]
        let holeSegments = 16
        let holeCenter = SIMD2<Float64>(0.07, 0.075)
        let holeRadius = 0.018
        let hole: [SIMD2<Float64>] = (0..<holeSegments).map { i in
            let theta = 2.0 * .pi * Float64(i) / Float64(holeSegments)
            return holeCenter + holeRadius * SIMD2(cos(theta), sin(theta))
        }
        let mesh = Geometry2D.Triangulation.polygon(outer, holes: [hole], maxEdgeLength: 0.009)

        let thickness = 0.004
        let density = 520.0
        let bending = FEM.Membrane2D.BendingSpec(
            thickness: thickness,
            youngsModulusX: 1.4e9,
            youngsModulusY: 11.0e9,
            shearModulusXY: 0.9e9,
            poissonXY: 0.04
        )
        let pins: [FEM.Membrane2D.Pin2D] = [
            .init(position: SIMD2(0.050, 0.130), direction: SIMD2(0, 1)),
            .init(position: SIMD2(0.095, 0.125), direction: SIMD2(1, 0)),
            .init(position: SIMD2(0.042, 0.045), direction: SIMD2(cos(0.65), sin(0.65))),
        ]

        let plate = try #require(FEM.Membrane2D(
            mesh: mesh,
            tensionX: 0.0,
            arealDensity: density * thickness,
            bending: bending,
            rimCondition: { edge in edge.tag >= 4 ? .free : .clamped },
            slopePins: pins,
            maxModes: 12
        ))

        #expect(plate.solveStatus == .ok)
        #expect(plate.modeCount >= 6)
        #expect(plate.slopeToMode.count == pins.count * plate.modeCount)

        // Verify DKT directional slope matches central finite difference across element-scale step (sign & magnitude)
        let eps = 0.009
        var checkedCount = 0
        for (p, pin) in pins.enumerated() {
            for m in 0..<min(3, plate.modeCount) {
                let dktSlope = plate.slopeToMode[p * plate.modeCount + m]
                let evalSlope = plate.evaluateModeSlope(m, at: pin.position, direction: pin.direction)
                #expect(abs(dktSlope - evalSlope) < 1e-12)

                let wPlus = plate.evaluateMode(m, at: pin.position + eps * pin.direction)
                let wMinus = plate.evaluateMode(m, at: pin.position - eps * pin.direction)
                let fdSlope = (wPlus - wMinus) / (2.0 * eps)

                if abs(fdSlope) > 20.0 {
                    checkedCount += 1
                    #expect((dktSlope > 0) == (fdSlope > 0),
                            "Slope sign mismatch at pin \(p), mode \(m): DKT=\(dktSlope), FD=\(fdSlope)")
                    let relErr = abs(dktSlope - fdSlope) / max(abs(fdSlope), abs(dktSlope))
                    #expect(relErr < 0.18,
                            "Slope magnitude mismatch at pin \(p), mode \(m): DKT=\(dktSlope), FD=\(fdSlope), err=\(relErr)")
                }
            }
        }
        #expect(checkedCount >= 4)

        // Verify 2-port interleaved ModalPortBank export & positive diagonal mobilities
        let bank = try #require(plate.makeModalPortBank(sampleRate: 48_000.0, includeSlopePorts: true))
        #expect(bank.portCount == 2 * pins.count)
        let G = bank.mobilityMatrix
        for p in 0..<bank.portCount {
            #expect(G[p * bank.portCount + p] > 0.0, "Port \(p) diagonal mobility must be strictly positive")
        }

        // Verify slopeToMode remains valid under potential-flow fluid loading
        let loadedPlate = try #require(FEM.Membrane2D(
            mesh: mesh,
            tensionX: 0.0,
            arealDensity: density * thickness,
            bending: bending,
            rimCondition: { edge in edge.tag >= 4 ? .free : .clamped },
            fluidLoading: .potentialFlowBaffled(airDensity: 1.204, speedOfSound: 343.0, sides: 1),
            slopePins: pins,
            maxModes: 8
        ))
        #expect(loadedPlate.eigenfrequenciesHz[0] < plate.eigenfrequenciesHz[0])
        let loadedSlope0 = loadedPlate.slopeToMode[0]
        let loadedFD0 = (loadedPlate.evaluateMode(0, at: pins[0].position + eps * pins[0].direction)
                         - loadedPlate.evaluateMode(0, at: pins[0].position - eps * pins[0].direction)) / (2.0 * eps)
        if abs(loadedFD0) > 20.0 {
            #expect((loadedSlope0 > 0) == (loadedFD0 > 0))
            #expect(abs(loadedSlope0 - loadedFD0) / max(abs(loadedFD0), abs(loadedSlope0)) < 0.12)
        }
    }

    @Test("DKT Plate (FEM.Membrane2D): Embedded 1D stiffeners raise bending frequencies & integrate with VibroAcousticBody")
    func dktEmbeddedStiffenerPhysics() throws {
        let outer: [SIMD2<Float64>] = [
            SIMD2(0.0, 0.0), SIMD2(0.14, 0.0), SIMD2(0.14, 0.18), SIMD2(0.0, 0.18)
        ]
        let hole: [SIMD2<Float64>] = (0..<12).map { i in
            let theta = 2.0 * .pi * Float64(i) / 12.0
            return SIMD2(0.07, 0.075) + 0.018 * SIMD2(cos(theta), sin(theta))
        }
        let mesh = Geometry2D.Triangulation.polygon(outer, holes: [hole], maxEdgeLength: 0.016)

        let thickness = 0.0035
        let density = 500.0
        let bending = FEM.Membrane2D.BendingSpec(
            thickness: thickness,
            youngsModulusX: 1.5e9,
            youngsModulusY: 10.5e9,
            shearModulusXY: 0.85e9,
            poissonXY: 0.04
        )
        let pin = FEM.Membrane2D.Pin2D(position: SIMD2(0.07, 0.135), direction: SIMD2(0, 1))

        let bare = try #require(FEM.Membrane2D(
            mesh: mesh, tensionX: 0.0, arealDensity: density * thickness, bending: bending,
            rimCondition: { $0.tag >= 4 ? .free : .clamped },
            slopePins: [pin], maxModes: 8
        ))

        // 1) Pure flexural + torsional stiffener (massless) must strictly raise bending eigenfrequencies
        let bridgeStiffOnly = FEM.Membrane2D.Stiffener1D(
            start: SIMD2(0.015, 0.135),
            end: SIMD2(0.125, 0.135),
            flexuralEI: 18.0,
            torsionalGJ: 4.0,
            massPerLength: 0.0,
            rotaryInertiaPerLength: 0.0
        )
        let stiffened = try #require(FEM.Membrane2D(
            mesh: mesh, tensionX: 0.0, arealDensity: density * thickness, bending: bending,
            stiffeners: [bridgeStiffOnly],
            rimCondition: { $0.tag >= 4 ? .free : .clamped },
            slopePins: [pin], maxModes: 8
        ))
        #expect(stiffened.solveStatus == .ok)
        #expect(stiffened.eigenfrequenciesHz[0] > bare.eigenfrequenciesHz[0] * 1.05,
                "Expected stiffener to raise f0: bare=\(bare.eigenfrequenciesHz[0]), stiffened=\(stiffened.eigenfrequenciesHz[0])")
        for m in 0..<min(4, bare.modeCount, stiffened.modeCount) {
            #expect(stiffened.eigenfrequenciesHz[m] >= bare.eigenfrequenciesHz[m] - 1e-3)
        }

        // 2) Pure mass-only stiffener must strictly lower bending eigenfrequencies
        let massOnly = FEM.Membrane2D.Stiffener1D(
            start: SIMD2(0.015, 0.135),
            end: SIMD2(0.125, 0.135),
            flexuralEI: 0.0,
            torsionalGJ: 0.0,
            massPerLength: 0.25,
            rotaryInertiaPerLength: 1.0e-5
        )
        let massLoaded = try #require(FEM.Membrane2D(
            mesh: mesh, tensionX: 0.0, arealDensity: density * thickness, bending: bending,
            stiffeners: [massOnly],
            rimCondition: { $0.tag >= 4 ? .free : .clamped },
            slopePins: [pin], maxModes: 8
        ))
        #expect(massLoaded.eigenfrequenciesHz[0] < bare.eigenfrequenciesHz[0] * 0.95,
                "Expected mass stiffener to lower f0: bare=\(bare.eigenfrequenciesHz[0]), massLoaded=\(massLoaded.eigenfrequenciesHz[0])")

        // 3) Realistic bridge bar + pressure bar -> 2-port VibroAcousticBody wall integration
        let bridgeBar = FEM.Membrane2D.Stiffener1D(
            start: SIMD2(0.015, 0.135),
            end: SIMD2(0.125, 0.135),
            flexuralEI: 12.0,
            torsionalGJ: 3.5,
            massPerLength: 0.08,
            rotaryInertiaPerLength: 2.0e-6
        )
        let pressureBar = FEM.Membrane2D.Stiffener1D(
            start: SIMD2(0.015, 0.155),
            end: SIMD2(0.125, 0.155),
            flexuralEI: 24.0,
            torsionalGJ: 8.0,
            massPerLength: 0.14,
            rotaryInertiaPerLength: 3.0e-6
        )
        let kalimbaTop = try #require(FEM.Membrane2D(
            mesh: mesh, tensionX: 0.0, arealDensity: density * thickness, bending: bending,
            stiffeners: [bridgeBar, pressureBar],
            rimCondition: { $0.tag >= 4 ? .free : .clamped },
            slopePins: [pin], maxModes: 10
        ))
        let wall = FEM.VibroAcousticBody.StructuralWall.fromMembrane(kalimbaTop, includeSlopePorts: true)
        #expect(wall.portCount == 2)
        let body = try #require(FEM.VibroAcousticBody(
            sampleRate: 48_000.0,
            walls: [wall],
            cavity: .lumped(volume: 0.14 * 0.18 * 0.04),
            apertures: [FEM.SoundholeAperture(position: SIMD3(0.07, 0.075, 0.0), radius: 0.018)]
        ))
        var portForces: [Float64] = [0.0, 0.05] // pure bending moment on slope port
        var portVels: [Float64] = [0.0, 0.0]
        var holeAcc: [Float64] = [0.0]
        body.stepSample(portForces: &portForces, portVelocities: &portVels, apertureVolumeAccelerations: &holeAcc)
        #expect(abs(portVels[1]) > 0.0)
        #expect(body.energyJoules > 0.0)
    }
}

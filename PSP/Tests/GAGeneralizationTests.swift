//
//  GAGeneralizationTests.swift
//  MUTE — Verification Suite for Generalized Geometrical Acoustics & Hybrid Wave-GA Extensions:
//         1. Multi-Slat Parallel Venetian Louver `ObstacleScreen3D` Coplanar Reflector Clustering
//         2. Exact `departureDirection` Mirror Geometry & Overhead Canopy Ceiling-vs-Floor Ray Occlusion
//         3. Generalized Polar Directivity (`0..1` Omni to Figure-8) + Higher-Order Ambisonics (`MUSE.Special`)
//         4. `GA.HybridRoom3D` Axial Standing Waves + Crossover, `GA.CoupledSubEnclosure` & `GA.EmitterCluster`
//
import Accelerate
import Darwin
import DSP
import Foundation
import Numerics
import Special
import Testing
import simd
@testable import PSP

@Suite
struct GAGeneralizationTestCases {

    // MARK: - 1. Review Fix #1: Multi-Slat Parallel Venetian Louver `ObstacleScreen3D` Clustering

    @Test
    func multiSlatVenetianLouverCoplanarClusteringReflections() throws {
        let fs = 48_000.0
        let c0 = 343.0
        let rho0 = 1.204

        // Large anechoic volume so only direct (when enabled) + obstacle slat reflections exist
        let anechoic = GA.ImageSource3D(
            roomSize: SIMD3(30.0, 30.0, 20.0),
            medium: .lossless,
            options: .init(maxOrder: 0, includeDirect: true)
        ) { _ in .open }

        // Emitter at (10, 10, 2.0), Receiver at (14, 10, 2.0) -> midpoint x = 12.0
        let em = GA.Transducer3D.omni(position: SIMD3(10.0, 10.0, 2.0))
        let rx = GA.Transducer3D.omni(position: SIMD3(14.0, 10.0, 2.0))

        // Build ONE single `ObstacleScreen3D` mesh containing 5 parallel horizontal slats on 5 distinct planes:
        // - Slat 0 (triangles 0 & 1): far off to the side at x ∈ [1, 2], z = 3.0 -> CANNOT reflect em -> rx!
        // - Slats 1..4: centered around x = 12.0 (narrow y strips staggered cleanly so rays don't cross other slats)
        //   at heights z = 3.2, 4.1, 5.1, 6.2 m with outward normal +Z = (0, 0, +1) (so -n = -Z faces down toward z = 2.0!)
        var verts: Array<SIMD3<Float64>> = []
        var tris: Array<SIMD3<UInt32>> = []

        func appendHorizontalSlat(xMin: Float64, xMax: Float64, yMin: Float64, yMax: Float64, z: Float64) {
            let base = UInt32(verts.count)
            // CCW in XY plane => +Z normal (outer shadow side +Z, inner reflective side -Z facing z = 2.0)
            verts.append(SIMD3(xMin, yMin, z))
            verts.append(SIMD3(xMax, yMin, z))
            verts.append(SIMD3(xMax, yMax, z))
            verts.append(SIMD3(xMin, yMax, z))
            tris.append(SIMD3(base + 0, base + 1, base + 2))
            tris.append(SIMD3(base + 0, base + 2, base + 3))
        }

        // Slat 0 (first triangle in mesh!): off-axis decoy that misses em -> rx
        appendHorizontalSlat(xMin: 1.0, xMax: 2.0, yMin: 1.0, yMax: 2.0, z: 3.0)

        // Slats 1..4 on distinct planes z_k, all centered at y = 10.0 (staggered narrow x windows around each bounce point x = 12.0?
        // Wait: at y = 10.0, em=(10,10,2) and rx=(14,10,2) all reflect at x = 12.0, y = 10.0! If slats 1..4 stacked vertically at x=12,y=10,
        // lower slats would block upper slats if opaque! Instead tilt or offset y_slat? No — for a horizontal plane z = z_k, the bounce point
        // is ALWAYS (12, 10, z_k), so if transmission = 1.0 (acoustically open reflective slats) OR if the 5 slats are parallel tilted louvers
        // angled at 45° / staggered along Y (`n = normalize(SIMD3(0, 0.35, 1.0))`), each slat reflects at its own distinct Y without crossing any other slat!)
        // Let's use 4 parallel tilted Venetian louver slats sharing normal n = normalize(0, 0.4, 1.0) on 4 distinct planes!
        let nLouver = simd.normalize(SIMD3<Float64>(0.0, 0.4, 1.0))
        let uAxis = SIMD3<Float64>(1.0, 0.0, 0.0) // horizontal along X
        let vAxis = simd.cross(nLouver, uAxis)    // in YZ plane, orthogonal to nLouver; uAxis × vAxis = +nLouver!

        var expectedDelaysSamples: Array<Float64> = []
        var expectedAmplitudes: Array<Float64> = []
        let refl = 0.85

        // Place 4 parallel tilted louvers at distinct plane offsets d_k so bounce points never occlude each other
        let offsets: Array<Float64> = [1.4, 2.3, 3.3, 4.4]
        for h in offsets {
            // Plane passes through p0 = (12.0, 10.0, 2.0) + h * nLouver (so hSrc = dot(em - p0, nLouver) = -h < 0)
            let pCenter = SIMD3<Float64>(12.0, 10.0, 2.0) + h * nLouver
            let mirrored = em.position + (2.0 * h) * nLouver
            // Exact specular bounce point on this louver plane along segment mirrored -> rx:
            // hMir = +h, hRx = -h => t = 0.5 => hitPt = 0.5 * (mirrored + rx) = (12, 10, 2) + 0.5 * h * nLouver... wait:
            // dot(0.5*(mirrored + rx) - pCenter, nLouver) = 0.5*(h + (-h)) = 0 -> hitPt IS pCenter!
            // Give each louver a compact 0.5m × 0.35m patch centered right on its own pCenter!
            let halfU = 0.25 * uAxis
            let halfV = 0.18 * vAxis
            let base = UInt32(verts.count)
            verts.append(pCenter - halfU - halfV)
            verts.append(pCenter + halfU - halfV)
            verts.append(pCenter + halfU + halfV)
            verts.append(pCenter - halfU + halfV)
            tris.append(SIMD3(base + 0, base + 1, base + 2))
            tris.append(SIMD3(base + 0, base + 2, base + 3))

            let dist = simd.distance(mirrored, rx.position)
            expectedDelaysSamples.append((dist / c0) * fs)
            expectedAmplitudes.append(rho0 * refl / (4.0 * .pi * dist))
        }

        let venetianMesh = Geometry3D.Mesh(vertices: verts, indices: tris)
        let venetianScreen = GA.ObstacleScreen3D(mesh: venetianMesh, reflectivity: refl, transmission: 0.0)

        let mimo = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 1))
        #expect(mimo.prepare(imageSource: anechoic,
                             emitters: [em],
                             receivers: [rx],
                             obstacles: [venetianScreen],
                             directPath: .freeField,
                             includeFDN: false))

        let nFrames = 2048
        var imp = Array<Float64>(repeating: 0.0, count: nFrames)
        imp[0] = 1.0
        var ir = Array<Float64>(repeating: 0.0, count: nFrames)
        mimo.render(acceleration: imp, pressure: &ir, frames: nFrames, channels: 1, stride: nFrames, accumulate: false)

        // Verify EVERY ONE of the 4 parallel Venetian louver slats (all beyond triangle 0!) produces its exact specular arrival!
        for k in 0..<offsets.count {
            let centerSample = Int(Darwin.round(expectedDelaysSamples[k]))
            let winLo = max(0, centerSample - 6)
            let winHi = min(nFrames - 1, centerSample + 6)
            let windowSum = ir[winLo...winHi].reduce(0.0, +)
            let relErr = abs(windowSum - expectedAmplitudes[k]) / expectedAmplitudes[k]
            #expect(relErr < 0.03,
                    "Venetian louver slat \(k + 1) reflection missing or inaccurate at sample \(centerSample): got \(windowSum), expected \(expectedAmplitudes[k]) (relErr=\(relErr))")
        }
    }

    // MARK: - 2. Review Fix #2: Exact `departureDirection` & Overhead Canopy Ceiling-vs-Floor Occlusion

    @Test
    func overheadObstacleOccludesCeilingBounceNotFloorAndExactDepartureDirection() throws {
        // 2A) Verify exact `departureDirection` in 3D & 2D across shoebox lattice vs general polyhedral mesh up to order 3
        let boxSize = SIMD3<Float64>(6.4, 5.1, 3.8)
        let src = SIMD3<Float64>(1.3, 1.7, 1.1)
        let dst = SIMD3<Float64>(4.9, 3.6, 2.4)
        let opts3 = GA.ImageSourceOptions(maxOrder: 3, includeDirect: true)

        let ismBox3 = GA.ImageSource3D(roomSize: boxSize, medium: .lossless, options: opts3) { _ in .plaster }
        let ismGen3 = GA.ImageSource3D(
            mesh: Geometry3D.Mesh.box(origin: .zero, size: boxSize, maxEdgeLength: 2.0),
            medium: .lossless,
            options: opts3
        ) { _ in .plaster }

        let pBox = ismBox3.tracePaths(source: src, receiver: dst)
        let pGen = ismGen3.tracePaths(source: src, receiver: dst)
        #expect(pBox.count == 63) // 1 + 6 + 18 + 38 = 63 paths in 3D up to order 3
        #expect(pGen.count == pBox.count)

        for (b, g) in zip(pBox, pGen) {
            #expect(abs(simd.length(b.departureDirection) - 1.0) < 1e-13)
            #expect(abs(simd.length(g.departureDirection) - 1.0) < 1e-13)
            #expect(simd.length(b.departureDirection - g.departureDirection) < 1e-10,
                    "3D box vs general mesh departureDirection mismatch at order \(b.order): \(b.departureDirection) vs \(g.departureDirection)")

            if b.order == 0 {
                let exactDirect = simd.normalize(dst - src)
                #expect(simd.length(b.departureDirection - exactDirect) < 1e-14)
            } else if b.order == 1 {
                // Verify Snell's law at first wall hit!
                let d1 = try #require(ismBox3.firstBoundaryDistance(from: src, direction: b.departureDirection))
                let bouncePt = src + d1 * b.departureDirection
                let d2 = simd.distance(bouncePt, dst)
                #expect(abs((d1 + d2) - b.distance) < 1e-11, "Unfolded order-1 path length mismatch: \(d1 + d2) vs \(b.distance)")
            }
        }

        // 2D rect vs general triangulation departureDirection parity
        let ismRect2 = GA.ImageSource2D(roomSize: SIMD2(5.2, 4.1), medium: .lossless, options: opts3) { _ in .plaster }
        let ismGen2 = GA.ImageSource2D(
            triangulation: Geometry2D.Triangulation.rectangle(size: SIMD2(5.2, 4.1), maxEdgeLength: 1.5),
            medium: .lossless,
            options: opts3
        ) { _ in .plaster }
        let p2R = ismRect2.tracePaths(source: SIMD2(1.1, 1.4), receiver: SIMD2(3.9, 2.8))
        let p2G = ismGen2.tracePaths(source: SIMD2(1.1, 1.4), receiver: SIMD2(3.9, 2.8))
        #expect(p2R.count == 25 && p2G.count == 25)
        for (r, g) in zip(p2R, p2G) {
            #expect(simd.length(r.departureDirection - g.departureDirection) < 1e-11)
        }

        // 2B) Horizontal overhead obstacle screen at z = 1.5 m above source & mic (both at z = 1.0 m, ceiling at z = 4.0 m)
        //     MUST occlude the ceiling bounce while leaving direct path & floor bounce completely unoccluded!
        let fs = 48_000.0
        let rho0 = 1.204
        let room = GA.ImageSource3D(
            roomSize: SIMD3(8.0, 8.0, 4.0),
            medium: .lossless,
            options: .init(maxOrder: 1, includeDirect: true)
        ) { face in
            // Floor (4) & Ceiling (5) rigid; side walls (0..3) anechoic open so ONLY direct, floor, and ceiling paths exist
            (face == 4 || face == 5) ? .rigid : .open
        }

        let emPos = SIMD3<Float64>(3.0, 4.0, 1.0)
        let rxPos = SIMD3<Float64>(5.0, 4.0, 1.0)
        let em = GA.Transducer3D.omni(position: emPos)
        let rx = GA.Transducer3D.omni(position: rxPos)

        // Opaque non-reflective canopy at z = 1.5 m spanning [1.5, 6.5] × [1.5, 6.5]
        let canopyMesh = Geometry3D.Mesh(
            vertices: [
                SIMD3(1.5, 1.5, 1.5),
                SIMD3(6.5, 1.5, 1.5),
                SIMD3(6.5, 6.5, 1.5),
                SIMD3(1.5, 6.5, 1.5),
            ],
            indices: [SIMD3(0, 1, 2), SIMD3(0, 2, 3)]
        )
        let canopy = GA.ObstacleScreen3D(mesh: canopyMesh, reflectivity: 0.0, transmission: 0.0)

        let mimoFree = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 1))
        let mimoCanopy = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 1))

        #expect(mimoFree.prepare(imageSource: room, emitters: [em], receivers: [rx], obstacles: [], includeFDN: false))
        #expect(mimoCanopy.prepare(imageSource: room, emitters: [em], receivers: [rx], obstacles: [canopy], includeFDN: false))

        let nFrames = 1200
        var imp = Array<Float64>(repeating: 0.0, count: nFrames); imp[0] = 1.0
        var irFree = Array<Float64>(repeating: 0.0, count: nFrames)
        var irCanopy = Array<Float64>(repeating: 0.0, count: nFrames)
        mimoFree.render(acceleration: imp, pressure: &irFree, frames: nFrames, channels: 1, stride: nFrames, accumulate: false)
        mimoCanopy.render(acceleration: imp, pressure: &irCanopy, frames: nFrames, channels: 1, stride: nFrames, accumulate: false)

        // Analytical delays:
        // Direct: r = 2.0 m => ~280 samples
        // Floor (z=0): r = sqrt(2² + 2²) = 2.8284 m => ~396 samples
        // Ceiling (z=4): r = sqrt(2² + 6²) = 6.3246 m => ~885 samples
        let directWin = 270...290
        let floorWin = 386...406
        let ceilWin = 875...895

        let expectedFloorGain = rho0 / (4.0 * .pi * (8.0).squareRoot())
        let expectedCeilGain = rho0 / (4.0 * .pi * (40.0).squareRoot())

        let floorFree = irFree[floorWin].reduce(0.0, +)
        let floorCanopy = irCanopy[floorWin].reduce(0.0, +)
        let ceilFree = irFree[ceilWin].reduce(0.0, +)
        let ceilCanopyPeak = irCanopy[ceilWin].map(abs).max() ?? 0.0

        #expect(abs(floorFree - expectedFloorGain) / expectedFloorGain < 0.02)
        #expect(abs(floorCanopy - floorFree) < 1e-13, "Floor bounce must remain completely unoccluded by overhead z=1.5m canopy")
        #expect(zip(irFree[directWin], irCanopy[directWin]).map { abs($0 - $1) }.max()! < 1e-13,
                "Direct path at z=1.0m must remain completely unoccluded")
        #expect(abs(ceilFree - expectedCeilGain) / expectedCeilGain < 0.02)
        #expect(ceilCanopyPeak < 1e-12, "Overhead canopy at z=1.5m MUST completely occlude ceiling bounce (got \(ceilCanopyPeak))")
    }

    // MARK: - 3. Generalized Polar Directivity (`.figure8`) + Higher-Order Ambisonics (`SHRotation`)

    @Test
    func polarDirectivityFigure8BlumleinAndHigherOrderAmbisonicsRotationCovariance() throws {
        // 3A) Generalized 1st-order polar patterns & backward compatibility
        let origin = SIMD3<Float64>(4.0, 4.0, 2.0)
        let axis = SIMD3<Float64>(1.0, 0.0, 0.0)

        let fig8 = GA.Transducer3D.figure8(position: origin, direction: axis)
        #expect(abs(fig8.gain(along: SIMD3( 1, 0, 0)) - 1.0) < 1e-15, "Figure-8 on-axis (0°) must be +1.0")
        #expect(abs(fig8.gain(along: SIMD3( 0, 1, 0))) < 1e-15,       "Figure-8 90° off-axis must be exact 0.0 null")
        #expect(abs(fig8.gain(along: SIMD3( 0, 0, 1))) < 1e-15,       "Figure-8 90° vertical off-axis must be exact 0.0 null")
        #expect(abs(fig8.gain(along: SIMD3(-1, 0, 0)) + 1.0) < 1e-15, "Figure-8 rear (180°) must be exact -1.0 inverted polarity")
        #expect(abs(fig8.diffuseFieldGain - (1.0 / 3.0).squareRoot()) < 1e-15)

        let hyper = GA.Transducer3D.hypercardioid(position: origin, direction: axis)
        #expect(abs(hyper.diffuseFieldGain - 0.5) < 1e-15, "Hypercardioid DF=4 => diffuseFieldGain = 0.5")

        let superC = GA.Transducer3D.supercardioid(position: origin, direction: axis)
        #expect(abs(superC.polarPattern - 0.6339745962155614) < 1e-14)

        var legacyCardioid = GA.Transducer3D(position: origin, direction: axis, cardioid: 1.0)
        #expect(abs(legacyCardioid.polarPattern - 0.5) < 1e-15)
        #expect(abs(legacyCardioid.diffuseFieldGain - (1.0 / 3.0).squareRoot()) < 1e-15)
        legacyCardioid.cardioid = 0.5
        #expect(abs(legacyCardioid.polarPattern - 0.25) < 1e-15)

        // Verify `.figure8` polarity inversion & 90° null through `MIMORoomProcessor`
        let fs = 48_000.0
        let anechoic = GA.ImageSource3D(roomSize: SIMD3(12, 12, 8), medium: .lossless, options: .init(maxOrder: 0)) { _ in .open }
        let mimo = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 3))
        let src = GA.Transducer3D.omni(position: SIMD3(3.0, 4.0, 2.0))
        let rxPos = SIMD3<Float64>(5.0, 4.0, 2.0) // arrivalDirection = (-1, 0, 0)
        let micFront = GA.Transducer3D.figure8(position: rxPos, direction: SIMD3(-1, 0, 0)) // 0° to incoming wave
        let micSide  = GA.Transducer3D.figure8(position: rxPos, direction: SIMD3( 0, 1, 0)) // 90° null
        let micRear  = GA.Transducer3D.figure8(position: rxPos, direction: SIMD3( 1, 0, 0)) // 180° inverted!

        #expect(mimo.prepare(imageSource: anechoic, emitters: [src], receivers: [micFront, micSide, micRear], includeFDN: false))
        let nF = 512
        var imp = Array<Float64>(repeating: 0.0, count: nF); imp[0] = 1.0
        var out3 = Array<Float64>(repeating: 0.0, count: 3 * nF)
        mimo.render(acceleration: imp, pressure: &out3, frames: nF, channels: 3, stride: nF, accumulate: false)

        let fIR = Array(out3[0..<nF])
        let sIR = Array(out3[nF..<(2 * nF)])
        let rIR = Array(out3[(2 * nF)..<(3 * nF)])
        #expect(fIR.reduce(0, +) > 0.04)
        #expect(sIR.map(abs).max()! < 1e-15, "Figure-8 90° side mic must output exact zero")
        #expect(zip(fIR, rIR).map { abs($0 + $1) }.max()! < 1e-15, "Figure-8 180° rear mic must be exact negative of front mic")

        // 3B) Higher-Order Ambisonics (`ACN/SN3D`, L = 3 -> 16ch HOA) + `SHRotation` 3D rotation covariance
        let encoder = GA.AmbisonicEncoder3D(maxDegree: 3, normalization: .sn3d, condonShortley: false)
        #expect(encoder.channelCount == 16)

        let listener = SIMD3<Float64>(2.9, 2.3, 1.6)
        let baseBoxMesh = Geometry3D.Mesh.box(origin: .zero, size: SIMD3(6.5, 5.2, 3.7), maxEdgeLength: 2.0)
        let baseEmitter = GA.Transducer3D(position: SIMD3(1.4, 3.8, 2.2),
                                          direction: simd.normalize(SIMD3(0.6, -0.5, -0.3)),
                                          polarPattern: 0.65)
        let wallMat: (Int) -> GA.Material = { tag in
            tag == 4 ? .carpet : (tag == 5 ? .wood : .plaster)
        }
        let ismUnrot = GA.ImageSource3D(mesh: baseBoxMesh, medium: .init(), options: .init(maxOrder: 2), material: wallMat)

        // Arbitrary 3D rotation R ∈ SO(3) around `listener`
        let qRot = (
            simd_quatd(angle: 0.73, axis: simd.normalize(SIMD3(0.3, 0.5, 0.8))) *
            simd_quatd(angle: -0.49, axis: simd.normalize(SIMD3(0.9, -0.2, 0.4)))
        ).normalized
        let rMat = simd_matrix3x3(qRot)
        let shRot = SHRotation(maxDegree: 3, rotation: rMat, normalization: .sn3d, condonShortley: false)

        // Actively rotate room mesh vertices & emitter around `listener`
        let rotVerts = baseBoxMesh.vertices.map { v in listener + rMat * (v - listener) }
        let rotMesh = Geometry3D.Mesh(vertices: rotVerts, indices: baseBoxMesh.indices, faceTags: baseBoxMesh.faceTags)
        let rotEmitter = GA.Transducer3D(position: listener + rMat * (baseEmitter.position - listener),
                                         direction: rMat * baseEmitter.direction,
                                         polarPattern: baseEmitter.polarPattern)
        let ismRot = GA.ImageSource3D(mesh: rotMesh, medium: .init(), options: .init(maxOrder: 2), material: wallMat)

        // (i) Frequency-domain Helmholtz SH transfer vector parity (< 1e-11)
        let tfUnrot = encoder.transferFunction(wavenumber: 4.2, imageSource: ismUnrot, emitter: baseEmitter, listenerPosition: listener)
        let tfDirectRot = encoder.transferFunction(wavenumber: 4.2, imageSource: ismRot, emitter: rotEmitter, listenerPosition: listener)
        let tfRe = shRot.apply(tfUnrot.map(\.real))
        let tfIm = shRot.apply(tfUnrot.map(\.imag))
        let tfSHRot = zip(tfRe, tfIm).map { Complex128(real: $0, imag: $1) }
        let tfNorm = tfDirectRot.map(\.magnitudeSquared).reduce(0.0, +).squareRoot()
        let tfDiff = zip(tfSHRot, tfDirectRot).map { ($0 - $1).magnitudeSquared }.reduce(0.0, +).squareRoot()
        #expect(tfDiff / max(tfNorm, 1e-15) < 1e-11,
                "HOA frequency-domain SHRotation vs rotated room mismatch: \(tfDiff / max(tfNorm, 1e-15))")

        // (ii) Time-domain 16-channel HOA IR parity (`SHRotation` & `AmbisonicRotator3D` vs rotated room < 1e-11)
        let irUnrot = encoder.encodeImpulseResponses(
            imageSource: ismUnrot,
            emitter: baseEmitter,
            listenerPosition: listener,
            sampleRate: fs,
            duration: 0.08,
            includeFDN: false
        )
        let irDirectRot = encoder.encodeImpulseResponses(
            imageSource: ismRot,
            emitter: rotEmitter,
            listenerPosition: listener,
            sampleRate: fs,
            duration: 0.08,
            includeFDN: false
        )
        let irViaSHRot = encoder.rotate(ambisonics: irUnrot, rotation: rMat)

        var sumSqRef = 0.0
        var sumSqErr = 0.0
        for ch in 0..<16 {
            for (a, b) in zip(irViaSHRot[ch].samples, irDirectRot[ch].samples) {
                sumSqRef += b * b
                let d = a - b
                sumSqErr += d * d
            }
        }
        let relIRErr = sumSqErr.squareRoot() / max(sumSqRef.squareRoot(), 1e-15)
        #expect(relIRErr < 1e-11, "16ch ACN/SN3D SHRotation vs rotated room IR mismatch: \(relIRErr)")

        // Verify RT-safe `GA.AmbisonicRotator3D` matches `encoder.rotate` bit-for-bit
        let framesHOA = irUnrot[0].samples.count
        let rtRotator = try #require(GA.AmbisonicRotator3D(maxDegree: 3, initialRotation: rMat, crossfadeSamples: 64))
        var inPlanar = Array<Float64>(repeating: 0.0, count: 16 * framesHOA)
        var outPlanar = Array<Float64>(repeating: 0.0, count: 16 * framesHOA)
        for ch in 0..<16 {
            for f in 0..<framesHOA { inPlanar[ch * framesHOA + f] = irUnrot[ch].samples[f] }
        }
        inPlanar.withUnsafeBufferPointer { inB in
            outPlanar.withUnsafeMutableBufferPointer { outB in
                rtRotator.process(inputPlanar: inB.baseAddress!,
                                  inputStride: framesHOA,
                                  outputPlanar: outB.baseAddress!,
                                  outputStride: framesHOA,
                                  frames: framesHOA)
            }
        }
        var maxRTRotDiff = 0.0
        for ch in 0..<16 {
            for f in 0..<framesHOA {
                maxRTRotDiff = max(maxRTRotDiff, abs(outPlanar[ch * framesHOA + f] - irViaSHRot[ch].samples[f]))
            }
        }
        #expect(maxRTRotDiff < 1e-14, "RT AmbisonicRotator3D mismatch: \(maxRTRotDiff)")

        // (iii) Verify virtual-microphone decoding (`decode`) matches `MIMORoomProcessor` across omni, cardioid, hypercardioid & figure-8!
        let virtualMics = [
            GA.Transducer3D.omni(position: listener),
            GA.Transducer3D.cardioid(position: listener, direction: SIMD3(1, 0, 0)),
            GA.Transducer3D.hypercardioid(position: listener, direction: simd.normalize(SIMD3(0.4, 0.8, -0.2))),
            GA.Transducer3D.figure8(position: listener, direction: SIMD3(0, 1, 0)),
        ]
        let decodedMics = encoder.decode(ambisonics: irUnrot, receivers: virtualMics)
        let mimoRef = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 4))
        #expect(mimoRef.prepare(imageSource: ismUnrot, emitters: [baseEmitter], receivers: virtualMics, includeFDN: false))

        var impHOA = Array<Float64>(repeating: 0.0, count: framesHOA); impHOA[0] = 1.0
        var mimoOut = Array<Float64>(repeating: 0.0, count: 4 * framesHOA)
        mimoRef.render(acceleration: impHOA, pressure: &mimoOut, frames: framesHOA, channels: 4, stride: framesHOA, accumulate: false)

        for m in 0..<4 {
            let refSlice = mimoOut[(m * framesHOA)..<((m + 1) * framesHOA)]
            let decSlice = decodedMics[m].samples
            let normM = refSlice.map { $0 * $0 }.reduce(0.0, +).squareRoot()
            let errM = zip(refSlice, decSlice).map { ($0 - $1) * ($0 - $1) }.reduce(0.0, +).squareRoot()
            #expect(errM / max(normM, 1e-15) < 1e-11, "Virtual mic \(m) Ambisonic decode vs MIMORoomProcessor mismatch: \(errM / max(normM, 1e-15))")
        }

        // (iv) Verify `makeConvolver` (`DSP.MIMOConvolver` 16ch HOA with diffuse FDN enabled) runs cleanly
        let hoaConv = try #require(encoder.makeConvolver(
            imageSource: ismUnrot,
            emitters: [baseEmitter],
            listenerPosition: listener,
            sampleRate: fs,
            firLength: 4096,
            includeFDN: true
        ))
        var hoaConvOut = Array<Float64>(repeating: 0.0, count: 16 * 512)
        var imp512 = Array<Float64>(repeating: 0.0, count: 512); imp512[0] = 1.0
        hoaConv.process(inputInterleaved: imp512, outputPlanar: &hoaConvOut, outputChannels: 16, outputStride: 512, frames: 512)
        #expect(hoaConvOut.allSatisfy { $0.isFinite })
        #expect(hoaConvOut.map { $0 * $0 }.reduce(0.0, +) > 1e-6)
    }

    // MARK: - 4. `GA.HybridRoom3D` Axial Modes, `GA.CoupledSubEnclosure` Louver Sweep & `GA.EmitterCluster`

    @Test
    func hybridRoom3DAxialModesCrossoverCoupledSubEnclosureAndEmitterCluster() throws {
        // 4A) `GA.HybridRoom3D`: Sharp low-frequency axial room modes (`c0 / (2 Lx)`) + smooth GA tail above `crossoverHz`
        let fs = 16_000.0
        let c0 = 343.0
        let lx = 6.0, ly = 4.1, lz = 3.1
        let fAxialExact = c0 / (2.0 * lx) // 28.583333 Hz
        let crossover = 140.0

        let tetMesh = Geometry3D.TetrahedralMesh.box(
            min: .zero,
            max: SIMD3(lx, ly, lz),
            maxEdgeLength: 0.38
        )
        let hybrid = try #require(GA.HybridRoom3D(
            sampleRate: fs,
            emitterCount: 1,
            maxReceiverCount: 2,
            crossoverHz: crossover,
            maxLowFIRLength: 16_384,
            maxDelaySeconds: 0.35
        ))

        // Emitter near x = 0.4 m (antinode of (1,0,0) mode)
        // Receiver 0 near x = 5.6 m (opposite antinode of (1,0,0) mode!)
        // Receiver 1 at x = 3.0 m (exact mid-plane pressure node cos(π * 3 / 6) = 0 of (1,0,0) mode!)
        let em = GA.Transducer3D.omni(position: SIMD3(0.4, 0.6, 0.6))
        let rxAntinode = GA.Transducer3D.omni(position: SIMD3(5.6, 3.5, 2.5))
        let rxNode     = GA.Transducer3D.omni(position: SIMD3(3.0, 3.5, 2.5))

        let medium = GA.Medium(speedOfSound: c0, airDensity: 1.204, airAbsorption: .none)
        let lowLossMat = GA.Material(absorption: SIMD8(0.03, 0.04, 0.08, 0.14, 0.18, 0.22, 0.25, 0.28),
                                     scattering: SIMD8(repeating: 0.25))
        #expect(hybrid.prepare(mesh: tetMesh,
                               emitters: [em],
                               receivers: [rxAntinode, rxNode],
                               medium: medium,
                               material: { _ in lowLossMat },
                               firLength: 16_384,
                               maxModes: 64,
                               includeFDN: true))

        let f0Solved = try #require(hybrid.modalFrequenciesHz.first)
        let relFreqErr = abs(f0Solved - fAxialExact) / fAxialExact
        print(String(format: "HybridRoom3D fundamental mode: FEM=%.3f Hz vs exact c0/(2Lx)=%.3f Hz (err=%.2f%%, total modes=%d)",
                     f0Solved, fAxialExact, relFreqErr * 100.0, hybrid.modalFrequenciesHz.count))
        #expect(relFreqErr < 0.015, "Fundamental 3D axial room mode mismatch: \(f0Solved) vs \(fAxialExact)")

        // Render 16,384 samples (~1.024 s => ~0.98 Hz frequency resolution) in streaming 256-sample RT blocks
        let totalFrames = 16_384
        var impulse = Array<Float64>(repeating: 0.0, count: totalFrames)
        impulse[0] = 1.0
        var outPlanar = Array<Float64>(repeating: 0.0, count: 2 * totalFrames)
        let block = 256
        for start in stride(from: 0, to: totalFrames, by: block) {
            impulse.withUnsafeBufferPointer { inB in
                outPlanar.withUnsafeMutableBufferPointer { outB in
                    hybrid.render(acceleration: inB.baseAddress!.advanced(by: start),
                                  pressure: outB.baseAddress!.advanced(by: start),
                                  frames: block,
                                  channels: 2,
                                  stride: totalFrames,
                                  accumulate: false)
                }
            }
        }

        let irAnti = Array(outPlanar[0..<totalFrames])
        let irNode = Array(outPlanar[totalFrames..<(2 * totalFrames)])
        #expect(irAnti.allSatisfy { $0.isFinite } && irNode.allSatisfy { $0.isFinite })

        func dftMag(_ sig: Array<Float64>, freqHz: Float64) -> Float64 {
            let om = 2.0 * .pi * freqHz / fs
            var re = 0.0, im = 0.0
            for (n, s) in sig.enumerated() {
                let ang = om * Float64(n)
                re += s * Darwin.cos(ang)
                im -= s * Darwin.sin(ang)
            }
            return (re * re + im * im).squareRoot()
        }

        let magPeakAnti = dftMag(irAnti, freqHz: f0Solved)
        let magOffRes   = dftMag(irAnti, freqHz: 19.0)
        let magPeakNode = dftMag(irNode, freqHz: f0Solved)
        let magMidBand  = dftMag(irAnti, freqHz: crossover)
        let magHighGA   = dftMag(irAnti, freqHz: 850.0)

        print(String(format: "HybridRoom3D spectrum: |H(f1)|_anti=%.4e | |H(19Hz)|=%.4e | |H(f1)|_node=%.4e | |H(fc)|=%.4e | |H(850Hz)|=%.4e",
                     magPeakAnti, magOffRes, magPeakNode, magMidBand, magHighGA))

        #expect(magPeakAnti > magOffRes * 3.5, "Axial resonance at f1 must stand sharply above off-resonance trough")
        #expect(magPeakAnti > magPeakNode * 8.0, "Mid-plane x=Lx/2 node must exhibit strong standing-wave null at f1")
        #expect(magMidBand > 1e-4 && magHighGA > 1e-4, "Crossover region & GA high-frequency region must both carry smooth energy")

        // 4B) `GA.CoupledSubEnclosure` (Swell Box): Louver sweep `0 -> 1` occlusion, HF roll-off & clickless modulation
        let swell = try #require(GA.CoupledSubEnclosure(
            sampleRate: 48_000.0,
            channelCount: 2,
            subT60: 0.45,
            initialOpening: 0.0,
            closedTransmission: 0.08,
            closedCutoffHz: 240.0,
            openCutoffHz: 16_000.0,
            diffuseBleed: 0.30,
            slewSeconds: 0.010
        ))

        let chordFrames = 4096
        var richChord = Array<Float64>(repeating: 0.0, count: chordFrames * 2)
        for n in 0..<chordFrames {
            let t = Float64(n) / 48_000.0
            // Organ principal + bright reed harmonics (110 Hz + 220 Hz + 1760 Hz + 3520 Hz + 5280 Hz)
            let lf = Darwin.sin(2.0 * .pi * 110.0 * t) + 0.7 * Darwin.sin(2.0 * .pi * 220.0 * t)
            let hf = 0.6 * Darwin.sin(2.0 * .pi * 1760.0 * t)
                   + 0.5 * Darwin.sin(2.0 * .pi * 3520.0 * t)
                   + 0.4 * Darwin.sin(2.0 * .pi * 5280.0 * t)
            richChord[2 * n + 0] = lf + hf
            richChord[2 * n + 1] = 0.8 * lf + 0.9 * hf
        }

        swell.opening = 0.0
        swell.reset()
        let closedOut = swell.process(richChord, frames: chordFrames)

        swell.opening = 1.0
        swell.reset()
        let openOut = swell.process(richChord, frames: chordFrames)

        let closedEnergy = closedOut[2048..<closedOut.count].map { $0 * $0 }.reduce(0.0, +)
        let openEnergy   = openOut[2048..<openOut.count].map { $0 * $0 }.reduce(0.0, +)
        #expect(openEnergy > closedEnergy * 12.0,
                "Open swell box must transmit >10 dB more broadband energy than closed box (open=\(openEnergy), closed=\(closedEnergy))")

        // Measure first-difference (HF proxy) to RMS ratio: closed shutters must strongly lowpass-muffle harmonics!
        func hfDiffRatio(_ interleaved: Array<Float64>) -> Float64 {
            var diffE = 0.0, sigE = 0.0
            for f in 1025..<chordFrames {
                let d = interleaved[2 * f] - interleaved[2 * (f - 1)]
                diffE += d * d
                sigE += interleaved[2 * f] * interleaved[2 * f]
            }
            return diffE / max(sigE, 1e-30)
        }
        #expect(hfDiffRatio(openOut) > hfDiffRatio(closedOut) * 6.0,
                "Closed swell shutters must strongly lowpass-occlude upper harmonics")

        // Live pedal sweep `0.0 -> 1.0` across 64-sample blocks must be completely click-free
        swell.opening = 0.0
        swell.reset()
        var sweptOut = Array<Float64>(repeating: 0.0, count: chordFrames * 2)
        for start in stride(from: 0, to: chordFrames, by: 64) {
            swell.opening = Float64(start) / Float64(chordFrames - 64)
            richChord.withUnsafeBufferPointer { inB in
                sweptOut.withUnsafeMutableBufferPointer { outB in
                    swell.process(inputInterleaved: inB.baseAddress!.advanced(by: start * 2),
                                  outputInterleaved: outB.baseAddress!.advanced(by: start * 2),
                                  frames: 64)
                }
            }
        }
        #expect(sweptOut.allSatisfy { $0.isFinite })
        let maxSweepStep = (1..<chordFrames).map { abs(sweptOut[2 * $0] - sweptOut[2 * ($0 - 1)]) }.max() ?? 0.0
        let openMaxStep  = (1..<chordFrames).map { abs(openOut[2 * $0] - openOut[2 * ($0 - 1)]) }.max() ?? 1e-6
        #expect(maxSweepStep < openMaxStep * 1.5, "Live swell pedal sweep produced discontinuity: \(maxSweepStep) vs \(openMaxStep)")

        // 4C) `GA.EmitterCluster`: 120-pipe spatial Organ chest -> 8 `Transducer3D` anchors with exact energy conservation
        let voiceCount = 120
        let anchorCount = 8
        let pipePositions: Array<SIMD3<Float64>> = (0..<voiceCount).map { i in
            let u = Float64(i) / Float64(voiceCount - 1)
            let x = 1.0 + 6.0 * u
            let y = 2.0 + 1.2 * Darwin.sin(4.0 * .pi * u)
            let z = 2.5 + 1.5 * Float64(i % 5) * 0.25
            return SIMD3(x, y, z)
        }
        let cluster = try #require(GA.EmitterCluster(
            voicePositions: pipePositions,
            anchorCount: anchorCount,
            maxAnchorsPerVoice: 4,
            normalization: .energyPreserving
        ))
        #expect(cluster.anchors.count == anchorCount)

        // Verify per-voice weight L2 norm == 1.0 to machine precision
        for v in 0..<voiceCount {
            let wPairs = cluster.weights(forVoice: v)
            #expect(!wPairs.isEmpty && wPairs.count <= 4)
            let sumSq = wPairs.map { $0.weight * $0.weight }.reduce(0.0, +)
            #expect(abs(sumSq - 1.0) < 1e-14, "Voice \(v) weights failed energy conservation: sumSq=\(sumSq)")
        }

        // Verify stream energy conservation for single active voice & interleaved-vs-planar bit-for-bit parity
        let testFrames = 256
        var voicesInterleaved = Array<Float64>(repeating: 0.0, count: testFrames * voiceCount)
        var voicesPlanar = Array<Float64>(repeating: 0.0, count: voiceCount * testFrames)
        let activeVoice = 73
        var inputEnergy = 0.0
        for f in 0..<testFrames {
            let s = Darwin.sin(2.0 * .pi * 7.0 * Float64(f) / Float64(testFrames))
            voicesInterleaved[f * voiceCount + activeVoice] = s
            voicesPlanar[activeVoice * testFrames + f] = s
            inputEnergy += s * s
        }

        var anchorsA = Array<Float64>(repeating: 0.0, count: testFrames * anchorCount)
        var anchorsB = Array<Float64>(repeating: 0.0, count: testFrames * anchorCount)
        cluster.project(voicesInterleaved: voicesInterleaved, anchorsInterleaved: &anchorsA, frames: testFrames)
        cluster.project(voicesPlanar: voicesPlanar, voiceStride: testFrames, anchorsInterleaved: &anchorsB, frames: testFrames)

        let maxProjDiff = zip(anchorsA, anchorsB).map { abs($0 - $1) }.max() ?? 0.0
        #expect(maxProjDiff < 1e-15, "Interleaved vs planar EmitterCluster.project mismatch: \(maxProjDiff)")

        let outputEnergy = anchorsA.map { $0 * $0 }.reduce(0.0, +)
        #expect(abs(outputEnergy - inputEnergy) / inputEnergy < 1e-13,
                "EmitterCluster projected stream energy \(outputEnergy) != input energy \(inputEnergy)")
    }

    // MARK: - 7. External `OpaquePointer` Staging & BVH Ray-Trace Echogram Late-Tail FDN Calibration

    @Test
    func mimoStaticRawHandleStageAndRayTraceEchogramTailModulation() throws {
        let fs = 48_000.0
        let room = GA.ImageSource3D(
            roomSize: SIMD3(10.0, 12.0, 6.0),
            medium: .lossless,
            options: .init(maxOrder: 1, includeDirect: false)
        ) { _ in GA.Material(absorption: 0.18) }

        let mimo = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 2, crossfadeSeconds: 0.002))
        let em = GA.Transducer3D.omni(position: SIMD3(4.0, 4.0, 2.0))
        let rxBright = GA.Transducer3D.omni(position: SIMD3(6.0, 7.0, 2.2))
        let rxShadow = GA.Transducer3D.omni(position: SIMD3(6.0, 7.0, 2.2))

        // Construct synthetic BVH echograms: rxBright sees 16x more late-tail energy than rxShadow
        let binCount = 60
        let binDur = 0.005 // 300 ms total
        var binsBright = Array<SIMD8<Float64>>(repeating: .zero, count: binCount)
        var binsShadow = Array<SIMD8<Float64>>(repeating: .zero, count: binCount)
        for b in 8..<binCount {
            let env = exp(-Float64(b) * 0.06)
            binsBright[b] = SIMD8<Float64>(repeating: 1.60 * env)
            binsShadow[b] = SIMD8<Float64>(repeating: 0.10 * env)
        }
        let echoBright = GA.Echogram(binDuration: binDur, binCount: binCount, bins: binsBright)
        let echoShadow = GA.Echogram(binDuration: binDur, binCount: binCount, bins: binsShadow)

        // Stage directly into `mimo.rawHandle` via static `GA.MIMORoomProcessor.stage(into:...)`
        #expect(GA.MIMORoomProcessor.stage(
            into: mimo.rawHandle,
            sampleRate: fs,
            emitterCount: 1,
            maxReceiverCount: 2,
            imageSource: room,
            emitters: [em],
            receivers: [rxBright, rxShadow],
            rayTraceEchograms: [echoBright, echoShadow],
            directPath: .external(advanceSeconds: 0.0),
            includeFDN: true
        ))

        let nFrames = 8192
        var imp = Array<Float64>(repeating: 0.0, count: nFrames)
        imp[0] = 1.0
        var out = Array<Float64>(repeating: 0.0, count: 2 * nFrames)
        mimo.render(acceleration: imp, pressure: &out, frames: nFrames, channels: 2, stride: nFrames, accumulate: false)

        // Compare late FDN tail energy [2400 ..< 8192] (~50 ms .. 170 ms, purely FDN since maxOrder=1 finishes < 45 ms)
        let tail0 = out[2400..<nFrames].map { $0 * $0 }.reduce(0.0, +)
        let tail1 = out[(nFrames + 2400)..<(2 * nFrames)].map { $0 * $0 }.reduce(0.0, +)
        #expect(tail0 > 0.0 && tail1 > 0.0)
        #expect(tail0 > tail1 * 3.0, "BVH-bright receiver must have substantially stronger late FDN energy: \(tail0) vs \(tail1)")

        // Zero-energy echograms must fall back identically to `rayTraceEchograms: nil` (`rx.diffuseFieldGain`)
        let mimoZero = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 2, crossfadeSeconds: 0.002))
        let mimoNil  = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 2, crossfadeSeconds: 0.002))
        let zeroEcho = GA.Echogram(binDuration: binDur, binCount: binCount)
        #expect(mimoZero.prepare(
            imageSource: room,
            emitters: [em],
            receivers: [rxBright, rxShadow],
            rayTraceEchograms: [zeroEcho, zeroEcho],
            directPath: .external(advanceSeconds: 0.0),
            includeFDN: true
        ))
        #expect(mimoNil.prepare(
            imageSource: room,
            emitters: [em],
            receivers: [rxBright, rxShadow],
            rayTraceEchograms: nil,
            directPath: .external(advanceSeconds: 0.0),
            includeFDN: true
        ))
        var outZero = Array<Float64>(repeating: 0.0, count: 2 * nFrames)
        var outNil  = Array<Float64>(repeating: 0.0, count: 2 * nFrames)
        mimoZero.render(acceleration: imp, pressure: &outZero, frames: nFrames, channels: 2, stride: nFrames, accumulate: false)
        mimoNil.render(acceleration: imp, pressure: &outNil, frames: nFrames, channels: 2, stride: nFrames, accumulate: false)
        let maxFallbackDiff = zip(outZero, outNil).map { abs($0 - $1) }.max() ?? 1.0
        #expect(maxFallbackDiff < 1e-15, "Zero tail echogram must fall back identically to rx.diffuseFieldGain: diff=\(maxFallbackDiff)")

        // Verify `RoomDesign` / `GA.RoomDesign` presets, clamping, and monotonic RT60 decay progression
        let anechoicPreset = GA.RoomDesign()
        #expect(!anechoicPreset.enabled && anechoicPreset.decaySeconds == 0.0 && anechoicPreset.name == "Anechoic")
        let studio = try #require(RoomDesign.presets.first(where: { $0.name == "Recording Studio" })?.design)
        let hall = try #require(RoomDesign.presets.first(where: { $0.name == "Concert Hall" })?.design)
        let cathedral = try #require(RoomDesign.presets.first(where: { $0.name == "Cathedral" })?.design)
        #expect(studio.decaySeconds > 0.15 && studio.decaySeconds < hall.decaySeconds)
        #expect(hall.decaySeconds < cathedral.decaySeconds)
        var outOfBounds = cathedral
        outOfBounds.width = 500.0
        outOfBounds.walls = 0.0
        #expect(outOfBounds.limited.width == 36.0 && outOfBounds.limited.walls == 0.03)
    }

    // MARK: - 8. Cathedral Bounded Modal-Density Delays, Staggered Ray-to-Wall FDN & Recirculation-Safe Gain

    @Test
    func cathedralBoundedModalDensityDelaysStaggeredInjectionAndSabineGain() throws {
        let fs = 48_000.0
        let catSize = SIMD3<Float64>(26.0, 44.0, 23.0) // V = 26,312 m³, mfpSec ≈ 55.7 ms
        let catRoom = GA.ImageSource3D(
            roomSize: catSize,
            medium: .init(speedOfSound: 343.0, airDensity: 1.204, airAbsorption: .standard),
            options: .init(maxOrder: 1, includeDirect: true)
        ) { _ in GA.Material(absorption: 0.12) }

        let catFDN = catRoom.makeFDN(sampleRate: fs, lineCount: 16)
        #expect(catFDN.delayLengths.count == 16)
        // Clamped [0.015, 0.072] * [0.53 .. 1.67] keeps Cathedral delays <= ~4500 samples (~94 ms) instead of ~131 ms
        #expect(catFDN.delayLengths.min()! >= 1350 && catFDN.delayLengths.max()! <= 4550,
                "Cathedral FDN delays out of bounded modal-density range: \(catFDN.delayLengths)")

        let mimo = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: 1, maxReceiverCount: 2))
        let em = GA.Transducer3D.omni(position: SIMD3(13.0, 12.0, 1.5))
        let rxL = GA.Transducer3D.cardioid(position: SIMD3(12.2, 20.0, 1.7), direction: SIMD3(0, -1, 0))
        let rxR = GA.Transducer3D.cardioid(position: SIMD3(13.8, 20.0, 1.7), direction: SIMD3(0, -1, 0))
        #expect(mimo.prepare(imageSource: catRoom, emitters: [em], receivers: [rxL, rxR], directPath: .freeField, includeFDN: true))

        let nFrames = 16_384
        var imp = Array<Float64>(repeating: 0.0, count: nFrames); imp[0] = 1.0
        var out = Array<Float64>(repeating: 0.0, count: 2 * nFrames)
        mimo.render(acceleration: imp, pressure: &out, frames: nFrames, channels: 2, stride: nFrames, accumulate: false)

        // Direct + early window [0 ..< 8400] (includes 56m back-wall bounce at ~163 ms) vs pure FDN tail [9600 ..< 16384]
        let earlyE = out[0..<8400].map { $0 * $0 }.reduce(0.0, +)
        let lateL = Array(out[9600..<nFrames])
        let lateR = Array(out[(nFrames + 9600)..<(2 * nFrames)])
        let lateEL = lateL.map { $0 * $0 }.reduce(0.0, +)
        let lateER = lateR.map { $0 * $0 }.reduce(0.0, +)
        #expect(earlyE > 0.0 && lateEL > 0.0 && lateER > 0.0)
        // Recirculation-safe Sabine gain must not overdrive low-absorption Cathedral tail above direct+early energy
        #expect(lateEL < earlyE * 1.5, "Cathedral late tail over-driven relative to direct+early: late=\(lateEL) vs early=\(earlyE)")

        // Per-receiver phase decorrelation yields low L/R cross-correlation in the pure FDN tail
        let dotLR = zip(lateL, lateR).map(*).reduce(0.0, +)
        let corrLR = abs(dotLR) / max((lateEL * lateER).squareRoot(), 1e-30)
        #expect(corrLR < 0.35, "Stereo diffuse FDN taps must be spatially decorrelated: |corr|=\(corrLR)")
    }
}

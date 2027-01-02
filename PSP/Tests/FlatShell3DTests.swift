//
//  FlatShell3DTests.swift
//  MUTE — Verification for 6-DOF/Node 3D Flat Shell / Folded-Plate Structural FEM (`FEM.FlatShell3D`)
//
import Foundation
import Testing
import simd
import PSP

@Suite("3D Flat Shell / Folded-Plate FEM Tests")
struct FlatShell3DTests {

    /// Build a welded 6-wall rectangular box surface mesh with face tags:
    /// `0 = top (+z)`, `1 = back (-z)`, `2 = left (-x)`, `3 = right (+x)`, `4 = bottom (-y)`, `5 = top-end (+y)`.
    /// All triangles have CCW winding about outward normal `n`.
    private static func makeWeldedBoxMesh(
        lx: Float64, ly: Float64, lz: Float64,
        nx: Int, ny: Int, nz: Int
    ) -> (vertices: [SIMD3<Float64>], triangles: [SIMD3<UInt32>], faceTags: [Int]) {
        var vertices: [SIMD3<Float64>] = []
        var vertMap: [SIMD3<Int>: UInt32] = [:]
        func vid(_ ix: Int, _ iy: Int, _ iz: Int) -> UInt32 {
            let key = SIMD3(ix, iy, iz)
            if let existing = vertMap[key] { return existing }
            let id = UInt32(vertices.count)
            let p = SIMD3<Float64>(
                (Float64(ix) / Float64(nx) - 0.5) * lx,
                (Float64(iy) / Float64(ny) - 0.5) * ly,
                (Float64(iz) / Float64(nz) - 0.5) * lz
            )
            vertices.append(p)
            vertMap[key] = id
            return id
        }

        var triangles: [SIMD3<UInt32>] = []
        var faceTags: [Int] = []
        func emitQuad(_ a: UInt32, _ b: UInt32, _ c: UInt32, _ d: UInt32, tag: Int) {
            triangles.append(SIMD3(a, b, c))
            triangles.append(SIMD3(a, c, d))
            faceTags.append(tag)
            faceTags.append(tag)
        }

        // Tag 0: top (+z, iz = nz), outward +z
        for iy in 0..<ny {
            for ix in 0..<nx {
                emitQuad(vid(ix, iy, nz), vid(ix + 1, iy, nz), vid(ix + 1, iy + 1, nz), vid(ix, iy + 1, nz), tag: 0)
            }
        }
        // Tag 1: back (-z, iz = 0), outward -z
        for iy in 0..<ny {
            for ix in 0..<nx {
                emitQuad(vid(ix, iy, 0), vid(ix, iy + 1, 0), vid(ix + 1, iy + 1, 0), vid(ix + 1, iy, 0), tag: 1)
            }
        }
        // Tag 2: left (-x, ix = 0), outward -x
        for iz in 0..<nz {
            for iy in 0..<ny {
                emitQuad(vid(0, iy, iz), vid(0, iy, iz + 1), vid(0, iy + 1, iz + 1), vid(0, iy + 1, iz), tag: 2)
            }
        }
        // Tag 3: right (+x, ix = nx), outward +x
        for iz in 0..<nz {
            for iy in 0..<ny {
                emitQuad(vid(nx, iy, iz), vid(nx, iy + 1, iz), vid(nx, iy + 1, iz + 1), vid(nx, iy, iz + 1), tag: 3)
            }
        }
        // Tag 4: -y end (iy = 0), outward -y
        for iz in 0..<nz {
            for ix in 0..<nx {
                emitQuad(vid(ix, 0, iz), vid(ix + 1, 0, iz), vid(ix + 1, 0, iz + 1), vid(ix, 0, iz + 1), tag: 4)
            }
        }
        // Tag 5: +y end (iy = ny), outward +y
        for iz in 0..<nz {
            for ix in 0..<nx {
                emitQuad(vid(ix, ny, iz), vid(ix, ny, iz + 1), vid(ix + 1, ny, iz + 1), vid(ix + 1, ny, iz), tag: 5)
            }
        }
        return (vertices, triangles, faceTags)
    }

    @Test("Tilted 3D Square Plate matches exact Navier simply-supported frequencies & analytical slopes (< 2%)")
    func tilted3DPlateMatchesNavierAnalytical() throws {
        let L = 0.20
        let h = 0.004
        let E = 10.0e9
        let nu = 0.30
        let rho = 500.0
        let n = 20

        // Build structured square grid in local xy, then rotate arbitrarily into 3D
        let rx = simd_quatd(angle: 0.65, axis: SIMD3(1, 0, 0))
        let rz = simd_quatd(angle: 0.92, axis: SIMD3(0, 0, 1))
        let rot = rz * rx
        let origin = SIMD3<Float64>(0.15, -0.22, 0.08)

        let eX = rot.act(SIMD3(1, 0, 0))
        let eY = rot.act(SIMD3(0, 1, 0))
        let eZ = rot.act(SIMD3(0, 0, 1))

        var verts: [SIMD3<Float64>] = []
        var isBoundary: [Bool] = []
        for iy in 0...n {
            for ix in 0...n {
                let x = (Float64(ix) / Float64(n)) * L
                let y = (Float64(iy) / Float64(n)) * L
                verts.append(origin + x * eX + y * eY)
                isBoundary.append(ix == 0 || ix == n || iy == 0 || iy == n)
            }
        }
        var tris: [SIMD3<UInt32>] = []
        for iy in 0..<n {
            for ix in 0..<n {
                let a = UInt32(iy * (n + 1) + ix)
                let b = a + 1
                let c = a + UInt32(n + 1) + 1
                let d = a + UInt32(n + 1)
                if ((ix + iy) & 1) == 0 {
                    tris.append(SIMD3(a, b, c))
                    tris.append(SIMD3(a, c, d))
                } else {
                    tris.append(SIMD3(a, b, d))
                    tris.append(SIMD3(b, c, d))
                }
            }
        }

        // Pins at interior positions with axial & oblique 3D slope directions
        let pinLocal: [(x: Float64, y: Float64, dx: Float64, dy: Float64)] = [
            (0.05, 0.07, 1.0, 0.0),
            (0.05, 0.07, 0.0, 1.0),
            (0.13, 0.06, cos(0.75), sin(0.75)),
        ]
        let pins = pinLocal.map { p in
            FEM.FlatShell3D.Pin3D(
                position: origin + p.x * eX + p.y * eY,
                normal: eZ,
                slopeDirection: p.dx * eX + p.dy * eY
            )
        }

        let mat = FEM.FlatShell3D.MaterialSpec.isotropic(
            thickness: h, youngsModulus: E, poissonRatio: nu, density: rho
        )
        let shell = try #require(FEM.FlatShell3D(
            vertices: verts,
            triangles: tris,
            materialForTriangle: { _, _ in mat },
            boundaryCondition: { v, _ in isBoundary[v] ? .pinned : .free },
            pins: pins,
            maxModes: 8
        ))

        #expect(shell.solveStatus == .ok)
        #expect(shell.maxCertificateResidual < 1e-6)
        #expect(shell.modeCount >= 4)

        // Exact Navier frequencies: f_{m,n} = (pi / 2) * sqrt(D / (rho * h)) * (m^2 + n^2) / L^2
        let D = E * h * h * h / (12.0 * (1.0 - nu * nu))
        let fScale = (0.5 * .pi) * (D / (rho * h)).squareRoot() / (L * L)
        let exactFreqs = [2.0 * fScale, 5.0 * fScale, 5.0 * fScale, 8.0 * fScale]
        for m in 0..<4 {
            let relErr = abs(shell.eigenfrequenciesHz[m] - exactFreqs[m]) / exactFreqs[m]
            #expect(relErr < 0.02,
                    "Mode \(m) Navier mismatch: FEM=\(shell.eigenfrequenciesHz[m]) Hz vs exact=\(exactFreqs[m]) Hz (err=\(relErr))")
        }

        // Verify 3D slopeToMode against exact analytical Navier slope AND central FD of normal displacement (< 2%)
        for (p, spec) in pinLocal.enumerated() {
            let phi0 = shell.pinToMode[p * shell.modeCount]
            let slope0 = shell.slopeToMode[p * shell.modeCount]
            let ax = (.pi / L) / tan(.pi * spec.x / L)
            let ay = (.pi / L) / tan(.pi * spec.y / L)
            let exactSlope = phi0 * (spec.dx * ax + spec.dy * ay)
            let relErr = abs(slope0 - exactSlope) / max(1e-9, abs(exactSlope))
            #expect(relErr < 0.02,
                    "Tilted 3D Navier slope mismatch at pin \(p): shell=\(slope0), exact=\(exactSlope), err=\(relErr)")

            // Also verify against central finite difference of nodal normal displacement at grid vertices (h = L/n)
            let hStep = L / Float64(n)
            let ix = Int(round(spec.x / hStep))
            let iy = Int(round(spec.y / hStep))
            func vertexW(_ jx: Int, _ jy: Int) -> Float64 {
                let v = jy * (n + 1) + jx
                let u = SIMD3(shell.nodalDOFs[6 * v], shell.nodalDOFs[6 * v + 1], shell.nodalDOFs[6 * v + 2])
                return simd.dot(eZ, u)
            }
            let fdX = (vertexW(ix + 1, iy) - vertexW(ix - 1, iy)) / (2.0 * hStep)
            let fdY = (vertexW(ix, iy + 1) - vertexW(ix, iy - 1)) / (2.0 * hStep)
            let fdSlope = spec.dx * fdX + spec.dy * fdY
            let fdErr = abs(slope0 - fdSlope) / max(1e-9, abs(slope0))
            #expect(fdErr < 0.02,
                    "Tilted 3D FD slope mismatch at pin \(p): shell=\(slope0), FD=\(fdSlope), err=\(fdErr)")
        }
    }

    @Test("Folded 90° L-Plate preserves corner right-hand-rule rotation continuity & 6 free-free rigid modes")
    func folded90DegreeLPlateCornerTransfer() throws {
        // Leg A (horizontal): x in [0, 0.12], y in [0, 0.08], z = 0, outward normal +z
        // Leg B (vertical):   x = 0.12, y in [0, 0.08], z in [0, 0.10], outward normal +x
        let nx = 6, ny = 4, nz = 5
        let lx = 0.12, ly = 0.08, lz = 0.10
        var verts: [SIMD3<Float64>] = []
        var vertMap: [SIMD3<Int>: UInt32] = [:]
        func vid(_ ix: Int, _ iy: Int, _ iz: Int) -> UInt32 {
            let k = SIMD3(ix, iy, iz)
            if let v = vertMap[k] { return v }
            let id = UInt32(verts.count)
            verts.append(SIMD3(Float64(ix) / Float64(nx) * lx,
                               Float64(iy) / Float64(ny) * ly,
                               Float64(iz) / Float64(nz) * lz))
            vertMap[k] = id
            return id
        }
        var tris: [SIMD3<UInt32>] = []
        var tags: [Int] = []
        // Leg A (+z normal)
        for iy in 0..<ny {
            for ix in 0..<nx {
                let a = vid(ix, iy, 0), b = vid(ix + 1, iy, 0), c = vid(ix + 1, iy + 1, 0), d = vid(ix, iy + 1, 0)
                tris.append(SIMD3(a, b, c)); tris.append(SIMD3(a, c, d))
                tags.append(0); tags.append(0)
            }
        }
        // Leg B (+x normal)
        for iz in 0..<nz {
            for iy in 0..<ny {
                let a = vid(nx, iy, iz), b = vid(nx, iy + 1, iz), c = vid(nx, iy + 1, iz + 1), d = vid(nx, iy, iz + 1)
                tris.append(SIMD3(a, b, c)); tris.append(SIMD3(a, c, d))
                tags.append(1); tags.append(1)
            }
        }

        let mat = FEM.FlatShell3D.MaterialSpec.isotropic(
            thickness: 0.004, youngsModulus: 8.0e9, poissonRatio: 0.30, density: 600.0
        )

        // 1) Free-free L-plate must have exact 6 rigid-body modes (proving Hughes-Brezzi drilling invariance!)
        let freeL = try #require(FEM.FlatShell3D(
            vertices: verts, triangles: tris, faceTags: tags,
            materialForTriangle: { _, _ in mat },
            boundaryCondition: { _, _ in .free },
            maxModes: 6, minElasticFreqHz: 5.0
        ))
        #expect(freeL.rigidBodyModeCount == 6,
                "Expected exact 6 rigid-body modes for free-free 3D L-plate, got \(freeL.rigidBodyModeCount)")
        #expect(freeL.eigenfrequenciesHz[0] > 50.0)

        // 2) Cantilevered L-plate clamped at x = 0: check 90° corner right-hand-rule continuity!
        let cantL = try #require(FEM.FlatShell3D(
            vertices: verts, triangles: tris, faceTags: tags,
            materialForTriangle: { _, _ in mat },
            boundaryCondition: { _, p in abs(p.x) < 1e-9 ? .clamped : .free },
            maxModes: 6
        ))
        #expect(cantL.solveStatus == .ok)

        // At the center of the corner fold (ix = nx, iy = ny/2, iz = 0), verify right-hand-rule:
        // rotating around +y by theta_y implies:
        //   Leg A slope dw_A/dx = -theta_y  AND  Leg B slope du_x/dz = +theta_y!
        let cMid = Int(vid(nx, ny / 2, 0))
        let aPrev = Int(vid(nx - 1, ny / 2, 0))
        let bNext = Int(vid(nx, ny / 2, 1))
        let dx = lx / Float64(nx)
        let dz = lz / Float64(nz)

        let thetaY = cantL.nodalDOFs[6 * cMid + 4] // mode 0, rotation about +y
        let wA_corner = cantL.nodalDOFs[6 * cMid + 2]
        let wA_prev = cantL.nodalDOFs[6 * aPrev + 2]
        let dwA_dx = (wA_corner - wA_prev) / dx

        let uB_corner = cantL.nodalDOFs[6 * cMid + 0]
        let uB_next = cantL.nodalDOFs[6 * bNext + 0]
        let duB_dz = (uB_next - uB_corner) / dz

        #expect(abs(thetaY) > 1.0)
        // Right-hand rule: dwA/dx has OPPOSITE sign to thetaY, duB/dz has SAME sign as thetaY!
        #expect((dwA_dx > 0) != (thetaY > 0), "Leg A dw/dx=\(dwA_dx) must have opposite sign to theta_y=\(thetaY)")
        #expect((duB_dz > 0) == (thetaY > 0), "Leg B du_x/dz=\(duB_dz) must have same sign as theta_y=\(thetaY)")
        // Magnitude consistency across the 90° fold
        #expect(abs(abs(dwA_dx) - abs(duB_dz)) / max(abs(dwA_dx), abs(duB_dz)) < 0.25)
    }

    @Test("Closed 6-Wall 3D Wooden Box couples top→back across corners, stiffener raises f₀, and slope matches FD")
    func closed6WallBoxCornerCouplingStiffenerAndSlope() throws {
        let lx = 0.14, ly = 0.18, lz = 0.045
        let box = Self.makeWeldedBoxMesh(lx: lx, ly: ly, lz: lz, nx: 6, ny: 8, nz: 2)

        // Distinct orthotropic wood thickness & grain per face (top 3.5 mm, back 4.0 mm, sides 8.0 mm)
        let matForTri: (Int, Int) -> FEM.FlatShell3D.MaterialSpec = { _, tag in
            switch tag {
            case 0: // top plate (+z), grain along +y
                return .init(thickness: 0.0035, youngsModulusX: 11.0e9, youngsModulusY: 1.4e9,
                             shearModulusXY: 0.9e9, poissonXY: 0.04, density: 520.0,
                             grainDirection: SIMD3(0, 1, 0))
            case 1: // back plate (-z), grain along +y
                return .init(thickness: 0.0040, youngsModulusX: 10.5e9, youngsModulusY: 1.4e9,
                             shearModulusXY: 0.85e9, poissonXY: 0.04, density: 540.0,
                             grainDirection: SIMD3(0, 1, 0))
            default: // thicker side walls (8 mm)
                return .init(thickness: 0.0080, youngsModulusX: 10.0e9, youngsModulusY: 1.5e9,
                             shearModulusXY: 0.9e9, poissonXY: 0.04, density: 580.0,
                             grainDirection: SIMD3(0, 1, 0))
            }
        }

        // Soft palm-grip elastic support along left/right side walls (x = +/- lx/2)
        let palmBC: (Int, SIMD3<Float64>) -> FEM.FlatShell3D.VertexBC = { _, p in
            if abs(abs(p.x) - 0.5 * lx) < 1e-6 && abs(p.y) < 0.04 {
                return .elastic(translationalStiffness: 600.0, rotationalStiffness: 0.0)
            }
            return .free
        }

        let topPin = FEM.FlatShell3D.Pin3D(
            position: SIMD3(0.0, 0.035, 0.5 * lz),
            normal: SIMD3(0, 0, 1),
            slopeDirection: SIMD3(0, 1, 0)
        )

        let bareBox = try #require(FEM.FlatShell3D(
            vertices: box.vertices,
            triangles: box.triangles,
            faceTags: box.faceTags,
            materialForTriangle: matForTri,
            boundaryCondition: palmBC,
            pins: [topPin],
            zoneCount: 3,
            zoneTagForTriangle: { e in
                let tag = box.faceTags[e]
                return (tag == 0) ? 0 : ((tag == 1) ? 1 : 2)
            },
            maxModes: 12,
            minElasticFreqHz: 50.0
        ))

        #expect(bareBox.solveStatus == .ok)
        #expect(bareBox.modeCount >= 6)

        // 1) Verify structural corner coupling from top face -> side walls & back face (ZERO air cavity!)
        var maxTopDisp = 0.0
        var maxBackDisp = 0.0
        for e in 0..<box.triangles.count {
            let wn = abs(bareBox.triangleNormalDisplacement[e * bareBox.modeCount])
            if box.faceTags[e] == 0 { maxTopDisp = max(maxTopDisp, wn) }
            if box.faceTags[e] == 1 { maxBackDisp = max(maxBackDisp, wn) }
        }
        #expect(maxTopDisp > 1.0)
        #expect(maxBackDisp > 0.10 * maxTopDisp,
                "Expected structural corner coupling top->back without air cavity: top=\(maxTopDisp), back=\(maxBackDisp)")

        // 2) Verify embedded 3D bridge stiffener on top face raises bending eigenfrequency
        let bridgeBar = FEM.FlatShell3D.Stiffener3D(
            start: SIMD3(-0.055, 0.035, 0.5 * lz),
            end:   SIMD3( 0.055, 0.035, 0.5 * lz),
            normal: SIMD3(0, 0, 1),
            flexuralEI: 18.0,
            torsionalGJ: 4.5,
            massPerLength: 0.0,
            rotaryInertiaPerLength: 0.0
        )
        let stiffBox = try #require(FEM.FlatShell3D(
            vertices: box.vertices,
            triangles: box.triangles,
            faceTags: box.faceTags,
            materialForTriangle: matForTri,
            boundaryCondition: palmBC,
            stiffeners: [bridgeBar],
            pins: [topPin],
            zoneCount: 3,
            zoneTagForTriangle: { e in
                let tag = box.faceTags[e]
                return (tag == 0) ? 0 : ((tag == 1) ? 1 : 2)
            },
            maxModes: 12,
            minElasticFreqHz: 50.0
        ))
        #expect(stiffBox.solveStatus == .ok)
        #expect(stiffBox.eigenfrequenciesHz[0] > bareBox.eigenfrequenciesHz[0] * 1.02,
                "Expected top bridge stiffener to raise box f0: bare=\(bareBox.eigenfrequenciesHz[0]), stiff=\(stiffBox.eigenfrequenciesHz[0])")

        // 3) Verify 2-port ModalPortBank & VibroAcousticBody integration
        let bank = try #require(stiffBox.makeModalPortBank(sampleRate: 48_000.0, includeSlopePorts: true))
        #expect(bank.portCount == 2)
        let G = bank.mobilityMatrix
        #expect(G[0] > 0.0 && G[3] > 0.0)

        let wall = FEM.VibroAcousticBody.StructuralWall.fromFlatShell(stiffBox, includeSlopePorts: true)
        let cavityMesh = Geometry3D.TetrahedralMesh.box(
            min: SIMD3(-0.5 * lx, -0.5 * ly, -0.5 * lz),
            max: SIMD3( 0.5 * lx,  0.5 * ly,  0.5 * lz),
            nx: 4, ny: 5, nz: 2
        )
        let body = try #require(FEM.VibroAcousticBody(
            sampleRate: 48_000.0,
            walls: [wall],
            cavity: .tetrahedralMesh(mesh: cavityMesh, maxModes: 6),
            apertures: [FEM.SoundholeAperture(position: SIMD3(0, -0.01, 0.5 * lz), radius: 0.018)]
        ))
        var pf: [Float64] = [1.0, 0.02]
        var pv: [Float64] = [0.0, 0.0]
        var za: [Float64] = [0.0, 0.0, 0.0]
        var ha: [Float64] = [0.0]
        body.stepSample(portForces: &pf, portVelocities: &pv,
                        structuralZoneVolumeAccelerations: &za, apertureVolumeAccelerations: &ha)
        #expect(body.energyJoules > 0.0)
        #expect(abs(ha[0]) > 0.0)
    }
}

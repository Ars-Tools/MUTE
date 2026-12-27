//
//  GeometryDesignTests.swift
//  MUTE — Verification of 2D/3D Geometry Design Builders & End-to-End FEM / BEM Integration
//
import Foundation
import Numerics
import Testing
import simd
@testable import PSP

@Suite
struct GeometryDesignTestCases {

    private static func relativeL2Error(_ actual: Array<Complex128>, _ expected: Array<Complex128>) -> Float64 {
        precondition(actual.count == expected.count)
        var num = 0.0
        var den = 0.0
        for (a, e) in zip(actual, expected) {
            num += (a - e).magnitudeSquared
            den += e.magnitudeSquared
        }
        return sqrt(num / max(den, 1e-30))
    }

    // MARK: - 2D Design Builders & Polygon Meshing

    @Test
    func design2DPrimitivesPolygonAndContour() {
        // 1) Rectangle from origin + size + mesh width
        let rect = Geometry2D.Triangulation.rectangle(size: SIMD2(2.0, 1.5), maxEdgeLength: 0.25)
        #expect(abs(rect.totalArea - 3.0) < 1e-12)
        #expect(Set(rect.boundaryEdges.map(\.tag)) == [0, 1, 2, 3])

        // 2) Square-to-disk smooth triangulation
        let disk = Geometry2D.Triangulation.disk(radius: 1.0, maxEdgeLength: 0.15)
        #expect(abs(disk.totalArea - .pi) / .pi < 5e-3, "2D disk area: \(disk.totalArea)")
        for t in disk.triangles {
            let v0 = disk.vertices[Int(t.x)]
            let v1 = disk.vertices[Int(t.y)]
            let v2 = disk.vertices[Int(t.z)]
            let det = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x)
            #expect(det > 0, "All disk triangles must be strictly CCW")
        }

        // 3) Concentric ring
        let ring = Geometry2D.Triangulation.ring(innerRadius: 0.4, outerRadius: 1.0, maxEdgeLength: 0.1)
        let ringAreaExact = .pi * (1.0 - 0.16)
        #expect(abs(ring.totalArea - ringAreaExact) / ringAreaExact < 1e-2)
        #expect(Set(ring.boundaryEdges.map(\.tag)) == [0, 1])

        // 4) L-shaped room polygon
        let lRoom = Geometry2D.Triangulation.lShapedRoom(width: 2.0, depth: 1.6,
                                                         cutoutWidth: 0.8, cutoutDepth: 0.7,
                                                         maxEdgeLength: 0.15)
        let lAreaExact = 2.0 * 1.6 - 0.8 * 0.7
        #expect(abs(lRoom.totalArea - lAreaExact) < 1e-9, "L-room area: \(lRoom.totalArea) vs \(lAreaExact)")
        #expect(Set(lRoom.boundaryEdges.map(\.tag)) == [0, 1, 2, 3, 4, 5])

        // 5) Polygon with interior hole (pillar)
        let outer = [SIMD2<Float64>(0, 0), SIMD2(2, 0), SIMD2(2, 2), SIMD2(0, 2)]
        let pillar = [SIMD2<Float64>(0.8, 0.8), SIMD2(1.2, 0.8), SIMD2(1.2, 1.2), SIMD2(0.8, 1.2)]
        let holed = Geometry2D.Triangulation.polygon(outer, holes: [pillar], maxEdgeLength: 0.15)
        let holedAreaExact = 4.0 - 0.16
        #expect(abs(holed.totalArea - holedAreaExact) < 1e-9, "Holed room area: \(holed.totalArea) vs \(holedAreaExact)")
        #expect(Set(holed.boundaryEdges.map(\.tag)) == [0, 1, 2, 3, 4])

        // 6) Parametric contour combining Line + Arc (D-shaped studio; Arc θ is in turns [0, 1))
        let dContour: Array<any Geometry2D.Edge> = [
            Geometry2D.Line(pₛ: SIMD2<Float32>(0, 1), pₜ: SIMD2<Float32>(0, -1)),
            Geometry2D.Arc(x: 0, y: 0, r: 1, θ: -0.25...0.25),
        ]
        let dMesh = Geometry2D.Triangulation.fromContour(dContour, maxEdgeLength: 0.12)
        let halfDiskArea = 0.5 * .pi
        #expect(abs(dMesh.totalArea - halfDiskArea) / halfDiskArea < 1e-2)
        #expect(Set(dMesh.boundaryEdges.map(\.tag)) == [0, 1])
    }

    @Test
    func lShapedAndHoledRoom2DFEMvsBEMEndToEnd() throws {
        // 1) L-shaped 2D room: build ONCE and pass directly to BOTH FEM and BEM with an absorbing wall (tag 1)
        let k = 2.6
        let room = Geometry2D.Triangulation.lShapedRoom(width: 1.4, depth: 1.2,
                                                        cutoutWidth: 0.6, cutoutDepth: 0.5,
                                                        maxEdgeLength: 0.06)
        let source = SIMD2<Float64>(0.35, 0.35)
        let receivers = [
            SIMD2<Float64>(1.05, 0.35),
            SIMD2<Float64>(0.40, 0.90),
            SIMD2<Float64>(0.65, 0.55),
        ]

        let fem = try FEM.Helmholtz<Geometry2D>(wavenumber: k, mesh: room) { edge in
            edge.tag == 1 ? .impedance(wavenumber: k, admittance: 0.4) : .rigid
        }
        let bem = try BEM.Direct(wavenumber: k, triangulation: room, solver: .lu) { tag in
            tag == 1 ? .impedance(wavenumber: k, admittance: 0.4) : .rigid
        }

        let pFEM = try fem.evaluate(receivers: receivers, sources: [source])
        let pBEM = try bem.evaluate(receivers: receivers, sources: [source])
        let diff = Self.relativeL2Error(pFEM, pBEM)
        print(String(format: "2D L-Room (k=%.1f): FEM(DOFs=%d) vs BEM(DOFs=%d) diff=%.2e",
                     k, fem.nodeCount, bem.elementCount, diff))
        #expect(diff < 2.0e-2, "2D L-shaped room FEM vs BEM mismatch: \(diff)")

        // 2) Room with interior pillar (hole): build ONCE -> FEM vs BEM
        let outer = [SIMD2<Float64>(0, 0), SIMD2(1.2, 0), SIMD2(1.2, 1.0), SIMD2(0, 1.0)]
        let pillar = [SIMD2<Float64>(0.48, 0.38), SIMD2(0.72, 0.38), SIMD2(0.72, 0.62), SIMD2(0.48, 0.62)]
        let pillarRoom = Geometry2D.Triangulation.polygon(outer, holes: [pillar], maxEdgeLength: 0.03)

        let femH = try FEM.Helmholtz<Geometry2D>(wavenumber: 2.2, mesh: pillarRoom) { edge in
            edge.tag == 1 ? .impedance(wavenumber: 2.2, admittance: 0.3) : .rigid
        }
        let bemH = try BEM.Direct(wavenumber: 2.2, triangulation: pillarRoom, solver: .lu) { tag in
            tag == 1 ? .impedance(wavenumber: 2.2, admittance: 0.3) : .rigid
        }
        let srcH = SIMD2<Float64>(0.22, 0.25)
        let recH = [SIMD2<Float64>(0.95, 0.75), SIMD2<Float64>(0.25, 0.78), SIMD2<Float64>(0.95, 0.22)]
        let pFEMH = try femH.evaluate(receivers: recH, sources: [srcH])
        let pBEMH = try bemH.evaluate(receivers: recH, sources: [srcH])
        let diffH = Self.relativeL2Error(pFEMH, pBEMH)
        print(String(format: "2D Pillar Room (k=2.2): FEM(DOFs=%d) vs BEM(DOFs=%d) diff=%.2e",
                     femH.nodeCount, bemH.elementCount, diffH))
        #expect(diffH < 4.0e-2, "2D holed pillar room FEM vs BEM mismatch: \(diffH)")
    }

    // MARK: - 3D Sphere Cavity, Cylinder, Parametric Surfaces & Thin Disk

    @Test
    func design3DSphereCavityEigenmodeAndSurfacePrimitives() throws {
        // 1) Solid sphere tetrahedral mesh: positive Jacobians, exact spherical shell, accurate FEM eigenmode
        let radius = 1.0
        let sphereTet = Geometry3D.TetrahedralMesh.sphere(radius: radius, divisions: 10)
        let exactVol = (4.0 / 3.0) * .pi * radius * radius * radius
        #expect(abs(sphereTet.totalVolume - exactVol) / exactVol < 2.0e-2, "3D sphere tet volume: \(sphereTet.totalVolume)")

        // Every tetrahedron must have strictly positive signed volume
        for t in sphereTet.tetrahedra {
            let v0 = sphereTet.vertices[Int(t.x)]
            let v1 = sphereTet.vertices[Int(t.y)]
            let v2 = sphereTet.vertices[Int(t.z)]
            let v3 = sphereTet.vertices[Int(t.w)]
            let vol6 = simd.dot(v1 - v0, simd.cross(v2 - v0, v3 - v0))
            #expect(vol6 > 0, "Sphere tetrahedron must have positive signed volume")
        }

        // Every boundary vertex must lie strictly on the sphere of radius `radius`
        let bMesh = sphereTet.boundaryMesh
        for v in bMesh.vertices {
            #expect(abs(simd.length(v) - radius) < 1e-12)
        }

        // First non-trivial rigid spherical cavity acoustic eigenmode: j'_1(k*a) = 0 -> k*a = 2.0815759778
        let kExact = 2.0815759778
        let mode = try FEM.Helmholtz<Geometry3D>.eigenmode(mesh: sphereTet, around: 2.0)
        let kErr = abs(mode.wavenumber - kExact) / kExact
        print(String(format: "3D Sphere Cavity Eigenmode j'_1=0: FEM k=%.5f vs exact=%.5f (relErr=%.2e)",
                     mode.wavenumber, kExact, kErr))
        #expect(kErr < 2.0e-2, "3D rigid sphere cavity eigenmode error: \(kErr)")

        // 2) Cylinder tetrahedral mesh
        let cyl = Geometry3D.TetrahedralMesh.cylinder(radius: 0.5, height: 1.2, maxEdgeLength: 0.12)
        let cylVolExact = .pi * 0.25 * 1.2
        #expect(abs(cyl.totalVolume - cylVolExact) / cylVolExact < 2.0e-2)
        #expect(Set(cyl.boundaryFaces.map(\.tag)) == [0, 1, 2])

        // 3) UV sphere, ellipsoid, parametric torus, and circular thin baffle -> Indirect BEM
        let uvSph = Geometry3D.Mesh.uvSphere(radius: 1.0, maxEdgeLength: 0.25)
        #expect(abs(uvSph.surfaceArea - 4.0 * .pi) / (4.0 * .pi) < 2.5e-2)

        let torus = Geometry3D.Mesh.parametric(uRange: 0...(2 * .pi), vRange: 0...(2 * .pi),
                                               nu: 24, nv: 12, wrapU: true, wrapV: true) { u, v in
            let R = 1.0, r = 0.3
            return SIMD3((R + r * cos(v)) * cos(u), (R + r * cos(v)) * sin(u), r * sin(v))
        }
        let torusAreaExact = 4.0 * .pi * .pi * 1.0 * 0.3
        #expect(abs(torus.surfaceArea - torusAreaExact) / torusAreaExact < 3.0e-2)

        // Thin circular rigid baffle -> BEM.Indirect3D (.doubleLayer) antisymmetry check
        let baffle = Geometry3D.Mesh.disk(center: .zero, normal: SIMD3(0, 0, 1), radius: 1.0, maxEdgeLength: 0.25)
        let indBaffle = try BEM.Indirect(wavenumber: 2.0, mesh: baffle, condition: .rigid,
                                         options: .init(formulation: .doubleLayer),
                                         solver: .cpu(rtol: 1e-7))
        let sol = try indBaffle.solve(planeWaveDirection: SIMD3(0, 0, 1))
        let pFront = indBaffle.evaluateScattered(receivers: [SIMD3(0.2, -0.1, -1.0)], solution: sol)
        let pBack  = indBaffle.evaluateScattered(receivers: [SIMD3(0.2, -0.1,  1.0)], solution: sol)
        #expect(Self.relativeL2Error(pBack, pFront.map { -$0 }) < 1e-10)
    }

    // MARK: - 3D L-Shaped & Sloped-Ceiling Rooms: Single Geometry -> Both FEM & BEM

    @Test
    func lShapedAndSlopedCeilingRoom3DFEMvsBEMEndToEnd() throws {
        // 1) 3D L-shaped room built ONCE -> passed directly to BOTH FEM.Helmholtz and BEM.Direct
        let k = 2.2
        let lRoom = Geometry3D.TetrahedralMesh.lShapedRoom(
            width: 1.0, depth: 0.9,
            cutoutWidth: 0.45, cutoutDepth: 0.4,
            height: 0.7,
            maxEdgeLength: 0.16
        )
        let exactVol = (1.0 * 0.9 - 0.45 * 0.4) * 0.7
        #expect(abs(lRoom.totalVolume - exactVol) < 1e-9)
        // Wall tags 0..5, floor = 6, ceiling = 7
        #expect(Set(lRoom.boundaryFaces.map(\.tag)) == [0, 1, 2, 3, 4, 5, 6, 7])

        // Verify mesh is 100% conforming: boundary face count matches auto-extracted exterior face count
        let autoExtracted = Geometry3D.TetrahedralMesh.extractBoundaryFaces(vertices: lRoom.vertices,
                                                                            tetrahedra: lRoom.tetrahedra)
        #expect(autoExtracted.count == lRoom.boundaryFaces.count,
                "Extruded L-room must be 100% conforming (auto=\(autoExtracted.count), tagged=\(lRoom.boundaryFaces.count))")

        let source = SIMD3<Float64>(0.25, 0.25, 0.28)
        let receivers = [
            SIMD3<Float64>(0.75, 0.25, 0.42),
            SIMD3<Float64>(0.28, 0.68, 0.35),
            SIMD3<Float64>(0.45, 0.42, 0.48),
        ]

        // Absorbent floor (tag 6), rigid walls & ceiling
        let fem = try FEM.Helmholtz<Geometry3D>(wavenumber: k, mesh: lRoom) { face in
            face.tag == 6 ? .impedance(wavenumber: k, admittance: 0.35) : .rigid
        }
        let bem = try BEM.Direct(wavenumber: k, mesh: lRoom, solver: .hybrid(tolerance: 1e-4, rtol: 1e-7)) { tag in
            tag == 6 ? .impedance(wavenumber: k, admittance: 0.35) : .rigid
        }
        let pFEM = try fem.evaluate(receivers: receivers, sources: [source])
        let pBEM = try bem.evaluate(receivers: receivers, sources: [source])
        let diff = Self.relativeL2Error(pFEM, pBEM)
        print(String(format: "3D L-Room (k=%.1f): FEM(DOFs=%d) vs BEM(DOFs=%d) diff=%.2e",
                     k, fem.nodeCount, bem.elementCount, diff))
        #expect(diff < 5.0e-2, "3D L-shaped room FEM vs BEM mismatch: \(diff)")

        // 2) Sloped-ceiling studio room (extrusion with zTop(x, y))
        let floor = Geometry2D.Triangulation.rectangle(size: SIMD2(1.0, 0.8), maxEdgeLength: 0.16)
        let sloped = Geometry3D.TetrahedralMesh.extrude(
            floor,
            zBottom: { _ in 0.0 },
            zTop: { p in 0.6 + 0.3 * p.x }, // average height = 0.75
            maxEdgeLength: 0.16
        )
        let expectedSlopedVol = 1.0 * 0.8 * 0.75
        #expect(abs(sloped.totalVolume - expectedSlopedVol) < 1e-9)

        let autoSloped = Geometry3D.TetrahedralMesh.extractBoundaryFaces(vertices: sloped.vertices,
                                                                         tetrahedra: sloped.tetrahedra)
        #expect(autoSloped.count == sloped.boundaryFaces.count)

        let femS = try FEM.Helmholtz<Geometry3D>(wavenumber: 2.0, mesh: sloped) { face in
            face.tag == Geometry3D.BoxFace.ceiling ? .impedance(wavenumber: 2.0, admittance: 0.4) : .rigid
        }
        let bemS = try BEM.Direct(wavenumber: 2.0, mesh: sloped, solver: .hybrid(tolerance: 1e-4, rtol: 1e-7)) { tag in
            tag == Geometry3D.BoxFace.ceiling ? .impedance(wavenumber: 2.0, admittance: 0.4) : .rigid
        }
        let sSrc = SIMD3<Float64>(0.25, 0.30, 0.25)
        let sRec = [SIMD3<Float64>(0.75, 0.55, 0.45), SIMD3<Float64>(0.50, 0.25, 0.35)]
        let pFEMS = try femS.evaluate(receivers: sRec, sources: [sSrc])
        let pBEMS = try bemS.evaluate(receivers: sRec, sources: [sSrc])
        let diffS = Self.relativeL2Error(pFEMS, pBEMS)
        print(String(format: "3D Sloped-Ceiling Room (k=2.0): FEM(DOFs=%d) vs BEM(DOFs=%d) diff=%.2e",
                     femS.nodeCount, bemS.elementCount, diffS))
        #expect(diffS < 5.0e-2, "3D sloped-ceiling room FEM vs BEM mismatch: \(diffS)")
    }
}

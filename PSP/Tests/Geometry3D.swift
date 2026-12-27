//
//  Geometry3D.swift
//  MUTE
//
//  Created by Kota on 7/8/26.
//
import Testing
import simd
@testable import PSP

@Suite
struct Geometry3DTestCases {
    @Test
    func sizeExistenceContainer() {
        let j = Geometry3D.Tri.init(x₀: .zero, x₁: .zero, x₂: .zero)
        print(MemoryLayout<Geometry3D.Tri<Array>>.size)
        print(MemoryLayout.size(ofValue: j))
        #expect(MemoryLayout<Geometry3D.Tri<Array>>.size <= 24)
    }

    @Test
    func triangleSampleAndArea() {
        let triangle = Geometry3D.Tri(x₀: .zero,
                                      x₁: .init(1, 0, 0),
                                      x₂: .init(0, 1, 0))
        let sample = triangle.sample(at: .init(0.25, 0.5))
        #expect(sample.position == SIMD3<Float64>(0.25, 0.5, 0.0))
        #expect(sample.normal == SIMD3<Float64>(0.0, 0.0, 1.0))
        #expect(triangle.area == 0.5)
    }

    @Test
    func meshPrimitivesRefinementAndOBJ() throws {
        let box = Geometry3D.Mesh.box(center: .zero, size: SIMD3(2, 3, 4), maxEdgeLength: 1.0)
        #expect(abs(box.surfaceArea - 52.0) < 1e-12)
        // Verify outward normals on all box triangles
        for tri in box.triangles {
            #expect(dot(tri.centroid, tri.normal) > 0)
        }

        let sphere = Geometry3D.Mesh.sphere(radius: 1.5, maxEdgeLength: 0.5, equalArea: true)
        #expect(abs(sphere.surfaceArea - 4.0 * .pi * 2.25) < 1e-10)
        #expect(sphere.maxEdgeLength <= 0.65) // slight equalArea scale

        let cyl = Geometry3D.Mesh.cylinder(radius: 1.0, height: 2.0, radialSegments: 32, heightSegments: 4, capped: true)
        let exactCylArea = 2.0 * .pi * 1.0 * 2.0 + 2.0 * .pi * 1.0
        #expect(abs(cyl.surfaceArea - exactCylArea) / exactCylArea < 1e-2)

        let refined = Geometry3D.Mesh.box(size: SIMD3(1, 1, 1)).refined(maxEdgeLength: 0.4)
        #expect(refined.maxEdgeLength <= 0.4)
        #expect(abs(refined.surfaceArea - 6.0) < 1e-12)

        let rotated = box.rotated(angle: .pi / 2, axis: SIMD3(0, 0, 1)).translated(by: SIMD3(1, 2, 3))
        #expect(abs(rotated.surfaceArea - 52.0) < 1e-12)
        #expect(length(rotated.centroid - SIMD3(1, 2, 3)) < 1e-12)

        let objText = """
        # Simple quad + triangle
        v 0 0 0
        v 1 0 0
        v 1 1 0
        v 0 1 0
        f 1/1/1 2/2/1 3/3/1 4/4/1
        """
        let parsed = try Geometry3D.Mesh.parseOBJ(objText)
        #expect(parsed.triangleCount == 2)
        #expect(abs(parsed.surfaceArea - 1.0) < 1e-12)
    }
}

//
//  GA+ImageSource.swift
//  MUTE — Generic Image Source Method (`GA.ImageSource<Geometry2D / Geometry3D>`) with Integrated `GA.FDN`
//         Supports both fast exact Allen-Berkley shoebox rooms and arbitrary convex/concave polyhedral rooms
//         (L-shaped, sloped ceiling, etc.) via coplanar wall grouping + exact occlusion back-tracing.
//
import Acoustica
import Foundation
import Numerics
import simd

extension GA {
    /// Options controlling Image Source Method reflection depth and range.
    public struct ImageSourceOptions: Sendable, Hashable {
        /// Maximum specular reflection order (0 = direct sound only, 1..N = up to N-th order reflections).
        public var maxOrder: Int
        /// Maximum path length [m] (prunes reflections beyond this distance; nil = unlimited by distance).
        public var maxDistance: Float64?
        /// Include the direct (order 0) source-to-receiver path if unobstructed.
        public var includeDirect: Bool
        /// Minimum relative path gain threshold below which paths are pruned.
        public var minGain: Float64

        @inlinable
        public init(maxOrder: Int = 4,
                    maxDistance: Float64? = nil,
                    includeDirect: Bool = true,
                    minGain: Float64 = 1e-6) {
            self.maxOrder = max(0, maxOrder)
            self.maxDistance = maxDistance
            self.includeDirect = includeDirect
            self.minGain = max(0.0, minGain)
        }
    }

    /// Image Source Method (ISM) acoustic room solver generic over `Geometry2D` / `Geometry3D`,
    /// with seamless physically calibrated `GA.FDN` late-reverberation integration.
    public struct ImageSource<Space: GA.Space>: Sendable {
        public let medium: GA.Medium
        public let options: ImageSourceOptions
        public let volume: Float64
        public let surfaceArea: Float64
        public let meanAbsorption: SIMD8<Float64>

        @usableFromInline let backend: Backend

        @usableFromInline
        enum Backend: Sendable {
            case rect2D(origin: SIMD2<Float64>, size: SIMD2<Float64>, materials: Array<GA.Material>)
            case general2D(segments: Array<Seg2D>, reflectors: Array<Reflector2D>)
            case box3D(origin: SIMD3<Float64>, size: SIMD3<Float64>, materials: Array<GA.Material>)
            case general3D(triangles: Array<Tri3D>, reflectors: Array<Reflector3D>)
        }

        @usableFromInline
        struct Seg2D: Sendable {
            let p0: SIMD2<Float64>
            let p1: SIMD2<Float64>
            let normal: SIMD2<Float64> // inward or outward unit normal
            let tag: Int
            let material: GA.Material
        }

        @usableFromInline
        struct Reflector2D: Sendable {
            let point: SIMD2<Float64>
            let normal: SIMD2<Float64>
            let tag: Int
            let material: GA.Material
            let segmentIndices: Array<Int>
        }

        @usableFromInline
        struct Tri3D: Sendable {
            let v0: SIMD3<Float64>
            let v1: SIMD3<Float64>
            let v2: SIMD3<Float64>
            let normal: SIMD3<Float64>
            let tag: Int
            let material: GA.Material
        }

        @usableFromInline
        struct Reflector3D: Sendable {
            let point: SIMD3<Float64>
            let normal: SIMD3<Float64>
            let tag: Int
            let material: GA.Material
            let triangleIndices: Array<Int>
        }

        @usableFromInline
        init(medium: GA.Medium,
             options: ImageSourceOptions,
             volume: Float64,
             surfaceArea: Float64,
             meanAbsorption: SIMD8<Float64>,
             backend: Backend) {
            self.medium = medium
            self.options = options
            self.volume = volume
            self.surfaceArea = surfaceArea
            self.meanAbsorption = meanAbsorption
            self.backend = backend
        }
    }

    public typealias ImageSource2D = ImageSource<Geometry2D>
    public typealias ImageSource3D = ImageSource<Geometry3D>
}

// MARK: - 2D Image Source Initializers & Tracer

extension GA.ImageSource where Space == Geometry2D {
    /// Fast exact 2D rectangular room Image Source solver (Allen-Berkley lattice).
    /// Material tags follow `Geometry2D.RectEdge` (`0:-X, 1:+X, 2:-Y, 3:+Y`).
    public init(roomSize size: SIMD2<Float64>,
                origin: SIMD2<Float64> = .zero,
                medium: GA.Medium = .init(),
                options: GA.ImageSourceOptions = .init(),
                material: (Int) -> GA.Material = { _ in .plaster }) {
        let mats = (0..<4).map(material)
        let area = abs(size.x * size.y)
        let perim = 2.0 * (abs(size.x) + abs(size.y))
        let weightedAbs = (abs(size.y) * (mats[0].absorption + mats[1].absorption)
                         + abs(size.x) * (mats[2].absorption + mats[3].absorption)) / max(perim, 1e-12)
        self.init(medium: medium,
                  options: options,
                  volume: area,
                  surfaceArea: perim,
                  meanAbsorption: weightedAbs,
                  backend: .rect2D(origin: origin, size: size, materials: mats))
    }

    /// General 2D polygonal room Image Source solver from tagged segments (supports L-shaped, concave, etc.).
    public init(boundaries: Array<(segment: Geometry2D.Segment, tag: Int)>,
                medium: GA.Medium = .init(),
                options: GA.ImageSourceOptions = .init(),
                material: (Int) -> GA.Material = { _ in .plaster }) {
        var segs: Array<Seg2D> = []
        segs.reserveCapacity(boundaries.count)
        var area2 = 0.0
        var perim = 0.0
        var absSum = SIMD8<Float64>.zero

        for (seg, tag) in boundaries {
            let len = seg.length
            guard len > 1e-12 else { continue }
            let mat = material(tag)
            segs.append(Seg2D(p0: seg.p0, p1: seg.p1, normal: seg.normal, tag: tag, material: mat))
            area2 += seg.p0.x * seg.p1.y - seg.p1.x * seg.p0.y
            perim += len
            absSum += mat.absorption * len
        }

        // Group collinear segments sharing the same line + normal + tag into planar reflectors
        var reflectors: Array<Reflector2D> = []
        for (idx, s) in segs.enumerated() {
            let d = simd.dot(s.normal, s.p0)
            if let existing = reflectors.firstIndex(where: { r in
                r.tag == s.tag
                    && simd.dot(r.normal, s.normal) > 0.9999
                    && abs(simd.dot(r.normal, r.point) - d) < 1e-5
            }) {
                let r = reflectors[existing]
                var indices = r.segmentIndices
                indices.append(idx)
                reflectors[existing] = Reflector2D(point: r.point, normal: r.normal, tag: r.tag, material: r.material, segmentIndices: indices)
            } else {
                reflectors.append(Reflector2D(point: s.p0, normal: s.normal, tag: s.tag, material: s.material, segmentIndices: [idx]))
            }
        }

        let meanAbs = perim > 1e-12 ? absSum / perim : SIMD8(repeating: 0.2)
        self.init(medium: medium,
                  options: options,
                  volume: max(0.5 * abs(area2), 1e-6),
                  surfaceArea: max(perim, 1e-6),
                  meanAbsorption: meanAbs,
                  backend: .general2D(segments: segs, reflectors: reflectors))
    }

    /// General 2D room Image Source solver directly from a `Geometry2D.Triangulation` (shares exact geometry with FEM!).
    public init(triangulation: Geometry2D.Triangulation,
                medium: GA.Medium = .init(),
                options: GA.ImageSourceOptions = .init(),
                material: (Int) -> GA.Material = { _ in .plaster }) {
        self.init(boundaries: triangulation.taggedBoundarySegments,
                  medium: medium,
                  options: options,
                  material: material)
    }

    /// Compute all valid specular reflection paths from `source` to `receiver` in 2D.
    public func tracePaths(source: SIMD2<Float64>, receiver: SIMD2<Float64>) -> Array<GA.ReflectionPath<Geometry2D>> {
        switch backend {
        case let .rect2D(origin, size, mats):
            return traceRect2D(origin: origin, size: size, mats: mats, source: source, receiver: receiver)
        case let .general2D(segs, reflectors):
            return traceGeneral2D(segs: segs, reflectors: reflectors, source: source, receiver: receiver)
        default:
            return []
        }
    }

    /// Evaluate the 2D complex Helmholtz Green's function sum `p(x_r) = sum_p R_p * (i/4) H_0^(1)(k r_p)`
    /// (for direct cross-verification against 2D BEM / FEM!).
    public func transferFunction(wavenumber k: Float64,
                                 source: SIMD2<Float64>,
                                 receiver: SIMD2<Float64>) -> Complex128 {
        let paths = tracePaths(source: source, receiver: receiver)
        var sum = Complex128.zero
        for path in paths {
            let r = path.distance
            guard r > 1e-12 else { continue }
            // Undo 2D spreading factor `1 / sqrt(2 * pi * r)` embedded in `path.gain` to extract pure reflection product
            let spread = 1.0 / sqrt(max(2.0 * .pi * r, 1e-12))
            let refl = path.gain / spread
            let kr = k * r
            let g2d = Complex128(real: -0.25 * y0(kr), imag: 0.25 * j0(kr))
            sum = sum + Complex128(real: g2d.real * refl, imag: g2d.imag * refl)
        }
        return sum
    }

    private func traceRect2D(origin: SIMD2<Float64>,
                             size: SIMD2<Float64>,
                             mats: Array<GA.Material>,
                             source: SIMD2<Float64>,
                             receiver: SIMD2<Float64>) -> Array<GA.ReflectionPath<Geometry2D>> {
        let s = source - origin
        let r = receiver - origin
        let c = medium.speedOfSound
        let mAir = medium.airAbsorption.energyNpPerMeter
        let maxOrd = options.maxOrder
        let maxDist = options.maxDistance ?? Float64.infinity
        let rMats = mats.map(\.pressureReflection)

        var paths: Array<GA.ReflectionPath<Geometry2D>> = []

        for ix in -maxOrd...maxOrd {
            let remY = maxOrd - abs(ix)
            for iy in -remY...remY {
                let order = abs(ix) + abs(iy)
                if order == 0 && !options.includeDirect { continue }

                // Exact mirror image coordinates for box [0, Lx] x [0, Ly]
                let imgX = (ix & 1 == 0) ? (Float64(ix) * size.x + s.x) : (Float64(ix + 1) * size.x - s.x)
                let imgY = (iy & 1 == 0) ? (Float64(iy) * size.y + s.y) : (Float64(iy + 1) * size.y - s.y)
                let img = SIMD2(imgX, imgY)
                let diff = img - r
                let dist = simd.length(diff)
                guard dist > 1e-12, dist <= maxDist else { continue }

                // Wall hit counts per side:
                // ix > 0: +X hit ceil(ix/2) times, -X hit floor(ix/2) times
                // ix < 0: -X hit ceil(|ix|/2) times, +X hit floor(|ix|/2) times
                let hitMinX = ix < 0 ? ((-ix + 1) / 2) : (ix / 2)
                let hitMaxX = ix > 0 ? ((ix + 1) / 2)  : ((-ix) / 2)
                let hitMinY = iy < 0 ? ((-iy + 1) / 2) : (iy / 2)
                let hitMaxY = iy > 0 ? ((iy + 1) / 2)  : ((-iy) / 2)

                let spread = 1.0 / sqrt(2.0 * .pi * dist)
                var bandGains = SIMD8<Float64>(repeating: spread)
                for b in 0..<8 {
                    let refl = pow(rMats[0][b], Float64(hitMinX))
                             * pow(rMats[1][b], Float64(hitMaxX))
                             * pow(rMats[2][b], Float64(hitMinY))
                             * pow(rMats[3][b], Float64(hitMaxY))
                    let air = exp(-0.5 * mAir[b] * dist)
                    bandGains[b] *= refl * air
                }
                let meanGain = meanOf8(bandGains)
                guard meanGain >= options.minGain else { continue }

                var tags: Array<Int> = []
                tags.reserveCapacity(order)
                for _ in 0..<hitMinX { tags.append(0) }
                for _ in 0..<hitMaxX { tags.append(1) }
                for _ in 0..<hitMinY { tags.append(2) }
                for _ in 0..<hitMaxY { tags.append(3) }

                let arrDir = diff / dist
                let depDir = SIMD2<Float64>(
                    (ix & 1) == 0 ? -arrDir.x : arrDir.x,
                    (iy & 1) == 0 ? -arrDir.y : arrDir.y
                )

                paths.append(GA.ReflectionPath(imagePosition: origin + img,
                                               distance: dist,
                                               delaySeconds: dist / c,
                                               order: order,
                                               wallTags: tags,
                                               gain: meanGain,
                                               bandGains: bandGains,
                                               arrivalDirection: arrDir,
                                               departureDirection: depDir))
            }
        }
        paths.sort {
            if abs($0.delaySeconds - $1.delaySeconds) > 1e-12 { return $0.delaySeconds < $1.delaySeconds }
            if $0.order != $1.order { return $0.order < $1.order }
            return $0.gain > $1.gain
        }
        return paths
    }

    private func traceGeneral2D(segs: Array<Seg2D>,
                                reflectors: Array<Reflector2D>,
                                source: SIMD2<Float64>,
                                receiver: SIMD2<Float64>) -> Array<GA.ReflectionPath<Geometry2D>> {
        let c = medium.speedOfSound
        let mAir = medium.airAbsorption.energyNpPerMeter
        let maxDist = options.maxDistance ?? Float64.infinity
        var paths: Array<GA.ReflectionPath<Geometry2D>> = []

        // Check if segment a -> b is blocked by any wall segment except those in `ignoreRef1` / `ignoreRef2`
        func isOccluded(_ a: SIMD2<Float64>, _ b: SIMD2<Float64>, ignoreA: Int, ignoreB: Int) -> Bool {
            let d = b - a
            for (idx, s) in segs.enumerated() {
                if ignoreA >= 0 && reflectors[ignoreA].segmentIndices.contains(idx) { continue }
                if ignoreB >= 0 && reflectors[ignoreB].segmentIndices.contains(idx) { continue }
                if let t = raySegmentIntersect2D(origin: a, dir: d, p0: s.p0, p1: s.p1), t > 1e-5 && t < 1.0 - 1e-5 {
                    return true
                }
            }
            return false
        }

        // Order 0 (direct)
        if options.includeDirect {
            let diff = source - receiver
            let dist = simd.length(diff)
            if dist > 1e-12 && dist <= maxDist && !isOccluded(receiver, source, ignoreA: -1, ignoreB: -1) {
                let spread = 1.0 / sqrt(2.0 * .pi * dist)
                var bg = SIMD8<Float64>(repeating: spread)
                for b in 0..<8 { bg[b] *= exp(-0.5 * mAir[b] * dist) }
                let arrDir = diff / dist
                paths.append(GA.ReflectionPath(imagePosition: source,
                                               distance: dist,
                                               delaySeconds: dist / c,
                                               order: 0,
                                               wallTags: [],
                                               gain: meanOf8(bg),
                                               bandGains: bg,
                                               arrivalDirection: arrDir,
                                               departureDirection: -arrDir))
            }
        }

        guard options.maxOrder > 0 else { return paths }

        var nodes: Array<ISMNode2D> = [ISMNode2D(pos: source, parent: -1, reflector: -1, order: 0, bandRefl: SIMD8(repeating: 1.0))]
        var queueStart = 0

        while queueStart < nodes.count {
            let nodeIdx = queueStart
            queueStart += 1
            let node = nodes[nodeIdx]
            guard node.order < options.maxOrder else { continue }

            for (rIdx, ref) in reflectors.enumerated() {
                if rIdx == node.reflector { continue }
                let signedDist = simd.dot(node.pos - ref.point, ref.normal)
                if abs(signedDist) < 1e-7 { continue }
                // Mirror across reflector line
                let imgPos = node.pos - 2.0 * signedDist * ref.normal
                let distToRec = simd.distance(imgPos, receiver)
                if distToRec > maxDist { continue }

                let nextRefl = node.bandRefl * ref.material.pressureReflection
                let estGain = meanOf8(nextRefl) / sqrt(max(2.0 * .pi * distToRec, 1e-12))
                if estGain < options.minGain { continue }

                let childIdx = nodes.count
                nodes.append(ISMNode2D(pos: imgPos, parent: nodeIdx, reflector: rIdx, order: node.order + 1, bandRefl: nextRefl))

                // Validate reflection path by back-tracing from receiver -> ... -> source
                var curPt = receiver
                var curNode = childIdx
                var prevRef = -1
                var valid = true
                var wallTags: Array<Int> = []
                wallTags.reserveCapacity(node.order + 1)

                while curNode > 0 {
                    let nd = nodes[curNode]
                    let rf = reflectors[nd.reflector]
                    let dir = nd.pos - curPt
                    // Intersect segment curPt -> nd.pos with reflector's actual line segments
                    var hitT: Float64? = nil
                    for sIdx in rf.segmentIndices {
                        let s = segs[sIdx]
                        if let t = raySegmentIntersect2D(origin: curPt, dir: dir, p0: s.p0, p1: s.p1), t > 1e-5 && t < 1.0 - 1e-5 {
                            hitT = t
                            break
                        }
                    }
                    guard let tHit = hitT else { valid = false; break }
                    let hitPt = curPt + dir * tHit
                    if isOccluded(curPt, hitPt, ignoreA: prevRef, ignoreB: nd.reflector) {
                        valid = false
                        break
                    }
                    wallTags.append(rf.tag)
                    curPt = hitPt
                    prevRef = nd.reflector
                    curNode = nd.parent
                }
                if valid {
                    // Final leg from last bounce point to real source
                    if isOccluded(curPt, source, ignoreA: prevRef, ignoreB: -1) {
                        valid = false
                    }
                }
                if valid {
                    let diff = imgPos - receiver
                    let dist = simd.length(diff)
                    let arrDir = diff / dist
                    let depVec = curPt - source
                    let depLen = simd.length(depVec)
                    let depDir = depLen > 1e-12 ? (depVec / depLen) : (-arrDir)
                    let spread = 1.0 / sqrt(max(2.0 * .pi * dist, 1e-12))
                    var bg = nextRefl * spread
                    for b in 0..<8 { bg[b] *= exp(-0.5 * mAir[b] * dist) }
                    paths.append(GA.ReflectionPath(imagePosition: imgPos,
                                                   distance: dist,
                                                   delaySeconds: dist / c,
                                                   order: node.order + 1,
                                                   wallTags: wallTags.reversed(),
                                                   gain: meanOf8(bg),
                                                   bandGains: bg,
                                                   arrivalDirection: arrDir,
                                                   departureDirection: depDir))
                }
            }
        }

        paths.sort {
            if abs($0.delaySeconds - $1.delaySeconds) > 1e-12 { return $0.delaySeconds < $1.delaySeconds }
            if $0.order != $1.order { return $0.order < $1.order }
            return $0.gain > $1.gain
        }
        return paths
    }
}

// MARK: - 3D Image Source Initializers & Tracer

extension GA.ImageSource where Space == Geometry3D {
    /// Fast exact 3D shoebox / rectangular room Image Source solver (Allen-Berkley lattice).
    /// Material tags follow `Geometry3D.BoxFace` (`0:-X, 1:+X, 2:-Y, 3:+Y, 4:floor(-Z), 5:ceiling(+Z)`).
    public init(roomSize size: SIMD3<Float64>,
                origin: SIMD3<Float64> = .zero,
                medium: GA.Medium = .init(),
                options: GA.ImageSourceOptions = .init(),
                material: (Int) -> GA.Material = { _ in .plaster }) {
        let mats = (0..<6).map(material)
        let wx = abs(size.x), wy = abs(size.y), wz = abs(size.z)
        let vol = wx * wy * wz
        let aX = wy * wz, aY = wx * wz, aZ = wx * wy
        let totalArea = 2.0 * (aX + aY + aZ)
        let weightedAbs = (aX * (mats[0].absorption + mats[1].absorption)
                         + aY * (mats[2].absorption + mats[3].absorption)
                         + aZ * (mats[4].absorption + mats[5].absorption)) / max(totalArea, 1e-12)
        self.init(medium: medium,
                  options: options,
                  volume: vol,
                  surfaceArea: totalArea,
                  meanAbsorption: weightedAbs,
                  backend: .box3D(origin: origin, size: size, materials: mats))
    }

    /// General 3D polyhedral room Image Source solver from any `Geometry3D.Mesh` (with `faceTags`),
    /// automatically grouping coplanar triangles into planar wall reflectors and validating exact occlusion.
    public init(mesh: Geometry3D.Mesh,
                medium: GA.Medium = .init(),
                options: GA.ImageSourceOptions = .init(),
                material: (Int) -> GA.Material = { _ in .plaster }) {
        var tris: Array<Tri3D> = []
        tris.reserveCapacity(mesh.triangleCount)
        var signedVol6 = 0.0
        var totalArea = 0.0
        var absSum = SIMD8<Float64>.zero

        for (tri, tag) in mesh.taggedTriangles {
            let a = tri.area
            guard a > 1e-12 else { continue }
            let mat = material(tag)
            tris.append(Tri3D(v0: tri.v0, v1: tri.v1, v2: tri.v2, normal: tri.normal, tag: tag, material: mat))
            signedVol6 += simd.dot(tri.v0, simd.cross(tri.v1, tri.v2))
            totalArea += a
            absSum += mat.absorption * a
        }

        // Group coplanar triangles sharing normal + plane offset + tag into planar reflectors
        var reflectors: Array<Reflector3D> = []
        for (idx, t) in tris.enumerated() {
            let d = simd.dot(t.normal, t.v0)
            if let existing = reflectors.firstIndex(where: { r in
                r.tag == t.tag
                    && simd.dot(r.normal, t.normal) > 0.9999
                    && abs(simd.dot(r.normal, r.point) - d) < 1e-4
            }) {
                var indices = reflectors[existing].triangleIndices
                indices.append(idx)
                let r = reflectors[existing]
                reflectors[existing] = Reflector3D(point: r.point, normal: r.normal, tag: r.tag, material: r.material, triangleIndices: indices)
            } else {
                reflectors.append(Reflector3D(point: t.v0, normal: t.normal, tag: t.tag, material: t.material, triangleIndices: [idx]))
            }
        }

        let meanAbs = totalArea > 1e-12 ? absSum / totalArea : SIMD8(repeating: 0.2)
        self.init(medium: medium,
                  options: options,
                  volume: max(abs(signedVol6) / 6.0, 1e-6),
                  surfaceArea: max(totalArea, 1e-6),
                  meanAbsorption: meanAbs,
                  backend: .general3D(triangles: tris, reflectors: reflectors))
    }

    /// General 3D room Image Source solver directly from a `Geometry3D.TetrahedralMesh` (shares exact geometry with FEM!).
    public init(mesh: Geometry3D.TetrahedralMesh,
                medium: GA.Medium = .init(),
                options: GA.ImageSourceOptions = .init(),
                material: (Int) -> GA.Material = { _ in .plaster }) {
        self.init(mesh: mesh.boundaryMesh, medium: medium, options: options, material: material)
    }

    /// Compute all valid specular reflection paths from `source` to `receiver` in 3D.
    public func tracePaths(source: SIMD3<Float64>, receiver: SIMD3<Float64>) -> Array<GA.ReflectionPath<Geometry3D>> {
        switch backend {
        case let .box3D(origin, size, mats):
            return traceBox3D(origin: origin, size: size, mats: mats, source: source, receiver: receiver)
        case let .general3D(tris, reflectors):
            return traceGeneral3D(tris: tris, reflectors: reflectors, source: source, receiver: receiver)
        default:
            return []
        }
    }

    /// Evaluate the 3D complex Helmholtz Green's function sum `p(x_r) = sum_p g_p * exp(i k r_p)`
    /// (since `g_p` already contains `1 / (4 * pi * r_p)` spreading — directly comparable with 3D FEM / BEM!).
    public func transferFunction(wavenumber k: Float64,
                                 source: SIMD3<Float64>,
                                 receiver: SIMD3<Float64>) -> Complex128 {
        let paths = tracePaths(source: source, receiver: receiver)
        var sum = Complex128.zero
        for path in paths {
            let phase = k * path.distance
            sum = sum + Complex128(real: path.gain * cos(phase), imag: path.gain * sin(phase))
        }
        return sum
    }

    private func traceBox3D(origin: SIMD3<Float64>,
                            size: SIMD3<Float64>,
                            mats: Array<GA.Material>,
                            source: SIMD3<Float64>,
                            receiver: SIMD3<Float64>) -> Array<GA.ReflectionPath<Geometry3D>> {
        let boxLo = pointwiseMin(origin, origin + size)
        let boxHi = pointwiseMax(origin, origin + size)
        let boxSpan = boxHi - boxLo
        let margin = pointwiseMin(SIMD3<Float64>(repeating: 1e-3), 0.25 * boxSpan)
        let s = simd_clamp(source, boxLo + margin, boxHi - margin) - boxLo
        let r = simd_clamp(receiver, boxLo + margin, boxHi - margin) - boxLo
        let c = medium.speedOfSound
        let mAir = medium.airAbsorption.energyNpPerMeter
        let maxOrd = options.maxOrder
        let maxDist = options.maxDistance ?? Float64.infinity
        let rMats = mats.map(\.pressureReflection)

        var paths: Array<GA.ReflectionPath<Geometry3D>> = []

        for ix in -maxOrd...maxOrd {
            let remY = maxOrd - abs(ix)
            let imgX = (ix & 1 == 0) ? (Float64(ix) * boxSpan.x + s.x) : (Float64(ix + 1) * boxSpan.x - s.x)
            let hitMinX = ix < 0 ? ((-ix + 1) / 2) : (ix / 2)
            let hitMaxX = ix > 0 ? ((ix + 1) / 2)  : ((-ix) / 2)

            for iy in -remY...remY {
                let remZ = remY - abs(iy)
                let imgY = (iy & 1 == 0) ? (Float64(iy) * boxSpan.y + s.y) : (Float64(iy + 1) * boxSpan.y - s.y)
                let hitMinY = iy < 0 ? ((-iy + 1) / 2) : (iy / 2)
                let hitMaxY = iy > 0 ? ((iy + 1) / 2)  : ((-iy) / 2)

                for iz in -remZ...remZ {
                    let order = abs(ix) + abs(iy) + abs(iz)
                    if order == 0 && !options.includeDirect { continue }

                    let imgZ = (iz & 1 == 0) ? (Float64(iz) * boxSpan.z + s.z) : (Float64(iz + 1) * boxSpan.z - s.z)
                    let img = SIMD3(imgX, imgY, imgZ)
                    let diff = img - r
                    let dist = simd.length(diff)
                    guard dist > 1e-12, dist <= maxDist else { continue }

                    let hitMinZ = iz < 0 ? ((-iz + 1) / 2) : (iz / 2)
                    let hitMaxZ = iz > 0 ? ((iz + 1) / 2)  : ((-iz) / 2)

                    let spreadDist = (order == 0) ? dist : max(dist, 2e-3)
                    let spread = 1.0 / (4.0 * .pi * spreadDist)
                    var bandGains = SIMD8<Float64>(repeating: spread)
                    for b in 0..<8 {
                        let refl = pow(rMats[0][b], Float64(hitMinX))
                                 * pow(rMats[1][b], Float64(hitMaxX))
                                 * pow(rMats[2][b], Float64(hitMinY))
                                 * pow(rMats[3][b], Float64(hitMaxY))
                                 * pow(rMats[4][b], Float64(hitMinZ))
                                 * pow(rMats[5][b], Float64(hitMaxZ))
                        let air = exp(-0.5 * mAir[b] * dist)
                        bandGains[b] *= refl * air
                    }
                    let meanGain = meanOf8(bandGains)
                    guard meanGain >= options.minGain else { continue }

                    var tags: Array<Int> = []
                    tags.reserveCapacity(order)
                    for _ in 0..<hitMinX { tags.append(0) }
                    for _ in 0..<hitMaxX { tags.append(1) }
                    for _ in 0..<hitMinY { tags.append(2) }
                    for _ in 0..<hitMaxY { tags.append(3) }
                    for _ in 0..<hitMinZ { tags.append(4) }
                    for _ in 0..<hitMaxZ { tags.append(5) }

                    let arrDir = diff / dist
                    let depDir = SIMD3<Float64>(
                        (ix & 1) == 0 ? -arrDir.x : arrDir.x,
                        (iy & 1) == 0 ? -arrDir.y : arrDir.y,
                        (iz & 1) == 0 ? -arrDir.z : arrDir.z
                    )

                    paths.append(GA.ReflectionPath(imagePosition: boxLo + img,
                                                   distance: dist,
                                                   delaySeconds: dist / c,
                                                   order: order,
                                                   wallTags: tags,
                                                   gain: meanGain,
                                                   bandGains: bandGains,
                                                   arrivalDirection: arrDir,
                                                   departureDirection: depDir))
                }
            }
        }
        paths.sort {
            if abs($0.delaySeconds - $1.delaySeconds) > 1e-12 { return $0.delaySeconds < $1.delaySeconds }
            if $0.order != $1.order { return $0.order < $1.order }
            return $0.gain > $1.gain
        }
        return paths
    }

    private func traceGeneral3D(tris: Array<Tri3D>,
                                reflectors: Array<Reflector3D>,
                                source: SIMD3<Float64>,
                                receiver: SIMD3<Float64>) -> Array<GA.ReflectionPath<Geometry3D>> {
        let c = medium.speedOfSound
        let mAir = medium.airAbsorption.energyNpPerMeter
        let maxDist = options.maxDistance ?? Float64.infinity
        var paths: Array<GA.ReflectionPath<Geometry3D>> = []

        func isOccluded(_ a: SIMD3<Float64>, _ b: SIMD3<Float64>, ignoreA: Int, ignoreB: Int) -> Bool {
            let d = b - a
            for (idx, t) in tris.enumerated() {
                if ignoreA >= 0 && reflectors[ignoreA].triangleIndices.contains(idx) { continue }
                if ignoreB >= 0 && reflectors[ignoreB].triangleIndices.contains(idx) { continue }
                if let u = rayTriangleIntersect3D(origin: a, dir: d, v0: t.v0, v1: t.v1, v2: t.v2), u > 1e-5 && u < 1.0 - 1e-5 {
                    return true
                }
            }
            return false
        }

        // Order 0 (direct)
        if options.includeDirect {
            let diff = source - receiver
            let dist = simd.length(diff)
            if dist > 1e-12 && dist <= maxDist && !isOccluded(receiver, source, ignoreA: -1, ignoreB: -1) {
                let spread = 1.0 / (4.0 * .pi * dist)
                var bg = SIMD8<Float64>(repeating: spread)
                for b in 0..<8 { bg[b] *= exp(-0.5 * mAir[b] * dist) }
                let arrDir = diff / dist
                paths.append(GA.ReflectionPath(imagePosition: source,
                                               distance: dist,
                                               delaySeconds: dist / c,
                                               order: 0,
                                               wallTags: [],
                                               gain: meanOf8(bg),
                                               bandGains: bg,
                                               arrivalDirection: arrDir,
                                               departureDirection: -arrDir))
            }
        }

        guard options.maxOrder > 0 else { return paths }

        var nodes: Array<ISMNode3D> = [ISMNode3D(pos: source, parent: -1, reflector: -1, order: 0, bandRefl: SIMD8(repeating: 1.0))]
        var queueStart = 0

        while queueStart < nodes.count {
            let nodeIdx = queueStart
            queueStart += 1
            let node = nodes[nodeIdx]
            guard node.order < options.maxOrder else { continue }

            for (rIdx, ref) in reflectors.enumerated() {
                if rIdx == node.reflector { continue }
                let signedDist = simd.dot(node.pos - ref.point, ref.normal)
                if abs(signedDist) < 1e-7 { continue }

                let imgPos = node.pos - 2.0 * signedDist * ref.normal
                let distToRec = simd.distance(imgPos, receiver)
                if distToRec > maxDist { continue }

                let nextRefl = node.bandRefl * ref.material.pressureReflection
                let estGain = meanOf8(nextRefl) / max(4.0 * .pi * distToRec, 1e-12)
                if estGain < options.minGain { continue }

                let childIdx = nodes.count
                nodes.append(ISMNode3D(pos: imgPos, parent: nodeIdx, reflector: rIdx, order: node.order + 1, bandRefl: nextRefl))

                // Validate reflection path by back-tracing receiver -> ... -> source
                var curPt = receiver
                var curNode = childIdx
                var prevRef = -1
                var valid = true
                var wallTags: Array<Int> = []
                wallTags.reserveCapacity(node.order + 1)

                while curNode > 0 {
                    let nd = nodes[curNode]
                    let rf = reflectors[nd.reflector]
                    let dir = nd.pos - curPt
                    var hitU: Float64? = nil
                    for tIdx in rf.triangleIndices {
                        let t = tris[tIdx]
                        if let u = rayTriangleIntersect3D(origin: curPt, dir: dir, v0: t.v0, v1: t.v1, v2: t.v2),
                           u > 1e-5 && u < 1.0 - 1e-5 {
                            hitU = u
                            break
                        }
                    }
                    guard let uHit = hitU else { valid = false; break }
                    let hitPt = curPt + dir * uHit
                    if isOccluded(curPt, hitPt, ignoreA: prevRef, ignoreB: nd.reflector) {
                        valid = false
                        break
                    }
                    wallTags.append(rf.tag)
                    curPt = hitPt
                    prevRef = nd.reflector
                    curNode = nd.parent
                }
                if valid {
                    if isOccluded(curPt, source, ignoreA: prevRef, ignoreB: -1) {
                        valid = false
                    }
                }
                if valid {
                    let diff = imgPos - receiver
                    let dist = simd.length(diff)
                    let arrDir = diff / dist
                    let depVec = curPt - source
                    let depLen = simd.length(depVec)
                    let depDir = depLen > 1e-12 ? (depVec / depLen) : (-arrDir)
                    let spread = 1.0 / max(4.0 * .pi * dist, 1e-12)
                    var bg = nextRefl * spread
                    for b in 0..<8 { bg[b] *= exp(-0.5 * mAir[b] * dist) }
                    paths.append(GA.ReflectionPath(imagePosition: imgPos,
                                                   distance: dist,
                                                   delaySeconds: dist / c,
                                                   order: node.order + 1,
                                                   wallTags: wallTags.reversed(),
                                                   gain: meanOf8(bg),
                                                   bandGains: bg,
                                                   arrivalDirection: arrDir,
                                                   departureDirection: depDir))
                }
            }
        }

        paths.sort {
            if abs($0.delaySeconds - $1.delaySeconds) > 1e-12 { return $0.delaySeconds < $1.delaySeconds }
            if $0.order != $1.order { return $0.order < $1.order }
            return $0.gain > $1.gain
        }
        return paths
    }
    /// Distance [m] from `origin` along unit vector `direction` to the first enclosing room boundary hit.
    @usableFromInline
    func firstBoundaryDistance(from origin: SIMD3<Float64>, direction: SIMD3<Float64>) -> Float64? {
        let len = simd.length(direction)
        guard len > 1e-12 else { return nil }
        let d = direction / len
        switch backend {
        case let .box3D(boxOrigin, boxSize, _):
            let lo = pointwiseMin(boxOrigin, boxOrigin + boxSize)
            let hi = pointwiseMax(boxOrigin, boxOrigin + boxSize)
            let tx: Float64 = d.x > 1e-12 ? (hi.x - origin.x) / d.x : (d.x < -1e-12 ? (lo.x - origin.x) / d.x : .infinity)
            let ty: Float64 = d.y > 1e-12 ? (hi.y - origin.y) / d.y : (d.y < -1e-12 ? (lo.y - origin.y) / d.y : .infinity)
            let tz: Float64 = d.z > 1e-12 ? (hi.z - origin.z) / d.z : (d.z < -1e-12 ? (lo.z - origin.z) / d.z : .infinity)
            let tMin = min(tx, min(ty, tz))
            return (tMin.isFinite && tMin > 1e-5) ? tMin : nil
        case let .general3D(tris, _):
            var best = Float64.infinity
            for t in tris {
                if let u = rayTriangleIntersect3D(origin: origin, dir: d, v0: t.v0, v1: t.v1, v2: t.v2),
                   u > 1e-5 && u < best {
                    best = u
                }
            }
            return best.isFinite ? best : nil
        default:
            return nil
        }
    }
}

// MARK: - Internal Ray-Segment & Ray-Triangle Primitives (Double Precision)

private struct ISMNode2D {
    let pos: SIMD2<Float64>
    let parent: Int
    let reflector: Int
    let order: Int
    let bandRefl: SIMD8<Float64>
}

private struct ISMNode3D {
    let pos: SIMD3<Float64>
    let parent: Int
    let reflector: Int
    let order: Int
    let bandRefl: SIMD8<Float64>
}

@inline(__always)
private func meanOf8(_ v: SIMD8<Float64>) -> Float64 {
    (v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7]) * 0.125
}

@inline(__always)
private func raySegmentIntersect2D(origin o: SIMD2<Float64>,
                                   dir d: SIMD2<Float64>,
                                   p0: SIMD2<Float64>,
                                   p1: SIMD2<Float64>) -> Float64? {
    let e = p1 - p0
    let denom = d.x * e.y - d.y * e.x
    guard abs(denom) > 1e-14 else { return nil }
    let q = p0 - o
    let t = (q.x * e.y - q.y * e.x) / denom
    let u = (q.x * d.y - q.y * d.x) / denom
    guard u >= -1e-6 && u <= 1.0 + 1e-6 else { return nil }
    return t
}

/// Möller-Trumbore ray-triangle intersection returning parametric `t` along `origin + t * dir`.
@inline(__always)
private func rayTriangleIntersect3D(origin o: SIMD3<Float64>,
                                    dir d: SIMD3<Float64>,
                                    v0: SIMD3<Float64>,
                                    v1: SIMD3<Float64>,
                                    v2: SIMD3<Float64>) -> Float64? {
    let e1 = v1 - v0
    let e2 = v2 - v0
    let p = simd.cross(d, e2)
    let det = simd.dot(e1, p)
    guard abs(det) > 1e-14 else { return nil }
    let invDet = 1.0 / det
    let s = o - v0
    let u = simd.dot(s, p) * invDet
    guard u >= -1e-6 && u <= 1.0 + 1e-6 else { return nil }
    let q = simd.cross(s, e1)
    let v = simd.dot(d, q) * invDet
    guard v >= -1e-6 && (u + v) <= 1.0 + 1e-6 else { return nil }
    return simd.dot(e2, q) * invDet
}

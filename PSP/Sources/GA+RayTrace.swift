//
//  Raytrace.swift
//  MUTE — Generic Acoustic Ray Tracer (`GA.RayTrace<Geometry2D / Geometry3D>`)
//         Uses Metal 3.0 Hardware Ray Tracing (`MTLAccelerationStructure`) on Apple Silicon for 3D,
//         with deterministic CPU fallback for 3D and native 2D ray tracing.
//
import Foundation
import Metal
import simd

extension GA {
    /// Execution backend preference for `GA.RayTrace`.
    public enum RayTraceBackend: Sendable, Hashable {
        /// Automatically use Metal 3.0 Hardware Ray Tracing when supported on 3D, falling back to CPU otherwise.
        case auto
        /// Force Metal 3.0 Hardware Ray Tracing (3D only; falls back to CPU if hardware RT unavailable).
        case metal
        /// Force CPU multi-threaded ray tracing (deterministic, double-precision).
        case cpu
    }

    /// Simulation parameters for stochastic acoustic ray tracing.
    public struct RayTraceOptions: Sendable, Hashable {
        /// Number of rays emitted isotropically from the source.
        public var rayCount: Int
        /// Maximum number of wall reflections per ray.
        public var maxBounces: Int
        /// Detection sphere (3D) or disk (2D) radius around each receiver [m].
        public var receiverRadius: Float64
        /// Time histogram bin width [s] (default 2 ms).
        public var binDuration: Float64
        /// Maximum echogram / IR duration [s].
        public var maxDuration: Float64
        /// Relative per-ray energy cutoff threshold (terminates weak rays early).
        public var energyThreshold: Float64
        /// PRNG seed for Lambertian diffuse scattering and stochastic IR synthesis.
        public var seed: UInt64
        /// Compute backend selection.
        public var backend: RayTraceBackend

        @inlinable
        public init(rayCount: Int = 100_000,
                    maxBounces: Int = 80,
                    receiverRadius: Float64 = 0.25,
                    binDuration: Float64 = 0.002,
                    maxDuration: Float64 = 2.0,
                    energyThreshold: Float64 = 1e-6,
                    seed: UInt64 = 0xAC05_71C5,
                    backend: RayTraceBackend = .auto) {
            self.rayCount = max(1, rayCount)
            self.maxBounces = max(0, maxBounces)
            self.receiverRadius = max(1e-3, receiverRadius)
            self.binDuration = max(1e-5, binDuration)
            self.maxDuration = max(binDuration, maxDuration)
            self.energyThreshold = max(1e-12, energyThreshold)
            self.seed = seed
            self.backend = backend
        }
    }

    /// Acoustic Ray Tracer generic over `Geometry2D` and `Geometry3D`.
    /// On 3D Apple Silicon GPUs, automatically builds an `MTLAccelerationStructure` (hardware BVH)
    /// and traces hundreds of thousands of rays in parallel with `metal::raytracing::intersector`.
    public struct RayTrace<Space: GA.Space>: Sendable {
        public let medium: GA.Medium
        public let options: RayTraceOptions
        public let volume: Float64
        public let surfaceArea: Float64
        public let meanAbsorption: SIMD8<Float64>

        let scene: Scene

        enum Scene: Sendable {
            case scene2D(segments: Array<RTSeg2D>)
            case scene3D(triangles: Array<RTTri3D>, metalEngine: MetalRayTraceEngine3D?)
        }

        @usableFromInline
        struct RTSeg2D: Sendable {
            let p0: SIMD2<Float64>
            let p1: SIMD2<Float64>
            let normal: SIMD2<Float64>
            let energyRefl: SIMD8<Float64>
            let scattering: Float64
        }

        @usableFromInline
        struct RTTri3D: Sendable {
            let v0: SIMD3<Float64>
            let v1: SIMD3<Float64>
            let v2: SIMD3<Float64>
            let normal: SIMD3<Float64>
            let energyRefl: SIMD8<Float64>
            let scattering: Float64
        }

        /// True if this 3D ray tracer has an active Metal Hardware Ray Tracing BVH ready.
        public var usesMetalHardwareRayTracing: Bool {
            if case let .scene3D(_, engine) = scene, options.backend != .cpu {
                return engine != nil
            }
            return false
        }

        /// Theoretical Eyring T60 [s] across the 8 octave bands for this room geometry and materials.
        public var eyringT60: SIMD8<Float64> {
            GA.eyringT60(volume: volume, surfaceArea: surfaceArea, meanAbsorption: meanAbsorption, medium: medium)
        }

        init(medium: GA.Medium,
             options: RayTraceOptions,
             volume: Float64,
             surfaceArea: Float64,
             meanAbsorption: SIMD8<Float64>,
             scene: Scene) {
            self.medium = medium
            self.options = options
            self.volume = volume
            self.surfaceArea = surfaceArea
            self.meanAbsorption = meanAbsorption
            self.scene = scene
        }
    }

    public typealias RayTrace2D = RayTrace<Geometry2D>
    public typealias RayTrace3D = RayTrace<Geometry3D>
}

// MARK: - 2D Acoustic Ray Tracer (`GA.RayTrace<Geometry2D>`)

extension GA.RayTrace where Space == Geometry2D {
    /// Build a 2D acoustic ray tracer from tagged `Geometry2D.Segment` boundaries.
    public init(boundaries: Array<(segment: Geometry2D.Segment, tag: Int)>,
                medium: GA.Medium = .init(),
                options: GA.RayTraceOptions = .init(),
                material: (Int) -> GA.Material = { _ in .plaster }) {
        var segs: Array<RTSeg2D> = []
        segs.reserveCapacity(boundaries.count)
        var area2 = 0.0
        var perim = 0.0
        var absSum = SIMD8<Float64>.zero

        for (seg, tag) in boundaries {
            let len = seg.length
            guard len > 1e-12 else { continue }
            let mat = material(tag)
            segs.append(RTSeg2D(p0: seg.p0, p1: seg.p1, normal: seg.normal,
                                energyRefl: mat.energyReflection,
                                scattering: mat.meanScattering))
            area2 += seg.p0.x * seg.p1.y - seg.p1.x * seg.p0.y
            perim += len
            absSum += mat.absorption * len
        }

        let meanAbs = perim > 1e-12 ? absSum / perim : SIMD8(repeating: 0.2)
        self.init(medium: medium,
                  options: options,
                  volume: max(0.5 * abs(area2), 1e-6),
                  surfaceArea: max(perim, 1e-6),
                  meanAbsorption: meanAbs,
                  scene: .scene2D(segments: segs))
    }

    /// Build a 2D acoustic ray tracer directly from a `Geometry2D.Triangulation`.
    public init(triangulation: Geometry2D.Triangulation,
                medium: GA.Medium = .init(),
                options: GA.RayTraceOptions = .init(),
                material: (Int) -> GA.Material = { _ in .plaster }) {
        self.init(boundaries: triangulation.taggedBoundarySegments,
                  medium: medium,
                  options: options,
                  material: material)
    }

    /// Trace rays in 2D and accumulate 8-band energy echograms for each receiver disk.
    public func traceEchograms(source: SIMD2<Float64>,
                               receivers: Array<SIMD2<Float64>>) -> Array<GA.Echogram> {
        guard case let .scene2D(segs) = scene, !receivers.isEmpty else { return [] }

        let binCount = max(1, Int(ceil(options.maxDuration / options.binDuration)))
        let maxDist = options.maxDuration * medium.speedOfSound
        let invBin = 1.0 / options.binDuration
        let c = medium.speedOfSound
        let air = medium.airAbsorption.energyNpPerMeter
        let rRec = options.receiverRadius
        let rRec2 = rRec * rRec
        let invCrossSection = 1.0 / (2.0 * rRec) // exact 2D flux normalization -> 1 / (2 pi r)
        let initEnergy = 1.0 / Float64(options.rayCount)
        let cutoff = options.energyThreshold * initEnergy

        let workerCount = max(1, min(ProcessInfo.processInfo.activeProcessorCount, 16))
        let chunkSize = (options.rayCount + workerCount - 1) / workerCount

        let partial = RayTracePartialBuckets(workers: workerCount, receivers: receivers.count, bins: binCount)

        DispatchQueue.concurrentPerform(iterations: workerCount) { w in
            let startRay = w * chunkSize
            let endRay = min(options.rayCount, startRay + chunkSize)
            if startRay >= endRay { return }

            var local = Array(repeating: Array<SIMD8<Float64>>(repeating: .zero, count: binCount), count: receivers.count)
            var rng = SplitMix64(seed: options.seed &+ UInt64(w + 1) &* 0x9E37_79B9_7F4A_7C15)

            for rayIdx in startRay..<endRay {
                let angle = 2.0 * .pi * (Float64(rayIdx) + 0.5) / Float64(options.rayCount)
                var origin = source
                var dir = SIMD2<Float64>(cos(angle), sin(angle))
                var energy = SIMD8<Float64>(repeating: initEnergy)
                var totalDist = 0.0

                for _ in 0...options.maxBounces {
                    let remDist = maxDist - totalDist
                    if remDist <= 1e-5 { break }

                    var bestT = remDist
                    var hitIdx = -1
                    for (sIdx, s) in segs.enumerated() {
                        let e = s.p1 - s.p0
                        let denom = dir.x * e.y - dir.y * e.x
                        if abs(denom) < 1e-14 { continue }
                        let q = s.p0 - origin
                        let t = (q.x * e.y - q.y * e.x) / denom
                        if t > 1e-5 && t < bestT {
                            let u = (q.x * dir.y - q.y * dir.x) / denom
                            if u >= -1e-6 && u <= 1.0 + 1e-6 {
                                bestT = t
                                hitIdx = sIdx
                            }
                        }
                    }

                    // Receiver disk capture along [origin, origin + bestT * dir]
                    for (recIdx, recPos) in receivers.enumerated() {
                        let oc = recPos - origin
                        let proj = simd.dot(oc, dir)
                        if proj > 1e-5 && proj < bestT {
                            let d2 = simd.length_squared(oc) - proj * proj
                            if d2 < rRec2 {
                                let bin = Int(((totalDist + proj) / c) * invBin)
                                if bin >= 0 && bin < binCount {
                                    var dep = energy * invCrossSection
                                    for b in 0..<8 { dep[b] *= exp(-air[b] * proj) }
                                    local[recIdx][bin] += dep
                                }
                            }
                        }
                    }

                    if hitIdx < 0 { break }

                    totalDist += bestT
                    let s = segs[hitIdx]
                    var maxE = 0.0
                    for b in 0..<8 {
                        energy[b] *= exp(-air[b] * bestT) * s.energyRefl[b]
                        if energy[b] > maxE { maxE = energy[b] }
                    }
                    if maxE < cutoff { break }

                    var n = s.normal
                    if simd.dot(n, dir) > 0 { n = -n }
                    let hitPos = origin + dir * bestT

                    if rng.nextUniform() < s.scattering {
                        // 2D cosine-weighted Lambertian: sin(theta) ~ U(-1, 1)
                        let sinTh = 2.0 * rng.nextUniform() - 1.0
                        let cosTh = sqrt(max(0.0, 1.0 - sinTh * sinTh))
                        let tHat = SIMD2(-n.y, n.x)
                        dir = simd.normalize(n * cosTh + tHat * sinTh)
                    } else {
                        dir = simd.normalize(dir - 2.0 * simd.dot(dir, n) * n)
                    }
                    origin = hitPos + n * 1e-5
                }
            }
            partial.storage[w] = local
        }

        return partial.merge(binDuration: options.binDuration)
    }

    public func traceEchogram(source: SIMD2<Float64>, receiver: SIMD2<Float64>) -> GA.Echogram {
        traceEchograms(source: source, receivers: [receiver]).first
            ?? GA.Echogram(binDuration: options.binDuration, binCount: 0)
    }

    public func renderImpulseResponse(source: SIMD2<Float64>,
                                      receiver: SIMD2<Float64>,
                                      sampleRate: Float64 = 48_000.0) -> GA.ImpulseResponse {
        traceEchogram(source: source, receiver: receiver)
            .synthesizeImpulseResponse(sampleRate: sampleRate, seed: options.seed)
    }
}

// MARK: - 3D Acoustic Ray Tracer (`GA.RayTrace<Geometry3D>` — Metal 4 Hardware RT + CPU Fallback)

extension GA.RayTrace where Space == Geometry3D {
    /// Build a 3D acoustic ray tracer from any `Geometry3D.Mesh` (with `faceTags`),
    /// following MUGE (experimental) Metal 4 conventions: pass `on queue:` (e.g. `MUGE.Viewport.Metal4Context.commandQueue(for:)`)
    /// and an optional transient `with compiler:` for setup (never retained at steady state).
    public init(mesh: Geometry3D.Mesh,
                medium: GA.Medium = .init(),
                options: GA.RayTraceOptions = .init(),
                on queue: (any MTL4CommandQueue)? = nil,
                serializer: Metal4QueueSerializer? = nil,
                with compiler: (any MTL4Compiler)? = nil,
                material: (Int) -> GA.Material = { _ in .plaster }) {
        var tris: Array<RTTri3D> = []
        tris.reserveCapacity(mesh.triangleCount)
        var signedVol6 = 0.0
        var totalArea = 0.0
        var absSum = SIMD8<Float64>.zero

        for (tri, tag) in mesh.taggedTriangles {
            let a = tri.area
            guard a > 1e-12 else { continue }
            let mat = material(tag)
            tris.append(RTTri3D(v0: tri.v0, v1: tri.v1, v2: tri.v2, normal: tri.normal,
                                energyRefl: mat.energyReflection,
                                scattering: mat.meanScattering))
            signedVol6 += simd.dot(tri.v0, simd.cross(tri.v1, tri.v2))
            totalArea += a
            absSum += mat.absorption * a
        }

        let engine: MetalRayTraceEngine3D? = (options.backend == .cpu)
            ? nil
            : MetalRayTraceEngine3D(mesh: mesh, materialsByTag: material, on: queue, serializer: serializer, with: compiler)

        let meanAbs = totalArea > 1e-12 ? absSum / totalArea : SIMD8(repeating: 0.2)
        self.init(medium: medium,
                  options: options,
                  volume: max(abs(signedVol6) / 6.0, 1e-6),
                  surfaceArea: max(totalArea, 1e-6),
                  meanAbsorption: meanAbs,
                  scene: .scene3D(triangles: tris, metalEngine: engine))
    }

    /// Build a 3D acoustic ray tracer directly from a `Geometry3D.TetrahedralMesh` (shares exact geometry with FEM!).
    public init(mesh: Geometry3D.TetrahedralMesh,
                medium: GA.Medium = .init(),
                options: GA.RayTraceOptions = .init(),
                on queue: (any MTL4CommandQueue)? = nil,
                serializer: Metal4QueueSerializer? = nil,
                with compiler: (any MTL4Compiler)? = nil,
                material: (Int) -> GA.Material = { _ in .plaster }) {
        self.init(mesh: mesh.boundaryMesh,
                  medium: medium,
                  options: options,
                  on: queue,
                  serializer: serializer,
                  with: compiler,
                  material: material)
    }

    /// Scene `MTLResidencySet` holding the hardware acceleration structure and triangle/material buffers (if Metal 4 is active).
    public var residencySet: (any MTLResidencySet)? {
        if case let .scene3D(_, engine) = scene {
            return engine?.sceneResidencySet
        }
        return nil
    }

    /// Encode 3D hardware ray tracing into a caller-supplied `MTL4CommandBuffer` (between `beginCommandBuffer` and `endCommandBuffer`).
    /// Does NOT commit or block — allows cooperative scheduling alongside MUGE rendering or other GPU workloads on the same `MTL4CommandQueue`.
    /// Call `encoded.readEchograms()` after committing and waiting on your `MTL4CommandQueue` / `MTLSharedEvent`.
    public func encode(with commandBuffer: any MTL4CommandBuffer,
                       source: SIMD3<Float64>,
                       receivers: Array<SIMD3<Float64>>) -> GA.EncodedRayTrace? {
        guard case let .scene3D(_, engine) = scene, let gpu = engine else { return nil }
        return gpu.encode(with: commandBuffer,
                          source: source,
                          receivers: receivers,
                          medium: medium,
                          options: options)
    }

    /// Trace rays in 3D (Metal 4 Hardware Ray Tracing when available, else multi-threaded CPU)
    /// and accumulate 8-octave-band energy echograms for each receiver sphere.
    public func traceEchograms(source: SIMD3<Float64>,
                               receivers: Array<SIMD3<Float64>>) -> Array<GA.Echogram> {
        guard case let .scene3D(tris, engine) = scene, !receivers.isEmpty else { return [] }

        if options.backend != .cpu, let gpu = engine {
            if let gpuResult = gpu.trace(source: source, receivers: receivers, medium: medium, options: options) {
                return gpuResult
            }
        }
        return traceCPU3D(tris: tris, source: source, receivers: receivers)
    }

    public func traceEchogram(source: SIMD3<Float64>, receiver: SIMD3<Float64>) -> GA.Echogram {
        traceEchograms(source: source, receivers: [receiver]).first
            ?? GA.Echogram(binDuration: options.binDuration, binCount: 0)
    }

    /// Render a 3D Room Impulse Response normalized by default to `.monopoleGreen3D` (`1 / (4π r)²`),
    /// matching `GA.ImageSource3D` and `GA.FDN.calibrated` with zero `4π` (`10.99 dB`) level jump.
    public func renderImpulseResponse(source: SIMD3<Float64>,
                                      receiver: SIMD3<Float64>,
                                      sampleRate: Float64 = 48_000.0,
                                      normalization: GA.Echogram.EnergyNormalization = .monopoleGreen3D) -> GA.ImpulseResponse {
        traceEchogram(source: source, receiver: receiver)
            .synthesizeImpulseResponse(sampleRate: sampleRate, seed: options.seed, normalization: normalization)
    }

    private func traceCPU3D(tris: Array<RTTri3D>,
                            source: SIMD3<Float64>,
                            receivers: Array<SIMD3<Float64>>) -> Array<GA.Echogram> {
        let binCount = max(1, Int(ceil(options.maxDuration / options.binDuration)))
        let maxDist = options.maxDuration * medium.speedOfSound
        let invBin = 1.0 / options.binDuration
        let c = medium.speedOfSound
        let air = medium.airAbsorption.energyNpPerMeter
        let rRec = options.receiverRadius
        let rRec2 = rRec * rRec
        let invArea = 1.0 / (.pi * rRec2) // exact 3D flux normalization -> 1 / (4 pi r^2)
        let initEnergy = 1.0 / Float64(options.rayCount)
        let cutoff = options.energyThreshold * initEnergy
        let goldenAngle = 2.39996322972865332

        let workerCount = max(1, min(ProcessInfo.processInfo.activeProcessorCount, 16))
        let chunkSize = (options.rayCount + workerCount - 1) / workerCount

        let partial = RayTracePartialBuckets(workers: workerCount, receivers: receivers.count, bins: binCount)

        DispatchQueue.concurrentPerform(iterations: workerCount) { w in
            let startRay = w * chunkSize
            let endRay = min(options.rayCount, startRay + chunkSize)
            if startRay >= endRay { return }

            var local = Array(repeating: Array<SIMD8<Float64>>(repeating: .zero, count: binCount), count: receivers.count)
            var rng = SplitMix64(seed: options.seed &+ UInt64(w + 1) &* 0x9E37_79B9_7F4A_7C15)

            for rayIdx in startRay..<endRay {
                let z = 1.0 - 2.0 * (Float64(rayIdx) + 0.5) / Float64(options.rayCount)
                let rXY = sqrt(max(0.0, 1.0 - z * z))
                let phi = goldenAngle * Float64(rayIdx) + Float64(options.seed & 1023) * 0.006135923

                var origin = source
                var dir = simd.normalize(SIMD3<Float64>(rXY * cos(phi), rXY * sin(phi), z))
                var energy = SIMD8<Float64>(repeating: initEnergy)
                var totalDist = 0.0

                for _ in 0...options.maxBounces {
                    let remDist = maxDist - totalDist
                    if remDist <= 1e-4 { break }

                    var bestT = remDist
                    var hitIdx = -1
                    for (tIdx, t) in tris.enumerated() {
                        let e1 = t.v1 - t.v0
                        let e2 = t.v2 - t.v0
                        let p = simd.cross(dir, e2)
                        let det = simd.dot(e1, p)
                        if abs(det) < 1e-14 { continue }
                        let invDet = 1.0 / det
                        let s = origin - t.v0
                        let u = simd.dot(s, p) * invDet
                        if u < -1e-6 || u > 1.0 + 1e-6 { continue }
                        let q = simd.cross(s, e1)
                        let v = simd.dot(dir, q) * invDet
                        if v < -1e-6 || (u + v) > 1.0 + 1e-6 { continue }
                        let dist = simd.dot(e2, q) * invDet
                        if dist > 1e-4 && dist < bestT {
                            bestT = dist
                            hitIdx = tIdx
                        }
                    }

                    // Receiver sphere capture along [origin, origin + bestT * dir]
                    for (recIdx, recPos) in receivers.enumerated() {
                        let oc = recPos - origin
                        let proj = simd.dot(oc, dir)
                        if proj > 1e-4 && proj < bestT {
                            let d2 = simd.length_squared(oc) - proj * proj
                            if d2 < rRec2 {
                                let bin = Int(((totalDist + proj) / c) * invBin)
                                if bin >= 0 && bin < binCount {
                                    var dep = energy * invArea
                                    for b in 0..<8 { dep[b] *= exp(-air[b] * proj) }
                                    local[recIdx][bin] += dep
                                }
                            }
                        }
                    }

                    if hitIdx < 0 { break }

                    totalDist += bestT
                    let tri = tris[hitIdx]
                    var maxE = 0.0
                    for b in 0..<8 {
                        energy[b] *= exp(-air[b] * bestT) * tri.energyRefl[b]
                        if energy[b] > maxE { maxE = energy[b] }
                    }
                    if maxE < cutoff { break }

                    var n = tri.normal
                    if simd.dot(n, dir) > 0 { n = -n }
                    let hitPos = origin + dir * bestT

                    if rng.nextUniform() < tri.scattering {
                        let u1 = rng.nextUniform()
                        let u2 = rng.nextUniform()
                        let r = sqrt(u1)
                        let ph = 2.0 * .pi * u2
                        let lx = r * cos(ph)
                        let ly = r * sin(ph)
                        let lz = sqrt(max(0.0, 1.0 - u1))
                        let ref: SIMD3<Float64> = abs(n.z) < 0.9 ? SIMD3(0, 0, 1) : SIMD3(1, 0, 0)
                        let tVec = simd.normalize(simd.cross(ref, n))
                        let bVec = simd.cross(n, tVec)
                        dir = simd.normalize(tVec * lx + bVec * ly + n * lz)
                    } else {
                        dir = simd.normalize(dir - 2.0 * simd.dot(dir, n) * n)
                    }
                    origin = hitPos + n * 1e-4
                }
            }
            partial.storage[w] = local
        }

        return partial.merge(binDuration: options.binDuration)
    }
}

private final class RayTracePartialBuckets: @unchecked Sendable {
    var storage: Array<Array<Array<SIMD8<Float64>>>>
    let receiverCount: Int
    let binCount: Int

    init(workers: Int, receivers: Int, bins: Int) {
        self.receiverCount = receivers
        self.binCount = bins
        self.storage = Array(repeating: Array(repeating: Array(repeating: .zero, count: bins), count: receivers), count: workers)
    }

    func merge(binDuration: Float64) -> Array<GA.Echogram> {
        var merged = Array(repeating: Array<SIMD8<Float64>>(repeating: .zero, count: binCount), count: receiverCount)
        for worker in storage {
            for r in 0..<receiverCount {
                for b in 0..<binCount {
                    merged[r][b] += worker[r][b]
                }
            }
        }
        return merged.map { GA.Echogram(binDuration: binDuration, binCount: binCount, bins: $0) }
    }
}

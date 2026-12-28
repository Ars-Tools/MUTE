//
//  GeometricalAcousticsTests.swift
//  MUTE — Verification Suite for Geometrical Acoustics (`GA.FDN`, `GA.ImageSource`, `GA.RayTrace` on Metal RT)
//
import Foundation
import Metal
import Numerics
import Testing
import simd
@testable import PSP

@Suite
struct GeometricalAcousticsTestCases {

    // MARK: - 1. FDN Physical Calibration & Streaming Parity

    @Test
    func fdnDecayCalibrationAndStreamingParity() throws {
        let fs = 48_000.0
        for matrix in [GA.FDNMatrix.hadamard, .householder] {
            let fdn = GA.FDN(sampleRate: fs,
                             lineCount: 16,
                             t60Low: 1.2,
                             t60High: 0.4,
                             dampingCrossoverHz: 2000.0,
                             outputGain: 1.0,
                             matrix: matrix)
            let ir = fdn.renderImpulseResponse(duration: 1.5)
            let measuredT60 = try #require(ir.t60(startDB: -5.0, endDB: -25.0))
            // Broadband IR is dominated by slower low-frequency modes (~0.85..1.25 s)
            #expect(measuredT60 > 0.7 && measuredT60 < 1.35, "FDN (\(matrix)) broadband T60 = \(measuredT60)")

            // Verify high-frequency damping: compare DFT energy decay at 200 Hz vs 6000 Hz
            func bandEnergy(freqHz: Float64, startSec: Float64, durSec: Float64) -> Float64 {
                let i0 = Int(startSec * fs)
                let count = Int(durSec * fs)
                let om = 2.0 * .pi * freqHz / fs
                var re = 0.0, im = 0.0
                for k in 0..<count {
                    let s = ir.samples[i0 + k]
                    re += s * cos(om * Float64(k))
                    im -= s * sin(om * Float64(k))
                }
                return re * re + im * im
            }
            let ratioLow  = bandEnergy(freqHz: 200,  startSec: 0.45, durSec: 0.1) / max(bandEnergy(freqHz: 200,  startSec: 0.05, durSec: 0.1), 1e-30)
            let ratioHigh = bandEnergy(freqHz: 6000, startSec: 0.45, durSec: 0.1) / max(bandEnergy(freqHz: 6000, startSec: 0.05, durSec: 0.1), 1e-30)
            #expect(ratioHigh < ratioLow * 0.1, "High frequencies should decay much faster than low frequencies (\(matrix))")
        }

        // Verify block streaming in arbitrary chunk sizes matches single-shot IR bit-for-bit
        let fdn = GA.FDN(sampleRate: fs, lineCount: 8, t60Low: 0.8, t60High: 0.5)
        let ir = fdn.renderImpulseResponse(duration: 0.25)
        let proc = fdn.makeProcessor()
        let n = ir.samples.count
        var impulseIn = Array<Float64>(repeating: 0.0, count: n)
        impulseIn[0] = 1.0
        var streamed = Array<Float64>(repeating: 0.0, count: n)
        var offset = 0
        while offset < n {
            let chunk = min(137, n - offset)
            impulseIn[offset..<(offset + chunk)].withUnsafeBufferPointer { inSlice in
                streamed[offset..<(offset + chunk)].withUnsafeMutableBufferPointer { outSlice in
                    proc.process(input: inSlice, output: outSlice, frames: chunk, accumulate: false)
                }
            }
            offset += chunk
        }
        let maxDiff = zip(ir.samples, streamed).map { abs($0 - $1) }.max() ?? 0
        #expect(maxDiff < 1e-13, "Streaming block FDN vs IR mismatch: \(maxDiff)")
    }

    // MARK: - 2. Image Source Method (2D & 3D Shoebox vs General Mesh + FDN)

    @Test
    func imageSourceShoeboxVsGeneralMeshAndFDN() throws {
        let size = SIMD3<Float64>(6.0, 5.0, 3.0)
        let source = SIMD3<Float64>(1.5, 1.8, 1.2)
        let receiver = SIMD3<Float64>(4.2, 3.1, 1.5)
        let mat = GA.Material(absorption: 0.25, scattering: 0.0)
        let opts = GA.ImageSourceOptions(maxOrder: 2, includeDirect: true)

        // Analytical shoebox lattice ISM
        let ismBox = GA.ImageSource3D(roomSize: size, medium: .lossless, options: opts) { _ in mat }
        let boxPaths = ismBox.tracePaths(source: source, receiver: receiver)

        // Exact L1 ball count in 3D for order <= 2: 1 + 6 + 18 = 25 paths
        #expect(boxPaths.count == 25, "Expected 25 paths up to order 2, got \(boxPaths.count)")
        #expect(boxPaths[0].order == 0)
        let directDist = simd.distance(source, receiver)
        #expect(abs(boxPaths[0].distance - directDist) < 1e-12)
        #expect(abs(boxPaths[0].gain - 1.0 / (4.0 * .pi * directDist)) < 1e-12)

        // General-mesh ISM from subdivided Geometry3D.Mesh.box (tests coplanar wall grouping + back-trace validation!)
        let boxMesh = Geometry3D.Mesh.box(origin: .zero, size: size, maxEdgeLength: 1.5)
        let ismMesh = GA.ImageSource3D(mesh: boxMesh, medium: .lossless, options: opts) { _ in mat }
        let meshPaths = ismMesh.tracePaths(source: source, receiver: receiver)

        #expect(meshPaths.count == boxPaths.count, "General mesh ISM path count (\(meshPaths.count)) != shoebox (\(boxPaths.count))")
        for (bp, mp) in zip(boxPaths, meshPaths) {
            #expect(abs(bp.distance - mp.distance) < 1e-9)
            #expect(abs(bp.gain - mp.gain) < 1e-9)
        }

        // Complex Helmholtz transfer function parity between shoebox and general mesh
        let tfBox  = ismBox.transferFunction(wavenumber: 3.0, source: source, receiver: receiver)
        let tfMesh = ismMesh.transferFunction(wavenumber: 3.0, source: source, receiver: receiver)
        #expect((tfBox - tfMesh).magnitude / max(tfBox.magnitude, 1e-12) < 1e-9)

        // Integrated ISM + FDN Room Impulse Response: verify T60 tracks theoretical Eyring T60
        let ismRoom = GA.ImageSource3D(
            roomSize: SIMD3(8.0, 6.0, 4.0),
            medium: .lossless,
            options: .init(maxOrder: 3)
        ) { tag in
            tag == Geometry3D.BoxFace.floor ? GA.Material(absorption: 0.30) : GA.Material(absorption: 0.15)
        }
        let targetEyring = ismRoom.eyringT60[3]
        let rir = ismRoom.renderImpulseResponse(source: SIMD3(2, 2, 1.5),
                                                receiver: SIMD3(6, 4, 1.5),
                                                sampleRate: 48_000,
                                                duration: 2.0,
                                                includeFDN: true)
        let measuredT60 = try #require(rir.t60(startDB: -5.0, endDB: -25.0))
        let relErr = abs(measuredT60 - targetEyring) / targetEyring
        print(String(format: "ISM+FDN 3D Room: measured T60=%.3fs vs Eyring=%.3fs (relErr=%.1f%%)",
                     measuredT60, targetEyring, relErr * 100))
        #expect(relErr < 0.20, "ISM+FDN T60 (\(measuredT60)s) deviated from Eyring (\(targetEyring)s)")

        // 2D rectangular vs general-mesh ISM parity
        let rect2D = Geometry2D.Triangulation.rectangle(size: SIMD2(5.0, 4.0), maxEdgeLength: 1.0)
        let ism2Rect = GA.ImageSource2D(roomSize: SIMD2(5.0, 4.0), medium: .lossless, options: .init(maxOrder: 2)) { _ in mat }
        let ism2Gen  = GA.ImageSource2D(triangulation: rect2D, medium: .lossless, options: .init(maxOrder: 2)) { _ in mat }
        let p2A = ism2Rect.tracePaths(source: SIMD2(1.2, 1.5), receiver: SIMD2(3.7, 2.6))
        let p2B = ism2Gen.tracePaths(source: SIMD2(1.2, 1.5), receiver: SIMD2(3.7, 2.6))
        #expect(p2A.count == 13) // 1 + 4 + 8 = 13 paths in 2D up to order 2
        #expect(p2B.count == p2A.count)
        for (a, b) in zip(p2A, p2B) {
            #expect(abs(a.distance - b.distance) < 1e-9)
            #expect(abs(a.gain - b.gain) < 1e-9)
        }
    }

    // MARK: - 3. Image Source Occlusion in Non-Convex L-Shaped Room

    @Test
    func imageSourceLShapedRoomOcclusion3D() {
        let lRoom = Geometry3D.TetrahedralMesh.lShapedRoom(
            width: 6.0, depth: 6.0,
            cutoutWidth: 3.0, cutoutDepth: 3.0,
            height: 3.0,
            maxEdgeLength: 1.5
        )
        let ism = GA.ImageSource3D(mesh: lRoom,
                                   medium: .lossless,
                                   options: .init(maxOrder: 2, includeDirect: true)) { _ in .plaster }

        // Source in bottom-right wing (4.5, 1.5, 1.5), Receiver in top-left wing (1.5, 4.5, 1.5):
        // Straight line passes through the cutout corner (3, 3) -> MUST BE OCCLUDED!
        let src = SIMD3<Float64>(4.8, 1.2, 1.5)
        let recOccluded = SIMD3<Float64>(1.2, 4.8, 1.5)
        let occludedPaths = ism.tracePaths(source: src, receiver: recOccluded)
        #expect(!occludedPaths.contains(where: { $0.order == 0 }), "Direct path around L-corner must be occluded")
        #expect(occludedPaths.contains(where: { $0.order >= 1 }), "Specular reflections around L-corner must still reach receiver")

        // Receiver in same wing (2.0, 1.5, 1.5): direct path MUST be visible
        let recVisible = SIMD3<Float64>(2.0, 1.5, 1.5)
        let visiblePaths = ism.tracePaths(source: src, receiver: recVisible)
        #expect(visiblePaths.first?.order == 0, "Unobstructed direct path must be found")
    }

    // MARK: - 4. Metal Hardware Ray Tracing: Free-Field Flux, Eyring T60, GPU vs CPU Parity & Speedup

    @Test
    func rayTrace3DMetalHardwareFreeFieldAndEyringT60() throws {
        // 1) Free-field 1 / (4 pi r^2) flux accuracy in an anechoic enclosure on Metal RT
        let anechoicBox = Geometry3D.Mesh.box(center: .zero, size: SIMD3(40, 40, 40))
        let ffRT = GA.RayTrace3D(
            mesh: anechoicBox,
            medium: .lossless,
            options: .init(rayCount: 200_000, maxBounces: 2, receiverRadius: 0.25, binDuration: 0.002, maxDuration: 0.1, backend: .auto)
        ) { _ in .open }

        if let dev = MTLCreateSystemDefaultDevice(), dev.supportsRaytracing {
            #expect(ffRT.usesMetalHardwareRayTracing, "Metal 3.0 Hardware Ray Tracing should be active on this Apple Silicon GPU")
        }

        let r1 = 1.5, r2 = 3.0
        let ffEchos = ffRT.traceEchograms(source: .zero, receivers: [SIMD3(r1, 0, 0), SIMD3(r2, 0, 0)])
        let i1 = ffEchos[0].totalBandEnergy[3]
        let i2 = ffEchos[1].totalBandEnergy[3]
        let exactI1 = 1.0 / (4.0 * .pi * r1 * r1)
        let exactI2 = 1.0 / (4.0 * .pi * r2 * r2)
        let err1 = abs(i1 - exactI1) / exactI1
        let err2 = abs(i2 - exactI2) / exactI2
        print(String(format: "Metal RT Free-Field: r=%.1fm I=%.5f (exact %.5f, err=%.2f%%) | r=%.1fm I=%.5f (exact %.5f, err=%.2f%%)",
                     r1, i1, exactI1, err1 * 100, r2, i2, exactI2, err2 * 100))
        #expect(err1 < 0.04, "Free-field intensity error at r=1.5m: \(err1)")
        #expect(err2 < 0.06, "Free-field intensity error at r=3.0m: \(err2)")

        // 2) Diffuse frequency-dependent shoebox room Eyring T60 verification on Metal RT (100,000 rays)
        // Uniformly distributed frequency-dependent absorption + Lambertian scattering satisfies Eyring's diffuse-field theory.
        let roomMesh = Geometry3D.Mesh.box(origin: .zero, size: SIMD3(8.0, 6.0, 4.0), maxEdgeLength: 2.0)
        let diffuseMat = GA.Material(
            absorption: SIMD8(0.08, 0.10, 0.14, 0.20, 0.28, 0.36, 0.44, 0.50),
            scattering: SIMD8(repeating: 0.65)
        )
        let rtGPU = GA.RayTrace3D(
            mesh: roomMesh,
            medium: .init(), // includes physical ISO 9613-1 air absorption
            options: .init(rayCount: 100_000, maxBounces: 120, receiverRadius: 0.35, binDuration: 0.005, maxDuration: 2.5, backend: .metal)
        ) { _ in diffuseMat }
        let tGPU0 = CFAbsoluteTimeGetCurrent()
        let echoGPU = rtGPU.traceEchogram(source: SIMD3(2.0, 2.0, 1.5), receiver: SIMD3(6.0, 4.0, 1.5))
        let dtGPU = CFAbsoluteTimeGetCurrent() - tGPU0

        let eyring = rtGPU.eyringT60
        let t60Low  = try #require(echoGPU.t60(band: 1)) // 125 Hz
        let t60Mid  = try #require(echoGPU.t60(band: 4)) // 1000 Hz
        let t60High = try #require(echoGPU.t60(band: 6)) // 4000 Hz

        print(String(format: "Metal RT 100k rays (%.3fs): T60[125Hz]=%.2fs (Eyring %.2fs) | T60[1kHz]=%.2fs (Eyring %.2fs) | T60[4kHz]=%.2fs (Eyring %.2fs)",
                     dtGPU, t60Low, eyring[1], t60Mid, eyring[4], t60High, eyring[6]))

        #expect(t60Low > t60Mid && t60Mid > t60High, "Frequency-dependent absorption must yield T60(125Hz) > T60(1kHz) > T60(4kHz)")
        #expect(abs(t60Low  - eyring[1]) / eyring[1] < 0.12, "125 Hz Metal RT T60 vs Eyring mismatch")
        #expect(abs(t60Mid  - eyring[4]) / eyring[4] < 0.12, "1 kHz Metal RT T60 vs Eyring mismatch")
        #expect(abs(t60High - eyring[6]) / eyring[6] < 0.12, "4 kHz Metal RT T60 vs Eyring mismatch")

        // 3) Metal GPU vs CPU parity & timing benchmark on 3D L-shaped room (5,000 rays)
        let lMesh = Geometry3D.Mesh.lShapedRoom(width: 8, depth: 7, cutoutWidth: 3, cutoutDepth: 3, height: 3.5, maxEdgeLength: 1.5)
        let cmpMat: (Int) -> GA.Material = { _ in GA.Material(absorption: 0.20, scattering: 0.35) }
        let cmpOptsGPU = GA.RayTraceOptions(rayCount: 5_000, maxBounces: 60, receiverRadius: 0.35, binDuration: 0.005, maxDuration: 1.5, backend: .metal)
        let cmpOptsCPU = GA.RayTraceOptions(rayCount: 5_000, maxBounces: 60, receiverRadius: 0.35, binDuration: 0.005, maxDuration: 1.5, backend: .cpu)

        let rtL_GPU = GA.RayTrace3D(mesh: lMesh, medium: .lossless, options: cmpOptsGPU, material: cmpMat)
        let rtL_CPU = GA.RayTrace3D(mesh: lMesh, medium: .lossless, options: cmpOptsCPU, material: cmpMat)

        let t0 = CFAbsoluteTimeGetCurrent()
        let eL_GPU = rtL_GPU.traceEchogram(source: SIMD3(6.0, 2.0, 1.5), receiver: SIMD3(2.0, 5.0, 1.5))
        let dtL_GPU = CFAbsoluteTimeGetCurrent() - t0

        let t1 = CFAbsoluteTimeGetCurrent()
        let eL_CPU = rtL_CPU.traceEchogram(source: SIMD3(6.0, 2.0, 1.5), receiver: SIMD3(2.0, 5.0, 1.5))
        let dtL_CPU = CFAbsoluteTimeGetCurrent() - t1

        let t60L_GPU = try #require(eL_GPU.t60(band: 3))
        let t60L_CPU = try #require(eL_CPU.t60(band: 3))
        let eDiff = abs(eL_GPU.totalBandEnergy[3] - eL_CPU.totalBandEnergy[3]) / max(eL_CPU.totalBandEnergy[3], 1e-30)
        print(String(format: "3D L-Room RT (5k rays, %d tris): Metal=%.4fs (T60=%.2fs) vs CPU=%.3fs (T60=%.2fs) | energyDiff=%.2f%% | speedup=%.0fx",
                     lMesh.triangleCount, dtL_GPU, t60L_GPU, dtL_CPU, t60L_CPU, eDiff * 100, dtL_CPU / max(dtL_GPU, 1e-6)))

        #expect(eDiff < 0.08, "Metal vs CPU total energy mismatch: \(eDiff)")
        #expect(abs(t60L_GPU - t60L_CPU) / t60L_CPU < 0.10, "Metal vs CPU T60 mismatch: \(t60L_GPU) vs \(t60L_CPU)")

        // Synthesize playable RIR from Metal RT echogram
        let rirL = eL_GPU.synthesizeImpulseResponse(sampleRate: 48_000)
        #expect(rirL.samples.count == Int(1.5 * 48_000))
        let rirT60 = try #require(rirL.t60())
        #expect(abs(rirT60 - t60L_GPU) / t60L_GPU < 0.15)
    }

    // MARK: - 5. 2D Ray Tracing Verification

    @Test
    func rayTrace2DFreeFieldAndLShapedRoom() throws {
        // 1) Free-field 1 / (2 pi r) intensity in 2D anechoic box
        let bigBox = Geometry2D.Triangulation.rectangle(center: .zero, size: SIMD2(40, 40), maxEdgeLength: 10)
        let rtFF = GA.RayTrace2D(
            triangulation: bigBox,
            medium: .lossless,
            options: .init(rayCount: 50_000, maxBounces: 1, receiverRadius: 0.2, binDuration: 0.002, maxDuration: 0.1)
        ) { _ in .open }

        let r = 2.0
        let echoFF = rtFF.traceEchogram(source: .zero, receiver: SIMD2(r, 0))
        let actualI = echoFF.totalBandEnergy[3]
        let exactI = 1.0 / (2.0 * .pi * r)
        let relErr = abs(actualI - exactI) / exactI
        #expect(relErr < 0.03, "2D free-field ray intensity mismatch: \(actualI) vs \(exactI) (err=\(relErr))")

        // 2) Closed 2D L-shaped room exponential energy decay
        let l2D = Geometry2D.Triangulation.lShapedRoom(width: 6, depth: 5, cutoutWidth: 2.5, cutoutDepth: 2.0, maxEdgeLength: 0.5)
        let rtL = GA.RayTrace2D(
            triangulation: l2D,
            medium: .lossless,
            options: .init(rayCount: 10_000, maxBounces: 60, receiverRadius: 0.25, binDuration: 0.004, maxDuration: 1.0)
        ) { _ in GA.Material(absorption: 0.20, scattering: 0.30) }
        let echoL = rtL.traceEchogram(source: SIMD2(4.5, 1.5), receiver: SIMD2(1.5, 4.0))
        let t60 = try #require(echoL.t60(band: 3))
        #expect(t60 > 0.15 && t60 < 1.5, "2D L-shaped room ray-trace T60 = \(t60)")
    }

    // MARK: - 6. Metal 4 Cooperative Multi-Solver Scheduling (Shared Queue, Compiler & Single Command Buffer)

    @Test
    func metal4CooperativeSingleCommandBufferScheduling() throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing else { return }

        // Caller creates ONE shared MTL4CommandQueue, ONE allocator & ONE MTL4CommandBuffer,
        // and scopes ONE transient MTL4Compiler strictly to the initialization pass.
        let queue = try #require(device.makeMTL4CommandQueue())
        let allocator = try #require(device.makeCommandAllocator())
        let cmdBuf = try #require(device.makeCommandBuffer())
        let event = try #require(device.makeSharedEvent())

        let roomMesh = Geometry3D.Mesh.box(origin: .zero, size: SIMD3(8.0, 6.0, 4.0), maxEdgeLength: 2.0)
        let sphere = Geometry3D.Mesh.sphere(radius: 1.0, subdivisions: 2, equalArea: true) // 320 tris

        // Initialize GA.RayTrace3D, BEM.Direct3D, and BEM.Indirect3D all sharing the caller's queue & single transient compiler
        // (matching MUGE's `on: MTL4CommandQueue`, `with: MTL4Compiler`, `with: MTL4CommandBuffer` convention)
        weak var weakCompiler: AnyObject?
        let (rt, bemDirect, bemIndirect): (GA.RayTrace3D, BEM.Direct3D<BEM.GMRES>, BEM.Indirect3D<BEM.GMRES>) = try autoreleasepool {
            let compilerDesc = MTL4CompilerDescriptor()
            compilerDesc.label = "App.Shared.MTL4Compiler"
            let compiler = try device.makeCompiler(descriptor: compilerDesc)
            weakCompiler = compiler

            let rt = GA.RayTrace3D(
                mesh: roomMesh,
                medium: .lossless,
                options: .init(rayCount: 40_000, maxBounces: 80, receiverRadius: 0.35, binDuration: 0.005, maxDuration: 1.5, backend: .metal),
                on: queue,
                with: compiler
            ) { _ in GA.Material(absorption: 0.25, scattering: 0.60) }

            let bemDirect = try BEM.Direct(
                wavenumber: 1.8,
                mesh: sphere,
                condition: .rigid,
                options: .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
                solver: .gmres(tolerance: 1e-4, on: queue, with: compiler)
            )
            let bemIndirect = try BEM.Indirect(
                wavenumber: 1.8,
                mesh: sphere,
                condition: .rigid,
                options: .init(formulation: .combined, normalOrientation: .intoDomain),
                solver: .gmres(tolerance: 1e-4, on: queue, with: compiler)
            )
            return (rt, bemDirect, bemIndirect)
        }
        // Verify none of the solvers retain the transient MTL4Compiler at steady state
        #expect(weakCompiler == nil, "Solvers must release the caller's transient MTL4Compiler after initialization")

        #expect(rt.usesMetalHardwareRayTracing)
        #expect(rt.residencySet != nil)
        #expect(bemDirect.residencySet != nil)
        #expect(bemIndirect.residencySet != nil)

        let ones = Array<Complex128>(repeating: 1, count: sphere.triangleCount)

        // Encode ALL THREE workloads cooperatively into ONE single MTL4CommandBuffer!
        cmdBuf.beginCommandBuffer(allocator: allocator)
        let encRT = try #require(rt.encode(with: cmdBuf,
                                           source: SIMD3(2.0, 2.0, 1.5),
                                           receivers: [SIMD3(6.0, 4.0, 1.5)]))
        let encDirect = try #require(bemDirect.encodeMultiply(with: cmdBuf, x: ones))
        let encIndirect = try #require(bemIndirect.encodeMultiply(with: cmdBuf, x: ones))
        cmdBuf.endCommandBuffer()

        // Single commit + single MTLSharedEvent wait for all 3 GPU physics tasks
        queue.commit([cmdBuf])
        queue.signalEvent(event, value: 1)
        #expect(event.wait(untilSignaledValue: 1, timeoutMS: 10_000))

        // Verify all 3 outputs match standalone execution
        let echos = encRT.readEchograms()
        let t60 = try #require(echos[0].t60(band: 3))
        let eyring = rt.eyringT60[3]
        #expect(abs(t60 - eyring) / eyring < 0.15, "Cooperative Metal 4 RT T60=\(t60) vs Eyring=\(eyring)")

        let yDirectCoop = encDirect.readResult()
        let yDirectSync = bemDirect.multiply(ones)
        let errDir = zip(yDirectCoop, yDirectSync).map { ($0 - $1).magnitude }.max() ?? 0
        #expect(errDir < 1e-12, "Cooperative Metal 4 Direct BEM matvec mismatch: \(errDir)")

        let yIndirectCoop = encIndirect.readResult()
        let yIndirectSync = bemIndirect.multiply(ones)
        let errInd = zip(yIndirectCoop, yIndirectSync).map { ($0 - $1).magnitude }.max() ?? 0
        #expect(errInd < 1e-12, "Cooperative Metal 4 Indirect BEM matvec mismatch: \(errInd)")
    }

    // MARK: - 7. 12-Second Cathedral + Far-Mic Monotonic Tail Decay & Out-of-Box Singularity Guard

    @Test
    func cathedralFarMic12SecondMonotonicTailDecayAndBoxClamping() throws {
        let fs = 48_000.0
        let cathedralSize = SIMD3<Float64>(26.0, 44.0, 23.0)
        let matWall  = GA.Material(absorption: 0.13, scattering: 0.15)
        let matFloor = GA.Material(absorption: 0.10, scattering: 0.10)
        let matCeil  = GA.Material(absorption: 0.12, scattering: 0.15)
        let airDB = SIMD8<Float64>(repeating: 0.002)
        let medium = GA.Medium(speedOfSound: 343.0,
                               airDensity: 1.204,
                               airAbsorption: .fromDecibelsPerMeter(airDB))

        let ism = GA.ImageSource3D(
            roomSize: cathedralSize,
            origin: .zero,
            medium: medium,
            options: .init(maxOrder: 4, includeDirect: true)
        ) { face in
            switch face {
            case 4: return matFloor
            case 5: return matCeil
            default: return matWall
            }
        }

        // Verify out-of-box negative-Y receiver on origin=.zero never hits a 1/(4πr) mirror-image singularity
        let mirroredSingularityProbe = ism.tracePaths(
            source: SIMD3(2.470, 0.766, 1.180),
            receiver: SIMD3(2.470, -0.766, 1.180)
        )
        #expect(!mirroredSingularityProbe.isEmpty)
        let maxSingularityGain = mirroredSingularityProbe.map(\.gain).max() ?? .infinity
        #expect(maxSingularityGain.isFinite && maxSingularityGain < 100.0,
                "Out-of-box receiver must clamp inside box and avoid mirror singularity (got \(maxSingularityGain))")

        // Exact Concert Grand + Cathedral far-mic setup: roomOffset = (12.26, 21.42, 0.0)
        let roomOffset = SIMD3<Float64>(12.26, 21.42, 0.0)
        let emitters: [GA.Transducer3D] = [
            .omni(position: roomOffset + SIMD3(0.30, 0.30, 0.80)),
            .omni(position: roomOffset + SIMD3(0.75, 0.85, 0.80)),
            .omni(position: roomOffset + SIMD3(1.10, 0.40, 0.80)),
            .omni(position: roomOffset + SIMD3(1.30, 0.45, 0.80)),
        ]
        let receivers: [GA.Transducer3D] = [
            .omni(position: SIMD3(14.73, 20.654, 1.180)), // Local (2.470, -0.766, 1.180)
            .omni(position: SIMD3(14.86, 21.120, 1.140)), // Local (2.600, -0.300, 1.140)
        ]

        let mimo = try #require(GA.MIMORoomProcessor(sampleRate: fs, emitterCount: emitters.count, maxReceiverCount: 2))
        #expect(mimo.prepare(
            imageSource: ism,
            emitters: emitters,
            receivers: receivers,
            directPath: .external(advanceSeconds: 0.00488),
            includeFDN: true
        ))

        // Step 576,000 frames (12.0 s @ 48 kHz) from a unit impulse across all 4 emitters
        let totalFrames = 576_000
        let block = 1024
        var inChunk = Array<Float64>(repeating: 0.0, count: block * emitters.count)
        var outPlanar = Array<Float64>(repeating: 0.0, count: 2 * block)

        var sumSqEarlyTail = 0.0 // [1.0 s ..< 4.0 s]
        var sumSqMidTail   = 0.0 // [4.5 s ..< 7.5 s]
        var sumSqLateTail  = 0.0 // [8.0 s ..< 11.0 s]
        var countEarly = 0
        var countMid   = 0
        var countLate  = 0
        var allFinite  = true

        var offset = 0
        while offset < totalFrames {
            let n = min(block, totalFrames - offset)
            if offset == 0 {
                for z in 0..<emitters.count { inChunk[z] = 1.0 }
            }
            mimo.render(acceleration: inChunk,
                        pressure: &outPlanar,
                        frames: n,
                        channels: 2,
                        stride: block,
                        accumulate: false)
            if offset == 0 {
                for z in 0..<emitters.count { inChunk[z] = 0.0 }
            }

            for f in 0..<n {
                let g = offset + f
                let l = outPlanar[f]
                let r = outPlanar[block + f]
                if !l.isFinite || !r.isFinite {
                    allFinite = false
                }
                let e = 0.5 * (l * l + r * r)
                if g >= 48_000 && g < 192_000 {
                    sumSqEarlyTail += e
                    countEarly += 1
                } else if g >= 216_000 && g < 360_000 {
                    sumSqMidTail += e
                    countMid += 1
                } else if g >= 384_000 && g < 528_000 {
                    sumSqLateTail += e
                    countLate += 1
                }
            }
            offset += n
        }

        let rms1to4  = (sumSqEarlyTail / Double(max(1, countEarly))).squareRoot()
        let rms45to75 = (sumSqMidTail / Double(max(1, countMid))).squareRoot()
        let rms8to11 = (sumSqLateTail / Double(max(1, countLate))).squareRoot()

        #expect(allFinite, "Cathedral 12s IR contained non-finite samples")
        #expect(rms1to4 > 1e-6, "Cathedral 1..4s tail RMS unexpectedly silent: \(rms1to4)")
        #expect(rms45to75 < rms1to4 * 0.25, "Cathedral mid-tail failed to decay monotonically: \(rms45to75) vs \(rms1to4)")
        #expect(rms8to11 < rms45to75 * 0.25, "Cathedral late-tail failed to decay monotonically: \(rms8to11) vs \(rms45to75)")
        #expect(rms8to11 < rms1to4 * 0.05, "Cathedral rms(8..11s)=\(rms8to11) must be < 0.05 * rms(1..4s)=\(rms1to4)")
    }
}

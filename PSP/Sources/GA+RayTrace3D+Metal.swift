//
//  GA+RayTrace3D+Metal.swift
//  MUTE — Metal 4 Hardware-Accelerated 3D Acoustic Ray Tracing Engine
//         Uses `MTL4Compiler`, `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`,
//         `MTL4ArgumentTable`, `MTLResidencySet`, and `MTL4PrimitiveAccelerationStructureDescriptor`.
//
import Foundation
import Metal
import simd

/// Thread-safe per-device cache for compiled Metal 4 acoustic ray tracing pipelines (never retains `MTL4Compiler`).
private final class Metal4RayTracePipelineCache: @unchecked Sendable {
    static let shared = Metal4RayTracePipelineCache()
    private let lock = NSLock()
    private var pipelines: Dictionary<UInt64, any MTLComputePipelineState> = [:]

    func pipeline(on runtime: Metal4Runtime, with compiler: (any MTL4Compiler)?) -> (any MTLComputePipelineState)? {
        guard runtime.device.supportsRaytracing else { return nil }
        let key = runtime.device.registryID
        lock.lock()
        if let cached = pipelines[key] {
            lock.unlock()
            return cached
        }
        lock.unlock()

        guard let pipe = try? runtime.withTransientCompiler(using: compiler, label: "MUTE.PSP.GA.RT.Compiler", { comp in
            let compileOpts = MTLCompileOptions()
            compileOpts.languageVersion = .version3_0

            let libDesc = MTL4LibraryDescriptor()
            libDesc.source = gaRayTraceMetalSource
            libDesc.options = compileOpts
            libDesc.name = "MUTE.PSP.GA.RayTrace3D"

            let lib = try comp.makeLibrary(descriptor: libDesc)

            let fnDesc = MTL4LibraryFunctionDescriptor()
            fnDesc.library = lib
            fnDesc.name = "ga_raytrace_3d_kernel"

            let pipeDesc = MTL4ComputePipelineDescriptor()
            pipeDesc.computeFunctionDescriptor = fnDesc
            pipeDesc.label = "MUTE.PSP.GA.RayTrace3D.Pipeline"
            return try comp.makeComputePipelineState(descriptor: pipeDesc)
        }) else {
            return nil
        }

        lock.lock()
        pipelines[key] = pipe
        lock.unlock()
        return pipe
    }
}

/// Strictly 16-byte-aligned GPU structs using only SIMD4/UInt4 fields (100% identical layout in Swift & MSL).
private struct MaterialGPU {
    var reflLo: SIMD4<Float>
    var reflHi: SIMD4<Float>
    var scatteringPad: SIMD4<Float>
}

private struct ReceiverGPU {
    var posAndRadius: SIMD4<Float>
}

private struct RayTraceParamsGPU {
    var sourceAndSpeed: SIMD4<Float>
    var airNpLo: SIMD4<Float>
    var airNpHi: SIMD4<Float>
    var timingAndCutoff: SIMD4<Float>
    var counts: SIMD4<UInt32>
    var seedPad: SIMD4<UInt32>
}

extension GA {
    /// Handle to an acoustic ray-tracing pass encoded into a caller-provided `MTL4CommandBuffer`.
    /// Retains transient GPU buffers, argument table, and residency set until the caller commits
    /// the command buffer, waits for GPU completion, and calls `readEchograms()`.
    public final class EncodedRayTrace: @unchecked Sendable {
        private let receiverCount: Int
        private let binCount: Int
        private let binDuration: Float64
        private let histogramBuffer: any MTLBuffer
        private let receiverBuffer: any MTLBuffer
        private let paramsBuffer: any MTLBuffer
        private let argumentTable: any MTL4ArgumentTable
        private let passResidencySet: any MTLResidencySet

        init(receiverCount: Int,
             binCount: Int,
             binDuration: Float64,
             histogramBuffer: any MTLBuffer,
             receiverBuffer: any MTLBuffer,
             paramsBuffer: any MTLBuffer,
             argumentTable: any MTL4ArgumentTable,
             passResidencySet: any MTLResidencySet) {
            self.receiverCount = receiverCount
            self.binCount = binCount
            self.binDuration = binDuration
            self.histogramBuffer = histogramBuffer
            self.receiverBuffer = receiverBuffer
            self.paramsBuffer = paramsBuffer
            self.argumentTable = argumentTable
            self.passResidencySet = passResidencySet
        }

        /// Read back the accumulated 8-octave-band echograms after the caller's `MTL4CommandBuffer` completes.
        public func readEchograms() -> Array<GA.Echogram> {
            let totalFloats = receiverCount * binCount * 8
            let rawPtr = histogramBuffer.contents().bindMemory(to: Float.self, capacity: totalFloats)
            var echograms: Array<GA.Echogram> = []
            echograms.reserveCapacity(receiverCount)
            for rIdx in 0..<receiverCount {
                var bins = Array<SIMD8<Float64>>(repeating: .zero, count: binCount)
                let recBase = rIdx * binCount * 8
                for bIdx in 0..<binCount {
                    let off = recBase + bIdx * 8
                    bins[bIdx] = SIMD8<Float64>(
                        Float64(rawPtr[off + 0]), Float64(rawPtr[off + 1]),
                        Float64(rawPtr[off + 2]), Float64(rawPtr[off + 3]),
                        Float64(rawPtr[off + 4]), Float64(rawPtr[off + 5]),
                        Float64(rawPtr[off + 6]), Float64(rawPtr[off + 7])
                    )
                }
                echograms.append(GA.Echogram(binDuration: binDuration, binCount: binCount, bins: bins))
            }
            return echograms
        }
    }
}

/// Persistent Metal 4 GPU ray-tracing scene holding a hardware BVH (`MTLAccelerationStructure`),
/// scene buffers, compiled pipeline, and committed `MTLResidencySet` (never retains `MTL4Compiler`).
final class MetalRayTraceEngine3D: @unchecked Sendable {
    let runtime: Metal4Runtime
    let pipeline: any MTLComputePipelineState
    let accelerationStructure: any MTLAccelerationStructure
    let vertexBuffer: any MTLBuffer
    let indexBuffer: any MTLBuffer
    let triNormalsBuffer: any MTLBuffer
    let triMatIdsBuffer: any MTLBuffer
    let materialsBuffer: any MTLBuffer
    let sceneResidencySet: any MTLResidencySet
    let activeThreadgroupWidth: Int
    let triangleCount: Int

    init?(mesh: Geometry3D.Mesh,
          materialsByTag: (Int) -> GA.Material,
          on queue: (any MTL4CommandQueue)? = nil,
          serializer: Metal4QueueSerializer? = nil,
          with compiler: (any MTL4Compiler)? = nil) {
        guard !mesh.indices.isEmpty,
              let rt = Metal4Runtime.resolve(on: queue, serializer: serializer, device: compiler?.device),
              let pipe = Metal4RayTracePipelineCache.shared.pipeline(on: rt, with: compiler) else {
            return nil
        }

        let dev = rt.device
        self.runtime = rt
        self.pipeline = pipe
        self.triangleCount = mesh.triangleCount

        // Runtime device-adaptive threadgroup width (multiple of SIMD width, <= maxTotalThreadsPerThreadgroup)
        let simdW = max(1, pipe.threadExecutionWidth)
        let maxW = max(simdW, pipe.maxTotalThreadsPerThreadgroup)
        self.activeThreadgroupWidth = min(maxW, max(simdW, (256 / simdW) * simdW))

        // 1) Pack vertices (SIMD3<Float>, stride 16) and triangle indices (UInt32) for Metal 4 BVH
        let vertsF32 = mesh.vertices.map { SIMD3<Float>(Float($0.x), Float($0.y), Float($0.z)) }
        var flatIndices: Array<UInt32> = []
        flatIndices.reserveCapacity(mesh.indices.count * 3)
        for f in mesh.indices {
            flatIndices.append(f.x)
            flatIndices.append(f.y)
            flatIndices.append(f.z)
        }

        guard let vBuf = dev.makeBuffer(bytes: vertsF32,
                                        length: vertsF32.count * MemoryLayout<SIMD3<Float>>.stride,
                                        options: .storageModeShared),
              let iBuf = dev.makeBuffer(bytes: flatIndices,
                                        length: flatIndices.count * MemoryLayout<UInt32>.stride,
                                        options: .storageModeShared) else {
            return nil
        }
        self.vertexBuffer = vBuf
        self.indexBuffer = iBuf

        // 2) Build hardware triangle BVH on the injected MTL4CommandQueue via MTL4ComputeCommandEncoder
        let geomDesc = MTL4AccelerationStructureTriangleGeometryDescriptor()
        geomDesc.vertexBuffer = MTL4BufferRange(bufferAddress: vBuf.gpuAddress, length: UInt64(vBuf.length))
        geomDesc.vertexStride = MemoryLayout<SIMD3<Float>>.stride
        geomDesc.vertexFormat = .float3
        geomDesc.indexBuffer = MTL4BufferRange(bufferAddress: iBuf.gpuAddress, length: UInt64(iBuf.length))
        geomDesc.indexType = .uint32
        geomDesc.triangleCount = mesh.indices.count
        geomDesc.opaque = true

        let accelDesc = MTL4PrimitiveAccelerationStructureDescriptor()
        accelDesc.geometryDescriptors = [geomDesc]

        let sizes = dev.accelerationStructureSizes(descriptor: accelDesc)
        guard let accelStruct = dev.makeAccelerationStructure(size: sizes.accelerationStructureSize),
              let scratchBuf = dev.makeBuffer(length: max(sizes.buildScratchBufferSize, 16), options: .storageModePrivate),
              let buildResidency = try? rt.makeResidencySet(allocations: [vBuf, iBuf, accelStruct, scratchBuf],
                                                            label: "MUTE.PSP.GA.RT.BVHBuild") else {
            return nil
        }

        let builtOK = rt.submitAndWait(encode: { cmdBuf in
            cmdBuf.useResidencySet(buildResidency)
            guard let enc = cmdBuf.makeComputeCommandEncoder() else { return false }
            enc.build(destinationAccelerationStructure: accelStruct,
                      descriptor: accelDesc,
                      scratchBuffer: MTL4BufferRange(bufferAddress: scratchBuf.gpuAddress, length: UInt64(scratchBuf.length)))
            enc.endEncoding()
            return true
        })
        guard builtOK else { return nil }
        self.accelerationStructure = accelStruct

        // 3) Pack per-triangle unit normals (SIMD4<Float>) and compact unique material table
        var normalsF32: Array<SIMD4<Float>> = []
        normalsF32.reserveCapacity(mesh.triangleCount)
        var matIds: Array<UInt32> = []
        matIds.reserveCapacity(mesh.triangleCount)
        var tagToMatIndex: Dictionary<Int, UInt32> = [:]
        var matTable: Array<MaterialGPU> = []

        for (tri, tag) in mesh.taggedTriangles {
            let n = tri.normal
            normalsF32.append(SIMD4<Float>(Float(n.x), Float(n.y), Float(n.z), 0))
            if let existing = tagToMatIndex[tag] {
                matIds.append(existing)
            } else {
                let m = materialsByTag(tag)
                let er = m.energyReflection
                let gpuMat = MaterialGPU(
                    reflLo: SIMD4<Float>(Float(er[0]), Float(er[1]), Float(er[2]), Float(er[3])),
                    reflHi: SIMD4<Float>(Float(er[4]), Float(er[5]), Float(er[6]), Float(er[7])),
                    scatteringPad: SIMD4<Float>(Float(m.meanScattering), 0, 0, 0)
                )
                let idx = UInt32(matTable.count)
                matTable.append(gpuMat)
                tagToMatIndex[tag] = idx
                matIds.append(idx)
            }
        }

        guard let nBuf = dev.makeBuffer(bytes: normalsF32,
                                        length: normalsF32.count * MemoryLayout<SIMD4<Float>>.stride,
                                        options: .storageModeShared),
              let idBuf = dev.makeBuffer(bytes: matIds,
                                         length: matIds.count * MemoryLayout<UInt32>.stride,
                                         options: .storageModeShared),
              let mBuf = dev.makeBuffer(bytes: matTable,
                                        length: matTable.count * MemoryLayout<MaterialGPU>.stride,
                                        options: .storageModeShared),
              let sceneRes = try? rt.makeResidencySet(allocations: [accelStruct, nBuf, idBuf, mBuf],
                                                      label: "MUTE.PSP.GA.RT.Scene",
                                                      attachToQueue: true) else {
            return nil
        }

        self.triNormalsBuffer = nBuf
        self.triMatIdsBuffer = idBuf
        self.materialsBuffer = mBuf
        self.sceneResidencySet = sceneRes
    }

    deinit {
        runtime.withQueue { q in
            q.removeResidencySet(sceneResidencySet)
        }
    }

    /// Encode ray tracing into a caller-owned `MTL4CommandBuffer` (between `beginCommandBuffer` and `endCommandBuffer`).
    /// Caller controls commit timing, barriers, and synchronization alongside other GPU workloads.
    func encode(with commandBuffer: any MTL4CommandBuffer,
                source: SIMD3<Float64>,
                receivers: Array<SIMD3<Float64>>,
                medium: GA.Medium,
                options: GA.RayTraceOptions) -> GA.EncodedRayTrace? {
        guard !receivers.isEmpty, options.rayCount > 0 else { return nil }
        let dev = runtime.device

        let binCount = max(1, Int(ceil(options.maxDuration / max(options.binDuration, 1e-6))))
        let histFloats = receivers.count * binCount * 8

        let recGPU = receivers.map { p in
            ReceiverGPU(posAndRadius: SIMD4<Float>(Float(p.x), Float(p.y), Float(p.z), Float(options.receiverRadius)))
        }
        let air = medium.airAbsorption.energyNpPerMeter
        var params = RayTraceParamsGPU(
            sourceAndSpeed: SIMD4<Float>(Float(source.x), Float(source.y), Float(source.z), Float(medium.speedOfSound)),
            airNpLo: SIMD4<Float>(Float(air[0]), Float(air[1]), Float(air[2]), Float(air[3])),
            airNpHi: SIMD4<Float>(Float(air[4]), Float(air[5]), Float(air[6]), Float(air[7])),
            timingAndCutoff: SIMD4<Float>(Float(1.0 / options.binDuration),
                                          Float(options.maxDuration * medium.speedOfSound),
                                          Float(options.energyThreshold),
                                          0),
            counts: SIMD4<UInt32>(UInt32(options.rayCount),
                                  UInt32(options.maxBounces),
                                  UInt32(receivers.count),
                                  UInt32(binCount)),
            seedPad: SIMD4<UInt32>(UInt32(truncatingIfNeeded: options.seed), 0, 0, 0)
        )

        guard let recBuf = dev.makeBuffer(bytes: recGPU,
                                          length: recGPU.count * MemoryLayout<ReceiverGPU>.stride,
                                          options: .storageModeShared),
              let paramsBuf = dev.makeBuffer(bytes: &params,
                                             length: MemoryLayout<RayTraceParamsGPU>.stride,
                                             options: .storageModeShared),
              let histBuf = dev.makeBuffer(length: histFloats * MemoryLayout<Float>.stride,
                                           options: .storageModeShared) else {
            return nil
        }
        memset(histBuf.contents(), 0, histFloats * MemoryLayout<Float>.stride)

        let argDesc = MTL4ArgumentTableDescriptor()
        argDesc.maxBufferBindCount = 7
        guard let argTable = try? dev.makeArgumentTable(descriptor: argDesc),
              let passRes = try? runtime.makeResidencySet(allocations: [recBuf, paramsBuf, histBuf],
                                                          label: "MUTE.PSP.GA.RT.Pass") else {
            return nil
        }

        argTable.setResource(accelerationStructure.gpuResourceID, bufferIndex: 0)
        argTable.setAddress(triNormalsBuffer.gpuAddress, index: 1)
        argTable.setAddress(triMatIdsBuffer.gpuAddress, index: 2)
        argTable.setAddress(materialsBuffer.gpuAddress, index: 3)
        argTable.setAddress(recBuf.gpuAddress, index: 4)
        argTable.setAddress(paramsBuf.gpuAddress, index: 5)
        argTable.setAddress(histBuf.gpuAddress, index: 6)

        commandBuffer.useResidencySet(sceneResidencySet)
        commandBuffer.useResidencySet(passRes)

        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return nil }
        enc.setComputePipelineState(pipeline)
        enc.setArgumentTable(argTable)
        let tg = MTLSize(width: activeThreadgroupWidth, height: 1, depth: 1)
        let grid = MTLSize(width: options.rayCount, height: 1, depth: 1)
        enc.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: tg)
        enc.endEncoding()

        return GA.EncodedRayTrace(receiverCount: receivers.count,
                                  binCount: binCount,
                                  binDuration: options.binDuration,
                                  histogramBuffer: histBuf,
                                  receiverBuffer: recBuf,
                                  paramsBuffer: paramsBuf,
                                  argumentTable: argTable,
                                  passResidencySet: passRes)
    }

    /// Synchronous convenience executing on the engine's `MTL4CommandQueue`.
    func trace(source: SIMD3<Float64>,
               receivers: Array<SIMD3<Float64>>,
               medium: GA.Medium,
               options: GA.RayTraceOptions) -> Array<GA.Echogram>? {
        guard !receivers.isEmpty, options.rayCount > 0 else { return [] }
        var encoded: GA.EncodedRayTrace? = nil
        let ok = runtime.submitAndWait(encode: { cmdBuf in
            encoded = self.encode(with: cmdBuf,
                                  source: source,
                                  receivers: receivers,
                                  medium: medium,
                                  options: options)
            return encoded != nil
        })
        guard ok, let result = encoded else { return nil }
        return result.readEchograms()
    }
}

// MARK: - Embedded Metal 4 / MSL 3.0 Hardware Ray Tracing Source

private let gaRayTraceMetalSource: String = """
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct MaterialGPU {
    float4 reflLo;
    float4 reflHi;
    float4 scatteringPad;
};

struct ReceiverGPU {
    float4 posAndRadius;
};

struct RayTraceParamsGPU {
    float4 sourceAndSpeed;
    float4 airNpLo;
    float4 airNpHi;
    float4 timingAndCutoff;
    uint4  counts;
    uint4  seedPad;
};

static inline uint pcg_next(thread uint &state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float pcg_uniform(thread uint &state) {
    return float(pcg_next(state)) * (1.0f / 4294967296.0f);
}

static inline float3 sample_lambertian(float3 n, thread uint &rng) {
    float u1 = pcg_uniform(rng);
    float u2 = pcg_uniform(rng);
    float r = sqrt(u1);
    float phi = 6.28318530718f * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0f, 1.0f - u1));

    float3 ref = (fabs(n.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 t = normalize(cross(ref, n));
    float3 b = cross(n, t);
    return normalize(t * x + b * y + n * z);
}

kernel void ga_raytrace_3d_kernel(
    primitive_acceleration_structure accel       [[buffer(0)]],
    device const float4             *triNormals  [[buffer(1)]],
    device const uint               *triMatIds   [[buffer(2)]],
    device const MaterialGPU        *materials   [[buffer(3)]],
    device const ReceiverGPU        *receivers   [[buffer(4)]],
    constant RayTraceParamsGPU      &params      [[buffer(5)]],
    device atomic<float>            *histograms  [[buffer(6)]],
    uint                             tid         [[thread_position_in_grid]])
{
    uint rayCount      = params.counts.x;
    uint maxBounces    = params.counts.y;
    uint receiverCount = params.counts.z;
    uint binCount      = params.counts.w;
    if (tid >= rayCount) return;

    float3 sourcePos      = params.sourceAndSpeed.xyz;
    float  speedOfSound   = params.sourceAndSpeed.w;
    float  invBinDuration = params.timingAndCutoff.x;
    float  maxDistance    = params.timingAndCutoff.y;
    float  energyThresh   = params.timingAndCutoff.z;
    uint   seed           = params.seedPad.x;

    float nRaysF = float(rayCount);
    uint rng = (tid + 1u) * 1973u ^ (seed * 9277u + 26699u);
    float z = 1.0f - 2.0f * (float(tid) + 0.5f) / nRaysF;
    float rXY = sqrt(max(0.0f, 1.0f - z * z));
    float goldenAngle = 2.39996322972865332f;
    float phi = goldenAngle * float(tid) + float(seed & 1023u) * 0.006135923f;

    float3 origin = sourcePos;
    float3 dir = normalize(float3(rXY * cos(phi), rXY * sin(phi), z));

    float initEnergy = 1.0f / nRaysF;
    float4 energyLo = float4(initEnergy);
    float4 energyHi = float4(initEnergy);
    float totalDist = 0.0f;

    intersector<triangle_data> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    for (uint bounce = 0u; bounce <= maxBounces; ++bounce) {
        float remDist = maxDistance - totalDist;
        if (remDist <= 1e-4f) break;

        ray r;
        r.origin = origin;
        r.direction = dir;
        r.min_distance = 1e-4f;
        r.max_distance = remDist;

        auto res = inter.intersect(r, accel);
        bool hitWall = (res.type == intersection_type::triangle);
        float segLen = hitWall ? res.distance : remDist;

        for (uint recIdx = 0u; recIdx < receiverCount; ++recIdx) {
            float4 rec = receivers[recIdx].posAndRadius;
            float3 oc = rec.xyz - origin;
            float proj = dot(oc, dir);
            if (proj > 1e-4f && proj < segLen) {
                float d2 = dot(oc, oc) - proj * proj;
                float r2 = rec.w * rec.w;
                if (d2 < r2) {
                    float distAtRec = totalDist + proj;
                    float timeSec = distAtRec / speedOfSound;
                    uint bin = uint(timeSec * invBinDuration);
                    if (bin < binCount) {
                        float invArea = 1.0f / (3.14159265359f * r2);
                        float4 attLo = exp(-params.airNpLo * proj);
                        float4 attHi = exp(-params.airNpHi * proj);
                        float4 depLo = energyLo * attLo * invArea;
                        float4 depHi = energyHi * attHi * invArea;

                        uint base = (recIdx * binCount + bin) * 8u;
                        atomic_fetch_add_explicit(&histograms[base + 0u], depLo.x, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 1u], depLo.y, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 2u], depLo.z, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 3u], depLo.w, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 4u], depHi.x, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 5u], depHi.y, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 6u], depHi.z, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 7u], depHi.w, memory_order_relaxed);
                    }
                }
            }
        }

        if (!hitWall) break;

        totalDist += segLen;
        energyLo *= exp(-params.airNpLo * segLen);
        energyHi *= exp(-params.airNpHi * segLen);

        uint triId = res.primitive_id;
        MaterialGPU mat = materials[triMatIds[triId]];
        energyLo *= mat.reflLo;
        energyHi *= mat.reflHi;

        float maxE = max(max(max(energyLo.x, energyLo.y), max(energyLo.z, energyLo.w)),
                         max(max(energyHi.x, energyHi.y), max(energyHi.z, energyHi.w)));
        if (maxE < energyThresh * initEnergy) break;

        float3 n = triNormals[triId].xyz;
        if (dot(n, dir) > 0.0f) n = -n;
        float3 hitPos = origin + dir * segLen;

        float uScatter = pcg_uniform(rng);
        float3 nextDir = (uScatter < mat.scatteringPad.x)
            ? sample_lambertian(n, rng)
            : normalize(dir - 2.0f * dot(dir, n) * n);

        origin = hitPos + n * 1e-4f;
        dir = nextDir;
    }
}
"""

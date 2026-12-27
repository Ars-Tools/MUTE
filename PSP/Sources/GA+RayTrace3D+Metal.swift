//
//  GA+RayTrace3D+Metal.swift
//  MUTE — Metal 4 Hardware-Accelerated 3D Acoustic Ray Tracing Engine
//         Uses `MTL4Compiler`, `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`,
//         `MTL4ArgumentTable`, `MTLResidencySet`, `MTL4PrimitiveAccelerationStructureDescriptor`,
//         and NEON `AltVec` (`Float32.Copy`/`Float64.Copy`).
//
import Accelerate
import AltVec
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

            let lib = try runtime.loadShaderLibrary(
                resourceName: "GARayTrace3D",
                requiredFunction: "ga_raytrace_3d_kernel",
                options: compileOpts,
                using: comp
            )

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

/// Strictly 16-byte-aligned GPU structs using only SIMD4/UInt4 fields (100% identical layout in Swift & `GARayTrace3D.metal`).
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
            assert(MemoryLayout<SIMD8<Float64>>.stride == 8 * MemoryLayout<Float64>.stride)
            let floatsPerRec = binCount * 8
            let rawPtr = histogramBuffer.contents().assumingMemoryBound(to: Float32.self)
            var echograms: Array<GA.Echogram> = []
            echograms.reserveCapacity(receiverCount)
            for rIdx in 0..<receiverCount {
                let recBase = rIdx * floatsPerRec
                let bins: Array<SIMD8<Float64>> = (floatsPerRec > 0)
                    ? Array<SIMD8<Float64>>(unsafeUninitializedCapacity: binCount) { buf, initialized in
                        buf.baseAddress!.withMemoryRebound(to: Float64.self, capacity: floatsPerRec) { binsF64Ptr in
                            Float64.Copy(x: rawPtr.advanced(by: recBase), inc: 1, y: binsF64Ptr, inc: 1, length: floatsPerRec)
                        }
                        initialized = binCount
                    }
                    : []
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
        assert(MemoryLayout<SIMD3<Float64>>.stride == 4 * MemoryLayout<Float64>.stride)
        assert(MemoryLayout<SIMD3<Float32>>.stride == 4 * MemoryLayout<Float32>.stride)
        let vCount = mesh.vertices.count
        guard !mesh.indices.isEmpty,
              vCount > 0,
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

        // 1) Convert vertices (`SIMD3<Float64>` -> `SIMD3<Float32>`, 4-lane stride) directly into shared `MTLBuffer` via NEON
        var flatIndices: Array<UInt32> = []
        flatIndices.reserveCapacity(mesh.indices.count * 3)
        for f in mesh.indices {
            flatIndices.append(f.x)
            flatIndices.append(f.y)
            flatIndices.append(f.z)
        }

        guard let vBuf = dev.makeBuffer(length: vCount * MemoryLayout<SIMD3<Float32>>.stride,
                                        options: .storageModeShared),
              let iBuf = dev.makeBuffer(bytes: flatIndices,
                                        length: flatIndices.count * MemoryLayout<UInt32>.stride,
                                        options: .storageModeShared) else {
            return nil
        }
        let vDstF32 = vBuf.contents().assumingMemoryBound(to: Float32.self)
        mesh.vertices.withUnsafeBufferPointer { vSrc in
            vSrc.baseAddress!.withMemoryRebound(to: Float64.self, capacity: 4 * vCount) { vSrcF64 in
                Float32.Copy(x: vSrcF64, inc: 1, y: vDstF32, inc: 1, length: 4 * vCount)
            }
        }
        self.vertexBuffer = vBuf
        self.indexBuffer = iBuf

        // 2) Build hardware triangle BVH on the injected MTL4CommandQueue via MTL4ComputeCommandEncoder
        let geomDesc = MTL4AccelerationStructureTriangleGeometryDescriptor()
        geomDesc.vertexBuffer = MTL4BufferRange(bufferAddress: vBuf.gpuAddress, length: UInt64(vBuf.length))
        geomDesc.vertexStride = MemoryLayout<SIMD3<Float32>>.stride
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
        let recCount = receivers.count
        guard recCount > 0, options.rayCount > 0 else { return nil }
        let dev = runtime.device

        let binCount = max(1, Int(ceil(options.maxDuration / max(options.binDuration, 1e-6))))
        let histFloats = recCount * binCount * 8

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
                                  UInt32(recCount),
                                  UInt32(binCount)),
            seedPad: SIMD4<UInt32>(UInt32(truncatingIfNeeded: options.seed), 0, 0, 0)
        )

        guard let recBuf = dev.makeBuffer(length: recCount * MemoryLayout<ReceiverGPU>.stride,
                                          options: .storageModeShared),
              let paramsBuf = dev.makeBuffer(bytes: &params,
                                             length: MemoryLayout<RayTraceParamsGPU>.stride,
                                             options: .storageModeShared),
              let histBuf = dev.makeBuffer(length: histFloats * MemoryLayout<Float>.stride,
                                           options: .storageModeShared) else {
            return nil
        }

        let recDstF32 = recBuf.contents().assumingMemoryBound(to: Float32.self)
        receivers.withUnsafeBufferPointer { rSrc in
            rSrc.baseAddress!.withMemoryRebound(to: Float64.self, capacity: 4 * recCount) { rF64 in
                Float32.Copy(x: rF64, inc: 1, y: recDstF32, inc: 1, length: 4 * recCount)
            }
        }
        var radF32 = Float32(options.receiverRadius)
        vDSP_vfill(&radF32, recDstF32.advanced(by: 3), 4, vDSP_Length(recCount))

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

        return GA.EncodedRayTrace(receiverCount: recCount,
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
        guard !receivers.isEmpty, options.rayCount > 0 else { return nil }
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

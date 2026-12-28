//
//  BEM+Direct3D+Metal.swift
//  MUTE — Metal 4 Device-Adaptive fp32 & Hybrid Operator Engine for 3D Direct & Indirect Helmholtz BEM
//         Uses `MTL4Compiler`, `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4CommandAllocator`,
//         `MTL4ArgumentTable`, `MTLResidencySet`, `MTLSharedEvent`, and NEON `AltVec` (`Float32.Copy`/`Float64.Copy`).
//
import Accelerate
import Acoustica
import AltVec
import Darwin
import Foundation
import Metal
import Numerics
import Synchronization
import simd

// MARK: - Device-Cached Metal 4 Pipeline Registry (Precompiled `Bundle.module` `default.metallib`)

internal final class Metal4BEM3DPipelineCache: Sendable {
    struct Pipelines: Sendable {
        let direct3Pt: any MTLComputePipelineState
        let indirect3Pt: any MTLComputePipelineState
        let directBatch: any MTLComputePipelineState
        let indirectBatch: any MTLComputePipelineState
        let tileSizeDirect: Int
        let tileSizeIndirect: Int
        let tileSizeDirectBatch: Int
        let tileSizeIndirectBatch: Int
    }

    static let shared = Metal4BEM3DPipelineCache()
    private let byDeviceID = Mutex<Dictionary<UInt64, Pipelines>>([:])

    func pipelines(on runtime: Metal4Runtime, with compiler: (any MTL4Compiler)?) throws -> Pipelines {
        let key = runtime.device.registryID
        if let existing = byDeviceID.withLock({ $0[key] }) {
            return existing
        }

        let built: Pipelines = try runtime.withTransientCompiler(using: compiler, label: "MUTE.PSP.BEM.3D.Compiler") { comp in
            let library = try runtime.loadShaderLibrary()

            func makePipeline(name: String, label: String) throws -> any MTLComputePipelineState {
                let fnDesc = MTL4LibraryFunctionDescriptor()
                fnDesc.library = library
                fnDesc.name = name
                let pipeDesc = MTL4ComputePipelineDescriptor()
                pipeDesc.computeFunctionDescriptor = fnDesc
                pipeDesc.label = label
                return try comp.makeComputePipelineState(descriptor: pipeDesc)
            }

            let pDirect = try makePipeline(name: "direct_bem_3d_matvec_3pt", label: "MUTE.PSP.BEM.Direct3D")
            let pIndirect = try makePipeline(name: "indirect_bem_3d_matvec_3pt", label: "MUTE.PSP.BEM.Indirect3D")
            let pDirectBatch = try makePipeline(name: "direct_bem_3d_matvec_batch", label: "MUTE.PSP.BEM.Direct3D.Batch")
            let pIndirectBatch = try makePipeline(name: "indirect_bem_3d_matvec_batch", label: "MUTE.PSP.BEM.Indirect3D.Batch")

            let device = runtime.device
            let elemBytes = MemoryLayout<BEMTile3PtGPU>.stride
            return Pipelines(
                direct3Pt: pDirect,
                indirect3Pt: pIndirect,
                directBatch: pDirectBatch,
                indirectBatch: pIndirectBatch,
                tileSizeDirect: Self.optimalTileSize(for: pDirect, device: device, bytesPerElement: elemBytes),
                tileSizeIndirect: Self.optimalTileSize(for: pIndirect, device: device, bytesPerElement: elemBytes),
                tileSizeDirectBatch: Self.optimalTileSize(for: pDirectBatch, device: device, bytesPerElement: elemBytes),
                tileSizeIndirectBatch: Self.optimalTileSize(for: pIndirectBatch, device: device, bytesPerElement: elemBytes)
            )
        }
        return byDeviceID.withLock { table in
            if let raced = table[key] { return raced }
            table[key] = built
            return built
        }
    }

    private static func optimalTileSize(for pipeline: any MTLComputePipelineState,
                                        device: any MTLDevice,
                                        bytesPerElement: Int) -> Int {
        let simdWidth = max(1, pipeline.threadExecutionWidth)
        let maxThreads = max(simdWidth, pipeline.maxTotalThreadsPerThreadgroup)
        let maxTGMem = device.maxThreadgroupMemoryLength
        let memBudget = max(bytesPerElement * simdWidth, maxTGMem / 2)
        let maxByMem = max(simdWidth, memBudget / bytesPerElement)
        let raw = min(maxThreads, maxByMem)
        return max(simdWidth, (raw / simdWidth) * simdWidth)
    }
}

// MARK: - GPU Struct Layouts (Exact Match with `BEM3D.metal`)

internal struct BEMParamsGPU {
    var k_re: Float32
    var k_im: Float32
    var k_over_2pi_hi: Float32
    var k_over_2pi_lo: Float32
    var paramA: SIMD2<Float32>
    var paramB: SIMD2<Float32>
    var count: UInt32
    var nrhs: UInt32
    var ldX: UInt32
    var ldY: UInt32
    var tileSize: UInt32
    var includeDiag: UInt32
    var flags: UInt32
    var _pad: UInt32 = 0
}

internal struct BEMBatchHeaderGPU {
    var count: UInt32
    var maxNrhs: UInt32
    var batchCount: UInt32
    var tileSize: UInt32
    var includeDiag: UInt32
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
    var _pad2: UInt32 = 0
}

internal struct BEMBatchItemGPU {
    var k_re: Float32
    var k_im: Float32
    var k_over_2pi_hi: Float32
    var k_over_2pi_lo: Float32
    var paramA: SIMD2<Float32>
    var paramB: SIMD2<Float32>
    var flags: UInt32
    var activeCols: UInt32
    var xOffset: UInt32
    var yOffset: UInt32
}

internal struct BEMElement3PtGPU {
    var v0_area: SIMD4<Float32>
    var v1_rsq: SIMD4<Float32>
    var v2_kind: SIMD4<Float32>
    var normal_are: SIMD4<Float32>
    var diam_aim: SIMD4<Float32>
}

internal struct BEMTile3PtGPU {
    var v0_area: SIMD4<Float32>
    var v1_rsq: SIMD4<Float32>
    var v2_kind: SIMD4<Float32>
    var normal_are: SIMD4<Float32>
    var diam_aim: SIMD4<Float32>
    var xval: SIMD2<Float32>
    var _pad: SIMD2<Float32>
}

// MARK: - Unified Metal 4 3D BEM Engine

final class MetalBEM3DEngine: @unchecked Sendable {
    enum Mode {
        case direct(beta: Complex128)
        case indirect(cV: Complex128, cK: Complex128)
    }

    struct BatchSpec {
        var wavenumber: Complex128
        var paramA: Complex128
        var paramB: Complex128
        var flags: UInt32
    }

    let runtime: Metal4Runtime
    internal let pipelines: Metal4BEM3DPipelineCache.Pipelines
    internal var mode: Mode
    let count: Int
    internal var k: Complex128
    internal let elemBuffer: any MTLBuffer
    internal let diagBuffer: any MTLBuffer
    let sceneResidencySet: any MTLResidencySet

    internal let lock = Mutex<Void>(())
    internal let allocator: any MTL4CommandAllocator
    internal let commandBuffer: any MTL4CommandBuffer
    internal let sharedEvent: any MTLSharedEvent
    internal let argTable: any MTL4ArgumentTable
    internal let paramsBuffer: any MTLBuffer
    internal var eventValue: UInt64 = 0
    internal var xBuffer: (any MTLBuffer)?
    internal var yBuffer: (any MTLBuffer)?
    internal var scratchResidencySet: (any MTLResidencySet)?
    internal var yConvertScratch: UnsafeMutablePointer<Float64>?
    internal var scratchCapacity: Int = 0

    internal var batchDiagBuffer: (any MTLBuffer)?
    internal var batchHeaderBuffer: (any MTLBuffer)?
    internal var batchItemsBuffer: (any MTLBuffer)?
    internal var batchResidencySet: (any MTLResidencySet)?
    internal var batchCapacity: Int = 0
    internal var asyncBatchSlots: Array<BatchPipelineSlot?> = [nil, nil]

    let activeTileSize: Int

    init?(mode: Mode,
          elements: Array<PSPDirectBEMElement3D>,
          diagonal: Array<Complex128>,
          params: PSPDirectBEMParams,
          standaloneAllPairs: Bool,
          on queue: (any MTL4CommandQueue)? = nil,
          serializer: Metal4QueueSerializer? = nil,
          with compiler: (any MTL4Compiler)? = nil) {
        assert(MemoryLayout<Complex128>.stride == 2 * MemoryLayout<Float64>.stride)
        assert(MemoryLayout<SIMD2<Float32>>.stride == 2 * MemoryLayout<Float32>.stride)
        guard !elements.isEmpty,
              diagonal.count >= elements.count,
              let rt = Metal4Runtime.resolve(on: queue, serializer: serializer, device: compiler?.device),
              let pipelines = try? Metal4BEM3DPipelineCache.shared.pipelines(on: rt, with: compiler) else {
            return nil
        }

        let device = rt.device
        let elemCount = elements.count
        self.runtime = rt
        self.pipelines = pipelines
        self.mode = mode
        self.count = elemCount
        self.k = Complex128(real: params.wavenumber.re, imag: params.wavenumber.im)
        switch mode {
        case .direct:   self.activeTileSize = pipelines.tileSizeDirect
        case .indirect: self.activeTileSize = pipelines.tileSizeIndirect
        }

        let center = params.mesh_center
        var host = Array<BEMElement3PtGPU>()
        host.reserveCapacity(elemCount)
        for el in elements {
            let v0 = el.v0 - center
            let v1 = el.v1 - center
            let v2 = el.v2 - center
            let rsq: Float32 = standaloneAllPairs ? -1.0 : el.r_hybrid_sq_f32
            let d2 = Float32(el.diameter * el.diameter)
            host.append(BEMElement3PtGPU(
                v0_area: SIMD4(Float32(v0.x), Float32(v0.y), Float32(v0.z), Float32(el.area)),
                v1_rsq: SIMD4(Float32(v1.x), Float32(v1.y), Float32(v1.z), rsq),
                v2_kind: SIMD4(Float32(v2.x), Float32(v2.y), Float32(v2.z), Float32(el.bc_kind)),
                normal_are: SIMD4(Float32(el.normal.x), Float32(el.normal.y), Float32(el.normal.z), Float32(el.bc_alpha.re)),
                diam_aim: SIMD4(d2, Float32(el.bc_alpha.im), 0, 0)
            ))
        }
        guard let buf = host.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
        }) else { return nil }
        self.elemBuffer = buf

        let diagByteLen = elemCount * MemoryLayout<SIMD2<Float32>>.stride
        guard let dBuf = device.makeBuffer(length: diagByteLen, options: .storageModeShared) else { return nil }
        let dDstF32 = dBuf.contents().assumingMemoryBound(to: Float32.self)
        diagonal.withUnsafeBufferPointer { diagBuf in
            diagBuf.baseAddress!.withMemoryRebound(to: Float64.self, capacity: 2 * elemCount) { diagF64 in
                Float32.Copy(x: diagF64, inc: 1, y: dDstF32, inc: 1, length: 2 * elemCount)
            }
        }
        self.diagBuffer = dBuf

        let argDesc = MTL4ArgumentTableDescriptor()
        argDesc.maxBufferBindCount = 6
        guard let alloc = device.makeCommandAllocator(),
              let cmd = device.makeCommandBuffer(),
              let evt = device.makeSharedEvent(),
              let table = try? device.makeArgumentTable(descriptor: argDesc),
              let pBuf = device.makeBuffer(length: MemoryLayout<BEMParamsGPU>.stride, options: .storageModeShared),
              let sceneRes = try? rt.makeResidencySet(allocations: [buf, dBuf, pBuf],
                                                      label: "MUTE.PSP.BEM.3D.Scene",
                                                      attachToQueue: false) else {
            return nil
        }

        self.allocator = alloc
        self.commandBuffer = cmd
        self.sharedEvent = evt
        self.argTable = table
        self.paramsBuffer = pBuf
        self.sceneResidencySet = sceneRes
    }

    deinit {
        if let yConvertScratch {
            Darwin.free(yConvertScratch)
        }
        for slot in asyncBatchSlots {
            if let scratch = slot?.yConvertScratch {
                Darwin.free(scratch)
            }
        }
    }

    func rebind(mode newMode: Mode,
                elements: Array<PSPDirectBEMElement3D>,
                diagonal: Array<Complex128>,
                wavenumber: Complex128,
                standaloneAllPairs: Bool) {
        precondition(elements.count == count && diagonal.count == count)
        lock.withLock { _ in
            self.mode = newMode
            self.k = wavenumber
            let elemPtr = elemBuffer.contents().assumingMemoryBound(to: BEMElement3PtGPU.self)
            for i in 0..<count {
                elemPtr[i].v1_rsq.w = standaloneAllPairs ? -1.0 : elements[i].r_hybrid_sq_f32
            }
            let dDstF32 = diagBuffer.contents().assumingMemoryBound(to: Float32.self)
            diagonal.withUnsafeBufferPointer { diagBuf in
                diagBuf.baseAddress!.withMemoryRebound(to: Float64.self, capacity: 2 * count) { diagF64 in
                    Float32.Copy(x: diagF64, inc: 1, y: dDstF32, inc: 1, length: 2 * count)
                }
            }
        }
    }

    internal func ensureScratchBuffers(
        elements needed: Int
    ) -> (any MTLBuffer, any MTLBuffer, any MTLResidencySet, UnsafeMutablePointer<Float64>)? {
        if needed > scratchCapacity || xBuffer == nil || yBuffer == nil || scratchResidencySet == nil || yConvertScratch == nil {
            let cap = max(1, needed)
            let byteLen = cap * MemoryLayout<SIMD2<Float32>>.stride
            let scratchBytes = (2 * cap * MemoryLayout<Float64>.stride + 63) & ~63
            var rawScratch: UnsafeMutableRawPointer? = nil
            guard Darwin.posix_memalign(&rawScratch, 64, scratchBytes) == 0,
                  let validScratch = rawScratch else {
                return nil
            }
            guard let xb = runtime.device.makeBuffer(length: byteLen, options: .storageModeShared),
                  let yb = runtime.device.makeBuffer(length: byteLen, options: .storageModeShared),
                  let res = try? runtime.makeResidencySet(allocations: [xb, yb], label: "MUTE.PSP.BEM.3D.Scratch") else {
                Darwin.free(validScratch)
                return nil
            }
            if let old = yConvertScratch {
                Darwin.free(old)
            }
            xBuffer = xb
            yBuffer = yb
            scratchResidencySet = res
            yConvertScratch = validScratch.assumingMemoryBound(to: Float64.self)
            scratchCapacity = cap
        }
        return (xBuffer!, yBuffer!, scratchResidencySet!, yConvertScratch!)
    }

    internal func makeDispatchInfo(includeDiag: Bool, columns: Int) -> (pipeline: any MTLComputePipelineState, params: BEMParamsGPU) {
        let kOver2Pi = k.real / (2.0 * .pi)
        let kOver2PiHi = Float32(kOver2Pi)
        let kOver2PiLo = Float32(kOver2Pi - Float64(kOver2PiHi))

        let pipeline: any MTLComputePipelineState
        let paramA: SIMD2<Float32>
        let paramB: SIMD2<Float32>
        let flags: UInt32
        switch mode {
        case .direct(let beta):
            pipeline = pipelines.direct3Pt
            paramA = SIMD2(Float32(beta.real), Float32(beta.imag))
            paramB = .zero
            flags = (beta.real == 0 && beta.imag == 0) ? 0 : 1
        case .indirect(let cV, let cK):
            pipeline = pipelines.indirect3Pt
            paramA = SIMD2(Float32(cV.real), Float32(cV.imag))
            paramB = SIMD2(Float32(cK.real), Float32(cK.imag))
            let bitV: UInt32 = (cV.real == 0 && cV.imag == 0) ? 0 : 1
            let bitK: UInt32 = (cK.real == 0 && cK.imag == 0) ? 0 : 2
            flags = bitV | bitK
        }

        let gpuParams = BEMParamsGPU(
            k_re: Float32(k.real),
            k_im: Float32(k.imag),
            k_over_2pi_hi: kOver2PiHi,
            k_over_2pi_lo: kOver2PiLo,
            paramA: paramA,
            paramB: paramB,
            count: UInt32(count),
            nrhs: UInt32(columns),
            ldX: UInt32(count),
            ldY: UInt32(count),
            tileSize: UInt32(activeTileSize),
            includeDiag: includeDiag ? 1 : 0,
            flags: flags
        )
        return (pipeline, gpuParams)
    }

    func matvec(includeDiag: Bool,
                accumulate: Bool,
                columns: Int,
                x: UnsafePointer<Complex128>, ldX: Int,
                y: UnsafeMutablePointer<Complex128>, ldY: Int,
                concurrentCPUWork: (() -> Void)? = nil) -> Bool {
        lock.withLock { _ in
            let total = count * columns
            guard total > 0,
                  let (xBuf, yBuf, scratchRes, scratchF64) = ensureScratchBuffers(elements: total) else {
                return columns == 0
            }

            let xDstF32 = xBuf.contents().assumingMemoryBound(to: Float32.self)
            if columns == 1 || ldX == count {
                x.withMemoryRebound(to: Float64.self, capacity: 2 * total) { xF64 in
                    Float32.Copy(x: xF64, inc: 1, y: xDstF32, inc: 1, length: 2 * total)
                }
            } else {
                for c in 0..<columns {
                    x.advanced(by: c * ldX).withMemoryRebound(to: Float64.self, capacity: 2 * count) { srcColF64 in
                        Float32.Copy(x: srcColF64, inc: 1, y: xDstF32.advanced(by: c * 2 * count), inc: 1, length: 2 * count)
                    }
                }
            }

            let (pipeline, gpuParams) = makeDispatchInfo(includeDiag: includeDiag, columns: columns)
            paramsBuffer.contents().storeBytes(of: gpuParams, as: BEMParamsGPU.self)

            argTable.setAddress(elemBuffer.gpuAddress, index: 0)
            argTable.setAddress(diagBuffer.gpuAddress, index: 1)
            argTable.setAddress(xBuf.gpuAddress, index: 2)
            argTable.setAddress(yBuf.gpuAddress, index: 3)
            argTable.setAddress(paramsBuffer.gpuAddress, index: 4)

            allocator.reset()
            commandBuffer.beginCommandBuffer(allocator: allocator)
            commandBuffer.useResidencySet(sceneResidencySet)
            commandBuffer.useResidencySet(scratchRes)

            guard let enc = commandBuffer.makeComputeCommandEncoder() else {
                commandBuffer.endCommandBuffer()
                return false
            }
            enc.setComputePipelineState(pipeline)
            enc.setArgumentTable(argTable)
            enc.setThreadgroupMemoryLength(activeTileSize * MemoryLayout<BEMTile3PtGPU>.stride, index: 0)

            let groupsX = (count + activeTileSize - 1) / activeTileSize
            enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: groupsX, height: columns, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: activeTileSize, height: 1, depth: 1))
            enc.endEncoding()
            commandBuffer.endCommandBuffer()

            eventValue &+= 1
            let targetVal = eventValue
            runtime.withQueue { q in
                q.commit([commandBuffer])
                q.signalEvent(sharedEvent, value: targetVal)
            }

            concurrentCPUWork?()

            guard sharedEvent.wait(untilSignaledValue: targetVal, timeoutMS: 30_000) else {
                return false
            }

            let ySrcF32 = yBuf.contents().assumingMemoryBound(to: Float32.self)
            let shouldAdd = accumulate || (concurrentCPUWork != nil)
            if !shouldAdd {
                if columns == 1 || ldY == count {
                    y.withMemoryRebound(to: Float64.self, capacity: 2 * total) { yF64 in
                        Float64.Copy(x: ySrcF32, inc: 1, y: yF64, inc: 1, length: 2 * total)
                    }
                } else {
                    for c in 0..<columns {
                        y.advanced(by: c * ldY).withMemoryRebound(to: Float64.self, capacity: 2 * count) { dstColF64 in
                            Float64.Copy(x: ySrcF32.advanced(by: c * 2 * count), inc: 1, y: dstColF64, inc: 1, length: 2 * count)
                        }
                    }
                }
            } else {
                Float64.Copy(x: ySrcF32, inc: 1, y: scratchF64, inc: 1, length: 2 * total)
                if columns == 1 || ldY == count {
                    y.withMemoryRebound(to: Float64.self, capacity: 2 * total) { yF64 in
                        vDSP_vaddD(yF64, 1, scratchF64, 1, yF64, 1, vDSP_Length(2 * total))
                    }
                } else {
                    for c in 0..<columns {
                        let srcOff = scratchF64.advanced(by: c * 2 * count)
                        y.advanced(by: c * ldY).withMemoryRebound(to: Float64.self, capacity: 2 * count) { dstColF64 in
                            vDSP_vaddD(dstColF64, 1, srcOff, 1, dstColF64, 1, vDSP_Length(2 * count))
                        }
                    }
                }
            }
            return true
        }
    }
}

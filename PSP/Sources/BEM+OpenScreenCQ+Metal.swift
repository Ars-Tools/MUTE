//
//  BEM+OpenScreenCQ+Metal.swift
//  MUTE — Metal 4 2-Slot Asynchronously Pipelined Hybrid 3D Patch CQ-BEM Solver
//         - `N <= 256` (Assembled Mode): 1-pass GPU `bem_open_screen_cq_batch_assemble` (`N*N` threads per system)
//           overlapped with multi-core CPU `fp64` Hadamard+Duffy+Sinh diagonals, `JohnstonSinh` CSR near-field,
//           and L1-resident BLAS Right-Jacobi-Preconditioned GMRES(m) across double-buffered wavenumber chunks.
//         - `N > 256` (Matrix-Free Mode): Tiled GPU `bem_open_screen_cq_batch_matvec` + CPU CSR hybrid GMRES.
//
import Accelerate
import Acoustica
import AltVec
import Dispatch
import Foundation
import Metal
import Numerics
import Synchronization
import simd

private struct OpenScreenCQHeaderGPU {
    var panelCount: UInt32
    var sourceCount: UInt32
    var batchBinCount: UInt32
    var tileSize: UInt32
    var maskWords: UInt32
    var k_im_neg: Float32
    var neg_ln_tol: Float32
    var eps_tol: Float32
}

private struct OpenScreenCQBinGPU {
    var k_re: Float32
    var k_im_neg: Float32
    var k_over_2pi_hi: Float32
    var k_over_2pi_lo: Float32
    var active: UInt32
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
    var _pad2: UInt32 = 0
}

private final class Metal4OpenScreenCQPipelineCache: Sendable {
    static let shared = Metal4OpenScreenCQPipelineCache()

    struct Entry: Sendable {
        let assemblePipeline: any MTLComputePipelineState
        let assembleGroupWidth: Int
        let matvecPipeline: any MTLComputePipelineState
        let tileSize: Int
    }

    private let cache = Mutex<Dictionary<UInt64, Entry>>([:])

    func entry(on runtime: Metal4Runtime, with compiler: (any MTL4Compiler)?) -> Entry? {
        let key = runtime.device.registryID
        if let existing = cache.withLock({ $0[key] }) {
            return existing
        }

        guard let built = try? runtime.withTransientCompiler(
            using: compiler,
            label: "MUTE.PSP.BEM.OpenScreenCQ.Compiler",
            { comp -> Entry in
                let lib = try runtime.loadShaderLibrary()

                let asmFn = MTL4LibraryFunctionDescriptor()
                asmFn.library = lib
                asmFn.name = "bem_open_screen_cq_batch_assemble"
                let asmDesc = MTL4ComputePipelineDescriptor()
                asmDesc.computeFunctionDescriptor = asmFn
                asmDesc.label = "MUTE.PSP.BEM.OpenScreenCQ.BatchAssemble"
                let asmPipe = try comp.makeComputePipelineState(descriptor: asmDesc)
                let asmSimdW = max(1, asmPipe.threadExecutionWidth)
                let asmMaxT  = min(128, max(asmSimdW, asmPipe.maxTotalThreadsPerThreadgroup))
                let asmGroup = max(asmSimdW, (asmMaxT / asmSimdW) * asmSimdW)

                let mvFn = MTL4LibraryFunctionDescriptor()
                mvFn.library = lib
                mvFn.name = "bem_open_screen_cq_batch_matvec"
                let mvDesc = MTL4ComputePipelineDescriptor()
                mvDesc.computeFunctionDescriptor = mvFn
                mvDesc.label = "MUTE.PSP.BEM.OpenScreenCQ.BatchMatvec"
                let mvPipe = try comp.makeComputePipelineState(descriptor: mvDesc)

                let tileElemBytes = 112
                let mvSimdW = max(1, mvPipe.threadExecutionWidth)
                let mvMaxT  = min(128, max(mvSimdW, mvPipe.maxTotalThreadsPerThreadgroup))
                let maxByMem = max(mvSimdW, (runtime.device.maxThreadgroupMemoryLength / 2) / tileElemBytes)
                let raw = min(mvMaxT, maxByMem)
                let tileSize = max(mvSimdW, (raw / mvSimdW) * mvSimdW)

                return Entry(
                    assemblePipeline: asmPipe,
                    assembleGroupWidth: asmGroup,
                    matvecPipeline: mvPipe,
                    tileSize: tileSize
                )
            }
        ) else {
            return nil
        }

        return cache.withLock { table in
            if let raced = table[key] { return raced }
            table[key] = built
            return built
        }
    }
}

internal final class MetalOpenScreenCQEngine: @unchecked Sendable {
    static let maxAssembledPanelCount: Int = 256

    private struct PipelineSlot {
        let allocator: any MTL4CommandAllocator
        let commandBuffer: any MTL4CommandBuffer
        let argumentTable: any MTL4ArgumentTable
        let matrixBuffer: (any MTLBuffer)?
        let xBuffer: (any MTLBuffer)?
        let yBuffer: (any MTLBuffer)?
        let headerBuffer: any MTLBuffer
        let binsBuffer: any MTLBuffer
        let batchWorkspace: OpaquePointer
    }

    private let runtime: Metal4Runtime
    private let assemblePipeline: any MTLComputePipelineState
    private let assembleGroupWidth: Int
    private let matvecPipeline: any MTLComputePipelineState
    private let tileSize: Int
    private let useAssembledGPU: Bool
    private let panelCount: Int
    private let sourceCount: Int
    private let maskWords: Int
    private var farPairCount: Int
    private var kImagNegF32: Float32
    private var negLnTolF32: Float32
    private var epsTolF32: Float32

    private let patchBuffer: any MTLBuffer
    private let sourceIncBuffer: any MTLBuffer
    private let nearMaskBuffer: any MTLBuffer
    private let pairMetaBuffer: (any MTLBuffer)?
    private let glTableBuffer: any MTLBuffer
    private let sharedEvent: any MTLSharedEvent
    private var eventValue: UInt64 = 0
    private let slots: Array<PipelineSlot>
    private let residencySet: any MTLResidencySet
    let maxBatchBins: Int
    let slotCount: Int

    private static let sharedPool = Mutex<Array<MetalOpenScreenCQEngine>>([])

    init?(plan: OpaquePointer,
          maxBatchBins: Int = 128,
          minSubBatchBins: Int = 64,
          slotCount: Int = 2,
          on queue: (any MTL4CommandQueue)?,
          serializer: Metal4QueueSerializer?,
          with compiler: (any MTL4Compiler)?) {
        let nPan = Int(psp_open_screen_cq_plan_panel_count(plan))
        let nSrc = Int(psp_open_screen_cq_plan_source_count(plan))
        let nAct = Int(psp_open_screen_cq_plan_active_bin_count(plan))
        let mWords = max(1, Int(psp_open_screen_cq_plan_mask_words_per_row(plan)))
        guard nPan > 0, nSrc > 0, nAct > 0,
              let rt = Metal4Runtime.resolve(on: queue, serializer: serializer),
              let entry = Metal4OpenScreenCQPipelineCache.shared.entry(on: rt, with: compiler) else {
            return nil
        }

        let assembled = (nPan <= Self.maxAssembledPanelCount)
        let maxBinsByMem: Int
        if assembled {
            let bytesPerBin = max(1, nSrc * nPan * nPan * MemoryLayout<SIMD2<Float32>>.stride)
            maxBinsByMem = max(1, (32 * 1024 * 1024) / bytesPerBin)
        } else {
            maxBinsByMem = maxBatchBins
        }
        let effectiveMaxBins = max(1, min(maxBatchBins, maxBinsByMem))

        let requestedSlots = max(1, min(slotCount, 2))
        let minSub = max(1, min(minSubBatchBins, effectiveMaxBins))
        let batchCap: Int
        if requestedSlots >= 2 && nAct > minSub {
            batchCap = max(1, min(effectiveMaxBins, max(minSub, (nAct + 1) / 2)))
        } else {
            batchCap = max(1, min(effectiveMaxBins, nAct))
        }
        let numChunks = (nAct + batchCap - 1) / batchCap
        let actualSlots = min(requestedSlots, numChunks)

        let dev = rt.device
        let patchBytes    = nPan * 24 * MemoryLayout<Float32>.stride
        let srcIncBytes   = nSrc * nPan * 2 * MemoryLayout<Float32>.stride
        let maskBytes     = max(16, nPan * mWords * MemoryLayout<UInt32>.stride)
        let pairMetaBytes = max(16, nPan * nPan * MemoryLayout<PSPOpenScreenPairMetaGPU>.stride)
        let glTableBytes  = 512
        let hdrBytes      = MemoryLayout<OpenScreenCQHeaderGPU>.stride
        let binsBytes     = batchCap * MemoryLayout<OpenScreenCQBinGPU>.stride

        guard let pBuf  = dev.makeBuffer(length: patchBytes, options: .storageModeShared),
              let sBuf  = dev.makeBuffer(length: srcIncBytes, options: .storageModeShared),
              let mBuf  = dev.makeBuffer(length: maskBytes, options: .storageModeShared),
              let glBuf = dev.makeBuffer(length: glTableBytes, options: .storageModeShared),
              let evt   = dev.makeSharedEvent() else {
            return nil
        }

        psp_open_screen_cq_plan_export_gpu_tables(
            plan,
            pBuf.contents().assumingMemoryBound(to: Float32.self),
            sBuf.contents().assumingMemoryBound(to: Float32.self),
            mBuf.contents().assumingMemoryBound(to: UInt32.self),
            glBuf.contents().assumingMemoryBound(to: Float32.self)
        )

        let pmBuf: (any MTLBuffer)?
        if assembled {
            guard let b = dev.makeBuffer(length: pairMetaBytes, options: .storageModeShared) else {
                return nil
            }
            psp_open_screen_cq_plan_export_pair_meta(
                plan,
                b.contents().assumingMemoryBound(to: PSPOpenScreenPairMetaGPU.self)
            )
            pmBuf = b
        } else {
            pmBuf = nil
        }

        let argDesc = MTL4ArgumentTableDescriptor()
        argDesc.maxBufferBindCount = assembled ? 7 : 8

        var builtSlots = Array<PipelineSlot>()
        builtSlots.reserveCapacity(actualSlots)
        var allAllocations: Array<any MTLAllocation> = [pBuf, sBuf, mBuf, glBuf]
        if let pmBuf { allAllocations.append(pmBuf) }
        allAllocations.reserveCapacity(allAllocations.count + 4 * actualSlots)

        let matBatchBytes = batchCap * nSrc * nPan * nPan * MemoryLayout<SIMD2<Float32>>.stride
        let vecBatchBytes = batchCap * nSrc * nPan * MemoryLayout<SIMD2<Float32>>.stride

        for _ in 0..<actualSlots {
            guard let alloc = dev.makeCommandAllocator(),
                  let cmd   = dev.makeCommandBuffer(),
                  let hBuf  = dev.makeBuffer(length: hdrBytes, options: .storageModeShared),
                  let bBuf  = dev.makeBuffer(length: binsBytes, options: .storageModeShared),
                  let table = try? dev.makeArgumentTable(descriptor: argDesc),
                  let cWS   = psp_open_screen_cq_batch_workspace_create(plan, Int32(batchCap)) else {
                for existing in builtSlots {
                    psp_open_screen_cq_batch_workspace_destroy(existing.batchWorkspace)
                }
                return nil
            }

            if assembled, let pmBuf {
                guard let matBuf = dev.makeBuffer(length: matBatchBytes, options: .storageModeShared) else {
                    psp_open_screen_cq_batch_workspace_destroy(cWS)
                    for existing in builtSlots {
                        psp_open_screen_cq_batch_workspace_destroy(existing.batchWorkspace)
                    }
                    return nil
                }
                table.setAddress(pBuf.gpuAddress,   index: 0)
                table.setAddress(sBuf.gpuAddress,   index: 1)
                table.setAddress(pmBuf.gpuAddress,  index: 2)
                table.setAddress(glBuf.gpuAddress,  index: 3)
                table.setAddress(matBuf.gpuAddress, index: 4)
                table.setAddress(hBuf.gpuAddress,   index: 5)
                table.setAddress(bBuf.gpuAddress,   index: 6)

                builtSlots.append(PipelineSlot(
                    allocator: alloc,
                    commandBuffer: cmd,
                    argumentTable: table,
                    matrixBuffer: matBuf,
                    xBuffer: nil,
                    yBuffer: nil,
                    headerBuffer: hBuf,
                    binsBuffer: bBuf,
                    batchWorkspace: cWS
                ))
                allAllocations.append(contentsOf: [matBuf, hBuf, bBuf])
            } else {
                guard let xBuf = dev.makeBuffer(length: vecBatchBytes, options: .storageModeShared),
                      let yBuf = dev.makeBuffer(length: vecBatchBytes, options: .storageModeShared) else {
                    psp_open_screen_cq_batch_workspace_destroy(cWS)
                    for existing in builtSlots {
                        psp_open_screen_cq_batch_workspace_destroy(existing.batchWorkspace)
                    }
                    return nil
                }
                table.setAddress(pBuf.gpuAddress,  index: 0)
                table.setAddress(sBuf.gpuAddress,  index: 1)
                table.setAddress(mBuf.gpuAddress,  index: 2)
                table.setAddress(glBuf.gpuAddress, index: 3)
                table.setAddress(xBuf.gpuAddress,  index: 4)
                table.setAddress(yBuf.gpuAddress,  index: 5)
                table.setAddress(hBuf.gpuAddress,  index: 6)
                table.setAddress(bBuf.gpuAddress,  index: 7)

                builtSlots.append(PipelineSlot(
                    allocator: alloc,
                    commandBuffer: cmd,
                    argumentTable: table,
                    matrixBuffer: nil,
                    xBuffer: xBuf,
                    yBuffer: yBuf,
                    headerBuffer: hBuf,
                    binsBuffer: bBuf,
                    batchWorkspace: cWS
                ))
                allAllocations.append(contentsOf: [xBuf, yBuf, hBuf, bBuf])
            }
        }

        guard let res = try? rt.makeResidencySet(
            allocations: allAllocations,
            label: "MUTE.PSP.BEM.OpenScreenCQ.Residency",
            attachToQueue: false
        ) else {
            for existing in builtSlots {
                psp_open_screen_cq_batch_workspace_destroy(existing.batchWorkspace)
            }
            return nil
        }

        let qTol = max(1e-12, psp_open_screen_cq_plan_quadrature_tolerance(plan))
        self.runtime            = rt
        self.assemblePipeline   = entry.assemblePipeline
        self.assembleGroupWidth = entry.assembleGroupWidth
        self.matvecPipeline     = entry.matvecPipeline
        self.tileSize           = entry.tileSize
        self.useAssembledGPU    = assembled
        self.panelCount         = nPan
        self.sourceCount        = nSrc
        self.maskWords          = mWords
        self.farPairCount       = Int(psp_open_screen_cq_plan_far_pair_count(plan))
        self.kImagNegF32        = Float32(psp_open_screen_cq_plan_k_imag_neg(plan))
        self.negLnTolF32        = Float32(-log(qTol))
        self.epsTolF32          = Float32(qTol)
        self.patchBuffer        = pBuf
        self.sourceIncBuffer    = sBuf
        self.nearMaskBuffer     = mBuf
        self.pairMetaBuffer     = pmBuf
        self.glTableBuffer      = glBuf
        self.sharedEvent        = evt
        self.slots              = builtSlots
        self.residencySet       = res
        self.maxBatchBins       = batchCap
        self.slotCount          = actualSlots
    }

    deinit {
        for sl in slots {
            psp_open_screen_cq_batch_workspace_destroy(sl.batchWorkspace)
        }
    }

    private func rebind(plan: OpaquePointer) -> Bool {
        let nPan = Int(psp_open_screen_cq_plan_panel_count(plan))
        let nSrc = Int(psp_open_screen_cq_plan_source_count(plan))
        let mWords = max(1, Int(psp_open_screen_cq_plan_mask_words_per_row(plan)))
        guard nPan == panelCount, nSrc == sourceCount, mWords == maskWords else {
            return false
        }
        for sl in slots {
            if !psp_open_screen_cq_batch_workspace_rebind(sl.batchWorkspace, plan) {
                return false
            }
        }
        psp_open_screen_cq_plan_export_gpu_tables(
            plan,
            patchBuffer.contents().assumingMemoryBound(to: Float32.self),
            sourceIncBuffer.contents().assumingMemoryBound(to: Float32.self),
            nearMaskBuffer.contents().assumingMemoryBound(to: UInt32.self),
            glTableBuffer.contents().assumingMemoryBound(to: Float32.self)
        )
        if useAssembledGPU, let pmBuf = pairMetaBuffer {
            psp_open_screen_cq_plan_export_pair_meta(
                plan,
                pmBuf.contents().assumingMemoryBound(to: PSPOpenScreenPairMetaGPU.self)
            )
        }
        let qTol = max(1e-12, psp_open_screen_cq_plan_quadrature_tolerance(plan))
        self.farPairCount = Int(psp_open_screen_cq_plan_far_pair_count(plan))
        self.kImagNegF32  = Float32(psp_open_screen_cq_plan_k_imag_neg(plan))
        self.negLnTolF32  = Float32(-log(qTol))
        self.epsTolF32    = Float32(qTol)
        return true
    }

    static func solvePooled(
        plan: OpaquePointer,
        gmresConfig: BEM.GMRES,
        on queue: (any MTL4CommandQueue)?,
        serializer: Metal4QueueSerializer?,
        with compiler: (any MTL4Compiler)?
    ) -> Array<DSPDoubleComplex>? {
        if queue == nil && serializer == nil {
            let nPan = Int(psp_open_screen_cq_plan_panel_count(plan))
            let nSrc = Int(psp_open_screen_cq_plan_source_count(plan))
            let reused: MetalOpenScreenCQEngine? = sharedPool.withLock { pool in
                if let idx = pool.firstIndex(where: { $0.panelCount == nPan && $0.sourceCount == nSrc }) {
                    return pool.remove(at: idx)
                }
                return nil
            }
            if let eng = reused, eng.rebind(plan: plan) {
                let res = eng.solveAllActiveBins(plan: plan, gmresConfig: gmresConfig)
                sharedPool.withLock { pool in
                    pool.insert(eng, at: 0)
                    if pool.count > 4 { pool.removeLast(pool.count - 4) }
                }
                return res
            }
            guard let fresh = MetalOpenScreenCQEngine(
                plan: plan, on: nil, serializer: nil, with: compiler
            ) else {
                return nil
            }
            let res = fresh.solveAllActiveBins(plan: plan, gmresConfig: gmresConfig)
            sharedPool.withLock { pool in
                pool.insert(fresh, at: 0)
                if pool.count > 4 { pool.removeLast(pool.count - 4) }
            }
            return res
        }

        guard let eng = MetalOpenScreenCQEngine(
            plan: plan, on: queue, serializer: serializer, with: compiler
        ) else {
            return nil
        }
        return eng.solveAllActiveBins(plan: plan, gmresConfig: gmresConfig)
    }

    func solveAllActiveBins(plan: OpaquePointer, gmresConfig: BEM.GMRES) -> Array<DSPDoubleComplex>? {
        if useAssembledGPU {
            return solveAllActiveBinsAssembled(plan: plan, gmresConfig: gmresConfig)
        }
        return solveAllActiveBinsMatrixFree(plan: plan, gmresConfig: gmresConfig)
    }

    // MARK: - Fast 1-Pass GPU Assembly + Multi-Core L1 BLAS GMRES (`N <= 256`)

    private func solveAllActiveBinsAssembled(plan: OpaquePointer, gmresConfig: BEM.GMRES) -> Array<DSPDoubleComplex>? {
        let nAct = Int(psp_open_screen_cq_plan_active_bin_count(plan))
        let nPan = panelCount
        let nSrc = sourceCount
        let totalElems = nAct * nSrc * nPan
        guard totalElems > 0 else { return [] }

        let kRealPtr = psp_open_screen_cq_plan_active_k_real(plan)
        let kImagPtr = psp_open_screen_cq_plan_active_k_imag_neg(plan)
        var allMu = Array<DSPDoubleComplex>(repeating: DSPDoubleComplex(real: 0, imag: 0), count: totalElems)

        let rtol = min(gmresConfig.rtol, 1e-8)
        let restart = Int32(min(max(16, gmresConfig.restart), nPan))
        let maxIter = Int32(max(nPan, gmresConfig.maxIterations))

        let numSlots = slots.count
        let maxVecElems = maxBatchBins * nSrc * nPan
        let hasFarGPU = (farPairCount > 0)

        var diagF64 = Array<Array<DSPDoubleComplex>>(
            repeating: Array<DSPDoubleComplex>(repeating: DSPDoubleComplex(real: 0, imag: 0), count: maxVecElems),
            count: numSlots
        )
        var invDiagF64 = Array<Array<DSPDoubleComplex>>(
            repeating: Array<DSPDoubleComplex>(repeating: DSPDoubleComplex(real: 0, imag: 0), count: maxVecElems),
            count: numSlots
        )
        var hatRhsF64 = Array<Array<DSPDoubleComplex>>(
            repeating: Array<DSPDoubleComplex>(repeating: DSPDoubleComplex(real: 0, imag: 0), count: maxVecElems),
            count: numSlots
        )
        var eposF64 = Array<Array<DSPDoubleComplex>>(
            repeating: Array<DSPDoubleComplex>(repeating: DSPDoubleComplex(real: 0, imag: 0), count: maxVecElems),
            count: numSlots
        )

        let twoPi = 2.0 * Float64.pi
        let nPairs = nPan * nPan
        let tgW = min(assembleGroupWidth, max(1, nPairs))
        let groupsX = (nPairs + tgW - 1) / tgW

        var nextOffset = 0
        var chunkOffset = Array<Int>(repeating: 0, count: numSlots)
        var chunkBins = Array<Int>(repeating: 0, count: numSlots)
        var slotActive = Array<Bool>(repeating: false, count: numSlots)
        var inFlightTicket = Array<UInt64>(repeating: 0, count: numSlots)

        defer {
            for s in 0..<numSlots where inFlightTicket[s] > 0 {
                _ = sharedEvent.wait(untilSignaledValue: inFlightTicket[s], timeoutMS: 30_000)
            }
        }

        func runCPUFallback(offset: Int, batchBins: Int) {
            nonisolated(unsafe) let planRaw = plan
            allMu.withUnsafeMutableBufferPointer { muBuf in
                nonisolated(unsafe) let muBase = muBuf.baseAddress.unsafelyUnwrapped
                DispatchQueue.concurrentPerform(iterations: batchBins) { bLoc in
                    let aIdx = offset + bLoc
                    _ = psp_open_screen_cq_plan_solve_bin_cpu(
                        planRaw,
                        Int32(aIdx),
                        muBase.advanced(by: aIdx * nSrc * nPan)
                    )
                }
            }
        }

        func submitAssembleChunk(onSlot s: Int) {
            guard nextOffset < nAct else {
                slotActive[s] = false
                return
            }
            let offset = nextOffset
            let batchBins = min(maxBatchBins, nAct - offset)
            nextOffset += batchBins

            chunkOffset[s] = offset
            chunkBins[s] = batchBins

            if !hasFarGPU {
                inFlightTicket[s] = 0
                slotActive[s] = true
                return
            }

            let sl = slots[s]
            let hdrPtr = sl.headerBuffer.contents().assumingMemoryBound(to: OpenScreenCQHeaderGPU.self)
            let binsPtr = sl.binsBuffer.contents().assumingMemoryBound(to: OpenScreenCQBinGPU.self)
            hdrPtr.pointee = OpenScreenCQHeaderGPU(
                panelCount: UInt32(nPan),
                sourceCount: UInt32(nSrc),
                batchBinCount: UInt32(batchBins),
                tileSize: UInt32(tgW),
                maskWords: UInt32(maskWords),
                k_im_neg: kImagNegF32,
                neg_ln_tol: negLnTolF32,
                eps_tol: epsTolF32
            )
            for bLoc in 0..<batchBins {
                let kr = kRealPtr[offset + bLoc]
                let ki = kImagPtr[offset + bLoc]
                let k2pi = kr / twoPi
                let hi = Float32(k2pi)
                let lo = Float32(k2pi - Float64(hi))
                binsPtr[bLoc] = OpenScreenCQBinGPU(
                    k_re: Float32(kr),
                    k_im_neg: Float32(ki),
                    k_over_2pi_hi: hi,
                    k_over_2pi_lo: lo,
                    active: 1
                )
            }

            sl.allocator.reset()
            sl.commandBuffer.beginCommandBuffer(allocator: sl.allocator)
            sl.commandBuffer.useResidencySet(residencySet)
            guard let enc = sl.commandBuffer.makeComputeCommandEncoder() else {
                sl.commandBuffer.endCommandBuffer()
                runCPUFallback(offset: offset, batchBins: batchBins)
                submitAssembleChunk(onSlot: s)
                return
            }
            enc.setComputePipelineState(assemblePipeline)
            enc.setArgumentTable(sl.argumentTable)
            enc.dispatchThreadgroups(
                threadgroupsPerGrid: MTLSize(width: groupsX, height: nSrc, depth: batchBins),
                threadsPerThreadgroup: MTLSize(width: tgW, height: 1, depth: 1)
            )
            enc.endEncoding()
            sl.commandBuffer.endCommandBuffer()

            self.eventValue &+= 1
            let ticket = self.eventValue
            let cmd = sl.commandBuffer
            let evt = sharedEvent
            runtime.withQueue { q in
                q.commit([cmd])
                q.signalEvent(evt, value: ticket)
            }
            inFlightTicket[s] = ticket
            slotActive[s] = true
        }

        // Prime both GPU slots back-to-back before CPU diagonal/near preparation starts
        for s in 0..<numSlots {
            submitAssembleChunk(onSlot: s)
        }

        var cur = 0
        while (0..<numSlots).contains(where: { slotActive[$0] }) {
            if !slotActive[cur] {
                cur = (cur + 1) % numSlots
                continue
            }

            let s = cur
            let sl = slots[s]
            let offset = chunkOffset[s]
            let batchBins = chunkBins[s]

            // 1) Concurrently prepare exact fp64 diagonals, Jacobi inverse, patch-averaged `hat_rhs`,
            //    `epos`, and `fp64` CSR near-singular couplings across CPU cores while GPU assembles `A_far`!
            diagF64[s].withUnsafeMutableBufferPointer { dBuf in
                invDiagF64[s].withUnsafeMutableBufferPointer { invBuf in
                    hatRhsF64[s].withUnsafeMutableBufferPointer { rhsBuf in
                        eposF64[s].withUnsafeMutableBufferPointer { epBuf in
                            psp_open_screen_cq_plan_prepare_scaled_batch_ws(
                                plan,
                                sl.batchWorkspace,
                                Int32(offset),
                                Int32(batchBins),
                                dBuf.baseAddress!,
                                invBuf.baseAddress!,
                                rhsBuf.baseAddress!,
                                epBuf.baseAddress!
                            )
                        }
                    }
                }
            }

            // 2) Wait ONCE per chunk for GPU 1-pass far-field assembly
            let ticket = inFlightTicket[s]
            var gpuOK = true
            if ticket > 0 {
                gpuOK = sharedEvent.wait(untilSignaledValue: ticket, timeoutMS: 30_000)
                inFlightTicket[s] = 0
            }

            if !gpuOK {
                runCPUFallback(offset: offset, batchBins: batchBins)
                submitAssembleChunk(onSlot: s)
                cur = (cur + 1) % numSlots
                continue
            }

            // 3) Solve all `batchBins * nSrc` systems in parallel across CPU cores using L1-resident BLAS GMRES
            //    (while Slot `1 - s` is already executing on the GPU!)
            let farPtrF32: UnsafePointer<Float32>? = (hasFarGPU && sl.matrixBuffer != nil)
                ? UnsafePointer(sl.matrixBuffer!.contents().assumingMemoryBound(to: Float32.self))
                : nil
            let dstOffset = offset * nSrc * nPan

            let solvedOK = allMu.withUnsafeMutableBufferPointer { muBuf in
                diagF64[s].withUnsafeBufferPointer { dBuf in
                    invDiagF64[s].withUnsafeBufferPointer { invBuf in
                        hatRhsF64[s].withUnsafeBufferPointer { rhsBuf in
                            eposF64[s].withUnsafeBufferPointer { epBuf in
                                psp_open_screen_cq_solve_assembled_batch(
                                    plan,
                                    sl.batchWorkspace,
                                    Int32(batchBins),
                                    farPtrF32,
                                    dBuf.baseAddress!,
                                    invBuf.baseAddress!,
                                    rhsBuf.baseAddress!,
                                    epBuf.baseAddress!,
                                    restart,
                                    maxIter,
                                    rtol,
                                    muBuf.baseAddress!.advanced(by: dstOffset)
                                )
                            }
                        }
                    }
                }
            }

            if !solvedOK {
                runCPUFallback(offset: offset, batchBins: batchBins)
            }

            // Immediately feed the next wavenumber chunk to the GPU on Slot `s`
            submitAssembleChunk(onSlot: s)
            cur = (cur + 1) % numSlots
        }

        return allMu
    }

    // MARK: - Matrix-Free Tiled GPU Matvec Fallback (`N > 256`)

    private func solveAllActiveBinsMatrixFree(plan: OpaquePointer, gmresConfig: BEM.GMRES) -> Array<DSPDoubleComplex>? {
        let nAct = Int(psp_open_screen_cq_plan_active_bin_count(plan))
        let nPan = panelCount
        let nSrc = sourceCount
        let totalElems = nAct * nSrc * nPan
        guard totalElems > 0 else { return [] }

        let kRealPtr = psp_open_screen_cq_plan_active_k_real(plan)
        let kImagPtr = psp_open_screen_cq_plan_active_k_imag_neg(plan)
        var allMu = Array<DSPDoubleComplex>(repeating: DSPDoubleComplex(real: 0, imag: 0), count: totalElems)

        var batchCfg = gmresConfig
        batchCfg.rtol = min(batchCfg.rtol, 1e-6)
        batchCfg.restart = min(max(16, batchCfg.restart), nPan)

        let numSlots = slots.count
        let maxSys = maxBatchBins * nSrc
        let maxVecElems = maxSys * nPan
        let hasFarGPU = (farPairCount > 0)

        var diagF64 = Array<Array<Complex128>>(
            repeating: Array<Complex128>(repeating: .zero, count: maxVecElems),
            count: numSlots
        )
        var invDiagF64 = Array<Array<Complex128>>(
            repeating: Array<Complex128>(repeating: .zero, count: maxVecElems),
            count: numSlots
        )
        var hatRhsF64 = Array<Array<Complex128>>(
            repeating: Array<Complex128>(repeating: .zero, count: maxVecElems),
            count: numSlots
        )
        var eposF64 = Array<Array<Complex128>>(
            repeating: Array<Complex128>(repeating: .zero, count: maxVecElems),
            count: numSlots
        )
        var yFarScratchF64 = Array<Float64>(repeating: 0.0, count: 2 * maxVecElems)
        let workspaces = (0..<numSlots).map { _ in BatchedGMRES3D.Workspace() }

        let twoPi = 2.0 * Float64.pi
        let groupsX = (nPan + tileSize - 1) / tileSize
        let tgMemBytes = tileSize * 112

        var nextOffset = 0
        var chunkOffset = Array<Int>(repeating: 0, count: numSlots)
        var chunkBins = Array<Int>(repeating: 0, count: numSlots)
        var slotActive = Array<Bool>(repeating: false, count: numSlots)
        var inFlightTicket = Array<UInt64>(repeating: 0, count: numSlots)
        var currentOutputPtr = Array<UnsafeMutablePointer<Complex128>?>(repeating: nil, count: numSlots)

        defer {
            for s in 0..<numSlots where inFlightTicket[s] > 0 {
                _ = sharedEvent.wait(untilSignaledValue: inFlightTicket[s], timeoutMS: 30_000)
            }
        }

        func runCPUFallback(offset: Int, batchBins: Int) {
            nonisolated(unsafe) let planRaw = plan
            allMu.withUnsafeMutableBufferPointer { muBuf in
                nonisolated(unsafe) let muBase = muBuf.baseAddress.unsafelyUnwrapped
                DispatchQueue.concurrentPerform(iterations: batchBins) { bLoc in
                    let aIdx = offset + bLoc
                    _ = psp_open_screen_cq_plan_solve_bin_cpu(
                        planRaw,
                        Int32(aIdx),
                        muBase.advanced(by: aIdx * nSrc * nPan)
                    )
                }
            }
        }

        func finalizeAndVerifyChunk(slot s: Int, offset: Int, batchBins: Int, vecElems: Int) {
            let hatMu = workspaces[s].solutionPointer
            let dstBase = offset * nSrc * nPan
            eposF64[s].withUnsafeBufferPointer { epBuf in
                let epPtr = epBuf.baseAddress.unsafelyUnwrapped
                for i in 0..<vecElems {
                    let prod = epPtr[i] * hatMu[i]
                    allMu[dstBase + i] = DSPDoubleComplex(real: prod.real, imag: prod.imag)
                }
            }

            var needsFallback = false
            for i in 0..<vecElems {
                let v = allMu[dstBase + i]
                if !(v.real.isFinite && v.imag.isFinite) {
                    needsFallback = true
                    break
                }
            }
            if needsFallback {
                runCPUFallback(offset: offset, batchBins: batchBins)
                return
            }

            nonisolated(unsafe) let planRaw = plan
            allMu.withUnsafeMutableBufferPointer { muBuf in
                nonisolated(unsafe) let muBase = muBuf.baseAddress.unsafelyUnwrapped
                DispatchQueue.concurrentPerform(iterations: batchBins) { bLoc in
                    let aIdx = offset + bLoc
                    let binPtr = muBase.advanced(by: aIdx * nSrc * nPan)
                    let relRes = psp_open_screen_cq_plan_verify_bin_residual(planRaw, Int32(aIdx), binPtr)
                    if !(relRes.isFinite && relRes <= 5e-4) {
                        _ = psp_open_screen_cq_plan_solve_bin_cpu(planRaw, Int32(aIdx), binPtr)
                    }
                }
            }
        }

        func evalDiagAndNearCPU(slot s: Int, batchBins: Int, vecElems: Int, req: BatchedGMRES3D.MatvecRequest) {
            let sl = slots[s]
            req.activeBatchMask.withUnsafeBufferPointer { maskBuf in
                diagF64[s].withUnsafeBufferPointer { dBuf in
                    dBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { dC in
                        req.input.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { xC in
                            req.output.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { yC in
                                psp_open_screen_cq_batch_workspace_eval_diag_and_near(
                                    plan,
                                    sl.batchWorkspace,
                                    Int32(batchBins),
                                    maskBuf.baseAddress!,
                                    dC,
                                    xC,
                                    yC
                                )
                            }
                        }
                    }
                }
            }
        }

        func submitSlotMatvec(slot s: Int,
                              batchBins: Int,
                              vecElems: Int,
                              req: BatchedGMRES3D.MatvecRequest) -> Bool {
            let sl = slots[s]
            if !hasFarGPU || sl.xBuffer == nil || sl.yBuffer == nil {
                evalDiagAndNearCPU(slot: s, batchBins: batchBins, vecElems: vecElems, req: req)
                inFlightTicket[s] = 0
                currentOutputPtr[s] = req.output
                return true
            }

            let binsPtr = sl.binsBuffer.contents().assumingMemoryBound(to: OpenScreenCQBinGPU.self)
            let xDstF32 = sl.xBuffer!.contents().assumingMemoryBound(to: Float32.self)
            let mask = req.activeBatchMask

            for bLoc in 0..<batchBins {
                var anyZoneActive = false
                for z in 0..<nSrc where mask[bLoc * nSrc + z] {
                    anyZoneActive = true
                    break
                }
                binsPtr[bLoc].active = anyZoneActive ? 1 : 0
            }

            req.input.withMemoryRebound(to: Float64.self, capacity: 2 * vecElems) { xF64 in
                Float32.Copy(x: xF64, inc: 1, y: xDstF32, inc: 1, length: 2 * vecElems)
            }

            sl.allocator.reset()
            sl.commandBuffer.beginCommandBuffer(allocator: sl.allocator)
            sl.commandBuffer.useResidencySet(residencySet)
            guard let enc = sl.commandBuffer.makeComputeCommandEncoder() else {
                sl.commandBuffer.endCommandBuffer()
                return false
            }
            enc.setComputePipelineState(matvecPipeline)
            enc.setArgumentTable(sl.argumentTable)
            enc.setThreadgroupMemoryLength(tgMemBytes, index: 0)
            enc.dispatchThreadgroups(
                threadgroupsPerGrid: MTLSize(width: groupsX, height: nSrc, depth: batchBins),
                threadsPerThreadgroup: MTLSize(width: tileSize, height: 1, depth: 1)
            )
            enc.endEncoding()
            sl.commandBuffer.endCommandBuffer()

            self.eventValue &+= 1
            let ticket = self.eventValue
            let cmd = sl.commandBuffer
            let evt = sharedEvent
            runtime.withQueue { q in
                q.commit([cmd])
                q.signalEvent(evt, value: ticket)
            }
            inFlightTicket[s] = ticket
            currentOutputPtr[s] = req.output

            evalDiagAndNearCPU(slot: s, batchBins: batchBins, vecElems: vecElems, req: req)
            return true
        }

        func launchNextChunk(onSlot s: Int) {
            while nextOffset < nAct {
                let offset = nextOffset
                let batchBins = min(maxBatchBins, nAct - offset)
                nextOffset += batchBins

                let sysCount = batchBins * nSrc
                let vecElems = sysCount * nPan
                let sl = slots[s]

                diagF64[s].withUnsafeMutableBufferPointer { dBuf in
                    invDiagF64[s].withUnsafeMutableBufferPointer { invBuf in
                        hatRhsF64[s].withUnsafeMutableBufferPointer { rhsBuf in
                            eposF64[s].withUnsafeMutableBufferPointer { epBuf in
                                dBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { dC in
                                    invBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { invC in
                                        rhsBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { rhsC in
                                            epBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { epC in
                                                psp_open_screen_cq_plan_prepare_scaled_batch_ws(
                                                    plan, sl.batchWorkspace, Int32(offset), Int32(batchBins),
                                                    dC, invC, rhsC, epC
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if hasFarGPU {
                    let hdrPtr = sl.headerBuffer.contents().assumingMemoryBound(to: OpenScreenCQHeaderGPU.self)
                    let binsPtr = sl.binsBuffer.contents().assumingMemoryBound(to: OpenScreenCQBinGPU.self)
                    hdrPtr.pointee = OpenScreenCQHeaderGPU(
                        panelCount: UInt32(nPan),
                        sourceCount: UInt32(nSrc),
                        batchBinCount: UInt32(batchBins),
                        tileSize: UInt32(tileSize),
                        maskWords: UInt32(maskWords),
                        k_im_neg: kImagNegF32,
                        neg_ln_tol: negLnTolF32,
                        eps_tol: epsTolF32
                    )
                    for bLoc in 0..<batchBins {
                        let kr = kRealPtr[offset + bLoc]
                        let ki = kImagPtr[offset + bLoc]
                        let k2pi = kr / twoPi
                        let hi = Float32(k2pi)
                        let lo = Float32(k2pi - Float64(hi))
                        binsPtr[bLoc] = OpenScreenCQBinGPU(
                            k_re: Float32(kr),
                            k_im_neg: Float32(ki),
                            k_over_2pi_hi: hi,
                            k_over_2pi_lo: lo,
                            active: 1
                        )
                    }
                }

                let firstReq: BatchedGMRES3D.MatvecRequest? = invDiagF64[s].withUnsafeBufferPointer { invAll in
                    hatRhsF64[s].withUnsafeBufferPointer { rhsAll in
                        let invSlice = UnsafeBufferPointer(start: invAll.baseAddress!, count: vecElems)
                        let rhsSlice = UnsafeBufferPointer(start: rhsAll.baseAddress!, count: vecElems)
                        return workspaces[s].begin(
                            count: nPan,
                            batchCount: sysCount,
                            rhsCount: 1,
                            config: batchCfg,
                            inverseDiagonals: invSlice,
                            rhs: rhsSlice
                        )
                    }
                }

                guard let req = firstReq else {
                    finalizeAndVerifyChunk(slot: s, offset: offset, batchBins: batchBins, vecElems: vecElems)
                    continue
                }

                chunkOffset[s] = offset
                chunkBins[s] = batchBins
                if submitSlotMatvec(slot: s, batchBins: batchBins, vecElems: vecElems, req: req) {
                    slotActive[s] = true
                    return
                } else {
                    runCPUFallback(offset: offset, batchBins: batchBins)
                }
            }
            slotActive[s] = false
        }

        for s in 0..<numSlots {
            launchNextChunk(onSlot: s)
        }

        var cur = 0
        while (0..<numSlots).contains(where: { slotActive[$0] }) {
            if !slotActive[cur] {
                cur = (cur + 1) % numSlots
                continue
            }

            let s = cur
            let sl = slots[s]
            let offset = chunkOffset[s]
            let batchBins = chunkBins[s]
            let sysCount = batchBins * nSrc
            let vecElems = sysCount * nPan
            let ticket = inFlightTicket[s]

            guard let outPtr = currentOutputPtr[s] else {
                runCPUFallback(offset: offset, batchBins: batchBins)
                launchNextChunk(onSlot: s)
                cur = (cur + 1) % numSlots
                continue
            }

            if ticket > 0 {
                let waitedOK = sharedEvent.wait(untilSignaledValue: ticket, timeoutMS: 30_000)
                inFlightTicket[s] = 0
                guard waitedOK, let yBuf = sl.yBuffer else {
                    runCPUFallback(offset: offset, batchBins: batchBins)
                    launchNextChunk(onSlot: s)
                    cur = (cur + 1) % numSlots
                    continue
                }

                let ySrcF32 = yBuf.contents().assumingMemoryBound(to: Float32.self)
                let scalarCount = 2 * vecElems
                yFarScratchF64.withUnsafeMutableBufferPointer { farBuf in
                    let farPtr = farBuf.baseAddress.unsafelyUnwrapped
                    Float64.Copy(x: ySrcF32, inc: 1, y: farPtr, inc: 1, length: scalarCount)
                    outPtr.withMemoryRebound(to: Float64.self, capacity: scalarCount) { yDstF64 in
                        vDSP_vaddD(yDstF64, 1, farPtr, 1, yDstF64, 1, vDSP_Length(scalarCount))
                    }
                }
            }

            let stepResult: Result<BatchedGMRES3D.MatvecRequest?, any Swift.Error> = invDiagF64[s].withUnsafeBufferPointer { invAll in
                hatRhsF64[s].withUnsafeBufferPointer { rhsAll in
                    let invSlice = UnsafeBufferPointer(start: invAll.baseAddress!, count: vecElems)
                    let rhsSlice = UnsafeBufferPointer(start: rhsAll.baseAddress!, count: vecElems)
                    return Result {
                        try workspaces[s].stepAfterMatvec(inverseDiagonals: invSlice, rhs: rhsSlice)
                    }
                }
            }

            switch stepResult {
            case .success(.some(let req)):
                if !submitSlotMatvec(slot: s, batchBins: batchBins, vecElems: vecElems, req: req) {
                    runCPUFallback(offset: offset, batchBins: batchBins)
                    launchNextChunk(onSlot: s)
                }
            case .success(.none):
                finalizeAndVerifyChunk(slot: s, offset: offset, batchBins: batchBins, vecElems: vecElems)
                launchNextChunk(onSlot: s)
            case .failure:
                runCPUFallback(offset: offset, batchBins: batchBins)
                launchNextChunk(onSlot: s)
            }

            cur = (cur + 1) % numSlots
        }

        return allMu
    }
}

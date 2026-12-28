//
//  BEM+OpenScreenCQ+Metal.swift
//  MUTE — Metal 4 2-Slot Asynchronously Pipelined Hybrid 3D Patch CQ-BEM Krylov Solver
//         Combines GPU `bem_open_screen_cq_batch_matvec` (tolerance-driven 3/4-vertex bilinear GL
//         far/mid-field matvec) with concurrent CPU `fp64` Hadamard+Duffy+Sinh diagonals and
//         `JohnstonSinh` CSR near-singular couplings across double-buffered wavenumber chunks.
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
    var _pad0: Float32 = 0
}

private struct OpenScreenCQBinGPU {
    var k_re: Float32
    var k_over_2pi_hi: Float32
    var k_over_2pi_lo: Float32
    var active: UInt32
}

private final class Metal4OpenScreenCQPipelineCache: Sendable {
    static let shared = Metal4OpenScreenCQPipelineCache()

    struct Entry: Sendable {
        let pipeline: any MTLComputePipelineState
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
                let fnDesc = MTL4LibraryFunctionDescriptor()
                fnDesc.library = lib
                fnDesc.name = "bem_open_screen_cq_batch_matvec"

                let pipeDesc = MTL4ComputePipelineDescriptor()
                pipeDesc.computeFunctionDescriptor = fnDesc
                pipeDesc.label = "MUTE.PSP.BEM.OpenScreenCQ.BatchMatvec"
                let pipe = try comp.makeComputePipelineState(descriptor: pipeDesc)

                // `TileOpenScreenGPU` is 7 * float4 = 112 bytes per patch tile slot.
                let tileElemBytes = 112
                let simdW = max(1, pipe.threadExecutionWidth)
                let maxThreads = min(128, max(simdW, pipe.maxTotalThreadsPerThreadgroup))
                let maxByMem = max(simdW, (runtime.device.maxThreadgroupMemoryLength / 2) / tileElemBytes)
                let raw = min(maxThreads, maxByMem)
                let tileSize = max(simdW, (raw / simdW) * simdW)
                return Entry(pipeline: pipe, tileSize: tileSize)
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
    private struct PipelineSlot {
        let allocator: any MTL4CommandAllocator
        let commandBuffer: any MTL4CommandBuffer
        let argumentTable: any MTL4ArgumentTable
        let xBuffer: any MTLBuffer
        let yBuffer: any MTLBuffer
        let headerBuffer: any MTLBuffer
        let binsBuffer: any MTLBuffer
        let batchWorkspace: OpaquePointer
    }

    private let runtime: Metal4Runtime
    private let pipeline: any MTLComputePipelineState
    private let tileSize: Int
    private let panelCount: Int
    private let sourceCount: Int
    private let maskWords: Int
    private let farPairCount: Int
    private let kImagNegF32: Float32
    private let negLnTolF32: Float32

    private let patchBuffer: any MTLBuffer
    private let sourceIncBuffer: any MTLBuffer
    private let nearMaskBuffer: any MTLBuffer
    private let glTableBuffer: any MTLBuffer
    private let sharedEvent: any MTLSharedEvent
    private var eventValue: UInt64 = 0
    private let slots: Array<PipelineSlot>
    private let residencySet: any MTLResidencySet
    let maxBatchBins: Int
    let slotCount: Int

    init?(plan: OpaquePointer,
          maxBatchBins: Int = 64,
          minSubBatchBins: Int = 48,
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

        let requestedSlots = max(1, min(slotCount, 2))
        let minSub = max(1, minSubBatchBins)
        let batchCap: Int
        if requestedSlots >= 2 && nAct > minSub {
            batchCap = max(1, min(maxBatchBins, max(minSub, (nAct + 1) / 2)))
        } else {
            batchCap = max(1, min(maxBatchBins, nAct))
        }
        let numChunks = (nAct + batchCap - 1) / batchCap
        let actualSlots = min(requestedSlots, numChunks)

        let dev = rt.device
        let patchBytes   = nPan * 24 * MemoryLayout<Float32>.stride
        let srcIncBytes  = nSrc * nPan * 2 * MemoryLayout<Float32>.stride
        let maskBytes    = max(16, nPan * mWords * MemoryLayout<UInt32>.stride)
        let glTableBytes = 512 // >= 55 * 2 * sizeof(Float32) = 440 B
        let vecBatchBytes = batchCap * nSrc * nPan * MemoryLayout<SIMD2<Float32>>.stride
        let hdrBytes     = MemoryLayout<OpenScreenCQHeaderGPU>.stride
        let binsBytes    = batchCap * MemoryLayout<OpenScreenCQBinGPU>.stride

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

        let argDesc = MTL4ArgumentTableDescriptor()
        argDesc.maxBufferBindCount = 8

        var builtSlots = Array<PipelineSlot>()
        builtSlots.reserveCapacity(actualSlots)
        var allAllocations: Array<any MTLAllocation> = [pBuf, sBuf, mBuf, glBuf]
        allAllocations.reserveCapacity(4 + 4 * actualSlots)

        for _ in 0..<actualSlots {
            guard let alloc = dev.makeCommandAllocator(),
                  let cmd   = dev.makeCommandBuffer(),
                  let xBuf  = dev.makeBuffer(length: vecBatchBytes, options: .storageModeShared),
                  let yBuf  = dev.makeBuffer(length: vecBatchBytes, options: .storageModeShared),
                  let hBuf  = dev.makeBuffer(length: hdrBytes, options: .storageModeShared),
                  let bBuf  = dev.makeBuffer(length: binsBytes, options: .storageModeShared),
                  let table = try? dev.makeArgumentTable(descriptor: argDesc),
                  let cWS   = psp_open_screen_cq_batch_workspace_create(plan, Int32(batchCap)) else {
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
                xBuffer: xBuf,
                yBuffer: yBuf,
                headerBuffer: hBuf,
                binsBuffer: bBuf,
                batchWorkspace: cWS
            ))
            allAllocations.append(contentsOf: [xBuf, yBuf, hBuf, bBuf])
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
        self.runtime         = rt
        self.pipeline        = entry.pipeline
        self.tileSize        = entry.tileSize
        self.panelCount      = nPan
        self.sourceCount     = nSrc
        self.maskWords       = mWords
        self.farPairCount    = Int(psp_open_screen_cq_plan_far_pair_count(plan))
        self.kImagNegF32     = Float32(psp_open_screen_cq_plan_k_imag_neg(plan))
        self.negLnTolF32     = Float32(-log(qTol))
        self.patchBuffer     = pBuf
        self.sourceIncBuffer = sBuf
        self.nearMaskBuffer  = mBuf
        self.glTableBuffer   = glBuf
        self.sharedEvent     = evt
        self.slots           = builtSlots
        self.residencySet    = res
        self.maxBatchBins    = batchCap
        self.slotCount       = actualSlots
    }

    deinit {
        for sl in slots {
            psp_open_screen_cq_batch_workspace_destroy(sl.batchWorkspace)
        }
    }

    func solveAllActiveBins(plan: OpaquePointer, gmresConfig: BEM.GMRES) -> Array<DSPDoubleComplex>? {
        let nAct = Int(psp_open_screen_cq_plan_active_bin_count(plan))
        let nPan = panelCount
        let nSrc = sourceCount
        let totalElems = nAct * nSrc * nPan
        guard totalElems > 0 else { return [] }

        let kRealPtr = psp_open_screen_cq_plan_active_k_real(plan)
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
            if !needsFallback {
                let sentinels: Set<Int> = [0, batchBins / 2, batchBins - 1]
                for sLoc in sentinels {
                    let aIdx = offset + sLoc
                    let binBase = aIdx * nSrc * nPan
                    let relRes = allMu.withUnsafeBufferPointer { muBuf in
                        psp_open_screen_cq_plan_verify_bin_residual(plan, Int32(aIdx), muBuf.baseAddress!.advanced(by: binBase))
                    }
                    if !(relRes.isFinite && relRes <= 1e-5) {
                        needsFallback = true
                        break
                    }
                }
            }
            if needsFallback {
                runCPUFallback(offset: offset, batchBins: batchBins)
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
            if !hasFarGPU {
                evalDiagAndNearCPU(slot: s, batchBins: batchBins, vecElems: vecElems, req: req)
                inFlightTicket[s] = 0
                currentOutputPtr[s] = req.output
                return true
            }

            let sl = slots[s]
            let binsPtr = sl.binsBuffer.contents().assumingMemoryBound(to: OpenScreenCQBinGPU.self)
            let xDstF32 = sl.xBuffer.contents().assumingMemoryBound(to: Float32.self)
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
            enc.setComputePipelineState(pipeline)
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

            // Concurrently evaluate `fp64` exact diagonal + `JohnstonSinh` CSR near-singular couplings on CPU
            // while GPU executes smooth far/mid-field GL matvecs!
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

                // 1) Precompute exact fp64 Hadamard+Duffy+Sinh diagonals, Jacobi inverse, patch-averaged `hat_rhs`,
                //    `epos`, and `fp64` CSR near-singular entries into `sl.batchWorkspace`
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
                        neg_ln_tol: negLnTolF32
                    )
                    for bLoc in 0..<batchBins {
                        let kr = kRealPtr[offset + bLoc]
                        let k2pi = kr / twoPi
                        let hi = Float32(k2pi)
                        let lo = Float32(k2pi - Float64(hi))
                        binsPtr[bLoc] = OpenScreenCQBinGPU(k_re: Float32(kr), k_over_2pi_hi: hi, k_over_2pi_lo: lo, active: 1)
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

        // Prime all pipeline slots (Slot 1 prepares & commits while Slot 0 is already executing on GPU)
        for s in 0..<numSlots {
            launchNextChunk(onSlot: s)
        }

        // Interleave CPU Krylov updates on Slot `s` with GPU matvec execution on Slot `1 - s`
        var cur = 0
        while (0..<numSlots).contains(where: { slotActive[$0] }) {
            if !slotActive[cur] {
                cur = (cur + 1) % numSlots
                continue
            }

            let s = cur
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
                guard waitedOK else {
                    runCPUFallback(offset: offset, batchBins: batchBins)
                    launchNextChunk(onSlot: s)
                    cur = (cur + 1) % numSlots
                    continue
                }

                let ySrcF32 = slots[s].yBuffer.contents().assumingMemoryBound(to: Float32.self)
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

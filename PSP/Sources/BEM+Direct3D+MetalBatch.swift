//
//  BEM+Direct3D+MetalBatch.swift
//  MUTE — Caller-Scheduled Metal 4 Matvec Handle & 2-Slot Asynchronously Pipelined 3D-Grid
//         Multi-Wavenumber Batched GPU Dispatch for `MetalBEM3DEngine` using NEON `AltVec`
//         (`Float32.Copy`/`Float64.Copy` + `vDSP_vaddD`) and `MTLSharedEvent`.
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

// MARK: - Encoded Metal 4 BEM Matvec Handle (Caller-Scheduled `MTL4CommandBuffer`)

extension BEM {
    /// Handle to a 3D BEM far-field/full GPU matvec encoded into a caller-supplied `MTL4CommandBuffer`.
    /// Retains transient buffers, argument table, and residency set until the caller commits, waits, and calls `readResult()`.
    public final class EncodedMatvec3D: @unchecked Sendable {
        private let count: Int
        private let xBuffer: any MTLBuffer
        private let yBuffer: any MTLBuffer
        private let paramsBuffer: any MTLBuffer
        private let argumentTable: any MTL4ArgumentTable
        private let passResidencySet: any MTLResidencySet
        private let cpuNearContribution: Array<Complex128>?

        init(count: Int,
             xBuffer: any MTLBuffer,
             yBuffer: any MTLBuffer,
             paramsBuffer: any MTLBuffer,
             argumentTable: any MTL4ArgumentTable,
             passResidencySet: any MTLResidencySet,
             cpuNearContribution: Array<Complex128>?) {
            self.count = count
            self.xBuffer = xBuffer
            self.yBuffer = yBuffer
            self.paramsBuffer = paramsBuffer
            self.argumentTable = argumentTable
            self.passResidencySet = passResidencySet
            self.cpuNearContribution = cpuNearContribution
        }

        /// Read back the resulting complex vector after the caller's `MTL4CommandBuffer` finishes executing.
        public func readResult() -> Array<Complex128> {
            guard count > 0 else { return [] }
            let ySrcF32 = yBuffer.contents().assumingMemoryBound(to: Float32.self)
            return Array<Complex128>(unsafeUninitializedCapacity: count) { outBuf, initialized in
                outBuf.baseAddress!.withMemoryRebound(to: Float64.self, capacity: 2 * count) { outF64 in
                    Float64.Copy(x: ySrcF32, inc: 1, y: outF64, inc: 1, length: 2 * count)
                    if let near = cpuNearContribution, near.count >= count {
                        near.withUnsafeBufferPointer { nearBuf in
                            nearBuf.baseAddress!.withMemoryRebound(to: Float64.self, capacity: 2 * count) { nearF64 in
                                vDSP_vaddD(outF64, 1, nearF64, 1, outF64, 1, vDSP_Length(2 * count))
                            }
                        }
                    }
                }
                initialized = count
            }
        }
    }
}

// MARK: - `MetalBEM3DEngine` Caller-Encoded & 2-Slot Pipelined 3D-Grid Multi-Wavenumber Batched Execution

extension MetalBEM3DEngine {
    internal struct BatchPipelineSlot {
        let allocator: any MTL4CommandAllocator
        let commandBuffer: any MTL4CommandBuffer
        let argTable: any MTL4ArgumentTable
        let elemBuffer: any MTLBuffer
        var diagBuffer: any MTLBuffer
        var headerBuffer: any MTLBuffer
        var itemsBuffer: any MTLBuffer
        var xBuffer: any MTLBuffer
        var yBuffer: any MTLBuffer
        var residencySet: any MTLResidencySet
        var yConvertScratch: UnsafeMutablePointer<Float64>
        var batchCap: Int
        var elemCap: Int
    }

    private func ensureBatchBuffers(batchCount needed: Int) -> (any MTLBuffer, any MTLBuffer, any MTLBuffer, any MTLResidencySet)? {
        if needed > batchCapacity || batchDiagBuffer == nil || batchHeaderBuffer == nil || batchItemsBuffer == nil || batchResidencySet == nil {
            let cap = max(1, needed)
            let diagBytes = cap * count * MemoryLayout<SIMD2<Float32>>.stride
            let hdrBytes = MemoryLayout<BEMBatchHeaderGPU>.stride
            let itemsBytes = cap * MemoryLayout<BEMBatchItemGPU>.stride
            guard let db = runtime.device.makeBuffer(length: diagBytes, options: .storageModeShared),
                  let hb = runtime.device.makeBuffer(length: hdrBytes, options: .storageModeShared),
                  let ib = runtime.device.makeBuffer(length: itemsBytes, options: .storageModeShared),
                  let res = try? runtime.makeResidencySet(allocations: [db, hb, ib], label: "MUTE.PSP.BEM.3D.Batch") else {
                return nil
            }
            batchDiagBuffer = db
            batchHeaderBuffer = hb
            batchItemsBuffer = ib
            batchResidencySet = res
            batchCapacity = cap
        }
        return (batchDiagBuffer!, batchHeaderBuffer!, batchItemsBuffer!, batchResidencySet!)
    }

    private func ensureAsyncBatchSlot(index slotIdx: Int, batchCount: Int, elementsNeeded: Int) -> BatchPipelineSlot? {
        guard slotIdx >= 0 && slotIdx < asyncBatchSlots.count else { return nil }
        let bCap = max(1, batchCount)
        let eCap = max(1, elementsNeeded)

        if let existing = asyncBatchSlots[slotIdx],
           bCap <= existing.batchCap,
           eCap <= existing.elemCap {
            return existing
        }

        let dev = runtime.device
        let allocator: any MTL4CommandAllocator
        let commandBuffer: any MTL4CommandBuffer
        let argTable: any MTL4ArgumentTable
        let slotElemBuf: any MTLBuffer

        if let existing = asyncBatchSlots[slotIdx] {
            allocator = existing.allocator
            commandBuffer = existing.commandBuffer
            argTable = existing.argTable
            slotElemBuf = existing.elemBuffer
        } else {
            let argDesc = MTL4ArgumentTableDescriptor()
            argDesc.maxBufferBindCount = 6
            guard let alloc = dev.makeCommandAllocator(),
                  let cmd = dev.makeCommandBuffer(),
                  let tbl = try? dev.makeArgumentTable(descriptor: argDesc) else {
                return nil
            }
            if slotIdx == 0 {
                slotElemBuf = elemBuffer
            } else {
                let elemBytes = count * MemoryLayout<BEMElement3PtGPU>.stride
                guard let dup = dev.makeBuffer(bytes: elemBuffer.contents(), length: elemBytes, options: .storageModeShared) else {
                    return nil
                }
                slotElemBuf = dup
            }
            allocator = alloc
            commandBuffer = cmd
            argTable = tbl
        }

        let finalBCap = max(bCap, asyncBatchSlots[slotIdx]?.batchCap ?? 0)
        let finalECap = max(eCap, asyncBatchSlots[slotIdx]?.elemCap ?? 0)
        let diagBytes = finalBCap * count * MemoryLayout<SIMD2<Float32>>.stride
        let hdrBytes = MemoryLayout<BEMBatchHeaderGPU>.stride
        let itemsBytes = finalBCap * MemoryLayout<BEMBatchItemGPU>.stride
        let vecBytes = finalECap * MemoryLayout<SIMD2<Float32>>.stride
        let scratchBytes = (2 * finalECap * MemoryLayout<Float64>.stride + 63) & ~63

        var rawScratch: UnsafeMutableRawPointer? = nil
        guard Darwin.posix_memalign(&rawScratch, 64, scratchBytes) == 0,
              let validScratch = rawScratch else {
            return nil
        }

        guard let db = dev.makeBuffer(length: diagBytes, options: .storageModeShared),
              let hb = dev.makeBuffer(length: hdrBytes, options: .storageModeShared),
              let ib = dev.makeBuffer(length: itemsBytes, options: .storageModeShared),
              let xb = dev.makeBuffer(length: vecBytes, options: .storageModeShared),
              let yb = dev.makeBuffer(length: vecBytes, options: .storageModeShared),
              let res = try? runtime.makeResidencySet(
                  allocations: [slotElemBuf, db, hb, ib, xb, yb],
                  label: "MUTE.PSP.BEM.3D.AsyncBatchSlot\(slotIdx)"
              ) else {
            Darwin.free(validScratch)
            return nil
        }

        if let old = asyncBatchSlots[slotIdx]?.yConvertScratch {
            Darwin.free(old)
        }

        argTable.setAddress(slotElemBuf.gpuAddress, index: 0)
        argTable.setAddress(db.gpuAddress, index: 1)
        argTable.setAddress(xb.gpuAddress, index: 2)
        argTable.setAddress(yb.gpuAddress, index: 3)
        argTable.setAddress(hb.gpuAddress, index: 4)
        argTable.setAddress(ib.gpuAddress, index: 5)

        let built = BatchPipelineSlot(
            allocator: allocator,
            commandBuffer: commandBuffer,
            argTable: argTable,
            elemBuffer: slotElemBuf,
            diagBuffer: db,
            headerBuffer: hb,
            itemsBuffer: ib,
            xBuffer: xb,
            yBuffer: yb,
            residencySet: res,
            yConvertScratch: validScratch.assumingMemoryBound(to: Float64.self),
            batchCap: finalBCap,
            elemCap: finalECap
        )
        asyncBatchSlots[slotIdx] = built
        return built
    }

    func prepareBatchSlot(_ slotIdx: Int,
                          sharedHybridRadiiSq: UnsafeBufferPointer<Float32>?,
                          standaloneAllPairs: Bool,
                          diagonals: UnsafeBufferPointer<Complex128>,
                          specs: Array<BatchSpec>,
                          columns: Int) -> Bool {
        let batchCount = specs.count
        let diagComplexCount = batchCount * count
        let totalElems = batchCount * columns * count
        guard batchCount > 0, columns > 0, diagonals.count >= diagComplexCount, let diagBase = diagonals.baseAddress else {
            return false
        }
        return lock.withLock { _ in
            guard let slot = ensureAsyncBatchSlot(index: slotIdx, batchCount: batchCount, elementsNeeded: totalElems) else {
                return false
            }
            let elemPtr = slot.elemBuffer.contents().assumingMemoryBound(to: BEMElement3PtGPU.self)
            if standaloneAllPairs {
                for i in 0..<count { elemPtr[i].v1_rsq.w = -1.0 }
            } else if let rSq = sharedHybridRadiiSq, rSq.count >= count {
                for i in 0..<count { elemPtr[i].v1_rsq.w = rSq[i] }
            }

            let dDstF32 = slot.diagBuffer.contents().assumingMemoryBound(to: Float32.self)
            diagBase.withMemoryRebound(to: Float64.self, capacity: 2 * diagComplexCount) { diagF64 in
                Float32.Copy(x: diagF64, inc: 1, y: dDstF32, inc: 1, length: 2 * diagComplexCount)
            }

            let iDst = slot.itemsBuffer.contents().assumingMemoryBound(to: BEMBatchItemGPU.self)
            let strideElems = UInt32(columns * count)
            for b in 0..<batchCount {
                let s = specs[b]
                let kOver2Pi = s.wavenumber.real / (2.0 * .pi)
                let kHi = Float32(kOver2Pi)
                let kLo = Float32(kOver2Pi - Float64(kHi))
                let off = UInt32(b) * strideElems
                iDst[b] = BEMBatchItemGPU(
                    k_re: Float32(s.wavenumber.real),
                    k_im: Float32(s.wavenumber.imag),
                    k_over_2pi_hi: kHi,
                    k_over_2pi_lo: kLo,
                    paramA: SIMD2(Float32(s.paramA.real), Float32(s.paramA.imag)),
                    paramB: SIMD2(Float32(s.paramB.real), Float32(s.paramB.imag)),
                    flags: s.flags,
                    activeCols: UInt32(columns),
                    xOffset: off,
                    yOffset: off
                )
            }
            return true
        }
    }

    /// Asynchronously encode and commit a batched matvec on `slotIdx` without waiting, returning its `MTLSharedEvent` ticket.
    func submitBatchSlot(_ slotIdx: Int,
                         isDirect: Bool,
                         includeDiag: Bool,
                         batchCount: Int,
                         columns: Int,
                         activeMask: UnsafeBufferPointer<Bool>,
                         x: UnsafePointer<Complex128>) -> (ticket: UInt64, anyActive: Bool)? {
        guard batchCount > 0, columns > 0, activeMask.count >= batchCount else { return nil }
        return lock.withLock { _ in
            guard slotIdx >= 0, slotIdx < asyncBatchSlots.count, let slot = asyncBatchSlots[slotIdx] else {
                return nil
            }
            let stridePerBatch = columns * count
            let xDstF32 = slot.xBuffer.contents().assumingMemoryBound(to: Float32.self)
            let iDst = slot.itemsBuffer.contents().assumingMemoryBound(to: BEMBatchItemGPU.self)
            var anyActive = false
            for b in 0..<batchCount {
                if activeMask[b] {
                    anyActive = true
                    iDst[b].activeCols = UInt32(columns)
                    let base = b * stridePerBatch
                    x.advanced(by: base).withMemoryRebound(to: Float64.self, capacity: 2 * stridePerBatch) { srcF64 in
                        Float32.Copy(x: srcF64, inc: 1, y: xDstF32.advanced(by: 2 * base), inc: 1, length: 2 * stridePerBatch)
                    }
                } else {
                    iDst[b].activeCols = 0
                }
            }
            if !anyActive {
                return (ticket: 0, anyActive: false)
            }

            let pipeline = isDirect ? pipelines.directBatch : pipelines.indirectBatch
            let tileSize = isDirect ? pipelines.tileSizeDirectBatch : pipelines.tileSizeIndirectBatch
            let hdr = BEMBatchHeaderGPU(
                count: UInt32(count),
                maxNrhs: UInt32(columns),
                batchCount: UInt32(batchCount),
                tileSize: UInt32(tileSize),
                includeDiag: includeDiag ? 1 : 0
            )
            slot.headerBuffer.contents().storeBytes(of: hdr, as: BEMBatchHeaderGPU.self)

            slot.allocator.reset()
            slot.commandBuffer.beginCommandBuffer(allocator: slot.allocator)
            slot.commandBuffer.useResidencySet(sceneResidencySet)
            slot.commandBuffer.useResidencySet(slot.residencySet)

            guard let enc = slot.commandBuffer.makeComputeCommandEncoder() else {
                slot.commandBuffer.endCommandBuffer()
                return nil
            }
            enc.setComputePipelineState(pipeline)
            enc.setArgumentTable(slot.argTable)
            enc.setThreadgroupMemoryLength(tileSize * MemoryLayout<BEMTile3PtGPU>.stride, index: 0)

            let groupsX = (count + tileSize - 1) / tileSize
            enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: groupsX, height: columns, depth: batchCount),
                                     threadsPerThreadgroup: MTLSize(width: tileSize, height: 1, depth: 1))
            enc.endEncoding()
            slot.commandBuffer.endCommandBuffer()

            eventValue &+= 1
            let ticket = eventValue
            let cmd = slot.commandBuffer
            let evt = sharedEvent
            runtime.withQueue { q in
                q.commit([cmd])
                q.signalEvent(evt, value: ticket)
            }
            return (ticket: ticket, anyActive: true)
        }
    }

    /// Wait for `ticket` on `slotIdx` and convert/accumulate its `fp32` GPU output into `y` (`fp64`).
    func completeBatchSlot(_ slotIdx: Int,
                           ticket: UInt64,
                           anyActive: Bool,
                           accumulate: Bool,
                           batchCount: Int,
                           columns: Int,
                           activeMask: UnsafeBufferPointer<Bool>,
                           y: UnsafeMutablePointer<Complex128>) -> Bool {
        guard anyActive else { return true }
        guard sharedEvent.wait(untilSignaledValue: ticket, timeoutMS: 30_000) else {
            return false
        }
        let slotOpt: BatchPipelineSlot? = lock.withLock { _ in
            (slotIdx >= 0 && slotIdx < asyncBatchSlots.count) ? asyncBatchSlots[slotIdx] : nil
        }
        guard let slot = slotOpt else { return false }

        let stridePerBatch = columns * count
        let ySrcF32 = slot.yBuffer.contents().assumingMemoryBound(to: Float32.self)
        let scratchF64 = slot.yConvertScratch
        for b in 0..<batchCount where activeMask[b] {
            let base = b * stridePerBatch
            let srcF32 = ySrcF32.advanced(by: 2 * base)
            y.advanced(by: base).withMemoryRebound(to: Float64.self, capacity: 2 * stridePerBatch) { dstF64 in
                if accumulate {
                    let scratchBase = scratchF64.advanced(by: 2 * base)
                    Float64.Copy(x: srcF32, inc: 1, y: scratchBase, inc: 1, length: 2 * stridePerBatch)
                    vDSP_vaddD(dstF64, 1, scratchBase, 1, dstF64, 1, vDSP_Length(2 * stridePerBatch))
                } else {
                    Float64.Copy(x: srcF32, inc: 1, y: dstF64, inc: 1, length: 2 * stridePerBatch)
                }
            }
        }
        return true
    }

    func waitForTicket(_ ticket: UInt64) {
        if ticket > 0 {
            _ = sharedEvent.wait(untilSignaledValue: ticket, timeoutMS: 30_000)
        }
    }

    func encodeMatvec(with commandBuffer: any MTL4CommandBuffer,
                      includeDiag: Bool,
                      x: Array<Complex128>,
                      cpuNearContribution: Array<Complex128>?) -> BEM.EncodedMatvec3D? {
        guard x.count == count, count > 0 else { return nil }
        let device = runtime.device
        let byteLen = count * MemoryLayout<SIMD2<Float32>>.stride

        let (pipeline, varParams) = makeDispatchInfo(includeDiag: includeDiag, columns: 1)
        var paramsCopy = varParams

        let argDesc = MTL4ArgumentTableDescriptor()
        argDesc.maxBufferBindCount = 5
        guard let xb = device.makeBuffer(length: byteLen, options: .storageModeShared),
              let yb = device.makeBuffer(length: byteLen, options: .storageModeShared),
              let pb = device.makeBuffer(bytes: &paramsCopy, length: MemoryLayout<BEMParamsGPU>.stride, options: .storageModeShared),
              let table = try? device.makeArgumentTable(descriptor: argDesc),
              let passRes = try? runtime.makeResidencySet(allocations: [xb, yb, pb], label: "MUTE.PSP.BEM.3D.Pass") else {
            return nil
        }

        let xDstF32 = xb.contents().assumingMemoryBound(to: Float32.self)
        x.withUnsafeBufferPointer { xBuf in
            xBuf.baseAddress!.withMemoryRebound(to: Float64.self, capacity: 2 * count) { xF64 in
                Float32.Copy(x: xF64, inc: 1, y: xDstF32, inc: 1, length: 2 * count)
            }
        }

        table.setAddress(elemBuffer.gpuAddress, index: 0)
        table.setAddress(diagBuffer.gpuAddress, index: 1)
        table.setAddress(xb.gpuAddress, index: 2)
        table.setAddress(yb.gpuAddress, index: 3)
        table.setAddress(pb.gpuAddress, index: 4)

        commandBuffer.useResidencySet(sceneResidencySet)
        commandBuffer.useResidencySet(passRes)

        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return nil }
        enc.setComputePipelineState(pipeline)
        enc.setArgumentTable(table)
        enc.setThreadgroupMemoryLength(activeTileSize * MemoryLayout<BEMTile3PtGPU>.stride, index: 0)
        let groupsX = (count + activeTileSize - 1) / activeTileSize
        enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: groupsX, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: activeTileSize, height: 1, depth: 1))
        enc.endEncoding()

        return BEM.EncodedMatvec3D(count: count,
                                   xBuffer: xb,
                                   yBuffer: yb,
                                   paramsBuffer: pb,
                                   argumentTable: table,
                                   passResidencySet: passRes,
                                   cpuNearContribution: cpuNearContribution)
    }

    func prepareBatch(sharedHybridRadiiSq: UnsafeBufferPointer<Float32>?,
                      standaloneAllPairs: Bool,
                      diagonals: UnsafeBufferPointer<Complex128>,
                      specs: Array<BatchSpec>,
                      columns: Int) -> Bool {
        let batchCount = specs.count
        let diagComplexCount = batchCount * count
        guard batchCount > 0, columns > 0, diagonals.count >= diagComplexCount, let diagBase = diagonals.baseAddress else {
            return false
        }
        return lock.withLock { _ in
            guard let (dBuf, _, iBuf, _) = ensureBatchBuffers(batchCount: batchCount) else { return false }

            let elemPtr = elemBuffer.contents().assumingMemoryBound(to: BEMElement3PtGPU.self)
            if standaloneAllPairs {
                for i in 0..<count { elemPtr[i].v1_rsq.w = -1.0 }
            } else if let rSq = sharedHybridRadiiSq, rSq.count >= count {
                for i in 0..<count { elemPtr[i].v1_rsq.w = rSq[i] }
            }

            let dDstF32 = dBuf.contents().assumingMemoryBound(to: Float32.self)
            diagBase.withMemoryRebound(to: Float64.self, capacity: 2 * diagComplexCount) { diagF64 in
                Float32.Copy(x: diagF64, inc: 1, y: dDstF32, inc: 1, length: 2 * diagComplexCount)
            }

            let iDst = iBuf.contents().assumingMemoryBound(to: BEMBatchItemGPU.self)
            let strideElems = UInt32(columns * count)
            for b in 0..<batchCount {
                let s = specs[b]
                let kOver2Pi = s.wavenumber.real / (2.0 * .pi)
                let kHi = Float32(kOver2Pi)
                let kLo = Float32(kOver2Pi - Float64(kHi))
                let off = UInt32(b) * strideElems
                iDst[b] = BEMBatchItemGPU(
                    k_re: Float32(s.wavenumber.real),
                    k_im: Float32(s.wavenumber.imag),
                    k_over_2pi_hi: kHi,
                    k_over_2pi_lo: kLo,
                    paramA: SIMD2(Float32(s.paramA.real), Float32(s.paramA.imag)),
                    paramB: SIMD2(Float32(s.paramB.real), Float32(s.paramB.imag)),
                    flags: s.flags,
                    activeCols: UInt32(columns),
                    xOffset: off,
                    yOffset: off
                )
            }
            return true
        }
    }

    /// Execute a single `MTL4CommandBuffer` dispatching a 3D threadgroup grid `(groupsX, columns, batchCount)`
    /// across `batchCount` wavenumbers simultaneously, overlapping CPU near-field CSR evaluation.
    func matvecBatch(isDirect: Bool,
                     includeDiag: Bool,
                     accumulate: Bool,
                     batchCount: Int,
                     columns: Int,
                     activeMask: UnsafeBufferPointer<Bool>,
                     x: UnsafePointer<Complex128>,
                     y: UnsafeMutablePointer<Complex128>,
                     concurrentCPUWork: (() -> Void)? = nil) -> Bool {
        guard batchCount > 0, columns > 0, activeMask.count >= batchCount else { return false }
        return lock.withLock { _ in
            let stridePerBatch = columns * count
            let total = batchCount * stridePerBatch
            guard let (xBuf, yBuf, scratchRes, scratchF64) = ensureScratchBuffers(elements: total),
                  let (dBuf, hBuf, iBuf, batchRes) = ensureBatchBuffers(batchCount: batchCount) else {
                return false
            }

            let xDstF32 = xBuf.contents().assumingMemoryBound(to: Float32.self)
            let iDst = iBuf.contents().assumingMemoryBound(to: BEMBatchItemGPU.self)
            var anyActive = false
            for b in 0..<batchCount {
                if activeMask[b] {
                    anyActive = true
                    iDst[b].activeCols = UInt32(columns)
                    let base = b * stridePerBatch
                    x.advanced(by: base).withMemoryRebound(to: Float64.self, capacity: 2 * stridePerBatch) { srcF64 in
                        Float32.Copy(x: srcF64, inc: 1, y: xDstF32.advanced(by: 2 * base), inc: 1, length: 2 * stridePerBatch)
                    }
                } else {
                    iDst[b].activeCols = 0
                }
            }
            if !anyActive { return true }

            let pipeline = isDirect ? pipelines.directBatch : pipelines.indirectBatch
            let tileSize = isDirect ? pipelines.tileSizeDirectBatch : pipelines.tileSizeIndirectBatch
            let hdr = BEMBatchHeaderGPU(
                count: UInt32(count),
                maxNrhs: UInt32(columns),
                batchCount: UInt32(batchCount),
                tileSize: UInt32(tileSize),
                includeDiag: includeDiag ? 1 : 0
            )
            hBuf.contents().storeBytes(of: hdr, as: BEMBatchHeaderGPU.self)

            argTable.setAddress(elemBuffer.gpuAddress, index: 0)
            argTable.setAddress(dBuf.gpuAddress, index: 1)
            argTable.setAddress(xBuf.gpuAddress, index: 2)
            argTable.setAddress(yBuf.gpuAddress, index: 3)
            argTable.setAddress(hBuf.gpuAddress, index: 4)
            argTable.setAddress(iBuf.gpuAddress, index: 5)

            allocator.reset()
            commandBuffer.beginCommandBuffer(allocator: allocator)
            commandBuffer.useResidencySet(sceneResidencySet)
            commandBuffer.useResidencySet(scratchRes)
            commandBuffer.useResidencySet(batchRes)

            guard let enc = commandBuffer.makeComputeCommandEncoder() else {
                commandBuffer.endCommandBuffer()
                return false
            }
            enc.setComputePipelineState(pipeline)
            enc.setArgumentTable(argTable)
            enc.setThreadgroupMemoryLength(tileSize * MemoryLayout<BEMTile3PtGPU>.stride, index: 0)

            let groupsX = (count + tileSize - 1) / tileSize
            enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: groupsX, height: columns, depth: batchCount),
                                     threadsPerThreadgroup: MTLSize(width: tileSize, height: 1, depth: 1))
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
            for b in 0..<batchCount where activeMask[b] {
                let base = b * stridePerBatch
                let srcF32 = ySrcF32.advanced(by: 2 * base)
                y.advanced(by: base).withMemoryRebound(to: Float64.self, capacity: 2 * stridePerBatch) { dstF64 in
                    if shouldAdd {
                        let scratchBase = scratchF64.advanced(by: 2 * base)
                        Float64.Copy(x: srcF32, inc: 1, y: scratchBase, inc: 1, length: 2 * stridePerBatch)
                        vDSP_vaddD(dstF64, 1, scratchBase, 1, dstF64, 1, vDSP_Length(2 * stridePerBatch))
                    } else {
                        Float64.Copy(x: srcF32, inc: 1, y: dstF64, inc: 1, length: 2 * stridePerBatch)
                    }
                }
            }
            return true
        }
    }
}

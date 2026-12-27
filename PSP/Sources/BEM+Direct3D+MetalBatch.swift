//
//  BEM+Direct3D+MetalBatch.swift
//  MUTE — Caller-Scheduled Metal 4 Matvec Handle & 3D-Grid Multi-Wavenumber Batched GPU Dispatch
//         for `MetalBEM3DEngine`.
//
import Acoustica
import Foundation
import Metal
import Numerics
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
            let ySrc = yBuffer.contents().assumingMemoryBound(to: SIMD2<Float32>.self)
            var out = Array<Complex128>(repeating: .zero, count: count)
            if let near = cpuNearContribution {
                for i in 0..<count {
                    let g = ySrc[i]
                    out[i] = near[i] + Complex128(real: Float64(g.x), imag: Float64(g.y))
                }
            } else {
                for i in 0..<count {
                    let g = ySrc[i]
                    out[i] = Complex128(real: Float64(g.x), imag: Float64(g.y))
                }
            }
            return out
        }
    }
}

// MARK: - `MetalBEM3DEngine` Caller-Encoded & 3D-Grid Multi-Wavenumber Batched Execution

extension MetalBEM3DEngine {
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

    func encodeMatvec(with commandBuffer: any MTL4CommandBuffer,
                      includeDiag: Bool,
                      x: Array<Complex128>,
                      cpuNearContribution: Array<Complex128>?) -> BEM.EncodedMatvec3D? {
        guard x.count == count else { return nil }
        let device = runtime.device
        let byteLen = count * MemoryLayout<SIMD2<Float32>>.stride

        var xF32 = Array<SIMD2<Float32>>(repeating: .zero, count: count)
        for i in 0..<count {
            let z = x[i]
            xF32[i] = SIMD2<Float32>(Float32(z.real), Float32(z.imag))
        }

        let (pipeline, varParams) = makeDispatchInfo(includeDiag: includeDiag, columns: 1)
        var paramsCopy = varParams

        let argDesc = MTL4ArgumentTableDescriptor()
        argDesc.maxBufferBindCount = 5
        guard let xb = device.makeBuffer(bytes: xF32, length: byteLen, options: .storageModeShared),
              let yb = device.makeBuffer(length: byteLen, options: .storageModeShared),
              let pb = device.makeBuffer(bytes: &paramsCopy, length: MemoryLayout<BEMParamsGPU>.stride, options: .storageModeShared),
              let table = try? device.makeArgumentTable(descriptor: argDesc),
              let passRes = try? runtime.makeResidencySet(allocations: [xb, yb, pb], label: "MUTE.PSP.BEM.3D.Pass") else {
            return nil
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
        guard batchCount > 0, columns > 0, diagonals.count >= batchCount * count else { return false }
        lock.lock()
        defer { lock.unlock() }

        guard let (dBuf, _, iBuf, _) = ensureBatchBuffers(batchCount: batchCount) else { return false }

        let elemPtr = elemBuffer.contents().assumingMemoryBound(to: BEMElement3PtGPU.self)
        if standaloneAllPairs {
            for i in 0..<count { elemPtr[i].v1_rsq.w = -1.0 }
        } else if let rSq = sharedHybridRadiiSq, rSq.count >= count {
            for i in 0..<count { elemPtr[i].v1_rsq.w = rSq[i] }
        }

        let dDst = dBuf.contents().assumingMemoryBound(to: SIMD2<Float32>.self)
        for idx in 0..<(batchCount * count) {
            let z = diagonals[idx]
            dDst[idx] = SIMD2<Float32>(Float32(z.real), Float32(z.imag))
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
        lock.lock()
        defer { lock.unlock() }

        let stridePerBatch = columns * count
        let total = batchCount * stridePerBatch
        guard let (xBuf, yBuf, scratchRes) = ensureScratchBuffers(elements: total),
              let (dBuf, hBuf, iBuf, batchRes) = ensureBatchBuffers(batchCount: batchCount) else {
            return false
        }

        let xDst = xBuf.contents().assumingMemoryBound(to: SIMD2<Float32>.self)
        let iDst = iBuf.contents().assumingMemoryBound(to: BEMBatchItemGPU.self)
        var anyActive = false
        for b in 0..<batchCount {
            if activeMask[b] {
                anyActive = true
                iDst[b].activeCols = UInt32(columns)
                let base = b * stridePerBatch
                for idx in 0..<stridePerBatch {
                    let z = x[base + idx]
                    xDst[base + idx] = SIMD2<Float32>(Float32(z.real), Float32(z.imag))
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

        let ySrc = yBuf.contents().assumingMemoryBound(to: SIMD2<Float32>.self)
        let shouldAdd = accumulate || (concurrentCPUWork != nil)
        for b in 0..<batchCount where activeMask[b] {
            let base = b * stridePerBatch
            if shouldAdd {
                for idx in 0..<stridePerBatch {
                    let g = ySrc[base + idx]
                    y[base + idx] = y[base + idx] + Complex128(real: Float64(g.x), imag: Float64(g.y))
                }
            } else {
                for idx in 0..<stridePerBatch {
                    let g = ySrc[base + idx]
                    y[base + idx] = Complex128(real: Float64(g.x), imag: Float64(g.y))
                }
            }
        }
        return true
    }
}

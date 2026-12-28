//
//  BEM+OpenScreenCQ+Metal.swift
//  MUTE — Metal 4 Batched Phase-Extracted 3D Panel CQ-BEM Krylov Solver
//         Uses precompiled `bem_open_screen_cq_batch_matvec` in `BEM3D.metal` (`Bundle.module` `default.metallib`),
//         `MTL4ArgumentTable`, `MTLResidencySet`, NEON `AltVec` (`Float32.Copy`/`Float64.Copy`),
//         `BatchedGMRES3D` with exact per-(bin, zone) oblique Hadamard Jacobi preconditioning,
//         and automatic fp64 residual verification / CPU fallback.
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
    var k_im_neg: Float32
    var _pad0: Float32 = 0
    var _pad1: Float32 = 0
    var _pad2: Float32 = 0
}

private struct OpenScreenCQBinGPU {
    var k_re: Float32
    var k_over_2pi_hi: Float32
    var k_over_2pi_lo: Float32
    var active: UInt32
}

private final class Metal4OpenScreenCQPipelineCache: @unchecked Sendable {
    static let shared = Metal4OpenScreenCQPipelineCache()

    struct Entry {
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

                // `TileOpenScreenGPU` is 5 * float4 = 80 bytes per panel tile slot.
                let tileElemBytes = 80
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

        cache.withLock { $0[key] = built }
        return built
    }
}

internal final class MetalOpenScreenCQEngine: @unchecked Sendable {
    private let runtime: Metal4Runtime
    private let pipeline: any MTLComputePipelineState
    private let tileSize: Int
    private let panelCount: Int
    private let sourceCount: Int
    private let kImagNegF32: Float32

    private let panelBuffer: any MTLBuffer
    private let sourceIncBuffer: any MTLBuffer
    private let diagBuffer: any MTLBuffer
    private let xBuffer: any MTLBuffer
    private let yBuffer: any MTLBuffer
    private let headerBuffer: any MTLBuffer
    private let binsBuffer: any MTLBuffer
    private let argumentTable: any MTL4ArgumentTable
    private let residencySet: any MTLResidencySet
    private let maxBatchBins: Int

    init?(plan: OpaquePointer,
          maxBatchBins: Int = 64,
          on queue: (any MTL4CommandQueue)?,
          serializer: Metal4QueueSerializer?,
          with compiler: (any MTL4Compiler)?) {
        let nPan = Int(psp_open_screen_cq_plan_panel_count(plan))
        let nSrc = Int(psp_open_screen_cq_plan_source_count(plan))
        let nAct = Int(psp_open_screen_cq_plan_active_bin_count(plan))
        guard nPan > 0, nSrc > 0, nAct > 0,
              let rt = Metal4Runtime.resolve(on: queue, serializer: serializer),
              let entry = Metal4OpenScreenCQPipelineCache.shared.entry(on: rt, with: compiler) else {
            return nil
        }

        let batchCap = max(1, min(maxBatchBins, nAct))
        let dev = rt.device
        let panelBytes = nPan * 16 * MemoryLayout<Float32>.stride
        let srcIncBytes = nSrc * nPan * 2 * MemoryLayout<Float32>.stride
        let vecBatchBytes = batchCap * nSrc * nPan * MemoryLayout<SIMD2<Float32>>.stride
        let hdrBytes = MemoryLayout<OpenScreenCQHeaderGPU>.stride
        let binsBytes = batchCap * MemoryLayout<OpenScreenCQBinGPU>.stride

        let argDesc = MTL4ArgumentTableDescriptor()
        argDesc.maxBufferBindCount = 7

        guard let pBuf = dev.makeBuffer(length: panelBytes, options: .storageModeShared),
              let sBuf = dev.makeBuffer(length: srcIncBytes, options: .storageModeShared),
              let dBuf = dev.makeBuffer(length: vecBatchBytes, options: .storageModeShared),
              let xBuf = dev.makeBuffer(length: vecBatchBytes, options: .storageModeShared),
              let yBuf = dev.makeBuffer(length: vecBatchBytes, options: .storageModeShared),
              let hBuf = dev.makeBuffer(length: hdrBytes, options: .storageModeShared),
              let bBuf = dev.makeBuffer(length: binsBytes, options: .storageModeShared),
              let table = try? dev.makeArgumentTable(descriptor: argDesc),
              let res = try? rt.makeResidencySet(
                  allocations: [pBuf, sBuf, dBuf, xBuf, yBuf, hBuf, bBuf],
                  label: "MUTE.PSP.BEM.OpenScreenCQ.Residency",
                  attachToQueue: true
              ) else {
            return nil
        }

        psp_open_screen_cq_plan_export_gpu_geometry(
            plan,
            pBuf.contents().assumingMemoryBound(to: Float32.self),
            sBuf.contents().assumingMemoryBound(to: Float32.self)
        )

        table.setAddress(pBuf.gpuAddress, index: 0)
        table.setAddress(sBuf.gpuAddress, index: 1)
        table.setAddress(dBuf.gpuAddress, index: 2)
        table.setAddress(xBuf.gpuAddress, index: 3)
        table.setAddress(yBuf.gpuAddress, index: 4)
        table.setAddress(hBuf.gpuAddress, index: 5)
        table.setAddress(bBuf.gpuAddress, index: 6)

        self.runtime = rt
        self.pipeline = entry.pipeline
        self.tileSize = entry.tileSize
        self.panelCount = nPan
        self.sourceCount = nSrc
        self.kImagNegF32 = Float32(psp_open_screen_cq_plan_k_imag_neg(plan))
        self.panelBuffer = pBuf
        self.sourceIncBuffer = sBuf
        self.diagBuffer = dBuf
        self.xBuffer = xBuf
        self.yBuffer = yBuf
        self.headerBuffer = hBuf
        self.binsBuffer = bBuf
        self.argumentTable = table
        self.residencySet = res
        self.maxBatchBins = batchCap
    }

    deinit {
        let res = residencySet
        runtime.withQueue { q in
            q.removeResidencySet(res)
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

        // Enforce at least 1e-6 Krylov tolerance so fp32 GMRES easily satisfies the 1e-5 fp64 certificate.
        var batchCfg = gmresConfig
        batchCfg.rtol = min(batchCfg.rtol, 1e-6)
        batchCfg.restart = min(max(16, batchCfg.restart), nPan)

        let maxSys = maxBatchBins * nSrc
        let maxVecElems = maxSys * nPan
        var diagF64 = Array<Complex128>(repeating: .zero, count: maxVecElems)
        var invDiagF64 = Array<Complex128>(repeating: .zero, count: maxVecElems)
        var hatRhsF64 = Array<Complex128>(repeating: .zero, count: maxVecElems)
        var eposF64 = Array<Complex128>(repeating: .zero, count: maxVecElems)

        let dDstF32 = diagBuffer.contents().assumingMemoryBound(to: Float32.self)
        let xDstF32 = xBuffer.contents().assumingMemoryBound(to: Float32.self)
        let ySrcF32 = yBuffer.contents().assumingMemoryBound(to: Float32.self)
        let hdrPtr  = headerBuffer.contents().assumingMemoryBound(to: OpenScreenCQHeaderGPU.self)
        let binsPtr = binsBuffer.contents().assumingMemoryBound(to: OpenScreenCQBinGPU.self)

        let twoPi = 2.0 * Float64.pi
        let groupsX = (nPan + tileSize - 1) / tileSize
        let tgMemBytes = tileSize * 80

        var offset = 0
        while offset < nAct {
            let batchBins = min(maxBatchBins, nAct - offset)
            let sysCount = batchBins * nSrc
            let vecElems = sysCount * nPan

            // 1) Precompute exact fp64 Hadamard diagonals, Jacobi inverse diagonals, scaled `hat_rhs`, and `epos`
            diagF64.withUnsafeMutableBufferPointer { dBuf in
                invDiagF64.withUnsafeMutableBufferPointer { invBuf in
                    hatRhsF64.withUnsafeMutableBufferPointer { rhsBuf in
                        eposF64.withUnsafeMutableBufferPointer { epBuf in
                            dBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { dC in
                                invBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { invC in
                                    rhsBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { rhsC in
                                        epBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: vecElems) { epC in
                                            psp_open_screen_cq_plan_prepare_scaled_batch(
                                                plan, Int32(offset), Int32(batchBins), dC, invC, rhsC, epC
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Copy `diagF64` -> `diagBuffer` via NEON `AltVec` (`vDSP_vdpsp`)
            diagF64.withUnsafeBufferPointer { dBuf in
                dBuf.baseAddress!.withMemoryRebound(to: Float64.self, capacity: 2 * vecElems) { dF64 in
                    Float32.Copy(x: dF64, inc: 1, y: dDstF32, inc: 1, length: 2 * vecElems)
                }
            }

            hdrPtr.pointee = OpenScreenCQHeaderGPU(
                panelCount: UInt32(nPan),
                sourceCount: UInt32(nSrc),
                batchBinCount: UInt32(batchBins),
                tileSize: UInt32(tileSize),
                k_im_neg: kImagNegF32
            )
            for bLoc in 0..<batchBins {
                let kr = kRealPtr[offset + bLoc]
                let k2pi = kr / twoPi
                let hi = Float32(k2pi)
                let lo = Float32(k2pi - Float64(hi))
                binsPtr[bLoc] = OpenScreenCQBinGPU(k_re: Float32(kr), k_over_2pi_hi: hi, k_over_2pi_lo: lo, active: 1)
            }

            // 2) Solve all `batchBins * nSrc` systems simultaneously on Metal 4 via Right-Jacobi `BatchedGMRES3D`
            let gpuHatMu: Array<Complex128>? = invDiagF64.withUnsafeBufferPointer { invAll in
                hatRhsF64.withUnsafeBufferPointer { rhsAll in
                    let invSlice = UnsafeBufferPointer(start: invAll.baseAddress!, count: vecElems)
                    let rhsSlice = UnsafeBufferPointer(start: rhsAll.baseAddress!, count: vecElems)
                    return try? BatchedGMRES3D.solveBatch(
                        count: nPan,
                        batchCount: sysCount,
                        rhsCount: 1,
                        config: batchCfg,
                        inverseDiagonals: invSlice,
                        rhs: rhsSlice
                    ) { activeSysMask, xPtr, yPtr in
                        for bLoc in 0..<batchBins {
                            var anyZoneActive = false
                            for z in 0..<nSrc where activeSysMask[bLoc * nSrc + z] {
                                anyZoneActive = true
                                break
                            }
                            binsPtr[bLoc].active = anyZoneActive ? 1 : 0
                        }

                        xPtr.withMemoryRebound(to: Float64.self, capacity: 2 * vecElems) { xF64 in
                            Float32.Copy(x: xF64, inc: 1, y: xDstF32, inc: 1, length: 2 * vecElems)
                        }

                        let ok = self.runtime.submitAndWait { cmdBuf in
                            guard let enc = cmdBuf.makeComputeCommandEncoder() else { return false }
                            enc.setComputePipelineState(self.pipeline)
                            enc.setArgumentTable(self.argumentTable)
                            enc.setThreadgroupMemoryLength(tgMemBytes, index: 0)
                            enc.dispatchThreadgroups(
                                threadgroupsPerGrid: MTLSize(width: groupsX, height: nSrc, depth: batchBins),
                                threadsPerThreadgroup: MTLSize(width: self.tileSize, height: 1, depth: 1)
                            )
                            enc.endEncoding()
                            return true
                        }

                        if ok {
                            yPtr.withMemoryRebound(to: Float64.self, capacity: 2 * vecElems) { yF64 in
                                Float64.Copy(x: ySrcF32, inc: 1, y: yF64, inc: 1, length: 2 * vecElems)
                            }
                        } else {
                            memset(yPtr, 0, vecElems * MemoryLayout<Complex128>.stride)
                        }
                    }
                }
            }

            // 3) Unscale `mu_tilde = epos * hat_mu` and verify fp64 residual on sentinel bins (< 1e-5 certificate; CPU fallback if needed)
            var batchNeedsCPUFallback = false
            if let hatMu = gpuHatMu, hatMu.count == vecElems {
                let dstBase = offset * nSrc * nPan
                for i in 0..<vecElems {
                    let prod = eposF64[i] * hatMu[i]
                    allMu[dstBase + i] = DSPDoubleComplex(real: prod.real, imag: prod.imag)
                }

                // Check sentinel bins (first, middle, last of batch) in exact fp64
                let sentinels: Set<Int> = [0, batchBins / 2, batchBins - 1]
                for sLoc in sentinels {
                    let aIdx = offset + sLoc
                    let binBase = aIdx * nSrc * nPan
                    let relRes = allMu.withUnsafeBufferPointer { muBuf in
                        psp_open_screen_cq_plan_verify_bin_residual(plan, Int32(aIdx), muBuf.baseAddress!.advanced(by: binBase))
                    }
                    if !(relRes.isFinite && relRes <= 1e-5) {
                        batchNeedsCPUFallback = true
                        break
                    }
                }
            } else {
                batchNeedsCPUFallback = true
            }

            if batchNeedsCPUFallback {
                let baseOffset = offset
                nonisolated(unsafe) let planRaw = plan
                allMu.withUnsafeMutableBufferPointer { muBuf in
                    nonisolated(unsafe) let muBase = muBuf.baseAddress.unsafelyUnwrapped
                    DispatchQueue.concurrentPerform(iterations: batchBins) { bLoc in
                        let aIdx = baseOffset + bLoc
                        _ = psp_open_screen_cq_plan_solve_bin_cpu(
                            planRaw,
                            Int32(aIdx),
                            muBase.advanced(by: aIdx * nSrc * nPan)
                        )
                    }
                }
            }

            offset += batchBins
        }

        return allMu
    }
}

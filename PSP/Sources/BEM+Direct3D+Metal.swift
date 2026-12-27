//
//  BEM+Direct3D+Metal.swift
//  MUTE — Metal 4 Device-Adaptive fp32 & Hybrid Operator Engine for 3D Direct & Indirect Helmholtz BEM
//         Uses `MTL4Compiler`, `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4CommandAllocator`,
//         `MTL4ArgumentTable`, `MTLResidencySet`, and `MTLSharedEvent`.
//
import Acoustica
import Foundation
import Metal
import Numerics
import simd

// MARK: - Device-Cached Metal 4 Pipeline Registry (Transient Compiler, Zero Steady-State Compiler Retention)

internal final class Metal4BEM3DPipelineCache: @unchecked Sendable {
    struct Pipelines {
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
    private let lock = NSLock()
    private var byDeviceID: Dictionary<UInt64, Pipelines> = [:]

    func pipelines(on runtime: Metal4Runtime, with compiler: (any MTL4Compiler)?) throws -> Pipelines {
        let key = runtime.device.registryID
        lock.lock()
        if let existing = byDeviceID[key] {
            lock.unlock()
            return existing
        }
        lock.unlock()

        let built: Pipelines = try runtime.withTransientCompiler(using: compiler, label: "MUTE.PSP.BEM.3D.Compiler") { comp in
            let compileOpts = MTLCompileOptions()
            compileOpts.mathMode = .safe

            let libDesc = MTL4LibraryDescriptor()
            libDesc.source = Self.mslSource
            libDesc.options = compileOpts
            libDesc.name = "MUTE.PSP.BEM.3D"

            let library = try comp.makeLibrary(descriptor: libDesc)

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
        lock.lock()
        byDeviceID[key] = built
        lock.unlock()
        return built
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

    private static let mslSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct ParamsGPU {
        float k_re;
        float k_im;
        float k_over_2pi_hi;
        float k_over_2pi_lo;
        float2 paramA;
        float2 paramB;
        uint count;
        uint nrhs;
        uint ldX;
        uint ldY;
        uint tileSize;
        uint includeDiag;
        uint flags;
        uint _pad;
    };

    struct BatchHeaderGPU {
        uint count;
        uint maxNrhs;
        uint batchCount;
        uint tileSize;
        uint includeDiag;
        uint _pad0;
        uint _pad1;
        uint _pad2;
    };

    struct BatchItemGPU {
        float k_re;
        float k_im;
        float k_over_2pi_hi;
        float k_over_2pi_lo;
        float2 paramA;
        float2 paramB;
        uint flags;
        uint activeCols;
        uint xOffset;
        uint yOffset;
    };

    struct Element3Pt {
        float4 v0_area;
        float4 v1_rsq;
        float4 v2_kind;
        float4 normal_are;
        float4 diam_aim;
    };

    struct Tile3Pt {
        float4 v0_area;
        float4 v1_rsq;
        float4 v2_kind;
        float4 normal_are;
        float4 diam_aim;
        float2 xval;
        float2 _pad;
    };

    constant float INV_4PI = 0.07957747154594767f;
    constant float TWO_PI  = 6.28318530717958648f;
    constant float DUN7_U[7] = { 0.33333334f, 0.79742699f, 0.10128651f, 0.10128651f, 0.05971587f, 0.47014206f, 0.47014206f };
    constant float DUN7_V[7] = { 0.33333334f, 0.10128651f, 0.79742699f, 0.10128651f, 0.47014206f, 0.05971587f, 0.47014206f };
    constant float DUN7_W[7] = { 0.22500000f, 0.12593918f, 0.12593918f, 0.12593918f, 0.13239415f, 0.13239415f, 0.13239415f };

    inline float2 cmul(float2 a, float2 b) {
        return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
    }

    inline float2 cfma(float2 a, float2 b, float2 acc) {
        return float2(fma(a.x, b.x, fma(-a.y, b.y, acc.x)),
                      fma(a.x, b.y, fma( a.y, b.x, acc.y)));
    }

    inline void bem_sincos(float r, float k2pi_hi, float k2pi_lo, thread float& s, thread float& c) {
        float turns = fma(k2pi_hi, r, k2pi_lo * r);
        float frac = turns - rint(turns);
        float phase = frac * TWO_PI;
        s = sincos(phase, c);
    }

    inline void eval_layers_3d(float k_re, float k_im, float k2pi_hi, float k2pi_lo,
                               float3 xi, float3 nxi, float3 yj, float3 nyj, float weight,
                               bool need_V, bool need_K, bool need_Kp, bool need_H,
                               thread float2& V, thread float2& K, thread float2& Kp, thread float2& H) {
        V = float2(0.0f); K = float2(0.0f); Kp = float2(0.0f); H = float2(0.0f);
        float3 d = xi - yj;
        float r2 = dot(d, d);
        if (r2 <= 1e-24f) return;
        float inv_r = rsqrt(r2);
        float r = r2 * inv_r;
        float inv_r2 = inv_r * inv_r;
        float z_re = k_re * r;
        float z_im = k_im * r;

        float sinz, cosz;
        bem_sincos(r, k2pi_hi, k2pi_lo, sinz, cosz);
        float damp = (k_im == 0.0f) ? 1.0f : exp(-z_im);
        float w_4pi_r = weight * INV_4PI * inv_r * damp;
        float2 G = float2(cosz * w_4pi_r, sinz * w_4pi_r);

        if (need_V) V = G;
        if (!(need_K || need_Kp || need_H)) return;

        float2 one_minus_iz = float2(1.0f + z_im, -z_re);
        float2 F = cmul(G, one_minus_iz) * inv_r2;
        float d_ny = (need_K || need_H) ? dot(d, nyj) : 0.0f;
        float d_nx = (need_Kp || need_H) ? dot(d, nxi) : 0.0f;
        if (need_K)  K  = F * d_ny;
        if (need_Kp) Kp = F * (-d_nx);
        if (need_H) {
            float nx_ny = dot(nxi, nyj);
            float geom = (d_nx * d_ny) * inv_r2;
            float2 c1 = one_minus_iz * nx_ny;
            float2 z = float2(z_re, z_im);
            float2 z2 = cmul(z, z);
            float2 poly = float2(3.0f + 3.0f * z_im - z2.x, -3.0f * z_re - z2.y);
            H = cmul(G, c1 - poly * geom) * inv_r2;
        }
    }

    inline float2 eval_point_direct(float k_re, float k_im, float k2pi_hi, float k2pi_lo,
                                    float2 beta, bool useBeta,
                                    float3 xi, float3 nxi, float3 yj, float3 nyj,
                                    float weight, uint col_bc_kind, float2 col_alpha) {
        bool need_V  = (col_bc_kind != 0u);
        bool need_K  = (col_bc_kind != 1u);
        bool need_Kp = useBeta && need_V;
        bool need_H  = useBeta && need_K;
        float2 V, K, Kp, H;
        eval_layers_3d(k_re, k_im, k2pi_hi, k2pi_lo, xi, nxi, yj, nyj, weight,
                       need_V, need_K, need_Kp, need_H, V, K, Kp, H);
        if (col_bc_kind == 0u) {
            return useBeta ? cfma(beta, H, K) : K;
        } else if (col_bc_kind == 1u) {
            float2 res = -V;
            return useBeta ? cfma(beta, -Kp, res) : res;
        } else {
            float2 Ap = useBeta ? cfma(beta, H, K) : K;
            float2 Aq = useBeta ? cfma(beta, -Kp, -V) : (-V);
            return cfma(col_alpha, Aq, Ap);
        }
    }

    inline float2 eval_point_indirect(float k_re, float k_im, float k2pi_hi, float k2pi_lo,
                                      float2 cV, float2 cK, bool useV, bool useK,
                                      float3 xi, float3 nxi, float3 yj, float3 nyj,
                                      float weight, uint row_bc_kind, float2 row_alpha) {
        bool need_p = (row_bc_kind != 0u);
        bool need_q = (row_bc_kind != 1u);
        float2 V, K, Kp, H;
        eval_layers_3d(k_re, k_im, k2pi_hi, k2pi_lo, xi, nxi, yj, nyj, weight,
                       useV && need_p, useK && need_p, useV && need_q, useK && need_q, V, K, Kp, H);
        if (row_bc_kind == 1u) {
            float2 res = float2(0.0f);
            if (useV) res = cfma(cV, V, res);
            if (useK) res = cfma(cK, K, res);
            return res;
        } else if (row_bc_kind == 0u) {
            float2 res = float2(0.0f);
            if (useV) res = cfma(cV, Kp, res);
            if (useK) res = cfma(cK, H, res);
            return res;
        } else {
            float2 pPart = float2(0.0f), qPart = float2(0.0f);
            if (useV) { pPart = cfma(cV, V, pPart); qPart = cfma(cV, Kp, qPart); }
            if (useK) { pPart = cfma(cK, K, pPart); qPart = cfma(cK, H, qPart); }
            return qPart - cmul(row_alpha, pPart);
        }
    }

    inline float2 run_direct_matvec_col(device const Element3Pt* elems,
                                        device const float2* diagPtr,
                                        device const float2* xCol,
                                        uint n, uint tileSize, bool includeDiag,
                                        float k_re, float k_im, float k2pi_hi, float k2pi_lo,
                                        float2 beta, uint flags,
                                        uint i, bool activeRow, uint tid,
                                        threadgroup Tile3Pt* tile) {
        float3 xi = float3(0.0f), nxi = float3(0.0f);
        if (activeRow) {
            Element3Pt ei = elems[i];
            xi  = (ei.v0_area.xyz + ei.v1_rsq.xyz + ei.v2_kind.xyz) * (1.0f / 3.0f);
            nxi = ei.normal_are.xyz;
        }
        float2 acc = (activeRow && includeDiag) ? cmul(diagPtr[i], xCol[i]) : float2(0.0f);
        const bool useBeta = ((flags & 1u) != 0u);
        const float kMagSq = k_re * k_re + k_im * k_im;

        for (uint base = 0u; base < n; base += tileSize) {
            uint jload = base + tid;
            if (jload < n) {
                Element3Pt e = elems[jload];
                tile[tid].v0_area = e.v0_area; tile[tid].v1_rsq = e.v1_rsq;
                tile[tid].v2_kind = e.v2_kind; tile[tid].normal_are = e.normal_are;
                tile[tid].diam_aim = e.diam_aim; tile[tid].xval = xCol[jload];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (activeRow) {
                uint limit = min(tileSize, n - base);
                for (uint t = 0u; t < limit; ++t) {
                    uint j = base + t;
                    if (j == i) continue;
                    Tile3Pt sj = tile[t];
                    float3 v0 = sj.v0_area.xyz, v1 = sj.v1_rsq.xyz, v2 = sj.v2_kind.xyz;
                    float3 cj = (v0 + v1 + v2) * (1.0f / 3.0f);
                    float3 dc = xi - cj;
                    float d2 = dot(dc, dc);
                    if (d2 <= sj.v1_rsq.w) continue;
                    uint bc_kind = uint(sj.v2_kind.w + 0.5f);
                    float2 alpha = float2(sj.normal_are.w, sj.diam_aim.y);
                    float3 nyj = sj.normal_are.xyz;
                    float area = sj.v0_area.w;
                    float2 aij;
                    if (includeDiag && d2 <= 2.25f * sj.diam_aim.x) {
                        float3 e1 = v1 - v0, e2 = v2 - v0;
                        aij = float2(0.0f);
                        for (uint g = 0u; g < 7u; ++g) {
                            aij += eval_point_direct(k_re, k_im, k2pi_hi, k2pi_lo, beta, useBeta, xi, nxi, v0 + e1 * DUN7_U[g] + e2 * DUN7_V[g], nyj, area * DUN7_W[g], bc_kind, alpha);
                        }
                    } else if (d2 > 12.25f * sj.diam_aim.x && (kMagSq * sj.diam_aim.x) < 0.02f) {
                        aij = eval_point_direct(k_re, k_im, k2pi_hi, k2pi_lo, beta, useBeta, xi, nxi, cj, nyj, area, bc_kind, alpha);
                    } else {
                        float w = area * (1.0f / 3.0f);
                        aij = eval_point_direct(k_re, k_im, k2pi_hi, k2pi_lo, beta, useBeta, xi, nxi, (4.0f * v0 + v1 + v2) * (1.0f / 6.0f), nyj, w, bc_kind, alpha)
                            + eval_point_direct(k_re, k_im, k2pi_hi, k2pi_lo, beta, useBeta, xi, nxi, (v0 + 4.0f * v1 + v2) * (1.0f / 6.0f), nyj, w, bc_kind, alpha)
                            + eval_point_direct(k_re, k_im, k2pi_hi, k2pi_lo, beta, useBeta, xi, nxi, (v0 + v1 + 4.0f * v2) * (1.0f / 6.0f), nyj, w, bc_kind, alpha);
                    }
                    acc = cfma(aij, sj.xval, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return acc;
    }

    inline float2 run_indirect_matvec_col(device const Element3Pt* elems,
                                          device const float2* diagPtr,
                                          device const float2* xCol,
                                          uint n, uint tileSize, bool includeDiag,
                                          float k_re, float k_im, float k2pi_hi, float k2pi_lo,
                                          float2 cV, float2 cK, uint flags,
                                          uint i, bool activeRow, uint tid,
                                          threadgroup Tile3Pt* tile) {
        float3 xi = float3(0.0f), nxi = float3(0.0f);
        uint row_bc_kind = 0u;
        float2 row_alpha = float2(0.0f);
        if (activeRow) {
            Element3Pt ei = elems[i];
            xi  = (ei.v0_area.xyz + ei.v1_rsq.xyz + ei.v2_kind.xyz) * (1.0f / 3.0f);
            nxi = ei.normal_are.xyz;
            row_bc_kind = uint(ei.v2_kind.w + 0.5f);
            row_alpha = float2(ei.normal_are.w, ei.diam_aim.y);
        }
        float2 acc = (activeRow && includeDiag) ? cmul(diagPtr[i], xCol[i]) : float2(0.0f);
        const bool useV = ((flags & 1u) != 0u);
        const bool useK = ((flags & 2u) != 0u);
        const float kMagSq = k_re * k_re + k_im * k_im;

        for (uint base = 0u; base < n; base += tileSize) {
            uint jload = base + tid;
            if (jload < n) {
                Element3Pt e = elems[jload];
                tile[tid].v0_area = e.v0_area; tile[tid].v1_rsq = e.v1_rsq;
                tile[tid].v2_kind = e.v2_kind; tile[tid].normal_are = e.normal_are;
                tile[tid].diam_aim = e.diam_aim; tile[tid].xval = xCol[jload];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (activeRow) {
                uint limit = min(tileSize, n - base);
                for (uint t = 0u; t < limit; ++t) {
                    uint j = base + t;
                    if (j == i) continue;
                    Tile3Pt sj = tile[t];
                    float3 v0 = sj.v0_area.xyz, v1 = sj.v1_rsq.xyz, v2 = sj.v2_kind.xyz;
                    float3 cj = (v0 + v1 + v2) * (1.0f / 3.0f);
                    float3 dc = xi - cj;
                    float d2 = dot(dc, dc);
                    if (d2 <= sj.v1_rsq.w) continue;
                    float3 nyj = sj.normal_are.xyz;
                    float area = sj.v0_area.w;
                    float2 aij;
                    if (includeDiag && d2 <= 2.25f * sj.diam_aim.x) {
                        float3 e1 = v1 - v0, e2 = v2 - v0;
                        aij = float2(0.0f);
                        for (uint g = 0u; g < 7u; ++g) {
                            aij += eval_point_indirect(k_re, k_im, k2pi_hi, k2pi_lo, cV, cK, useV, useK, xi, nxi, v0 + e1 * DUN7_U[g] + e2 * DUN7_V[g], nyj, area * DUN7_W[g], row_bc_kind, row_alpha);
                        }
                    } else if (d2 > 12.25f * sj.diam_aim.x && (kMagSq * sj.diam_aim.x) < 0.02f) {
                        aij = eval_point_indirect(k_re, k_im, k2pi_hi, k2pi_lo, cV, cK, useV, useK, xi, nxi, cj, nyj, area, row_bc_kind, row_alpha);
                    } else {
                        float w = area * (1.0f / 3.0f);
                        aij = eval_point_indirect(k_re, k_im, k2pi_hi, k2pi_lo, cV, cK, useV, useK, xi, nxi, (4.0f * v0 + v1 + v2) * (1.0f / 6.0f), nyj, w, row_bc_kind, row_alpha)
                            + eval_point_indirect(k_re, k_im, k2pi_hi, k2pi_lo, cV, cK, useV, useK, xi, nxi, (v0 + 4.0f * v1 + v2) * (1.0f / 6.0f), nyj, w, row_bc_kind, row_alpha)
                            + eval_point_indirect(k_re, k_im, k2pi_hi, k2pi_lo, cV, cK, useV, useK, xi, nxi, (v0 + v1 + 4.0f * v2) * (1.0f / 6.0f), nyj, w, row_bc_kind, row_alpha);
                    }
                    acc = cfma(aij, sj.xval, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return acc;
    }

    kernel void direct_bem_3d_matvec_3pt(device const Element3Pt* elems [[buffer(0)]],
                                         device const float2* diag      [[buffer(1)]],
                                         device const float2* X         [[buffer(2)]],
                                         device float2* Y               [[buffer(3)]],
                                         constant ParamsGPU& p          [[buffer(4)]],
                                         threadgroup Tile3Pt* tile      [[threadgroup(0)]],
                                         uint2 tgid                     [[threadgroup_position_in_grid]],
                                         uint tid                       [[thread_index_in_threadgroup]]) {
        const uint col = tgid.y;
        if (col >= p.nrhs) return;
        const uint i = tgid.x * p.tileSize + tid;
        const bool activeRow = (i < p.count);
        float2 acc = run_direct_matvec_col(elems, diag, X + col * p.ldX, p.count, p.tileSize, p.includeDiag != 0u,
                                           p.k_re, p.k_im, p.k_over_2pi_hi, p.k_over_2pi_lo, p.paramA, p.flags, i, activeRow, tid, tile);
        if (activeRow) Y[col * p.ldY + i] = acc;
    }

    kernel void indirect_bem_3d_matvec_3pt(device const Element3Pt* elems [[buffer(0)]],
                                           device const float2* diag      [[buffer(1)]],
                                           device const float2* X         [[buffer(2)]],
                                           device float2* Y               [[buffer(3)]],
                                           constant ParamsGPU& p          [[buffer(4)]],
                                           threadgroup Tile3Pt* tile      [[threadgroup(0)]],
                                           uint2 tgid                     [[threadgroup_position_in_grid]],
                                           uint tid                       [[thread_index_in_threadgroup]]) {
        const uint col = tgid.y;
        if (col >= p.nrhs) return;
        const uint i = tgid.x * p.tileSize + tid;
        const bool activeRow = (i < p.count);
        float2 acc = run_indirect_matvec_col(elems, diag, X + col * p.ldX, p.count, p.tileSize, p.includeDiag != 0u,
                                             p.k_re, p.k_im, p.k_over_2pi_hi, p.k_over_2pi_lo, p.paramA, p.paramB, p.flags, i, activeRow, tid, tile);
        if (activeRow) Y[col * p.ldY + i] = acc;
    }

    kernel void direct_bem_3d_matvec_batch(device const Element3Pt* elems    [[buffer(0)]],
                                           device const float2* diagBatch    [[buffer(1)]],
                                           device const float2* X            [[buffer(2)]],
                                           device float2* Y                  [[buffer(3)]],
                                           constant BatchHeaderGPU& hdr      [[buffer(4)]],
                                           constant BatchItemGPU* items      [[buffer(5)]],
                                           threadgroup Tile3Pt* tile         [[threadgroup(0)]],
                                           uint3 tgid                        [[threadgroup_position_in_grid]],
                                           uint tid                          [[thread_index_in_threadgroup]]) {
        const uint b = tgid.z;
        if (b >= hdr.batchCount) return;
        const BatchItemGPU item = items[b];
        const uint col = tgid.y;
        if (col >= item.activeCols) return;
        const uint n = hdr.count;
        const uint i = tgid.x * hdr.tileSize + tid;
        const bool activeRow = (i < n);
        float2 acc = run_direct_matvec_col(elems, diagBatch + b * n, X + item.xOffset + col * n, n, hdr.tileSize, hdr.includeDiag != 0u,
                                           item.k_re, item.k_im, item.k_over_2pi_hi, item.k_over_2pi_lo, item.paramA, item.flags, i, activeRow, tid, tile);
        if (activeRow) Y[item.yOffset + col * n + i] = acc;
    }

    kernel void indirect_bem_3d_matvec_batch(device const Element3Pt* elems    [[buffer(0)]],
                                             device const float2* diagBatch    [[buffer(1)]],
                                             device const float2* X            [[buffer(2)]],
                                             device float2* Y                  [[buffer(3)]],
                                             constant BatchHeaderGPU& hdr      [[buffer(4)]],
                                             constant BatchItemGPU* items      [[buffer(5)]],
                                             threadgroup Tile3Pt* tile         [[threadgroup(0)]],
                                             uint3 tgid                        [[threadgroup_position_in_grid]],
                                             uint tid                          [[thread_index_in_threadgroup]]) {
        const uint b = tgid.z;
        if (b >= hdr.batchCount) return;
        const BatchItemGPU item = items[b];
        const uint col = tgid.y;
        if (col >= item.activeCols) return;
        const uint n = hdr.count;
        const uint i = tgid.x * hdr.tileSize + tid;
        const bool activeRow = (i < n);
        float2 acc = run_indirect_matvec_col(elems, diagBatch + b * n, X + item.xOffset + col * n, n, hdr.tileSize, hdr.includeDiag != 0u,
                                             item.k_re, item.k_im, item.k_over_2pi_hi, item.k_over_2pi_lo, item.paramA, item.paramB, item.flags, i, activeRow, tid, tile);
        if (activeRow) Y[item.yOffset + col * n + i] = acc;
    }
    """
}

// MARK: - GPU Struct Layouts (Exact Match with MSL)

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

    internal let lock = NSLock()
    internal let allocator: any MTL4CommandAllocator
    internal let commandBuffer: any MTL4CommandBuffer
    internal let sharedEvent: any MTLSharedEvent
    internal let argTable: any MTL4ArgumentTable
    internal let paramsBuffer: any MTLBuffer
    internal var eventValue: UInt64 = 0
    internal var xBuffer: (any MTLBuffer)?
    internal var yBuffer: (any MTLBuffer)?
    internal var scratchResidencySet: (any MTLResidencySet)?
    internal var scratchCapacity: Int = 0

    internal var batchDiagBuffer: (any MTLBuffer)?
    internal var batchHeaderBuffer: (any MTLBuffer)?
    internal var batchItemsBuffer: (any MTLBuffer)?
    internal var batchResidencySet: (any MTLResidencySet)?
    internal var batchCapacity: Int = 0

    let activeTileSize: Int

    init?(mode: Mode,
          elements: Array<PSPDirectBEMElement3D>,
          diagonal: Array<Complex128>,
          params: PSPDirectBEMParams,
          standaloneAllPairs: Bool,
          on queue: (any MTL4CommandQueue)? = nil,
          serializer: Metal4QueueSerializer? = nil,
          with compiler: (any MTL4Compiler)? = nil) {
        guard !elements.isEmpty,
              let rt = Metal4Runtime.resolve(on: queue, serializer: serializer, device: compiler?.device),
              let pipelines = try? Metal4BEM3DPipelineCache.shared.pipelines(on: rt, with: compiler) else {
            return nil
        }

        let device = rt.device
        self.runtime = rt
        self.pipelines = pipelines
        self.mode = mode
        self.count = elements.count
        self.k = Complex128(real: params.wavenumber.re, imag: params.wavenumber.im)
        switch mode {
        case .direct:   self.activeTileSize = pipelines.tileSizeDirect
        case .indirect: self.activeTileSize = pipelines.tileSizeIndirect
        }

        let center = params.mesh_center
        var host = Array<BEMElement3PtGPU>()
        host.reserveCapacity(count)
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

        let diagF32 = diagonal.map { SIMD2<Float32>(Float32($0.real), Float32($0.imag)) }
        guard let dBuf = diagF32.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
        }) else { return nil }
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
                                                      attachToQueue: true) else {
            return nil
        }

        self.allocator = alloc
        self.commandBuffer = cmd
        self.sharedEvent = evt
        self.argTable = table
        self.paramsBuffer = pBuf
        self.sceneResidencySet = sceneRes
    }

    func rebind(mode newMode: Mode,
                elements: Array<PSPDirectBEMElement3D>,
                diagonal: Array<Complex128>,
                wavenumber: Complex128,
                standaloneAllPairs: Bool) {
        precondition(elements.count == count && diagonal.count == count)
        lock.lock()
        defer { lock.unlock() }
        self.mode = newMode
        self.k = wavenumber
        let elemPtr = elemBuffer.contents().assumingMemoryBound(to: BEMElement3PtGPU.self)
        for i in 0..<count {
            elemPtr[i].v1_rsq.w = standaloneAllPairs ? -1.0 : elements[i].r_hybrid_sq_f32
        }
        let diagPtr = diagBuffer.contents().assumingMemoryBound(to: SIMD2<Float32>.self)
        for i in 0..<count {
            let d = diagonal[i]
            diagPtr[i] = SIMD2<Float32>(Float32(d.real), Float32(d.imag))
        }
    }

    internal func ensureScratchBuffers(elements needed: Int) -> (any MTLBuffer, any MTLBuffer, any MTLResidencySet)? {
        if needed > scratchCapacity || xBuffer == nil || yBuffer == nil || scratchResidencySet == nil {
            let byteLen = max(1, needed) * MemoryLayout<SIMD2<Float32>>.stride
            guard let xb = runtime.device.makeBuffer(length: byteLen, options: .storageModeShared),
                  let yb = runtime.device.makeBuffer(length: byteLen, options: .storageModeShared),
                  let res = try? runtime.makeResidencySet(allocations: [xb, yb], label: "MUTE.PSP.BEM.3D.Scratch") else {
                return nil
            }
            xBuffer = xb
            yBuffer = yb
            scratchResidencySet = res
            scratchCapacity = needed
        }
        return (xBuffer!, yBuffer!, scratchResidencySet!)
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
        lock.lock()
        defer { lock.unlock() }

        let total = count * columns
        guard let (xBuf, yBuf, scratchRes) = ensureScratchBuffers(elements: total) else { return false }

        let xDst = xBuf.contents().assumingMemoryBound(to: SIMD2<Float32>.self)
        for c in 0..<columns {
            let srcCol = x.advanced(by: c * ldX)
            let dstCol = xDst.advanced(by: c * count)
            for i in 0..<count {
                let z = srcCol[i]
                dstCol[i] = SIMD2<Float32>(Float32(z.real), Float32(z.imag))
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

        let ySrc = yBuf.contents().assumingMemoryBound(to: SIMD2<Float32>.self)
        let shouldAdd = accumulate || (concurrentCPUWork != nil)
        for c in 0..<columns {
            let srcCol = ySrc.advanced(by: c * count)
            let dstCol = y.advanced(by: c * ldY)
            if shouldAdd {
                for i in 0..<count {
                    let g = srcCol[i]
                    dstCol[i] = dstCol[i] + Complex128(real: Float64(g.x), imag: Float64(g.y))
                }
            } else {
                for i in 0..<count {
                    let g = srcCol[i]
                    dstCol[i] = Complex128(real: Float64(g.x), imag: Float64(g.y))
                }
            }
        }
        return true
    }
}

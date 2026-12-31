//
//  BEM3D.metal
//  MUTE — Metal 4 fp32, Hybrid Far-Field, & Full-Band Phase-Extracted Panel CQ-BEM Kernels
//         Guarded with `#pragma clang fp` + `precise::` transcendentals so offline Xcode `default.metallib`
//         compilation preserves Dekkers hi-lo phase reduction (`turns = fma(k2pi_hi, r, k2pi_lo * r)`).
//
#include <metal_stdlib>
using namespace metal;

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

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

static constant float INV_4PI = 0.07957747154594767f;
static constant float TWO_PI  = 6.28318530717958648f;
static constant float DUN7_U[7] = { 0.33333334f, 0.79742699f, 0.10128651f, 0.10128651f, 0.05971587f, 0.47014206f, 0.47014206f };
static constant float DUN7_V[7] = { 0.33333334f, 0.10128651f, 0.79742699f, 0.10128651f, 0.47014206f, 0.05971587f, 0.47014206f };
static constant float DUN7_W[7] = { 0.22500000f, 0.12593918f, 0.12593918f, 0.12593918f, 0.13239415f, 0.13239415f, 0.13239415f };

static inline float2 cmul(float2 a, float2 b) {
    return float2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}

static inline float2 cfma(float2 a, float2 b, float2 acc) {
    return float2(fma(a.x, b.x, fma(-a.y, b.y, acc.x)),
                  fma(a.x, b.y, fma( a.y, b.x, acc.y)));
}

static inline void bem_sincos(float r, float k2pi_hi, float k2pi_lo, thread float& s, thread float& c) {
    float turns = fma(k2pi_hi, r, k2pi_lo * r);
    float frac = turns - rint(turns);
    float phase = frac * TWO_PI;
    s = precise::sincos(phase, c);
}

static inline void eval_layers_3d(float k_re, float k_im, float k2pi_hi, float k2pi_lo,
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
    float damp = (k_im == 0.0f) ? 1.0f : precise::exp(-z_im);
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

static inline float2 eval_point_direct(float k_re, float k_im, float k2pi_hi, float k2pi_lo,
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

static inline float2 eval_point_indirect(float k_re, float k_im, float k2pi_hi, float k2pi_lo,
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

static inline float2 run_direct_matvec_col(device const Element3Pt* elems,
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

static inline float2 run_indirect_matvec_col(device const Element3Pt* elems,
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

// ============================================================================
//  Full-Band Phase-Extracted 3D Open-Screen Patch CQ-BEM Batched Matvec Kernel
// ============================================================================

#define OSCQ_GPU_MAX_GL_ORDER 10u

struct OpenScreenPatchGPU {
    float4 pos_lu;    // xyz = centroid [m], w = lu [m]
    float4 tx_lv;     // xyz = tangent_u,    w = lv [m]
    float4 ty_area;   // xyz = tangent_v,    w = area [m^2]
    float4 n_flags;   // xyz = normal,       w = as_type<float>(flags) (bit0=isRect, bits1..3=vc)
    float4 bx;        // planar corner u-offsets [0..3]
    float4 by;        // planar corner v-offsets [0..3]
};

struct OpenScreenCQHeaderGPU {
    uint  panelCount;
    uint  sourceCount;
    uint  batchBinCount;
    uint  tileSize;
    uint  maskWords;
    float k_im_neg;
    float neg_ln_tol;
    float eps_tol;
};

struct OpenScreenCQBinGPU {
    float k_re;
    float k_im_neg;
    float k_over_2pi_hi;
    float k_over_2pi_lo;
    uint  active;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
};

struct OpenScreenPairMetaGPU {
    float d;
    uchar n_bern_u;
    uchar n_bern_v;
    uchar skip;
    uchar _pad;
};

struct TileOpenScreenGPU {
    float4 pos_lu;
    float4 tx_lv;
    float4 ty_area;
    float4 n_flags;
    float4 bx;
    float4 by;
    float4 inc_and_x; // xy = (g_inc_x, g_inc_y), zw = x[sys * N + col]
};

static inline void oscq_sincos_neg(float r, float k2pi_hi, float k2pi_lo, thread float& sv, thread float& cv) {
    float turns = fma(k2pi_hi, r, k2pi_lo * r);
    float frac = turns - rint(turns);
    float s_pos = precise::sincos(frac * TWO_PI, cv);
    sv = -s_pos;
}

static inline float oscq_sinc(float d, float k_re, float k2pi_hi, float k2pi_lo) {
    float x = k_re * d;
    if (fabs(x) <= 1.0e-4f) {
        return fma(x * x, -(1.0f / 6.0f), 1.0f);
    }
    float turns = fma(k2pi_hi, d, k2pi_lo * d);
    float frac = turns - rint(turns);
    float c_unused;
    float s = precise::sincos(frac * TWO_PI, c_unused);
    return s / x;
}

static inline float oscq_gpu_patch_distance(
    float3 pt,
    float3 pos,
    float3 tx,
    float3 ty,
    float3 n,
    float4 bx,
    float4 by,
    uint   vc
) {
    const float3 rel = pt - pos;
    const float  pz  = dot(rel, n);
    const float  px  = dot(rel, tx);
    const float  py  = dot(rel, ty);

    bool inside = true;
    for (uint m = 0u; m < vc; ++m) {
        const uint  m1 = (m + 1u == vc) ? 0u : (m + 1u);
        const float ex = bx[m1] - bx[m];
        const float ey = by[m1] - by[m];
        if (fma(ex, py - by[m], -(ey * (px - bx[m]))) < -1.0e-6f) {
            inside = false;
            break;
        }
    }
    if (inside) {
        return fabs(pz);
    }

    float d2_plane = 1.0e30f;
    for (uint m = 0u; m < vc; ++m) {
        const uint  m1 = (m + 1u == vc) ? 0u : (m + 1u);
        const float x0 = bx[m], y0 = by[m];
        const float ex = bx[m1] - x0, ey = by[m1] - y0;
        const float len2 = fma(ex, ex, ey * ey);
        const float t = (len2 > 1.0e-18f)
            ? clamp(fma(px - x0, ex, (py - y0) * ey) / len2, 0.0f, 1.0f)
            : 0.0f;
        const float dx = px - fma(t, ex, x0);
        const float dy = py - fma(t, ey, y0);
        d2_plane = min(d2_plane, fma(dx, dx, dy * dy));
    }
    const float d2_tot = fma(pz, pz, d2_plane);
    return (d2_tot > 1.0e-20f) ? precise::sqrt(d2_tot) : 0.0f;
}

static inline uint oscq_gpu_select_osc_order(float span, float eps_tol, float k_eff) {
    const float safe_span = max(1.0e-6f, span);
    const float kl        = max(0.0f, k_eff) * safe_span;
    const uint  n_osc     = ((kl * kl) <= (24.0f * eps_tol))
        ? 1u
        : uint(ceil(fma(0.67957046f, kl, 1.0f)));
    return clamp(n_osc, 1u, OSCQ_GPU_MAX_GL_ORDER);
}

static inline uint oscq_gpu_select_gl_order(
    float dist,
    float span,
    float neg_ln_tol,
    float eps_tol,
    float k_eff
) {
    const float safe_span = max(1.0e-6f, span);
    const float ratio2    = (2.0f * max(1.0e-6f, dist)) / safe_span;
    const float denom     = 2.0f * asinh(ratio2);
    const uint  n_bern    = (denom > 1.0e-6f) ? uint(ceil(neg_ln_tol / denom)) : OSCQ_GPU_MAX_GL_ORDER;
    const uint  n_osc     = oscq_gpu_select_osc_order(safe_span, eps_tol, k_eff);
    return clamp(max(n_bern, n_osc), 1u, OSCQ_GPU_MAX_GL_ORDER);
}

static inline float2 oscq_eval_far_pair_gpu(
    float3 row_pos,
    float3 row_n,
    float3 pc_pos,
    float  pc_lu,
    float3 pc_tx,
    float  pc_lv,
    float3 pc_ty,
    float3 pc_n,
    float4 bx,
    float4 by,
    float  d,
    uint   nb_u,
    uint   nb_v,
    float  gx_c,
    float  gy_c,
    float  k_re,
    float  k_im_neg,
    float  eps_tol,
    float  k2pi_hi,
    float  k2pi_lo,
    float  kc2_re,
    float  kc2_im,
    constant float2* glTable
) {
    const float3 rc_vec  = row_pos - pc_pos;
    const float  R_c2    = dot(rc_vec, rc_vec);
    const float  R_c     = (R_c2 > 1.0e-12f) ? precise::sqrt(R_c2) : 1.0e-6f;
    const float  inv_Rc  = 1.0f / R_c;
    const float3 r_hat_c = rc_vec * inv_Rc;
    const float  gxr_c   = -dot(r_hat_c, pc_tx);
    const float  gyr_c   = -dot(r_hat_c, pc_ty);
    const float  ndot    = dot(row_n, pc_n);

    const float k_eff_u = k_re * min(2.0f, fabs(gx_c + gxr_c) + 0.5f * pc_lu / max(R_c, 0.5f * pc_lu));
    const float k_eff_v = k_re * min(2.0f, fabs(gy_c + gyr_c) + 0.5f * pc_lv / max(R_c, 0.5f * pc_lv));
    const float kl_max  = max(k_eff_u * pc_lu, k_eff_v * pc_lv);
    const float t_filon = clamp((kl_max - 12.0f) * 0.25f, 0.0f, 1.0f);
    const float w_filon = t_filon * t_filon * (3.0f - 2.0f * t_filon);

    float2 val_gl = float2(0.0f);
    if (w_filon < 1.0f) {
        const uint nu = clamp(max(nb_u, oscq_gpu_select_osc_order(pc_lu, eps_tol, k_eff_u)), 1u, OSCQ_GPU_MAX_GL_ORDER);
        const uint nv = clamp(max(nb_v, oscq_gpu_select_osc_order(pc_lv, eps_tol, k_eff_v)), 1u, OSCQ_GPU_MAX_GL_ORDER);
        const uint uOff = (nu * (nu - 1u)) >> 1u;
        const uint vOff = (nv * (nv - 1u)) >> 1u;
        float sum_re = 0.0f;
        float sum_im = 0.0f;

        for (uint iu = 0u; iu < nu; ++iu) {
            const float2 uw = glTable[uOff + iu];
            const float  xi = uw.x;
            const float  wu = uw.y;
            const float  mx = 0.5f * (1.0f - xi);
            const float  px = 0.5f * (1.0f + xi);

            for (uint iv = 0u; iv < nv; ++iv) {
                const float2 vw  = glTable[vOff + iv];
                const float  eta = vw.x;
                const float  wv  = vw.y;
                const float  my  = 0.5f * (1.0f - eta);
                const float  py  = 0.5f * (1.0f + eta);

                const float u_loc = mx * my * bx.x + px * my * bx.y + px * py * bx.z + mx * py * bx.w;
                const float v_loc = mx * my * by.x + px * my * by.y + px * py * by.z + mx * py * by.w;

                const float dux = 0.5f * (my * (bx.y - bx.x) + py * (bx.z - bx.w));
                const float dvx = 0.5f * (my * (by.y - by.x) + py * (by.z - by.w));
                const float duy = 0.5f * (mx * (bx.w - bx.x) + px * (bx.z - bx.y));
                const float dvy = 0.5f * (mx * (by.w - by.x) + px * (by.z - by.y));
                const float jac = max(0.0f, fma(dux, dvy, -(duy * dvx)));

                const float3 rv     = rc_vec - u_loc * pc_tx - v_loc * pc_ty;
                const float  rq2    = dot(rv, rv);
                const float  rq     = (rq2 > 1.0e-12f) ? precise::sqrt(rq2) : 1.0e-6f;
                const float  inv_rq = 1.0f / rq;
                const float3 rh     = rv * inv_rq;
                const float  rnq    = dot(rh, row_n) * dot(rh, pc_n);
                const float  c0q    = fma(-3.0f, rnq, ndot);
                const float  rn_r2  = rnq * (rq * rq);
                const float  ten_re = fma(c0q, fma(k_im_neg, rq, 1.0f), rn_r2 * kc2_re);
                const float  ten_im = fma(c0q, k_re * rq,               rn_r2 * kc2_im);
                const float  ws     = (wu * wv * jac * INV_4PI) * (inv_rq * inv_rq * inv_rq) * precise::exp(-k_im_neg * rq);

                float sv, cv;
                oscq_sincos_neg(rq + fma(gx_c, u_loc, gy_c * v_loc), k2pi_hi, k2pi_lo, sv, cv);
                sum_re = fma(ws, fma(ten_re, cv, -(ten_im * sv)), sum_re);
                sum_im = fma(ws, fma(ten_re, sv,   ten_im * cv),  sum_im);
            }
        }
        val_gl = float2(sum_re, sum_im);
        if (w_filon <= 0.0f) return val_gl;
    }

    const uint  mu     = min(max(nb_u, 1u), 3u);
    const uint  mv     = min(max(nb_v, 1u), 3u);
    const float wu_mid = 2.0f / float(mu);
    const float wv_mid = 2.0f / float(mv);
    float f_re = 0.0f;
    float f_im = 0.0f;

    for (uint iu = 0u; iu < mu; ++iu) {
        const float xi = -1.0f + 0.5f * wu_mid * float(2u * iu + 1u);
        const float mx = 0.5f * (1.0f - xi);
        const float px = 0.5f * (1.0f + xi);

        for (uint iv = 0u; iv < mv; ++iv) {
            const float eta = -1.0f + 0.5f * wv_mid * float(2u * iv + 1u);
            const float my  = 0.5f * (1.0f - eta);
            const float py  = 0.5f * (1.0f + eta);

            const float u_loc = mx * my * bx.x + px * my * bx.y + px * py * bx.z + mx * py * bx.w;
            const float v_loc = mx * my * by.x + px * my * by.y + px * py * by.z + mx * py * by.w;

            const float dux = 0.5f * (my * (bx.y - bx.x) + py * (bx.z - bx.w));
            const float dvx = 0.5f * (my * (by.y - by.x) + py * (by.z - by.w));
            const float duy = 0.5f * (mx * (bx.w - bx.x) + px * (bx.z - bx.y));
            const float dvy = 0.5f * (mx * (by.w - by.x) + px * (by.z - by.y));
            const float jac = max(0.0f, fma(dux, dvy, -(duy * dvx)));

            const float3 rv     = rc_vec - u_loc * pc_tx - v_loc * pc_ty;
            const float  rq2    = dot(rv, rv);
            const float  rq     = (rq2 > 1.0e-12f) ? precise::sqrt(rq2) : 1.0e-6f;
            const float  inv_rq = 1.0f / rq;
            const float3 rh     = rv * inv_rq;
            const float  rnq    = dot(rh, row_n) * dot(rh, pc_n);
            const float  c0q    = fma(-3.0f, rnq, ndot);
            const float  rn_r2  = rnq * (rq * rq);
            const float  ten_re = fma(c0q, fma(k_im_neg, rq, 1.0f), rn_r2 * kc2_re);
            const float  ten_im = fma(c0q, k_re * rq,               rn_r2 * kc2_im);

            const float3 du_xi  = dux * pc_tx + dvx * pc_ty;
            const float3 dv_eta = duy * pc_tx + dvy * pc_ty;
            const float  len_u2 = dot(du_xi, du_xi);
            const float  len_v2 = dot(dv_eta, dv_eta);
            const float  len_u  = (len_u2 > 1.0e-20f) ? precise::sqrt(len_u2) : 0.0f;
            const float  len_v  = (len_v2 > 1.0e-20f) ? precise::sqrt(len_v2) : 0.0f;
            const float  gxr_q  = -dot(rh, pc_tx);
            const float  gyr_q  = -dot(rh, pc_ty);

            const float ws = (wu_mid * wv_mid * jac * INV_4PI) * (inv_rq * inv_rq * inv_rq)
                * precise::exp(-k_im_neg * rq)
                * oscq_sinc(0.5f * wu_mid * len_u * (gx_c + gxr_q), k_re, k2pi_hi, k2pi_lo)
                * oscq_sinc(0.5f * wv_mid * len_v * (gy_c + gyr_q), k_re, k2pi_hi, k2pi_lo);

            float sv, cv;
            oscq_sincos_neg(rq + fma(gx_c, u_loc, gy_c * v_loc), k2pi_hi, k2pi_lo, sv, cv);
            f_re = fma(ws, fma(ten_re, cv, -(ten_im * sv)), f_re);
            f_im = fma(ws, fma(ten_re, sv,   ten_im * cv),  f_im);
        }
    }
    const float2 val_filon = float2(f_re, f_im);
    return (w_filon >= 1.0f) ? val_filon : mix(val_gl, val_filon, w_filon);
}

/// 1-Pass Batched Far/Mid-Field Matrix Assembly (`N <= 256`):
/// Evaluates `A_far[sys * N * N + col * N + row]` ONCE per `(bLoc, z)` system across `N * N` GPU threads,
/// using precomputed `fp64`-certified `OpenScreenPairMetaGPU` so GMRES never repeats quadrature!
kernel void bem_open_screen_cq_batch_assemble(
    device const OpenScreenPatchGPU*    patches   [[buffer(0)]],
    device const float2*                sourceInc [[buffer(1)]],
    device const OpenScreenPairMetaGPU* pairMeta  [[buffer(2)]],
    constant float2*                    glTable   [[buffer(3)]],
    device float2*                      outMatrix [[buffer(4)]],
    constant OpenScreenCQHeaderGPU&     hdr       [[buffer(5)]],
    constant OpenScreenCQBinGPU*        bins      [[buffer(6)]],
    uint3                               gid       [[thread_position_in_grid]]
) {
    const uint N       = hdr.panelCount;
    const uint nPairs  = N * N;
    const uint pairIdx = gid.x;
    const uint z       = gid.y;
    const uint bLoc    = gid.z;
    if (pairIdx >= nPairs || z >= hdr.sourceCount || bLoc >= hdr.batchBinCount) return;

    const uint sys    = bLoc * hdr.sourceCount + z;
    const uint outIdx = sys * nPairs + pairIdx;

    const OpenScreenPairMetaGPU pm = pairMeta[pairIdx];
    if (pm.skip != 0u) {
        outMatrix[outIdx] = float2(0.0f);
        return;
    }

    const OpenScreenCQBinGPU binItem = bins[bLoc];
    if (binItem.active == 0u) {
        outMatrix[outIdx] = float2(0.0f);
        return;
    }

    const uint col = pairIdx / N;
    const uint row = pairIdx - col * N;

    const OpenScreenPatchGPU pr = patches[row];
    const OpenScreenPatchGPU pc = patches[col];
    const float2 inc = sourceInc[z * N + col];

    const float k_re     = binItem.k_re;
    const float k_im_neg = binItem.k_im_neg;
    const float kc2_re   = fma(k_re, k_re, -(k_im_neg * k_im_neg));
    const float kc2_im   = -2.0f * k_re * k_im_neg;

    outMatrix[outIdx] = oscq_eval_far_pair_gpu(
        pr.pos_lu.xyz, pr.n_flags.xyz,
        pc.pos_lu.xyz, pc.pos_lu.w,
        pc.tx_lv.xyz,  pc.tx_lv.w,
        pc.ty_area.xyz, pc.n_flags.xyz,
        pc.bx, pc.by,
        pm.d, uint(pm.n_bern_u), uint(pm.n_bern_v),
        inc.x, inc.y,
        k_re, k_im_neg, hdr.eps_tol,
        binItem.k_over_2pi_hi, binItem.k_over_2pi_lo,
        kc2_re, kc2_im,
        glTable
    );
}

/// Matrix-Free Tiled Batched Matvec (`N > 256` large-mesh fallback).
kernel void bem_open_screen_cq_batch_matvec(
    device const OpenScreenPatchGPU* patches   [[buffer(0)]],
    device const float2*             sourceInc [[buffer(1)]],
    device const uint*               nearMask  [[buffer(2)]],
    constant float2*                 glTable   [[buffer(3)]],
    device const float2*             X         [[buffer(4)]],
    device float2*                   Y         [[buffer(5)]],
    constant OpenScreenCQHeaderGPU&  hdr       [[buffer(6)]],
    constant OpenScreenCQBinGPU*     bins      [[buffer(7)]],
    threadgroup TileOpenScreenGPU*   tile      [[threadgroup(0)]],
    uint3                            tgid      [[threadgroup_position_in_grid]],
    uint                             tid       [[thread_index_in_threadgroup]]
) {
    const uint z    = tgid.y;
    const uint bLoc = tgid.z;
    if (bLoc >= hdr.batchBinCount || z >= hdr.sourceCount) return;

    const uint N        = hdr.panelCount;
    const uint tileSize = hdr.tileSize;
    const uint row      = tgid.x * tileSize + tid;
    const bool activeRow = (row < N);
    const uint sys      = bLoc * hdr.sourceCount + z;
    const uint sysBase  = sys * N;

    const OpenScreenCQBinGPU binItem = bins[bLoc];
    if (binItem.active == 0u) {
        if (activeRow) Y[sysBase + row] = float2(0.0f);
        return;
    }

    const float k_re       = binItem.k_re;
    const float k_im_neg   = binItem.k_im_neg;
    const float neg_ln_tol = hdr.neg_ln_tol;
    const float eps_tol    = hdr.eps_tol;
    const float k2pi_hi    = binItem.k_over_2pi_hi;
    const float k2pi_lo    = binItem.k_over_2pi_lo;
    const float kc2_re     = fma(k_re, k_re, -(k_im_neg * k_im_neg));
    const float kc2_im     = -2.0f * k_re * k_im_neg;
    const uint  maskWords  = hdr.maskWords;
    const uint  rowMaskOff = row * maskWords;

    float3 row_pos = float3(0.0f);
    float3 row_n   = float3(0.0f);
    float2 acc     = float2(0.0f);
    if (activeRow) {
        OpenScreenPatchGPU pr = patches[row];
        row_pos = pr.pos_lu.xyz;
        row_n   = pr.n_flags.xyz;
    }

    const uint zIncBase = z * N;
    for (uint base = 0u; base < N; base += tileSize) {
        const uint col = base + tid;
        if (col < N) {
            OpenScreenPatchGPU pc = patches[col];
            float2 inc = sourceInc[zIncBase + col];
            float2 xv  = X[sysBase + col];
            tile[tid].pos_lu    = pc.pos_lu;
            tile[tid].tx_lv     = pc.tx_lv;
            tile[tid].ty_area   = pc.ty_area;
            tile[tid].n_flags   = pc.n_flags;
            tile[tid].bx        = pc.bx;
            tile[tid].by        = pc.by;
            tile[tid].inc_and_x = float4(inc.x, inc.y, xv.x, xv.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tileEnd = min(tileSize, N - base);
        if (activeRow) {
            for (uint t = 0u; t < tileEnd; ++t) {
                const uint colIdx = base + t;
                if ((nearMask[rowMaskOff + (colIdx >> 5u)] & (1u << (colIdx & 31u))) != 0u) {
                    continue;
                }

                const TileOpenScreenGPU tc = tile[t];
                const float2 x_col = tc.inc_and_x.zw;
                if (x_col.x == 0.0f && x_col.y == 0.0f) continue;

                const float3 pc_pos  = tc.pos_lu.xyz;
                const float  pc_lu   = tc.pos_lu.w;
                const float3 pc_tx   = tc.tx_lv.xyz;
                const float  pc_lv   = tc.tx_lv.w;
                const float3 pc_ty   = tc.ty_area.xyz;
                const float3 pc_n    = tc.n_flags.xyz;
                const float  shape_c = tc.n_flags.w;
                const uint   vc      = (shape_c < -0.5f) ? 3u : 4u;
                const float  d       = oscq_gpu_patch_distance(row_pos, pc_pos, pc_tx, pc_ty, pc_n, tc.bx, tc.by, vc);
                const uint   nb_u    = oscq_gpu_select_gl_order(d, pc_lu, neg_ln_tol, eps_tol, 0.0f);
                const uint   nb_v    = oscq_gpu_select_gl_order(d, pc_lv, neg_ln_tol, eps_tol, 0.0f);

                const float2 a_ij = oscq_eval_far_pair_gpu(
                    row_pos, row_n,
                    pc_pos, pc_lu, pc_tx, pc_lv, pc_ty, pc_n,
                    tc.bx, tc.by,
                    d, nb_u, nb_v,
                    tc.inc_and_x.x, tc.inc_and_x.y,
                    k_re, k_im_neg, eps_tol,
                    k2pi_hi, k2pi_lo, kc2_re, kc2_im,
                    glTable
                );
                acc = cfma(a_ij, x_col, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (activeRow) {
        Y[sysBase + row] = acc;
    }
}

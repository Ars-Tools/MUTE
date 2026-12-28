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
//  Full-Band Phase-Extracted 3D Open-Screen Panel CQ-BEM Batched Matvec Kernel
// ============================================================================

struct OpenScreenPanelGPU {
    float4 pos_ax;    // xyz = center [m], w = span_x [m]
    float4 tx_ay;     // xyz = tangent_x,  w = span_y [m]
    float4 ty_area;   // xyz = tangent_y,  w = area [m^2]
    float4 n_near;    // xyz = normal,     w = near_thresh (> 0 if high-aspect, else -1)
};

struct OpenScreenCQHeaderGPU {
    uint  panelCount;
    uint  sourceCount;
    uint  batchBinCount;
    uint  tileSize;
    float k_im_neg;
    float _pad0;
    float _pad1;
    float _pad2;
};

struct OpenScreenCQBinGPU {
    float k_re;
    float k_over_2pi_hi;
    float k_over_2pi_lo;
    uint  active;
};

struct TileOpenScreenGPU {
    float4 pos_ax;
    float4 tx_ay;
    float4 ty_area;
    float4 n_near;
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

kernel void bem_open_screen_cq_batch_matvec(
    device const OpenScreenPanelGPU* panels    [[buffer(0)]],
    device const float2*             sourceInc [[buffer(1)]],
    device const float2*             diagBatch [[buffer(2)]],
    device const float2*             X         [[buffer(3)]],
    device float2*                   Y         [[buffer(4)]],
    constant OpenScreenCQHeaderGPU&  hdr       [[buffer(5)]],
    constant OpenScreenCQBinGPU*     bins      [[buffer(6)]],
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

    const float k_re     = binItem.k_re;
    const float k_im_neg = hdr.k_im_neg;
    const float k2pi_hi  = binItem.k_over_2pi_hi;
    const float k2pi_lo  = binItem.k_over_2pi_lo;
    const float kc2_re   = fma(k_re, k_re, -(k_im_neg * k_im_neg));
    const float kc2_im   = -2.0f * k_re * k_im_neg;

    float3 row_pos = float3(0.0f);
    float3 row_n   = float3(0.0f);
    float2 acc     = float2(0.0f);
    if (activeRow) {
        OpenScreenPanelGPU pr = panels[row];
        row_pos = pr.pos_ax.xyz;
        row_n   = pr.n_near.xyz;
        acc     = cmul(diagBatch[sysBase + row], X[sysBase + row]);
    }

    const uint zIncBase = z * N;
    for (uint base = 0u; base < N; base += tileSize) {
        const uint col = base + tid;
        if (col < N) {
            OpenScreenPanelGPU pc = panels[col];
            float2 inc = sourceInc[zIncBase + col];
            float2 xv  = X[sysBase + col];
            tile[tid].pos_ax    = pc.pos_ax;
            tile[tid].tx_ay     = pc.tx_ay;
            tile[tid].ty_area   = pc.ty_area;
            tile[tid].n_near    = pc.n_near;
            tile[tid].inc_and_x = float4(inc.x, inc.y, xv.x, xv.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tileEnd = min(tileSize, N - base);
        if (activeRow) {
            for (uint t = 0u; t < tileEnd; ++t) {
                const uint colIdx = base + t;
                if (colIdx == row) continue;

                const TileOpenScreenGPU tc = tile[t];
                const float2 x_col = tc.inc_and_x.zw;
                if (x_col.x == 0.0f && x_col.y == 0.0f) continue;

                const float3 pc_pos  = tc.pos_ax.xyz;
                const float  pc_ax   = tc.pos_ax.w;
                const float3 pc_tx   = tc.tx_ay.xyz;
                const float  pc_ay   = tc.tx_ay.w;
                const float3 pc_ty   = tc.ty_area.xyz;
                const float  pc_area = tc.ty_area.w;
                const float3 pc_n    = tc.n_near.xyz;
                const float  pc_near = tc.n_near.w;
                const float  gx_c    = tc.inc_and_x.x;
                const float  gy_c    = tc.inc_and_x.y;

                const float3 r_vec = row_pos - pc_pos;
                const float  R     = max(1.0e-3f, length(r_vec));
                const float  ndot  = dot(row_n, pc_n);

                float2 a_ij = float2(0.0f);
                if (pc_near > 0.0f && R < pc_near) {
                    const float sub_ax = pc_ax * (1.0f / 3.0f);
                    const float sub_ay = pc_ay * (1.0f / 3.0f);
                    const float sub_area_4pi = (pc_area * (1.0f / 9.0f)) * INV_4PI;
                    float sub_re = 0.0f;
                    float sub_im = 0.0f;
                    for (int ix = -1; ix <= 1; ++ix) {
                        const float u = float(ix) * sub_ax;
                        for (int iy = -1; iy <= 1; ++iy) {
                            const float v = float(iy) * sub_ay;
                            const float3 y_pt = pc_pos + u * pc_tx + v * pc_ty;
                            const float3 rv   = row_pos - y_pt;
                            const float  rq   = max(1.0e-3f, length(rv));
                            const float  inv_rq = 1.0f / rq;
                            const float3 rh   = rv * inv_rq;
                            const float  rnq  = dot(rh, row_n) * dot(rh, pc_n);
                            const float  c0q  = fma(-3.0f, rnq, ndot);
                            const float  gxr_q = -dot(rv, pc_tx) * inv_rq;
                            const float  gyr_q = -dot(rv, pc_ty) * inv_rq;

                            const float w_sq = sub_area_4pi * (inv_rq * inv_rq * inv_rq) * precise::exp(-k_im_neg * rq);
                            const float rnq_r2 = rnq * (rq * rq);
                            const float ten_re = fma(c0q, fma(k_im_neg, rq, 1.0f), rnq_r2 * kc2_re);
                            const float ten_im = fma(c0q, k_re * rq,               rnq_r2 * kc2_im);

                            float sv, cv;
                            oscq_sincos_neg(rq + fma(u, gx_c, v * gy_c), k2pi_hi, k2pi_lo, sv, cv);
                            const float ws = w_sq
                                * oscq_sinc(0.5f * sub_ax * (gx_c + gxr_q), k_re, k2pi_hi, k2pi_lo)
                                * oscq_sinc(0.5f * sub_ay * (gy_c + gyr_q), k_re, k2pi_hi, k2pi_lo);
                            sub_re = fma(ws, fma(ten_re, cv, -(ten_im * sv)), sub_re);
                            sub_im = fma(ws, fma(ten_re, sv,   ten_im * cv),  sub_im);
                        }
                    }
                    a_ij = float2(sub_re, sub_im);
                } else {
                    const float  inv_R   = 1.0f / R;
                    const float3 r_hat   = r_vec * inv_R;
                    const float  rn_prod = dot(r_hat, row_n) * dot(r_hat, pc_n);
                    const float  c0_v    = fma(-3.0f, rn_prod, ndot);
                    const float  gxr     = -dot(r_vec, pc_tx) * inv_R;
                    const float  gyr     = -dot(r_vec, pc_ty) * inv_R;

                    const float w_stat = (pc_area * INV_4PI) * (inv_R * inv_R * inv_R) * precise::exp(-k_im_neg * R);
                    const float rn_r2  = rn_prod * (R * R);
                    const float ten_re = fma(c0_v, fma(k_im_neg, R, 1.0f), rn_r2 * kc2_re);
                    const float ten_im = fma(c0_v, k_re * R,               rn_r2 * kc2_im);

                    float sv, cv;
                    oscq_sincos_neg(R, k2pi_hi, k2pi_lo, sv, cv);
                    const float ws = w_stat
                        * oscq_sinc(0.5f * pc_ax * (gx_c + gxr), k_re, k2pi_hi, k2pi_lo)
                        * oscq_sinc(0.5f * pc_ay * (gy_c + gyr), k_re, k2pi_hi, k2pi_lo);
                    a_ij = float2(ws * fma(ten_re, cv, -(ten_im * sv)),
                                  ws * fma(ten_re, sv,   ten_im * cv));
                }
                acc = cfma(a_ij, x_col, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (activeRow) {
        Y[sysBase + row] = acc;
    }
}

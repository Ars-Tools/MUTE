//
//  psp_fem_helmholtz.c
//  MUTE — Parallel P1 Finite Element Stiffness & Mass Matrix Assembly Kernels (2D Triangles & 3D Tetrahedra)
//
#include "psp_fem_helmholtz.h"
#include <dispatch/dispatch.h>
#include <math.h>

typedef struct {
    const simd_double2 *vertices;
    const simd_uint3 *triangles;
    int32_t *rows;
    int32_t *cols;
    double *K;
    double *M;
} Assemble2DContext;

static void assemble_2d_worker(void *ctx_ptr, size_t idx) {
    Assemble2DContext *ctx = (Assemble2DContext *)ctx_ptr;
    simd_uint3 t = ctx->triangles[idx];
    const uint32_t ids[3] = { t.x, t.y, t.z };

    simd_double2 v0 = ctx->vertices[ids[0]];
    simd_double2 v1 = ctx->vertices[ids[1]];
    simd_double2 v2 = ctx->vertices[ids[2]];

    simd_double2 e1 = v1 - v0;
    simd_double2 e2 = v2 - v0;
    double det2 = e1.x * e2.y - e1.y * e2.x;
    double area = 0.5 * fabs(det2);

    size_t base = idx * 9;
    if (area <= 1e-18) {
        for (size_t k = 0; k < 9; ++k) {
            ctx->rows[base + k] = (int32_t)ids[0];
            ctx->cols[base + k] = (int32_t)ids[0];
            ctx->K[base + k] = 0.0;
            ctx->M[base + k] = 0.0;
        }
        return;
    }

    double inv_det2 = 1.0 / det2;
    simd_double2 grad[3] = {
        simd_make_double2(v1.y - v2.y, v2.x - v1.x) * inv_det2,
        simd_make_double2(v2.y - v0.y, v0.x - v2.x) * inv_det2,
        simd_make_double2(v0.y - v1.y, v1.x - v0.x) * inv_det2
    };

    double m_off = area / 12.0;
    double m_diag = area / 6.0;

    size_t offset = base;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            ctx->rows[offset] = (int32_t)ids[a];
            ctx->cols[offset] = (int32_t)ids[b];
            ctx->K[offset] = area * simd_dot(grad[a], grad[b]);
            ctx->M[offset] = (a == b) ? m_diag : m_off;
            ++offset;
        }
    }
}

void psp_fem_2d_assemble_p1(const simd_double2 *vertices,
                            const simd_uint3 *triangles,
                            intptr_t triangle_count,
                            int32_t *rows_out,
                            int32_t *cols_out,
                            double *K_out,
                            double *M_out) {
    if (triangle_count <= 0) return;
    Assemble2DContext ctx = { vertices, triangles, rows_out, cols_out, K_out, M_out };
    if (triangle_count >= 256) {
        dispatch_apply_f((size_t)triangle_count, DISPATCH_APPLY_AUTO, &ctx, assemble_2d_worker);
    } else {
        for (intptr_t i = 0; i < triangle_count; ++i) assemble_2d_worker(&ctx, (size_t)i);
    }
}

typedef struct {
    const simd_double3 *vertices;
    const simd_uint4 *tetrahedra;
    int32_t *rows;
    int32_t *cols;
    double *K;
    double *M;
} Assemble3DContext;

static void assemble_3d_worker(void *ctx_ptr, size_t idx) {
    Assemble3DContext *ctx = (Assemble3DContext *)ctx_ptr;
    simd_uint4 t = ctx->tetrahedra[idx];
    const uint32_t ids[4] = { t.x, t.y, t.z, t.w };

    simd_double3 v0 = ctx->vertices[ids[0]];
    simd_double3 v1 = ctx->vertices[ids[1]];
    simd_double3 v2 = ctx->vertices[ids[2]];
    simd_double3 v3 = ctx->vertices[ids[3]];

    simd_double3 e1 = v1 - v0;
    simd_double3 e2 = v2 - v0;
    simd_double3 e3 = v3 - v0;

    simd_double3 c1 = simd_cross(e2, e3);
    simd_double3 c2 = simd_cross(e3, e1);
    simd_double3 c3 = simd_cross(e1, e2);

    double det = simd_dot(e1, c1);
    double vol = fabs(det) / 6.0;

    size_t base = idx * 16;
    if (vol <= 1e-18) {
        for (size_t k = 0; k < 16; ++k) {
            ctx->rows[base + k] = (int32_t)ids[0];
            ctx->cols[base + k] = (int32_t)ids[0];
            ctx->K[base + k] = 0.0;
            ctx->M[base + k] = 0.0;
        }
        return;
    }

    double inv_det = 1.0 / det;
    simd_double3 g1 = c1 * inv_det;
    simd_double3 g2 = c2 * inv_det;
    simd_double3 g3 = c3 * inv_det;
    simd_double3 g0 = -(g1 + g2 + g3);
    simd_double3 grad[4] = { g0, g1, g2, g3 };

    double m_off = vol / 20.0;
    double m_diag = vol / 10.0;

    size_t offset = base;
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            ctx->rows[offset] = (int32_t)ids[a];
            ctx->cols[offset] = (int32_t)ids[b];
            ctx->K[offset] = vol * simd_dot(grad[a], grad[b]);
            ctx->M[offset] = (a == b) ? m_diag : m_off;
            ++offset;
        }
    }
}

void psp_fem_3d_assemble_p1(const simd_double3 *vertices,
                            const simd_uint4 *tetrahedra,
                            intptr_t tet_count,
                            int32_t *rows_out,
                            int32_t *cols_out,
                            double *K_out,
                            double *M_out) {
    if (tet_count <= 0) return;
    Assemble3DContext ctx = { vertices, tetrahedra, rows_out, cols_out, K_out, M_out };
    if (tet_count >= 256) {
        dispatch_apply_f((size_t)tet_count, DISPATCH_APPLY_AUTO, &ctx, assemble_3d_worker);
    } else {
        for (intptr_t i = 0; i < tet_count; ++i) assemble_3d_worker(&ctx, (size_t)i);
    }
}

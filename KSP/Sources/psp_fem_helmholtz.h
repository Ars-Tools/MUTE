//
//  psp_fem_helmholtz.h
//  MUTE — Parallel P1 Finite Element Stiffness & Mass Matrix Assembly Kernels (2D Triangles & 3D Tetrahedra)
//
#ifndef MUTE_PSP_FEM_HELMHOLTZ_H
#define MUTE_PSP_FEM_HELMHOLTZ_H

#include <simd/simd.h>
#include <stddef.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

/// Assemble 2D P1 triangle stiffness K (∫ ∇Ni·∇Nj dΩ) and mass M (∫ Ni Nj dΩ) coordinate triplets.
/// Output arrays `rows_out`, `cols_out`, `K_out`, `M_out` must each have capacity `9 * triangle_count`.
void psp_fem_2d_assemble_p1(const simd_double2 *vertices,
                            const simd_uint3 *triangles,
                            intptr_t triangle_count,
                            int32_t *rows_out,
                            int32_t *cols_out,
                            double *K_out,
                            double *M_out);

/// Assemble 3D P1 tetrahedron stiffness K (∫ ∇Ni·∇Nj dΩ) and mass M (∫ Ni Nj dΩ) coordinate triplets.
/// Output arrays `rows_out`, `cols_out`, `K_out`, `M_out` must each have capacity `16 * tet_count`.
void psp_fem_3d_assemble_p1(const simd_double3 *vertices,
                            const simd_uint4 *tetrahedra,
                            intptr_t tet_count,
                            int32_t *rows_out,
                            int32_t *cols_out,
                            double *K_out,
                            double *M_out);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_FEM_HELMHOLTZ_H */

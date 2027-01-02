//
//  psp_direct_bem.h
//  MUTE — Matrix-Free 2D & 3D Direct Helmholtz BEM Kernels
//         (Kirchhoff-Helmholtz, Burton-Miller, Tolerance-Driven Adaptive Quadrature, Hybrid Near-Field CSR)
//
#ifndef MUTE_PSP_DIRECT_BEM_H
#define MUTE_PSP_DIRECT_BEM_H

#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

/// Complex double with identical memory layout to Swift `Numerics.Complex128` and `_Complex double`.
typedef struct {
    double re;
    double im;
} PSPDirectBEMComplex;

/// Complex 3D vector (e.g. general complex acoustic dipole moment m = (mx, my, mz)).
typedef struct {
    PSPDirectBEMComplex x;
    PSPDirectBEMComplex y;
    PSPDirectBEMComplex z;
} PSPDirectBEMComplex3;

/// Boundary condition type per element.
typedef enum {
    PSP_DIRECT_BEM_BC_NEUMANN   = 0, ///< Known q = dp/dn = bc_value, unknown u = p
    PSP_DIRECT_BEM_BC_DIRICHLET = 1, ///< Known p = bc_value, unknown u = q = dp/dn
    PSP_DIRECT_BEM_BC_ROBIN     = 2  ///< q = bc_alpha * p + bc_value, unknown u = p
} PSPDirectBEMBCKind;

/// Quadrature selection mode.
typedef enum {
    PSP_DIRECT_BEM_QUAD_FIXED    = 0, ///< Fixed near_ratio / far_ratio thresholds
    PSP_DIRECT_BEM_QUAD_ADAPTIVE = 1  ///< Tolerance-driven analytic safe radius + recursive error-controlled subdivision
} PSPDirectBEMQuadMode;

/// Flat 2D boundary segment (normal points outward from acoustic domain Ω).
typedef struct {
    simd_double2 p0;
    simd_double2 p1;
    simd_double2 centroid;
    simd_double2 normal;
    double length;
    double r_safe_far;          ///< Derived safe radius for 1-point centroid rule (or 0 if oscillation requires mid-order)
    double r_safe_mid;          ///< Derived safe radius for 4-point GL rule
    PSPDirectBEMComplex bc_value;
    PSPDirectBEMComplex bc_alpha;
    uint8_t bc_kind;
    uint8_t _pad[7];
} PSPDirectBEMElement2D;

/// Flat 3D triangular boundary element (normal points outward from acoustic domain Ω).
typedef struct {
    simd_double3 v0;
    simd_double3 v1;
    simd_double3 v2;
    simd_double3 centroid;
    simd_double3 normal;
    double area;
    double diameter;
    double r_safe_far;          ///< Derived safe radius for 1-point centroid rule (inf if k*D requires higher order)
    double r_safe_mid;          ///< Derived safe radius for 7-point Dunavant rule
    float r_hybrid_sq_f32;      ///< Bit-identical fp32 squared threshold shared between CPU near-list & Metal far kernel
    uint8_t bc_kind;
    uint8_t _pad[3];
    PSPDirectBEMComplex bc_value;
    PSPDirectBEMComplex bc_alpha;
} PSPDirectBEMElement3D;

/// Adaptive quadrature and Burton-Miller configuration shared by 2D and 3D kernels.
typedef struct {
    PSPDirectBEMComplex wavenumber; ///< Complex acoustic wavenumber k = k_r + i k_i (k_r >= 0, k_i >= 0, |k| > 0) [rad/m]
    PSPDirectBEMComplex beta;       ///< Burton-Miller coupling (0 for standard BIE, -i/k for Burton-Miller)
    double near_ratio;              ///< Used when quad_mode == FIXED
    double far_ratio;               ///< Used when quad_mode == FIXED
    double quad_tol;                ///< Target relative integration tolerance (when quad_mode == ADAPTIVE)
    int32_t quad_max_depth;         ///< Max recursive subdivision depth for adaptive near-field quadrature
    int32_t quad_mode;              ///< PSPDirectBEMQuadMode
    double mesh_scale;              ///< Characteristic bounding diameter of the mesh (for fp32 cancellation bound)
    simd_double3 mesh_center;       ///< Mesh centroid subtracted before fp32 conversion on GPU
} PSPDirectBEMParams;

/* ========================================================================= *
 *  2D Direct BEM Kernels (Flat Segments, Centroid Collocation)
 * ========================================================================= */

/// Populate per-element adaptive safe radii (r_safe_far, r_safe_mid) from params.
void psp_direct_bem_2d_prepare(PSPDirectBEMElement2D *elements,
                               intptr_t count,
                               const PSPDirectBEMParams *params);

/// Compute O(N) diagonal entries A_ii using exact/singularity-subtracted self-element integrals.
void psp_direct_bem_2d_diagonal(const PSPDirectBEMElement2D *elements,
                                intptr_t count,
                                const PSPDirectBEMParams *params,
                                PSPDirectBEMComplex *diag_out);

/// Matrix-free Y = (accumulate ? Y : 0) + op(A) * X for column-major N x nrhs complex matrices.
void psp_direct_bem_2d_matvec(const PSPDirectBEMElement2D *elements,
                              const PSPDirectBEMComplex *diag,
                              intptr_t count,
                              const PSPDirectBEMParams *params,
                              bool accumulate,
                              enum CBLAS_TRANSPOSE trans,
                              intptr_t nrhs,
                              const PSPDirectBEMComplex *X,
                              intptr_t ldX,
                              PSPDirectBEMComplex *Y,
                              intptr_t ldY);

/// Add matrix-free inhomogeneous boundary-condition contribution into RHS column(s).
void psp_direct_bem_2d_add_bc_rhs(const PSPDirectBEMElement2D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params,
                                  intptr_t nrhs,
                                  PSPDirectBEMComplex *B,
                                  intptr_t ldB);

/// Evaluate incident monopole field (p_inc + beta * dp_inc/dn) at element centroids.
void psp_direct_bem_2d_incident_monopoles(const PSPDirectBEMElement2D *elements,
                                          intptr_t count,
                                          const PSPDirectBEMParams *params,
                                          const simd_double2 *sources,
                                          intptr_t ns,
                                          PSPDirectBEMComplex *B,
                                          intptr_t ldB);

/// Evaluate direct monopole Green's function G(x_r, x_s) between sources and receivers.
void psp_direct_bem_2d_monopole_field(PSPDirectBEMComplex wavenumber,
                                      const simd_double2 *sources,
                                      intptr_t ns,
                                      const simd_double2 *receivers,
                                      intptr_t nr,
                                      PSPDirectBEMComplex *out,
                                      intptr_t ldOut);

/// Evaluate scattered pressure field at arbitrary receiver points from solved (p, q).
void psp_direct_bem_2d_evaluate_field(const PSPDirectBEMElement2D *elements,
                                      intptr_t count,
                                      const PSPDirectBEMParams *params,
                                      const PSPDirectBEMComplex *p,
                                      intptr_t ldP,
                                      const PSPDirectBEMComplex *q,
                                      intptr_t ldQ,
                                      intptr_t nrhs,
                                      const simd_double2 *receivers,
                                      intptr_t nr,
                                      bool accumulate,
                                      PSPDirectBEMComplex *out,
                                      intptr_t ldOut);

/// Assemble full column-major N x N Direct BEM matrix A (only used when LU solver is explicitly chosen).
void psp_direct_bem_2d_assemble_dense(const PSPDirectBEMElement2D *elements,
                                      const PSPDirectBEMComplex *diag,
                                      intptr_t count,
                                      const PSPDirectBEMParams *params,
                                      PSPDirectBEMComplex *A_out,
                                      intptr_t ldA);

/* ========================================================================= *
 *  2D Indirect BEM Kernels (p_scat = c_V * V*phi + c_K * K*phi)
 * ========================================================================= */

/// Parameters controlling Indirect layer ansatz: p_scat = c_V * (V phi) + c_K * (K phi).
typedef struct {
    PSPDirectBEMComplex c_V; ///< Single-layer coefficient (1 for SL, 0 for DL, +i*k for Combined)
    PSPDirectBEMComplex c_K; ///< Double-layer coefficient (0 for SL, 1 for DL, 1 for Combined)
} PSPIndirectBEMAnsatz;

void psp_indirect_bem_2d_diagonal(const PSPDirectBEMElement2D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params,
                                  const PSPIndirectBEMAnsatz *ansatz,
                                  PSPDirectBEMComplex *diag_out);

void psp_indirect_bem_2d_matvec(const PSPDirectBEMElement2D *elements,
                                const PSPDirectBEMComplex *diag,
                                intptr_t count,
                                const PSPDirectBEMParams *params,
                                const PSPIndirectBEMAnsatz *ansatz,
                                bool accumulate,
                                enum CBLAS_TRANSPOSE trans,
                                intptr_t nrhs,
                                const PSPDirectBEMComplex *X,
                                intptr_t ldX,
                                PSPDirectBEMComplex *Y,
                                intptr_t ldY);

void psp_indirect_bem_2d_assemble_dense(const PSPDirectBEMElement2D *elements,
                                        const PSPDirectBEMComplex *diag,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        PSPDirectBEMComplex *A_out,
                                        intptr_t ldA);

void psp_indirect_bem_2d_evaluate_field(const PSPDirectBEMElement2D *elements,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        const PSPDirectBEMComplex *density,
                                        intptr_t ldD,
                                        intptr_t nrhs,
                                        const simd_double2 *receivers,
                                        intptr_t nr,
                                        bool accumulate,
                                        PSPDirectBEMComplex *out,
                                        intptr_t ldOut);

/* ========================================================================= *
 *  3D Direct BEM Kernels (Flat Triangles, Centroid Collocation)
 * ========================================================================= */

/// Populate per-element adaptive safe radii (r_safe_far, r_safe_mid, r_hybrid_sq_f32)
/// and return recommended GPU far-field rule order (1 for 1-pt centroid, 3 for 3-pt degree-2).
int32_t psp_direct_bem_3d_prepare(PSPDirectBEMElement3D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params);

/// Compute O(N) diagonal entries A_ii using analytic radial + 1D polar Gauss-Legendre integrals.
void psp_direct_bem_3d_diagonal(const PSPDirectBEMElement3D *elements,
                                intptr_t count,
                                const PSPDirectBEMParams *params,
                                PSPDirectBEMComplex *diag_out);

/// Matrix-free Y = (accumulate ? Y : 0) + op(A) * X for column-major N x nrhs complex matrices.
void psp_direct_bem_3d_matvec(const PSPDirectBEMElement3D *elements,
                              const PSPDirectBEMComplex *diag,
                              intptr_t count,
                              const PSPDirectBEMParams *params,
                              bool accumulate,
                              enum CBLAS_TRANSPOSE trans,
                              intptr_t nrhs,
                              const PSPDirectBEMComplex *X,
                              intptr_t ldX,
                              PSPDirectBEMComplex *Y,
                              intptr_t ldY);

/// Build compact CSR near-field index list of off-diagonal pairs where
/// `length_squared(float3(ci - center) - float3(cj - center)) <= r_hybrid_sq_f32[j]`.
/// Caller owns `*col_indices_out` and must free it with `free()`.
/// `row_starts_out` must have length `count + 1`. Returns total near-pair count (`nnz`).
intptr_t psp_direct_bem_3d_build_near_csr(const PSPDirectBEMElement3D *elements,
                                          intptr_t count,
                                          const PSPDirectBEMParams *params,
                                          intptr_t *row_starts_out,
                                          int32_t * _Nullable * _Nonnull col_indices_out);

/// Matrix-free CPU fp64 evaluation of self-diagonal + CSR near-field pairs ONLY:
/// Y = (accumulate ? Y : 0) + (D + A_near) * X.
/// Designed to compose additively with the Metal fp32 far-field kernel (`y = y_far + y_near`).
void psp_direct_bem_3d_matvec_near_csr(const PSPDirectBEMElement3D *elements,
                                       const PSPDirectBEMComplex *diag,
                                       intptr_t count,
                                       const PSPDirectBEMParams *params,
                                       const intptr_t *row_starts,
                                       const int32_t * _Nullable col_indices,
                                       bool accumulate,
                                       intptr_t nrhs,
                                       const PSPDirectBEMComplex *X,
                                       intptr_t ldX,
                                       PSPDirectBEMComplex *Y,
                                       intptr_t ldY);

/// Add matrix-free inhomogeneous boundary-condition contribution into RHS column(s).
void psp_direct_bem_3d_add_bc_rhs(const PSPDirectBEMElement3D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params,
                                  intptr_t nrhs,
                                  PSPDirectBEMComplex *B,
                                  intptr_t ldB);

/// Evaluate incident monopole field (p_inc + beta * dp_inc/dn) at element centroids.
void psp_direct_bem_3d_incident_monopoles(const PSPDirectBEMElement3D *elements,
                                          intptr_t count,
                                          const PSPDirectBEMParams *params,
                                          const simd_double3 *sources,
                                          intptr_t ns,
                                          PSPDirectBEMComplex *B,
                                          intptr_t ldB);

/// Evaluate direct monopole Green's function G(x_r, x_s) between sources and receivers.
void psp_direct_bem_3d_monopole_field(PSPDirectBEMComplex wavenumber,
                                      const simd_double3 *sources,
                                      intptr_t ns,
                                      const simd_double3 *receivers,
                                      intptr_t nr,
                                      PSPDirectBEMComplex *out,
                                      intptr_t ldOut);

/// Evaluate incident 3D oriented dipole field (p_inc + beta * dp_inc/dn) at element centroids
/// into column-major `count x nd` RHS matrix `B`, where
/// `p_inc(x) = -m_d · grad_x G_k(x, x_d) = (m_d · (x - x_d)) * (1 - i k r) / r^2 * G_k(r)`.
void psp_direct_bem_3d_incident_dipoles(const PSPDirectBEMElement3D *elements,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const simd_double3 *positions,
                                        const PSPDirectBEMComplex3 *moments,
                                        intptr_t nd,
                                        PSPDirectBEMComplex *B,
                                        intptr_t ldB);

/// Evaluate direct 3D oriented acoustic dipole pressure field at `receivers` (column-major `nr x nd`).
void psp_direct_bem_3d_dipole_field(PSPDirectBEMComplex wavenumber,
                                    const simd_double3 *positions,
                                    const PSPDirectBEMComplex3 *moments,
                                    intptr_t nd,
                                    const simd_double3 *receivers,
                                    intptr_t nr,
                                    PSPDirectBEMComplex *out,
                                    intptr_t ldOut);

/// Evaluate scattered pressure field at arbitrary receiver points from solved (p, q).
void psp_direct_bem_3d_evaluate_field(const PSPDirectBEMElement3D *elements,
                                      intptr_t count,
                                      const PSPDirectBEMParams *params,
                                      const PSPDirectBEMComplex *p,
                                      intptr_t ldP,
                                      const PSPDirectBEMComplex *q,
                                      intptr_t ldQ,
                                      intptr_t nrhs,
                                      const simd_double3 *receivers,
                                      intptr_t nr,
                                      bool accumulate,
                                      PSPDirectBEMComplex *out,
                                      intptr_t ldOut);

/// Evaluate scattered pressure field `out` and exact analytical directional gradient
/// `grad_out[r + c * ldGrad] = directions[r] · grad_x p_scat(receivers[r])` in a single pass.
/// `q` may be NULL (treated as zero normal flux on rigid scatterers); `grad_out` / `directions` may be NULL.
void psp_direct_bem_3d_evaluate_field_and_gradient(const PSPDirectBEMElement3D *elements,
                                                   intptr_t count,
                                                   const PSPDirectBEMParams *params,
                                                   const PSPDirectBEMComplex *p,
                                                   intptr_t ldP,
                                                   const PSPDirectBEMComplex * _Nullable q,
                                                   intptr_t ldQ,
                                                   intptr_t nrhs,
                                                   const simd_double3 *receivers,
                                                   const simd_double3 * _Nullable directions,
                                                   intptr_t nr,
                                                   bool accumulate,
                                                   PSPDirectBEMComplex *out,
                                                   intptr_t ldOut,
                                                   PSPDirectBEMComplex * _Nullable grad_out,
                                                   intptr_t ldGrad);

/// Assemble full column-major N x N Direct BEM matrix A (only used when LU solver is explicitly chosen).
void psp_direct_bem_3d_assemble_dense(const PSPDirectBEMElement3D *elements,
                                      const PSPDirectBEMComplex *diag,
                                      intptr_t count,
                                      const PSPDirectBEMParams *params,
                                      PSPDirectBEMComplex *A_out,
                                      intptr_t ldA);

/* ========================================================================= *
 *  3D Indirect BEM Kernels (p_scat = c_V * V*phi + c_K * K*phi)
 * ========================================================================= */

void psp_indirect_bem_3d_diagonal(const PSPDirectBEMElement3D *elements,
                                  intptr_t count,
                                  const PSPDirectBEMParams *params,
                                  const PSPIndirectBEMAnsatz *ansatz,
                                  PSPDirectBEMComplex *diag_out);

void psp_indirect_bem_3d_matvec(const PSPDirectBEMElement3D *elements,
                                const PSPDirectBEMComplex *diag,
                                intptr_t count,
                                const PSPDirectBEMParams *params,
                                const PSPIndirectBEMAnsatz *ansatz,
                                bool accumulate,
                                enum CBLAS_TRANSPOSE trans,
                                intptr_t nrhs,
                                const PSPDirectBEMComplex *X,
                                intptr_t ldX,
                                PSPDirectBEMComplex *Y,
                                intptr_t ldY);

void psp_indirect_bem_3d_matvec_near_csr(const PSPDirectBEMElement3D *elements,
                                         const PSPDirectBEMComplex *diag,
                                         intptr_t count,
                                         const PSPDirectBEMParams *params,
                                         const PSPIndirectBEMAnsatz *ansatz,
                                         const intptr_t *row_starts,
                                         const int32_t * _Nullable col_indices,
                                         bool accumulate,
                                         intptr_t nrhs,
                                         const PSPDirectBEMComplex *X,
                                         intptr_t ldX,
                                         PSPDirectBEMComplex *Y,
                                         intptr_t ldY);

void psp_indirect_bem_3d_assemble_dense(const PSPDirectBEMElement3D *elements,
                                        const PSPDirectBEMComplex *diag,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        PSPDirectBEMComplex *A_out,
                                        intptr_t ldA);

void psp_indirect_bem_3d_evaluate_field(const PSPDirectBEMElement3D *elements,
                                        intptr_t count,
                                        const PSPDirectBEMParams *params,
                                        const PSPIndirectBEMAnsatz *ansatz,
                                        const PSPDirectBEMComplex *density,
                                        intptr_t ldD,
                                        intptr_t nrhs,
                                        const simd_double3 *receivers,
                                        intptr_t nr,
                                        bool accumulate,
                                        PSPDirectBEMComplex *out,
                                        intptr_t ldOut);

/// Evaluate Indirect 3D BEM RHS columns (`count x nd` column-major) for `nd` oriented acoustic dipoles
/// (Dirichlet: `bc_val - p_inc`; Neumann: `bc_val - dp_inc/dn`; Robin: `bc_val - (dp_inc/dn - alpha * p_inc)`).
void psp_indirect_bem_3d_incident_dipoles(const PSPDirectBEMElement3D *elements,
                                          intptr_t count,
                                          const PSPDirectBEMParams *params,
                                          const simd_double3 *positions,
                                          const PSPDirectBEMComplex3 *moments,
                                          intptr_t nd,
                                          PSPDirectBEMComplex *B,
                                          intptr_t ldB);

/// SIMD-accelerated 7-point Dunavant double-layer scattered-field evaluator with inner/outer separation
/// for `BEM.synthesizeOpenScreenCQ`:
/// - `density`: column-major `[count * nrhs]` (`density[z * count + j]`)
/// - `receivers`: `[nr]`
/// - `w_inner`: `[nrhs * nr * count]` (`w_inner[(z * nr + r) * count + j]`)
/// - `p_scat_dir`: column-major `[nr * nrhs]` (`p_scat_dir[z * nr + r]`, weighted by `1 - w_inner`)
/// - `p_scat_refl`: column-major `[nr * nrhs]` (`p_scat_refl[z * nr + r]`, weighted by `w_inner`)
void psp_indirect_bem_3d_evaluate_split_3d(const PSPDirectBEMElement3D *elements,
                                           intptr_t count,
                                           PSPDirectBEMComplex wavenumber,
                                           const PSPDirectBEMComplex *density,
                                           intptr_t nrhs,
                                           const simd_double3 *receivers,
                                           intptr_t nr,
                                           const double *w_inner,
                                           PSPDirectBEMComplex *p_scat_dir,
                                           PSPDirectBEMComplex *p_scat_refl);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_PSP_DIRECT_BEM_H */

//
//  gmres.c
//  MUTE
//
//  Created by Kota on 6/18/26.
//
#include"module.h"
#include"lu_solver.h"
#include"gmres.h"
__attribute__((always_inline, __overloadable__))
gmres_t const * __nullable const gmres_create(intptr_t const m, intptr_t const n,
                                              void(^__attribute__((noescape))__nonnull matrix)(__complex double * __nonnull const, intptr_t const)) {
    return (gmres_t const * __nullable)lu_solver_create(m, n, matrix);
}
__attribute__((always_inline, __overloadable__))
intptr_t const gmres_solve(gmres_t const * __nonnull const object, intptr_t const nrhs,
                           __complex double const * __nonnull const b, intptr_t const ldb,
                           __complex double       * __nonnull const x, intptr_t const ldx) {
    return lu_solver_solve((lu_solver_t const * __nonnull)object, nrhs, b, ldb, x, ldx);
}
__attribute__((always_inline, __overloadable__))
void gmres_multiply(gmres_t const * __nonnull const object,
                    intptr_t const nrhs,
                    __complex double const * __nonnull const x, intptr_t const ldx,
                    __complex double       * __nonnull const y, intptr_t const ldy) {
    lu_solver_multiply((lu_solver_t const * __nonnull)object, nrhs, x, ldx, y, ldy);
}
__attribute__((always_inline, __overloadable__))
void gmres_destroy(gmres_t const * __nonnull const object) {
    lu_solver_destroy((lu_solver_t const * __nonnull)object);
}

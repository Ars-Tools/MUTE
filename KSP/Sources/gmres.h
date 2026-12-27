//
//  gmres.h
//  MUTE
//
//  Created by Kota on 6/18/26.
//
#include<Accelerate/Accelerate.h>
typedef struct {
    intptr_t const m;
    intptr_t const n;
    intptr_t const * __nonnull const ipivot;
    __complex double const * __nonnull const matrix;
} gmres_t;
__attribute__((always_inline, __overloadable__))
gmres_t const * __nullable const gmres_create(intptr_t const m, intptr_t const n,
                                              void(^__attribute__((noescape))__nonnull)(__complex double * __nonnull const, intptr_t const));
__attribute__((always_inline, __overloadable__))
intptr_t const gmres_solve(gmres_t const * __nonnull const object, intptr_t const nrhs,
                           __complex double const * __nonnull const b, intptr_t const ldx,
                           __complex double       * __nonnull const x, intptr_t const ldb);
__attribute__((always_inline, __overloadable__))
void gmres_multiply(gmres_t const * __nonnull const object,
                    intptr_t const nrhs,
                    __complex double const * __nonnull const x, intptr_t const ldx,
                    __complex double       * __nonnull const y, intptr_t const ldy);
__attribute__((always_inline, __overloadable__))
void gmres_destroy(gmres_t const * __nonnull const object);

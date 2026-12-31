//
//  dft_priv.h
//  MUTE
//
#ifndef KSP_DFT_PRIV_H
#define KSP_DFT_PRIV_H

#include<simd/simd.h>
#include"module.h"
#include"mkl+arithmetic.h"
#include"mkl+fma.h"
#include"vforce+trigonometric.h"
#include"dft.h"

__attribute__((visibility("hidden"), always_inline)) static inline
intptr_t const dft_isqrt(intptr_t const x) {
    if ( x <= 1 ) return x;
    register intptr_t x0 = x / 2;
    register intptr_t x1 = ( x0 + x / x0 ) / 2;
    while ( x1 < x0 ) {
        x0 = x1;
        x1 = (x0 + x / x0) / 2;
    }
    return x0;
}

__attribute__((visibility("hidden"), always_inline)) static inline
intptr_t const dft_ilog2n(intptr_t const x) {
    return x <= 1 ? 0 : (intptr_t)(sizeof(x) * 8 - __builtin_clzl((unsigned long)x) - 1);
}

#ifndef DEBUG
intptr_t const pf(intptr_t value, intptr_t * __nonnull const prime);
intptr_t const pd(intptr_t value, intptr_t * __nonnull const prime);
#endif

__attribute__((visibility("hidden"), always_inline, overloadable)) static inline
__complex double const dft_scale(dft_scale_t const mode, double const count) {
    switch ( mode ) {
        case DFT_SCALE_ONE:
            return 1;
        case DFT_SCALE_ONE_OVER_N:
            return simd_recip(count);
        case DFT_SCALE_ONE_OVER_SQRT_N:
            return simd_rsqrt(count);
    }
}

__attribute__((visibility("hidden"), always_inline, overloadable)) static inline
void dft_create_table(intptr_t const count,
                      __complex double * __nonnull const table) {
    double * __nonnull const r = &__real(*table);
    double * __nonnull const i = &__imag(*table);
    __fill__(1, r, 2, count);
    __ramp__(0, -2 * M_PI / count, i, 2, count);
    vDSP_polarD(r, 2, r, 2, count);
}

__attribute__((visibility("hidden"), always_inline, overloadable)) static inline
void dft_create_table(intptr_t const rows, intptr_t const cols,
                      __complex double * __nonnull const table, intptr_t const ld) {
    __complex double static const c_one = 1.0;
    double * __nonnull const edx = &__real(*table);
    double * __nonnull const edy = edx + ld;
    for ( register intptr_t col = 1 ; col < cols ; ++ col ) {
        __ramp__(0, -2 * col, edx, 1, rows);
        __vsdiv__(edx, 1, rows, edx, 1, rows);
        vvsinpi(edx, edy, rows);
        vvcospi(edx, edx, rows);
        vDSP_ztocD(&(DSPDoubleSplitComplex const) {
            .realp = edx,
            .imagp = edy
        }, 1, (DSPDoubleComplex *)(void *)(table + col * ld), 2, rows);
    }
    vDSP_zvfillD(&(DSPDoubleSplitComplex const) {
        .realp = (double *)&__real(c_one),
        .imagp = (double *)&__imag(c_one)
    }, &(DSPDoubleSplitComplex const) {
        .realp = &__real(*table),
        .imagp = &__imag(*table)
    }, 2, rows);
}

__attribute__((overloadable, visibility("hidden"))) static inline
void dft_dump_dense(FILE * __nonnull const output,
                    intptr_t const rows, intptr_t const cols,
                    __complex double const * __nonnull const dense, intptr_t const ld) {
    fprintf(output, "[");
    for ( intptr_t row = 0 ; row < rows ; ++ row ) {
        fprintf(output, "%s[", row ? ",\r\n " : "");
        for ( intptr_t col = 0 ; col < cols ; ++ col ) {
            register double const
            r = __real(dense[col*ld+row]),
            i = __imag(dense[col*ld+row]);
            fprintf(output, "%s", col ? ", " : "");
            if ( i < 0 )
                fprintf(output, "%lf-%lfj", r, fabs(i));
            else if ( 0 < i )
                fprintf(output, "%lf+%lfj", r, fabs(i));
            else
                fprintf(output, "%lf", r);
        }
        fprintf(output, "]");
    }
    fprintf(output, "]\r\n");
}

#endif

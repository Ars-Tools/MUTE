//
//  dft+bdft.c
//  MUTE
//
#include"dft_priv.h"

// MARK: BFS
__attribute__((overloadable))
bdft_t const * __nonnull const bdft_create(intptr_t const * __nonnull const count) {
    intptr_t depth = 0;
    while ( 1 < count[++depth] );
    bdft_t * __nonnull const object = __malloc__(sizeof(bdft_t const) + depth * sizeof(sparse_matrix_double_complex const));
    *(intptr_t*__nonnull const)&object->count = depth;
    sparse_index * __nonnull const O = __malloc__(*count*(3 * sizeof(sparse_index const) + MAX(sizeof(sparse_index const), sizeof(__complex double const))));
    sparse_index * __nonnull const P = O + 1 ** count;
    sparse_index * __nonnull const Q = O + 2 ** count;
    sparse_index * __nonnull const R = O + 3 ** count;
    memset(O, 0, *count * sizeof(sparse_index const));
    for ( register intptr_t i = 0 ; i < object->count ; ++ i ) {
        intptr_t const m = count[i];
        intptr_t const k = count[i+1];
        assert(m % k == 0);
        intptr_t const n = m / k;
        *(sparse_matrix_double_complex*__nonnull const)(object->prime + i) = sparse_matrix_create_double_complex(*count, *count);
        for ( register intptr_t c = 0 ; c < n ; ++ c ) {
            register __complex double * __nonnull const V = (__complex double * __nonnull const)R;
            register sparse_dimension U = 0;
            for ( register intptr_t r = 0 ; r < m ; ++ r ) {
                __complex double e = 0;
                sincospi(-2.0 * c * r / m, &__imag(e), &__real(e));
                for ( register intptr_t j = 0 ; j < *count ; j += m, ++ U ) {
                    P[U] = j + r;
                    Q[U] = j + c * k + r % k;
                    V[U] = e;
                }
            }
            sparse_insert_entries_double_complex(object->prime[i], U, V, P, Q);
        }
        for ( register intptr_t c = 0, C = *count / m ; c < C ; ++ c ) {
            O[c] *= n;
            for ( register intptr_t r = 1, R_cnt = n ; r < R_cnt ; ++ r )
                O[c+r*C] = O[c] + r;
        }
    }
    for ( register intptr_t s = 0, S = *count ; s < S ; ++ s ) {
        Q[s] = s;
        R[s] = s;
    }
    for ( register intptr_t s = 0, S = *count ; s < S ; ++ s ) {
        intptr_t const t = P[s] = R[O[s]];
        if ( t != s ) {
            intptr_t const u = Q[s];
            intptr_t const v = Q[t];
            Q[s] = v;
            Q[t] = u;
            R[u] = t;
            R[v] = s;
        }
    }
    sparse_permute_cols_double_complex(object->prime[object->count-1], P);
    for ( register intptr_t k = 0, K = object->count ; k < K ; ++ k )
        sparse_commit(object->prime[k]);
    __free__(O);
    return object;
}
__attribute__((overloadable))
bdft_t const * __nonnull const bdft_create(intptr_t const count) {
    intptr_t prime[66];
    intptr_t const found = pd(count, prime);
    assert(found <= 65);
    return bdft_create(prime);
}
__attribute__((overloadable))
void dft_dump(bdft_t const * __nonnull const object) {
    FILE * __nonnull const output = stderr;
    for ( intptr_t j = 0, J = object->count ; j < J ; ++ j ) {
        sparse_matrix_double_complex const w = object->prime[j];
        intptr_t const m = sparse_get_matrix_number_of_rows(w);
        intptr_t const n = sparse_get_matrix_number_of_columns(w);
        assert(m == n);
        __complex double * __nonnull const W = __malloc__(2 * m * n * sizeof(__complex double const));
        __complex double * __nonnull const B = W + 0 * m * n;
        __complex double * __nonnull const C = W + 1 * m * n;
        memset(W, 0, 2 * m * n * sizeof(__complex double const));
        for ( intptr_t k = 0, K = MIN(m, n) ; k < K ; ++ k )
            B[k*K+k] = 1;
        sparse_matrix_product_dense_double_complex(CblasRowMajor,
                                                   CblasNoTrans,
                                                   m,
                                                   1,
                                                   w,
                                                   B, n,
                                                   C, n);
        fprintf(output, "Op[%ld]=[\r\n", j);
        for ( intptr_t r = 0 ; r < m ; ++ r ) {
            fprintf(output, "\t[%.2lf%c%.2lfj", __real(C[r*n]), __imag(C[r*n])<0?'-':'+', fabs(__imag(C[r*n])));
            for ( intptr_t c = 1 ; c < n ; ++ c)
                fprintf(output, ",%.2lf%c%.2lfj", __real(C[r*n+c]), __imag(C[r*n+c])<0?'-':'+', fabs(__imag(C[r*n+c])));
            fprintf(output, "],\r\n");
        }
        fprintf(output, "]\r\n");
        __free__(W);
    }
}
__attribute__((overloadable))
void dft_destroy(bdft_t const * __nonnull const object) {
    for ( intptr_t k = 0, K = object->count ; k < K ; ++ k )
        sparse_matrix_destroy(object->prime[k]);
    __free__(object);
}

// MARK: Interleaved
__attribute__((always_inline, overloadable))
void dft_forward(bdft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x,
                 __complex double       * __nonnull const y,
                 __complex double       * __nullable w) {
    dft_forward(object, scale, x, 1, y, 1, w);
}
__attribute__((always_inline, overloadable))
void dft_inverse(bdft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x,
                 __complex double       * __nonnull const y,
                 __complex double       * __nullable w) {
    dft_inverse(object, scale, x, 1, y, 1, w);
}
__attribute__((always_inline, overloadable))
void dft_forward(bdft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double       * __nullable w) {
    intptr_t const count = dft_count(object);
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(count * 2 * sizeof(__complex double const));
    assert(w);
    __complex double * __nonnull const z[] = {w, w + count};
    __copy__(x, incx, z[object->count&1], 1, count);
    for ( register intptr_t k = object->count ; 0 < k -- ; )
        sparse_matrix_vector_product_dense_double_complex(CblasNoTrans, 1, object->prime[k],
                                                          z[(~k)&1], 1,
                                                          memset(z[k&1], 0, count * sizeof(__complex double const)), 1);
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            vDSP_div(&__real(*z[0]), 1, factor, &__real(*z[0]), 1, 2 * count);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            vDSP_mul(&__real(*z[0]), 1, factor, &__real(*z[0]), 1, 2 * count);
        } break;
    }
    __copy__(z[0], 1, y, incy, count);
    if ( own_w )
        __free__(w);
}
__attribute__((always_inline, overloadable))
void dft_inverse(bdft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double       * __nullable w) {
    intptr_t const count = dft_count(object);
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(count * 2 * sizeof(__complex double const));
    assert(w);
    __complex double * __nonnull const z[] = {w, w + count};
    __copy__(x, incx, z[0], 1, count);
    for ( register intptr_t k = 0 ; k < object->count ; ++ k )
        sparse_matrix_vector_product_dense_double_complex(CblasConjTrans, 1, object->prime[k],
                                                          z[k&1], 1,
                                                          memset(z[(~k)&1], 0, count * sizeof(__complex double const)), 1);
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            vDSP_div(&__real(*z[object->count&1]), 1, factor, &__real(*z[object->count&1]), 1, 2 * count);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            vDSP_mul(&__real(*z[object->count&1]), 1, factor, &__real(*z[object->count&1]), 1, 2 * count);
        } break;
    }
    __copy__(z[object->count&1], 1, y, incy, count);
    if ( own_w )
        __free__(w);
}
__attribute__((always_inline, overloadable))
void dft_forward(bdft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const n,
                 __complex double const * __nonnull const x, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const ldy,
                 __complex double       * __nullable w) {
    intptr_t const count = dft_count(object);
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(count * n * 2 * sizeof(__complex double const));
    assert(w);
    __complex double * __nonnull const z[] = {w, w + count * n};
    __mcopy__(x, ldx, z[object->count&1], count, n, count);
    for ( register intptr_t k = object->count ; 0 < k -- ; )
        sparse_matrix_product_dense_double_complex(CblasColMajor, CblasNoTrans, n, 1, object->prime[k],
                                                   z[(~k)&1], count,
                                                   memset(z[k&1], 0, count * n * sizeof(__complex double const)), count);
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            vDSP_div(&__real(*z[0]), 1, factor, &__real(*z[0]), 1, 2 * n * count);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            vDSP_mul(&__real(*z[0]), 1, factor, &__real(*z[0]), 1, 2 * n * count);
        } break;
    }
    __mcopy__(z[0], count, y, ldy, n, count);
    if ( own_w )
        __free__(w);
}
__attribute__((overloadable))
void dft_inverse(bdft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const n,
                 __complex double const * __nonnull const x, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const ldy,
                 __complex double       * __nullable w) {
    intptr_t const count = dft_count(object);
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(count * n * 2 * sizeof(__complex double const));
    assert(w);
    __complex double * __nonnull const z[] = {w, w + count * n};
    __mcopy__(x, ldx, z[object->count&1], count, n, count);
    __conj__(z[object->count&1], 1, z[object->count&1], 1, n * count);
    for ( register intptr_t k = object->count ; 0 < k -- ; )
        sparse_matrix_product_dense_double_complex(CblasColMajor, CblasNoTrans, n, 1, object->prime[k],
                                                   z[(~k)&1], count,
                                                   memset(z[k&1], 0, count * n * sizeof(__complex double const)), count);
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            vDSP_div(&__real(*z[0]), 1, factor, &__real(*z[0]), 1, 2 * n * count);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            vDSP_mul(&__real(*z[0]), 1, factor, &__real(*z[0]), 1, 2 * n * count);
        } break;
    }
    __conj__(z[0], 1, z[0], 1, n * count);
    __mcopy__(z[0], count, y, ldy, n, count);
    if ( own_w )
        __free__(w);
}

// MARK: BDFT-Split
__attribute__((always_inline, overloadable))
void dft_forward(bdft_t const * __nonnull const object, dft_scale_t const scale,
                 double const * __nonnull const xr,
                 double const * __nonnull const xi,
                 double       * __nonnull const yr,
                 double       * __nonnull const yi,
                 __complex double * __nullable const workspace) {
    dft_forward(object, scale, xr, xi, 1, yr, yi, 1, workspace);
}
__attribute__((always_inline, overloadable))
void dft_inverse(bdft_t const * __nonnull const object, dft_scale_t const scale,
                 double const * __nonnull const xr,
                 double const * __nonnull const xi,
                 double       * __nonnull const yr,
                 double       * __nonnull const yi,
                 __complex double * __nullable const workspace) {
    dft_inverse(object, scale, xr, xi, 1, yr, yi, 1, workspace);
}
__attribute__((always_inline, overloadable))
void dft_forward(bdft_t const * __nonnull const object, dft_scale_t const scale,
                 double const * __nonnull const xr, double const * __nonnull const xi, intptr_t const incx,
                 double       * __nonnull const yr, double       * __nonnull const yi, intptr_t const incy,
                 __complex double       * __nullable w) {
    intptr_t const count = dft_count(object);
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(count * 2 * sizeof(__complex double const));
    assert(w);
    __complex double * __nonnull const z[] = {w, w + count};
    __copy__(xr, incx, &__real(*z[object->count&1]), 2, count);
    __copy__(xi, incx, &__imag(*z[object->count&1]), 2, count);
    for ( register intptr_t k = object->count ; 0 < k -- ; )
        sparse_matrix_vector_product_dense_double_complex(CblasNoTrans, 1, object->prime[k],
                                                          z[(~k)&1], 1,
                                                          memset(z[k&1], 0, count * sizeof(__complex double const)), 1);
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N:
            vDSP_mul(&__real(*z[0]), 1, simd_recip((double const)count), &__real(*z[0]), 1, 2 * count);
            break;
        case DFT_SCALE_ONE_OVER_SQRT_N:
            vDSP_mul(&__real(*z[0]), 1, simd_rsqrt((double const)count), &__real(*z[0]), 1, 2 * count);
            break;
    }
    __copy__(&__real(*z[0]), 2, yr, incy, count);
    __copy__(&__imag(*z[0]), 2, yi, incy, count);
    if ( own_w )
        __free__(w);
}
__attribute__((always_inline, overloadable))
void dft_inverse(bdft_t const * __nonnull const object, dft_scale_t const scale,
                 double const * __nonnull const xr, double const * __nonnull const xi, intptr_t const incx,
                 double       * __nonnull const yr, double       * __nonnull const yi, intptr_t const incy,
                 __complex double       * __nullable w) {
    intptr_t const count = dft_count(object);
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(count * 2 * sizeof(__complex double const));
    assert(w);
    __complex double * __nonnull const z[] = {w, w + count};
    __copy__(xr, incx, &__real(*z[0]), 2, count);
    __copy__(xi, incx, &__imag(*z[0]), 2, count);
    for ( register intptr_t k = 0 ; k < object->count ; ++ k )
        sparse_matrix_vector_product_dense_double_complex(CblasConjTrans, 1, object->prime[k],
                                                          z[k&1], 1,
                                                          memset(z[(~k)&1], 0, count * sizeof(__complex double const)), 1);
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N:
            vDSP_mul(&__real(*z[object->count&1]), 1, simd_recip((double const)count), &__real(*z[object->count&1]), 1, 2 * count);
            break;
        case DFT_SCALE_ONE_OVER_SQRT_N:
            vDSP_mul(&__real(*z[object->count&1]), 1, simd_rsqrt((double const)count), &__real(*z[object->count&1]), 1, 2 * count);
            break;
    }
    __copy__(&__real(*z[object->count&1]), 2, yr, incy, count);
    __copy__(&__imag(*z[object->count&1]), 2, yi, incy, count);
    if ( own_w )
        __free__(w);
}
__attribute__((always_inline, overloadable))
void dft_forward(bdft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const n,
                 double const * __nonnull const xr, double const * __nonnull const xi, intptr_t const ldx,
                 double       * __nonnull const yr, double       * __nonnull const yi, intptr_t const ldy,
                 __complex double       * __nullable w) {
    intptr_t const count = dft_count(object);
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(count * n * 2 * sizeof(__complex double const));
    assert(w);
    __complex double * __nonnull const z[] = {w, w + count * n};
    for ( register intptr_t k = 0 ; k < n ; ++ k )
        __copy__(xr + k * ldx, 1, &__real(*z[object->count&1]) + 2 * k * count, 2, count),
        __copy__(xi + k * ldx, 1, &__imag(*z[object->count&1]) + 2 * k * count, 2, count);
    for ( register intptr_t k = object->count ; 0 < k -- ; )
        sparse_matrix_product_dense_double_complex(CblasColMajor, CblasNoTrans, n, 1, object->prime[k],
                                                   z[(~k)&1], count,
                                                   memset(z[k&1], 0, count * n * sizeof(__complex double const)), count);
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N:
            vDSP_mul(&__real(*z[0]), 1, simd_recip((double const)count), &__real(*z[0]), 1, 2 * count * n);
            break;
        case DFT_SCALE_ONE_OVER_SQRT_N:
            vDSP_mul(&__real(*z[0]), 1, simd_rsqrt((double const)count), &__real(*z[0]), 1, 2 * count * n);
            break;
    }
    for ( register intptr_t k = 0 ; k < n ; ++ k )
        __copy__(&__real(*z[0]) + 2 * k * count, 2, yr + k * ldy, 1, count),
        __copy__(&__imag(*z[0]) + 2 * k * count, 2, yi + k * ldy, 1, count);
    if ( own_w )
        __free__(w);
}
__attribute__((always_inline, overloadable))
void dft_inverse(bdft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const n,
                 double const * __nonnull const xr, double const * __nonnull const xi, intptr_t const ldx,
                 double       * __nonnull const yr, double       * __nonnull const yi, intptr_t const ldy,
                 __complex double       * __nullable w) {
    intptr_t const count = dft_count(object);
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(count * n * 2 * sizeof(__complex double const));
    assert(w);
    __complex double * __nonnull const z[] = {w, w + count * n};
    for ( register intptr_t k = 0 ; k < n ; ++ k )
        vDSP_zvconjD(&(DSPDoubleSplitComplex const) {
            .realp = (double *)(xr + k * ldx),
            .imagp = (double *)(xi + k * ldx)
        }, 1, &(DSPDoubleSplitComplex const) {
            .realp = &__real(*z[object->count&1]) + 2 * k * count,
            .imagp = &__imag(*z[object->count&1]) + 2 * k * count,
        }, 2, count);
    for ( register intptr_t k = object->count ; 0 < k -- ; )
        sparse_matrix_product_dense_double_complex(CblasColMajor, CblasNoTrans, n, 1, object->prime[k],
                                                   z[(~k)&1], count,
                                                   memset(z[k&1], 0, count * n * sizeof(__complex double const)), count);
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N:
            vDSP_mul(&__real(*z[0]), 1, simd_recip((double const)count), &__real(*z[0]), 1, 2 * count * n);
            break;
        case DFT_SCALE_ONE_OVER_SQRT_N:
            vDSP_mul(&__real(*z[0]), 1, simd_rsqrt((double const)count), &__real(*z[0]), 1, 2 * count * n);
            break;
    }
    for ( register intptr_t k = 0 ; k < n ; ++ k )
        vDSP_zvconjD(&(DSPDoubleSplitComplex const) {
            .realp = &__real(*z[0]) + 2 * k * count,
            .imagp = &__imag(*z[0]) + 2 * k * count
        }, 2, &(DSPDoubleSplitComplex const) {
            .realp = yr + k * ldy,
            .imagp = yi + k * ldy
        }, 1, count);
    if ( own_w )
        __free__(w);
}

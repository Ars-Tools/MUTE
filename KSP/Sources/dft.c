//
//  dft.c
//  MUTE
//
//  Created by Kota on 8/28/R7.
//
#include"dft_priv.h"

__attribute__((visibility("hidden")))
static intptr_t const _[] = {0, 1, 2};
__attribute__((visibility("hidden")))
static __complex double const zero = 0.0;
__attribute__((visibility("hidden")))
static __complex double const one = 1.0;

// MARK: Integer Factorization
intptr_t const pf(register intptr_t value, intptr_t * __nonnull const prime) {
    intptr_t const limit = dft_isqrt(value + 1);
    intptr_t const denom = MAX((intptr_t)1, dft_ilog2n(limit));
    intptr_t const cap = MAX((intptr_t)4, 13 * limit / denom / 7 + 2);
    intptr_t * __nonnull const sieve = __malloc__(sizeof(intptr_t const) * (size_t)cap);
    register intptr_t count = 0, found = 0;
    *sieve = 3;
    while ( value % 2 == 0 )
        value /= prime[count++] = 2;
    while ( 1 < value ) if ( limit < sieve[found] )
        value ^= prime[count++] = value;
    else if ( value % sieve[found] == 0 )
        value /= prime[count++] = sieve[found];
    else for ( register intptr_t prima = sieve[found] + 2 ; ; prima += 2 ) {
        register bool proof = true;
        for ( register intptr_t index = 0, upper = dft_isqrt(prima) + 1 ; proof && sieve[index] < upper ; ++ index )
            proof &= prima % sieve[index] != 0;
        if ( proof && (sieve[++found] = prima) )
            break;
    }
    __free__(sieve);
    return count;
}

intptr_t const pd(register intptr_t const value, intptr_t * __nonnull const prime) {
    intptr_t const limit = dft_isqrt(value) + 1;
    intptr_t const denom = MAX((intptr_t)1, dft_ilog2n(limit));
    intptr_t const cap = MAX((intptr_t)4, 13 * limit / denom / 7 + 2);
    intptr_t * __nonnull const sieve = __malloc__(sizeof(intptr_t const) * (size_t)cap);
    register intptr_t count = 0, found = 0;
    sieve[0] = 3;
    *prime = value;
    while ( prime[count] % 2 == 0 )
        ++ count, prime[count] = prime[count-1] / 2;
    while ( 1 < prime[count] ) if ( limit < sieve[found] )
        ++ count, prime[count] = 1;
    else if ( prime[count] % sieve[found] == 0 )
        ++ count, prime[count] = prime[count-1] / sieve[found];
    else for ( register bool proof = (++ found, sieve[found] = sieve[found-1], false) ; !proof ; )
        for ( register intptr_t const upper = dft_isqrt(sieve[found] += 2), * __nonnull trial = (proof=true,sieve) ; proof && *trial < upper ; ++ trial )
            proof = proof && sieve[found] % *trial;
    assert(prime[count] == 1);
    __free__(sieve);
    return count + 1;
}

// MARK: DIT
__attribute__((visibility("hidden"), always_inline, overloadable)) static inline
void dit_forward(__complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double const * __nonnull const z, intptr_t const ldz,
                 __complex double       * __nonnull const w,
                 intptr_t const * __nonnull const prime,
                 void(^invoke)(__complex double const * __nonnull const, intptr_t const,
                               __complex double       * __nonnull const, intptr_t const,
                               intptr_t const)) {
    switch ( prime[1] ) {
        case 0:
            abort();
        case 1:
            invoke(x, incx, y, incy, prime[0]);
            break;
        default: {
            intptr_t const n = prime[0];
            intptr_t const h = prime[1];
            intptr_t const p = n / h;
            intptr_t const incz = ldz / n;
            for ( intptr_t r = 0 ; r < p ; ++ r ) {
                dit_forward(x + r * incx, p * incx,
                            w, 1,
                            z, ldz,
                            w + h,
                            prime + 1,
                            invoke);
                for ( intptr_t j = 0 ; j < p ; ++ j ) {
                    __complex double       * const blk = y + j * h * incy;
                    __complex double const * const col = z + (j * h * incz) + r * ldz;
                    if (r == 0)
                        zcopy_(&h, w, &1[_], blk, &incy);
                    else
                        vDSP_zvmaD(&(DSPDoubleSplitComplex const) {
                            .realp = (double *)&__real(*col),
                            .imagp = (double *)&__imag(*col)
                        }, 2 * incz, &(DSPDoubleSplitComplex const) {
                            .realp = &__real(*w),
                            .imagp = &__imag(*w)
                        }, 2, &(DSPDoubleSplitComplex const) {
                            .realp = &__real(*blk),
                            .imagp = &__imag(*blk)
                        }, 2 * incy, &(DSPDoubleSplitComplex const) {
                            .realp = &__real(*blk),
                            .imagp = &__imag(*blk)
                        }, 2 * incy, h);
                }
            }
            break;
        }
    }
}

__attribute__((visibility("hidden"), always_inline, overloadable)) static inline
void dit_inverse(__complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double const * __nonnull const z, intptr_t const ldz,
                 __complex double       * __nonnull const w,
                 intptr_t const * __nonnull const prime,
                 void(^invoke)(__complex double const * __nonnull const, intptr_t const,
                               __complex double       * __nonnull const, intptr_t const,
                               intptr_t const)) {
    switch ( prime[1] ) {
        case 0:
            abort();
        case 1:
            invoke(x, incx, y, incy, prime[0]);
            break;
        default: {
            intptr_t const n = prime[0];
            intptr_t const h = prime[1];
            intptr_t const p = n / h;
            intptr_t const incz = ldz / n;
            for ( intptr_t r = 0 ; r < p ; ++ r ) {
                dit_inverse(x + r * incx, p * incx,
                            w, 1,
                            z, ldz,
                            w + h,
                            prime + 1,
                            invoke);
                for ( intptr_t j = 0 ; j < p ; ++ j ) {
                    __complex double       * const blk = y + j * h * incy;
                    __complex double const * const col = z + (j * h * incz) + r * ldz;
                    if (r == 0)
                        zcopy_(&h, w, &1[_], blk, &incy);
                    else
                        vDSP_zvcmaD(&(DSPDoubleSplitComplex const) {
                            .realp = (double *)&__real(*col),
                            .imagp = (double *)&__imag(*col)
                        }, 2 * incz, &(DSPDoubleSplitComplex const) {
                            .realp = &__real(*w),
                            .imagp = &__imag(*w)
                        }, 2, &(DSPDoubleSplitComplex const) {
                            .realp = &__real(*blk),
                            .imagp = &__imag(*blk)
                        }, 2 * incy, &(DSPDoubleSplitComplex const) {
                            .realp = &__real(*blk),
                            .imagp = &__imag(*blk)
                        }, 2 * incy, h);
                }
            }
            break;
        }
    }
}

__attribute__((visibility("hidden"), always_inline, overloadable)) static inline
void dit_forward(__complex double const * __nonnull const x, intptr_t const incx, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const incy, intptr_t const ldy,
                 __complex double const * __nonnull const z, intptr_t const ldz,
                 __complex double       * __nonnull const w,
                 intptr_t const * __nonnull const prime, intptr_t const nrhs,
                 void(^invoke)(__complex double const * __nonnull const, intptr_t const, intptr_t const,
                               __complex double       * __nonnull const, intptr_t const, intptr_t const,
                               intptr_t const, intptr_t const)) {
    switch ( prime[1] ) {
        case 0:
            abort();
        case 1:
            invoke(x, incx, ldx,
                   y, incy, ldy,
                   prime[0], nrhs);
            break;
        default: {
            intptr_t const n = prime[0];
            intptr_t const h = prime[1];
            intptr_t const p = n / h;
            intptr_t const incz = ldz / n;
            for ( intptr_t r = 0 ; r < p ; ++ r ) {
                dit_forward(x + r * incx, p * incx, ldx,
                            w, 1, h,
                            z, ldz,
                            w + h * nrhs,
                            prime + 1, nrhs,
                            invoke);
                for ( intptr_t j = 0 ; j < p ; ++ j ) {
                    __complex double const * const col = z + (j * h * incz) + r * ldz;
                    for ( intptr_t c = 0 ; c < nrhs ; ++ c ) {
                        __complex double       * const blk = y + j * h * incy + c * ldy;
                        __complex double const * const wc  = w + c * h;
                        if (r == 0)
                            zcopy_(&h, wc, &1[_], blk, &incy);
                        else
                            vDSP_zvmaD(&(DSPDoubleSplitComplex const) {
                                .realp = (double *)&__real(*col),
                                .imagp = (double *)&__imag(*col)
                            }, 2 * incz, &(DSPDoubleSplitComplex const) {
                                .realp = (double *)&__real(*wc),
                                .imagp = (double *)&__imag(*wc)
                            }, 2, &(DSPDoubleSplitComplex const) {
                                .realp = &__real(*blk),
                                .imagp = &__imag(*blk)
                            }, 2 * incy, &(DSPDoubleSplitComplex const) {
                                .realp = &__real(*blk),
                                .imagp = &__imag(*blk)
                            }, 2 * incy, h);
                    }
                }
            }
            break;
        }
    }
}

__attribute__((visibility("hidden"), always_inline, overloadable)) static inline
void dit_inverse(__complex double const * __nonnull const x, intptr_t const incx, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const incy, intptr_t const ldy,
                 __complex double const * __nonnull const z, intptr_t const ldz,
                 __complex double       * __nonnull const w,
                 intptr_t const * __nonnull const prime, intptr_t const nrhs,
                 void(^invoke)(__complex double const * __nonnull const, intptr_t const, intptr_t const,
                               __complex double       * __nonnull const, intptr_t const, intptr_t const,
                               intptr_t const, intptr_t const)) {
    switch ( prime[1] ) {
        case 0:
            abort();
        case 1:
            invoke(x, incx, ldx,
                   y, incy, ldy,
                   prime[0], nrhs);
            break;
        default: {
            intptr_t const n = prime[0];
            intptr_t const h = prime[1];
            intptr_t const p = n / h;
            intptr_t const incz = ldz / n;
            for ( intptr_t r = 0 ; r < p ; ++ r ) {
                dit_inverse(x + r * incx, p * incx, ldx,
                            w, 1, h,
                            z, ldz,
                            w + h * nrhs,
                            prime + 1, nrhs,
                            invoke);
                for ( intptr_t j = 0 ; j < p ; ++ j ) {
                    __complex double const * const col = z + (j * h * incz) + r * ldz;
                    for ( intptr_t c = 0 ; c < nrhs ; ++ c ) {
                        __complex double       * const blk = y + j * h * incy + c * ldy;
                        __complex double const * const wc  = w + c * h;
                        if (r == 0)
                            zcopy_(&h, wc, &1[_], blk, &incy);
                        else
                            vDSP_zvcmaD(&(DSPDoubleSplitComplex const) {
                                .realp = (double *)&__real(*col),
                                .imagp = (double *)&__imag(*col)
                            }, 2 * incz, &(DSPDoubleSplitComplex const) {
                                .realp = (double *)&__real(*wc),
                                .imagp = (double *)&__imag(*wc)
                            }, 2, &(DSPDoubleSplitComplex const) {
                                .realp = &__real(*blk),
                                .imagp = &__imag(*blk)
                            }, 2 * incy, &(DSPDoubleSplitComplex const) {
                                .realp = &__real(*blk),
                                .imagp = &__imag(*blk)
                            }, 2 * incy, h);
                    }
                }
            }
            break;
        }
    }
}

// MARK: DIF & Stateless JIT
__attribute__((visibility("hidden"), always_inline, overloadable)) static inline
void dif(__complex double * __nonnull const y, intptr_t const incy,
         __complex double * __nonnull const z, intptr_t const incz,
         __complex double * __nonnull const w,
         intptr_t const * __nonnull const prime) {
    assert(!(prime[0] % prime[1]));
    intptr_t const ratio = prime[0] / prime[1];
    intptr_t const width = prime[1] * incz;
    intptr_t const stepz = incz * ratio;
    intptr_t const stepy = incy * ratio;
    zcopy_(prime + 0, y, &incy, w, &1[_]);
    for ( intptr_t j = 0 ; j < ratio ; ++ j ) {
        zcopy_(prime + 1,
               w, &1[_],
               y + j * incy, &stepy);
        for ( intptr_t k = 1 ; k < ratio ; ++ k )
            zaxpy_(prime + 1,
                   z + width * ((j * k) % ratio),
                   w + k * prime[1], &1[_],
                   y + j * incy, &stepy);
        vDSP_mul(y + j * incy, stepy,
                 z, j * incz,
                 y + j * incy, stepy, prime[1]);
    }
    switch ( prime[1] ) {
        case 0:
            abort();
        case 1:
            break;
        default:
            for ( intptr_t k = 0 ; k < ratio ; ++ k )
                dif(y + k * incy, stepy,
                    z, stepz,
                    w, prime + 1);
            break;
    }
}

__attribute__((visibility("hidden"), always_inline, overloadable)) static inline
void dif(__complex double * __nonnull const y, intptr_t const incy, intptr_t const ldy,
         __complex double * __nonnull const z, intptr_t const incz,
         __complex double * __nonnull const w,
         intptr_t const * __nonnull const prime,
         intptr_t const nrhs) {
    assert(!(prime[0] % prime[1]));
    intptr_t const ratio = prime[0] / prime[1];
    intptr_t const width = prime[1] * incz;
    intptr_t const stepz = incz * ratio;
    intptr_t const stepy = incy * ratio;
    for ( intptr_t c = 0 ; c < nrhs ; ++ c ) {
        __complex double * const yc = y + c * ldy;
        zcopy_(prime + 0, yc, &incy, w, &1[_]);
        for ( intptr_t j = 0 ; j < ratio ; ++ j ) {
            zcopy_(prime + 1,
                   w, &1[_],
                   yc + j * incy, &stepy);
            for ( intptr_t k = 1 ; k < ratio ; ++ k )
                zaxpy_(prime + 1,
                       z + width * ((j * k) % ratio),
                       w + k * prime[1], &1[_],
                       yc + j * incy, &stepy);
            vDSP_mul(yc + j * incy, stepy,
                     z, j * incz,
                     yc + j * incy, stepy, prime[1]);
        }
    }
    switch ( prime[1] ) {
        case 0:
            abort();
        case 1:
            break;
        default:
            for ( intptr_t k = 0 ; k < ratio ; ++ k )
                dif(y + k * incy, stepy, ldy,
                    z, stepz,
                    w, prime + 1, nrhs);
            break;
    }
}

__attribute__((overloadable))
void dft_forward(intptr_t const count,
                 __complex double const * __nonnull const x,
                 __complex double       * __nonnull const y,
                 __complex double       * __nullable const w) {
    dft_forward(count, x, 1, y, 1, w);
}
__attribute__((overloadable))
void dft_inverse(intptr_t const count,
                 __complex double const * __nonnull const x,
                 __complex double       * __nonnull const y,
                 __complex double       * __nullable const w) {
    dft_inverse(count, x, 1, y, 1, w);
}
__attribute__((overloadable))
void dft_forward(intptr_t const count,
                 __complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double       * __nullable const w) {
    intptr_t prime[66];
    intptr_t const found = pd(count, prime);
    assert(found <= 65);
    __complex double * __nonnull const table = w ? w : __malloc__(2 * count * sizeof(__complex double const));
    __complex double * __nonnull const cache = table + count;
    __ramp__(0, -2.0 * M_PI / count, &__real(*cache), 1, count);
    vvcosisin(&__real(*cache), table, count);
    if ( x != y )
        zcopy_(&count, x, &incx, y, &incy);
    else
        assert(incx == incy);
    dif(y, incy,
        table, 1,
        cache,
        prime);
    if ( !w )
        __free__(table);
}
__attribute__((overloadable))
void dft_inverse(intptr_t const count,
                 __complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double       * __nullable const w) {
    intptr_t prime[66];
    intptr_t const found = pd(count, prime);
    assert(found <= 65);
    __complex double * __nonnull const table = w ? w : __malloc__(2 * count * sizeof(__complex double const));
    __complex double * __nonnull const cache = table + count;
    __ramp__(0,  2.0 * M_PI / count, &__real(*cache), 1, count);
    vvcosisin(&__real(*cache), table, count);
    if ( x != y )
        zcopy_(&count, x, &incx, y, &incy);
    else
        assert(incx == incy);
    dif(y, incy,
        table, 1,
        cache,
        prime);
    if ( !w )
        __free__(table);
}
__attribute__((overloadable))
void dft_forward(intptr_t const count, intptr_t const nrhs,
                 __complex double const * __nonnull const x, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const ldy,
                 __complex double       * __nullable const w) {
    intptr_t prime[66];
    intptr_t const found = pd(count, prime);
    assert(found <= 65);
    __complex double * __nonnull const table = w ? w : __malloc__(2 * count * sizeof(__complex double const));
    __complex double * __nonnull const cache = table + count;
    __ramp__(0, -2.0 * M_PI / count, &__real(*cache), 1, count);
    vvcosisin(&__real(*cache), table, count);
    if ( x != y )
        __mcopy__(x, ldx, y, ldy, nrhs, count);
    dif(y, 1, ldy,
        table, 1,
        cache,
        prime,
        nrhs);
    if ( !w )
        __free__(table);
}
__attribute__((overloadable))
void dft_inverse(intptr_t const count, intptr_t const nrhs,
                 __complex double const * __nonnull const x, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const ldy,
                 __complex double       * __nullable const w) {
    intptr_t prime[66];
    intptr_t const found = pd(count, prime);
    assert(found <= 65);
    __complex double * __nonnull const table = w ? w : __malloc__(2 * count * sizeof(__complex double const));
    __complex double * __nonnull const cache = table + count;
    __ramp__(0,  2.0 * M_PI / count, &__real(*cache), 1, count);
    vvcosisin(&__real(*cache), table, count);
    if ( x != y )
        __mcopy__(x, ldx, y, ldy, nrhs, count);
    dif(y, 1, ldy,
        table, 1,
        cache,
        prime,
        nrhs);
    if ( !w )
        __free__(table);
}

// MARK: DDFT
__attribute__((visibility("hidden"), always_inline)) static inline
__complex double * __nonnull const ddft_table(ddft_t const * __nonnull const object) {
    size_t static const mask = sizeof(__complex double const) - 1;
    uintptr_t const base = (uintptr_t const)&object->prime[object->count];
    return (__complex double * __nonnull const)(( base + mask ) & ~mask);
}
__attribute__((overloadable))
ddft_t const * __nonnull const ddft_create(intptr_t const * __nonnull const prime) {
    assert(prime[0] % prime[1] == 0);
    intptr_t found = 0;
    intptr_t ratio = 0;
    do ratio = MAX(ratio, prime[found] / prime[found+1]);
    while ( 1 < prime[++found] );
    ddft_t * __nonnull const object =
    __malloc__(sizeof(ddft_t const) + found * sizeof(intptr_t const) + ( prime[0] * ratio + 1 ) * sizeof(__complex double const));
    object->count = found + 1;
    object->log2n = 0;
    memcpy(object->prime, prime, object->count * sizeof(intptr_t const));
    object->dense = __malloc__(object->prime[object->count-2] * object->prime[object->count-2] * sizeof(__complex double const));
    dft_create_table(prime[0],
                     object->prime[object->count-2],
                     object->dense,
                     object->prime[object->count-2]);
    dft_create_table(prime[0],
                     ratio,
                     ddft_table(object),
                     prime[0]);
    return object;
}
__attribute__((overloadable))
ddft_t const * __nonnull const ddft_create(intptr_t const count) {
    intptr_t prime[66];
    intptr_t const found = pd(count, prime);
    assert(found <= 65);
    assert(prime[0] == count);
    assert(prime[found-1] == 1);
    register intptr_t log2n = 0;
    while ( prime[log2n] == 2 * prime[log2n + 1] ) ++ log2n;
    FFTSetupD __nullable const setup = log2n ? vDSP_create_fftsetupD(log2n, FFT_RADIX2) : NULL;
    ddft_t * __nonnull const object = __malloc__(sizeof(ddft_t const) + ( found - 1 ) * sizeof(intptr_t const) + ( count * prime[found-2] + 1 ) * sizeof(__complex double const));
    object->log2n = setup ? log2n : 0;
    switch ( object->log2n ) {
        case 0:
            object->count = found;
            memcpy(object->prime, prime, object->count * sizeof(intptr_t const));
            dft_create_table(object->prime[object->count-2],
                             object->prime[object->count-2],
                             object->dense = __malloc__(object->prime[object->count-2] * object->prime[object->count-2] * sizeof(__complex double const)),
                             object->prime[object->count-2]);
            break;
        default:
            object->count = found - object->log2n + 1;
            object->prime[object->count-1] = 1;
            object->prime[object->count-2] = 1 << object->log2n;
            for ( register intptr_t k = object->count-2 ; 0 < k -- ;  )
                object->prime[k] = object->prime[k+1] * prime[object->log2n+k] / prime[object->log2n+k+1];
            assert(count == object->prime[0]);
            object->setup = setup;
            break;
    }
    dft_create_table(prime[0],
                     prime[found-2],
                     ddft_table(object),
                     prime[0]);
    return object;
}
__attribute__((overloadable))
void dft_destroy(ddft_t const * __nonnull const object) {
    switch ( object->log2n ) {
        case 0:
            __free__(object->dense);
            break;
        default:
            vDSP_destroy_fftsetupD(object->setup);
            break;
    }
    __free__(object);
}
__attribute__((overloadable))
void dft_dump(ddft_t const * __nonnull const object) {
    FILE * __nonnull const output = stderr;
    fprintf(output, "DDFT\r\n");
    fprintf(output, " - Prime: [%ld", object->prime[0]);
    for ( intptr_t k = 1, K = object->count ; k < K ; ++ k )
        fprintf(output, ", %ld", object->prime[k]);
    fprintf(output, "]\r\n");
    switch ( object->log2n ) {
        case 0:
            fprintf(output, " - Core: BLAS { count: %ld, table: %p }\r\n", object->prime[object->count-2], object->dense),
            dft_dump_dense(output,
                           object->prime[object->count-2],
                           object->prime[object->count-2],
                           object->dense,
                           object->prime[object->count-2]);
            break;
        default:
            fprintf(output, " - Core: vDSP { log2n: %ld, setup: %p }\r\n", object->log2n, object->setup);
            break;
    }
    fprintf(output, " - Table:\r\n");
    dft_dump_dense(output,
                   object->prime[0],
                   object->prime[object->count-2],
                   ddft_table(object),
                   object->prime[0]);
    fflush(output);
}
__attribute__((always_inline, overloadable))
void dft_forward(ddft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x,
                 __complex double       * __nonnull const y,
                 __complex double       * __nullable w) {
    dft_forward(object, scale, x, 1, y, 1, w);
}
__attribute__((always_inline, overloadable))
void dft_inverse(ddft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x,
                 __complex double       * __nonnull const y,
                 __complex double       * __nullable w) {
    dft_inverse(object, scale, x, 1, y, 1, w);
}
__attribute__((always_inline, overloadable))
void dft_forward(ddft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double       * __nullable w) {
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(object->prime[0] * sizeof(__complex double const));
    assert(w);
    switch ( object->log2n ) {
        case 0:
            dit_forward(x, incx, y, incy,
                        ddft_table(object), object->prime[0],
                        w,
                        object->prime,
                        ^(__complex double const * const __nonnull _x, intptr_t const _incx,
                          __complex double       * const __nonnull _y, intptr_t const _incy,
                          intptr_t const _count) {
                assert(_count == object->prime[object->count-2]);
                assert(_x != _y);
                zgemv_("N",
                       object->prime + object->count - 2, object->prime + object->count - 2,
                       &one,
                       object->dense, object->prime + object->count - 2,
                       _x, &_incx,
                       &zero,
                       _y, &_incy);
            });
            break;
        default:
            dit_forward(x, incx, y, incy,
                        ddft_table(object), object->prime[0],
                        w,
                        object->prime,
                        ^(__complex double const * const __nonnull _x, intptr_t const _incx,
                          __complex double       * const __nonnull _y, intptr_t const _incy,
                          intptr_t const _count) {
                assert(_count == 1 << object->log2n);
                if ( _x == _y )
                    vDSP_fft_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                        .realp = &__real(*_y),
                        .imagp = &__imag(*_y)
                    }, 2 * _incy, object->log2n, FFT_FORWARD);
                else
                    vDSP_fft_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                        .realp = (double *)&__real(*_x),
                        .imagp = (double *)&__imag(*_x)
                    }, 2 * _incx, &(DSPDoubleSplitComplex const) {
                        .realp = &__real(*_y),
                        .imagp = &__imag(*_y)
                    }, 2 * _incy, object->log2n, FFT_FORWARD);
            });
            break;
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = simd_recip((double const)object->prime[0]);
            vDSP_mul(&__real(*y), 2 * incy, factor, &__real(*y), 2 * incy, object->prime[0]);
            vDSP_mul(&__imag(*y), 2 * incy, factor, &__imag(*y), 2 * incy, object->prime[0]);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_rsqrt((double const)object->prime[0]);
            vDSP_mul(&__real(*y), 2 * incy, factor, &__real(*y), 2 * incy, object->prime[0]);
            vDSP_mul(&__imag(*y), 2 * incy, factor, &__imag(*y), 2 * incy, object->prime[0]);
        } break;
    }
    if ( own_w )
        __free__(w);
}
__attribute__((always_inline, overloadable))
void dft_inverse(ddft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double       * __nullable w) {
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(object->prime[0] * sizeof(__complex double const));
    assert(w);
    switch ( object->log2n ) {
        case 0:
            dit_inverse(x, incx, y, incy,
                        ddft_table(object), object->prime[0],
                        w,
                        object->prime,
                        ^(__complex double const * const __nonnull _x, intptr_t const _incx,
                          __complex double       * const __nonnull _y, intptr_t const _incy,
                          intptr_t const _count) {
                assert(_count == object->prime[object->count-2]);
                assert(_x != _y);
                zgemv_("C",
                       object->prime + object->count - 2, object->prime + object->count - 2,
                       &one,
                       object->dense, object->prime + object->count - 2,
                       _x, &_incx,
                       &zero,
                       _y, &_incy);
            });
            break;
        default:
            dit_inverse(x, incx, y, incy,
                        ddft_table(object), object->prime[0],
                        w,
                        object->prime,
                        ^(__complex double const * const __nonnull _x, intptr_t const _incx,
                          __complex double       * const __nonnull _y, intptr_t const _incy,
                          intptr_t const _count) {
                assert(_count == 1 << object->log2n);
                if ( _x == _y )
                    vDSP_fft_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                        .realp = &__real(*_y),
                        .imagp = &__imag(*_y)
                    }, 2 * _incy, object->log2n, FFT_INVERSE);
                else
                    vDSP_fft_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                        .realp = (double *)&__real(*_x),
                        .imagp = (double *)&__imag(*_x)
                    }, 2 * _incx, &(DSPDoubleSplitComplex const) {
                        .realp = &__real(*_y),
                        .imagp = &__imag(*_y)
                    }, 2 * _incy, object->log2n, FFT_INVERSE);
            });
            break;
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = simd_recip((double const)object->prime[0]);
            vDSP_mul(&__real(*y), 2 * incy, factor, &__real(*y), 2 * incy, object->prime[0]);
            vDSP_mul(&__imag(*y), 2 * incy, factor, &__imag(*y), 2 * incy, object->prime[0]);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_rsqrt((double const)object->prime[0]);
            vDSP_mul(&__real(*y), 2 * incy, factor, &__real(*y), 2 * incy, object->prime[0]);
            vDSP_mul(&__imag(*y), 2 * incy, factor, &__imag(*y), 2 * incy, object->prime[0]);
        } break;
    }
    if ( own_w )
        __free__(w);
}
__attribute__((always_inline, overloadable))
void dft_forward(ddft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const nrhs,
                 __complex double const * __nonnull const x, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const ldy,
                 __complex double       * __nullable w) {
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(nrhs * object->prime[0] * sizeof(__complex double const));
    assert(w);
    switch ( object->log2n ) {
        case 0:
            dit_forward(x, 1, ldx,
                        y, 1, ldy,
                        ddft_table(object), object->prime[0],
                        w,
                        object->prime,
                        nrhs,
                        ^(__complex double const * __nonnull const _x, intptr_t const _incx, intptr_t const _ldx,
                          __complex double       * __nonnull const _y, intptr_t const _incy, intptr_t const _ldy,
                          intptr_t const _count, intptr_t const _nrhs) {
                assert(_count == object->prime[object->count-2]);
                assert(_x != _y);
                if ( simd_all(simd_make_long2(_incx, _incy) == 1) )
                    zgemm_("N", "N",
                           object->prime + object->count - 2, &_nrhs, object->prime + object->count - 2,
                           &one,
                           object->dense, object->prime + object->count - 2,
                           _x, &_ldx,
                           &zero,
                           _y, &_ldy);
                else for ( intptr_t k = 0 ; k < _nrhs ; ++ k )
                    zgemv_("N",
                           object->prime + object->count - 2, object->prime + object->count - 2,
                           &one,
                           object->dense, object->prime + object->count - 2,
                           _x + k * _ldx, &_incx,
                           &zero,
                           _y + k * _ldy, &_incy);
            });
            break;
        default:
            dit_forward(x, 1, ldx,
                        y, 1, ldy,
                        ddft_table(object), object->prime[0],
                        w,
                        object->prime,
                        nrhs,
                        ^(__complex double const * __nonnull const _x, intptr_t const _incx, intptr_t const _ldx,
                          __complex double       * __nonnull const _y, intptr_t const _incy, intptr_t const _ldy,
                          intptr_t const _count, intptr_t const _nrhs) {
                assert(_count == 1 << object->log2n);
                if ( _x == _y )
                    vDSP_fftm_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                        .realp = &__real(*_y),
                        .imagp = &__imag(*_y)
                    }, 2 * _incy, 2 * _ldy, object->log2n, _nrhs, FFT_FORWARD);
                else
                    vDSP_fftm_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                        .realp = (double *)&__real(*_x),
                        .imagp = (double *)&__imag(*_x)
                    }, 2 * _incx, 2 * _ldx, &(DSPDoubleSplitComplex const) {
                        .realp = &__real(*_y),
                        .imagp = &__imag(*_y)
                    }, 2 * _incy, 2 * _ldy, object->log2n, _nrhs, FFT_FORWARD);
            });
            break;
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = simd_recip((double const)object->prime[0]);
            for ( register intptr_t k = 0 ; k < nrhs ; ++ k )
                vDSP_mul(&__real(*(y + k * ldy)), 1, factor, &__real(*(y + k * ldy)), 1, 2 * object->prime[0]);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_rsqrt((double const)object->prime[0]);
            for ( register intptr_t k = 0 ; k < nrhs ; ++ k )
                vDSP_mul(&__real(*(y + k * ldy)), 1, factor, &__real(*(y + k * ldy)), 1, 2 * object->prime[0]);
        } break;
    }
    if ( own_w )
        __free__(w);
}
__attribute__((always_inline, overloadable))
void dft_inverse(ddft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const nrhs,
                 __complex double const * __nonnull const x, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const ldy,
                 __complex double       * __nullable w) {
    bool const own_w = (w == NULL);
    if ( own_w )
        w = __malloc__(nrhs * object->prime[0] * sizeof(__complex double const));
    assert(w);
    switch ( object->log2n ) {
        case 0:
            dit_inverse(x, 1, ldx,
                        y, 1, ldy,
                        ddft_table(object), object->prime[0],
                        w,
                        object->prime,
                        nrhs,
                        ^(__complex double const * __nonnull const _x, intptr_t const _incx, intptr_t const _ldx,
                          __complex double       * __nonnull const _y, intptr_t const _incy, intptr_t const _ldy,
                          intptr_t const _count, intptr_t const _nrhs) {
                assert(_count == object->prime[object->count-2]);
                assert(_x != _y);
                if ( simd_all(simd_make_long2(_incx, _incy) == 1) )
                    zgemm_("C", "N",
                           object->prime + object->count - 2, &_nrhs, object->prime + object->count - 2,
                           &one,
                           object->dense, object->prime + object->count - 2,
                           _x, &_ldx,
                           &zero,
                           _y, &_ldy);
                else for ( intptr_t k = 0 ; k < _nrhs ; ++ k )
                    zgemv_("C",
                           object->prime + object->count - 2, object->prime + object->count - 2,
                           &one,
                           object->dense, object->prime + object->count - 2,
                           _x + k * _ldx, &_incx,
                           &zero,
                           _y + k * _ldy, &_incy);
            });
            break;
        default:
            dit_inverse(x, 1, ldx,
                        y, 1, ldy,
                        ddft_table(object), object->prime[0],
                        w,
                        object->prime,
                        nrhs,
                        ^(__complex double const * __nonnull const _x, intptr_t const _incx, intptr_t const _ldx,
                          __complex double       * __nonnull const _y, intptr_t const _incy, intptr_t const _ldy,
                          intptr_t const _count, intptr_t const _nrhs) {
                assert(_count == 1 << object->log2n);
                if ( _x == _y )
                    vDSP_fftm_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                        .realp = &__real(*_y),
                        .imagp = &__imag(*_y)
                    }, 2 * _incy, 2 * _ldy, object->log2n, _nrhs, FFT_INVERSE);
                else
                    vDSP_fftm_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                        .realp = (double *)&__real(*_x),
                        .imagp = (double *)&__imag(*_x)
                    }, 2 * _incx, 2 * _ldx, &(DSPDoubleSplitComplex const) {
                        .realp = &__real(*_y),
                        .imagp = &__imag(*_y)
                    }, 2 * _incy, 2 * _ldy, object->log2n, _nrhs, FFT_INVERSE);
            });
            break;
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = simd_recip((double const)object->prime[0]);
            for ( register intptr_t k = 0 ; k < nrhs ; ++ k )
                vDSP_mul(&__real(*(y + k * ldy)), 1, factor, &__real(*(y + k * ldy)), 1, 2 * object->prime[0]);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_rsqrt((double const)object->prime[0]);
            for ( register intptr_t k = 0 ; k < nrhs ; ++ k )
                vDSP_mul(&__real(*(y + k * ldy)), 1, factor, &__real(*(y + k * ldy)), 1, 2 * object->prime[0]);
        } break;
    }
    if ( own_w )
        __free__(w);
}

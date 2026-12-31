//
//  dft+pdft.c
//  MUTE
//
#include"dft_priv.h"

// MARK: PDFT
pdft_t const * __nullable const pdft_create(intptr_t const count) {
    register intptr_t const log2n = dft_ilog2n(count);
    if ( 1L << log2n != count )
        return 0;
    FFTSetupD const setup = vDSP_create_fftsetupD(log2n, FFT_RADIX2);
    if ( !setup )
        return 0;
    pdft_t * __nonnull const object = __malloc__(sizeof(pdft_t const));
    object->log2n = log2n;
    object->setup = setup;
    return object;
}
__attribute__((always_inline, overloadable))
intptr_t const dft_count(pdft_t const * __nonnull const object) {
    return 1L << object->log2n;
}
__attribute__((always_inline, overloadable))
void dft_destroy(pdft_t const * __nonnull const object) {
    vDSP_destroy_fftsetupD(object->setup);
    __free__(object);
}
__attribute__((always_inline, overloadable))
void dft_forward(pdft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x,
                 __complex double       * __nonnull const y,
                 __complex double       * __nullable const w) {
    dft_forward(object, scale, x, 1, y, 1, w);
}
__attribute__((always_inline, overloadable))
void dft_inverse(pdft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x,
                 __complex double       * __nonnull const y,
                 __complex double       * __nullable const w) {
    dft_inverse(object, scale, x, 1, y, 1, w);
}
__attribute__((always_inline, overloadable))
void dft_forward(pdft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double       * __nullable const w) {
    static FFTDirection const direction = FFT_FORWARD;
    intptr_t const count = dft_count(object);
    if ( x == y ) {
        assert(incx == incy);
        if ( w )
            vDSP_fft_ziptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2 * incy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, direction);
        else
            vDSP_fft_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2 * incy, object->log2n, direction);
    } else {
        if ( w )
            vDSP_fft_zoptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)&__real(*x),
                .imagp = (double *)&__imag(*x)
            }, 2 * incx, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2 * incy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, direction);
        else
            vDSP_fft_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)&__real(*x),
                .imagp = (double *)&__imag(*x)
            }, 2 * incx, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2 * incy, object->log2n, direction);
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            vDSP_div(&__real(*y), 2 * incy, factor, &__real(*y), 2 * incy, count);
            vDSP_div(&__imag(*y), 2 * incy, factor, &__imag(*y), 2 * incy, count);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            vDSP_mul(&__real(*y), 2 * incy, factor, &__real(*y), 2 * incy, count);
            vDSP_mul(&__imag(*y), 2 * incy, factor, &__imag(*y), 2 * incy, count);
        } break;
    }
}
__attribute__((overloadable))
void dft_inverse(pdft_t const * __nonnull const object, dft_scale_t const scale,
                 __complex double const * __nonnull const x, intptr_t const incx,
                 __complex double       * __nonnull const y, intptr_t const incy,
                 __complex double       * __nullable const w) {
    static FFTDirection const direction = FFT_INVERSE;
    intptr_t const count = dft_count(object);
    if ( x == y ) {
        assert(incx == incy);
        if ( w )
            vDSP_fft_ziptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2 * incy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, direction);
        else
            vDSP_fft_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2 * incy, object->log2n, direction);
    } else {
        if ( w )
            vDSP_fft_zoptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)&__real(*x),
                .imagp = (double *)&__imag(*x)
            }, 2 * incx, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2 * incy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, direction);
        else
            vDSP_fft_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)&__real(*x),
                .imagp = (double *)&__imag(*x)
            }, 2 * incx, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2 * incy, object->log2n, direction);
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            vDSP_div(&__real(*y), 2 * incy, factor, &__real(*y), 2 * incy, count);
            vDSP_div(&__imag(*y), 2 * incy, factor, &__imag(*y), 2 * incy, count);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            vDSP_mul(&__real(*y), 2 * incy, factor, &__real(*y), 2 * incy, count);
            vDSP_mul(&__imag(*y), 2 * incy, factor, &__imag(*y), 2 * incy, count);
        } break;
    }
}
__attribute__((always_inline, overloadable))
void dft_forward(pdft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const n,
                 __complex double const * __nonnull const x, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const ldy,
                 __complex double       * __nullable const w) {
    static FFTDirection const direction = FFT_FORWARD;
    intptr_t const count = dft_count(object);
    if ( x == y ) {
        assert(ldx == ldy);
        if ( w )
            vDSP_fftm_ziptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2, 2 * ldy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, n, direction);
        else
            vDSP_fftm_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2, 2 * ldy, object->log2n, n, direction);
    } else {
        if ( w )
            vDSP_fftm_zoptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)&__real(*x),
                .imagp = (double *)&__imag(*x)
            }, 2, 2 * ldx, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2, 2 * ldy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, n, direction);
        else
            vDSP_fftm_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)&__real(*x),
                .imagp = (double *)&__imag(*x)
            }, 2, 2 * ldx, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2, 2 * ldy, object->log2n, n, direction);
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            for ( intptr_t k = 0 ; k < n ; ++ k ) {
                vDSP_div(&__real(*y) + k * 2 * ldy, 2, factor, &__real(*y) + k * 2 * ldy, 2, count);
                vDSP_div(&__imag(*y) + k * 2 * ldy, 2, factor, &__imag(*y) + k * 2 * ldy, 2, count);
            }
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            for ( intptr_t k = 0 ; k < n ; ++ k ) {
                vDSP_mul(&__real(*y) + k * 2 * ldy, 2, factor, &__real(*y) + k * 2 * ldy, 2, count);
                vDSP_mul(&__imag(*y) + k * 2 * ldy, 2, factor, &__imag(*y) + k * 2 * ldy, 2, count);
            }
        } break;
    }
}
__attribute__((always_inline, overloadable))
void dft_inverse(pdft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const n,
                 __complex double const * __nonnull const x, intptr_t const ldx,
                 __complex double       * __nonnull const y, intptr_t const ldy,
                 __complex double       * __nullable const w) {
    static FFTDirection const direction = FFT_INVERSE;
    intptr_t const count = dft_count(object);
    if ( x == y ) {
        assert(ldx == ldy);
        if ( w )
            vDSP_fftm_ziptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2, 2 * ldy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, n, direction);
        else
            vDSP_fftm_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2, 2 * ldy, object->log2n, n, direction);
    } else {
        if ( w )
            vDSP_fftm_zoptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)&__real(*x),
                .imagp = (double *)&__imag(*x)
            }, 2, 2 * ldx, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2, 2 * ldy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, n, direction);
        else
            vDSP_fftm_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)&__real(*x),
                .imagp = (double *)&__imag(*x)
            }, 2, 2 * ldx, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*y),
                .imagp = &__imag(*y)
            }, 2, 2 * ldy, object->log2n, n, direction);
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            for ( intptr_t k = 0 ; k < n ; ++ k ) {
                vDSP_div(&__real(*y) + k * 2 * ldy, 2, factor, &__real(*y) + k * 2 * ldy, 2, count);
                vDSP_div(&__imag(*y) + k * 2 * ldy, 2, factor, &__imag(*y) + k * 2 * ldy, 2, count);
            }
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            for ( intptr_t k = 0 ; k < n ; ++ k ) {
                vDSP_mul(&__real(*y) + k * 2 * ldy, 2, factor, &__real(*y) + k * 2 * ldy, 2, count);
                vDSP_mul(&__imag(*y) + k * 2 * ldy, 2, factor, &__imag(*y) + k * 2 * ldy, 2, count);
            }
        } break;
    }
}
__attribute__((always_inline, overloadable))
void dft_forward(pdft_t const * __nonnull const object, dft_scale_t const scale,
                 double const * __nonnull const xr, double const * __nonnull const xi,
                 double       * __nonnull const yr, double       * __nonnull const yi,
                 __complex double       * __nullable const w) {
    dft_forward(object, scale, xr, xi, 1, yr, yi, 1, w);
}
__attribute__((always_inline, overloadable))
void dft_inverse(pdft_t const * __nonnull const object, dft_scale_t const scale,
                 double const * __nonnull const xr, double const * __nonnull const xi,
                 double       * __nonnull const yr, double       * __nonnull const yi,
                 __complex double       * __nullable const w) {
    dft_inverse(object, scale, xr, xi, 1, yr, yi, 1, w);
}
__attribute__((always_inline, overloadable))
void dft_forward(pdft_t const * __nonnull const object, dft_scale_t const scale,
                 double const * __nonnull const xr, double const * __nonnull const xi, intptr_t const incx,
                 double       * __nonnull const yr, double       * __nonnull const yi, intptr_t const incy,
                 __complex double       * __nullable const w) {
    static FFTDirection const direction = FFT_FORWARD;
    intptr_t const count = dft_count(object);
    if ( xr == yr && xi == yi ) {
        assert(incx == incy);
        if ( w )
            vDSP_fft_ziptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, incy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, direction);
        else
            vDSP_fft_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, incy, object->log2n, direction);
    } else {
        if ( w )
            vDSP_fft_zoptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)xr,
                .imagp = (double *)xi
            }, incx, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, incy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, direction);
        else
            vDSP_fft_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)xr,
                .imagp = (double *)xi
            }, incx, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, incy, object->log2n, direction);
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            vDSP_div(yr, incy, factor, yr, incy, count);
            vDSP_div(yi, incy, factor, yi, incy, count);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            vDSP_mul(yr, incy, factor, yr, incy, count);
            vDSP_mul(yi, incy, factor, yi, incy, count);
        } break;
    }
}
__attribute__((always_inline, overloadable))
void dft_inverse(pdft_t const * __nonnull const object, dft_scale_t const scale,
                 double const * __nonnull const xr, double const * __nonnull const xi, intptr_t const incx,
                 double       * __nonnull const yr, double       * __nonnull const yi, intptr_t const incy,
                 __complex double       * __nullable const w) {
    static FFTDirection const direction = FFT_INVERSE;
    intptr_t const count = dft_count(object);
    if ( xr == yr && xi == yi ) {
        assert(incx == incy);
        if ( w )
            vDSP_fft_ziptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, incy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, direction);
        else
            vDSP_fft_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, incy, object->log2n, direction);
    } else {
        if ( w )
            vDSP_fft_zoptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)xr,
                .imagp = (double *)xi
            }, incx, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, incy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, direction);
        else
            vDSP_fft_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)xr,
                .imagp = (double *)xi
            }, incx, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, incy, object->log2n, direction);
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            vDSP_div(yr, incy, factor, yr, incy, count);
            vDSP_div(yi, incy, factor, yi, incy, count);
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            vDSP_mul(yr, incy, factor, yr, incy, count);
            vDSP_mul(yi, incy, factor, yi, incy, count);
        } break;
    }
}
__attribute__((always_inline, overloadable))
void dft_forward(pdft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const n,
                 double const * __nonnull const xr, double const * __nonnull const xi, intptr_t const ldx,
                 double       * __nonnull const yr, double       * __nonnull const yi, intptr_t const ldy,
                 __complex double       * __nullable const w) {
    static FFTDirection const direction = FFT_FORWARD;
    intptr_t const count = dft_count(object);
    if ( xr == yr && xi == yi ) {
        assert(ldx == ldy);
        if ( w )
            vDSP_fftm_ziptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, 1, ldy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, n, direction);
        else
            vDSP_fftm_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, 1, ldy, object->log2n, n, direction);
    } else {
        if ( w )
            vDSP_fftm_zoptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)xr,
                .imagp = (double *)xi
            }, 1, ldx, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, 1, ldy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, n, direction);
        else
            vDSP_fftm_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)xr,
                .imagp = (double *)xi
            }, 1, ldx, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, 1, ldy, object->log2n, n, direction);
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            for ( register intptr_t k = 0 ; k < n ; ++ k ) {
                vDSP_div(yr + k * ldy, 1, factor, yr + k * ldy, 1, count);
                vDSP_div(yi + k * ldy, 1, factor, yi + k * ldy, 1, count);
            }
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            for ( register intptr_t k = 0 ; k < n ; ++ k ) {
                vDSP_mul(yr + k * ldy, 1, factor, yr + k * ldy, 1, count);
                vDSP_mul(yi + k * ldy, 1, factor, yi + k * ldy, 1, count);
            }
        } break;
    }
}
__attribute__((always_inline, overloadable))
void dft_inverse(pdft_t const * __nonnull const object, dft_scale_t const scale, intptr_t const n,
                 double const * __nonnull const xr, double const * __nonnull const xi, intptr_t const ldx,
                 double       * __nonnull const yr, double       * __nonnull const yi, intptr_t const ldy,
                 __complex double       * __nullable const w) {
    static FFTDirection const direction = FFT_INVERSE;
    intptr_t const count = dft_count(object);
    if ( xr == yr && xi == yi ) {
        assert(ldx == ldy);
        if ( w )
            vDSP_fftm_ziptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, 1, ldy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, n, direction);
        else
            vDSP_fftm_zipD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, 1, ldy, object->log2n, n, direction);
    } else {
        if ( w )
            vDSP_fftm_zoptD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)xr,
                .imagp = (double *)xi
            }, 1, ldx, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, 1, ldy, &(DSPDoubleSplitComplex const) {
                .realp = &__real(*w) + 0 * count,
                .imagp = &__real(*w) + 1 * count
            }, object->log2n, n, direction);
        else
            vDSP_fftm_zopD(object->setup, &(DSPDoubleSplitComplex const) {
                .realp = (double *)xr,
                .imagp = (double *)xi
            }, 1, ldx, &(DSPDoubleSplitComplex const) {
                .realp = yr,
                .imagp = yi
            }, 1, ldy, object->log2n, n, direction);
    }
    switch ( scale ) {
        case DFT_SCALE_ONE:
            break;
        case DFT_SCALE_ONE_OVER_N: {
            double const factor = (double const)count;
            for ( register intptr_t k = 0 ; k < n ; ++ k ) {
                vDSP_div(yr + k * ldy, 1, factor, yr + k * ldy, 1, count);
                vDSP_div(yi + k * ldy, 1, factor, yi + k * ldy, 1, count);
            }
        } break;
        case DFT_SCALE_ONE_OVER_SQRT_N: {
            double const factor = simd_precise_rsqrt((double const)count);
            for ( register intptr_t k = 0 ; k < n ; ++ k ) {
                vDSP_mul(yr + k * ldy, 1, factor, yr + k * ldy, 1, count);
                vDSP_mul(yi + k * ldy, 1, factor, yi + k * ldy, 1, count);
            }
        } break;
    }
}

//
//  biquad_filter.c
//  MUTE
//
//  Created by Kota on 8/11/R7.
//
#include"module.h"
#include"biquad_filter.h"
__attribute__((overloadable))
biquad_filter_t * __nonnull const biquad_filter_create(intptr_t const c) {
    biquad_filter_t * const object = __malloc__(sizeof(biquad_filter_t const) + c * sizeof(simd_double4 const));
    *(intptr_t*__nonnull const)&object->z = c;
	biquad_filter_reset(object);
	return object;
}
__attribute__((overloadable))
void biquad_filter_destroy(biquad_filter_t * __nonnull const object) {
	__free__(object);
}
__attribute__((overloadable))
void biquad_filter_reset(biquad_filter_t * __nonnull const object) {
    memset(object->s, 0, object->z * sizeof(simd_double4 const));
}
__attribute__((overloadable))
void biquad_filter_active(biquad_filter_t * __nonnull const object,
						  double const * __nonnull B, intptr_t const ldB,
						  double const * __nonnull A, intptr_t const ldA,
						  double const * __nonnull X, intptr_t const ldX,
						  double       * __nonnull Y, intptr_t const ldY,
						  intptr_t const length) {
	for ( register intptr_t c = object->z ; 0 < c -- ; )
		biquad_filter_convolve_active(B, ldB,
									  A, ldA,
									  X + ldX * c,
									  Y + ldY * c,
									  object->s + c,
									  length);
}
__attribute__((overloadable))
void biquad_filter_active(biquad_filter_t * __nonnull const object,
                          double const * __nonnull B0, intptr_t const ldB0,
                          double const * __nonnull B1, intptr_t const ldB1,
                          double const * __nonnull B2, intptr_t const ldB2,
                          double const * __nonnull A0, intptr_t const ldA0,
                          double const * __nonnull A1, intptr_t const ldA1,
                          double const * __nonnull A2, intptr_t const ldA2,
                          double const * __nonnull X, intptr_t const ldX,
                          double       * __nonnull Y, intptr_t const ldY,
                          intptr_t const length) {
    for ( register intptr_t c = object->z ; 0 < c -- ; )
        biquad_filter_convolve_active(B0 + c * ldB0,
                                      B1 + c * ldB1,
                                      B2 + c * ldB2,
                                      A0 + c * ldA0,
                                      A1 + c * ldA1,
                                      A2 + c * ldA2,
                                      X + c * ldX,
                                      Y + c * ldY,
                                      object->s + c,
                                      length);
}
__attribute__((overloadable))
biquad_filterbank_t * __nonnull const biquad_filter_create(intptr_t const order, intptr_t const count) {
    biquad_filterbank_t * const object = __malloc__(sizeof(biquad_filterbank_t const) + count * order * sizeof(simd_double4 const));
    *(intptr_t*__nonnull const)&object->order = order;
    *(intptr_t*__nonnull const)&object->count = count;
    biquad_filter_reset(object);
    return object;
}
__attribute__((overloadable)) void biquad_filter_destroy(biquad_filterbank_t * __nonnull const object) {
    __free__(object);
}
__attribute__((overloadable)) void biquad_filter_reset(biquad_filterbank_t * __nonnull const object) {
    memset(object->state, 0, object->count * object->order * sizeof(simd_double4 const));
}

// Process one channel at a time. Each row points to the coefficient at frame 0.
typedef struct {
    double const *b0, *b1, *b2, *a0, *a1, *a2;
} biquad_rows;

static inline __attribute__((always_inline))
simd_double4 biquad_step(simd_double4 z, double x, biquad_rows const *c, intptr_t i, bool packed) {
    // Preserve the two different accumulation orders in biquad_filter_convolve_active.
    double numerator;
    if (packed) {
        numerator = simd_dot((simd_double3){x, z.x, z.y},
                             (simd_double3){c->b0[i], c->b1[i], c->b2[i]})
                  - simd_dot(z.zw, (simd_double2){c->a1[i], c->a2[i]});
    } else {
        simd_double4 const w = {c->b1[i], c->b2[i], -c->a1[i], -c->a2[i]};
        numerator = fma(x, c->b0[i], simd_dot(z, w));
    }
    return (simd_double4){x, z.x, numerator / c->a0[i], z.z};
}

enum { pipeline_depth = 5 };

// At tick t, section j processes frame t - j. Visit downstream sections first
// so each reads the previous tick's output. No padding enters the filter state.
static inline __attribute__((always_inline))
void biquad_pipeline(int width, bool packed, biquad_rows const *rows,
                     double const *x, double *y, simd_double4 *state, intptr_t length) {
    simd_double4 z[pipeline_depth];
    for (int j = 0; j < width; ++j) z[j] = state[j];

    for (int t = 0; t < width - 1; ++t) {
        for (int j = t; j > 0; --j)
            z[j] = biquad_step(z[j], z[j - 1].z, rows + j, t - j, packed);
        z[0] = biquad_step(z[0], x[t], rows, t, packed);
    }
    for (intptr_t t = width - 1; t < length; ++t) {
        for (int j = width - 1; j > 0; --j)
            z[j] = biquad_step(z[j], z[j - 1].z, rows + j, t - j, packed);
        z[0] = biquad_step(z[0], x[t], rows, t, packed);
        y[t - (width - 1)] = z[width - 1].z;
    }
    for (int tail = 0; tail < width - 1; ++tail) {
        for (int j = width - 1; j > tail; --j)
            z[j] = biquad_step(z[j], z[j - 1].z, rows + j, length - (j - tail), packed);
        y[length - (width - 1 - tail)] = z[width - 1].z;
    }
    for (int j = 0; j < width; ++j) state[j] = z[j];
}

static inline __attribute__((always_inline))
void biquad_cascade(bool packed,
                    double const *b0, intptr_t sb0, double const *b1, intptr_t sb1,
                    double const *b2, intptr_t sb2, double const *a0, intptr_t sa0,
                    double const *a1, intptr_t sa1, double const *a2, intptr_t sa2,
                    double const *x, double *y, simd_double4 *state, intptr_t order, intptr_t length) {
    // A short block cannot fill the deepest pipeline. Packed section strides
    // span three coefficient rows, while the inline API takes the row stride.
    if (length < pipeline_depth || order < 2) {
        if (packed)
            biquad_filter_convolve_active(b0, sb0 / 3, a0, sa0 / 3, x, y, state, order, length);
        else
            biquad_filter_convolve_active(b0, sb0, b1, sb1, b2, sb2, a0, sa0, a1, sa1, a2, sa2,
                                          x, y, state, order, length);
        return;
    }
    for (intptr_t first = 0; first < order;) {
        intptr_t const remaining = order - first;
        int const width = remaining < pipeline_depth ? (int)remaining : pipeline_depth;
        biquad_rows rows[pipeline_depth];
        for (int j = 0; j < width; ++j) {
            intptr_t const k = first + j;
            rows[j] = (biquad_rows){b0 + k * sb0, b1 + k * sb1, b2 + k * sb2,
                                    a0 + k * sa0, a1 + k * sa1, a2 + k * sa2};
        }
        // Constant widths allow the compiler to unroll the section loop.
        switch (width) {
            case 5: biquad_pipeline(5, packed, rows, x, y, state + first, length); break;
            case 4: biquad_pipeline(4, packed, rows, x, y, state + first, length); break;
            case 3: biquad_pipeline(3, packed, rows, x, y, state + first, length); break;
            case 2: biquad_pipeline(2, packed, rows, x, y, state + first, length); break;
            case 1: biquad_pipeline(1, packed, rows, x, y, state + first, length); break;
        }
        x = y;
        first += width;
    }
}

__attribute__((overloadable)) void biquad_filter_active(biquad_filterbank_t * __nonnull const object,
                                                        double const * __nonnull B, intptr_t const ldB,
                                                        double const * __nonnull A, intptr_t const ldA,
                                                        double const * __nonnull X, intptr_t const ldX,
                                                        double       * __nonnull Y, intptr_t const ldY,
                                                        intptr_t const length) {
    if (length <= 0) return;
    for (intptr_t c = object->count; 0 < c--; ) {
        double const *b = B + ldB * c * object->order * 3;
        double const *a = A + ldA * c * object->order * 3;
        biquad_cascade(true, b, 3 * ldB, b + ldB, 3 * ldB, b + 2 * ldB, 3 * ldB,
                       a, 3 * ldA, a + ldA, 3 * ldA, a + 2 * ldA, 3 * ldA,
                       X + c * ldX, Y + c * ldY, object->state + c * object->order, object->order, length);
    }
}
__attribute__((overloadable))
void biquad_filter_active(biquad_filterbank_t * __nonnull const object,
                          double const * __nonnull B0, simd_long2 const ldB0/*[channel][section][time]*/,
                          double const * __nonnull B1, simd_long2 const ldB1/*[channel][section][time]*/,
                          double const * __nonnull B2, simd_long2 const ldB2/*[channel][section][time]*/,
                          double const * __nonnull A0, simd_long2 const ldA0/*[channel][section][time]*/,
                          double const * __nonnull A1, simd_long2 const ldA1/*[channel][section][time]*/,
                          double const * __nonnull A2, simd_long2 const ldA2/*[channel][section][time]*/,
                          double const * __nonnull X, intptr_t const ldX,
                          double       * __nonnull Y, intptr_t const ldY,
                          intptr_t const length) {
    for (intptr_t c = object->count; 0 < c--; )
        biquad_cascade(false,
                       B0 + c * ldB0.x, ldB0.y, B1 + c * ldB1.x, ldB1.y, B2 + c * ldB2.x, ldB2.y,
                       A0 + c * ldA0.x, ldA0.y, A1 + c * ldA1.x, ldA1.y, A2 + c * ldA2.x, ldA2.y,
                       X + c * ldX, Y + c * ldY, object->state + c * object->order, object->order, length);
}
__attribute__((overloadable)) // shared filter parameter for all channels
void biquad_filter_active(biquad_filterbank_t * __nonnull const object,
                          double const * __nonnull const B0, intptr_t const ldB0/*[section][time]*/,
                          double const * __nonnull const B1, intptr_t const ldB1/*[section][time]*/,
                          double const * __nonnull const B2, intptr_t const ldB2/*[section][time]*/,
                          double const * __nonnull const A0, intptr_t const ldA0/*[section][time]*/,
                          double const * __nonnull const A1, intptr_t const ldA1/*[section][time]*/,
                          double const * __nonnull const A2, intptr_t const ldA2/*[section][time]*/,
                          double const * __nonnull const X, intptr_t const ldX,
                          double       * __nonnull const Y, intptr_t const ldY,
                          intptr_t const length) {
    if (length <= 0 || object->order <= 0) return;
    for (intptr_t c = object->count; 0 < c--; )
        biquad_cascade(false, B0, ldB0, B1, ldB1, B2, ldB2, A0, ldA0, A1, ldA1, A2, ldA2,
                       X + c * ldX, Y + c * ldY, object->state + c * object->order, object->order, length);
}

// MARK: Float32 (`float`) Filter & Wavefront Filterbank — Strict Division-Last Precision
__attribute__((overloadable))
biquad_filter_f32_t * __nonnull const biquad_filter_create_f32(intptr_t const c) {
    biquad_filter_f32_t * const object = __malloc__(sizeof(biquad_filter_f32_t const) + c * sizeof(simd_float4 const));
    *(intptr_t*__nonnull const)&object->z = c;
    biquad_filter_reset(object);
    return object;
}
__attribute__((overloadable))
void biquad_filter_destroy(biquad_filter_f32_t * __nonnull const object) {
    __free__(object);
}
__attribute__((overloadable))
void biquad_filter_reset(biquad_filter_f32_t * __nonnull const object) {
    memset(object->s, 0, object->z * sizeof(simd_float4 const));
}
__attribute__((overloadable))
void biquad_filter_active(biquad_filter_f32_t * __nonnull const object,
                          float const * __nonnull B, intptr_t const ldB,
                          float const * __nonnull A, intptr_t const ldA,
                          float const * __nonnull X, intptr_t const ldX,
                          float       * __nonnull Y, intptr_t const ldY,
                          intptr_t const length) {
    if (length <= 0) return;
    for ( register intptr_t c = object->z ; 0 < c -- ; )
        biquad_filter_convolve_active(B, ldB, A, ldA, X + ldX * c, Y + ldY * c, object->s + c, length);
}
__attribute__((overloadable))
void biquad_filter_active(biquad_filter_f32_t * __nonnull const object,
                          float const * __nonnull B0, intptr_t const ldB0,
                          float const * __nonnull B1, intptr_t const ldB1,
                          float const * __nonnull B2, intptr_t const ldB2,
                          float const * __nonnull A0, intptr_t const ldA0,
                          float const * __nonnull A1, intptr_t const ldA1,
                          float const * __nonnull A2, intptr_t const ldA2,
                          float const * __nonnull X, intptr_t const ldX,
                          float       * __nonnull Y, intptr_t const ldY,
                          intptr_t const length) {
    if (length <= 0) return;
    for ( register intptr_t c = object->z ; 0 < c -- ; )
        biquad_filter_convolve_active(B0 + c * ldB0, B1 + c * ldB1, B2 + c * ldB2,
                                      A0 + c * ldA0, A1 + c * ldA1, A2 + c * ldA2,
                                      X + c * ldX, Y + c * ldY, object->s + c, length);
}

__attribute__((overloadable))
biquad_filterbank_f32_t * __nonnull const biquad_filter_create_f32(intptr_t const order, intptr_t const count) {
    biquad_filterbank_f32_t * const object = __malloc__(sizeof(biquad_filterbank_f32_t const) + count * order * sizeof(simd_float4 const));
    *(intptr_t*__nonnull const)&object->order = order;
    *(intptr_t*__nonnull const)&object->count = count;
    biquad_filter_reset(object);
    return object;
}
__attribute__((overloadable)) void biquad_filter_destroy(biquad_filterbank_f32_t * __nonnull const object) {
    __free__(object);
}
__attribute__((overloadable)) void biquad_filter_reset(biquad_filterbank_f32_t * __nonnull const object) {
    memset(object->state, 0, object->count * object->order * sizeof(simd_float4 const));
}

typedef struct {
    float const *b0, *b1, *b2, *a0, *a1, *a2;
} biquad_rows_f32;

static inline __attribute__((always_inline))
simd_float4 biquad_step_f32(simd_float4 z, float x, biquad_rows_f32 const *c, intptr_t i, bool packed) {
    float numerator;
    if (packed) {
        numerator = simd_dot((simd_float3){x, z.x, z.y},
                             (simd_float3){c->b0[i], c->b1[i], c->b2[i]})
                  - simd_dot(z.zw, (simd_float2){c->a1[i], c->a2[i]});
    } else {
        simd_float4 const w = {c->b1[i], c->b2[i], -c->a1[i], -c->a2[i]};
        numerator = fmaf(x, c->b0[i], simd_dot(z, w));
    }
    return (simd_float4){x, z.x, numerator / c->a0[i], z.z};
}

static inline __attribute__((always_inline))
void biquad_pipeline_f32(int width, bool packed, biquad_rows_f32 const *rows,
                         float const *x, float *y, simd_float4 *state, intptr_t length) {
    simd_float4 z[pipeline_depth];
    for (int j = 0; j < width; ++j) z[j] = state[j];

    for (int t = 0; t < width - 1; ++t) {
        for (int j = t; j > 0; --j)
            z[j] = biquad_step_f32(z[j], z[j - 1].z, rows + j, t - j, packed);
        z[0] = biquad_step_f32(z[0], x[t], rows, t, packed);
    }
    for (intptr_t t = width - 1; t < length; ++t) {
        for (int j = width - 1; j > 0; --j)
            z[j] = biquad_step_f32(z[j], z[j - 1].z, rows + j, t - j, packed);
        z[0] = biquad_step_f32(z[0], x[t], rows, t, packed);
        y[t - (width - 1)] = z[width - 1].z;
    }
    for (int tail = 0; tail < width - 1; ++tail) {
        for (int j = width - 1; j > tail; --j)
            z[j] = biquad_step_f32(z[j], z[j - 1].z, rows + j, length - (j - tail), packed);
        y[length - (width - 1 - tail)] = z[width - 1].z;
    }
    for (int j = 0; j < width; ++j) state[j] = z[j];
}

static inline __attribute__((always_inline))
void biquad_cascade_f32(bool packed,
                        float const *b0, intptr_t sb0, float const *b1, intptr_t sb1,
                        float const *b2, intptr_t sb2, float const *a0, intptr_t sa0,
                        float const *a1, intptr_t sa1, float const *a2, intptr_t sa2,
                        float const *x, float *y, simd_float4 *state, intptr_t order, intptr_t length) {
    if (length < pipeline_depth || order < 2) {
        if (packed)
            biquad_filter_convolve_active(b0, sb0 / 3, a0, sa0 / 3, x, y, state, order, length);
        else
            biquad_filter_convolve_active(b0, sb0, b1, sb1, b2, sb2, a0, sa0, a1, sa1, a2, sa2,
                                          x, y, state, order, length);
        return;
    }
    for (intptr_t first = 0; first < order;) {
        intptr_t const remaining = order - first;
        int const width = remaining < pipeline_depth ? (int)remaining : pipeline_depth;
        biquad_rows_f32 rows[pipeline_depth];
        for (int j = 0; j < width; ++j) {
            intptr_t const k = first + j;
            rows[j] = (biquad_rows_f32){b0 + k * sb0, b1 + k * sb1, b2 + k * sb2,
                                        a0 + k * sa0, a1 + k * sa1, a2 + k * sa2};
        }
        switch (width) {
            case 5: biquad_pipeline_f32(5, packed, rows, x, y, state + first, length); break;
            case 4: biquad_pipeline_f32(4, packed, rows, x, y, state + first, length); break;
            case 3: biquad_pipeline_f32(3, packed, rows, x, y, state + first, length); break;
            case 2: biquad_pipeline_f32(2, packed, rows, x, y, state + first, length); break;
            case 1: biquad_pipeline_f32(1, packed, rows, x, y, state + first, length); break;
        }
        x = y;
        first += width;
    }
}

__attribute__((overloadable))
void biquad_filter_active(biquad_filterbank_f32_t * __nonnull const object,
                          float const * __nonnull B, intptr_t const ldB,
                          float const * __nonnull A, intptr_t const ldA,
                          float const * __nonnull X, intptr_t const ldX,
                          float       * __nonnull Y, intptr_t const ldY,
                          intptr_t const length) {
    if (length <= 0 || object->order <= 0) return;
    for (intptr_t c = object->count; 0 < c--; ) {
        float const *b = B + ldB * c * object->order * 3;
        float const *a = A + ldA * c * object->order * 3;
        biquad_cascade_f32(true, b, 3 * ldB, b + ldB, 3 * ldB, b + 2 * ldB, 3 * ldB,
                           a, 3 * ldA, a + ldA, 3 * ldA, a + 2 * ldA, 3 * ldA,
                           X + c * ldX, Y + c * ldY, object->state + c * object->order, object->order, length);
    }
}
__attribute__((overloadable))
void biquad_filter_active(biquad_filterbank_f32_t * __nonnull const object,
                          float const * __nonnull B0, simd_long2 const ldB0,
                          float const * __nonnull B1, simd_long2 const ldB1,
                          float const * __nonnull B2, simd_long2 const ldB2,
                          float const * __nonnull A0, simd_long2 const ldA0,
                          float const * __nonnull A1, simd_long2 const ldA1,
                          float const * __nonnull A2, simd_long2 const ldA2,
                          float const * __nonnull X, intptr_t const ldX,
                          float       * __nonnull Y, intptr_t const ldY,
                          intptr_t const length) {
    if (length <= 0 || object->order <= 0) return;
    for (intptr_t c = object->count; 0 < c--; )
        biquad_cascade_f32(false,
                           B0 + c * ldB0.x, ldB0.y, B1 + c * ldB1.x, ldB1.y, B2 + c * ldB2.x, ldB2.y,
                           A0 + c * ldA0.x, ldA0.y, A1 + c * ldA1.x, ldA1.y, A2 + c * ldA2.x, ldA2.y,
                           X + c * ldX, Y + c * ldY, object->state + c * object->order, object->order, length);
}
__attribute__((overloadable))
void biquad_filter_active(biquad_filterbank_f32_t * __nonnull const object,
                          float const * __nonnull const B0, intptr_t const ldB0,
                          float const * __nonnull const B1, intptr_t const ldB1,
                          float const * __nonnull const B2, intptr_t const ldB2,
                          float const * __nonnull const A0, intptr_t const ldA0,
                          float const * __nonnull const A1, intptr_t const ldA1,
                          float const * __nonnull const A2, intptr_t const ldA2,
                          float const * __nonnull const X, intptr_t const ldX,
                          float       * __nonnull const Y, intptr_t const ldY,
                          intptr_t const length) {
    if (length <= 0 || object->order <= 0) return;
    for (intptr_t c = object->count; 0 < c--; )
        biquad_cascade_f32(false, B0, ldB0, B1, ldB1, B2, ldB2, A0, ldA0, A1, ldA1, A2, ldA2,
                           X + c * ldX, Y + c * ldY, object->state + c * object->order, object->order, length);
}

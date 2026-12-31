//
//  sinosc_bundle.h
//  MUTE
//
//  Created by Kota on 10/18/R6.
//
#include<stdint.h>

typedef struct {
    intptr_t const bundle;
    double * __nonnull const r[2];
    double * __nonnull const i[2];
} sinosc_bundle_t;

typedef struct {
    intptr_t const bundle;
    float * __nonnull const r[2];
    float * __nonnull const i[2];
} sinosc_bundle_f32_t;

sinosc_bundle_t * __nonnull const sinosc_bundle_create(intptr_t const bundle);
sinosc_bundle_f32_t * __nonnull const sinosc_bundle_create_f32(intptr_t const bundle);

__attribute__((overloadable))
void sinosc_bundle_destroy(sinosc_bundle_t * __nonnull const object);
__attribute__((overloadable))
void sinosc_bundle_destroy(sinosc_bundle_f32_t * __nonnull const object);

__attribute__((overloadable))
void sinosc_bundle_execute(sinosc_bundle_t const * __nonnull const object,
                           double const * __nonnull const X, intptr_t const ldX,
                           double const * __nonnull const Y, intptr_t const ldY,
                           double const * __nonnull const Z, intptr_t const ldZ,
                           double * __nonnull const W, intptr_t const ldW,
                           intptr_t const cursor,
                           intptr_t const length);

__attribute__((overloadable))
void sinosc_bundle_execute(sinosc_bundle_f32_t const * __nonnull const object,
                           float const * __nonnull const X, intptr_t const ldX,
                           float const * __nonnull const Y, intptr_t const ldY,
                           float const * __nonnull const Z, intptr_t const ldZ,
                           float * __nonnull const W, intptr_t const ldW,
                           intptr_t const cursor,
                           intptr_t const length);

__attribute__((overloadable))
void sinosc_bundle_execute_phase(sinosc_bundle_t const * __nonnull const object,
                                 double * __nonnull const phases,
                                 double const * __nonnull const freqs, intptr_t const incFreqs,
                                 double const * __nonnull const ratios, intptr_t const incRatios,
                                 double * __nonnull const W, intptr_t const ldW,
                                 intptr_t const length);

__attribute__((overloadable))
void sinosc_bundle_execute_phase(sinosc_bundle_f32_t const * __nonnull const object,
                                 double * __nonnull const phases,
                                 double const * __nonnull const freqs, intptr_t const incFreqs,
                                 double const * __nonnull const ratios, intptr_t const incRatios,
                                 float * __nonnull const W, intptr_t const ldW,
                                 intptr_t const length);

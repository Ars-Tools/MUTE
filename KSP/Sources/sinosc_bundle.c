//
//  sinosc_bundle.c
//  MUTE
//
//  Created by Kota on 10/18/R6.
//
#include"module.h"
#include"sinosc_bundle.h"

sinosc_bundle_t * __nonnull const sinosc_bundle_create(intptr_t const bundle) {
    uint8_t * __nonnull const p = (uint8_t *)__malloc__(sizeof(sinosc_bundle_t const) + sizeof(double const) * 6 * (size_t)bundle);
    sinosc_bundle_t * const object = (sinosc_bundle_t * const)p;
    *(intptr_t * const)&object->bundle = bundle;
    *(double ** const)(object->r + 0) = (double * const)(p + sizeof(sinosc_bundle_t const) + 0 * sizeof(double const) * (size_t)bundle);
    *(double ** const)(object->r + 1) = (double * const)(p + sizeof(sinosc_bundle_t const) + 1 * sizeof(double const) * (size_t)bundle);
    *(double ** const)(object->i + 0) = (double * const)(p + sizeof(sinosc_bundle_t const) + 2 * sizeof(double const) * (size_t)bundle);
    *(double ** const)(object->i + 1) = (double * const)(p + sizeof(sinosc_bundle_t const) + 3 * sizeof(double const) * (size_t)bundle);
    return object;
}

sinosc_bundle_f32_t * __nonnull const sinosc_bundle_create_f32(intptr_t const bundle) {
    uint8_t * __nonnull const p = (uint8_t *)__malloc__(sizeof(sinosc_bundle_f32_t const) + sizeof(float const) * 6 * (size_t)bundle);
    sinosc_bundle_f32_t * const object = (sinosc_bundle_f32_t * const)p;
    *(intptr_t * const)&object->bundle = bundle;
    *(float ** const)(object->r + 0) = (float * const)(p + sizeof(sinosc_bundle_f32_t const) + 0 * sizeof(float const) * (size_t)bundle);
    *(float ** const)(object->r + 1) = (float * const)(p + sizeof(sinosc_bundle_f32_t const) + 1 * sizeof(float const) * (size_t)bundle);
    *(float ** const)(object->i + 0) = (float * const)(p + sizeof(sinosc_bundle_f32_t const) + 2 * sizeof(float const) * (size_t)bundle);
    *(float ** const)(object->i + 1) = (float * const)(p + sizeof(sinosc_bundle_f32_t const) + 3 * sizeof(float const) * (size_t)bundle);
    return object;
}

__attribute__((overloadable))
void sinosc_bundle_destroy(sinosc_bundle_t * __nonnull const object) {
    __free__(object);
}

__attribute__((overloadable))
void sinosc_bundle_destroy(sinosc_bundle_f32_t * __nonnull const object) {
    __free__(object);
}

__attribute__((overloadable))
void sinosc_bundle_execute(sinosc_bundle_t const * __nonnull const object,
                           double const * __nonnull const X, intptr_t const ldX,
                           double const * __nonnull const Y, intptr_t const ldY,
                           double const * __nonnull const Z, intptr_t const ldZ,
                           double * __nonnull const W, intptr_t const ldW,
                           intptr_t const cursor,
                           intptr_t const length) {
    if (length <= 0 || object->bundle <= 0) return;
    int const bundle = (int const)object->bundle;
    DSPDoubleSplitComplex const z[2] = {
        {.realp = object->r[0], .imagp = object->i[0]},
        {.realp = object->r[1], .imagp = object->i[1]}
    };
    vDSP_vsmulD(Z, ldZ, (double const[]){2.0}, z->realp, 1, (vDSP_Length)bundle);
    vvsinpi(z[1].imagp, z[0].realp, &bundle);
    vvcospi(z[1].realp, z[0].realp, &bundle);
    vDSP_vsmulD(z->realp, 1, (double const[]){(double const)cursor}, z->realp, 1, (vDSP_Length)bundle);
    vvsinpi(z[0].imagp, z[0].realp, &bundle);
    vvcospi(z[0].realp, z[0].realp, &bundle);
    for ( register double * __nonnull w = W, * __nonnull const _ = w + length ; w < _ ; ++ w ) {
        vDSP_vmmaD(z->realp, 1, X, ldX,
                   z->imagp, 1, Y, ldY,
                   w, ldW,
                   (vDSP_Length)bundle);
        vDSP_zvmulD(z+0, 1, z+1, 1, z+0, 1, (vDSP_Length)bundle, 1);
    }
}

__attribute__((overloadable))
void sinosc_bundle_execute(sinosc_bundle_f32_t const * __nonnull const object,
                           float const * __nonnull const X, intptr_t const ldX,
                           float const * __nonnull const Y, intptr_t const ldY,
                           float const * __nonnull const Z, intptr_t const ldZ,
                           float * __nonnull const W, intptr_t const ldW,
                           intptr_t const cursor,
                           intptr_t const length) {
    if (length <= 0 || object->bundle <= 0) return;
    int const bundle = (int const)object->bundle;
    DSPSplitComplex const z[2] = {
        {.realp = object->r[0], .imagp = object->i[0]},
        {.realp = object->r[1], .imagp = object->i[1]}
    };
    vDSP_vsmul(Z, ldZ, (float const[]){2.0f}, z->realp, 1, (vDSP_Length)bundle);
    vvsinpif(z[1].imagp, z[0].realp, &bundle);
    vvcospif(z[1].realp, z[0].realp, &bundle);
    vDSP_vsmul(z->realp, 1, (float const[]){(float const)cursor}, z->realp, 1, (vDSP_Length)bundle);
    vvsinpif(z[0].imagp, z[0].realp, &bundle);
    vvcospif(z[0].realp, z[0].realp, &bundle);
    for ( register float * __nonnull w = W, * __nonnull const _ = w + length ; w < _ ; ++ w ) {
        vDSP_vmma(z->realp, 1, X, ldX,
                  z->imagp, 1, Y, ldY,
                  w, ldW,
                  (vDSP_Length)bundle);
        vDSP_zvmul(z+0, 1, z+1, 1, z+0, 1, (vDSP_Length)bundle, 1);
    }
}

__attribute__((overloadable))
void sinosc_bundle_execute_phase(sinosc_bundle_t const * __nonnull const object,
                                 double * __nonnull const phases,
                                 double const * __nonnull const freqs, intptr_t const incFreqs,
                                 double const * __nonnull const ratios, intptr_t const incRatios,
                                 double * __nonnull const W, intptr_t const ldW,
                                 intptr_t const length) {
    if (length <= 0 || object->bundle <= 0) return;
    intptr_t const bundle = object->bundle;
    int const nBundle = (int const)bundle;
    double * const wx = object->i[1] + bundle;
    double * const wy = wx + bundle;
    for (intptr_t c = 0; c < bundle; ++c) {
        double const dt = freqs[c * incFreqs];
        double const off = ratios[c * incRatios];
        double const ph0 = phases[c];
        wx[c] = 2.0 * (ph0 - off);
        object->r[0][c] = 2.0 * dt;
        double nextPh = ph0 + (double)length * dt;
        phases[c] = nextPh - floor(nextPh);
    }
    vvcospi(wy, wx, &nBundle);
    vvsinpi(wx, wx, &nBundle);
    DSPDoubleSplitComplex const z[2] = {
        {.realp = object->r[0], .imagp = object->i[0]},
        {.realp = object->r[1], .imagp = object->i[1]}
    };
    vvsinpi(z[1].imagp, z[0].realp, &nBundle);
    vvcospi(z[1].realp, z[0].realp, &nBundle);
    vDSP_vfillD((double const[]){1.0}, z[0].realp, 1, (vDSP_Length)bundle);
    vDSP_vclrD(z[0].imagp, 1, (vDSP_Length)bundle);
    for ( register double * __nonnull w = W, * __nonnull const _ = w + length ; w < _ ; ++ w ) {
        vDSP_vmmaD(z->realp, 1, wx, 1,
                   z->imagp, 1, wy, 1,
                   w, ldW,
                   (vDSP_Length)bundle);
        vDSP_zvmulD(z+0, 1, z+1, 1, z+0, 1, (vDSP_Length)bundle, 1);
    }
}

__attribute__((overloadable))
void sinosc_bundle_execute_phase(sinosc_bundle_f32_t const * __nonnull const object,
                                 double * __nonnull const phases,
                                 double const * __nonnull const freqs, intptr_t const incFreqs,
                                 double const * __nonnull const ratios, intptr_t const incRatios,
                                 float * __nonnull const W, intptr_t const ldW,
                                 intptr_t const length) {
    if (length <= 0 || object->bundle <= 0) return;
    intptr_t const bundle = object->bundle;
    int const nBundle = (int const)bundle;
    float * const wx = object->i[1] + bundle;
    float * const wy = wx + bundle;
    for (intptr_t c = 0; c < bundle; ++c) {
        double const dt = freqs[c * incFreqs];
        double const off = ratios[c * incRatios];
        double const ph0 = phases[c];
        wx[c] = (float)(2.0 * (ph0 - off));
        object->r[0][c] = (float)(2.0 * dt);
        double nextPh = ph0 + (double)length * dt;
        phases[c] = nextPh - floor(nextPh);
    }
    vvcospif(wy, wx, &nBundle);
    vvsinpif(wx, wx, &nBundle);
    DSPSplitComplex const z[2] = {
        {.realp = object->r[0], .imagp = object->i[0]},
        {.realp = object->r[1], .imagp = object->i[1]}
    };
    vvsinpif(z[1].imagp, z[0].realp, &nBundle);
    vvcospif(z[1].realp, z[0].realp, &nBundle);
    vDSP_vfill((float const[]){1.0f}, z[0].realp, 1, (vDSP_Length)bundle);
    vDSP_vclr(z[0].imagp, 1, (vDSP_Length)bundle);
    for ( register float * __nonnull w = W, * __nonnull const _ = w + length ; w < _ ; ++ w ) {
        vDSP_vmma(z->realp, 1, wx, 1,
                  z->imagp, 1, wy, 1,
                  w, ldW,
                  (vDSP_Length)bundle);
        vDSP_zvmul(z+0, 1, z+1, 1, z+0, 1, (vDSP_Length)bundle, 1);
    }
}

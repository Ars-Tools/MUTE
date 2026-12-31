//
//  folding.h
//  MUTE
//
//  Created by Kota on 11/22/R6.
//
#include<stdint.h>

__attribute__((overloadable))
void folding_sup(double const * __nonnull x,
                 double       * __nonnull y,
                 double const * __nonnull z, intptr_t const incz,
                 intptr_t const length);
__attribute__((overloadable))
void folding_sup(double const * __nonnull x, intptr_t const incx,
                 double       * __nonnull y,
                 double const * __nonnull z, intptr_t const incz,
                 intptr_t const length);
__attribute__((overloadable))
void folding_sup(float const * __nonnull x,
                 float       * __nonnull y,
                 float const * __nonnull z, intptr_t const incz,
                 intptr_t const length);
__attribute__((overloadable))
void folding_sup(float const * __nonnull x, intptr_t const incx,
                 float       * __nonnull y,
                 float const * __nonnull z, intptr_t const incz,
                 intptr_t const length);

__attribute__((overloadable))
void folding_inf(double const * __nonnull x,
                 double       * __nonnull y,
                 double const * __nonnull z, intptr_t const incz,
                 intptr_t const length);
__attribute__((overloadable))
void folding_inf(double const * __nonnull x, intptr_t const incx,
                 double       * __nonnull y,
                 double const * __nonnull z, intptr_t const incz,
                 intptr_t const length);
__attribute__((overloadable))
void folding_inf(float const * __nonnull x,
                 float       * __nonnull y,
                 float const * __nonnull z, intptr_t const incz,
                 intptr_t const length);
__attribute__((overloadable))
void folding_inf(float const * __nonnull x, intptr_t const incx,
                 float       * __nonnull y,
                 float const * __nonnull z, intptr_t const incz,
                 intptr_t const length);

__attribute__((overloadable))
void folding_bounds(double const * __nonnull x,
                    double       * __nonnull y,
                    double const * __nonnull z, intptr_t const incz,
                    intptr_t const length);
__attribute__((overloadable))
void folding_bounds(double const * __nonnull x, intptr_t const incx,
                    double       * __nonnull y,
                    double const * __nonnull z, intptr_t const incz,
                    intptr_t const length);
__attribute__((overloadable))
void folding_bounds(float const * __nonnull x,
                    float       * __nonnull y,
                    float const * __nonnull z, intptr_t const incz,
                    intptr_t const length);
__attribute__((overloadable))
void folding_bounds(float const * __nonnull x, intptr_t const incx,
                    float       * __nonnull y,
                    float const * __nonnull z, intptr_t const incz,
                    intptr_t const length);

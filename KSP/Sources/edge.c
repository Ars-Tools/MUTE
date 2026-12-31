//
//  edge.c
//  MUTE
//
//  Created by Kota on 11/14/R6.
//
#include"edge.h"

__attribute__((overloadable))
intptr_t edge_rise(double const * __nonnull const X,
                   double       * __nonnull const Y,
                   bool         * __nonnull const S,
                   intptr_t const length) {
    bool was_high = *S;
    intptr_t first = -1;
    for (intptr_t i = 0; i < length; ++i) {
        bool const is_high = X[i] > 0.0;
        bool const rose = is_high && !was_high;
        Y[i] = rose ? 1.0 : 0.0;
        if (rose && first < 0) first = i;
        was_high = is_high;
    }
    *S = was_high;
    return first;
}

__attribute__((overloadable))
intptr_t edge_rise(float const * __nonnull const X,
                   float       * __nonnull const Y,
                   bool        * __nonnull const S,
                   intptr_t const length) {
    bool was_high = *S;
    intptr_t first = -1;
    for (intptr_t i = 0; i < length; ++i) {
        bool const is_high = X[i] > 0.0f;
        bool const rose = is_high && !was_high;
        Y[i] = rose ? 1.0f : 0.0f;
        if (rose && first < 0) first = i;
        was_high = is_high;
    }
    *S = was_high;
    return first;
}

__attribute__((overloadable))
void edge_rise(double const * __nonnull const X, intptr_t const ldX,
               double       * __nonnull const Y, intptr_t const ldY,
               bool         * __nonnull const S,
               dispatch_source_t const __nullable notify, intptr_t const offset,
               intptr_t const stream, intptr_t const length) {
    for (intptr_t c = 0; c < stream; ++c) {
        intptr_t const hit = edge_rise(X + c * ldX, Y + c * ldY, S + c, length);
        if (hit >= 0 && notify) {
            dispatch_source_merge_data(notify, (uintptr_t)(offset + hit));
        }
    }
}

__attribute__((overloadable))
void edge_rise(float const * __nonnull const X, intptr_t const ldX,
               float       * __nonnull const Y, intptr_t const ldY,
               bool        * __nonnull const S,
               dispatch_source_t const __nullable notify, intptr_t const offset,
               intptr_t const stream, intptr_t const length) {
    for (intptr_t c = 0; c < stream; ++c) {
        intptr_t const hit = edge_rise(X + c * ldX, Y + c * ldY, S + c, length);
        if (hit >= 0 && notify) {
            dispatch_source_merge_data(notify, (uintptr_t)(offset + hit));
        }
    }
}

__attribute__((overloadable))
intptr_t edge_fall(double const * __nonnull const X,
                   double       * __nonnull const Y,
                   bool         * __nonnull const S,
                   intptr_t const length) {
    bool was_high = *S;
    intptr_t first = -1;
    for (intptr_t i = 0; i < length; ++i) {
        bool const is_high = X[i] > 0.0;
        bool const fell = !is_high && was_high;
        Y[i] = fell ? 1.0 : 0.0;
        if (fell && first < 0) first = i;
        was_high = is_high;
    }
    *S = was_high;
    return first;
}

__attribute__((overloadable))
intptr_t edge_fall(float const * __nonnull const X,
                   float       * __nonnull const Y,
                   bool        * __nonnull const S,
                   intptr_t const length) {
    bool was_high = *S;
    intptr_t first = -1;
    for (intptr_t i = 0; i < length; ++i) {
        bool const is_high = X[i] > 0.0f;
        bool const fell = !is_high && was_high;
        Y[i] = fell ? 1.0f : 0.0f;
        if (fell && first < 0) first = i;
        was_high = is_high;
    }
    *S = was_high;
    return first;
}

__attribute__((overloadable))
void edge_fall(double const * __nonnull const X, intptr_t const ldX,
               double       * __nonnull const Y, intptr_t const ldY,
               bool         * __nonnull const S,
               dispatch_source_t const __nullable notify, intptr_t const offset,
               intptr_t const stream, intptr_t const length) {
    for (intptr_t c = 0; c < stream; ++c) {
        intptr_t const hit = edge_fall(X + c * ldX, Y + c * ldY, S + c, length);
        if (hit >= 0 && notify) {
            dispatch_source_merge_data(notify, (uintptr_t)(offset + hit));
        }
    }
}

__attribute__((overloadable))
void edge_fall(float const * __nonnull const X, intptr_t const ldX,
               float       * __nonnull const Y, intptr_t const ldY,
               bool        * __nonnull const S,
               dispatch_source_t const __nullable notify, intptr_t const offset,
               intptr_t const stream, intptr_t const length) {
    for (intptr_t c = 0; c < stream; ++c) {
        intptr_t const hit = edge_fall(X + c * ldX, Y + c * ldY, S + c, length);
        if (hit >= 0 && notify) {
            dispatch_source_merge_data(notify, (uintptr_t)(offset + hit));
        }
    }
}

__attribute__((overloadable))
void edge_hold(double const * __nonnull const X, intptr_t const ldX,
               double const * __nonnull const Y, intptr_t const ldY,
               double       * __nonnull const Z, intptr_t const ldZ,
               double       * __nonnull const S,
               intptr_t const stream, intptr_t const length) {
    for ( register intptr_t c = stream ; 0 < c -- ; ) {
        register double s = S[c];
        register double const * __nonnull x = X + c * ldX;
        register double const * __nonnull y = Y + c * ldY;
        for ( register double * __nonnull z = Z + c * ldZ, * __nonnull const w = z + length ; z < w ; ++ x, ++ y, ++ z )
            *z = (*y > 0.0) ? (s = *x) : s;
        S[c] = s;
    }
}

__attribute__((overloadable))
void edge_hold(float const * __nonnull const X, intptr_t const ldX,
               float const * __nonnull const Y, intptr_t const ldY,
               float       * __nonnull const Z, intptr_t const ldZ,
               float       * __nonnull const S,
               intptr_t const stream, intptr_t const length) {
    for ( register intptr_t c = stream ; 0 < c -- ; ) {
        register float s = S[c];
        register float const * __nonnull x = X + c * ldX;
        register float const * __nonnull y = Y + c * ldY;
        for ( register float * __nonnull z = Z + c * ldZ, * __nonnull const w = z + length ; z < w ; ++ x, ++ y, ++ z )
            *z = (*y > 0.0f) ? (s = *x) : s;
        S[c] = s;
    }
}

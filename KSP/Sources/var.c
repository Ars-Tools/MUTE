//
//  var.c
//  MUTE
//
//  Created by Kota on 11/13/25.
//
#include"module.h"
#include"var.h"
__attribute__((__visibility__("hidden")))
static simd_double2x2 const eye2 = {.columns={
    {1,0},
    {0,1}
}};
__attribute__((__visibility__("hidden")))
static simd_double3x3 const eye3 = {.columns={
    {1,0,0},
    {0,1,0},
    {0,0,1}
}};
// MARK: 1, forward and backward lsl
__attribute__((overloadable))
void var1(double const * __nonnull const X, intptr_t const ldX,
          double       * __nonnull const Y, intptr_t const ldY,
          double const * __nonnull const A,
          double const * __nonnull const B,
          double       * __nonnull const S,
          intptr_t const stage, intptr_t const count) {
    (void)ldX;
    (void)ldY;
    for ( register intptr_t t = 0, T = count ; t < T ; ++ t ) {
        register double f = fma(-*A, *S, X[t]);
        for ( register intptr_t k = 1, K = stage ; k < K ; ++ k )
            S[k-1] = fma(f = fma(-A[k], S[k], f), B[k], S[k]);
        S[stage-1] = Y[t] = f;
    }
}
__attribute__((overloadable))
void var1(double const * __nonnull X, intptr_t const ldX,
          double       * __nonnull Y, intptr_t const ldY,
          double const * __nonnull A, intptr_t const ldA,
          double const * __nonnull B, intptr_t const ldB,
          double       * __nonnull const S,
          intptr_t const stage, intptr_t const count) {
    (void)ldX;
    (void)ldY;
    for ( register intptr_t t = 0, T = count ; t < T ; ++ t, ++ X, ++ Y, ++ A, ++ B ) {
        register double f = fma(-*A, *S, *X);
        for ( register intptr_t k = 1, K = stage ; k < K ; ++ k )
            S[k-1] = fma(f = fma(-A[k*ldA], S[k], f), B[k*ldB], S[k]);
        S[stage-1] = *Y = f;
    }
}
__attribute__((always_inline))
var1_t * __nonnull const var1_create(intptr_t const m) {
    var1_t * __nonnull const object = __malloc__(sizeof(var1_t const) + ( m - 1 ) * sizeof(*object->stage));
    *(intptr_t*__nonnull const)&object->m = m;
    *(double*__nonnull const)&object->lambda = 1.0;
    var1_reset(object, 1);
    return object;
}
__attribute__((always_inline))
void var1_destroy(var1_t * __nonnull const object) {
    __free__(object);
}
__attribute__((always_inline))
void var1_reset(var1_t * __nonnull const object, double const scale) {
    memset(object->stage, 0, object->m * sizeof(*object->stage));
    object->c = simd_precise_recip(scale);
}
__attribute__((always_inline))
void var1_lambda(var1_t * __nonnull const object, double const lambda) {
    *(double*__nonnull const)&object->lambda = lambda;
}
__attribute__((always_inline))
void var1_r(var1_t * __nonnull const object,
            double const * __nonnull Y, intptr_t const ldY,
            double       * __nonnull E, intptr_t const ldE,
            intptr_t const length) {
    (void)ldY;
    (void)ldE;
    register double const lambda = object->lambda;
    register typeof(*object->stage) * __nonnull const stage = object->stage;
    for ( register intptr_t t = 0, T = length ; t < T ; ++ t, ++ Y, ++ E ) {
        register double
        f = *Y,
        r = object->c * f;
        register double
        F = (object->c - r * r / fma(f, r, lambda)) / lambda,
        R = object->c = F;
        r = f;
        register double theta = 1;
        for ( register intptr_t k = 0, K = object->m ; k < K ; ++ k ) {
            register double const q = stage[k].q;
            register double const Q = stage[k].Q;
            stage[k].d = simd_dot((simd_double2 const) {lambda, theta}, (simd_double2 const) {stage[k].d, f * q});
            stage[k].q = r;
            stage[k].Q = R;
            register double const
            b = -F * stage[k].d,
            a = -stage[k].d * Q;
            R = Q / fma(stage[k].d * b, Q, 1),
            F = F / fma(a * stage[k].d, F, 1);
            r = fma(f, b, q);
            f = fma(q, a, f);
            theta /= fma(-theta, simd_clamp(q * Q * q, 0, 1), 1);
        }
        *E = f;
    }
}
void var1_p(var1_t * __nonnull const object,
            double const * __nonnull Y, intptr_t const ldY,
            double       * __nonnull A, intptr_t const ldA,
            double       * __nonnull B, intptr_t const ldB,
            intptr_t const length) {
    (void)ldY;
    register double const lambda = object->lambda;
    register typeof(*object->stage) * __nonnull const stage = object->stage;
    for ( register intptr_t t = 0, T = length ; t < T ; ++ t, ++ Y, ++ A, ++ B ) {
        register double
        f = *Y,
        r = object->c * f;
        register double
        F = (object->c - r * r / fma(f, r, lambda)) / lambda,
        R = object->c = F;
        r = f;
        register double theta = 1;
        for ( register intptr_t k = 0, K = object->m ; k < K ; ++ k ) {
            register double const q = stage[k].q;
            register double const Q = stage[k].Q;
            stage[k].d = simd_dot((simd_double2 const) {lambda, theta}, (simd_double2 const) {stage[k].d, f * q});
            stage[k].q = r;
            stage[k].Q = R;
            register double const
            b = -F * stage[k].d,
            a = -stage[k].d * Q;
            R = Q / fma(stage[k].d * b, Q, 1),
            F = F / fma(a * stage[k].d, F, 1);
            r = fma(f, b, q);
            f = fma(q, a, f);
            theta /= fma(-theta, simd_clamp(q * Q * q, 0, 1), 1);
            A[(K-k-1)*ldA] = a;
            B[(K-k-1)*ldB] = b;
        }
    }
}
// MARK: 2
__attribute__((overloadable))
void var2(double const * __nonnull const X, intptr_t const ldX,
          double       * __nonnull const Y, intptr_t const ldY,
          simd_double2x2 const * __nonnull const A,
          simd_double2x2 const * __nonnull const B,
          simd_double2 * __nonnull const S,
          intptr_t const stage, intptr_t const count) {
    for ( register intptr_t t = 0, T = count ; t < T ; ++ t ) {
        register simd_double2 f = (simd_double2 const) {
            X[t+0*ldX],
            X[t+1*ldX],
        } - simd_mul(*A, *S);
        for ( register intptr_t k = 1, K = stage ; k < K ; ++ k )
            S[k-1] = S[k] + simd_mul(f -= simd_mul(A[k], S[k]), B[k]);
        S[stage-1] = f;
        Y[t+0*ldY] = f[0];
        Y[t+1*ldY] = f[1];
    }
}
__attribute__((overloadable))
void var2(double const * __nonnull X, intptr_t const ldX,
          double       * __nonnull Y, intptr_t const ldY,
          double const * __nonnull A, intptr_t const ldA,
          double const * __nonnull B, intptr_t const ldB,
          simd_double2 * __nonnull const S,
          intptr_t const stage, intptr_t const count) {
    for ( register intptr_t t = 0, T = count ; t < T ; ++ t, ++ X, ++ Y, ++ A, ++ B ) {
        register simd_double2 f = (simd_double2 const) {
            X[0*ldX],
            X[1*ldX],
        } - simd_mul((simd_double2x2 const) {
            .columns={
                {A[0*ldA], A[1*ldA]},
                {A[2*ldA], A[3*ldA]}
            }
        }, *S);
        for ( register intptr_t k = 1, K = stage ; k < K ; ++ k )
            S[k-1] = S[k] + simd_mul(f -= simd_mul((simd_double2x2 const) {
                .columns={
                    {A[(4*k+0)*ldA], A[(4*k+1)*ldA]},
                    {A[(4*k+2)*ldA], A[(4*k+3)*ldA]}
                }
            }, S[k]), (simd_double2x2 const) {
                .columns={
                    {B[(4*k+0)*ldB], B[(4*k+1)*ldB]},
                    {B[(4*k+2)*ldB], B[(4*k+3)*ldB]}
                }
            });
        S[stage-1] = f;
        Y[0*ldY] = f[0];
        Y[1*ldY] = f[1];
    }
}
__attribute__((always_inline))
var2_t * __nonnull const var2_create(intptr_t const m) {
    var2_t * __nonnull const object = __malloc__(sizeof(var2_t const) + ( m - 1 ) * sizeof(*object->stage));
    *(intptr_t*__nonnull const)&object->m = m;
    *(double*__nonnull const)&object->lambda = 1.0;
    var2_reset(object, 1);
    return object;
}
__attribute__((always_inline))
void var2_destroy(var2_t * __nonnull const object) {
    __free__(object);
}
__attribute__((always_inline))
void var2_reset(var2_t * __nonnull const object, double const scale) {
    memset(object->stage, 0, object->m * sizeof(*object->stage));
    object->c = simd_div(eye2, scale);
}
__attribute__((always_inline))
void var2_lambda(var2_t * __nonnull const object, double const lambda) {
    *(double*__nonnull const)&object->lambda = lambda;
}
__attribute__((always_inline))
void var2_r(var2_t * __nonnull const object,
            double const * __nonnull Y, intptr_t const ldY,
            double       * __nonnull E, intptr_t const ldE,
            intptr_t const length) {
    register double const lambda = object->lambda;
    register typeof(*object->stage) * __nonnull const stage = object->stage;
    for ( register intptr_t t = 0, T = length ; t < T ; ++ t, ++ Y, ++ E ) {
        register simd_double2
        f = {Y[0*ldY], Y[1*ldY]},
        r = simd_mul(object->c, f);
        register simd_double2x2
        F = simd_div(simd_sub(object->c, simd_div(simd_outer(r, r), lambda + simd_dot(f, r))), lambda),
        R = object->c = F;
        r = f;
        register double theta = 1;
        for ( register intptr_t k = 0, K = object->m ; k < K ; ++ k ) {
            register simd_double2 const q = stage[k].q;
            register simd_double2x2 const Q = stage[k].Q;
            stage[k].d = simd_sub(simd_mul(lambda, stage[k].d), simd_mul(theta, simd_outer(f, q)));
            stage[k].q = r;
            stage[k].Q = R;
            register simd_double2x2 const
            b = simd_mul(F, stage[k].d),
            a = simd_mul(stage[k].d, Q);
            R = simd_mul(Q, simd_inverse(simd_sub(eye2, simd_mul(simd_mul(simd_transpose(stage[k].d), b), Q)))),
            F = simd_mul(F, simd_inverse(simd_sub(eye2, simd_mul(simd_mul(a, simd_transpose(stage[k].d)), F))));
            r = simd_mul(f, b) + q;
            f = f + simd_mul(a, q);
            theta /= fma(-theta, simd_clamp(simd_dot(q, simd_mul(Q, q)), 0, 1), 1);
        }
        E[0*ldE] = f[0];
        E[1*ldE] = f[1];
    }
}
void var2_p(var2_t * __nonnull const object,
            double const * __nonnull Y, intptr_t const ldY,
            double       * __nonnull A, intptr_t const ldA,
            double       * __nonnull B, intptr_t const ldB,
            intptr_t const length) {
    register double const lambda = object->lambda;
    register typeof(*object->stage) * __nonnull const stage = object->stage;
    for ( register intptr_t t = 0, T = length ; t < T ; ++ t, ++ Y, ++ A, ++ B ) {
        register simd_double2
        f = {Y[0*ldY], Y[1*ldY]},
        r = simd_mul(object->c, f);
        register simd_double2x2
        F = simd_div(simd_sub(object->c, simd_div(simd_outer(r, r), lambda + simd_dot(f, r))), lambda),
        R = object->c = F;
        r = f;
        register double theta = 1;
        for ( register intptr_t k = 0, K = object->m ; k < K ; ++ k ) {
            register simd_double2 const q = stage[k].q;
            register simd_double2x2 const Q = stage[k].Q;
            stage[k].d = simd_sub(simd_mul(lambda, stage[k].d), simd_mul(theta, simd_outer(f, q)));
            stage[k].q = r;
            stage[k].Q = R;
            register simd_double2x2 const
            b = simd_mul(F, stage[k].d),
            a = simd_mul(stage[k].d, Q);
            R = simd_mul(Q, simd_inverse(simd_sub(eye2, simd_mul(simd_mul(simd_transpose(stage[k].d), b), Q)))),
            F = simd_mul(F, simd_inverse(simd_sub(eye2, simd_mul(simd_mul(a, simd_transpose(stage[k].d)), F))));
            r = simd_mul(f, b) + q;
            f = f + simd_mul(a, q);
            theta /= fma(-theta, simd_clamp(simd_dot(q, simd_mul(Q, q)), 0, 1), 1);
            A[(4*(K-k-1)+0)*ldA] = a.columns[0][0];
            A[(4*(K-k-1)+1)*ldA] = a.columns[0][1];
            A[(4*(K-k-1)+2)*ldA] = a.columns[1][0];
            A[(4*(K-k-1)+3)*ldA] = a.columns[1][1];
            B[(4*(K-k-1)+0)*ldB] = b.columns[0][0];
            B[(4*(K-k-1)+1)*ldB] = b.columns[0][1];
            B[(4*(K-k-1)+2)*ldB] = b.columns[1][0];
            B[(4*(K-k-1)+3)*ldB] = b.columns[1][1];
        }
    }
}
// MARK: 3
__attribute__((overloadable))
void var3(double const * __nonnull const X, intptr_t const ldX,
          double       * __nonnull const Y, intptr_t const ldY,
          simd_double3x3 const * __nonnull const A,
          simd_double3x3 const * __nonnull const B,
          simd_double3 * __nonnull const S,
          intptr_t const stage, intptr_t const count) {
    for ( register intptr_t t = 0, T = count ; t < T ; ++ t ) {
        register simd_double3 f = (simd_double3 const) {
            X[t+0*ldX],
            X[t+1*ldX],
            X[t+2*ldX],
        } - simd_mul(*A, *S);
        for ( register intptr_t k = 1, K = stage ; k < K ; ++ k )
            S[k-1] = S[k] + simd_mul(f -= simd_mul(A[k], S[k]), B[k]);
        S[stage-1] = f;
        Y[t+0*ldY] = f[0];
        Y[t+1*ldY] = f[1];
        Y[t+2*ldY] = f[2];
    }
}
__attribute__((overloadable))
void var3(double const * __nonnull X, intptr_t const ldX,
          double       * __nonnull Y, intptr_t const ldY,
          double const * __nonnull A, intptr_t const ldA,
          double const * __nonnull B, intptr_t const ldB,
          simd_double3 * __nonnull const S,
          intptr_t const stage, intptr_t const count) {
    for ( register intptr_t t = 0, T = count ; t < T ; ++ t, ++ X, ++ Y, ++ A, ++ B ) {
        register simd_double3 f = (simd_double3 const) {
            X[0*ldX],
            X[1*ldX],
            X[2*ldX],
        } - simd_mul((simd_double3x3 const) {
            .columns={
                {A[0*ldA], A[1*ldA], A[2*ldA]},
                {A[3*ldA], A[4*ldA], A[5*ldA]},
                {A[6*ldA], A[7*ldA], A[8*ldA]},
            }
        }, *S);
        for ( register intptr_t k = 1, K = stage ; k < K ; ++ k )
            S[k-1] = S[k] + simd_mul(f -= simd_mul((simd_double3x3 const) {
                .columns={
                    {A[(9*k+0)*ldA], A[(9*k+1)*ldA], A[(9*k+2)*ldA]},
                    {A[(9*k+3)*ldA], A[(9*k+4)*ldA], A[(9*k+5)*ldA]},
                    {A[(9*k+6)*ldA], A[(9*k+7)*ldA], A[(9*k+8)*ldA]},
                }
            }, S[k]), (simd_double3x3 const) {
                .columns={
                    {B[(9*k+0)*ldB], B[(9*k+1)*ldB], B[(9*k+2)*ldB]},
                    {B[(9*k+3)*ldB], B[(9*k+4)*ldB], B[(9*k+5)*ldB]},
                    {B[(9*k+6)*ldB], B[(9*k+7)*ldB], B[(9*k+8)*ldB]},
                }
            });
        S[stage-1] = f;
        Y[0*ldY] = f[0];
        Y[1*ldY] = f[1];
        Y[2*ldY] = f[2];
    }
}
__attribute__((always_inline))
var3_t * __nonnull const var3_create(intptr_t const m) {
    var3_t * __nonnull const object = __malloc__(sizeof(var3_t const) + ( m - 1 ) * sizeof(*object->stage));
    *(intptr_t*__nonnull const)&object->m = m;
    *(double*__nonnull const)&object->lambda = 1.0;
    var3_reset(object, 1);
    return object;
}
__attribute__((always_inline))
void var3_destroy(var3_t * __nonnull const object) {
    __free__(object);
}
__attribute__((always_inline))
void var3_reset(var3_t * __nonnull const object, double const scale) {
    memset(object->stage, 0, object->m * sizeof(*object->stage));
    object->c = simd_div(eye3, scale);
}
__attribute__((always_inline))
void var3_lambda(var3_t * __nonnull const object, double const lambda) {
    *(double*__nonnull const)&object->lambda = lambda;
}
__attribute__((always_inline))
void var3_r(var3_t * __nonnull const object,
            double const * __nonnull Y, intptr_t const ldY,
            double       * __nonnull E, intptr_t const ldE,
            intptr_t const length) {
    register double const lambda = object->lambda;
    register typeof(*object->stage) * __nonnull const stage = object->stage;
    for ( register intptr_t t = 0, T = length ; t < T ; ++ t, ++ Y, ++ E ) {
        register simd_double3
        f = {Y[0*ldY], Y[1*ldY], Y[2*ldY]},
        r = simd_mul(object->c, f);
        register simd_double3x3
        F = simd_div(simd_sub(object->c, simd_div(simd_outer(r, r), lambda + simd_dot(f, r))), lambda),
        R = object->c = F;
        r = f;
        register double theta = 1;
        for ( register intptr_t k = 0, K = object->m ; k < K ; ++ k ) {
            register simd_double3 const q = stage[k].q;
            register simd_double3x3 const Q = stage[k].Q;
            stage[k].d = simd_sub(simd_mul(lambda, stage[k].d), simd_mul(theta, simd_outer(f, q)));
            stage[k].q = r;
            stage[k].Q = R;
            register simd_double3x3 const
            b = simd_mul(F, stage[k].d),
            a = simd_mul(stage[k].d, Q);
            R = simd_mul(Q, simd_inverse(simd_sub(eye3, simd_mul(simd_mul(simd_transpose(stage[k].d), b), Q)))),
            F = simd_mul(F, simd_inverse(simd_sub(eye3, simd_mul(simd_mul(a, simd_transpose(stage[k].d)), F))));
            r = simd_mul(f, b) + q;
            f = f + simd_mul(a, q);
            theta /= fma(-theta, simd_clamp(simd_dot(q, simd_mul(Q, q)), 0, 1), 1);
        }
        E[0*ldE] = f[0];
        E[1*ldE] = f[1];
        E[2*ldE] = f[2];
    }
}
void var3_p(var3_t * __nonnull const object,
            double const * __nonnull Y, intptr_t const ldY,
            double       * __nonnull A, intptr_t const ldA,
            double       * __nonnull B, intptr_t const ldB,
            intptr_t const length) {
    register double const lambda = object->lambda;
    register typeof(*object->stage) * __nonnull const stage = object->stage;
    for ( register intptr_t t = 0, T = length ; t < T ; ++ t, ++ Y, ++ A, ++ B ) {
        register simd_double3
        f = {Y[0*ldY], Y[1*ldY], Y[2*ldY]},
        r = simd_mul(object->c, f);
        register simd_double3x3
        F = simd_div(simd_sub(object->c, simd_div(simd_outer(r, r), lambda + simd_dot(f, r))), lambda),
        R = object->c = F;
        r = f;
        register double theta = 1;
        for ( register intptr_t k = 0, K = object->m ; k < K ; ++ k ) {
            register simd_double3 const q = stage[k].q;
            register simd_double3x3 const Q = stage[k].Q;
            stage[k].d = simd_sub(simd_mul(lambda, stage[k].d), simd_mul(theta, simd_outer(f, q)));
            stage[k].q = r;
            stage[k].Q = R;
            register simd_double3x3 const
            b = simd_mul(F, stage[k].d),
            a = simd_mul(stage[k].d, Q);
            R = simd_mul(Q, simd_inverse(simd_sub(eye3, simd_mul(simd_mul(simd_transpose(stage[k].d), b), Q)))),
            F = simd_mul(F, simd_inverse(simd_sub(eye3, simd_mul(simd_mul(a, simd_transpose(stage[k].d)), F))));
            r = simd_mul(f, b) + q;
            f = f + simd_mul(a, q);
            theta /= fma(-theta, simd_clamp(simd_dot(q, simd_mul(Q, q)), 0, 1), 1);
            A[(9*(K-k-1)+0)*ldA] = a.columns[0][0];
            A[(9*(K-k-1)+1)*ldA] = a.columns[0][1];
            A[(9*(K-k-1)+2)*ldA] = a.columns[0][2];
            A[(9*(K-k-1)+3)*ldA] = a.columns[1][0];
            A[(9*(K-k-1)+4)*ldA] = a.columns[1][1];
            A[(9*(K-k-1)+5)*ldA] = a.columns[1][2];
            A[(9*(K-k-1)+6)*ldA] = a.columns[2][0];
            A[(9*(K-k-1)+7)*ldA] = a.columns[2][1];
            A[(9*(K-k-1)+8)*ldA] = a.columns[2][2];
            B[(9*(K-k-1)+0)*ldB] = b.columns[0][0];
            B[(9*(K-k-1)+1)*ldB] = b.columns[0][1];
            B[(9*(K-k-1)+2)*ldB] = b.columns[0][2];
            B[(9*(K-k-1)+3)*ldB] = b.columns[1][0];
            B[(9*(K-k-1)+4)*ldB] = b.columns[1][1];
            B[(9*(K-k-1)+5)*ldB] = b.columns[1][2];
            B[(9*(K-k-1)+6)*ldB] = b.columns[2][0];
            B[(9*(K-k-1)+7)*ldB] = b.columns[2][1];
            B[(9*(K-k-1)+8)*ldB] = b.columns[2][2];
        }
    }
}

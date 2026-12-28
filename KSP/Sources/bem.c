//
//  bem.c
//  MUTE
//
//  Created by Kota on 6/11/26.
//
#include "module.h"
#include "bem.h"

__attribute__((always_inline, __overloadable__, visibility("hidden"))) inline static
simd_double2 const bem2_sample_position(bem2_sample_t const sample) {
    return sample.position;
}

__attribute__((always_inline, __overloadable__, visibility("hidden"))) inline static
simd_double2 const bem2_sample_normal(bem2_sample_t const sample) {
    return simd_normalize(simd_make_double2(sample.gradient.y, -sample.gradient.x));
}

__attribute__((always_inline, __overloadable__, visibility("hidden"))) inline static
double const bem2_sample_jacobian(bem2_sample_t const sample) {
    return simd_length(sample.gradient);
}

__attribute__((always_inline, __overloadable__, visibility("hidden"))) inline static
bool bem2_make_gl01(intptr_t const sampling, double * __nonnull const nodes01, double * __nonnull const weights01) {
    if (sampling < 1 || !psp_ksp_gauss_legendre_rule((int32_t)sampling, nodes01, weights01)) {
        return false;
    }
    for (intptr_t k = 0; k < sampling; ++k) {
        nodes01[k]   = fma(0.5, nodes01[k], 0.5);
        weights01[k] = 0.5 * weights01[k];
    }
    return true;
}

__attribute__((always_inline, __overloadable__, visibility("hidden"))) inline static
double const bem2_sample_length(intptr_t const order,
                                double const * __nonnull const nodes01,
                                double const * __nonnull const weights01,
                                intptr_t const element,
                                bem2_sample_t(^__attribute__((noescape))__nonnull const sampler)(intptr_t const, double const)) {
    double acc = 0.0;
    for (intptr_t k = 0; k < order; ++k) {
        acc = fma(weights01[k], bem2_sample_jacobian(sampler(element, nodes01[k])), acc);
    }
    return acc;
}

__attribute__((always_inline, __overloadable__, visibility("hidden"))) inline static
__complex double kernel0(double const wavenumber,
                         simd_double2 const t, simd_double2 const s) {
    simd_double2 const d = t - s;
    double const r = simd_length(d);
    double const z = wavenumber * r;
    return 0.25 * (I * j0(z) - y0(z));
}

__attribute__((always_inline, __overloadable__, visibility("hidden"))) inline static
__complex double kernel1(double const wavenumber,
                         simd_double2 const t, simd_double2 const s, simd_double2 const n) {
    simd_double2 const d = t - s;
    double const r = simd_length(d);
    double const z = wavenumber * r;
    return 0.25 * (I * j1(z) - y1(z)) * wavenumber * simd_dot(d, n) / r;
}

__attribute__((always_inline, __overloadable__, visibility("hidden"))) inline static
__complex double layer1(double const wavenumber,
                        simd_double2 const receiver,
                        intptr_t const order,
                        double const * __nonnull const nodes01,
                        double const * __nonnull const weights01,
                        intptr_t const element,
                        bem2_sample_t const(^__attribute__((noescape))__nonnull const sampler)(intptr_t const, double const)) {
    __complex double acc = 0.0;
    for (intptr_t k = 0; k < order; ++k) {
        bem2_sample_t const source = sampler(element, nodes01[k]);
        acc += weights01[k] * bem2_sample_jacobian(source) * kernel0(wavenumber, receiver, bem2_sample_position(source));
    }
    return acc;
}

__attribute__((always_inline, __overloadable__, visibility("hidden"))) inline static
__complex double layer2(double const wavenumber,
                        simd_double2 const receiver,
                        intptr_t const order,
                        double const * __nonnull const nodes01,
                        double const * __nonnull const weights01,
                        intptr_t const element,
                        bem2_sample_t const(^__attribute__((noescape))__nonnull const sampler)(intptr_t const, double const)) {
    __complex double acc = 0.0;
    for (intptr_t k = 0; k < order; ++k) {
        bem2_sample_t const source = sampler(element, nodes01[k]);
        acc += weights01[k] * bem2_sample_jacobian(source) * kernel1(wavenumber, receiver, bem2_sample_position(source), bem2_sample_normal(source));
    }
    return acc;
}

__attribute__((always_inline, __overloadable__))
bool const bem2(double const wavenumber,
                intptr_t const nr, simd_double2 const * __nonnull const receivers,
                intptr_t const ns, simd_double2 const * __nonnull const sources,
                __complex double * __nonnull const F, intptr_t const ldF,
                intptr_t const sampling,
                intptr_t const elements,
                bem2_sample_t(^__attribute__((noescape))__nonnull const sampler)(intptr_t const, double const)) {
    if (sampling < 1 || elements < 1) return true;
    double * const nodes01 = __malloc__((size_t)(2 * sampling) * sizeof(double));
    double * const weights01 = nodes01 + sampling;
    if (!bem2_make_gl01(sampling, nodes01, weights01)) {
        __free__(nodes01);
        return true;
    }

    dispatch_queue_t const queue = dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);
    lu_solver_t const * __nullable const solver = lu_solver_create(elements, elements, ^(__complex double *__nonnull const A, intptr_t const ldA) {
        dispatch_apply((size_t)elements, queue, ^(size_t const i) {
            double const L = bem2_sample_length(sampling, nodes01, weights01, (intptr_t)i, sampler);
            for (intptr_t j = 0; j < elements; ++j) {
                if ((intptr_t)i == j) {
                    A[(intptr_t)i + j * ldA] = -0.5;
                } else {
                    __complex double acc = 0.0;
                    for (intptr_t k = 0; k < sampling; ++k) {
                        bem2_sample_t const e = sampler((intptr_t)i, nodes01[k]);
                        acc += weights01[k] * bem2_sample_jacobian(e) * layer2(wavenumber, bem2_sample_position(e), sampling, nodes01, weights01, j, sampler);
                    }
                    A[(intptr_t)i + j * ldA] = acc / L;
                }
            }
        });
    });
    intptr_t const ldB = elements;
    intptr_t const ldC = nr;
    if (solver) __with_memory__((size_t)(ns * ldB + elements * ldC) * sizeof(__complex double const), ^(void*__nonnull const memory) {
        __complex double * __nonnull const B = memory;
        __complex double * __nonnull const C = B + ns * ldB;
        dispatch_apply((size_t)elements, queue, ^(size_t const idx) {
            intptr_t const el = (intptr_t)idx;
            double const L = bem2_sample_length(sampling, nodes01, weights01, el, sampler);
            for (intptr_t j = 0; j < ns; ++j) {
                simd_double2 const source = sources[j];
                __complex double acc = 0.0;
                for (intptr_t k = 0; k < sampling; ++k) {
                    bem2_sample_t const e = sampler(el, nodes01[k]);
                    acc += weights01[k] * bem2_sample_jacobian(e) * kernel0(wavenumber, bem2_sample_position(e), source);
                }
                B[el + j * ldB] = acc / L;
            }
            for (intptr_t i = 0; i < nr; ++i) {
                C[i + el * ldC] = layer2(wavenumber, receivers[i], sampling, nodes01, weights01, el, sampler);
            }
        });
        dispatch_apply((size_t)(nr * ns), queue, ^(size_t const idx) {
            intptr_t const i = (intptr_t)idx % nr;
            intptr_t const j = (intptr_t)idx / nr;
            F[i + j * ldF] = kernel0(wavenumber, receivers[i], sources[j]);
        });
        lu_solver_solve(solver, ns, B, ldB, B, ldB);
        zgemm_("N", "N",
               &nr, &ns, &elements,
               (__complex double[]){-1.0},
               C, &ldC,
               B, &ldB,
               (__complex double[]){ 1.0},
               F, &ldF);
    });
    if (solver) lu_solver_destroy(solver);
    __free__(nodes01);
    return !solver;
}

__attribute__((always_inline))
bem2_t * __nonnull const bem2_create(double const wavenumber,
                                     intptr_t const elements,
                                     intptr_t const sampling,
                                     bem2_sample_t(^__attribute__((noescape))__nonnull sampler)(intptr_t const, double const)) {
    intptr_t const ord = sampling > 0 ? sampling : 1;
    bem2_t * __nonnull const object = __malloc__(sizeof(bem2_t const));
    double * const buf = __malloc__((size_t)(2 * ord) * sizeof(double));
    (void)bem2_make_gl01(ord, buf, buf + ord);
    *(double *__nonnull const)&object->wavenumber = wavenumber;
    *(intptr_t *__nonnull const)&object->order = ord;
    *(double const *__nonnull *__nonnull const)&object->nodes01 = buf;
    *(double const *__nonnull *__nonnull const)&object->weights01 = buf + ord;
    *(lu_solver_t const*__nonnull*__nonnull const)&object->solver = lu_solver_create(elements, elements, ^(__complex double*const __nonnull A, const intptr_t ldA) {
        (void)A; (void)ldA; (void)sampler;
    });
    return object;
}

__attribute__((always_inline))
void bem2_evaluate(bem2_t const*__nonnull const object,
                   intptr_t const ns, simd_double2 const*__nonnull const sources,
                   intptr_t const nr, simd_double2 const*__nonnull const receivers,
                   __complex double * __nonnull const A, intptr_t const ldA) {
    (void)sources; (void)receivers; (void)A; (void)ldA;
    __with_memory__((size_t)(ns * nr + ns * object->solver->n) * sizeof(__complex double const), ^(void*__nonnull const memory) {
        (void)memory;
    });
}

__attribute__((always_inline))
void bem2_destroy(bem2_t const * __nonnull const object) {
    if (object->solver) lu_solver_destroy(object->solver);
    __free__((void *__nonnull const)object->nodes01);
    __free__((void *__nonnull const)object);
}

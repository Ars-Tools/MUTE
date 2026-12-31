//
//  median_filter.c
//  MUTE
//
//  Created by Kota on 7/24/R7.
//
#include"module.h"
#include"median_filter.h"
median_filter_t * __nonnull const median_filter_create(intptr_t const m, intptr_t const n) {
	intptr_t const safeM = m > 0 ? m : 1;
	intptr_t const safeN = n > 0 ? n : 1;
	void * const memory = __malloc__(sizeof(median_filter_t const) + sizeof(double const) * (size_t)(( safeM + 1 ) * safeN));
	median_filter_t*const object = (median_filter_t*const)memory;
	*(double const**const)&object->x = (double*const)(memory + sizeof(median_filter_t const) + 0 * safeM * safeN * sizeof(double const));
	*(double const**const)&object->w = (double*const)(memory + sizeof(median_filter_t const) + 1 * safeM * safeN * sizeof(double const));
	*(intptr_t*const)&object->m = safeM;
	*(intptr_t*const)&object->n = safeN;
	median_filter_reset(object);
	return object;
}
void median_filter_destroy(median_filter_t * __nonnull const object) {
	__free__(object);
}
void median_filter_reset(median_filter_t * __nonnull const object) {
	__clr__(object->x, 1, (object->m + 1) * object->n);
	object->k = 0;
}
void median_filter(median_filter_t * __nonnull const object,
				   double const * const __nonnull X, intptr_t const ldX,
				   double       * const __nonnull Y, intptr_t const ldY,
				   intptr_t const length) {
	if (length <= 0) return;
	register intptr_t const M = object->m;
	register intptr_t const N = object->n;
	register double * const W = object->w;
	intptr_t const k0 = ((object->k % N) + N) % N;
	for ( register intptr_t m = 0 ; m < M ; ++ m ) {
		register double const * __nonnull       x = X + m * ldX;
		register double       * __nonnull       y = Y + m * ldY;
		register double       * __nonnull const h = object->x + m * N;
		register intptr_t idx = k0;
		for ( register intptr_t t = 0 ; t < length ; ++ t, ++ x, ++ y ) {
			h[idx] = *x;
			if (++idx == N) idx = 0;
			__sort__(h, W, N);
			*y = W[N/2];
		}
	}
	object->k = ( k0 + length ) % N;
}

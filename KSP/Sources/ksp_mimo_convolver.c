//
//  ksp_mimo_convolver.c
//  MUTE — Generic RT-Safe Zero-Latency Uniformly Partitioned MIMO Convolver
//
#include "ksp_mimo_convolver.h"
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define KSP_MIMO_FFT_LOG2N 7u /* 2 * 64 = 128-pt real overlap-save FFT */
#define KSP_MIMO_FFT_LEN   (2 * KSP_MIMO_PART_LEN)
#define KSP_MIMO_NUM_SLOTS 3
#define KSP_MIMO_SLOT_NONE 3u

/* Single-word lock-free slot state packing:
 *   bits 0..1 : active slot index (0..2)
 *   bits 2..3 : prev slot index during crossfade (0..2)
 *   bit  4    : xfade_busy (1 while audio thread reads prev slot)
 *   bits 5..6 : pending staged slot (0..2, or 3 = NONE)
 *   bit  7    : has_active (1 once at least one IR has been staged)
 *   bit  8    : ever_processed (1 once process() has entered since create/reset)
 */
#define STATE_XFADE_BIT 16u
#define STATE_HAS_ACT   128u
#define STATE_EVER_PROC 256u

static inline uint32_t pack_slot_state(uint32_t active,
                                       uint32_t prev,
                                       bool xfade_busy,
                                       uint32_t pending,
                                       bool has_active,
                                       bool ever_proc) {
    return (active & 3u)
         | ((prev & 3u) << 2u)
         | (xfade_busy ? STATE_XFADE_BIT : 0u)
         | ((pending & 3u) << 5u)
         | (has_active ? STATE_HAS_ACT : 0u)
         | (ever_proc ? STATE_EVER_PROC : 0u);
}

static inline uint32_t unpack_active(uint32_t s)   { return s & 3u; }
static inline uint32_t unpack_prev(uint32_t s)     { return (s >> 2u) & 3u; }
static inline bool     unpack_xfade(uint32_t s)    { return (s & STATE_XFADE_BIT) != 0u; }
static inline uint32_t unpack_pending(uint32_t s)  { return (s >> 5u) & 3u; }
static inline bool     unpack_has_act(uint32_t s)  { return (s & STATE_HAS_ACT) != 0u; }
static inline bool     unpack_ever_proc(uint32_t s){ return (s & STATE_EVER_PROC) != 0u; }

typedef struct {
    int32_t fir_len;
    int32_t num_parts;
    int32_t active_tail_count;

    /* Reversed 64-tap direct head kernels `[U * Y * 64]` and support `[U * Y]` */
    double  *head_rev;
    int32_t *head_offset;
    int32_t *head_len;

    /* Active tail partition index `[Y * p_tail * U]`: -1 if zero-energy, else compact spectrum index */
    int32_t *tail_spec_idx;
    size_t   tail_idx_cap;

    /* Contiguous packed 128-double split spectra `[re[0..63], im[0..63]]` for active tail partitions */
    double  *tail_spec;
    size_t   tail_spec_cap_blocks;
} KSPMIMOSlot;

struct KSPMIMOConvolver {
    int32_t num_inputs;
    int32_t num_outputs;
    int32_t max_fir_len;
    int32_t max_parts;      /* max_fir_len / 64 (power of 2 in [1, 1024]) */
    int32_t crossfade_len;

    FFTSetupD part_fft_setup;
    KSPMIMOSlot slots[KSP_MIMO_NUM_SLOTS];
    _Atomic uint32_t slot_state;

    /* Audio-thread crossfade state */
    int32_t xfade_rem;

    /* Shared input histories & uniform FDL (independent of IR slot -> instant history continuity) */
    int32_t in_cursor;
    int32_t fdl_head;
    double *head_hist;      /* [U * (2 * 64)] */
    double *block_prev;     /* [U * 64] */
    double *block_cur;      /* [U * 64] */
    double *fdl_re;         /* [max_parts * U * 64] (NULL when max_parts == 1) */
    double *fdl_im;         /* [max_parts * U * 64] (NULL when max_parts == 1) */

    /* Preallocated RT output tail & chunk accumulators (zero stack bloat, zero RT allocations) */
    double *tail_out_cur;   /* [Y * 64] */
    double *tail_out_prev;  /* [Y * 64] */
    double *accum_cur;      /* [Y * 64] */
    double *accum_prev;     /* [Y * 64] */
};

static inline void *aligned_calloc32(size_t count, size_t elem_size) {
    if (count == 0 || elem_size == 0) return NULL;
    if (count > SIZE_MAX / elem_size) return NULL;
    size_t const total = count * elem_size;
    size_t const alloc_sz = (total + 31u) & ~(size_t)31u;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 32, alloc_sz) != 0 || !ptr) return NULL;
    memset(ptr, 0, alloc_sz);
    return ptr;
}

static inline bool is_power_of_two_i32(int32_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

static inline void compute_head_support(const double *rev_fir,
                                        int32_t len,
                                        int32_t *out_off,
                                        int32_t *out_len) {
    int32_t k0 = 0;
    while (k0 < len && rev_fir[k0] == 0.0) ++k0;
    if (k0 >= len) {
        *out_off = 0;
        *out_len = 0;
        return;
    }
    int32_t k1 = len - 1;
    while (k1 > k0 && rev_fir[k1] == 0.0) --k1;
    *out_off = k0;
    *out_len = k1 - k0 + 1;
}

static void destroy_slot(KSPMIMOSlot *s) {
    free(s->head_rev);      s->head_rev = NULL;
    free(s->head_offset);   s->head_offset = NULL;
    free(s->head_len);      s->head_len = NULL;
    free(s->tail_spec_idx); s->tail_spec_idx = NULL;
    free(s->tail_spec);     s->tail_spec = NULL;
    s->tail_idx_cap = 0;
    s->tail_spec_cap_blocks = 0;
}

/* 100% RT-safe evaluation of next 64-sample tail block for `slot` from shared input FDL */
static void eval_tail_partition_rt(const KSPMIMOConvolver *conv,
                                   const KSPMIMOSlot *slot,
                                   double *out_tail) {
    const int32_t U = conv->num_inputs;
    const int32_t Y = conv->num_outputs;
    const int32_t B = KSP_MIMO_PART_LEN;

    if (slot->num_parts <= 1 || slot->active_tail_count <= 0 || !conv->fdl_re || !conv->part_fft_setup) {
        memset(out_tail, 0, (size_t)Y * (size_t)B * sizeof(double));
        return;
    }

    const int32_t p_tail = slot->num_parts - 1;
    const int32_t head = conv->fdl_head;
    const int32_t ring_mask = conv->max_parts - 1;

    double acc_re[KSP_MIMO_PART_LEN] __attribute__((aligned(32)));
    double acc_im[KSP_MIMO_PART_LEN] __attribute__((aligned(32)));
    double y_time[KSP_MIMO_FFT_LEN]  __attribute__((aligned(32)));

    DSPDoubleSplitComplex acc_split = { acc_re, acc_im };
    DSPDoubleSplitComplex acc_tail  = { acc_re + 1, acc_im + 1 };
    const vDSP_Length tail_bins = (vDSP_Length)(B - 1);

    for (int32_t y = 0; y < Y; ++y) {
        memset(acc_re, 0, sizeof(acc_re));
        memset(acc_im, 0, sizeof(acc_im));
        double dc_sum = 0.0;
        double nyq_sum = 0.0;
        bool any_active = false;

        for (int32_t pt = 0; pt < p_tail; ++pt) {
            const int32_t ring_idx = (head + pt) & ring_mask;
            const size_t fdl_ring_base = (size_t)ring_idx * (size_t)U * (size_t)B;
            const int32_t *idx_row = slot->tail_spec_idx + ((size_t)y * (size_t)p_tail + (size_t)pt) * (size_t)U;

            for (int32_t u = 0; u < U; ++u) {
                const int32_t spec_block = idx_row[u];
                if (spec_block >= 0) {
                    any_active = true;
                    const double *u_re = conv->fdl_re + fdl_ring_base + (size_t)u * (size_t)B;
                    const double *u_im = conv->fdl_im + fdl_ring_base + (size_t)u * (size_t)B;
                    const double *h_re = slot->tail_spec + (size_t)spec_block * (size_t)KSP_MIMO_FFT_LEN;
                    const double *h_im = h_re + B;

                    dc_sum  = fma(u_re[0], h_re[0], dc_sum);
                    nyq_sum = fma(u_im[0], h_im[0], nyq_sum);

                    DSPDoubleSplitComplex u_tl = { (double *)(uintptr_t)(u_re + 1), (double *)(uintptr_t)(u_im + 1) };
                    DSPDoubleSplitComplex h_tl = { (double *)(uintptr_t)(h_re + 1), (double *)(uintptr_t)(h_im + 1) };
                    vDSP_zvmaD(&u_tl, 1, &h_tl, 1, &acc_tail, 1, &acc_tail, 1, tail_bins);
                }
            }
        }

        double *dst = out_tail + (size_t)y * (size_t)B;
        if (!any_active) {
            memset(dst, 0, (size_t)B * sizeof(double));
        } else {
            acc_re[0] = dc_sum;
            acc_im[0] = nyq_sum;
            vDSP_fft_zripD(conv->part_fft_setup, &acc_split, 1, KSP_MIMO_FFT_LOG2N, kFFTDirection_Inverse);
            vDSP_ztocD(&acc_split, 1, (DSPDoubleComplex *)y_time, 2, (vDSP_Length)B);
            /* Overlap-save keeps the linear-convolution second half [64 .. 127] */
            memcpy(dst, y_time + B, (size_t)B * sizeof(double));
        }
    }
}

KSPMIMOConvolver * _Nullable ksp_mimo_convolver_create(int32_t num_inputs,
                                                       int32_t num_outputs,
                                                       int32_t max_fir_len,
                                                       int32_t crossfade_samples) {
    if (num_inputs < 1 || num_inputs > KSP_MIMO_MAX_INPUTS) return NULL;
    if (num_outputs < 1 || num_outputs > KSP_MIMO_MAX_OUTPUTS) return NULL;
    if (max_fir_len < KSP_MIMO_MIN_FIR_LEN || max_fir_len > KSP_MIMO_MAX_FIR_LEN) return NULL;
    if (!is_power_of_two_i32(max_fir_len)) return NULL;

    KSPMIMOConvolver *conv = (KSPMIMOConvolver *)calloc(1, sizeof(KSPMIMOConvolver));
    if (!conv) return NULL;

    const int32_t U = num_inputs;
    const int32_t Y = num_outputs;
    const int32_t B = KSP_MIMO_PART_LEN;
    const int32_t max_parts = max_fir_len / B;
    const int32_t max_p_tail = max_parts - 1;

    conv->num_inputs = U;
    conv->num_outputs = Y;
    conv->max_fir_len = max_fir_len;
    conv->max_parts = max_parts;
    conv->crossfade_len = (crossfade_samples > 0) ? crossfade_samples : 0;
    atomic_init(&conv->slot_state, pack_slot_state(0u, 0u, false, KSP_MIMO_SLOT_NONE, false, false));

    conv->part_fft_setup = vDSP_create_fftsetupD(KSP_MIMO_FFT_LOG2N, kFFTRadix2);
    conv->head_hist      = (double *)aligned_calloc32((size_t)U * (size_t)(2 * B), sizeof(double));
    conv->block_prev     = (double *)aligned_calloc32((size_t)U * (size_t)B, sizeof(double));
    conv->block_cur      = (double *)aligned_calloc32((size_t)U * (size_t)B, sizeof(double));
    conv->tail_out_cur   = (double *)aligned_calloc32((size_t)Y * (size_t)B, sizeof(double));
    conv->tail_out_prev  = (double *)aligned_calloc32((size_t)Y * (size_t)B, sizeof(double));
    conv->accum_cur      = (double *)aligned_calloc32((size_t)Y * (size_t)B, sizeof(double));
    conv->accum_prev     = (double *)aligned_calloc32((size_t)Y * (size_t)B, sizeof(double));

    bool ok = (conv->part_fft_setup && conv->head_hist && conv->block_prev && conv->block_cur &&
               conv->tail_out_cur && conv->tail_out_prev && conv->accum_cur && conv->accum_prev);

    if (ok && max_parts > 1) {
        size_t const fdl_elems = (size_t)max_parts * (size_t)U * (size_t)B;
        conv->fdl_re = (double *)aligned_calloc32(fdl_elems, sizeof(double));
        conv->fdl_im = (double *)aligned_calloc32(fdl_elems, sizeof(double));
        if (!conv->fdl_re || !conv->fdl_im) ok = false;
    }

    const size_t uy = (size_t)U * (size_t)Y;
    const size_t max_tail_slots = (max_p_tail > 0) ? (uy * (size_t)max_p_tail) : 0u;
    /* Preallocate dense tail spectra up front for typical sizes (<= 16384 blocks = 16 MB/slot) */
    const size_t init_spec_blocks = (max_tail_slots <= 16384u) ? max_tail_slots : 0u;

    for (int i = 0; i < KSP_MIMO_NUM_SLOTS && ok; ++i) {
        KSPMIMOSlot *s = &conv->slots[i];
        s->fir_len = B;
        s->num_parts = 1;
        s->head_rev    = (double *)aligned_calloc32(uy * (size_t)B, sizeof(double));
        s->head_offset = (int32_t *)calloc(uy, sizeof(int32_t));
        s->head_len    = (int32_t *)calloc(uy, sizeof(int32_t));
        if (!s->head_rev || !s->head_offset || !s->head_len) {
            ok = false;
            break;
        }
        if (max_tail_slots > 0) {
            s->tail_spec_idx = (int32_t *)malloc(max_tail_slots * sizeof(int32_t));
            if (!s->tail_spec_idx) { ok = false; break; }
            for (size_t k = 0; k < max_tail_slots; ++k) s->tail_spec_idx[k] = -1;
            s->tail_idx_cap = max_tail_slots;
        }
        if (init_spec_blocks > 0) {
            s->tail_spec = (double *)aligned_calloc32(init_spec_blocks * (size_t)KSP_MIMO_FFT_LEN, sizeof(double));
            if (!s->tail_spec) { ok = false; break; }
            s->tail_spec_cap_blocks = init_spec_blocks;
        }
    }

    if (!ok) {
        ksp_mimo_convolver_destroy(conv);
        return NULL;
    }
    return conv;
}

void ksp_mimo_convolver_destroy(KSPMIMOConvolver * _Nullable conv) {
    if (!conv) return;
    if (conv->part_fft_setup) {
        vDSP_destroy_fftsetupD(conv->part_fft_setup);
        conv->part_fft_setup = NULL;
    }
    for (int i = 0; i < KSP_MIMO_NUM_SLOTS; ++i) {
        destroy_slot(&conv->slots[i]);
    }
    free(conv->head_hist);
    free(conv->block_prev);
    free(conv->block_cur);
    free(conv->fdl_re);
    free(conv->fdl_im);
    free(conv->tail_out_cur);
    free(conv->tail_out_prev);
    free(conv->accum_cur);
    free(conv->accum_prev);
    free(conv);
}

void ksp_mimo_convolver_reset(KSPMIMOConvolver *conv) {
    if (!conv) return;
    const int32_t U = conv->num_inputs;
    const int32_t Y = conv->num_outputs;
    const int32_t B = KSP_MIMO_PART_LEN;

    memset(conv->head_hist,     0, (size_t)U * (size_t)(2 * B) * sizeof(double));
    memset(conv->block_prev,    0, (size_t)U * (size_t)B * sizeof(double));
    memset(conv->block_cur,     0, (size_t)U * (size_t)B * sizeof(double));
    memset(conv->tail_out_cur,  0, (size_t)Y * (size_t)B * sizeof(double));
    memset(conv->tail_out_prev, 0, (size_t)Y * (size_t)B * sizeof(double));
    if (conv->fdl_re && conv->fdl_im) {
        size_t const fdl_bytes = (size_t)conv->max_parts * (size_t)U * (size_t)B * sizeof(double);
        memset(conv->fdl_re, 0, fdl_bytes);
        memset(conv->fdl_im, 0, fdl_bytes);
    }
    conv->in_cursor = 0;
    conv->fdl_head = 0;
    conv->xfade_rem = 0;

    /* Promote any pending staged slot and clear xfade_busy / ever_processed */
    uint32_t s = atomic_load_explicit(&conv->slot_state, memory_order_acquire);
    for (;;) {
        uint32_t act = unpack_active(s);
        uint32_t pend = unpack_pending(s);
        bool has_act = unpack_has_act(s);
        if (pend != KSP_MIMO_SLOT_NONE) {
            act = pend;
            has_act = true;
        }
        uint32_t next = pack_slot_state(act, 0u, false, KSP_MIMO_SLOT_NONE, has_act, false);
        if (atomic_compare_exchange_weak_explicit(&conv->slot_state, &s, next,
                                                  memory_order_acq_rel, memory_order_acquire)) {
            break;
        }
    }
}

bool ksp_mimo_convolver_stage(KSPMIMOConvolver *conv,
                              const double *h_irs,
                              int32_t fir_len) {
    if (!conv || !h_irs) return false;
    if (fir_len < KSP_MIMO_MIN_FIR_LEN || fir_len > conv->max_fir_len) return false;
    if (!is_power_of_two_i32(fir_len)) return false;

    /* 1. Claim a slot guaranteed unreferenced by the RT thread */
    uint32_t write_idx = 0u;
    uint32_t s = atomic_load_explicit(&conv->slot_state, memory_order_acquire);
    for (;;) {
        uint32_t pend = unpack_pending(s);
        if (pend != KSP_MIMO_SLOT_NONE) {
            /* Steal previously unconsumed pending slot before RT thread can pick it up */
            uint32_t next = pack_slot_state(unpack_active(s), unpack_prev(s),
                                            unpack_xfade(s), KSP_MIMO_SLOT_NONE,
                                            unpack_has_act(s), unpack_ever_proc(s));
            if (atomic_compare_exchange_weak_explicit(&conv->slot_state, &s, next,
                                                      memory_order_acq_rel, memory_order_acquire)) {
                write_idx = pend;
                break;
            }
        } else {
            uint32_t busy_mask = 0u;
            if (unpack_has_act(s)) busy_mask |= (1u << unpack_active(s));
            if (unpack_xfade(s))   busy_mask |= (1u << unpack_prev(s));
            for (uint32_t cand = 0u; cand < (uint32_t)KSP_MIMO_NUM_SLOTS; ++cand) {
                if ((busy_mask & (1u << cand)) == 0u) {
                    write_idx = cand;
                    break;
                }
            }
            break;
        }
    }

    KSPMIMOSlot *slot = &conv->slots[write_idx];
    const int32_t U = conv->num_inputs;
    const int32_t Y = conv->num_outputs;
    const int32_t B = KSP_MIMO_PART_LEN;
    const int32_t num_parts = fir_len / B;
    const int32_t p_tail = num_parts - 1;

    /* 2. Count active non-zero tail partitions so large sparse MIMO matrices stay compact */
    size_t active_blocks = 0;
    if (p_tail > 0) {
        for (int32_t y = 0; y < Y; ++y) {
            for (int32_t pt = 0; pt < p_tail; ++pt) {
                for (int32_t u = 0; u < U; ++u) {
                    const double *ir = h_irs + ((size_t)u * (size_t)Y + (size_t)y) * (size_t)fir_len;
                    const double *slice = ir + (size_t)(pt + 1) * (size_t)B;
                    double part_max = 0.0;
                    vDSP_maxmgvD(slice, 1, &part_max, (vDSP_Length)B);
                    if (part_max > 1.0e-30) {
                        ++active_blocks;
                    }
                }
            }
        }
        if (active_blocks > slot->tail_spec_cap_blocks) {
            double *new_spec = (double *)aligned_calloc32(active_blocks * (size_t)KSP_MIMO_FFT_LEN, sizeof(double));
            if (!new_spec) return false;
            free(slot->tail_spec);
            slot->tail_spec = new_spec;
            slot->tail_spec_cap_blocks = active_blocks;
        }
    }

    /* 3. Stage 64-tap reversed heads & 128-pt pre-scaled overlap-save tail FFTs */
    for (int32_t u = 0; u < U; ++u) {
        for (int32_t y = 0; y < Y; ++y) {
            const size_t pair = (size_t)u * (size_t)Y + (size_t)y;
            const double *ir = h_irs + pair * (size_t)fir_len;
            double *h_rev = slot->head_rev + pair * (size_t)B;
            memcpy(h_rev, ir, (size_t)B * sizeof(double));
            vDSP_vrvrsD(h_rev, 1, (vDSP_Length)B);
            compute_head_support(h_rev, B, &slot->head_offset[pair], &slot->head_len[pair]);
        }
    }

    /* vDSP_fft_zripD Forward x Forward -> Inverse has gain 4 * N_fft (4 * 128 = 512) */
    const double part_prescale = 0.25 / (double)KSP_MIMO_FFT_LEN;
    double g_pad[KSP_MIMO_FFT_LEN] __attribute__((aligned(32)));
    memset(g_pad + B, 0, (size_t)B * sizeof(double));

    int32_t spec_cursor = 0;
    for (int32_t y = 0; y < Y; ++y) {
        for (int32_t pt = 0; pt < p_tail; ++pt) {
            int32_t *idx_row = slot->tail_spec_idx + ((size_t)y * (size_t)p_tail + (size_t)pt) * (size_t)U;
            for (int32_t u = 0; u < U; ++u) {
                const double *ir = h_irs + ((size_t)u * (size_t)Y + (size_t)y) * (size_t)fir_len;
                const double *slice = ir + (size_t)(pt + 1) * (size_t)B;
                double part_max = 0.0;
                vDSP_maxmgvD(slice, 1, &part_max, (vDSP_Length)B);
                if (part_max <= 1.0e-30) {
                    idx_row[u] = -1;
                } else {
                    const int32_t blk = spec_cursor++;
                    idx_row[u] = blk;
                    double *h_re = slot->tail_spec + (size_t)blk * (size_t)KSP_MIMO_FFT_LEN;
                    double *h_im = h_re + B;
                    memcpy(g_pad, slice, (size_t)B * sizeof(double));
                    DSPDoubleSplitComplex h_sp = { h_re, h_im };
                    vDSP_ctozD((const DSPDoubleComplex *)g_pad, 2, &h_sp, 1, (vDSP_Length)B);
                    vDSP_fft_zripD(conv->part_fft_setup, &h_sp, 1, KSP_MIMO_FFT_LOG2N, kFFTDirection_Forward);
                    vDSP_vsmulD(h_re, 1, &part_prescale, h_re, 1, (vDSP_Length)KSP_MIMO_FFT_LEN);
                }
            }
        }
    }

    slot->fir_len = fir_len;
    slot->num_parts = num_parts;
    slot->active_tail_count = spec_cursor;

    /* 4. Publish atomically:
     *    - If process() has not yet run since create/reset, activate directly with 1.0 gain from sample 0.
     *    - Otherwise publish as `pending` for clickless C1 crossfade on the RT thread. */
    s = atomic_load_explicit(&conv->slot_state, memory_order_acquire);
    for (;;) {
        bool const has_act = unpack_has_act(s);
        bool const ever_pr = unpack_ever_proc(s);
        uint32_t next;
        if (!has_act || !ever_pr) {
            next = pack_slot_state(write_idx, 0u, false, KSP_MIMO_SLOT_NONE, true, ever_pr);
        } else {
            next = pack_slot_state(unpack_active(s), unpack_prev(s),
                                   unpack_xfade(s), write_idx, true, true);
        }
        if (atomic_compare_exchange_weak_explicit(&conv->slot_state, &s, next,
                                                  memory_order_acq_rel, memory_order_acquire)) {
            break;
        }
    }
    return true;
}

static inline void eval_head_chunk_rt(const KSPMIMOConvolver *conv,
                                      const KSPMIMOSlot *slot,
                                      const double *tail_src,
                                      int32_t cur_in_part,
                                      int32_t chunk,
                                      int32_t y_eval,
                                      double *accum_buf) {
    const int32_t U = conv->num_inputs;
    const int32_t Y = conv->num_outputs;
    const int32_t B = KSP_MIMO_PART_LEN;
    const vDSP_Length N_v = (vDSP_Length)chunk;
    double conv_tmp[KSP_MIMO_PART_LEN] __attribute__((aligned(32)));

    for (int32_t y = 0; y < y_eval; ++y) {
        memcpy(accum_buf + (size_t)y * (size_t)B,
               tail_src + (size_t)y * (size_t)B + (size_t)cur_in_part,
               (size_t)chunk * sizeof(double));
    }

    for (int32_t u = 0; u < U; ++u) {
        const double *h_in = conv->head_hist + (size_t)u * (size_t)(2 * B);
        const size_t u_base = (size_t)u * (size_t)Y;
        for (int32_t y = 0; y < y_eval; ++y) {
            const size_t pair = u_base + (size_t)y;
            const int32_t d_len = slot->head_len[pair];
            if (d_len > 0) {
                const int32_t d_off = slot->head_offset[pair];
                const double *f_rev = slot->head_rev + pair * (size_t)B + d_off;
                vDSP_convD(h_in + d_off, 1, f_rev, 1, conv_tmp, 1, N_v, (vDSP_Length)d_len);
                double *acc_y = accum_buf + (size_t)y * (size_t)B;
                vDSP_vaddD(acc_y, 1, conv_tmp, 1, acc_y, 1, N_v);
            }
        }
    }
}

void ksp_mimo_convolver_process(KSPMIMOConvolver *conv,
                                const double *input_interleaved,
                                int32_t in_Count,
                                double *output_planar,
                                int32_t out_channels,
                                int32_t out_stride,
                                int32_t frames,
                                bool accumulate) {
    if (!conv || !input_interleaved || !output_planar || frames <= 0 || out_channels <= 0 || out_stride < frames) {
        return;
    }

    /* Mark convolver as actively streaming so concurrent stage() calls crossfade instead of hard-swapping */
    uint32_t st = atomic_load_explicit(&conv->slot_state, memory_order_acquire);
    while (!unpack_ever_proc(st)) {
        uint32_t next = st | STATE_EVER_PROC;
        if (atomic_compare_exchange_weak_explicit(&conv->slot_state, &st, next,
                                                  memory_order_acq_rel, memory_order_acquire)) {
            st = next;
            break;
        }
    }

    const int32_t U = conv->num_inputs;
    const int32_t Y = conv->num_outputs;
    const int32_t B = KSP_MIMO_PART_LEN;
    const int32_t u_copy = (in_Count <= 0) ? 0 : ((in_Count < U) ? in_Count : U);
    const int32_t in_stride = (in_Count > 0) ? in_Count : 0;
    const int32_t y_eval = (out_channels < Y) ? out_channels : Y;

    if (!accumulate && out_channels > y_eval) {
        for (int32_t y = y_eval; y < out_channels; ++y) {
            memset(output_planar + (size_t)y * (size_t)out_stride, 0, (size_t)frames * sizeof(double));
        }
    }

    double u_time[KSP_MIMO_FFT_LEN] __attribute__((aligned(32)));
    int32_t offset = 0;

    while (offset < frames) {
        /* Lock-free pickup of staged IR slot whenever not currently mid-crossfade */
        st = atomic_load_explicit(&conv->slot_state, memory_order_acquire);
        if (conv->xfade_rem == 0) {
            for (;;) {
                uint32_t pend = unpack_pending(st);
                bool was_xf = unpack_xfade(st);
                if (pend == KSP_MIMO_SLOT_NONE && !was_xf) break;

                if (pend != KSP_MIMO_SLOT_NONE) {
                    uint32_t old_act = unpack_active(st);
                    bool do_xf = unpack_has_act(st) && (conv->crossfade_len > 0) && (pend != old_act);
                    uint32_t next = pack_slot_state(pend, do_xf ? old_act : 0u,
                                                    do_xf, KSP_MIMO_SLOT_NONE, true, true);
                    if (atomic_compare_exchange_weak_explicit(&conv->slot_state, &st, next,
                                                              memory_order_acq_rel, memory_order_acquire)) {
                        st = next;
                        if (do_xf) {
                            memcpy(conv->tail_out_prev, conv->tail_out_cur,
                                   (size_t)Y * (size_t)B * sizeof(double));
                            conv->xfade_rem = conv->crossfade_len;
                        }
                        /* Immediately synthesize new slot's tail block from shared FDL history */
                        eval_tail_partition_rt(conv, &conv->slots[pend], conv->tail_out_cur);
                        break;
                    }
                } else {
                    /* Clear stale xfade_busy flag now that crossfade has finished */
                    uint32_t next = pack_slot_state(unpack_active(st), 0u,
                                                    false, KSP_MIMO_SLOT_NONE,
                                                    unpack_has_act(st), true);
                    if (atomic_compare_exchange_weak_explicit(&conv->slot_state, &st, next,
                                                              memory_order_acq_rel, memory_order_acquire)) {
                        st = next;
                        break;
                    }
                }
            }
        }

        const int32_t cur = conv->in_cursor;
        const int32_t rem_part = B - cur;
        int32_t chunk = frames - offset;
        if (chunk > rem_part) chunk = rem_part;

        /* 1. Push interleaved input chunk into per-input head delay lines and current 64-frame block */
        for (int32_t u = 0; u < u_copy; ++u) {
            double *h_in = conv->head_hist + (size_t)u * (size_t)(2 * B) + (B - 1);
            double *blk  = conv->block_cur + (size_t)u * (size_t)B + cur;
            const double *src = input_interleaved + (size_t)offset * (size_t)in_stride + (size_t)u;
            for (int32_t i = 0; i < chunk; ++i) {
                double const x = src[(size_t)i * (size_t)in_stride];
                h_in[i] = x;
                blk[i] = x;
            }
        }
        for (int32_t u = u_copy; u < U; ++u) {
            memset(conv->head_hist + (size_t)u * (size_t)(2 * B) + (B - 1), 0, (size_t)chunk * sizeof(double));
            memset(conv->block_cur + (size_t)u * (size_t)B + cur, 0, (size_t)chunk * sizeof(double));
        }

        /* 2. Convolve head + add FDL tail for active slot (and prev slot if crossfading) */
        if (!unpack_has_act(st)) {
            if (!accumulate) {
                for (int32_t y = 0; y < y_eval; ++y) {
                    memset(output_planar + (size_t)y * (size_t)out_stride + (size_t)offset,
                           0, (size_t)chunk * sizeof(double));
                }
            }
        } else {
            const KSPMIMOSlot *act_slot = &conv->slots[unpack_active(st)];
            eval_head_chunk_rt(conv, act_slot, conv->tail_out_cur, cur, chunk, y_eval, conv->accum_cur);

            if (conv->xfade_rem > 0) {
                const KSPMIMOSlot *prv_slot = &conv->slots[unpack_prev(st)];
                eval_head_chunk_rt(conv, prv_slot, conv->tail_out_prev, cur, chunk, y_eval, conv->accum_prev);

                const double inv_len = 1.0 / (double)conv->crossfade_len;
                for (int32_t i = 0; i < chunk; ++i) {
                    double w_new = 1.0;
                    if (conv->xfade_rem > 0) {
                        int32_t const pos = conv->crossfade_len - conv->xfade_rem + 1;
                        w_new = (pos >= conv->crossfade_len) ? 1.0 : (0.5 * (1.0 - cos(M_PI * (double)pos * inv_len)));
                        conv->xfade_rem--;
                    }
                    double const w_old = 1.0 - w_new;
                    for (int32_t y = 0; y < y_eval; ++y) {
                        double const y_new = conv->accum_cur[(size_t)y * (size_t)B + (size_t)i];
                        double const y_old = conv->accum_prev[(size_t)y * (size_t)B + (size_t)i];
                        double const mixed = fma(w_new, y_new, w_old * y_old);
                        double *dst = output_planar + (size_t)y * (size_t)out_stride + (size_t)(offset + i);
                        *dst = accumulate ? (*dst + mixed) : mixed;
                    }
                }

                /* Release prev slot immediately if crossfade finished inside this chunk */
                if (conv->xfade_rem == 0) {
                    uint32_t cur_s = atomic_load_explicit(&conv->slot_state, memory_order_acquire);
                    for (;;) {
                        if (!unpack_xfade(cur_s)) break;
                        uint32_t next = pack_slot_state(unpack_active(cur_s), 0u, false,
                                                        unpack_pending(cur_s), unpack_has_act(cur_s), true);
                        if (atomic_compare_exchange_weak_explicit(&conv->slot_state, &cur_s, next,
                                                                  memory_order_acq_rel, memory_order_acquire)) {
                            break;
                        }
                    }
                }
            } else {
                const vDSP_Length N_v = (vDSP_Length)chunk;
                for (int32_t y = 0; y < y_eval; ++y) {
                    const double *src_y = conv->accum_cur + (size_t)y * (size_t)B;
                    double *dst_y = output_planar + (size_t)y * (size_t)out_stride + (size_t)offset;
                    if (accumulate) {
                        vDSP_vaddD(dst_y, 1, src_y, 1, dst_y, 1, N_v);
                    } else {
                        memcpy(dst_y, src_y, (size_t)chunk * sizeof(double));
                    }
                }
            }
        }

        /* 3. Shift per-input head history left by `chunk` */
        for (int32_t u = 0; u < U; ++u) {
            double *h_base = conv->head_hist + (size_t)u * (size_t)(2 * B);
            memmove(h_base, h_base + chunk, (size_t)(B - 1) * sizeof(double));
        }

        conv->in_cursor = cur + chunk;
        offset += chunk;

        /* 4. Strictly at global multiples of B = 64 samples: compute shared O(U) forward FFTs & O(Y) tail IFFTs */
        if (conv->in_cursor == B) {
            conv->in_cursor = 0;
            if (conv->max_parts > 1 && conv->fdl_re && conv->part_fft_setup) {
                const int32_t ring_mask = conv->max_parts - 1;
                const int32_t new_head = (conv->fdl_head + ring_mask) & ring_mask;
                conv->fdl_head = new_head;
                const size_t fdl_ring_base = (size_t)new_head * (size_t)U * (size_t)B;

                for (int32_t u = 0; u < U; ++u) {
                    double *prev_u = conv->block_prev + (size_t)u * (size_t)B;
                    double *cur_u  = conv->block_cur  + (size_t)u * (size_t)B;
                    memcpy(u_time, prev_u, (size_t)B * sizeof(double));
                    memcpy(u_time + B, cur_u, (size_t)B * sizeof(double));
                    memcpy(prev_u, cur_u, (size_t)B * sizeof(double));

                    DSPDoubleSplitComplex u_sp = {
                        conv->fdl_re + fdl_ring_base + (size_t)u * (size_t)B,
                        conv->fdl_im + fdl_ring_base + (size_t)u * (size_t)B
                    };
                    vDSP_ctozD((const DSPDoubleComplex *)u_time, 2, &u_sp, 1, (vDSP_Length)B);
                    vDSP_fft_zripD(conv->part_fft_setup, &u_sp, 1, KSP_MIMO_FFT_LOG2N, kFFTDirection_Forward);
                }

                uint32_t cur_s = atomic_load_explicit(&conv->slot_state, memory_order_acquire);
                if (unpack_has_act(cur_s)) {
                    eval_tail_partition_rt(conv, &conv->slots[unpack_active(cur_s)], conv->tail_out_cur);
                    if (conv->xfade_rem > 0) {
                        eval_tail_partition_rt(conv, &conv->slots[unpack_prev(cur_s)], conv->tail_out_prev);
                    }
                }
            }
        }
    }
}

int32_t ksp_mimo_convolver_num_inputs(const KSPMIMOConvolver *conv) {
    return conv ? conv->num_inputs : 0;
}

int32_t ksp_mimo_convolver_num_outputs(const KSPMIMOConvolver *conv) {
    return conv ? conv->num_outputs : 0;
}

int32_t ksp_mimo_convolver_max_fir_len(const KSPMIMOConvolver *conv) {
    return conv ? conv->max_fir_len : 0;
}

int32_t ksp_mimo_convolver_active_fir_len(const KSPMIMOConvolver *conv) {
    if (!conv) return 0;
    uint32_t s = atomic_load_explicit(&conv->slot_state, memory_order_acquire);
    return unpack_has_act(s) ? conv->slots[unpack_active(s)].fir_len : 0;
}

int32_t ksp_mimo_convolver_active_tail_partitions(const KSPMIMOConvolver *conv) {
    if (!conv) return 0;
    uint32_t s = atomic_load_explicit(&conv->slot_state, memory_order_acquire);
    return unpack_has_act(s) ? conv->slots[unpack_active(s)].active_tail_count : 0;
}

void ksp_mimo_interleave_planar(const double *input_planar,
                                intptr_t input_stride,
                                intptr_t offset,
                                double *dst_interleaved,
                                int32_t num_inputs,
                                int32_t chunk) {
    if (chunk <= 0 || num_inputs <= 0) return;
    intptr_t const n = (intptr_t)chunk;
    intptr_t const inc_src = 1;
    intptr_t const inc_dst = (intptr_t)num_inputs;
    for (int32_t u = 0; u < num_inputs; ++u) {
        const double *src_row = input_planar + (intptr_t)u * input_stride + offset;
        dcopy_(&n, src_row, &inc_src, dst_interleaved + u, &inc_dst);
    }
}

void ksp_mimo_dual_modulate_chunk(KSPDPMIMOModState *state,
                                  const double *src_interleaved,
                                  double *aux_interleaved,
                                  double *filter_states,
                                  double *g_vec,
                                  double *p_vec,
                                  double *hf_vec,
                                  int32_t num_inputs,
                                  int32_t chunk) {
    if (chunk <= 0 || num_inputs <= 0) return;
    int32_t const U = num_inputs;
    bool const slewing = (state->gain_slew_remaining > 0)
                      || (state->pole_slew_remaining > 0)
                      || (state->hf_slew_remaining > 0);

    if (!slewing) {
        double const g = state->current_gain;
        double const p = state->current_pole;
        double const one_minus_p = 1.0 - p;
        double const hf = state->current_hf_gain;

        for (int32_t u = 0; u < U; ++u) {
            double s = filter_states[u];
            const double *src_ptr = src_interleaved + u;
            double *dst_ptr = aux_interleaved + u;
            if (p == 0.0) {
                for (int32_t f = 0; f < chunk; ++f) {
                    double const x = *src_ptr;
                    s = x;
                    *dst_ptr = g * x;
                    src_ptr += U;
                    dst_ptr += U;
                }
            } else if (hf == 0.0) {
                for (int32_t f = 0; f < chunk; ++f) {
                    double const x = *src_ptr;
                    s = fma(one_minus_p, x, p * s);
                    *dst_ptr = g * s;
                    src_ptr += U;
                    dst_ptr += U;
                }
            } else {
                for (int32_t f = 0; f < chunk; ++f) {
                    double const x = *src_ptr;
                    s = fma(one_minus_p, x, p * s);
                    *dst_ptr = g * fma(hf, x - s, s);
                    src_ptr += U;
                    dst_ptr += U;
                }
            }
            filter_states[u] = s;
        }
    } else {
        double cur_g = state->current_gain;
        double const step_g = state->gain_step;
        double const tgt_g = state->last_target_gain;
        intptr_t rem_g = state->gain_slew_remaining;

        double cur_p = state->current_pole;
        double const step_p = state->pole_step;
        double const tgt_p = state->last_target_pole;
        intptr_t rem_p = state->pole_slew_remaining;

        double cur_hf = state->current_hf_gain;
        double const step_hf = state->hf_gain_step;
        double const tgt_hf = state->last_target_hf_gain;
        intptr_t rem_hf = state->hf_slew_remaining;

        for (int32_t f = 0; f < chunk; ++f) {
            if (rem_g > 0) {
                rem_g -= 1;
                cur_g = (rem_g == 0) ? tgt_g : (cur_g + step_g);
            }
            if (rem_p > 0) {
                rem_p -= 1;
                cur_p = (rem_p == 0) ? tgt_p : (cur_p + step_p);
            }
            if (rem_hf > 0) {
                rem_hf -= 1;
                cur_hf = (rem_hf == 0) ? tgt_hf : (cur_hf + step_hf);
            }
            g_vec[f] = cur_g;
            p_vec[f] = cur_p;
            hf_vec[f] = cur_hf;
        }

        state->current_gain = cur_g;
        state->gain_slew_remaining = rem_g;
        state->current_pole = cur_p;
        state->pole_slew_remaining = rem_p;
        state->current_hf_gain = cur_hf;
        state->hf_slew_remaining = rem_hf;

        for (int32_t u = 0; u < U; ++u) {
            double s = filter_states[u];
            const double *src_ptr = src_interleaved + u;
            double *dst_ptr = aux_interleaved + u;
            for (int32_t f = 0; f < chunk; ++f) {
                double const x = *src_ptr;
                double const p = p_vec[f];
                s = fma(1.0 - p, x, p * s);
                double const hf = hf_vec[f];
                double const shaped = (hf == 0.0) ? s : fma(hf, x - s, s);
                *dst_ptr = g_vec[f] * shaped;
                src_ptr += U;
                dst_ptr += U;
            }
            filter_states[u] = s;
        }
    }
}

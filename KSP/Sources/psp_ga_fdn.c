#include "psp_ga_fdn.h"
#include <math.h>
#include <simd/simd.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static inline double fdn_sanitize_finite(double x) {
    return isfinite(x) ? x : 0.0;
}

static inline double fdn_clamp_loop_gain(double g) {
    if (!isfinite(g)) return 0.0;
    return simd_clamp(g, -0.999999, 0.999999);
}

static inline double fdn_clamp_pole(double p) {
    if (!isfinite(p)) return 0.0;
    return simd_clamp(p, 0.0, 0.9995);
}

struct PSPGAFDNState {
    int32_t line_count;
    int32_t lengths[PSP_GA_FDN_MAX_LINES];
    int32_t write_pos[PSP_GA_FDN_MAX_LINES];
    double *delay_buf[PSP_GA_FDN_MAX_LINES];

    /* 1-pole shelf damping per line:
     * H_i(z) = g_dc * ( (1 - b_i) + b_i * (1 - p_i) / (1 - p_i z^-1) )
     * Wait: simpler Jot absorbent 1-pole form with exact DC = g_dc and Nyquist = g_hf:
     * Let y[n] = a0 * x[n] + a1 * x[n-1] + p * y[n-1]
     * At DC (z=1): (a0 + a1) / (1 - p) = g_dc
     * At Nyquist (z=-1): (a0 - a1) / (1 + p) = g_hf
     * => a0 = 0.5 * (g_dc*(1-p) + g_hf*(1+p))
     *    a1 = 0.5 * (g_dc*(1-p) - g_hf*(1+p))
     * Stable for |p| < 1 and strictly passive (|H(e^jw)| <= max(g_dc, g_hf)) for all w!
     */
    double a0[PSP_GA_FDN_MAX_LINES];
    double a1[PSP_GA_FDN_MAX_LINES];
    double pole[PSP_GA_FDN_MAX_LINES];
    double x_prev[PSP_GA_FDN_MAX_LINES];
    double y_prev[PSP_GA_FDN_MAX_LINES];

    double input_gain[PSP_GA_FDN_MAX_LINES];
    double output_gain[PSP_GA_FDN_MAX_LINES];
    bool use_hadamard;

    /* Predelay line for FDN input */
    int32_t predelay_len;
    int32_t predelay_pos;
    double *predelay_buf;

    /* Early-reflection fractional delay tap bank */
    int32_t early_count;
    PSPGAEarlyTap *early_taps;
    int32_t early_hist_len;
    int32_t early_hist_pos;
    double *early_hist_buf;

    int32_t fade_in_samples;
    int64_t sample_counter;
};

static inline void mix_hadamard(double *v, int32_t n) {
    if (n == 16) {
        /* 16x16 orthogonal Fast Walsh-Hadamard transform composed with a signed coprime
         * stride-3 permutation: Q^T Q = I_16 with |Q_ij| = 1/4 across all 16 delay lines,
         * breaking 2-cycle involution (H^2 = I) to prevent metallic eigenmode clustering. */
        const double a0 = v[0] + v[1],   a1 = v[0] - v[1],   a2 = v[2] + v[3],   a3 = v[2] - v[3];
        const double a4 = v[4] + v[5],   a5 = v[4] - v[5],   a6 = v[6] + v[7],   a7 = v[6] - v[7];
        const double a8 = v[8] + v[9],   a9 = v[8] - v[9],   a10= v[10]+ v[11],  a11= v[10]- v[11];
        const double a12= v[12]+ v[13],  a13= v[12]- v[13],  a14= v[14]+ v[15],  a15= v[14]- v[15];

        const double b0 = a0 + a2,   b1 = a1 + a3,   b2 = a0 - a2,   b3 = a1 - a3;
        const double b4 = a4 + a6,   b5 = a5 + a7,   b6 = a4 - a6,   b7 = a5 - a7;
        const double b8 = a8 + a10,  b9 = a9 + a11,  b10= a8 - a10,  b11= a9 - a11;
        const double b12= a12+ a14,  b13= a13+ a15,  b14= a12- a14,  b15= a13- a15;

        const double c0 = b0 + b4,   c1 = b1 + b5,   c2 = b2 + b6,   c3 = b3 + b7;
        const double c4 = b0 - b4,   c5 = b1 - b5,   c6 = b2 - b6,   c7 = b3 - b7;
        const double c8 = b8 + b12,  c9 = b9 + b13,  c10= b10+ b14,  c11= b11+ b15;
        const double c12= b8 - b12,  c13= b9 - b13,  c14= b10- b14,  c15= b11- b15;

        v[0]  =  0.25 * (c0 + c8);
        v[1]  = -0.25 * (c3 + c11);
        v[2]  =  0.25 * (c6 + c14);
        v[3]  = -0.25 * (c1 - c9);
        v[4]  = -0.25 * (c4 - c12);
        v[5]  = -0.25 * (c7 - c15);
        v[6]  =  0.25 * (c2 + c10);
        v[7]  = -0.25 * (c5 - c13);
        v[8]  = -0.25 * (c0 - c8);
        v[9]  = -0.25 * (c3 - c11);
        v[10] =  0.25 * (c6 - c14);
        v[11] =  0.25 * (c1 + c9);
        v[12] = -0.25 * (c4 + c12);
        v[13] =  0.25 * (c7 + c15);
        v[14] = -0.25 * (c2 - c10);
        v[15] =  0.25 * (c5 + c13);
        return;
    }
    /* Normalized Walsh-Hadamard transform (unitary: H^T H = I) for n in {4, 8}. */
    for (int32_t step = 1; step < n; step <<= 1) {
        for (int32_t i = 0; i < n; i += (step << 1)) {
            for (int32_t j = 0; j < step; ++j) {
                double a = v[i + j];
                double b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    double scale = 1.0 / sqrt((double)n);
    for (int32_t i = 0; i < n; ++i) v[i] *= scale;
}

static inline void mix_householder(double *v, int32_t n) {
    /* Unitary Householder reflection: H = I - (2/n) 1 1^T (H^T H = I). */
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) sum += v[i];
    double c = (2.0 / (double)n) * sum;
    for (int32_t i = 0; i < n; ++i) v[i] = v[i] - c;
}

void psp_ga_fdn_mix_vector(double *v, int32_t n, bool use_hadamard) {
    if (!v || (n != 4 && n != 8 && n != 16)) return;
    if (use_hadamard) {
        mix_hadamard(v, n);
    } else {
        mix_householder(v, n);
    }
}

PSPGAFDNState *psp_ga_fdn_create(const PSPGAFDNConfig *config,
                                 const PSPGAEarlyTap *early_taps,
                                 int32_t early_tap_count) {
    if (!config) return NULL;
    int32_t n = config->line_count;
    if (n != 4 && n != 8 && n != 16) return NULL;

    PSPGAFDNState *s = (PSPGAFDNState *)calloc(1, sizeof(PSPGAFDNState));
    if (!s) return NULL;

    s->line_count = n;
    s->use_hadamard = config->use_hadamard;
    s->fade_in_samples = config->fade_in_samples > 0 ? config->fade_in_samples : 0;

    for (int32_t i = 0; i < n; ++i) {
        int32_t len = config->lengths[i] >= 4 ? config->lengths[i] : 4;
        s->lengths[i] = len;
        s->delay_buf[i] = (double *)calloc((size_t)len, sizeof(double));
        if (!s->delay_buf[i]) { psp_ga_fdn_destroy(s); return NULL; }

        double p = fdn_clamp_pole(config->pole[i]);
        double gdc = fdn_clamp_loop_gain(config->g_dc[i]);
        double ghf = fdn_clamp_loop_gain(config->g_hf[i]);
        s->pole[i] = p;
        s->a0[i] = 0.5 * (gdc * (1.0 - p) + ghf * (1.0 + p));
        s->a1[i] = 0.5 * (gdc * (1.0 - p) - ghf * (1.0 + p));
        s->input_gain[i] = fdn_sanitize_finite(config->input_gain[i]);
        s->output_gain[i] = fdn_sanitize_finite(config->output_gain[i]);
    }

    if (config->predelay_samples > 0) {
        s->predelay_len = config->predelay_samples;
        s->predelay_buf = (double *)calloc((size_t)s->predelay_len, sizeof(double));
        if (!s->predelay_buf) { psp_ga_fdn_destroy(s); return NULL; }
    }

    if (early_taps && early_tap_count > 0) {
        s->early_count = early_tap_count;
        s->early_taps = (PSPGAEarlyTap *)malloc((size_t)early_tap_count * sizeof(PSPGAEarlyTap));
        if (!s->early_taps) { psp_ga_fdn_destroy(s); return NULL; }

        int32_t max_delay = 4;
        for (int32_t t = 0; t < early_tap_count; ++t) {
            int32_t d = early_taps[t].delay >= 1 ? early_taps[t].delay : 1;
            s->early_taps[t].delay = d;
            s->early_taps[t].w[0] = fdn_sanitize_finite(early_taps[t].w[0]);
            s->early_taps[t].w[1] = fdn_sanitize_finite(early_taps[t].w[1]);
            s->early_taps[t].w[2] = fdn_sanitize_finite(early_taps[t].w[2]);
            s->early_taps[t].w[3] = fdn_sanitize_finite(early_taps[t].w[3]);
            if (d + 3 > max_delay) max_delay = d + 3;
        }
        s->early_hist_len = max_delay + 4;
        s->early_hist_buf = (double *)calloc((size_t)s->early_hist_len, sizeof(double));
        if (!s->early_hist_buf) { psp_ga_fdn_destroy(s); return NULL; }
    }

    return s;
}

void psp_ga_fdn_destroy(PSPGAFDNState *state) {
    if (!state) return;
    for (int32_t i = 0; i < PSP_GA_FDN_MAX_LINES; ++i) {
        free(state->delay_buf[i]);
    }
    free(state->predelay_buf);
    free(state->early_taps);
    free(state->early_hist_buf);
    free(state);
}

void psp_ga_fdn_reset(PSPGAFDNState *state) {
    if (!state) return;
    for (int32_t i = 0; i < state->line_count; ++i) {
        memset(state->delay_buf[i], 0, (size_t)state->lengths[i] * sizeof(double));
        state->write_pos[i] = 0;
        state->x_prev[i] = 0.0;
        state->y_prev[i] = 0.0;
    }
    if (state->predelay_buf) {
        memset(state->predelay_buf, 0, (size_t)state->predelay_len * sizeof(double));
        state->predelay_pos = 0;
    }
    if (state->early_hist_buf) {
        memset(state->early_hist_buf, 0, (size_t)state->early_hist_len * sizeof(double));
        state->early_hist_pos = 0;
    }
    state->sample_counter = 0;
}

void psp_ga_fdn_process(PSPGAFDNState *state,
                        const double *input,
                        double *output,
                        int32_t frames,
                        bool accumulate) {
    if (!state || !input || !output || frames <= 0) return;

    const int32_t n = state->line_count;
    const int32_t e_count = state->early_count;
    const int32_t e_len = state->early_hist_len;
    const int32_t pre_len = state->predelay_len;
    const int32_t fade_len = state->fade_in_samples;
    double mixed[PSP_GA_FDN_MAX_LINES];

    for (int32_t f = 0; f < frames; ++f) {
        double x = input[f];
        double y_early = 0.0;

        /* 1) Early-reflection 4-point cubic Lagrange tap bank */
        if (e_count > 0) {
            int32_t wp = state->early_hist_pos;
            state->early_hist_buf[wp] = x;

            for (int32_t t = 0; t < e_count; ++t) {
                int32_t d = state->early_taps[t].delay;
                const double *w = state->early_taps[t].w;
                /* Nodes at delay - 1, delay, delay + 1, delay + 2 (wrap-safe for any d) */
                int32_t i0 = (wp - (d - 1)) % e_len;
                if (i0 < 0) i0 += e_len;
                int32_t i1 = i0 ? (i0 - 1) : (e_len - 1);
                int32_t i2 = i1 ? (i1 - 1) : (e_len - 1);
                int32_t i3 = i2 ? (i2 - 1) : (e_len - 1);
                y_early += w[0] * state->early_hist_buf[i0]
                         + w[1] * state->early_hist_buf[i1]
                         + w[2] * state->early_hist_buf[i2]
                         + w[3] * state->early_hist_buf[i3];
            }

            wp += 1;
            if (wp >= e_len) wp = 0;
            state->early_hist_pos = wp;
        }

        /* 2) FDN predelay */
        double x_fdn = x;
        if (pre_len > 0) {
            int32_t pp = state->predelay_pos;
            x_fdn = state->predelay_buf[pp];
            state->predelay_buf[pp] = x;
            pp += 1;
            if (pp >= pre_len) pp = 0;
            state->predelay_pos = pp;
        }

        /* 3) Read delay lines & apply frequency-dependent 1-pole shelf damping */
        double y_late = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            int32_t pos = state->write_pos[i];
            double raw = state->delay_buf[i][pos];
            double filt = state->a0[i] * raw
                        + state->a1[i] * state->x_prev[i]
                        + state->pole[i] * state->y_prev[i];
            state->x_prev[i] = raw;
            state->y_prev[i] = filt;
            mixed[i] = filt;
            y_late += state->output_gain[i] * filt;
        }

        /* 4) Unitary feedback mixing */
        if (state->use_hadamard) {
            mix_hadamard(mixed, n);
        } else {
            mix_householder(mixed, n);
        }

        /* 5) Write back mixed feedback + input injection */
        for (int32_t i = 0; i < n; ++i) {
            int32_t pos = state->write_pos[i];
            state->delay_buf[i][pos] = mixed[i] + state->input_gain[i] * x_fdn;
            pos += 1;
            if (pos >= state->lengths[i]) pos = 0;
            state->write_pos[i] = pos;
        }

        /* Optional smooth fade-in on late tail when rendering an IR */
        double late_env = 1.0;
        if (fade_len > 0) {
            int64_t t_after_pre = state->sample_counter - (int64_t)pre_len;
            if (t_after_pre < 0) {
                late_env = 0.0;
            } else if (t_after_pre < fade_len) {
                double u = (double)t_after_pre / (double)fade_len;
                late_env = u * u * (3.0 - 2.0 * u);
            }
        }
        state->sample_counter += 1;

        double y = y_early + late_env * y_late;
        output[f] = accumulate ? (output[f] + y) : y;
    }
}

void psp_ga_fdn_render_ir(PSPGAFDNState *state,
                          double *output,
                          int32_t frames) {
    if (!state || !output || frames <= 0) return;
    psp_ga_fdn_reset(state);

    /* Process first sample with unit impulse, then zero chunks */
    double impulse = 1.0;
    psp_ga_fdn_process(state, &impulse, output, 1, false);
    if (frames == 1) return;

    double zeros[256];
    memset(zeros, 0, sizeof(zeros));
    int32_t done = 1;
    while (done < frames) {
        int32_t chunk = frames - done;
        if (chunk > 256) chunk = 256;
        psp_ga_fdn_process(state, zeros, output + done, chunk, false);
        done += chunk;
    }
}

/* ========================================================================= *
 *  Lock-Free 4-Slot Z-Emitter x M-Receiver MIMO Room Engine
 *  (Shelf-Filtered Cubic-Lagrange Early Reflections + Decorrelated 16-Line FDN)
 * ========================================================================= */

enum { PSP_GA_MIMO_SLOTS = 4 };

typedef struct {
    int32_t delay;
    double w[4];
    double a0;
    double a1;
    double pole;
    double x_prev;
    double y_prev;
} MIMOShelfTap;

typedef struct {
    bool active;
    bool enable_fdn;
    bool use_hadamard;
    int32_t line_count;
    int32_t emitters;
    int32_t receivers;

    int32_t tap_count[PSP_GA_MIMO_MAX_RECEIVERS][PSP_GA_MIMO_MAX_EMITTERS];
    MIMOShelfTap *taps; /* [max_receivers * emitters * PSP_GA_MIMO_MAX_TAPS_PAIR] */

    int32_t lengths[PSP_GA_FDN_MAX_LINES];
    int32_t write_pos[PSP_GA_FDN_MAX_LINES];
    double a0[PSP_GA_FDN_MAX_LINES];
    double a1[PSP_GA_FDN_MAX_LINES];
    double pole[PSP_GA_FDN_MAX_LINES];
    double x_prev[PSP_GA_FDN_MAX_LINES];
    double y_prev[PSP_GA_FDN_MAX_LINES];
    int32_t inject_delay[PSP_GA_MIMO_MAX_EMITTERS][PSP_GA_FDN_MAX_LINES];
    double inject_gain[PSP_GA_MIMO_MAX_EMITTERS][PSP_GA_FDN_MAX_LINES];
    double output_gain[PSP_GA_MIMO_MAX_RECEIVERS][PSP_GA_FDN_MAX_LINES];

    double *emitter_hist; /* [emitters * capacity] */
    double *fdn_buf;      /* [PSP_GA_FDN_MAX_LINES * capacity] */
    int32_t cursor;
    int32_t valid;
} MIMOSlot;

struct PSPGAMIMORoom {
    double rate;
    int32_t emitters;
    int32_t max_receivers;
    int32_t capacity;
    int32_t fade_len;
    int32_t fade_rem;
    int32_t current;
    int32_t previous;
    bool started;

    MIMOSlot slots[PSP_GA_MIMO_SLOTS];
    _Atomic bool busy[PSP_GA_MIMO_SLOTS];
    _Atomic int pending;
};

static inline void mimo_clear_slot_runtime(MIMOSlot *s, int32_t capacity) {
    s->cursor = 0;
    s->valid = 0;
    memset(s->write_pos, 0, sizeof(s->write_pos));
    memset(s->x_prev, 0, sizeof(s->x_prev));
    memset(s->y_prev, 0, sizeof(s->y_prev));
    if (s->emitter_hist) {
        memset(s->emitter_hist, 0, (size_t)s->emitters * (size_t)capacity * sizeof(double));
    }
    if (s->fdn_buf) {
        memset(s->fdn_buf, 0, (size_t)PSP_GA_FDN_MAX_LINES * (size_t)capacity * sizeof(double));
    }
}

void psp_ga_mimo_destroy(PSPGAMIMORoom *room) {
    if (!room) return;
    for (int i = 0; i < PSP_GA_MIMO_SLOTS; ++i) {
        free(room->slots[i].taps);
        free(room->slots[i].emitter_hist);
        free(room->slots[i].fdn_buf);
    }
    free(room);
}

PSPGAMIMORoom *psp_ga_mimo_create(double sample_rate,
                                  int32_t emitter_count,
                                  int32_t max_receivers,
                                  double max_delay_seconds,
                                  int32_t crossfade_samples) {
    if (!isfinite(sample_rate) || sample_rate < 8000.0 || sample_rate > 768000.0 ||
        emitter_count < 1 || emitter_count > PSP_GA_MIMO_MAX_EMITTERS ||
        max_receivers < 1 || max_receivers > PSP_GA_MIMO_MAX_RECEIVERS) {
        return NULL;
    }
    PSPGAMIMORoom *room = (PSPGAMIMORoom *)calloc(1, sizeof(PSPGAMIMORoom));
    if (!room) return NULL;

    double delay_sec = (isfinite(max_delay_seconds) && max_delay_seconds > 0.05) ? max_delay_seconds : 0.35;
    if (delay_sec > 2.0) delay_sec = 2.0;

    room->rate = sample_rate;
    room->emitters = emitter_count;
    room->max_receivers = max_receivers;
    room->capacity = (int32_t)ceil(sample_rate * delay_sec) + 8;
    room->fade_len = (crossfade_samples > 0) ? crossfade_samples : (int32_t)ceil(sample_rate * 0.05);
    atomic_init(&room->pending, -1);

    const size_t tap_cap = (size_t)max_receivers * (size_t)emitter_count * (size_t)PSP_GA_MIMO_MAX_TAPS_PAIR;
    for (int i = 0; i < PSP_GA_MIMO_SLOTS; ++i) {
        atomic_init(&room->busy[i], i == 0);
        MIMOSlot *s = &room->slots[i];
        s->emitters = emitter_count;
        s->receivers = max_receivers;
        s->taps = (MIMOShelfTap *)calloc(tap_cap, sizeof(MIMOShelfTap));
        s->emitter_hist = (double *)calloc((size_t)emitter_count * (size_t)room->capacity, sizeof(double));
        s->fdn_buf = (double *)calloc((size_t)PSP_GA_FDN_MAX_LINES * (size_t)room->capacity, sizeof(double));
        if (!s->taps || !s->emitter_hist || !s->fdn_buf) {
            psp_ga_mimo_destroy(room);
            return NULL;
        }
    }
    return room;
}

int32_t psp_ga_mimo_max_delay_samples(const PSPGAMIMORoom *room) {
    if (!room || room->capacity <= 8) return 1;
    return room->capacity - 8;
}

void psp_ga_mimo_reset(PSPGAMIMORoom *room) {
    if (!room) return;
    mimo_clear_slot_runtime(&room->slots[room->current], room->capacity);
    if (room->fade_rem > 0) {
        atomic_store(&room->busy[room->previous], false);
        room->fade_rem = 0;
    }
    /* Clear shelf filter states in current slot */
    MIMOSlot *s = &room->slots[room->current];
    for (int32_t ch = 0; ch < s->receivers; ++ch) {
        for (int32_t z = 0; z < s->emitters; ++z) {
            int32_t nt = s->tap_count[ch][z];
            MIMOShelfTap *base = s->taps + ((size_t)ch * (size_t)s->emitters + (size_t)z) * PSP_GA_MIMO_MAX_TAPS_PAIR;
            for (int32_t t = 0; t < nt; ++t) {
                base[t].x_prev = 0.0;
                base[t].y_prev = 0.0;
            }
        }
    }
}

bool psp_ga_mimo_stage(PSPGAMIMORoom *room,
                       int32_t active_receivers,
                       const PSPGAMIMOFDNConfig *fdn,
                       const PSPGAMIMOTap *taps,
                       int32_t tap_count) {
    if (!room || !fdn || active_receivers < 1 || active_receivers > room->max_receivers) return false;
    int32_t n = fdn->line_count;
    if (n != 4 && n != 8 && n != 16) n = 16;

    int slot = 0;
    while (slot < PSP_GA_MIMO_SLOTS && atomic_exchange(&room->busy[slot], true)) ++slot;
    if (slot == PSP_GA_MIMO_SLOTS) return false;

    MIMOSlot *s = &room->slots[slot];
    mimo_clear_slot_runtime(s, room->capacity);
    memset(s->tap_count, 0, sizeof(s->tap_count));

    s->active = true;
    s->enable_fdn = fdn->enable_fdn;
    s->use_hadamard = fdn->use_hadamard;
    s->line_count = n;
    s->emitters = room->emitters;
    s->receivers = active_receivers;

    const int32_t max_delay = room->capacity - 4;
    for (int32_t i = 0; i < n; ++i) {
        int32_t len = fdn->lengths[i];
        if (len < 4) len = 4;
        if (len >= room->capacity) len = room->capacity - 1;
        s->lengths[i] = len;

        double p = fdn_clamp_pole(fdn->pole[i]);
        double gdc = fdn_clamp_loop_gain(fdn->g_dc[i]);
        double ghf = fdn_clamp_loop_gain(fdn->g_hf[i]);
        s->pole[i] = p;
        s->a0[i] = 0.5 * (gdc * (1.0 - p) + ghf * (1.0 + p));
        s->a1[i] = 0.5 * (gdc * (1.0 - p) - ghf * (1.0 + p));
    }

    for (int32_t z = 0; z < s->emitters; ++z) {
        for (int32_t i = 0; i < n; ++i) {
            int32_t d = fdn->inject_delay[z][i];
            if (d < 0) d = 0;
            if (d > max_delay) d = max_delay;
            s->inject_delay[z][i] = d;
            s->inject_gain[z][i] = fdn_sanitize_finite(fdn->inject_gain[z][i]);
        }
    }

    for (int32_t ch = 0; ch < active_receivers; ++ch) {
        for (int32_t i = 0; i < n; ++i) {
            s->output_gain[ch][i] = fdn_sanitize_finite(fdn->output_gain[ch][i]);
        }
    }

    if (taps && tap_count > 0) {
        for (int32_t t = 0; t < tap_count; ++t) {
            const int32_t z = taps[t].emitter;
            const int32_t ch = taps[t].receiver;
            if (z < 0 || z >= s->emitters || ch < 0 || ch >= active_receivers) continue;
            int32_t idx = s->tap_count[ch][z];
            if (idx >= PSP_GA_MIMO_MAX_TAPS_PAIR) continue;

            int32_t d = taps[t].delay;
            if (d < 1) d = 1;
            if (d > max_delay) d = max_delay;

            double p = fdn_clamp_pole(taps[t].pole);
            double gdc = fdn_sanitize_finite(taps[t].g_dc);
            double ghf = fdn_sanitize_finite(taps[t].g_hf);

            MIMOShelfTap *dst = s->taps + ((size_t)ch * (size_t)s->emitters + (size_t)z) * PSP_GA_MIMO_MAX_TAPS_PAIR + idx;
            dst->delay = d;
            dst->w[0] = fdn_sanitize_finite(taps[t].w[0]);
            dst->w[1] = fdn_sanitize_finite(taps[t].w[1]);
            dst->w[2] = fdn_sanitize_finite(taps[t].w[2]);
            dst->w[3] = fdn_sanitize_finite(taps[t].w[3]);
            dst->pole = p;
            dst->a0 = 0.5 * (gdc * (1.0 - p) + ghf * (1.0 + p));
            dst->a1 = 0.5 * (gdc * (1.0 - p) - ghf * (1.0 + p));
            dst->x_prev = 0.0;
            dst->y_prev = 0.0;
            s->tap_count[ch][z] = idx + 1;
        }
    }

    int old = atomic_exchange(&room->pending, slot);
    if (old >= 0) atomic_store(&room->busy[old], false);
    return true;
}

static void mimo_step_slot(MIMOSlot *s, int32_t cap, const double *in_frame,
                           double *pressure, int32_t stride, int32_t channels,
                           int32_t frame, double env_gain) {
    if (!s->active) return;
    const int32_t Z = s->emitters;
    const int32_t M = (channels < s->receivers) ? channels : s->receivers;
    const int32_t cur = s->cursor;

    /* 1. Write current emitter volume accelerations [m^3/s^2] into per-emitter ring buffers */
    for (int32_t z = 0; z < Z; ++z) {
        s->emitter_hist[(size_t)z * (size_t)cap + cur] = in_frame[z];
    }

    /* 2. Step FDN delay lines (if enabled) */
    double fdn_out[PSP_GA_FDN_MAX_LINES] = {0};
    const int32_t L = s->line_count;
    if (s->enable_fdn) {
        double damped[PSP_GA_FDN_MAX_LINES];
        for (int32_t i = 0; i < L; ++i) {
            int32_t pos = s->write_pos[i];
            double x_del = s->fdn_buf[(size_t)i * (size_t)cap + pos];
            double y_f = s->a0[i] * x_del + s->a1[i] * s->x_prev[i] + s->pole[i] * s->y_prev[i];
            s->x_prev[i] = x_del;
            s->y_prev[i] = y_f;
            damped[i] = y_f;
            fdn_out[i] = y_f;
        }
        if (s->use_hadamard) {
            mix_hadamard(damped, L);
        } else {
            mix_householder(damped, L);
        }
        /* Directional per-emitter FDN injection with physical predelay */
        for (int32_t z = 0; z < Z; ++z) {
            const double *zh = s->emitter_hist + (size_t)z * (size_t)cap;
            for (int32_t i = 0; i < L; ++i) {
                double g = s->inject_gain[z][i];
                if (g == 0.0) continue;
                int32_t d = s->inject_delay[z][i];
                if (d <= s->valid) {
                    int32_t j = cur - d;
                    if (j < 0) j += cap;
                    damped[i] += g * zh[j];
                }
            }
        }
        for (int32_t i = 0; i < L; ++i) {
            int32_t pos = s->write_pos[i];
            s->fdn_buf[(size_t)i * (size_t)cap + pos] = damped[i];
            pos += 1;
            if (pos >= s->lengths[i]) pos = 0;
            s->write_pos[i] = pos;
        }
    }

    /* 3. Sum shelf-filtered cubic-Lagrange early reflections + decorrelated FDN tap-outs per receiver */
    for (int32_t ch = 0; ch < M; ++ch) {
        double wet = 0.0;
        if (s->enable_fdn) {
            for (int32_t i = 0; i < L; ++i) {
                wet += s->output_gain[ch][i] * fdn_out[i];
            }
        }
        for (int32_t z = 0; z < Z; ++z) {
            const int32_t nt = s->tap_count[ch][z];
            if (nt == 0) continue;
            const double *zh = s->emitter_hist + (size_t)z * (size_t)cap;
            MIMOShelfTap *taps = s->taps + ((size_t)ch * (size_t)Z + (size_t)z) * PSP_GA_MIMO_MAX_TAPS_PAIR;
            for (int32_t t = 0; t < nt; ++t) {
                MIMOShelfTap *tp = &taps[t];
                const int32_t d0 = tp->delay - 1;
                double raw = 0.0;
                if (d0 <= s->valid) {
                    int32_t j = cur - d0;
                    if (j < 0) j += cap;
                    if (tp->delay + 2 <= s->valid) {
                        int32_t j1 = j ? j - 1 : cap - 1;
                        int32_t j2 = j1 ? j1 - 1 : cap - 1;
                        int32_t j3 = j2 ? j2 - 1 : cap - 1;
                        raw = tp->w[0] * zh[j] + tp->w[1] * zh[j1] + tp->w[2] * zh[j2] + tp->w[3] * zh[j3];
                    } else {
                        for (int k = 0; k < 4 && d0 + k <= s->valid; ++k) {
                            raw += tp->w[k] * zh[j];
                            j = j ? j - 1 : cap - 1;
                        }
                    }
                }
                /* Lightweight 1-pole shelf preserving low/high octave-band attenuation ratio */
                double y_t = tp->a0 * raw + tp->a1 * tp->x_prev + tp->pole * tp->y_prev;
                tp->x_prev = raw;
                tp->y_prev = y_t;
                wet += y_t;
            }
        }
        pressure[(size_t)ch * (size_t)stride + frame] += env_gain * wet;
    }

    s->cursor = (cur + 1 < cap) ? (cur + 1) : 0;
    if (s->valid < cap) s->valid++;
}

void psp_ga_mimo_render(PSPGAMIMORoom *room,
                        const double *accel_in,
                        double *pressure_out,
                        int32_t stride,
                        int32_t channels,
                        int32_t frames,
                        bool accumulate) {
    if (!room || !accel_in || !pressure_out || frames < 1 || channels < 1 || stride < frames) return;
    if (!accumulate) {
        const int32_t c_clear = (channels < room->max_receivers) ? channels : room->max_receivers;
        for (int32_t ch = 0; ch < c_clear; ++ch) {
            memset(pressure_out + (size_t)ch * (size_t)stride, 0, (size_t)frames * sizeof(double));
        }
    }

    bool was_started = room->started;
    room->started = true;

    /* Lock-free pickup of staged scene when no crossfade is in progress */
    if (room->fade_rem == 0) {
        int next = atomic_exchange(&room->pending, -1);
        if (next >= 0) {
            room->previous = room->current;
            room->current = next;
            if (was_started && room->slots[room->previous].active) {
                /* Warm up the new slot's emitter ring history from the active slot so early taps don't dip during crossfade */
                MIMOSlot *old_s = &room->slots[room->previous];
                MIMOSlot *new_s = &room->slots[room->current];
                memcpy(new_s->emitter_hist, old_s->emitter_hist,
                       (size_t)room->emitters * (size_t)room->capacity * sizeof(double));
                new_s->cursor = old_s->cursor;
                new_s->valid  = old_s->valid;
                room->fade_rem = room->fade_len;
            } else {
                atomic_store(&room->busy[room->previous], false);
                room->fade_rem = 0;
            }
        }
    }

    for (int32_t f = 0; f < frames; ++f) {
        const double *in_frame = accel_in + (size_t)f * (size_t)room->emitters;
        if (room->fade_rem > 0) {
            /* Raised-cosine clickless crossfade (C1 smooth derivative at endpoints) */
            double u = 1.0 - (double)room->fade_rem / (double)room->fade_len;
            double alpha = 0.5 * (1.0 - cos(M_PI * u));
            mimo_step_slot(&room->slots[room->current], room->capacity, in_frame,
                           pressure_out, stride, channels, f, alpha);
            mimo_step_slot(&room->slots[room->previous], room->capacity, in_frame,
                           pressure_out, stride, channels, f, 1.0 - alpha);
            if (--room->fade_rem == 0) {
                atomic_store(&room->busy[room->previous], false);
            }
        } else {
            mimo_step_slot(&room->slots[room->current], room->capacity, in_frame,
                           pressure_out, stride, channels, f, 1.0);
        }
    }
}

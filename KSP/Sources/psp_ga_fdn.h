#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PSP_GA_FDN_MAX_LINES 16

typedef struct {
    int32_t delay;      /* Base integer delay (samples); 4-pt cubic Lagrange reads [delay-1 .. delay+2] */
    double w[4];        /* Precomputed cubic Lagrange weights multiplied by path gain */
} PSPGAEarlyTap;

typedef struct {
    int32_t line_count;                         /* 4, 8, or 16 */
    int32_t lengths[PSP_GA_FDN_MAX_LINES];      /* Delay lengths in samples (>= 4) */
    double g_dc[PSP_GA_FDN_MAX_LINES];          /* Low-frequency loop gain per line */
    double g_hf[PSP_GA_FDN_MAX_LINES];          /* High-frequency loop gain per line */
    double pole[PSP_GA_FDN_MAX_LINES];          /* 1-pole damping filter pole p in [0, 1) */
    double input_gain[PSP_GA_FDN_MAX_LINES];    /* Injection weights per line */
    double output_gain[PSP_GA_FDN_MAX_LINES];   /* Tap-out weights per line */
    int32_t predelay_samples;                   /* Predelay before FDN injection (mixing-time alignment) */
    int32_t fade_in_samples;                    /* Smooth fade-in window on FDN output for ISM crossover */
    bool use_hadamard;                          /* true: Walsh-Hadamard (4/8/16), false: Householder */
} PSPGAFDNConfig;

typedef struct PSPGAFDNState PSPGAFDNState;

PSPGAFDNState *psp_ga_fdn_create(const PSPGAFDNConfig *config,
                                 const PSPGAEarlyTap *early_taps,
                                 int32_t early_tap_count);
void psp_ga_fdn_destroy(PSPGAFDNState *state);
void psp_ga_fdn_reset(PSPGAFDNState *state);

/* Process `frames` mono samples: output[n] = (accumulate ? output[n] : 0) + early(input) + fdn(input). */
void psp_ga_fdn_process(PSPGAFDNState *state,
                        const double *input,
                        double *output,
                        int32_t frames,
                        bool accumulate);

/* Render an impulse response of length `frames` starting from a clean reset state. */
void psp_ga_fdn_render_ir(PSPGAFDNState *state,
                          double *output,
                          int32_t frames);

/* Apply the unitary feedback mixing operator (`n` in {4, 8, 16}; Hadamard when `use_hadamard`, else Householder). */
void psp_ga_fdn_mix_vector(double *v, int32_t n, bool use_hadamard);

/* ========================================================================= *
 *  Lock-Free Double/Quad-Buffered Z-Emitter x M-Receiver MIMO Room Engine
 *  (Shelf-Filtered Cubic-Lagrange Early Reflections + Decorrelated 16-Line FDN)
 * ========================================================================= */

#define PSP_GA_MIMO_MAX_EMITTERS  32
#define PSP_GA_MIMO_MAX_RECEIVERS 16
#define PSP_GA_MIMO_MAX_TAPS_PAIR 64

typedef struct {
    int32_t emitter;    /* Emitter index z in [0, Z-1] */
    int32_t receiver;   /* Receiver index m in [0, M-1] */
    int32_t delay;      /* Base integer delay in samples (>= 1); cubic reads [delay-1 .. delay+2] */
    double w[4];        /* Unit-gain 4-point cubic Lagrange weights */
    double g_dc;        /* Low-frequency path gain (DC) [Pa / (m^3/s^2)] */
    double g_hf;        /* High-frequency path gain (Nyquist) [Pa / (m^3/s^2)] */
    double pole;        /* 1-pole shelf crossover pole p in [0, 0.999) */
} PSPGAMIMOTap;

typedef struct {
    int32_t line_count;                                                     /* 4, 8, or 16 */
    int32_t lengths[PSP_GA_FDN_MAX_LINES];                                  /* Coprime delay lengths [samples] */
    double g_dc[PSP_GA_FDN_MAX_LINES];                                      /* Loop DC gain */
    double g_hf[PSP_GA_FDN_MAX_LINES];                                      /* Loop HF gain */
    double pole[PSP_GA_FDN_MAX_LINES];                                      /* Loop shelf pole */
    bool use_hadamard;                                                      /* true: Walsh-Hadamard, false: Householder */
    bool enable_fdn;                                                        /* false: early reflections only */
    int32_t inject_delay[PSP_GA_MIMO_MAX_EMITTERS][PSP_GA_FDN_MAX_LINES];   /* Per-(emitter, line) predelay [samples] */
    double inject_gain[PSP_GA_MIMO_MAX_EMITTERS][PSP_GA_FDN_MAX_LINES];     /* Per-(emitter, line) injection weight */
    double output_gain[PSP_GA_MIMO_MAX_RECEIVERS][PSP_GA_FDN_MAX_LINES];    /* Decorrelated per-(receiver, line) tap-out */
} PSPGAMIMOFDNConfig;

typedef struct PSPGAMIMORoom PSPGAMIMORoom;

/// Allocate a lock-free 4-slot MIMO room engine for fixed `emitter_count` (<= 32) and `max_receivers` (<= 16).
PSPGAMIMORoom *psp_ga_mimo_create(double sample_rate,
                                  int32_t emitter_count,
                                  int32_t max_receivers,
                                  double max_delay_seconds,
                                  int32_t crossfade_samples);

void psp_ga_mimo_destroy(PSPGAMIMORoom *room);
void psp_ga_mimo_reset(PSPGAMIMORoom *room);

/// Maximum safe delay length in samples (`capacity - 8`, `>= 1`) supported by `room`.
int32_t psp_ga_mimo_max_delay_samples(const PSPGAMIMORoom *room);

/// Non-RT thread: stage a new scene (early shelf-filtered taps + MIMO FDN config) into a free slot
/// and atomically publish it for clickless audio-thread crossfade on the next render call.
bool psp_ga_mimo_stage(PSPGAMIMORoom *room,
                       int32_t active_receivers,
                       const PSPGAMIMOFDNConfig *fdn_config,
                       const PSPGAMIMOTap *taps,
                       int32_t tap_count);

/// RT-safe (zero allocations, zero locks): render `frames` samples from interleaved volume acceleration
/// `accel_in` (`[frames * emitter_count]`, `[m^3/s^2]`) into planar `pressure_out` (`[channels * stride]`, `[Pa]`).
/// When `accumulate == true`, adds into `pressure_out`; otherwise overwrites `pressure_out[ch * stride + 0..<frames]`.
void psp_ga_mimo_render(PSPGAMIMORoom *room,
                        const double *accel_in,
                        double *pressure_out,
                        int32_t stride,
                        int32_t channels,
                        int32_t frames,
                        bool accumulate);

#ifdef __cplusplus
}
#endif

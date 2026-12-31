//
//  ksp_mimo_convolver.h
//  MUTE — Generic RT-Safe Zero-Latency Uniformly Partitioned MIMO Convolver
//         (64-Tap Direct Head + 128-pt Real FFT Overlap-Save FDL Tail, Shared Input FFTs,
//          Active Partition Mask, Lock-Free Staging & C1 Raised-Cosine Crossfade)
//
#ifndef MUTE_KSP_MIMO_CONVOLVER_H
#define MUTE_KSP_MIMO_CONVOLVER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#pragma clang assume_nonnull begin

#ifdef __cplusplus
extern "C" {
#endif

#define KSP_MIMO_MAX_INPUTS  64
#define KSP_MIMO_MAX_OUTPUTS 32
#define KSP_MIMO_PART_LEN    64
#define KSP_MIMO_MIN_FIR_LEN 64
#define KSP_MIMO_MAX_FIR_LEN 65536

/// Opaque RT-safe zero-latency partitioned MIMO convolution engine (`U` inputs -> `Y` outputs).
typedef struct KSPMIMOConvolver KSPMIMOConvolver;

/// Create a zero-latency MIMO convolver supporting `1 <= num_inputs <= 64`, `1 <= num_outputs <= 32`,
/// and power-of-two `max_fir_len` in `[64, 65536]`.
/// `crossfade_samples` (>= 0) controls the C1 raised-cosine crossfade duration when new IRs are staged.
KSPMIMOConvolver * _Nullable ksp_mimo_convolver_create(int32_t num_inputs,
                                                       int32_t num_outputs,
                                                       int32_t max_fir_len,
                                                       int32_t crossfade_samples);

/// Non-RT thread: stage row-major `[num_inputs * num_outputs * fir_len]` impulse responses
/// (`h_irs[(u * num_outputs + y) * fir_len + n]`) into an inactive IR slot and publish lock-freely.
/// `fir_len` must be a power of two in `[64, max_fir_len]`.
bool ksp_mimo_convolver_stage(KSPMIMOConvolver *conv,
                              const double *h_irs,
                              int32_t fir_len);

/// 100% RT-safe (zero allocations, zero locks, sample-boundary invariant across arbitrary `frames`):
/// Convolve interleaved inputs `input_interleaved [frames * in_Count]` into planar outputs
/// `output_planar [out_channels * out_stride]`.
/// On lock-free slot swap, preserves full FDL input history and applies a C1 raised-cosine crossfade
/// over `crossfade_samples`.
void ksp_mimo_convolver_process(KSPMIMOConvolver *conv,
                                const double *input_interleaved,
                                int32_t in_Count,
                                double *output_planar,
                                int32_t out_channels,
                                int32_t out_stride,
                                int32_t frames,
                                bool accumulate);

/// Clear internal head/FDL signal delay lines and crossfade state (call when audio transport is stopped).
void ksp_mimo_convolver_reset(KSPMIMOConvolver *conv);

/// Release all resources owned by `conv`.
void ksp_mimo_convolver_destroy(KSPMIMOConvolver * _Nullable conv);

int32_t ksp_mimo_convolver_num_inputs(const KSPMIMOConvolver *conv);
int32_t ksp_mimo_convolver_num_outputs(const KSPMIMOConvolver *conv);
int32_t ksp_mimo_convolver_max_fir_len(const KSPMIMOConvolver *conv);
int32_t ksp_mimo_convolver_active_fir_len(const KSPMIMOConvolver *conv);
int32_t ksp_mimo_convolver_active_tail_partitions(const KSPMIMOConvolver *conv);

/// RT-safe planar-to-interleaved chunk gather (`[num_inputs * input_stride]` at `offset` -> `[chunk * num_inputs]`).
void ksp_mimo_interleave_planar(const double *input_planar,
                                intptr_t input_stride,
                                intptr_t offset,
                                double *dst_interleaved,
                                int32_t num_inputs,
                                int32_t chunk);

/// POD modulation state for `DualPathMIMOConvolver` RT 1-pole pre-filter & linear slewing.
typedef struct {
    double current_gain;
    double last_target_gain;
    double gain_step;
    intptr_t gain_slew_remaining;

    double current_pole;
    double last_target_pole;
    double pole_step;
    intptr_t pole_slew_remaining;

    double current_hf_gain;
    double last_target_hf_gain;
    double hf_gain_step;
    intptr_t hf_slew_remaining;

    uint64_t seen_snap_gen;
} KSPDPMIMOModState;

/// RT-safe 1-pole lowpass/high-shelf pre-filtering and per-sample linear gain/pole/HF slewing on an interleaved chunk.
void ksp_mimo_dual_modulate_chunk(KSPDPMIMOModState *state,
                                  const double *src_interleaved,
                                  double *aux_interleaved,
                                  double *filter_states,
                                  double *g_vec,
                                  double *p_vec,
                                  double *hf_vec,
                                  int32_t num_inputs,
                                  int32_t chunk);

#ifdef __cplusplus
}
#endif

#pragma clang assume_nonnull end

#endif /* MUTE_KSP_MIMO_CONVOLVER_H */

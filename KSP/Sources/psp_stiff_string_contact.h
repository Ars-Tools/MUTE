// Shared implementation for C renderers that specialize the contact loop.
// The two external entry points in psp_stiff_string.h remain available.
#ifndef MUTE_PSP_STIFF_STRING_CONTACT_H
#define MUTE_PSP_STIFF_STRING_CONTACT_H

#include "psp_stiff_string.h"
#include <math.h>
#include <simd/simd.h>

#pragma clang assume_nonnull begin

/// Advance four substeps and return the final pin force if endpoint is
/// true, or the mean over the four substeps otherwise. Units match the
/// public psp_stiff_string_step_hammer_sub4 functions.
static inline __attribute__((always_inline))
double psp_stiff_string_contact_inline(
                    PSPModalString *strings,
                    int32_t num_strings,
                    const double * _Nullable string_hit_scales,
                    double *io_hammer_pos_m,
                    double *io_hammer_vel_m_s,
                    bool *io_hammer_active,
                    double hammer_mass_kg,
                    double K_per_string,
                    double hammer_p,
                    double hysteresis_s_m,
                    double dt, bool endpoint) {
    if (!strings || num_strings <= 0) return 0.0;
    int32_t const S = (num_strings > PSP_MAX_COUPLED_STRINGS) ? PSP_MAX_COUPLED_STRINGS : num_strings;
    double const dt_sub = 0.25 * dt;
    double const inv_mass = 1.0 / fmax(1.0e-5, hammer_mass_kg);
    double f_pin_acc = 0.0;

    // Each wire sees the same hammer at the start of a substep. Project
    // once before contact, then project the next state as we rotate it.
    double y[PSP_MAX_COUPLED_STRINGS], vy[PSP_MAX_COUPLED_STRINGS];
    for (int32_t s = 0; s < S; ++s) {
        const PSPModalString *ms = &strings[s];
        simd_double2 disp = 0, speed = 0;
        const simd_double2 *u = (const simd_double2 *)ms->u;
        const simd_double2 *v = (const simd_double2 *)ms->v;
        const simd_double2 *hw = (const simd_double2 *)ms->hammer_weight;
        const simd_double2 *ik = (const simd_double2 *)ms->inv_sqrt_K;
        for (int m = 0; m < (ms->num_modes + 1) / 2; ++m) {
            disp += hw[m] * (u[m] * ik[m]);
            speed += hw[m] * v[m];
        }
        y[s] = simd_reduce_add(disp);
        vy[s] = simd_reduce_add(speed) * ms->inv_sqrt_M;
    }
    for (int sub = 0; sub < 4; ++sub) {
        double total = 0;
        for (int32_t s = 0; s < S; ++s) {
            PSPModalString *ms = &strings[s];
            const double scale = string_hit_scales ? string_hit_scales[s] : 1;
            double force = 0;
            double delta = *io_hammer_pos_m - y[s];
            if (*io_hammer_active && scale > 0 && delta > 0) {
                double hyst = 1 + hysteresis_s_m * (*io_hammer_vel_m_s - vy[s]);
                hyst = hyst < 0.0 ? 0.0 : (hyst > 2.8 ? 2.8 : hyst);
                double power = endpoint && hammer_p == 2.5 ? delta * delta * sqrt(delta) : pow(delta, hammer_p);
                force = scale * K_per_string * power * hyst;
                if (force > 1200.0) force = 1200.0;
                total += force;
            }
            const double impulse = force * ms->inv_sqrt_M * dt_sub;
            simd_double2 *u = (simd_double2 *)ms->u, *v = (simd_double2 *)ms->v;
            const simd_double2 *rc = (const simd_double2 *)ms->rot_cos_sub;
            const simd_double2 *rs = (const simd_double2 *)ms->rot_sin_sub;
            const simd_double2 *hw = (const simd_double2 *)ms->hammer_weight;
            const simd_double2 *ik = (const simd_double2 *)ms->inv_sqrt_K;
            const simd_double2 *bf = (const simd_double2 *)ms->bridge_force_coeff;
            simd_double2 disp = 0, speed = 0, pin = 0;
            #pragma clang loop unroll_count(4)
            for (int m = 0; m < (ms->num_modes + 1) / 2; ++m) {
                simd_double2 x = u[m], w = v[m] + impulse * hw[m];
                simd_double2 un = rc[m] * x + rs[m] * w;
                simd_double2 vn = rc[m] * w - rs[m] * x;
                u[m] = un;
                v[m] = vn;
                if (sub != 3) {
                    disp += hw[m] * (un * ik[m]);
                    speed += hw[m] * vn;
                }
                if (!endpoint || sub == 3) pin += bf[m] * un;
            }
            y[s] = simd_reduce_add(disp);
            vy[s] = simd_reduce_add(speed) * ms->inv_sqrt_M;
            f_pin_acc += simd_reduce_add(pin);
        }
        if (*io_hammer_active) {
            *io_hammer_vel_m_s -= total * inv_mass * dt_sub;
            *io_hammer_pos_m += *io_hammer_vel_m_s * dt_sub;
            if (*io_hammer_pos_m < -0.0025 && *io_hammer_vel_m_s <= 0) {
                *io_hammer_active = false;
                *io_hammer_vel_m_s = 0;
            }
        }
    }
    return endpoint ? f_pin_acc : 0.25 * f_pin_acc;
}

#pragma clang assume_nonnull end
#endif

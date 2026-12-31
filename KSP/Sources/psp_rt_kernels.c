//
//  psp_rt_kernels.c
//  MUTE.Acoustica — Real-Time C11 Kernels for StiffString, NonlinearMembraneShellBank,
//                   VibroAcousticBody, Ambisonic Decode/Rotation, HybridRoom3D LR4,
//                   CoupledSubEnclosure & EmitterCluster
//

#include "module.h"
#include "psp_rt_kernels.h"
#include <math.h>
#include <string.h>

// MARK: - 1. StiffStringVoice Block Kernel

void psp_stiff_string_step_voice_block(
    PSPModalString * __nonnull strings,
    int32_t                    unison_count,
    double         * __nonnull hammer_pos_m,
    double         * __nonnull hammer_vel_mps,
    bool           * __nonnull is_hammer_active,
    double                     hammer_mass_kg,
    double                     hammer_k_total,
    double                     hammer_p,
    double                     hammer_hysteresis,
    double                     unison_coupling,
    double                     dt,
    double         * __nonnull out_bridge_forces,
    intptr_t                   frames
) {
    if (frames <= 0) return;
    double const k_per_string = hammer_k_total / (double)(unison_count > 1 ? unison_count : 1);
    for (intptr_t i = 0; i < frames; ++i) {
        if (*is_hammer_active) {
            out_bridge_forces[i] = psp_stiff_string_step_hammer_sub4(
                strings,
                unison_count,
                NULL,
                hammer_pos_m,
                hammer_vel_mps,
                is_hammer_active,
                hammer_mass_kg,
                k_per_string,
                hammer_p,
                hammer_hysteresis,
                dt
            );
        } else {
            out_bridge_forces[i] = psp_stiff_string_step_free_coupled(
                strings,
                unison_count,
                PSP_MAX_MODES_PER_STRING,
                unison_coupling,
                dt,
                NULL
            );
        }
    }
}

// MARK: - 2. NonlinearMembraneShellBank

double psp_nonlinear_shell_energy(
    double const * __nonnull slab,
    intptr_t                 mode_count
) {
    double const * const q   = slab;
    double const * const v   = slab + mode_count;
    double const * const wSq = slab + 3 * mode_count;
    double sum = 0.0;
    for (intptr_t m = 0; m < mode_count; ++m) {
        sum = fma(0.5, v[m] * v[m] + wSq[m] * q[m] * q[m], sum);
    }
    double const z = slab[11 * mode_count];
    return fma(0.5, z * z, sum);
}

static inline void psp_shell_project_ports(
    double       * __nonnull f_mod,
    double const * __nonnull phi_base,
    double const * __nullable port_forces,
    intptr_t                 mode_count,
    intptr_t                 port_count
) {
    memset(f_mod, 0, (size_t)mode_count * sizeof(double));
    if (!port_forces || port_count <= 0) return;
    for (intptr_t p = 0; p < port_count; ++p) {
        double const fp = port_forces[p];
        if (fp == 0.0) continue;
        double const * const row = phi_base + p * mode_count;
        for (intptr_t m = 0; m < mode_count; ++m) {
            f_mod[m] = fma(row[m], fp, f_mod[m]);
        }
    }
}

void psp_nonlinear_shell_step_sample(
    double       * __nonnull slab,
    intptr_t                 M,
    intptr_t                 P,
    intptr_t                 Z,
    intptr_t                 phi_offset,
    intptr_t                 zone_offset,
    double                   dt,
    double                   sample_rate,
    double                   s_alpha,
    double const * __nullable port_forces,
    double       * __nullable port_velocities,
    double       * __nullable zone_volume_accels
) {
    double const half_dt = 0.5 * dt;
    double const two_inv_dt = 2.0 * sample_rate;
    double const inv_dt = sample_rate;

    double       * const q     = slab;
    double       * const v     = slab + M;
    double const * const wSq   = slab + 3 * M;
    double const * const invD  = slab + 5 * M;
    double const * const gam   = slab + 6 * M;
    double const * const bCurv = slab + 7 * M;
    double       * const gVec  = slab + 8 * M;
    double       * const fMod  = slab + 9 * M;
    double       * const aMod  = slab + 10 * M;
    double const z0 = slab[11 * M];

    psp_shell_project_ports(fMod, slab + phi_offset, port_forces, M, P);

    double gDotW = 0.0;
    double gDotU = 0.0;
    for (intptr_t m = 0; m < M; ++m) {
        double const qm = q[m], vm = v[m], fm = fMod[m], id = invD[m];
        double const gm = s_alpha * fma(gam[m], qm + half_dt * (vm + half_dt * fm), bCurv[m]);
        gVec[m] = gm;
        double const wm = fma(two_inv_dt, vm, fma(-wSq[m], qm, fma(-gm, z0, fm))) * id;
        fMod[m] = wm;
        gDotW = fma(gm, wm, gDotW);
        gDotU = fma(gm, gm * id, gDotU);
    }

    double const eta = (half_dt * gDotW) / (1.0 + half_dt * gDotU);
    double gDotVBar = 0.0;
    for (intptr_t m = 0; m < M; ++m) {
        double const gm = gVec[m];
        double const vBar = fma(-eta, gm * invD[m], fMod[m]);
        double const vPrev = v[m];
        double const vNext = 2.0 * vBar - vPrev;
        q[m] = fma(dt, vBar, q[m]);
        v[m] = vNext;
        fMod[m] = vBar;
        aMod[m] = (vNext - vPrev) * inv_dt;
        gDotVBar = fma(gm, vBar, gDotVBar);
    }
    slab[11 * M] = fma(dt, gDotVBar, z0);

    if (port_velocities && P > 0) {
        double const * const phi_base = slab + phi_offset;
        for (intptr_t p = 0; p < P; ++p) {
            double const * const row = phi_base + p * M;
            double acc = 0.0;
            for (intptr_t m = 0; m < M; ++m) acc = fma(row[m], fMod[m], acc);
            port_velocities[p] = acc;
        }
    }
    if (zone_volume_accels && Z > 0) {
        double const * const z_base = slab + zone_offset;
        for (intptr_t z = 0; z < Z; ++z) {
            double const * const row = z_base + z * M;
            double acc = 0.0;
            for (intptr_t m = 0; m < M; ++m) acc = fma(row[m], aMod[m], acc);
            zone_volume_accels[z] = acc;
        }
    }
}

void psp_nonlinear_shell_step_block(
    double       * __nonnull slab,
    intptr_t                 M,
    intptr_t                 P,
    intptr_t                 Z,
    intptr_t                 phi_offset,
    intptr_t                 zone_offset,
    double                   dt,
    double                   sample_rate,
    double                   s_alpha,
    double const * __nullable port_forces,
    double       * __nullable port_velocities,
    double       * __nullable zone_volume_accels,
    intptr_t                 frames
) {
    for (intptr_t n = 0; n < frames; ++n) {
        psp_nonlinear_shell_step_sample(
            slab, M, P, Z, phi_offset, zone_offset, dt, sample_rate, s_alpha,
            (port_forces && P > 0) ? (port_forces + n * P) : NULL,
            (port_velocities && P > 0) ? (port_velocities + n * P) : NULL,
            (zone_volume_accels && Z > 0) ? (zone_volume_accels + n * Z) : NULL
        );
    }
}

void psp_nonlinear_shell_prepare_contact_mobility(
    double       * __nonnull slab,
    intptr_t                 M,
    intptr_t                 P,
    intptr_t                 phi_offset,
    intptr_t                 port_scratch_offset,
    intptr_t                 port_index,
    double                   dt,
    double                   sample_rate,
    double                   s_alpha,
    double const * __nullable external_forces,
    double       * __nonnull out_free_velocity,
    double       * __nonnull out_mobility_g
) {
    double const half_dt = 0.5 * dt;
    double const two_inv_dt = 2.0 * sample_rate;
    double const * const q     = slab;
    double const * const v     = slab + M;
    double const * const wSq   = slab + 3 * M;
    double const * const invD  = slab + 5 * M;
    double const * const gam   = slab + 6 * M;
    double const * const bCurv = slab + 7 * M;
    double       * const gVec  = slab + 8 * M;
    double       * const fMod  = slab + 9 * M;
    double const z0 = slab[11 * M];
    double * const fPortBuf = slab + port_scratch_offset;

    if (external_forces && P > 0) {
        memcpy(fPortBuf, external_forces, (size_t)P * sizeof(double));
    } else if (P > 0) {
        memset(fPortBuf, 0, (size_t)P * sizeof(double));
    }
    psp_shell_project_ports(fMod, slab + phi_offset, fPortBuf, M, P);

    double const * const phiP = slab + phi_offset + port_index * M;
    double gDotW = 0.0, gDotU = 0.0, gDotPhiD = 0.0, phiDPhi = 0.0;
    for (intptr_t m = 0; m < M; ++m) {
        double const qm = q[m], vm = v[m], fm = fMod[m], id = invD[m], ph = phiP[m];
        double const gm = s_alpha * fma(gam[m], qm + half_dt * vm, bCurv[m]);
        gVec[m] = gm;
        double const wm = fma(two_inv_dt, vm, fma(-wSq[m], qm, fma(-gm, z0, fm))) * id;
        fMod[m] = wm;
        gDotW    = fma(gm, wm, gDotW);
        gDotU    = fma(gm, gm * id, gDotU);
        gDotPhiD = fma(gm, ph * id, gDotPhiD);
        phiDPhi  = fma(ph, ph * id, phiDPhi);
    }
    double const invDen = 1.0 / (1.0 + half_dt * gDotU);
    double const eta0 = half_dt * gDotW * invDen;
    double vFree = 0.0;
    for (intptr_t m = 0; m < M; ++m) {
        vFree = fma(phiP[m], fma(-eta0, gVec[m] * invD[m], fMod[m]), vFree);
    }
    *out_free_velocity = vFree;
    *out_mobility_g = fmax(0.0, phiDPhi - half_dt * (gDotPhiD * gDotPhiD) * invDen);
}

// MARK: - 3. VibroAcousticBody

static inline void psp_solve_spd_cholesky(
    intptr_t                 n,
    double       * __nonnull a,
    double const * __nonnull b,
    double       * __nonnull x
) {
    if (n == 1) {
        x[0] = b[0] / a[0];
        return;
    }
    for (intptr_t i = 0; i < n; ++i) {
        for (intptr_t j = 0; j <= i; ++j) {
            double sum = a[i * n + j];
            for (intptr_t k = 0; k < j; ++k) {
                sum = fma(-a[i * n + k], a[j * n + k], sum);
            }
            a[i * n + j] = (i == j) ? sqrt(fmax(1.0e-18, sum)) : (sum / a[j * n + j]);
        }
    }
    for (intptr_t i = 0; i < n; ++i) {
        double sum = b[i];
        for (intptr_t k = 0; k < i; ++k) {
            sum = fma(-a[i * n + k], x[k], sum);
        }
        x[i] = sum / a[i * n + i];
    }
    for (intptr_t i = n - 1; i >= 0; --i) {
        double sum = x[i];
        for (intptr_t k = i + 1; k < n; ++k) {
            sum = fma(-a[k * n + i], x[k], sum);
        }
        x[i] = sum / a[i * n + i];
    }
}

double psp_vibroacoustic_body_energy(
    double const * __nonnull slab,
    PSPVibroAcousticLayout const * __nonnull L
) {
    double e = 0.0;
    for (intptr_t s = 0; s < L->structural_mode_count; ++s) {
        double const q = slab[L->s_q_off + s];
        double const v = slab[L->s_v_off + s];
        e = fma(0.5, v * v + slab[L->s_warp_sq_off + s] * q * q, e);
    }
    for (intptr_t c = 0; c < L->cavity_mode_count; ++c) {
        double const eta = slab[L->c_eta_off + c];
        double const pi  = slab[L->c_pi_off + c];
        e = fma(0.5, pi * pi + slab[L->c_warp_sq_off + c] * eta * eta, e);
    }
    for (intptr_t h = 0; h < L->aperture_count; ++h) {
        double const xi = slab[L->ap_xi_off + h];
        e = fma(0.5, xi * xi, e);
    }
    return e;
}

void psp_vibroacoustic_body_step_sample(
    double       * __nonnull slab,
    PSPVibroAcousticLayout const * __nonnull L,
    double const * __nullable port_forces,
    double const * __nullable aperture_ext_pressures,
    double                    internal_volume_velocity,
    double       * __nullable port_velocities,
    double       * __nullable zone_volume_accels,
    double       * __nullable aperture_volume_accels
) {
    intptr_t const Ns = L->structural_mode_count;
    intptr_t const Nc = L->cavity_mode_count;
    intptr_t const H  = L->aperture_count;
    intptr_t const P  = L->port_count;
    intptr_t const Z  = L->structural_zone_count;
    double const dt     = L->dt;
    double const tau    = 0.5 * dt;
    double const tau2   = tau * tau;
    double const inv_dt = L->sample_rate;
    double const inv_rho = 1.0 / L->air_density;

    double       * const sQ     = slab + L->s_q_off;
    double       * const sV     = slab + L->s_v_off;
    double const * const sWSq   = slab + L->s_warp_sq_off;
    double const * const sInvD  = slab + L->s_inv_d_off;
    double       * const sF     = slab + L->s_f_scratch_off;
    double       * const sV0    = slab + L->s_v0_scratch_off;
    double       * const sA     = slab + L->s_a_scratch_off;
    double       * const cEta   = slab + L->c_eta_off;
    double       * const cPi    = slab + L->c_pi_off;
    double const * const cWSq   = slab + L->c_warp_sq_off;
    double       * const apXi   = slab + L->ap_xi_off;
    double       * const apACur = slab + L->ap_alpha_cur_off;
    double const * const apATgt = slab + L->ap_alpha_target_off;
    double const * const apArea = slab + L->ap_area_off;
    double const * const apNeck = slab + L->ap_neck_off;
    double const * const apFlng = slab + L->ap_flange_off;
    double const * const apBNu  = slab + L->ap_base_nu_off;
    double const * const apRCf  = slab + L->ap_rad_coeff_off;
    double const * const apResI = slab + L->ap_res_inert_off;
    double       * const apGam  = slab + L->ap_gamma_scratch_off;
    double       * const apInvD = slab + L->ap_inv_d_scratch_off;
    double       * const apXi0  = slab + L->ap_xi0_scratch_off;
    double const * const cMat   = slab + L->c_mat_off;
    double const * const psiH   = slab + L->psi_hole_off;
    double const * const sStr   = slab + L->s_struct_off;
    double       * const aCav   = slab + L->a_cav_scratch_off;
    double       * const rCav   = slab + L->r_cav_scratch_off;
    double       * const piBar  = slab + L->pi_bar_scratch_off;

    if (Ns > 0) {
        memset(sF, 0, (size_t)Ns * sizeof(double));
        if (port_forces && P > 0) {
            double const * const phi_base = slab + L->phi_port_off;
            for (intptr_t p = 0; p < P; ++p) {
                double const fp = port_forces[p];
                if (fp == 0.0) continue;
                double const * const row = phi_base + p * Ns;
                for (intptr_t s = 0; s < Ns; ++s) sF[s] = fma(row[s], fp, sF[s]);
            }
        }
        for (intptr_t s = 0; s < Ns; ++s) {
            sV0[s] = fma(-tau * sWSq[s], sQ[s], fma(tau, sF[s], sV[s])) * sInvD[s];
        }
    }

    for (intptr_t h = 0; h < H; ++h) {
        double const tgt = apATgt[h];
        double cur = apACur[h] + L->slew_coeff * (tgt - apACur[h]);
        if (tgt == 0.0 && cur < 1.0e-7) cur = 0.0;
        apACur[h] = cur;
        double gam = 0.0;
        double nuTot = 120.0;
        if (cur > 0.0) {
            double const sOpen = apArea[h] * cur;
            double const aEff = sqrt(sOpen * M_1_PI);
            double const lAnalyt = apNeck[h] + apFlng[h] * aEff;
            double const maxIntFlange = fmin((8.0 / (3.0 * M_PI)) * aEff, 0.5 * apFlng[h] * aEff);
            double const lEff = fmax(1.0e-12, lAnalyt - fmin(maxIntFlange, sOpen * apResI[h]));
            double const invM = (sOpen * inv_rho) / lEff;
            gam = sqrt(invM);
            double const omc = 1.0 - cur;
            double const omc2 = omc * omc;
            nuTot = apBNu[h] / fmax(0.25, sqrt(cur)) + apRCf[h] * invM + 120.0 * (omc2 * omc2);
        }
        double const invDh = 1.0 / (1.0 + tau * nuTot);
        apGam[h]  = gam;
        apInvD[h] = invDh;
        double const extDrive = aperture_ext_pressures ? (-tau * gam * aperture_ext_pressures[h]) : 0.0;
        apXi0[h]  = (apXi[h] + extDrive) * invDh;
    }

    memcpy(aCav, sStr, (size_t)(Nc * Nc) * sizeof(double));
    double const psi0Uniform = 1.0 / sqrt(L->cavity_compliance);
    for (intptr_t c = 0; c < Nc; ++c) {
        double rhs = fma(-tau * cWSq[c], cEta[c], cPi[c]);
        if (c == 0 && internal_volume_velocity != 0.0) {
            rhs += tau * psi0Uniform * internal_volume_velocity;
        }
        if (Ns > 0) {
            double const * const rowC = cMat + c * Ns;
            double cvSum = 0.0;
            for (intptr_t s = 0; s < Ns; ++s) cvSum = fma(rowC[s], sV0[s], cvSum);
            rhs -= tau * cvSum;
        }
        rCav[c] = rhs;
    }
    for (intptr_t h = 0; h < H; ++h) {
        double const gam = apGam[h];
        if (gam <= 0.0) continue;
        double const * const psiRow = psiH + h * Nc;
        double const rankW = tau2 * (gam * gam) * apInvD[h];
        double const rhsW  = tau * gam * apXi0[h];
        for (intptr_t r = 0; r < Nc; ++r) {
            double const pr = psiRow[r];
            rCav[r] -= rhsW * pr;
            for (intptr_t c = 0; c <= r; ++c) {
                aCav[r * Nc + c] = fma(rankW * pr, psiRow[c], aCav[r * Nc + c]);
            }
        }
    }

    psp_solve_spd_cholesky(Nc, aCav, rCav, piBar);
    for (intptr_t c = 0; c < Nc; ++c) {
        double const pb = piBar[c];
        cEta[c] = fma(dt, pb, cEta[c]);
        cPi[c]  = 2.0 * pb - cPi[c];
    }

    if (Ns > 0) {
        for (intptr_t s = 0; s < Ns; ++s) {
            double cDotPi = 0.0;
            for (intptr_t c = 0; c < Nc; ++c) cDotPi = fma(cMat[c * Ns + s], piBar[c], cDotPi);
            double const vBar = fma(tau * sInvD[s], cDotPi, sV0[s]);
            double const vPrev = sV[s];
            double const vNext = 2.0 * vBar - vPrev;
            sQ[s]  = fma(dt, vBar, sQ[s]);
            sV[s]  = vNext;
            sV0[s] = vBar;
            sA[s]  = (vNext - vPrev) * inv_dt;
        }
        if (port_velocities && P > 0) {
            double const * const phi_base = slab + L->phi_port_off;
            for (intptr_t p = 0; p < P; ++p) {
                double const * const row = phi_base + p * Ns;
                double acc = 0.0;
                for (intptr_t s = 0; s < Ns; ++s) acc = fma(row[s], sV0[s], acc);
                port_velocities[p] = acc;
            }
        }
        if (zone_volume_accels && Z > 0) {
            double const * const z_base = slab + L->zone_area_off;
            for (intptr_t z = 0; z < Z; ++z) {
                double const * const row = z_base + z * Ns;
                double acc = 0.0;
                for (intptr_t s = 0; s < Ns; ++s) acc = fma(row[s], sA[s], acc);
                zone_volume_accels[z] = acc;
            }
        }
    } else {
        if (port_velocities && P > 0) memset(port_velocities, 0, (size_t)P * sizeof(double));
        if (zone_volume_accels && Z > 0) memset(zone_volume_accels, 0, (size_t)Z * sizeof(double));
    }

    for (intptr_t h = 0; h < H; ++h) {
        double const gam = apGam[h];
        double const xiPrev = apXi[h];
        double pHole = 0.0;
        if (gam > 0.0) {
            double const * const psiRow = psiH + h * Nc;
            for (intptr_t c = 0; c < Nc; ++c) pHole = fma(psiRow[c], piBar[c], pHole);
        }
        double const xiBar = fma(tau * gam * apInvD[h], pHole, apXi0[h]);
        double const xiNext = 2.0 * xiBar - xiPrev;
        apXi[h] = xiNext;
        if (aperture_volume_accels) {
            aperture_volume_accels[h] = gam * (xiNext - xiPrev) * inv_dt;
        }
    }
}

void psp_vibroacoustic_body_step_block(
    double       * __nonnull slab,
    PSPVibroAcousticLayout const * __nonnull L,
    double const * __nullable port_forces,
    double const * __nullable aperture_ext_pressures,
    double       * __nullable port_velocities,
    double       * __nullable zone_volume_accels,
    double       * __nullable aperture_volume_accels,
    intptr_t                  frames
) {
    intptr_t const P = L->port_count;
    intptr_t const Z = L->structural_zone_count;
    intptr_t const H = L->aperture_count;
    for (intptr_t n = 0; n < frames; ++n) {
        psp_vibroacoustic_body_step_sample(
            slab, L,
            (port_forces && P > 0) ? (port_forces + n * P) : NULL,
            (aperture_ext_pressures && H > 0) ? (aperture_ext_pressures + n * H) : NULL,
            0.0,
            (port_velocities && P > 0) ? (port_velocities + n * P) : NULL,
            (zone_volume_accels && Z > 0) ? (zone_volume_accels + n * Z) : NULL,
            (aperture_volume_accels && H > 0) ? (aperture_volume_accels + n * H) : NULL
        );
    }
}

// MARK: - 4. Ambisonics Planar Decode & Rotator

void psp_ambisonic_decode_planar(
    double const * __nonnull ambisonics_planar,
    intptr_t                 ambisonic_stride,
    double       * __nonnull output_planar,
    intptr_t                 output_stride,
    intptr_t                 frames,
    double const * __nonnull decoder_matrix,
    intptr_t                 receiver_count,
    intptr_t                 channel_count,
    bool                     accumulate
) {
    if (frames <= 0 || receiver_count <= 0 || channel_count <= 0) return;
    // Row-major: C[r, f] = beta * C[r, f] + sum_{ch} D[r, ch] * A[ch, f]
    cblas_dgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        receiver_count, frames, channel_count,
        1.0,
        decoder_matrix, channel_count,
        ambisonics_planar, ambisonic_stride,
        accumulate ? 1.0 : 0.0,
        output_planar, output_stride
    );
}

static inline void psp_apply_sh_slot_blocks(
    double const * __nonnull blocks,
    intptr_t                 max_degree,
    double const * __nonnull in_vec,
    double       * __nonnull out_vec,
    bool                     transpose
) {
    intptr_t blk_base = 0;
    for (intptr_t l = 0; l <= max_degree; ++l) {
        intptr_t const dim = 2 * l + 1;
        intptr_t const acn_base = l * l;
        if (!transpose) {
            for (intptr_t r = 0; r < dim; ++r) {
                double s = 0.0;
                intptr_t const row_off = blk_base + r * dim;
                for (intptr_t c = 0; c < dim; ++c) {
                    s = fma(blocks[row_off + c], in_vec[acn_base + c], s);
                }
                out_vec[acn_base + r] = s;
            }
        } else {
            for (intptr_t r = 0; r < dim; ++r) {
                double s = 0.0;
                for (intptr_t c = 0; c < dim; ++c) {
                    s = fma(blocks[blk_base + c * dim + r], in_vec[acn_base + c], s);
                }
                out_vec[acn_base + r] = s;
            }
        }
        blk_base += dim * dim;
    }
}

void psp_ambisonic_rotator_process(
    double       * __nonnull slab,
    intptr_t                 block_element_count,
    intptr_t                 max_degree,
    intptr_t                 channel_count,
    intptr_t                 crossfade_samples,
    intptr_t                 current_slot,
    intptr_t                 previous_slot,
    intptr_t     * __nonnull fade_remaining,
    intptr_t     * __nonnull out_released_slot,
    double const * __nonnull input_planar,
    intptr_t                 input_stride,
    double       * __nonnull output_planar,
    intptr_t                 output_stride,
    intptr_t                 frames,
    bool                     transpose
) {
    *out_released_slot = -1;
    if (frames <= 0 || channel_count <= 0) return;

    double       * const scratch = slab + 4 * block_element_count;
    double       * const inFrame = scratch;
    double       * const curOut  = inFrame + channel_count;
    double       * const prevOut = curOut + channel_count;
    double const * const curBlk  = slab + current_slot * block_element_count;
    double const * const prevBlk = slab + previous_slot * block_element_count;

    intptr_t fade_rem = *fade_remaining;
    double const inv_xfade = 1.0 / (double)(crossfade_samples > 1 ? crossfade_samples : 1);

    for (intptr_t f = 0; f < frames; ++f) {
        for (intptr_t ch = 0; ch < channel_count; ++ch) {
            inFrame[ch] = input_planar[ch * input_stride + f];
        }
        if (fade_rem > 0) {
            double const u = 1.0 - (double)fade_rem * inv_xfade;
            double const alpha = 0.5 * (1.0 - __cospi(u));
            double const one_minus = 1.0 - alpha;
            psp_apply_sh_slot_blocks(curBlk, max_degree, inFrame, curOut, transpose);
            psp_apply_sh_slot_blocks(prevBlk, max_degree, inFrame, prevOut, transpose);
            for (intptr_t ch = 0; ch < channel_count; ++ch) {
                output_planar[ch * output_stride + f] = fma(alpha, curOut[ch], one_minus * prevOut[ch]);
            }
            if (--fade_rem == 0) {
                *out_released_slot = previous_slot;
            }
        } else {
            psp_apply_sh_slot_blocks(curBlk, max_degree, inFrame, curOut, transpose);
            for (intptr_t ch = 0; ch < channel_count; ++ch) {
                output_planar[ch * output_stride + f] = curOut[ch];
            }
        }
    }
    *fade_remaining = fade_rem;
}

// MARK: - 5. HybridRoom3D Division-Last LR4 Crossover, CoupledSubEnclosure & EmitterCluster

void psp_hybrid_lr4_interleaved_step(
    double const * __nonnull b_raw,
    double const * __nonnull a_raw,
    double       * __nonnull state8,
    double const * __nonnull input_interleaved,
    double       * __nonnull output_interleaved,
    intptr_t                 channels,
    intptr_t                 frames
) {
    if (frames <= 0 || channels <= 0) return;
    double const b0 = b_raw[0], b1 = b_raw[1], b2 = b_raw[2];
    double const a0 = a_raw[0], a1 = a_raw[1], a2 = a_raw[2];

    for (intptr_t z = 0; z < channels; ++z) {
        double x1a = state8[8 * z + 0], x2a = state8[8 * z + 1];
        double y1a = state8[8 * z + 2], y2a = state8[8 * z + 3];
        double x1b = state8[8 * z + 4], x2b = state8[8 * z + 5];
        double y1b = state8[8 * z + 6], y2b = state8[8 * z + 7];

        double const * pIn  = input_interleaved + z;
        double       * pOut = output_interleaved + z;

        for (intptr_t f = 0; f < frames; ++f) {
            double const x = *pIn;
            double const ya = (fma(b0, x, fma(b1, x1a, b2 * x2a)) - fma(a1, y1a, a2 * y2a)) / a0;
            x2a = x1a; x1a = x; y2a = y1a; y1a = ya;

            double const yb = (fma(b0, ya, fma(b1, x1b, b2 * x2b)) - fma(a1, y1b, a2 * y2b)) / a0;
            x2b = x1b; x1b = ya; y2b = y1b; y1b = yb;

            *pOut = yb;
            pIn  += channels;
            pOut += channels;
        }

        state8[8 * z + 0] = x1a; state8[8 * z + 1] = x2a;
        state8[8 * z + 2] = y1a; state8[8 * z + 3] = y2a;
        state8[8 * z + 4] = x1b; state8[8 * z + 5] = x2b;
        state8[8 * z + 6] = y1b; state8[8 * z + 7] = y2b;
    }
}

void psp_hybrid_taper_and_lr4_fir(
    double const * __nonnull b_raw,
    double const * __nonnull a_raw,
    double       * __nonnull fir,
    intptr_t                 fir_len,
    intptr_t                 taper_start,
    intptr_t                 taper_len
) {
    if (fir_len <= 0) return;
    double const b0 = b_raw[0], b1 = b_raw[1], b2 = b_raw[2];
    double const a0 = a_raw[0], a1 = a_raw[1], a2 = a_raw[2];
    double const inv_taper = (taper_len > 0) ? (1.0 / (double)taper_len) : 0.0;
    double x1a = 0.0, x2a = 0.0, y1a = 0.0, y2a = 0.0;
    double x1b = 0.0, x2b = 0.0, y1b = 0.0, y2b = 0.0;

    for (intptr_t n = 0; n < fir_len; ++n) {
        double x = fir[n];
        if (n >= taper_start && taper_len > 0) {
            double const u = (double)(n - taper_start) * inv_taper;
            x *= 0.5 * (1.0 + __cospi(u));
        }
        double const ya = (fma(b0, x, fma(b1, x1a, b2 * x2a)) - fma(a1, y1a, a2 * y2a)) / a0;
        x2a = x1a; x1a = x; y2a = y1a; y1a = ya;

        double const yb = (fma(b0, ya, fma(b1, x1b, b2 * x2b)) - fma(a1, y1b, a2 * y2b)) / a0;
        x2b = x1b; x1b = ya; y2b = y1b; y1b = yb;
        fir[n] = yb;
    }
}

void psp_coupled_sub_enclosure_process(
    double       * __nonnull slab,
    int32_t const * __nonnull line_lengths,
    int32_t      * __nonnull wp,
    double       * __nonnull cur_opening_io,
    double                   last_target_opening,
    double                   step_opening,
    intptr_t     * __nonnull slew_remaining_io,
    intptr_t                 C,
    intptr_t                 cap,
    double                   sample_rate,
    double                   closed_transmission,
    double                   closed_cutoff_hz,
    double                   open_cutoff_hz,
    double                   diffuse_bleed,
    double const * __nonnull input_interleaved,
    double       * __nonnull output_interleaved,
    intptr_t                 frames
) {
    if (frames <= 0 || C <= 0) return;
    intptr_t const L = 8;
    double       * const lpDirect   = slab;
    double       * const lpBleed    = slab + C;
    double const * const coeffBase  = slab + 2 * C;
    double const * const a0Ptr      = coeffBase;
    double const * const a1Ptr      = coeffBase + L;
    double const * const pDampPtr   = coeffBase + 2 * L;
    double       * const xPrevPtr   = slab + 2 * C + 3 * L;
    double       * const yPrevPtr   = xPrevPtr + L;
    double       * const fdnBufBase = yPrevPtr + L;

    double const logRatio    = log(open_cutoff_hz / fmax(closed_cutoff_hz, 1.0));
    double const twoPiOverFs = -2.0 * M_PI / sample_rate;
    double const invSqrt8    = sqrt(0.125);
    double const invSqrtC    = 1.0 / sqrt((double)C);

    double cur_op = *cur_opening_io;
    intptr_t slew_rem = *slew_remaining_io;
    double mVec[8];

    for (intptr_t f = 0; f < frames; ++f) {
        if (slew_rem > 0) {
            --slew_rem;
            cur_op = (slew_rem == 0)
                ? last_target_opening
                : fmin(fmax(cur_op + step_opening, 0.0), 1.0);
        }
        double const alpha = cur_op;
        double const gDirect = closed_transmission + (1.0 - closed_transmission) * alpha;
        double const fc = closed_cutoff_hz * exp(logRatio * alpha);
        double const shutterPole = fmin(0.9995, exp(twoPiOverFs * fc));
        double const oneMinusP = 1.0 - shutterPole;
        double const chamberRetention = 1.0 - 0.22 * alpha;
        double const gBleed = diffuse_bleed * sqrt(gDirect);

        for (intptr_t i = 0; i < L; ++i) {
            intptr_t const pos = (intptr_t)wp[i];
            double const raw = fdnBufBase[i * cap + pos];
            double const filt = chamberRetention * fma(a0Ptr[i], raw, a1Ptr[i] * xPrevPtr[i]) + pDampPtr[i] * yPrevPtr[i];
            xPrevPtr[i] = raw;
            yPrevPtr[i] = filt;
            mVec[i] = filt;
        }

        intptr_t const frameOff = f * C;
        double monoIn = 0.0;
        for (intptr_t ch = 0; ch < C; ++ch) {
            double const x = input_interleaved[frameOff + ch];
            monoIn += x;

            double const sd = fma(shutterPole, lpDirect[ch], oneMinusP * x);
            lpDirect[ch] = sd;

            double subSum = 0.0;
            intptr_t const row = ch & 7;
            for (intptr_t i = 0; i < L; ++i) {
                double const sign = ((__builtin_popcount((unsigned int)(row & i)) & 1) == 0) ? 1.0 : -1.0;
                subSum = fma(sign, mVec[i], subSum);
            }
            double const sb = fma(shutterPole, lpBleed[ch], oneMinusP * (subSum * invSqrt8));
            lpBleed[ch] = sb;

            output_interleaved[frameOff + ch] = fma(gDirect, sd, gBleed * sb);
        }

        for (intptr_t step = 1; step <= 4; step <<= 1) {
            for (intptr_t i = 0; i < 8; i += (step << 1)) {
                for (intptr_t j = 0; j < step; ++j) {
                    double const a = mVec[i + j];
                    double const b = mVec[i + j + step];
                    mVec[i + j]        = a + b;
                    mVec[i + j + step] = a - b;
                }
            }
        }
        double const inj = monoIn * invSqrtC * invSqrt8;
        for (intptr_t i = 0; i < L; ++i) {
            intptr_t const pos = (intptr_t)wp[i];
            fdnBufBase[i * cap + pos] = fma(mVec[i], invSqrt8, inj * ((i & 1) == 0 ? 1.0 : -1.0));
            intptr_t const nextPos = pos + 1;
            wp[i] = (int32_t)(nextPos < (intptr_t)line_lengths[i] ? nextPos : 0);
        }
    }

    *cur_opening_io = cur_op;
    *slew_remaining_io = slew_rem;
}

void psp_emitter_cluster_project_interleaved(
    double const  * __nonnull voices_interleaved,
    double        * __nonnull anchors_interleaved,
    int32_t const * __nonnull indices,
    double const  * __nonnull weights,
    intptr_t                  N,
    intptr_t                  K,
    intptr_t                  S,
    intptr_t                  frames,
    bool                      accumulate
) {
    if (frames <= 0 || N <= 0 || K <= 0) return;
    if (!accumulate) {
        memset(anchors_interleaved, 0, (size_t)(frames * K) * sizeof(double));
    }
    for (intptr_t f = 0; f < frames; ++f) {
        double const * const inFrame  = voices_interleaved + f * N;
        double       * const outFrame = anchors_interleaved + f * K;
        for (intptr_t v = 0; v < N; ++v) {
            double const x = inFrame[v];
            if (x == 0.0) continue;
            intptr_t const base = v * S;
            for (intptr_t s = 0; s < S; ++s) {
                intptr_t const k = (intptr_t)indices[base + s];
                outFrame[k] = fma(weights[base + s], x, outFrame[k]);
            }
        }
    }
}

void psp_emitter_cluster_project_planar(
    double const  * __nonnull voices_planar,
    intptr_t                  voice_stride,
    double        * __nonnull anchors_interleaved,
    int32_t const * __nonnull indices,
    double const  * __nonnull weights,
    intptr_t                  N,
    intptr_t                  K,
    intptr_t                  S,
    intptr_t                  frames,
    bool                      accumulate
) {
    if (frames <= 0 || N <= 0 || K <= 0 || voice_stride < frames) return;
    if (!accumulate) {
        memset(anchors_interleaved, 0, (size_t)(frames * K) * sizeof(double));
    }
    for (intptr_t v = 0; v < N; ++v) {
        double const * const srcRow = voices_planar + v * voice_stride;
        intptr_t const base = v * S;
        for (intptr_t f = 0; f < frames; ++f) {
            double const x = srcRow[f];
            if (x == 0.0) continue;
            double * const outFrame = anchors_interleaved + f * K;
            for (intptr_t s = 0; s < S; ++s) {
                intptr_t const k = (intptr_t)indices[base + s];
                outFrame[k] = fma(weights[base + s], x, outFrame[k]);
            }
        }
    }
}

void psp_jot_shelf_filter_ir(
    double const * __nonnull dc_impulse,
    double const * __nonnull hf_impulse,
    double                   pole,
    double       * __nonnull output,
    intptr_t                 frames
) {
    if (frames <= 0) return;
    double const cDC = 0.5 * (1.0 - pole);
    double const cHF = 0.5 * (1.0 + pole);
    double prevDC = 0.0;
    double prevHF = 0.0;
    double yPrev  = 0.0;
    for (intptr_t n = 0; n < frames; ++n) {
        double const xDC = dc_impulse[n];
        double const xHF = hf_impulse[n];
        double const y = fma(pole, yPrev, fma(cDC, xDC + prevDC, cHF * (xHF - prevHF)));
        prevDC = xDC;
        prevHF = xHF;
        yPrev  = y;
        output[n] = y;
    }
}

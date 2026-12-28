//
//  BEM+OpenScreenCQ.swift
//  MUTE — Instrument-Agnostic Finite-Baffle Volume-Acceleration Source, Reusable Multi-Frequency
//         Boundary Sweeper, Full-Band Phase-Extracted 3D Panel CQ-BEM FIR Synthesizer (`H_dir` / `H_refl` Split,
//         CPU `zgesv_` + Metal 4 Batched GMRES), and Lock-Free Zero-Latency Dual-Path MIMO Convolver.
//
import Accelerate
import Acoustica
import Darwin
import Dispatch
import DSP
import Foundation
import Metal
import Numerics
import simd

extension BEM {
    /// Instrument-agnostic SI volume-acceleration acoustic source (`Pa / (m^3/s^2)` = `kg/m^4`)
    /// with causal minimum-phase transition from a low-frequency dipole (`|k| * a_baffle << 1`)
    /// to a high-frequency monopole (`|k| * a_baffle >> 1`).
    ///
    /// Setting `baffleRadius == 0` yields an exact free-space monopole `p = rho_0 * exp(i k r) / (4 pi r)`.
    /// All poles lie strictly in the lower half-plane `Im(k) < 0` (`k = -i k_b`), guaranteeing strict causality
    /// under Laplace-shifted CQ-BEM (`Im(k) >= 0`).
    public struct BaffledVolumeSource3D: Sendable, Hashable {
        public var position: SIMD3<Float64>
        public var baffleNormal: SIMD3<Float64>
        public var baffleRadius: Float64
        public var airDensity: Float64

        public init(position: SIMD3<Float64>,
                    baffleNormal: SIMD3<Float64> = SIMD3(0, 0, 1),
                    baffleRadius: Float64 = 0.0,
                    airDensity: Float64 = 1.204) {
            self.position = position
            let nLen = simd.length(baffleNormal)
            self.baffleNormal = nLen > 1e-12 ? (baffleNormal / nLen) : SIMD3(0, 0, 1)
            self.baffleRadius = max(0.0, baffleRadius)
            self.airDensity = max(1e-6, airDensity)
        }

        /// Evaluate incident pressure `p_inc(x)` and outward normal derivative `∂p_inc/∂n(x)`
        /// for complex wavenumber `k = k_r + i k_i` (`k_r >= 0, k_i >= 0`).
        public func evaluate(at x: SIMD3<Float64>,
                             normal nx: SIMD3<Float64>,
                             wavenumber k: Complex128) -> (pressure: Complex128, normalDerivative: Complex128) {
            let d = x - position
            let r2 = simd.length_squared(d)
            guard r2 > 1e-24 else { return (.zero, .zero) }
            let r = r2.squareRoot()
            let invR2 = 1.0 / r2

            let zRe = k.real * r
            let zIm = k.imag * r
            let damp = (k.imag == 0.0) ? 1.0 : exp(-zIm)
            let amp = airDensity * damp / (4.0 * .pi * r)
            let G = Complex128(real: cos(zRe) * amp, imag: sin(zRe) * amp)

            let oneMinusIZ = Complex128(real: 1.0 + zIm, imag: -zRe)
            let dDotNx = simd.dot(d, nx)
            let dGdn = G * oneMinusIZ * Complex128(real: -dDotNx * invR2, imag: 0)

            guard baffleRadius > 1e-6 else {
                return (G, dGdn)
            }

            let aDip = 0.40 * baffleRadius
            let kb = 1.0 / aDip
            let denom = Complex128(real: k.real, imag: k.imag + kb)
            let wMono = k / denom
            let ikbOverDenom = Complex128(real: 0, imag: kb) / denom
            let wDip = ikbOverDenom * ikbOverDenom

            let dDotNs = simd.dot(d, baffleNormal)
            let pDip = G * oneMinusIZ * Complex128(real: aDip * dDotNs * invR2, imag: 0)

            let z = Complex128(real: zRe, imag: zIm)
            let z2 = z * z
            let poly = Complex128(real: 3.0 + 3.0 * zIm - z2.real, imag: -3.0 * zRe - z2.imag)
            let nxDotNs = simd.dot(nx, baffleNormal)
            let geom = (dDotNx * dDotNs) * invR2
            let bracket = oneMinusIZ * Complex128(real: nxDotNs, imag: 0) - poly * Complex128(real: geom, imag: 0)
            let dDipDn = G * bracket * Complex128(real: aDip * invR2, imag: 0)

            let pTotal = wMono * G + wDip * pDip
            let qTotal = wMono * dGdn + wDip * dDipDn
            return (pTotal, qTotal)
        }

        /// Evaluate incident pressure `p_inc(x)` alone at receiver `x`.
        public func pressure(at x: SIMD3<Float64>, wavenumber k: Complex128) -> Complex128 {
            evaluate(at: x, normal: .zero, wavenumber: k).pressure
        }
    }

    /// Oriented 3D diffraction & reflection panel for full-band phase-extracted CQ-BEM (`0 .. fs/2`).
    /// `+normal` points toward the outer/shadow side; `-normal` is the inner reflective face.
    public struct OpenScreenPanel3D: Sendable, Hashable {
        public var center: SIMD3<Float64>
        public var tangentX: SIMD3<Float64>
        public var tangentY: SIMD3<Float64>
        public var normal: SIMD3<Float64>
        public var spanX: Float64
        public var spanY: Float64
        /// Low-bass mass-law compliance `ρ_0 / areal_mass` [1/m] (`0.0` = rigid).
        public var compliance: Float64
        /// `[0, 1]` gate multiplying `smoothstep(0.005, 0.08, (-cos_m)*(-cos_s))` when splitting `H_refl` from `H_dir`.
        public var innerGate: Float64

        public init(center: SIMD3<Float64>,
                    tangentX: SIMD3<Float64>,
                    tangentY: SIMD3<Float64>,
                    normal: SIMD3<Float64>,
                    spanX: Float64,
                    spanY: Float64,
                    compliance: Float64 = 0.0,
                    innerGate: Float64 = 1.0) {
            self.center = center
            self.tangentX = tangentX
            self.tangentY = tangentY
            self.normal = normal
            self.spanX = max(1e-3, spanX)
            self.spanY = max(1e-3, spanY)
            self.compliance = max(0.0, compliance)
            self.innerGate = min(max(innerGate, 0.0), 1.0)
        }

        @usableFromInline
        internal var cPanel: PSPOpenScreenPanel3D {
            PSPOpenScreenPanel3D(
                center: center,
                tangent_x: tangentX,
                tangent_y: tangentY,
                normal: normal,
                span_x: spanX,
                span_y: spanY,
                compliance: compliance,
                inner_gate: innerGate
            )
        }
    }

    /// Optional causal 1-pole enclosure low-pass transfer `(1 - w) + w * (s_lp * ω_c / (s + ω_c))`
    /// modeling partial/closed sub-chamber or louver enclosure transmission.
    public struct OpenScreenEnclosureTransfer: Sendable, Hashable {
        public var closedWeight: Float64
        public var cutoffHz: Float64
        public var lowPassScale: Float64

        public init(closedWeight: Float64,
                    cutoffHz: Float64 = 520.0,
                    lowPassScale: Float64 = 0.52) {
            self.closedWeight = min(max(closedWeight, 0.0), 1.0)
            self.cutoffHz = max(20.0, cutoffHz)
            self.lowPassScale = max(0.0, lowPassScale)
        }
    }

    /// Reusable multi-frequency open-screen / closed-boundary BEM workspace that builds element geometry
    /// and Metal 4 GPU buffers ONCE and rebinds or sweeps across frequency batches with zero per-bin GPU reallocations.
    public final class PreparedBoundary3D<Solver: BEM.SolverStrategy>: @unchecked Sendable {
        public let mesh: Geometry3D.Mesh
        private var indirectInstance: BEM.Indirect3D<Solver>?
        private var directInstance: BEM.Direct3D<Solver>?
        internal let solverTemplate: Solver
        internal let sweepLock = NSLock()
        internal var sweepMetalEngine: MetalBEM3DEngine?

        public init(mesh: Geometry3D.Mesh, solver: Solver) {
            self.mesh = mesh
            self.solverTemplate = solver
        }

        /// Bind or rebind an Indirect 3D BEM solver to complex wavenumber `k`, reusing GPU buffers & element geometry.
        public func indirect(wavenumber k: Complex128,
                             condition: BEM.BoundaryCondition = .rigid,
                             options: BEM.IndirectOptions = .init(formulation: .doubleLayer)) throws -> BEM.Indirect3D<Solver> {
            if let existing = indirectInstance {
                let rebound = try existing.rebind(wavenumber: k, solver: solverTemplate)
                indirectInstance = rebound
                return rebound
            }
            let created = try BEM.Indirect3D<Solver>(wavenumber: k,
                                                     mesh: mesh,
                                                     condition: condition,
                                                     options: options,
                                                     solver: solverTemplate)
            indirectInstance = created
            return created
        }

        /// Bind or rebind a Direct 3D BEM solver to complex wavenumber `k`, reusing GPU buffers & element geometry.
        public func direct(wavenumber k: Complex128,
                           condition: BEM.BoundaryCondition = .rigid,
                           options: BEM.DirectOptions = .init(formulation: .burtonMiller)) throws -> BEM.Direct3D<Solver> {
            if let existing = directInstance {
                let rebound = try existing.rebind(wavenumber: k, solver: solverTemplate)
                directInstance = rebound
                return rebound
            }
            let created = try BEM.Direct3D<Solver>(wavenumber: k,
                                                   mesh: mesh,
                                                   condition: condition,
                                                   options: options,
                                                   solver: solverTemplate)
            directInstance = created
            return created
        }
    }

    /// Result of a multi-frequency Laplace-shifted CQ-BEM synthesis on an arbitrary 3D open screen:
    /// separated causal time-domain FIR pairs `(hDirect, hReflect)` of shape `[zoneCount][micCount][firLength]`
    /// (flattened row-major as `((z * micCount + m) * firLength + n)`), plus shared phase advance `advanceSeconds`.
    public struct OpenScreenCQResult: Sendable {
        public let zoneCount: Int
        public let micCount: Int
        public let firLength: Int
        public let sampleRate: Float64
        public let advanceSeconds: Float64
        public let laplaceDamping: Float64
        /// Direct wave + diffraction/shadow occlusion component `H_dir` (always active).
        public let hDirect: Array<Float64>
        /// Inner-face specular reflection component `H_refl` (modulated in real time by `reflectivity` & `surfaceBrightness`).
        public let hReflect: Array<Float64>

        public init(zoneCount: Int,
                    micCount: Int,
                    firLength: Int,
                    sampleRate: Float64,
                    advanceSeconds: Float64,
                    laplaceDamping: Float64,
                    hDirect: Array<Float64>,
                    hReflect: Array<Float64>) {
            self.zoneCount = zoneCount
            self.micCount = micCount
            self.firLength = firLength
            self.sampleRate = sampleRate
            self.advanceSeconds = advanceSeconds
            self.laplaceDamping = laplaceDamping
            self.hDirect = hDirect
            self.hReflect = hReflect
        }

        @inlinable
        public func directFIR(zone: Int, mic: Int) -> ArraySlice<Float64> {
            let base = (zone * micCount + mic) * firLength
            return hDirect[base..<(base + firLength)]
        }

        @inlinable
        public func reflectFIR(zone: Int, mic: Int) -> ArraySlice<Float64> {
            let base = (zone * micCount + mic) * firLength
            return hReflect[base..<(base + firLength)]
        }
    }

    /// Recommended power-of-two causal FIR length (~21.3 ms: `1024` @ <=52 kHz, `2048` @ <=104 kHz, `4096` @ >104 kHz).
    @inlinable
    public static func recommendedOpenScreenFIRLength(sampleRate: Float64) -> Int {
        Int(psp_open_screen_cq_recommended_fir_length(sampleRate))
    }

    /// Extract oriented `OpenScreenPanel3D` panels from an arbitrary `Geometry3D.Mesh`:
    /// - Coalesces adjacent coplanar quad triangle pairs `(i, i + 1)` sharing 2 vertices with matching normals
    ///   (`dot(n0, n1) > 0.9999`, e.g. from `Geometry3D.Mesh.quad(...)` or `appendQuad(...)`) into exact rectangular panels.
    /// - Converts any remaining standalone triangle into an area-preserving tangent-frame panel (`spanX = longestEdge`,
    ///   `spanY = area / spanX`, `center = centroid`).
    public static func extractPanels(
        from mesh: Geometry3D.Mesh,
        compliance: Float64 = 0.0,
        innerGate: Float64 = 1.0
    ) -> Array<OpenScreenPanel3D> {
        let tris = mesh.triangles
        let nTris = tris.count
        guard nTris > 0 else { return [] }

        @inline(__always)
        func sameVertex(_ a: SIMD3<Float64>, _ b: SIMD3<Float64>) -> Bool {
            simd.length_squared(a - b) <= 1e-18
        }

        var panels: Array<OpenScreenPanel3D> = []
        panels.reserveCapacity((nTris + 1) / 2)

        var idx = 0
        while idx < nTris {
            let t0 = tris[idx]
            let cr0 = simd.cross(t0.v1 - t0.v0, t0.v2 - t0.v0)
            let doubleArea0 = simd.length(cr0)
            guard doubleArea0 > 1e-12 else {
                idx += 1
                continue
            }
            let n0 = cr0 / doubleArea0
            let area0 = 0.5 * doubleArea0
            let verts0 = [t0.v0, t0.v1, t0.v2]

            // Attempt to coalesce adjacent coplanar quad pair (idx, idx + 1)
            if idx + 1 < nTris {
                let t1 = tris[idx + 1]
                let cr1 = simd.cross(t1.v1 - t1.v0, t1.v2 - t1.v0)
                let doubleArea1 = simd.length(cr1)
                if doubleArea1 > 1e-12 {
                    let n1 = cr1 / doubleArea1
                    if simd.dot(n0, n1) > 0.9999 {
                        let verts1 = [t1.v0, t1.v1, t1.v2]
                        var shared0: Array<Int> = []
                        var shared1: Array<Int> = []
                        for a in 0..<3 {
                            for b in 0..<3 where !shared1.contains(b) && sameVertex(verts0[a], verts1[b]) {
                                shared0.append(a)
                                shared1.append(b)
                                break
                            }
                        }

                        if shared0.count == 2,
                           let u0Idx = (0..<3).first(where: { !shared0.contains($0) }),
                           let u1Idx = (0..<3).first(where: { !shared1.contains($0) }) {
                            let s0 = verts0[shared0[0]]
                            let s1 = verts0[shared0[1]]
                            var u0 = verts0[u0Idx]
                            var u1 = verts1[u1Idx]
                            let nAvg = simd.normalize(n0 + n1)
                            let diagVec = s1 - s0
                            let diagPerp = simd.cross(nAvg, diagVec)

                            // Ensure `u0` and `u1` lie on opposite sides of the shared diagonal (convex quad, not folded)
                            if simd.length_squared(diagPerp) > 1e-18,
                               simd.dot(u0 - s0, diagPerp) * simd.dot(u1 - s0, diagPerp) < -1e-18 {
                                // Order corners CCW around `+nAvg` as `(c0, c1, c2, c3) = (s0, u0, s1, u1)`
                                if simd.dot(simd.cross(u0 - s0, s1 - u0), nAvg) < 0.0 {
                                    swap(&u0, &u1)
                                }
                                let area1 = 0.5 * doubleArea1
                                let totalArea = area0 + area1
                                let cent0 = (t0.v0 + t0.v1 + t0.v2) / 3.0
                                let cent1 = (t1.v0 + t1.v1 + t1.v2) / 3.0
                                let center = (area0 * cent0 + area1 * cent1) / totalArea

                                let vecU = 0.5 * ((u0 - s0) + (s1 - u1))
                                let vecUProj = vecU - simd.dot(vecU, nAvg) * nAvg
                                let spanX = max(1e-3, simd.length(vecUProj))
                                let tx = vecUProj / spanX
                                let ty = simd.cross(nAvg, tx)
                                let spanY = max(1e-3, totalArea / spanX)

                                panels.append(OpenScreenPanel3D(
                                    center: center,
                                    tangentX: tx,
                                    tangentY: ty,
                                    normal: nAvg,
                                    spanX: spanX,
                                    spanY: spanY,
                                    compliance: compliance,
                                    innerGate: innerGate
                                ))
                                idx += 2
                                continue
                            }
                        }
                    }
                }
            }

            // Fallback: single triangle -> equivalent area-preserving tangent-frame panel
            let e01 = t0.v1 - t0.v0
            let e12 = t0.v2 - t0.v1
            let e20 = t0.v0 - t0.v2
            let l01 = simd.length_squared(e01)
            let l12 = simd.length_squared(e12)
            let l20 = simd.length_squared(e20)
            let longestVec: SIMD3<Float64>
            if l01 >= l12 && l01 >= l20 {
                longestVec = e01
            } else if l12 >= l20 {
                longestVec = e12
            } else {
                longestVec = e20
            }
            let proj = longestVec - simd.dot(longestVec, n0) * n0
            let spanX = max(1e-3, simd.length(proj))
            let tx = proj / spanX
            let ty = simd.cross(n0, tx)
            let spanY = max(1e-3, area0 / spanX)
            let center = (t0.v0 + t0.v1 + t0.v2) / 3.0

            panels.append(OpenScreenPanel3D(
                center: center,
                tangentX: tx,
                tangentY: ty,
                normal: n0,
                spanX: spanX,
                spanY: spanY,
                compliance: compliance,
                innerGate: innerGate
            ))
            idx += 1
        }

        return panels
    }

    /// Synthesize full-band (`0 .. fs/2`) causal separated `(H_dir, H_refl)` FIRs from oriented 3D panels
    /// via Phase-Extracted 3D Panel CQ-BEM (using Metal 4 Batched GMRES when `solver.gpuTolerance > 0`,
    /// or parallel Accelerate LAPACK `zgesv_` when `solver` is `.cpu` / `.lu`).
    public static func synthesizeOpenScreenCQ<Solver: BEM.SolverStrategy>(
        panels: Array<OpenScreenPanel3D>,
        sources: Array<BaffledVolumeSource3D>,
        receivers: Array<SIMD3<Float64>>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int? = nil,
        speedOfSound: Float64 = 343.0,
        airDensity: Float64? = nil,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        baffleCutoffRadPerSec: Float64? = nil,
        rimDetours: Array<Float64>? = nil,
        enclosure: OpenScreenEnclosureTransfer? = nil,
        solver: Solver
    ) throws -> OpenScreenCQResult {
        precondition(!sources.isEmpty && !receivers.isEmpty)
        let resolvedFIR = firLength ?? recommendedOpenScreenFIRLength(sampleRate: sampleRate)
        precondition(resolvedFIR >= MIMOConvolver.minFIRLength
                     && resolvedFIR <= MIMOConvolver.maxSupportedFIRLength
                     && (resolvedFIR & (resolvedFIR - 1)) == 0)

        let zCount = sources.count
        let mCount = receivers.count
        let c0 = max(1.0, speedOfSound)
        let rho0 = max(1e-6, airDensity ?? sources.first?.airDensity ?? 1.204)

        let resolvedBaffleCutoff: Float64
        if let baffleCutoffRadPerSec {
            resolvedBaffleCutoff = max(0.0, baffleCutoffRadPerSec)
        } else if let rBaf = sources.first?.baffleRadius, rBaf > 1e-5 {
            resolvedBaffleCutoff = c0 / (0.40 * rBaf)
        } else {
            resolvedBaffleCutoff = 0.0
        }

        var cfg = PSPOpenScreenCQConfig(
            sample_rate_hz: sampleRate,
            fir_length: Int32(resolvedFIR),
            speed_of_sound_m_s: c0,
            air_density_kg_m3: rho0,
            advance_seconds: advanceSeconds.map { max(0.0, $0) } ?? -1.0,
            laplace_damping_s_inv: laplaceDamping ?? 0.0,
            max_frequency_hz: maxFrequencyHz ?? 0.0,
            baffle_cutoff_rad_s: resolvedBaffleCutoff,
            enclosure_closed_weight: enclosure?.closedWeight ?? 0.0,
            enclosure_cutoff_rad_s: enclosure.map { 2.0 * .pi * $0.cutoffHz } ?? 0.0,
            enclosure_lp_scale: enclosure?.lowPassScale ?? 0.52
        )

        let cPanels = panels.map(\.cPanel)
        let cSources = sources.map(\.position)
        let validDetours: Array<Float64>? = (rimDetours?.count == zCount * mCount) ? rimDetours : nil

        let totalSamples = zCount * mCount * resolvedFIR
        var hDirOut = Array<Float64>(repeating: 0.0, count: totalSamples)
        var hReflOut = Array<Float64>(repeating: 0.0, count: totalSamples)

        // Metal 4 Batched Phase-Extracted GMRES path when `gpuTolerance > 0` and panels are non-empty
        if solver.gpuTolerance > 0.0 && !cPanels.isEmpty {
            let planOpt: OpaquePointer? = cPanels.withUnsafeBufferPointer { panBuf in
                cSources.withUnsafeBufferPointer { srcBuf in
                    receivers.withUnsafeBufferPointer { recBuf in
                        if let validDetours {
                            return validDetours.withUnsafeBufferPointer { detBuf in
                                psp_open_screen_cq_plan_create(
                                    &cfg,
                                    panBuf.baseAddress, Int32(cPanels.count),
                                    srcBuf.baseAddress.unsafelyUnwrapped, Int32(zCount),
                                    recBuf.baseAddress.unsafelyUnwrapped, Int32(mCount),
                                    detBuf.baseAddress
                                )
                            }
                        } else {
                            return psp_open_screen_cq_plan_create(
                                &cfg,
                                panBuf.baseAddress, Int32(cPanels.count),
                                srcBuf.baseAddress.unsafelyUnwrapped, Int32(zCount),
                                recBuf.baseAddress.unsafelyUnwrapped, Int32(mCount),
                                nil
                            )
                        }
                    }
                }
            }

            if let plan = planOpt {
                defer { psp_open_screen_cq_plan_destroy(plan) }
                let adv = psp_open_screen_cq_plan_advance_seconds(plan)
                let sigma = psp_open_screen_cq_plan_laplace_damping(plan)

                let gmresCfg = (solver as? BEM.GMRES) ?? BEM.GMRES(
                    tolerance: solver.gpuTolerance,
                    on: solver.metalCommandQueue,
                    serializer: solver.metalQueueSerializer,
                    with: solver.metalCompiler
                )
                if let engine = MetalOpenScreenCQEngine(
                    plan: plan,
                    on: solver.metalCommandQueue,
                    serializer: solver.metalQueueSerializer,
                    with: solver.metalCompiler
                ), let allMu = engine.solveAllActiveBins(plan: plan, gmresConfig: gmresCfg) {
                    let synthOK = allMu.withUnsafeBufferPointer { muBuf in
                        hDirOut.withUnsafeMutableBufferPointer { dirBuf in
                            hReflOut.withUnsafeMutableBufferPointer { reflBuf in
                                psp_open_screen_cq_synthesize_from_densities(
                                    plan,
                                    muBuf.baseAddress,
                                    dirBuf.baseAddress.unsafelyUnwrapped,
                                    reflBuf.baseAddress.unsafelyUnwrapped
                                )
                            }
                        }
                    }
                    if synthOK {
                        return OpenScreenCQResult(
                            zoneCount: zCount,
                            micCount: mCount,
                            firLength: resolvedFIR,
                            sampleRate: sampleRate,
                            advanceSeconds: adv,
                            laplaceDamping: sigma,
                            hDirect: hDirOut,
                            hReflect: hReflOut
                        )
                    }
                }
            }
        }

        // Pure CPU parallel fp64 LAPACK `zgesv_` path (also serves as fallback when Metal is unavailable / panelCount == 0)
        var resolvedAdv = 0.0
        let cpuOK: Bool = cSources.withUnsafeBufferPointer { srcBuf in
            let srcPtr = srcBuf.baseAddress.unsafelyUnwrapped
            return receivers.withUnsafeBufferPointer { recBuf in
                let recPtr = recBuf.baseAddress.unsafelyUnwrapped
                return hDirOut.withUnsafeMutableBufferPointer { dirBuf in
                    let dirPtr = dirBuf.baseAddress.unsafelyUnwrapped
                    return hReflOut.withUnsafeMutableBufferPointer { reflBuf in
                        let reflPtr = reflBuf.baseAddress.unsafelyUnwrapped
                        func runWithPanels(_ panPtr: UnsafePointer<PSPOpenScreenPanel3D>?, _ panCnt: Int32) -> Bool {
                            if let validDetours {
                                return validDetours.withUnsafeBufferPointer { detBuf in
                                    psp_open_screen_cq_solve(
                                        &cfg, panPtr, panCnt,
                                        srcPtr, Int32(zCount),
                                        recPtr, Int32(mCount),
                                        detBuf.baseAddress,
                                        dirPtr, reflPtr,
                                        &resolvedAdv
                                    )
                                }
                            } else {
                                return psp_open_screen_cq_solve(
                                    &cfg, panPtr, panCnt,
                                    srcPtr, Int32(zCount),
                                    recPtr, Int32(mCount),
                                    nil,
                                    dirPtr, reflPtr,
                                    &resolvedAdv
                                )
                            }
                        }
                        if cPanels.isEmpty {
                            return runWithPanels(nil, 0)
                        } else {
                            return cPanels.withUnsafeBufferPointer { panBuf in
                                runWithPanels(panBuf.baseAddress, Int32(cPanels.count))
                            }
                        }
                    }
                }
            }
        }

        guard cpuOK else {
            throw BEM.Error.internalError
        }
        let sigmaOut = laplaceDamping ?? (1.5 * sampleRate / Float64(resolvedFIR))
        return OpenScreenCQResult(
            zoneCount: zCount,
            micCount: mCount,
            firLength: resolvedFIR,
            sampleRate: sampleRate,
            advanceSeconds: resolvedAdv,
            laplaceDamping: sigmaOut,
            hDirect: hDirOut,
            hReflect: hReflOut
        )
    }

    /// Synthesize causal, separated `(H_dir, H_refl)` FIR filters for an arbitrary 3D zero-thickness open screen mesh
    /// (`Geometry3D.Mesh` with outward/shadow normals `+n` and reflective inner faces `-n`) by extracting rectangular
    /// / equivalent `OpenScreenPanel3D`s and solving full-band Phase-Extracted 3D Panel CQ-BEM.
    public static func synthesizeOpenScreenCQ<Solver: BEM.SolverStrategy>(
        screen: Geometry3D.Mesh,
        sources: Array<BaffledVolumeSource3D>,
        receivers: Array<SIMD3<Float64>>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int = 512,
        speedOfSound: Float64 = 343.0,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        options: BEM.IndirectOptions = .init(formulation: .doubleLayer, normalOrientation: .outwardFromDomain),
        solver: Solver
    ) throws -> OpenScreenCQResult {
        var panels = extractPanels(from: screen)
        if options.normalOrientation == .intoDomain {
            for i in panels.indices {
                panels[i].tangentY = -panels[i].tangentY
                panels[i].normal = -panels[i].normal
            }
        }
        return try synthesizeOpenScreenCQ(
            panels: panels,
            sources: sources,
            receivers: receivers,
            sampleRate: sampleRate,
            firLength: firLength,
            speedOfSound: speedOfSound,
            advanceSeconds: advanceSeconds,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            solver: solver
        )
    }

    /// Lock-free, 100% RT-safe zero-latency dual-path partitioned MIMO convolver (`DSP.DualPathMIMOConvolver`,
    /// up to `64` zones × `32` mics, zero audio-thread allocations/locks/exclusivity checks) for separated
    /// `(H_dir, H_refl)` open-screen CQ-BEM FIRs with real-time `reflectivity` & `surfaceBrightness` modulation
    /// and clickless C1 raised-cosine crossfade when new FIRs are staged from a background solver thread.
    public final class OpenScreenConvolver: @unchecked Sendable {
        public static let maxZones: Int = MIMOConvolver.maxInputs
        public static let maxMics: Int = MIMOConvolver.maxOutputs

        public let convolver: DualPathMIMOConvolver
        public let zoneCount: Int
        public let micCount: Int
        public let sampleRate: Float64

        /// Map physical inner-screen `(reflectivity, surfaceBrightness)` to `DualPathMIMOConvolver`
        /// `(gain, shelfPole, highShelfGain)` parameters:
        /// - `surfaceBrightness == 0.0` (matte): 1-pole lowpass above `1.8 kHz` (`highShelfGain == 0`).
        /// - `0.0 < surfaceBrightness < 1.0`: smooth 1-pole high-shelf (`fc = 1.8 + 14.0 * b kHz`, `hf = b^2`).
        /// - `surfaceBrightness >= 1.0` (bright lacquer): flat full-bandwidth pass-through (`pole = 0`, `hf = 1`).
        @inlinable
        public static func auxiliaryParameters(
            reflectivity: Float64,
            surfaceBrightness: Float64,
            sampleRate: Float64
        ) -> (gain: Float64, shelfPole: Float64, highShelfGain: Float64) {
            let gain = reflectivity.isFinite ? min(max(reflectivity, 0.0), 1.5) : 0.0
            let b = surfaceBrightness.isFinite ? min(max(surfaceBrightness, 0.0), 1.0) : 0.85
            if b >= 1.0 {
                return (gain, 0.0, 1.0)
            }
            let fs = sampleRate.isFinite ? max(8_000.0, sampleRate) : 48_000.0
            let cutoffHz = 1_800.0 + 14_000.0 * b
            let pole = DualPathMIMOConvolver.shelfPole(cutoffHz: cutoffHz, sampleRate: fs)
            return (gain, pole, b * b)
        }

        public init?(result: OpenScreenCQResult,
                     reflectivity: Float64 = 1.0,
                     surfaceBrightness: Float64 = 0.85,
                     crossfadeSamples: Int = 256,
                     maxFIRLength: Int? = nil) {
            guard result.sampleRate.isFinite, result.sampleRate > 0 else { return nil }
            let resolvedMaxFIR = max(result.firLength, maxFIRLength ?? result.firLength)
            let slew = max(32, min(256, Int(round(0.004 * result.sampleRate))))
            let aux = Self.auxiliaryParameters(reflectivity: reflectivity,
                                               surfaceBrightness: surfaceBrightness,
                                               sampleRate: result.sampleRate)
            guard let dual = DualPathMIMOConvolver(
                inputCount: result.zoneCount,
                outputCount: result.micCount,
                directIRs: result.hDirect,
                auxiliaryIRs: result.hReflect,
                firLength: result.firLength,
                maxFIRLength: resolvedMaxFIR,
                crossfadeSamples: max(0, crossfadeSamples),
                slewSamples: slew,
                auxGain: aux.gain,
                auxShelfPole: aux.shelfPole,
                auxHighShelfGain: aux.highShelfGain
            ) else {
                return nil
            }
            self.convolver = dual
            self.zoneCount = result.zoneCount
            self.micCount = result.micCount
            self.sampleRate = result.sampleRate
        }

        /// Off-thread: stage newly synthesized `(H_dir, H_refl)` FIRs into inactive convolver slots and publish lock-freely.
        /// Audio thread picks up the new slots with shared FDL history continuity and C1 raised-cosine crossfade.
        @discardableResult
        public func stageUpdate(_ result: OpenScreenCQResult,
                                reflectivity: Float64,
                                surfaceBrightness: Float64) -> Bool {
            guard result.zoneCount == zoneCount, result.micCount == micCount else { return false }
            let ok = convolver.stage(directIRs: result.hDirect,
                                     auxiliaryIRs: result.hReflect,
                                     firLength: result.firLength)
            if ok {
                setSurfaceCharacter(reflectivity: reflectivity, surfaceBrightness: surfaceBrightness)
            }
            return ok
        }

        /// RT-safe: modulate inner-face reflection gain and high-frequency sheen lock-freely with zero latency.
        public func setSurfaceCharacter(reflectivity: Float64, surfaceBrightness: Float64) {
            let aux = Self.auxiliaryParameters(reflectivity: reflectivity,
                                               surfaceBrightness: surfaceBrightness,
                                               sampleRate: sampleRate)
            convolver.setAuxiliaryParameters(gain: aux.gain,
                                             shelfPole: aux.shelfPole,
                                             highShelfGain: aux.highShelfGain)
        }

        /// Reset internal delay lines & filter states (call only when transport is stopped).
        public func reset() {
            convolver.reset()
        }

        /// 100% RT-safe (zero allocations, zero locks, zero Swift Array exclusivity checks, arbitrary `frameCount`):
        /// Convolve interleaved `zoneVolumeAccelerations` (`[frameCount × zoneCount]`) into planar pressure
        /// `outputPlanar` (`[channelCount × stride]`).
        public func processBlock(zoneVolumeAccelerations: UnsafePointer<Float64>,
                                 outputPlanar: UnsafeMutablePointer<Float64>,
                                 channelCount: Int,
                                 stride: Int,
                                 frameCount: Int,
                                 accumulate: Bool = false) {
            let nCh = min(channelCount, micCount)
            guard nCh > 0, frameCount > 0, stride >= frameCount else { return }
            convolver.process(inputInterleaved: zoneVolumeAccelerations,
                              outputPlanar: outputPlanar,
                              outputChannels: nCh,
                              outputStride: stride,
                              frames: frameCount,
                              accumulate: accumulate)
        }
    }
}

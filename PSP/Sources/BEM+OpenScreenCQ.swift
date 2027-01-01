//
//  BEM+OpenScreenCQ.swift
//  MUTE — Instrument-Agnostic Finite-Baffle Volume-Acceleration Source, 3/4-Vertex Planar Patch
//         Extractor (`OpenScreenPatch3D` / `OpenScreenPanel3D`), Tolerance-Driven Full-Band
//         Phase-Extracted 3D CQ-BEM Synthesizer, and Lock-Free Dual-Path MIMO Convolver.
//
import Accelerate
import Acoustica
import Darwin
import Dispatch
import DSP
import Foundation
import Metal
import Numerics
import Synchronization
import simd

extension BEM {
    /// Instrument-agnostic SI volume-acceleration acoustic source (`Pa / (m^3/s^2)` = `kg/m^4`)
    /// with causal minimum-phase transition from a low-frequency dipole (`|k| * a_baffle << 1`)
    /// to a high-frequency monopole (`|k| * a_baffle >> 1`).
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

    /// Oriented 3D rectangular diffraction & reflection panel (backward-compatible).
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
            self.spanX = max(1e-6, spanX)
            self.spanY = max(1e-6, spanY)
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

    /// General planar 3-vertex (triangle) or 4-vertex (convex quad / trapezoid / S-curve lid facet / narrow louver)
    /// diffraction & reflection patch with zero aspect-ratio restriction and zero equivalent-rectangle distortion.
    /// `+normal` points toward the outer/shadow side; `-normal` is the inner reflective face.
    public struct OpenScreenPatch3D: Sendable, Hashable {
        public var v0: SIMD3<Float64>
        public var v1: SIMD3<Float64>
        public var v2: SIMD3<Float64>
        public var v3: SIMD3<Float64>
        public var normal: SIMD3<Float64>
        public var vertexCount: Int
        public var compliance: Float64
        public var innerGate: Float64

        public init(triangle v0: SIMD3<Float64>,
                    _ v1: SIMD3<Float64>,
                    _ v2: SIMD3<Float64>,
                    normal: SIMD3<Float64>? = nil,
                    compliance: Float64 = 0.0,
                    innerGate: Float64 = 1.0) {
            let cr = simd.cross(v1 - v0, v2 - v0)
            let crLen = simd.length(cr)
            let geomN = crLen > 1e-18 ? (cr / crLen) : SIMD3<Float64>(0, 0, 1)
            let resolvedN: SIMD3<Float64>
            if let normal, simd.length_squared(normal) > 1e-24 {
                let uN = simd.normalize(normal)
                resolvedN = (simd.dot(geomN, uN) >= 0.0) ? geomN : -geomN
            } else {
                resolvedN = geomN
            }
            if simd.dot(cr, resolvedN) >= 0.0 {
                self.v0 = v0; self.v1 = v1; self.v2 = v2; self.v3 = v2
            } else {
                self.v0 = v0; self.v1 = v2; self.v2 = v1; self.v3 = v1
            }
            self.normal = resolvedN
            self.vertexCount = 3
            self.compliance = max(0.0, compliance)
            self.innerGate = min(max(innerGate, 0.0), 1.0)
        }

        public init(quad v0: SIMD3<Float64>,
                    _ v1: SIMD3<Float64>,
                    _ v2: SIMD3<Float64>,
                    _ v3: SIMD3<Float64>,
                    normal: SIMD3<Float64>? = nil,
                    compliance: Float64 = 0.0,
                    innerGate: Float64 = 1.0) {
            let cr = simd.cross(v1 - v0, v2 - v0) + simd.cross(v2 - v0, v3 - v0)
            let crLen = simd.length(cr)
            let geomN = crLen > 1e-18 ? (cr / crLen) : SIMD3<Float64>(0, 0, 1)
            let resolvedN: SIMD3<Float64>
            if let normal, simd.length_squared(normal) > 1e-24 {
                let uN = simd.normalize(normal)
                resolvedN = (simd.dot(geomN, uN) >= 0.0) ? geomN : -geomN
            } else {
                resolvedN = geomN
            }
            if simd.dot(cr, resolvedN) >= 0.0 {
                self.v0 = v0; self.v1 = v1; self.v2 = v2; self.v3 = v3
            } else {
                self.v0 = v0; self.v1 = v3; self.v2 = v2; self.v3 = v1
            }
            self.normal = resolvedN
            self.vertexCount = 4
            self.compliance = max(0.0, compliance)
            self.innerGate = min(max(innerGate, 0.0), 1.0)
        }

        public init(panel: OpenScreenPanel3D) {
            var cp = panel.cPanel
            let patch = psp_open_screen_patch_from_panel(&cp)
            self.v0 = patch.v0
            self.v1 = patch.v1
            self.v2 = patch.v2
            self.v3 = patch.v3
            self.normal = patch.normal
            self.vertexCount = Int(patch.vertex_count)
            self.compliance = patch.compliance
            self.innerGate = patch.inner_gate
        }

        /// Exact area-weighted centroid of this 3- or 4-vertex patch [m].
        public var centroid: SIMD3<Float64> {
            if vertexCount == 3 {
                return (v0 + v1 + v2) / 3.0
            }
            let a0 = 0.5 * simd.length(simd.cross(v1 - v0, v2 - v0))
            let a1 = 0.5 * simd.length(simd.cross(v2 - v0, v3 - v0))
            let tot = a0 + a1
            guard tot > 1e-18 else { return 0.25 * (v0 + v1 + v2 + v3) }
            return (a0 * (v0 + v1 + v2) + a1 * (v0 + v2 + v3)) / (3.0 * tot)
        }

        /// Exact planar surface area [m²].
        public var area: Float64 {
            if vertexCount == 3 {
                return 0.5 * abs(simd.dot(simd.cross(v1 - v0, v2 - v0), normal))
            }
            let a0 = 0.5 * simd.dot(simd.cross(v1 - v0, v2 - v0), normal)
            let a1 = 0.5 * simd.dot(simd.cross(v2 - v0, v3 - v0), normal)
            return abs(a0 + a1)
        }

        /// Flip normal orientation (`+normal <-> -normal`) while preserving CCW winding around `+normal`.
        public mutating func flipOrientation() {
            normal = -normal
            if vertexCount == 3 {
                swap(&v1, &v2)
                v3 = v2
            } else {
                swap(&v1, &v3)
            }
        }

        @usableFromInline
        internal var cPatch: PSPOpenScreenPatch3D {
            PSPOpenScreenPatch3D(
                v0: v0,
                v1: v1,
                v2: v2,
                v3: (vertexCount == 3) ? v2 : v3,
                normal: normal,
                vertex_count: Int32(vertexCount == 3 ? 3 : 4),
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

    /// Reusable multi-frequency open-screen / closed-boundary BEM workspace.
    public final class PreparedBoundary3D<Solver: BEM.SolverStrategy>: @unchecked Sendable {
        public let mesh: Geometry3D.Mesh
        private var indirectInstance: BEM.Indirect3D<Solver>?
        private var directInstance: BEM.Direct3D<Solver>?
        internal let solverTemplate: Solver
        internal let sweepMetalEngine = Mutex<MetalBEM3DEngine?>(nil)

        public init(mesh: Geometry3D.Mesh, solver: Solver) {
            self.mesh = mesh
            self.solverTemplate = solver
        }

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

    /// Result of a multi-frequency Laplace-shifted CQ-BEM synthesis on an arbitrary 3D open screen.
    public struct OpenScreenCQResult: Sendable {
        public let zoneCount: Int
        public let micCount: Int
        public let firLength: Int
        public let sampleRate: Float64
        public let advanceSeconds: Float64
        public let laplaceDamping: Float64
        public let hDirect: Array<Float64>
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

    @inlinable
    public static func recommendedOpenScreenFIRLength(sampleRate: Float64) -> Int {
        Int(psp_open_screen_cq_recommended_fir_length(sampleRate))
    }

    /// Extract exact 3-vertex (triangle) and 4-vertex (convex quad / trapezoid / S-curve boundary facet)
    /// `OpenScreenPatch3D` elements from any `Geometry3D.Mesh`, preserving true non-rectangular boundary shapes
    /// and optionally subdividing only elements whose span exceeds `maxSpan`.
    public static func extractPatches(
        from mesh: Geometry3D.Mesh,
        maxSpan: Float64? = nil,
        coplanarCosineThreshold: Float64 = 0.9999,
        compliance: Float64 = 0.0,
        innerGate: Float64 = 1.0
    ) -> Array<OpenScreenPatch3D> {
        let tris = mesh.triangles
        let nTris = tris.count
        guard nTris > 0 else { return [] }

        @inline(__always)
        func sameVertex(_ a: SIMD3<Float64>, _ b: SIMD3<Float64>) -> Bool {
            simd.length_squared(a - b) <= 1e-18
        }

        var rawPatches: Array<OpenScreenPatch3D> = []
        rawPatches.reserveCapacity((nTris + 1) / 2)

        var idx = 0
        while idx < nTris {
            let t0 = tris[idx]
            let cr0 = simd.cross(t0.v1 - t0.v0, t0.v2 - t0.v0)
            let doubleArea0 = simd.length(cr0)
            guard doubleArea0 > 1e-14 else {
                idx += 1
                continue
            }
            let n0 = cr0 / doubleArea0
            let verts0 = [t0.v0, t0.v1, t0.v2]

            if idx + 1 < nTris {
                let t1 = tris[idx + 1]
                let cr1 = simd.cross(t1.v1 - t1.v0, t1.v2 - t1.v0)
                let doubleArea1 = simd.length(cr1)
                if doubleArea1 > 1e-14 {
                    let n1 = cr1 / doubleArea1
                    if simd.dot(n0, n1) >= coplanarCosineThreshold {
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
                            let nAvg = simd.normalize(doubleArea0 * n0 + doubleArea1 * n1)
                            let diagVec = s1 - s0
                            let diagPerp = simd.cross(nAvg, diagVec)

                            if simd.length_squared(diagPerp) > 1e-18,
                               simd.dot(u0 - s0, diagPerp) * simd.dot(u1 - s0, diagPerp) < -1e-18 {
                                if simd.dot(simd.cross(u0 - s0, s1 - u0), nAvg) < 0.0 {
                                    swap(&u0, &u1)
                                }
                                // Ensure all 4 interior corners are strictly convex before coalescing
                                let c = [s0, u0, s1, u1]
                                var isConvex = true
                                for m in 0..<4 {
                                    let ePrev = c[m] - c[(m + 3) % 4]
                                    let eNext = c[(m + 1) % 4] - c[m]
                                    if simd.dot(simd.cross(ePrev, eNext), nAvg) <= 1e-16 {
                                        isConvex = false
                                        break
                                    }
                                }
                                if isConvex {
                                    rawPatches.append(OpenScreenPatch3D(
                                        quad: s0, u0, s1, u1,
                                        normal: nAvg,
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
            }

            rawPatches.append(OpenScreenPatch3D(
                triangle: t0.v0, t0.v1, t0.v2,
                normal: n0,
                compliance: compliance,
                innerGate: innerGate
            ))
            idx += 1
        }

        guard let limit = maxSpan, limit.isFinite, limit > 1e-4 else {
            return rawPatches
        }

        var refined: Array<OpenScreenPatch3D> = []
        refined.reserveCapacity(rawPatches.count)

        func emitSubdivided(_ patch: OpenScreenPatch3D) {
            if patch.vertexCount == 4 {
                let lu = max(simd.length(patch.v1 - patch.v0), simd.length(patch.v2 - patch.v3))
                let lv = max(simd.length(patch.v3 - patch.v0), simd.length(patch.v2 - patch.v1))
                let nu = max(1, Int(ceil(lu / limit)))
                let nv = max(1, Int(ceil(lv / limit)))
                guard nu > 1 || nv > 1 else {
                    refined.append(patch)
                    return
                }
                @inline(__always)
                func bilerp(_ s: Float64, _ t: Float64) -> SIMD3<Float64> {
                    let b0 = simd.mix(patch.v0, patch.v1, t: SIMD3(repeating: s))
                    let b1 = simd.mix(patch.v3, patch.v2, t: SIMD3(repeating: s))
                    return simd.mix(b0, b1, t: SIMD3(repeating: t))
                }
                for iv in 0..<nv {
                    let t0 = Float64(iv) / Float64(nv)
                    let t1 = Float64(iv + 1) / Float64(nv)
                    for iu in 0..<nu {
                        let s0 = Float64(iu) / Float64(nu)
                        let s1 = Float64(iu + 1) / Float64(nu)
                        refined.append(OpenScreenPatch3D(
                            quad: bilerp(s0, t0), bilerp(s1, t0), bilerp(s1, t1), bilerp(s0, t1),
                            normal: patch.normal,
                            compliance: patch.compliance,
                            innerGate: patch.innerGate
                        ))
                    }
                }
            } else {
                let l01 = simd.length(patch.v1 - patch.v0)
                let l12 = simd.length(patch.v2 - patch.v1)
                let l20 = simd.length(patch.v0 - patch.v2)
                let lMax = max(l01, max(l12, l20))
                guard lMax > limit else {
                    refined.append(patch)
                    return
                }
                if l01 >= l12 && l01 >= l20 {
                    let mid = 0.5 * (patch.v0 + patch.v1)
                    emitSubdivided(OpenScreenPatch3D(triangle: patch.v0, mid, patch.v2, normal: patch.normal,
                                                     compliance: patch.compliance, innerGate: patch.innerGate))
                    emitSubdivided(OpenScreenPatch3D(triangle: mid, patch.v1, patch.v2, normal: patch.normal,
                                                     compliance: patch.compliance, innerGate: patch.innerGate))
                } else if l12 >= l20 {
                    let mid = 0.5 * (patch.v1 + patch.v2)
                    emitSubdivided(OpenScreenPatch3D(triangle: patch.v0, patch.v1, mid, normal: patch.normal,
                                                     compliance: patch.compliance, innerGate: patch.innerGate))
                    emitSubdivided(OpenScreenPatch3D(triangle: patch.v0, mid, patch.v2, normal: patch.normal,
                                                     compliance: patch.compliance, innerGate: patch.innerGate))
                } else {
                    let mid = 0.5 * (patch.v2 + patch.v0)
                    emitSubdivided(OpenScreenPatch3D(triangle: patch.v0, patch.v1, mid, normal: patch.normal,
                                                     compliance: patch.compliance, innerGate: patch.innerGate))
                    emitSubdivided(OpenScreenPatch3D(triangle: mid, patch.v1, patch.v2, normal: patch.normal,
                                                     compliance: patch.compliance, innerGate: patch.innerGate))
                }
            }
        }

        for p in rawPatches {
            emitSubdivided(p)
        }
        return refined
    }

    /// Backward-compatible rectangular panel extractor (`Geometry3D.Mesh` -> `[OpenScreenPanel3D]`).
    public static func extractPanels(
        from mesh: Geometry3D.Mesh,
        compliance: Float64 = 0.0,
        innerGate: Float64 = 1.0
    ) -> Array<OpenScreenPanel3D> {
        let patches = extractPatches(from: mesh, compliance: compliance, innerGate: innerGate)
        return patches.map { p in
            let n = p.normal
            let c = p.centroid
            let area = max(1e-12, p.area)
            let edge = (p.vertexCount == 3)
                ? (p.v1 - p.v0)
                : (0.5 * ((p.v1 - p.v0) + (p.v2 - p.v3)))
            let proj = edge - simd.dot(edge, n) * n
            let spanX = max(1e-6, simd.length(proj))
            let tx = proj / spanX
            let ty = simd.cross(n, tx)
            let spanY = max(1e-6, area / spanX)
            return OpenScreenPanel3D(
                center: c,
                tangentX: tx,
                tangentY: ty,
                normal: n,
                spanX: spanX,
                spanY: spanY,
                compliance: p.compliance,
                innerGate: p.innerGate
            )
        }
    }

    /// Evaluate the exact phase-extracted hypersingular BEM system `(matrix, rhs)` (`matrix` column-major `N × N`)
    /// at arbitrary complex wavenumber `wavenumber = k_real - i * k_imag_neg` (`k_real >= 0, k_imag_neg >= 0`).
    public static func evaluateOpenScreenPatchSystem(
        patches: Array<OpenScreenPatch3D>,
        source: SIMD3<Float64>,
        wavenumber: Complex128,
        airDensity: Float64 = 1.204,
        quadratureTolerance: Float64 = 1e-6
    ) throws -> (matrix: Array<Complex128>, rhs: Array<Complex128>) {
        BEM.installKSPHooks()
        let n = patches.count
        guard n > 0 else { return ([], []) }
        let cPatches = patches.map(\.cPatch)
        let kc = DSPDoubleComplex(real: wavenumber.real, imag: wavenumber.imag)
        var mat = Array<Complex128>(repeating: .zero, count: n * n)
        var rhs = Array<Complex128>(repeating: .zero, count: n)
        let ok = cPatches.withUnsafeBufferPointer { pBuf in
            mat.withUnsafeMutableBufferPointer { mBuf in
                rhs.withUnsafeMutableBufferPointer { rBuf in
                    mBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: n * n) { mC in
                        rBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: n) { rC in
                            psp_open_screen_cq_evaluate_patch_system(
                                pBuf.baseAddress!, Int32(n),
                                source, airDensity, kc, quadratureTolerance,
                                mC, rC
                            )
                        }
                    }
                }
            }
        }
        guard ok else { throw BEM.Error.internalError }
        return (mat, rhs)
    }

    /// Synthesize full-band (`0 .. fs/2`) causal separated `(H_dir, H_refl)` FIRs from general 3/4-vertex planar patches.
    public static func synthesizeOpenScreenCQ<Solver: BEM.SolverStrategy>(
        patches: Array<OpenScreenPatch3D>,
        sources: Array<BaffledVolumeSource3D>,
        receivers: Array<SIMD3<Float64>>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int? = nil,
        speedOfSound: Float64 = 343.0,
        airDensity: Float64? = nil,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        quadratureTolerance: Float64 = 1e-6,
        maxNearWavenumber: Float64? = nil,
        radiationQuadratureOrder: Int = 5,
        cqBDF2Oversample: Int = 32,
        baffleCutoffRadPerSec: Float64? = nil,
        rimDetours: Array<Float64>? = nil,
        enclosure: OpenScreenEnclosureTransfer? = nil,
        solver: Solver,
        cache: OpenScreenCQCache? = nil
    ) throws -> OpenScreenCQResult {
        precondition(!sources.isEmpty && !receivers.isEmpty)
        let key = OpenScreenSolvedDensities.makeKey(
            patches: patches,
            panels: [],
            sources: sources,
            sampleRate: sampleRate,
            firLength: firLength,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            speedOfSound: speedOfSound,
            airDensity: airDensity,
            quadratureTolerance: quadratureTolerance,
            maxNearWavenumber: maxNearWavenumber,
            cqBDF2Oversample: cqBDF2Oversample
        )
        return try synthesizeWithKey(
            key: key,
            receivers: receivers,
            advanceSeconds: advanceSeconds,
            baffleCutoffRadPerSec: baffleCutoffRadPerSec,
            rimDetours: rimDetours,
            enclosure: enclosure,
            radiationQuadratureOrder: radiationQuadratureOrder,
            solver: solver,
            cache: cache
        )
    }

    /// Synthesize full-band (`0 .. fs/2`) causal separated `(H_dir, H_refl)` FIRs from oriented rectangular 3D panels.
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
        quadratureTolerance: Float64 = 1e-6,
        maxNearWavenumber: Float64? = nil,
        radiationQuadratureOrder: Int = 5,
        cqBDF2Oversample: Int = 32,
        baffleCutoffRadPerSec: Float64? = nil,
        rimDetours: Array<Float64>? = nil,
        enclosure: OpenScreenEnclosureTransfer? = nil,
        solver: Solver,
        cache: OpenScreenCQCache? = nil
    ) throws -> OpenScreenCQResult {
        precondition(!sources.isEmpty && !receivers.isEmpty)
        let key = OpenScreenSolvedDensities.makeKey(
            patches: panels.map(OpenScreenPatch3D.init(panel:)),
            panels: panels,
            sources: sources,
            sampleRate: sampleRate,
            firLength: firLength,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            speedOfSound: speedOfSound,
            airDensity: airDensity,
            quadratureTolerance: quadratureTolerance,
            maxNearWavenumber: maxNearWavenumber,
            cqBDF2Oversample: cqBDF2Oversample
        )
        return try synthesizeWithKey(
            key: key,
            receivers: receivers,
            advanceSeconds: advanceSeconds,
            baffleCutoffRadPerSec: baffleCutoffRadPerSec,
            rimDetours: rimDetours,
            enclosure: enclosure,
            radiationQuadratureOrder: radiationQuadratureOrder,
            solver: solver,
            cache: cache
        )
    }

    /// Synthesize causal, separated `(H_dir, H_refl)` FIR filters for an arbitrary 3D zero-thickness open screen mesh
    /// (including curved S-rim lids, trapezoidal facets, triangles, and high-aspect-ratio louver slats) using exact
    /// 3/4-vertex `OpenScreenPatch3D` extraction with optional `maxPatchSpan` mesh subdivision.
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
        maxPatchSpan: Float64? = nil,
        quadratureTolerance: Float64 = 1e-6,
        maxNearWavenumber: Float64? = nil,
        radiationQuadratureOrder: Int = 5,
        cqBDF2Oversample: Int = 32,
        options: BEM.IndirectOptions = .init(formulation: .doubleLayer, normalOrientation: .outwardFromDomain),
        solver: Solver,
        cache: OpenScreenCQCache? = nil
    ) throws -> OpenScreenCQResult {
        var patches = extractPatches(from: screen, maxSpan: maxPatchSpan)
        if options.normalOrientation == .intoDomain {
            for i in patches.indices {
                patches[i].flipOrientation()
            }
        }
        return try synthesizeOpenScreenCQ(
            patches: patches,
            sources: sources,
            receivers: receivers,
            sampleRate: sampleRate,
            firLength: firLength,
            speedOfSound: speedOfSound,
            advanceSeconds: advanceSeconds,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            quadratureTolerance: quadratureTolerance,
            maxNearWavenumber: maxNearWavenumber,
            radiationQuadratureOrder: radiationQuadratureOrder,
            cqBDF2Oversample: cqBDF2Oversample,
            solver: solver,
            cache: cache
        )
    }

    /// Synthesize full-band (`0 .. fs/2`) causal separated `(H_dir, H_refl)` FIRs from general 3/4-vertex planar patches
    /// for 1st-order directional `GA.Transducer3D` microphones (`G(θ) = (1 - p) + p cos(θ)`).
    public static func synthesizeOpenScreenCQ<Solver: BEM.SolverStrategy>(
        patches: Array<OpenScreenPatch3D>,
        sources: Array<BaffledVolumeSource3D>,
        receivers: Array<GA.Transducer3D>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int? = nil,
        speedOfSound: Float64 = 343.0,
        airDensity: Float64? = nil,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        quadratureTolerance: Float64 = 1e-6,
        maxNearWavenumber: Float64? = nil,
        radiationQuadratureOrder: Int = 5,
        cqBDF2Oversample: Int = 32,
        baffleCutoffRadPerSec: Float64? = nil,
        rimDetours: Array<Float64>? = nil,
        enclosure: OpenScreenEnclosureTransfer? = nil,
        solver: Solver,
        cache: OpenScreenCQCache? = nil
    ) throws -> OpenScreenCQResult {
        precondition(!sources.isEmpty && !receivers.isEmpty)
        let key = OpenScreenSolvedDensities.makeKey(
            patches: patches,
            panels: [],
            sources: sources,
            sampleRate: sampleRate,
            firLength: firLength,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            speedOfSound: speedOfSound,
            airDensity: airDensity,
            quadratureTolerance: quadratureTolerance,
            maxNearWavenumber: maxNearWavenumber,
            cqBDF2Oversample: cqBDF2Oversample
        )
        return try synthesizeWithKey(
            key: key,
            directionalReceivers: receivers,
            advanceSeconds: advanceSeconds,
            baffleCutoffRadPerSec: baffleCutoffRadPerSec,
            rimDetours: rimDetours,
            enclosure: enclosure,
            radiationQuadratureOrder: radiationQuadratureOrder,
            solver: solver,
            cache: cache
        )
    }

    /// Synthesize full-band (`0 .. fs/2`) causal separated `(H_dir, H_refl)` FIRs from oriented rectangular 3D panels
    /// for 1st-order directional `GA.Transducer3D` microphones (`G(θ) = (1 - p) + p cos(θ)`).
    public static func synthesizeOpenScreenCQ<Solver: BEM.SolverStrategy>(
        panels: Array<OpenScreenPanel3D>,
        sources: Array<BaffledVolumeSource3D>,
        receivers: Array<GA.Transducer3D>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int? = nil,
        speedOfSound: Float64 = 343.0,
        airDensity: Float64? = nil,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        quadratureTolerance: Float64 = 1e-6,
        maxNearWavenumber: Float64? = nil,
        radiationQuadratureOrder: Int = 5,
        cqBDF2Oversample: Int = 32,
        baffleCutoffRadPerSec: Float64? = nil,
        rimDetours: Array<Float64>? = nil,
        enclosure: OpenScreenEnclosureTransfer? = nil,
        solver: Solver,
        cache: OpenScreenCQCache? = nil
    ) throws -> OpenScreenCQResult {
        precondition(!sources.isEmpty && !receivers.isEmpty)
        let key = OpenScreenSolvedDensities.makeKey(
            patches: panels.map(OpenScreenPatch3D.init(panel:)),
            panels: panels,
            sources: sources,
            sampleRate: sampleRate,
            firLength: firLength,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            speedOfSound: speedOfSound,
            airDensity: airDensity,
            quadratureTolerance: quadratureTolerance,
            maxNearWavenumber: maxNearWavenumber,
            cqBDF2Oversample: cqBDF2Oversample
        )
        return try synthesizeWithKey(
            key: key,
            directionalReceivers: receivers,
            advanceSeconds: advanceSeconds,
            baffleCutoffRadPerSec: baffleCutoffRadPerSec,
            rimDetours: rimDetours,
            enclosure: enclosure,
            radiationQuadratureOrder: radiationQuadratureOrder,
            solver: solver,
            cache: cache
        )
    }

    /// Synthesize causal, separated `(H_dir, H_refl)` FIR filters for an arbitrary 3D zero-thickness open screen mesh
    /// for 1st-order directional `GA.Transducer3D` microphones (`G(θ) = (1 - p) + p cos(θ)`).
    public static func synthesizeOpenScreenCQ<Solver: BEM.SolverStrategy>(
        screen: Geometry3D.Mesh,
        sources: Array<BaffledVolumeSource3D>,
        receivers: Array<GA.Transducer3D>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int = 512,
        speedOfSound: Float64 = 343.0,
        advanceSeconds: Float64? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        maxPatchSpan: Float64? = nil,
        quadratureTolerance: Float64 = 1e-6,
        maxNearWavenumber: Float64? = nil,
        radiationQuadratureOrder: Int = 5,
        cqBDF2Oversample: Int = 32,
        options: BEM.IndirectOptions = .init(formulation: .doubleLayer, normalOrientation: .outwardFromDomain),
        solver: Solver,
        cache: OpenScreenCQCache? = nil
    ) throws -> OpenScreenCQResult {
        var patches = extractPatches(from: screen, maxSpan: maxPatchSpan)
        if options.normalOrientation == .intoDomain {
            for i in patches.indices {
                patches[i].flipOrientation()
            }
        }
        return try synthesizeOpenScreenCQ(
            patches: patches,
            sources: sources,
            receivers: receivers,
            sampleRate: sampleRate,
            firLength: firLength,
            speedOfSound: speedOfSound,
            advanceSeconds: advanceSeconds,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            quadratureTolerance: quadratureTolerance,
            maxNearWavenumber: maxNearWavenumber,
            radiationQuadratureOrder: radiationQuadratureOrder,
            cqBDF2Oversample: cqBDF2Oversample,
            solver: solver,
            cache: cache
        )
    }

    /// Lock-free, 100% RT-safe zero-latency dual-path partitioned MIMO convolver (`DSP.DualPathMIMOConvolver`).
    public final class OpenScreenConvolver: @unchecked Sendable {
        public static let maxZones: Int = MIMOConvolver.maxInputs
        public static let maxMics: Int = MIMOConvolver.maxOutputs

        public let convolver: DualPathMIMOConvolver
        public let zoneCount: Int
        public let micCount: Int
        public let sampleRate: Float64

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

        public func setSurfaceCharacter(reflectivity: Float64, surfaceBrightness: Float64) {
            let aux = Self.auxiliaryParameters(reflectivity: reflectivity,
                                               surfaceBrightness: surfaceBrightness,
                                               sampleRate: sampleRate)
            convolver.setAuxiliaryParameters(gain: aux.gain,
                                             shelfPole: aux.shelfPole,
                                             highShelfGain: aux.highShelfGain)
        }

        public func reset() {
            convolver.reset()
        }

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

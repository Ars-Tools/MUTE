//
//  FEM+FlatShell3D.swift
//  MUTE — 6-DOF/Node 3D Flat Shell / Folded-Plate Structural FEM (`FEM.FlatShell3D`)
//         Combines local orthotropic DKT flexural bending + orthotropic CST plane-stress membrane +
//         Hughes–Brezzi continuum-vorticity drilling stabilization, transformed to global 3D DOFs
//         `[u_x, u_y, u_z, θ_x, θ_y, θ_z]` with embedded 3D beam stiffeners, elastic supports,
//         2-port normal/slope pins, radiation zones, and direct `ModalPortBank` / `VibroAcousticBody` bridges.
//
import Accelerate
import Darwin
import Foundation
import simd

extension FEM {
    /// Instrument-agnostic 6-DOF/node 3D flat shell / folded-plate structural modal FEM solver.
    ///
    /// Global nodal DOFs per vertex `i`: `[u_x, u_y, u_z, θ_x, θ_y, θ_z]` (right-handed infinitesimal rotations).
    /// Supports corner-coupled 3D wooden resonator boxes (top plate with soundhole cutout, back plate with
    /// wah-wah cutouts, and 4 mitered side walls sharing corner vertices along all 12 edges).
    public struct FlatShell3D: Sendable {
        /// Orthotropic material, thickness, and principal grain orientation for a shell triangle.
        public struct MaterialSpec: Sendable, Equatable {
            public var thickness: Float64
            public var youngsModulusX: Float64
            public var youngsModulusY: Float64
            public var shearModulusXY: Float64
            public var poissonXY: Float64
            public var density: Float64
            public var lossFactor: Float64
            /// Reference 3D wood-grain axis projected onto each triangle's tangent plane to define local `e₁`.
            /// When `nil` or parallel to the triangle normal, falls back to the triangle's first edge `v₁ - v₀`.
            public var grainDirection: SIMD3<Float64>?
            /// Optional in-plane rotation [rad] applied to `e₁` around the triangle outward normal `n`.
            public var grainAngleRadians: Float64

            @inlinable
            public init(
                thickness: Float64,
                youngsModulusX: Float64,
                youngsModulusY: Float64? = nil,
                shearModulusXY: Float64? = nil,
                poissonXY: Float64 = 0.30,
                density: Float64,
                lossFactor: Float64 = 0.008,
                grainDirection: SIMD3<Float64>? = nil,
                grainAngleRadians: Float64 = 0.0
            ) {
                let ex = max(1.0, youngsModulusX)
                let ey = max(1.0, youngsModulusY ?? ex)
                let nu = simd_clamp(poissonXY, 0.0, 0.495)
                let gDefault = (ex * ey).squareRoot() / (2.0 * (1.0 + nu))
                self.thickness = max(1e-6, thickness)
                self.youngsModulusX = ex
                self.youngsModulusY = ey
                self.shearModulusXY = max(1.0, shearModulusXY ?? gDefault)
                self.poissonXY = nu
                self.density = max(1e-3, density)
                self.lossFactor = max(0.0, lossFactor)
                self.grainDirection = grainDirection
                self.grainAngleRadians = grainAngleRadians
            }

            @inlinable
            public static func isotropic(
                thickness: Float64,
                youngsModulus: Float64,
                poissonRatio: Float64 = 0.30,
                density: Float64,
                lossFactor: Float64 = 0.005
            ) -> Self {
                Self(
                    thickness: thickness,
                    youngsModulusX: youngsModulus,
                    youngsModulusY: youngsModulus,
                    shearModulusXY: youngsModulus / (2.0 * (1.0 + poissonRatio)),
                    poissonXY: poissonRatio,
                    density: density,
                    lossFactor: lossFactor
                )
            }
        }

        /// Per-vertex 3D structural boundary condition.
        public enum VertexBC: Sendable, Equatable {
            case free
            /// Fix translations `(u_x, u_y, u_z) = 0`; rotations `(θ_x, θ_y, θ_z)` remain free.
            case pinned
            /// Fix all 6 DOFs `(u_x, u_y, u_z, θ_x, θ_y, θ_z) = 0`.
            case clamped
            /// Elastic 3D translational spring `k_t` [N/m] and rotational spring `k_r` [N·m/rad]
            /// (`.infinity` rigidly fixes the corresponding triplet).
            case elastic(translationalStiffness: Float64, rotationalStiffness: Float64 = 0.0)
        }

        /// Embedded 1D Euler–Bernoulli + Saint-Venant beam stiffener lying on a shell face
        /// (e.g., maple bridge bar or steel pressure bar on a kalimba top plate).
        public struct Stiffener3D: Sendable {
            public var points: Array<SIMD3<Float64>>
            /// Outward normal of the host face used to disambiguate triangles near corners (`.zero` matches any face).
            public var normal: SIMD3<Float64>
            public var flexuralEI: Array<Float64>
            public var torsionalGJ: Array<Float64>
            public var linearMass: Array<Float64>
            public var rotaryInertia: Array<Float64>
            public var uniformEI: Float64
            public var uniformGJ: Float64
            public var uniformLinearMass: Float64
            public var uniformRotaryInertia: Float64

            public init(
                points: Array<SIMD3<Float64>>,
                normal: SIMD3<Float64> = .zero,
                uniformEI: Float64 = 0.0,
                uniformGJ: Float64 = 0.0,
                uniformLinearMass: Float64 = 0.0,
                uniformRotaryInertia: Float64 = 0.0,
                flexuralEI: Array<Float64> = [],
                torsionalGJ: Array<Float64> = [],
                linearMass: Array<Float64> = [],
                rotaryInertia: Array<Float64> = []
            ) {
                self.points = points
                let nLen = simd.length(normal)
                self.normal = nLen > 1e-12 ? (normal / nLen) : .zero
                self.uniformEI = max(0.0, uniformEI)
                self.uniformGJ = max(0.0, uniformGJ)
                self.uniformLinearMass = max(0.0, uniformLinearMass)
                self.uniformRotaryInertia = max(0.0, uniformRotaryInertia)
                self.flexuralEI = flexuralEI
                self.torsionalGJ = torsionalGJ
                self.linearMass = linearMass
                self.rotaryInertia = rotaryInertia
            }

            public init(
                start: SIMD3<Float64>,
                end: SIMD3<Float64>,
                normal: SIMD3<Float64> = .zero,
                flexuralEI: Float64 = 0.0,
                torsionalGJ: Float64 = 0.0,
                massPerLength: Float64 = 0.0,
                rotaryInertiaPerLength: Float64 = 0.0
            ) {
                self.init(
                    points: [start, end],
                    normal: normal,
                    uniformEI: flexuralEI,
                    uniformGJ: torsionalGJ,
                    uniformLinearMass: massPerLength,
                    uniformRotaryInertia: rotaryInertiaPerLength
                )
            }
        }

        /// 3D drive/observation pin with position [m], outward normal, and tangent slope direction.
        public struct Pin3D: Sendable, Hashable {
            public var position: SIMD3<Float64>
            public var normal: SIMD3<Float64>
            public var slopeDirection: SIMD3<Float64>

            @inlinable
            public init(
                position: SIMD3<Float64>,
                normal: SIMD3<Float64> = SIMD3(0, 0, 1),
                slopeDirection: SIMD3<Float64> = SIMD3(0, 1, 0)
            ) {
                self.position = position
                let nLen = simd.length(normal)
                self.normal = nLen > 1e-12 ? (normal / nLen) : SIMD3(0, 0, 1)
                let sProj = slopeDirection - simd.dot(slopeDirection, self.normal) * self.normal
                let sLen = simd.length(sProj)
                if sLen > 1e-12 {
                    self.slopeDirection = sProj / sLen
                } else {
                    let rawLen = simd.length(slopeDirection)
                    self.slopeDirection = rawLen > 1e-12 ? (slopeDirection / rawLen) : SIMD3(0, 1, 0)
                }
            }
        }

        internal struct TriangleFrame: Sendable {
            let e1: SIMD3<Float64>
            let e2: SIMD3<Float64>
            let n: SIMD3<Float64>
            let p0: SIMD2<Float64>
            let p1: SIMD2<Float64>
            let p2: SIMD2<Float64>
            let area: Float64
            let centroid: SIMD3<Float64>
            let grad: (SIMD2<Float64>, SIMD2<Float64>, SIMD2<Float64>)
        }

        // MARK: - Solved Properties

        public let vertices: Array<SIMD3<Float64>>
        public let triangles: Array<SIMD3<UInt32>>
        public let faceTags: Array<Int>
        public let totalArea: Float64
        public let dofCount: Int
        public let modeCount: Int
        public let rigidBodyModeCount: Int
        public let zoneCount: Int
        public let solveStatus: FEM.EigenStatus
        public let maxCertificateResidual: Float64

        public let eigenfrequenciesHz: Array<Float64>
        public let omega: Array<Float64>
        public let sigma: Array<Float64>

        public let pins: Array<Pin3D>
        /// `[pins.count * modeCount]` row-major mass-normalized normal displacement `n · u_m(x_p)` `[1/√kg]`.
        public let pinToMode: Array<Float64>
        /// `[pins.count * modeCount]` row-major mass-normalized directional slope `∂(n · u_m)/∂s` `[1/(m·√kg)]`.
        public let slopeToMode: Array<Float64>

        /// `[zoneCount * modeCount]` row-major outward normal zone area integral `∫_{Z} (n_e · u_m) dS` `[m²/√kg]`.
        public let modeToZoneArea: Array<Float64>
        public let zoneCenters: Array<SIMD3<Float64>>

        /// Per-triangle geometry & centroid normal displacement `[triangleCount * modeCount]` row-major `[1/√kg]`
        /// for exact 3D interior cavity coupling `C_sa` across all box walls.
        public let triangleAreas: Array<Float64>
        public let triangleCentroids: Array<SIMD3<Float64>>
        public let triangleNormals: Array<SIMD3<Float64>>
        public let triangleNormalDisplacement: Array<Float64>

        /// Full global nodal eigenvectors `[6 * vertices.count * modeCount]` column-major (`mode * (6 * nv) + 6 * v + d`).
        public let nodalDOFs: Array<Float64>

        internal let frames: Array<TriangleFrame>

        // MARK: - Initializer

        /// Assemble and solve a 6-DOF/node 3D flat shell / folded-plate eigenproblem.
        ///
        /// - Parameters:
        ///   - vertices: 3D vertex coordinates [m].
        ///   - triangles: Triangle vertex index triples `(i0, i1, i2)` (CCW about outward normal `n`).
        ///   - faceTags: Optional per-triangle face tag array (defaults to `0` for all triangles).
        ///   - materialForTriangle: Closure `(triangleIndex, faceTag) -> MaterialSpec` providing thickness,
        ///     orthotropic moduli, density, loss factor, and grain axis per triangle.
        ///   - boundaryCondition: Per-vertex closure `(vertexIndex, position) -> VertexBC`.
        ///   - stiffeners: Optional 1D embedded 3D beam stiffeners (e.g., bridge bar, pressure bar).
        ///   - pins: 3D drive/observation pins exporting both `pinToMode` and `slopeToMode`.
        ///   - zoneCount: Number of acoustic radiation zones (`>= 1`).
        ///   - zoneTagForTriangle: Optional closure `(triangleIndex) -> Int?` returning `0..<zoneCount` or `nil`
        ///     (when `nil`, all triangles default to zone `0`).
        ///   - drillingAlpha: Hughes–Brezzi continuum-vorticity drilling stabilization parameter (default `1e-3`).
        ///   - rayleighAlpha: Optional mass-proportional Rayleigh damping `[1/s]`.
        ///   - rayleighBeta: Optional stiffness-proportional Rayleigh damping `[s]`.
        ///   - maxModes: Maximum elastic eigenmodes to retain.
        ///   - maxModalFreqHz: Upper modal cutoff frequency [Hz].
        ///   - minElasticFreqHz: Rigid-body mode filter threshold [Hz].
        public init?(
            vertices: Array<SIMD3<Float64>>,
            triangles: Array<SIMD3<UInt32>>,
            faceTags: Array<Int> = [],
            materialForTriangle: (Int, Int) -> MaterialSpec,
            boundaryCondition: (Int, SIMD3<Float64>) -> VertexBC = { _, _ in .free },
            stiffeners: Array<Stiffener3D> = [],
            pins: Array<Pin3D> = [],
            zoneCount requestedZones: Int = 1,
            zoneTagForTriangle: ((Int) -> Int?)? = nil,
            drillingAlpha: Float64 = 1.0e-3,
            rayleighAlpha: Float64 = 0.0,
            rayleighBeta: Float64 = 0.0,
            maxModes: Int = 48,
            maxModalFreqHz: Float64 = 16_000.0,
            minElasticFreqHz: Float64 = 1.0
        ) {
            let nv = vertices.count
            let nt = triangles.count
            guard nv >= 3, nt >= 1, maxModes >= 1 else { return nil }
            let tags: Array<Int> = (faceTags.count == nt) ? faceTags : Array(repeating: 0, count: nt)

            let totalDOFs = 6 * nv
            var fixedDOF = Array<Bool>(repeating: false, count: totalDOFs)
            var bndSprings: Array<(dof: Int, k: Float64)> = []
            bndSprings.reserveCapacity(nv)

            for v in 0..<nv {
                let base = 6 * v
                switch boundaryCondition(v, vertices[v]) {
                case .free:
                    break
                case .pinned:
                    fixedDOF[base + 0] = true
                    fixedDOF[base + 1] = true
                    fixedDOF[base + 2] = true
                case .clamped:
                    for d in 0..<6 { fixedDOF[base + d] = true }
                case .elastic(let kt, let kr):
                    if !kt.isFinite {
                        for d in 0..<3 { fixedDOF[base + d] = true }
                    } else if kt > 0.0 {
                        for d in 0..<3 { bndSprings.append((base + d, kt)) }
                    }
                    if !kr.isFinite {
                        for d in 3..<6 { fixedDOF[base + d] = true }
                    } else if kr > 0.0 {
                        for d in 3..<6 { bndSprings.append((base + d, kr)) }
                    }
                }
            }

            var dofMap = Array<Int32>(repeating: -1, count: totalDOFs)
            var freeToFull: Array<Int> = []
            freeToFull.reserveCapacity(totalDOFs)
            for d in 0..<totalDOFs where !fixedDOF[d] {
                dofMap[d] = Int32(freeToFull.count)
                freeToFull.append(d)
            }
            let nFree = freeToFull.count
            guard nFree >= 1 else { return nil }

            // Reserve triplets (symmetric lower triangle only: 18*19/2 = 171 per triangle)
            let estTrips = nt * 171 + bndSprings.count + stiffeners.count * 2048
            var rows: Array<Int32> = []
            var cols: Array<Int32> = []
            var kVals: Array<Float64> = []
            var mVals: Array<Float64> = []
            rows.reserveCapacity(estTrips)
            cols.reserveCapacity(estTrips)
            kVals.reserveCapacity(estTrips)
            mVals.reserveCapacity(estTrips)

            func emitLower(_ r: Int32, _ c: Int32, _ k: Float64, _ m: Float64) {
                guard r >= 0, c >= 0, (k != 0.0 || m != 0.0) else { return }
                if r >= c {
                    rows.append(r); cols.append(c); kVals.append(k); mVals.append(m)
                } else {
                    rows.append(c); cols.append(r); kVals.append(k); mVals.append(m)
                }
            }

            var builtFrames: Array<TriangleFrame> = []
            builtFrames.reserveCapacity(nt)
            var triAreas = Array<Float64>(repeating: 0.0, count: nt)
            var triCentroids = Array<SIMD3<Float64>>(repeating: .zero, count: nt)
            var triNormals = Array<SIMD3<Float64>>(repeating: SIMD3(0, 0, 1), count: nt)
            var meshArea = 0.0
            var lossAreaWeighted = 0.0
            var meanStiffScale = 0.0
            var meanMassScale = 0.0
            let drillAlpha = max(1e-6, drillingAlpha)

            // Local DKT 9-DOF -> Local 18-DOF index & sign mapping:
            // DKT node a: [w_a, beta1_a = -theta2_a, beta2_a = +theta1_a]
            let dktToLoc18: [Int] = [2, 4, 3, 8, 10, 9, 14, 16, 15]
            let dktSign: [Float64] = [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]

            var kLoc = Array<Float64>(repeating: 0.0, count: 324)
            var mLoc = Array<Float64>(repeating: 0.0, count: 324)
            var kGlob = Array<Float64>(repeating: 0.0, count: 324)
            var mGlob = Array<Float64>(repeating: 0.0, count: 324)

            for e in 0..<nt {
                let tri = triangles[e]
                let i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z)
                guard i0 < nv, i1 < nv, i2 < nv else { return nil }
                let v0 = vertices[i0], v1 = vertices[i1], v2 = vertices[i2]
                let mat = materialForTriangle(e, tags[e])

                let frame = Self.makeTriangleFrame(v0: v0, v1: v1, v2: v2,
                                                   grainDirection: mat.grainDirection,
                                                   grainAngleRadians: mat.grainAngleRadians)
                builtFrames.append(frame)
                triAreas[e] = frame.area
                triCentroids[e] = frame.centroid
                triNormals[e] = frame.n
                guard frame.area > 1e-18 else { continue }

                let area = frame.area
                let h = mat.thickness
                let rho = mat.density
                meshArea += area
                lossAreaWeighted += area * mat.lossFactor
                meanStiffScale += area * (mat.youngsModulusX + mat.youngsModulusY) * 0.5 * pow(h, 3.0) / 12.0
                meanMassScale += area * rho * h

                // Plane-stress orthotropic elasticity matrix D_m (Voigt [11, 22, 12])
                let nu12 = mat.poissonXY
                let nu21 = nu12 * mat.youngsModulusY / mat.youngsModulusX
                let denom = max(1e-6, 1.0 - nu12 * nu21)
                let q11 = mat.youngsModulusX / denom
                let q22 = mat.youngsModulusY / denom
                let q12 = nu12 * q22
                let g12 = mat.shearModulusXY
                let h3Over12 = (h * h * h) / 12.0
                let dBend: [Float64] = [
                    h3Over12 * q11, h3Over12 * q12, 0.0,
                    h3Over12 * q12, h3Over12 * q22, 0.0,
                    0.0,            0.0,            h3Over12 * g12
                ]

                for idx in 0..<324 { kLoc[idx] = 0.0; mLoc[idx] = 0.0 }

                // 1) Local CST Membrane Stiffness: K_m = h * A * B_m^T * D_m * B_m
                let grads = [frame.grad.0, frame.grad.1, frame.grad.2]
                let memScale = h * area
                for a in 0..<3 {
                    let ga = grads[a]
                    let ba = [
                        (ga.x, 0.0),   // eps_11
                        (0.0,  ga.y),  // eps_22
                        (ga.y, ga.x)   // gamma_12
                    ]
                    for b in a..<3 {
                        let gb = grads[b]
                        let bb = [
                            (gb.x, 0.0),
                            (0.0,  gb.y),
                            (gb.y, gb.x)
                        ]
                        // 2x2 block between node a (u1, u2) and node b (u1, u2)
                        for ca in 0..<2 {
                            let ba0 = (ca == 0) ? ba[0].0 : ba[0].1
                            let ba1 = (ca == 0) ? ba[1].0 : ba[1].1
                            let ba2 = (ca == 0) ? ba[2].0 : ba[2].1
                            for cb in 0..<2 {
                                let bb0 = (cb == 0) ? bb[0].0 : bb[0].1
                                let bb1 = (cb == 0) ? bb[1].0 : bb[1].1
                                let bb2 = (cb == 0) ? bb[2].0 : bb[2].1
                                let db0 = q11 * bb0 + q12 * bb1
                                let db1 = q12 * bb0 + q22 * bb1
                                let db2 = g12 * bb2
                                let val = memScale * (ba0 * db0 + ba1 * db1 + ba2 * db2)
                                let r = 6 * a + ca
                                let c = 6 * b + cb
                                kLoc[r * 18 + c] += val
                                if a != b { kLoc[c * 18 + r] += val }
                            }
                        }
                    }
                }

                // 2) Local Orthotropic DKT Bending Stiffness (mapped via right-hand-rule signed permutation)
                let kDKT = Self.assembleLocalDKTStiffness(
                    p0: frame.p0, p1: frame.p1, p2: frame.p2,
                    area: area, grad: grads, dMat: dBend
                )
                for p in 0..<9 {
                    let rp = dktToLoc18[p]
                    let sp = dktSign[p]
                    for q in 0..<9 {
                        let cq = dktToLoc18[q]
                        kLoc[rp * 18 + cq] += sp * dktSign[q] * kDKT[p * 9 + q]
                    }
                }

                // 3) Hughes–Brezzi Continuum-Vorticity Drilling Stabilization:
                //    U_drill = 1/2 * (alpha_d * G * h * A / 3) * sum_{a=0..2} (theta_{3,a} - omega_z)^2
                //    where omega_z = 0.5 * sum_b (dN_b/dx1 * u_{2,b} - dN_b/dx2 * u_{1,b})
                let kDrillW = (drillAlpha * g12 * h * area) / 3.0
                var omegaVec = [Float64](repeating: 0.0, count: 18)
                for b in 0..<3 {
                    omegaVec[6 * b + 0] = -0.5 * grads[b].y
                    omegaVec[6 * b + 1] =  0.5 * grads[b].x
                }
                for a in 0..<3 {
                    var diff = omegaVec
                    for idx in 0..<18 { diff[idx] = -diff[idx] }
                    diff[6 * a + 5] = 1.0
                    for r in 0..<18 where diff[r] != 0.0 {
                        let wr = kDrillW * diff[r]
                        for c in r..<18 where diff[c] != 0.0 {
                            let val = wr * diff[c]
                            kLoc[r * 18 + c] += val
                            if r != c { kLoc[c * 18 + r] += val }
                        }
                    }
                }

                // 4) Local Consistent Translational Mass + Physical Bending/Drilling Rotary Inertia
                let mElem = rho * h * area
                let mDiag = mElem / 6.0
                let mOff = mElem / 12.0
                let iRotBend = min((rho * h * h * h * area) / 36.0, 1.0e-4 * mElem * area)
                let iRotDrill = 0.1 * iRotBend
                for a in 0..<3 {
                    for b in 0..<3 {
                        let mv = (a == b) ? mDiag : mOff
                        for d in 0..<3 {
                            mLoc[(6 * a + d) * 18 + (6 * b + d)] += mv
                        }
                    }
                    mLoc[(6 * a + 3) * 18 + (6 * a + 3)] += iRotBend
                    mLoc[(6 * a + 4) * 18 + (6 * a + 4)] += iRotBend
                    mLoc[(6 * a + 5) * 18 + (6 * a + 5)] += iRotDrill
                }

                // 5) Transform 18x18 (K_loc, M_loc) -> Global 3D (K_glob, M_glob) via block R * B * R^T
                Self.transformLocal18ToGlobal(e1: frame.e1, e2: frame.e2, n: frame.n, src: kLoc, dst: &kGlob)
                Self.transformLocal18ToGlobal(e1: frame.e1, e2: frame.e2, n: frame.n, src: mLoc, dst: &mGlob)

                let ids = [i0, i1, i2]
                var gDOFs = [Int32](repeating: -1, count: 18)
                for a in 0..<3 {
                    let base = 6 * ids[a]
                    for d in 0..<6 { gDOFs[6 * a + d] = dofMap[base + d] }
                }
                for r in 0..<18 {
                    let fr = gDOFs[r]
                    guard fr >= 0 else { continue }
                    for c in r..<18 {
                        let fc = gDOFs[c]
                        guard fc >= 0 else { continue }
                        emitLower(fr, fc, kGlob[r * 18 + c], mGlob[r * 18 + c])
                    }
                }
            }

            guard meshArea > 1e-16 else { return nil }

            // 6) Elastic boundary springs
            for sp in bndSprings {
                let fd = dofMap[sp.dof]
                if fd >= 0 { emitLower(fd, fd, sp.k, 0.0) }
            }

            // 7) Embedded 1D 3D Beam Stiffeners
            if !stiffeners.isEmpty {
                Self.assembleStiffeners3D(
                    stiffeners,
                    vertices: vertices,
                    triangles: triangles,
                    frames: builtFrames,
                    meshArea: meshArea,
                    dofMap: dofMap,
                    dktToLoc18: dktToLoc18,
                    dktSign: dktSign,
                    emitLower: emitLower
                )
            }

            let csc = femAssembleLowerSymmetricCSC(dimension: nFree, rows: rows, cols: cols, stiffness: kVals, mass: mVals)
            let meanD = meanStiffScale / meshArea
            let meanMu = max(1e-9, meanMassScale / meshArea)
            let lamChar = max(1.0, (10.0 * meanD) / (meanMu * meshArea * meshArea))
            let hasRigidRestraint = fixedDOF.filter({ $0 }).count >= 9 || bndSprings.count >= 9
            let initialShift = hasRigidRestraint ? 0.0 : max(1.0, 0.05 * lamChar)
            let wantRaw = min(nFree, maxModes + (hasRigidRestraint ? 4 : 10))
            let lambdaUpper = maxModalFreqHz.isFinite ? pow(2.0 * .pi * maxModalFreqHz, 2.0) : .infinity

            var eig = femWithSparseEigsLock {
                FEM.lowestEigenpairs(
                    dimension: nFree,
                    columnStarts: csc.columnStarts,
                    rowIndices: csc.rowIndices,
                    stiffness: csc.stiffness,
                    mass: csc.mass,
                    maxCount: wantRaw,
                    lambdaMax: lambdaUpper,
                    shift: initialShift,
                    ritzTolerance: 1e-9,
                    certificateTolerance: 1e-6
                )
            }
            if eig.status == .factorizationFailed && initialShift == 0.0 {
                eig = femWithSparseEigsLock {
                    FEM.lowestEigenpairs(
                        dimension: nFree,
                        columnStarts: csc.columnStarts,
                        rowIndices: csc.rowIndices,
                        stiffness: csc.stiffness,
                        mass: csc.mass,
                        maxCount: min(nFree, maxModes + 10),
                        lambdaMax: lambdaUpper,
                        shift: max(1.0, 0.05 * lamChar),
                        ritzTolerance: 1e-9,
                        certificateTolerance: 1e-6
                    )
                }
            }
            guard eig.status == .ok, eig.count > 0 else { return nil }

            let lambdaFloor = max(pow(2.0 * .pi * max(0.0, minElasticFreqHz), 2.0), 1e-7 * lamChar)
            var keptIndices: Array<Int> = []
            var rigidCount = 0
            for idx in 0..<eig.count {
                if eig.eigenvalues[idx] <= lambdaFloor {
                    rigidCount += 1
                } else if keptIndices.count < maxModes {
                    keptIndices.append(idx)
                }
            }
            guard !keptIndices.isEmpty else { return nil }

            let mCount = keptIndices.count
            let meanLoss = lossAreaWeighted / meshArea
            let alphaR = max(0.0, rayleighAlpha)
            let betaR = max(0.0, rayleighBeta)
            var omegas = Array<Float64>(repeating: 0.0, count: mCount)
            var freqs = Array<Float64>(repeating: 0.0, count: mCount)
            var sigmas = Array<Float64>(repeating: 0.0, count: mCount)
            var fullDOFs = Array<Float64>(repeating: 0.0, count: totalDOFs * mCount)
            var maxRes = 0.0

            for (m, rawIdx) in keptIndices.enumerated() {
                let lam = max(0.0, eig.eigenvalues[rawIdx])
                let om = lam.squareRoot()
                omegas[m] = om
                freqs[m] = om / (2.0 * .pi)
                sigmas[m] = 0.5 * alphaR + 0.5 * meanLoss * om + 0.5 * betaR * lam
                maxRes = max(maxRes, eig.residuals[rawIdx])
                let slice = eig.eigenvector(rawIdx)
                let colBase = m * totalDOFs
                for (fi, fullIdx) in freeToFull.enumerated() {
                    fullDOFs[colBase + fullIdx] = slice[slice.startIndex + fi]
                }
            }

            // Per-triangle centroid normal displacement [nt * mCount] & radiation zones [zCount * mCount]
            let zCount = max(1, requestedZones)
            var triNormDisp = Array<Float64>(repeating: 0.0, count: nt * mCount)
            var zoneAreaMat = Array<Float64>(repeating: 0.0, count: zCount * mCount)
            var zoneAreaSum = Array<Float64>(repeating: 0.0, count: zCount)
            var zoneCtrSum = Array<SIMD3<Float64>>(repeating: .zero, count: zCount)
            var globalCtrSum = SIMD3<Float64>.zero

            for e in 0..<nt {
                let frame = builtFrames[e]
                guard frame.area > 1e-18 else { continue }
                globalCtrSum += frame.area * frame.centroid
                let tri = triangles[e]
                let i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z)
                let zOpt: Int? = zoneTagForTriangle?(e) ?? 0
                let zValid = (zOpt != nil && zOpt! >= 0 && zOpt! < zCount) ? zOpt! : -1
                if zValid >= 0 {
                    zoneAreaSum[zValid] += frame.area
                    zoneCtrSum[zValid] += frame.area * frame.centroid
                }
                let n = frame.n
                for m in 0..<mCount {
                    let colBase = m * totalDOFs
                    let u0 = SIMD3(fullDOFs[colBase + 6 * i0], fullDOFs[colBase + 6 * i0 + 1], fullDOFs[colBase + 6 * i0 + 2])
                    let u1 = SIMD3(fullDOFs[colBase + 6 * i1], fullDOFs[colBase + 6 * i1 + 1], fullDOFs[colBase + 6 * i1 + 2])
                    let u2 = SIMD3(fullDOFs[colBase + 6 * i2], fullDOFs[colBase + 6 * i2 + 1], fullDOFs[colBase + 6 * i2 + 2])
                    let wn = simd.dot(n, (u0 + u1 + u2) / 3.0)
                    triNormDisp[e * mCount + m] = wn
                    if zValid >= 0 {
                        zoneAreaMat[zValid * mCount + m] += frame.area * wn
                    }
                }
            }
            let globalCtr = globalCtrSum / meshArea
            let zCenters = (0..<zCount).map { z in zoneAreaSum[z] > 1e-18 ? (zoneCtrSum[z] / zoneAreaSum[z]) : globalCtr }

            // Pin evaluation: normal displacement `pinToMode` & exact DKT directional slope `slopeToMode`
            let meanEdge = max(1e-5, (2.0 * meshArea / Float64(nt)).squareRoot())
            var pinMat = Array<Float64>(repeating: 0.0, count: pins.count * mCount)
            var slopeMat = Array<Float64>(repeating: 0.0, count: pins.count * mCount)
            for (p, pin) in pins.enumerated() {
                guard let hit = Self.locateTriangle(
                    point: pin.position, preferredNormal: pin.normal,
                    vertices: vertices, triangles: triangles, frames: builtFrames,
                    maxPlaneDist: 2.0 * meanEdge
                ) else { continue }
                let e = hit.element
                let bary = hit.barycentric
                let frame = builtFrames[e]
                let tri = triangles[e]
                let i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z)
                let normalSign: Float64 = simd.dot(pin.normal, frame.n) >= 0.0 ? 1.0 : -1.0

                // Local 2D slope direction unit vector
                let sRaw = SIMD2<Float64>(simd.dot(pin.slopeDirection, frame.e1), simd.dot(pin.slopeDirection, frame.e2))
                let sLen = simd.length(sRaw)
                let sDir = sLen > 1e-12 ? (sRaw / sLen) : SIMD2(0, 1)

                let (hx, hy) = FEM.Membrane2D.buildDKTHMatrices(v0: frame.p0, v1: frame.p1, v2: frame.p2)
                let l0 = bary.x, l1 = bary.y, l2 = bary.z
                let nP2: [Float64] = [
                    l0 * (2.0 * l0 - 1.0), l1 * (2.0 * l1 - 1.0), l2 * (2.0 * l2 - 1.0),
                    4.0 * l0 * l1, 4.0 * l1 * l2, 4.0 * l2 * l0
                ]
                var sWeights = [Float64](repeating: 0.0, count: 9)
                for j in 0..<9 {
                    var bxj = 0.0, byj = 0.0
                    for A in 0..<6 {
                        bxj = Darwin.fma(nP2[A], hx[A * 9 + j], bxj)
                        byj = Darwin.fma(nP2[A], hy[A * 9 + j], byj)
                    }
                    sWeights[j] = normalSign * (sDir.x * bxj + sDir.y * byj)
                }

                let ids = [i0, i1, i2]
                for m in 0..<mCount {
                    let colBase = m * totalDOFs
                    let u0 = SIMD3(fullDOFs[colBase + 6 * i0], fullDOFs[colBase + 6 * i0 + 1], fullDOFs[colBase + 6 * i0 + 2])
                    let u1 = SIMD3(fullDOFs[colBase + 6 * i1], fullDOFs[colBase + 6 * i1 + 1], fullDOFs[colBase + 6 * i1 + 2])
                    let u2 = SIMD3(fullDOFs[colBase + 6 * i2], fullDOFs[colBase + 6 * i2 + 1], fullDOFs[colBase + 6 * i2 + 2])
                    pinMat[p * mCount + m] = simd.dot(pin.normal, l0 * u0 + l1 * u1 + l2 * u2)

                    var slp = 0.0
                    for a in 0..<3 {
                        let b = colBase + 6 * ids[a]
                        let ua = SIMD3(fullDOFs[b], fullDOFs[b + 1], fullDOFs[b + 2])
                        let ta = SIMD3(fullDOFs[b + 3], fullDOFs[b + 4], fullDOFs[b + 5])
                        let wa = simd.dot(frame.n, ua)
                        let b1a = -simd.dot(frame.e2, ta) // beta_1 = -theta_2
                        let b2a =  simd.dot(frame.e1, ta) // beta_2 = +theta_1
                        slp = Darwin.fma(sWeights[3 * a + 0], wa,
                              Darwin.fma(sWeights[3 * a + 1], b1a,
                              Darwin.fma(sWeights[3 * a + 2], b2a, slp)))
                    }
                    slopeMat[p * mCount + m] = slp
                }
            }

            self.vertices = vertices
            self.triangles = triangles
            self.faceTags = tags
            self.totalArea = meshArea
            self.dofCount = nFree
            self.modeCount = mCount
            self.rigidBodyModeCount = rigidCount
            self.zoneCount = zCount
            self.solveStatus = eig.status
            self.maxCertificateResidual = maxRes
            self.eigenfrequenciesHz = freqs
            self.omega = omegas
            self.sigma = sigmas
            self.pins = pins
            self.pinToMode = pinMat
            self.slopeToMode = slopeMat
            self.modeToZoneArea = zoneAreaMat
            self.zoneCenters = zCenters
            self.triangleAreas = triAreas
            self.triangleCentroids = triCentroids
            self.triangleNormals = triNormals
            self.triangleNormalDisplacement = triNormDisp
            self.nodalDOFs = fullDOFs
            self.frames = builtFrames
        }

        // MARK: - Field Evaluation & RT Bridges

        /// Evaluate 3D nodal displacement vector `u_m(x)` `[1/√kg]` inside `triangleIndex` at `barycentric`.
        public func evaluateDisplacement(_ modeIndex: Int, triangleIndex: Int, barycentric: SIMD3<Float64>) -> SIMD3<Float64> {
            guard modeIndex >= 0, modeIndex < modeCount, triangleIndex >= 0, triangleIndex < triangles.count else { return .zero }
            let tri = triangles[triangleIndex]
            let colBase = modeIndex * (6 * vertices.count)
            let b0 = colBase + 6 * Int(tri.x), b1 = colBase + 6 * Int(tri.y), b2 = colBase + 6 * Int(tri.z)
            let u0 = SIMD3(nodalDOFs[b0], nodalDOFs[b0 + 1], nodalDOFs[b0 + 2])
            let u1 = SIMD3(nodalDOFs[b1], nodalDOFs[b1 + 1], nodalDOFs[b1 + 2])
            let u2 = SIMD3(nodalDOFs[b2], nodalDOFs[b2 + 1], nodalDOFs[b2 + 2])
            return barycentric.x * u0 + barycentric.y * u1 + barycentric.z * u2
        }

        /// Evaluate outward normal displacement `n_e · u_m(x)` `[1/√kg]` inside `triangleIndex` at `barycentric`.
        public func evaluateNormalDisplacement(_ modeIndex: Int, triangleIndex: Int, barycentric: SIMD3<Float64>) -> Float64 {
            guard triangleIndex >= 0, triangleIndex < frames.count else { return 0.0 }
            return simd.dot(frames[triangleIndex].n, evaluateDisplacement(modeIndex, triangleIndex: triangleIndex, barycentric: barycentric))
        }

        /// Evaluate exact DKT directional slope `∂(n_e · u_m)/∂s` `[1/(m·√kg)]` inside `triangleIndex` along `direction`.
        public func evaluateDirectionalSlope(
            _ modeIndex: Int,
            triangleIndex: Int,
            barycentric: SIMD3<Float64>,
            direction: SIMD3<Float64>
        ) -> Float64 {
            guard modeIndex >= 0, modeIndex < modeCount, triangleIndex >= 0, triangleIndex < triangles.count else { return 0.0 }
            let frame = frames[triangleIndex]
            let tri = triangles[triangleIndex]
            let sRaw = SIMD2<Float64>(simd.dot(direction, frame.e1), simd.dot(direction, frame.e2))
            let sLen = simd.length(sRaw)
            guard sLen > 1e-12 else { return 0.0 }
            let sDir = sRaw / sLen

            let (hx, hy) = FEM.Membrane2D.buildDKTHMatrices(v0: frame.p0, v1: frame.p1, v2: frame.p2)
            let l0 = barycentric.x, l1 = barycentric.y, l2 = barycentric.z
            let nP2: [Float64] = [
                l0 * (2.0 * l0 - 1.0), l1 * (2.0 * l1 - 1.0), l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1, 4.0 * l1 * l2, 4.0 * l2 * l0
            ]
            let colBase = modeIndex * (6 * vertices.count)
            let ids = [Int(tri.x), Int(tri.y), Int(tri.z)]
            var uLoc = [Float64](repeating: 0.0, count: 9)
            for a in 0..<3 {
                let b = colBase + 6 * ids[a]
                let ua = SIMD3(nodalDOFs[b], nodalDOFs[b + 1], nodalDOFs[b + 2])
                let ta = SIMD3(nodalDOFs[b + 3], nodalDOFs[b + 4], nodalDOFs[b + 5])
                uLoc[3 * a + 0] = simd.dot(frame.n, ua)
                uLoc[3 * a + 1] = -simd.dot(frame.e2, ta)
                uLoc[3 * a + 2] =  simd.dot(frame.e1, ta)
            }
            var bx = 0.0, by = 0.0
            for A in 0..<6 {
                var hxu = 0.0, hyu = 0.0
                let row = A * 9
                for j in 0..<9 {
                    hxu = Darwin.fma(hx[row + j], uLoc[j], hxu)
                    hyu = Darwin.fma(hy[row + j], uLoc[j], hyu)
                }
                bx = Darwin.fma(nP2[A], hxu, bx)
                by = Darwin.fma(nP2[A], hyu, by)
            }
            return sDir.x * bx + sDir.y * by
        }

        /// Export solved 3D shell modes into an RT-safe `ModalPortBank`
        /// (1-port normal `[pins.count]` or 2-port interleaved `[normal, slope]` `[2 * pins.count]`).
        public func makeModalPortBank(
            sampleRate: Float64 = 48_000.0,
            includeSlopePorts: Bool = false,
            includeZoneOutputs: Bool = true
        ) -> ModalPortBank? {
            guard sampleRate.isFinite, sampleRate > 0.0, !pins.isEmpty else { return nil }
            let dt = 1.0 / sampleRate
            var valid: [(idx: Int, omd: Float64, sig: Float64)] = []
            for m in 0..<modeCount {
                let disc = omega[m] * omega[m] - sigma[m] * sigma[m]
                guard disc > 0.0 else { continue }
                let omd = disc.squareRoot()
                if omd > 0.0 && omd * dt < .pi * 0.995 { valid.append((m, omd, sigma[m])) }
            }
            let vCount = valid.count
            let pOut = includeSlopePorts ? (2 * pins.count) : pins.count
            guard let bank = ModalPortBank(
                sampleRate: sampleRate, portCount: pOut, modeCount: vCount,
                fosterPoleCount: 0, outputCount: includeZoneOutputs ? zoneCount : 0
            ) else { return nil }

            if vCount > 0 {
                var phiSub = Array<Float64>(repeating: 0.0, count: pOut * vCount)
                for p in 0..<pins.count {
                    for (k, vm) in valid.enumerated() {
                        if includeSlopePorts {
                            phiSub[(2 * p) * vCount + k] = pinToMode[p * modeCount + vm.idx]
                            phiSub[(2 * p + 1) * vCount + k] = slopeToMode[p * modeCount + vm.idx]
                        } else {
                            phiSub[p * vCount + k] = pinToMode[p * modeCount + vm.idx]
                        }
                    }
                }
                guard bank.setModes(omega: valid.map(\.omd), sigma: valid.map(\.sig), portToMode: phiSub) else { return nil }
                if includeZoneOutputs {
                    var zSub = Array<Float64>(repeating: 0.0, count: zoneCount * vCount)
                    for z in 0..<zoneCount {
                        for (k, vm) in valid.enumerated() {
                            zSub[z * vCount + k] = modeToZoneArea[z * modeCount + vm.idx]
                        }
                    }
                    guard bank.setOutputProjection(modeToOutput: zSub, fosterToOutput: nil) else { return nil }
                }
            }
            return bank
        }
    }
}

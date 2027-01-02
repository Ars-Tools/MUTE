//
//  FEM+MembraneShell2D+Stiffeners.swift
//  MUTE — Directional Slope-Port Evaluation (`Pin2D`, `slopeToMode`, `evaluateModeGradient`) &
//         Embedded 1D Euler-Bernoulli / Saint-Venant Beam Stiffeners (`Stiffener1D`) for `FEM.Membrane2D`.
//
import Darwin
import Foundation
import simd

// 3-point Gauss-Legendre rule on [0, 1] (exact up to polynomial degree 5)
private let gl3Nodes01: (Float64, Float64, Float64) = (
    0.5 * (1.0 - (3.0 / 5.0).squareRoot()),
    0.5,
    0.5 * (1.0 + (3.0 / 5.0).squareRoot())
)
private let gl3Weights01: (Float64, Float64, Float64) = (
    5.0 / 18.0,
    8.0 / 18.0,
    5.0 / 18.0
)

extension FEM.Membrane2D {
    /// Discrete 1D Euler-Bernoulli bending + Saint-Venant torsion stiffener (e.g., bridge bar, pressure bar,
    /// scalloped rib, or brace) embedded along a 2D polyline onto the DKT plate DOFs `[w, β_x, β_y]`.
    public struct Stiffener1D: Sendable {
        public var points: Array<SIMD2<Float64>>
        /// Per-vertex flexural rigidity `EI(s)` [N·m²] (if empty, uses `uniformEI`).
        public var flexuralEI: Array<Float64>
        /// Per-vertex torsional rigidity `GJ(s)` [N·m²] (if empty, uses `uniformGJ`).
        public var torsionalGJ: Array<Float64>
        /// Per-vertex linear mass density `μ(s)` [kg/m] (if empty, uses `uniformLinearMass`).
        public var linearMass: Array<Float64>
        /// Per-vertex cross-section rotary inertia `I_θ(s)` [kg·m] (if empty, uses `uniformRotaryInertia`).
        public var rotaryInertia: Array<Float64>

        public var uniformEI: Float64
        public var uniformGJ: Float64
        public var uniformLinearMass: Float64
        public var uniformRotaryInertia: Float64

        public init(
            points: Array<SIMD2<Float64>>,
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
            self.uniformEI = max(0.0, uniformEI)
            self.uniformGJ = max(0.0, uniformGJ)
            self.uniformLinearMass = max(0.0, uniformLinearMass)
            self.uniformRotaryInertia = max(0.0, uniformRotaryInertia)
            self.flexuralEI = flexuralEI
            self.torsionalGJ = torsionalGJ
            self.linearMass = linearMass
            self.rotaryInertia = rotaryInertia
        }

        /// Convenience straight-segment stiffener initializer (ideal for kalimba bridge bar / Z-bracket / pressure bar).
        public init(
            start: SIMD2<Float64>,
            end: SIMD2<Float64>,
            flexuralEI: Float64 = 0.0,
            torsionalGJ: Float64 = 0.0,
            massPerLength: Float64 = 0.0,
            rotaryInertiaPerLength: Float64 = 0.0
        ) {
            self.init(
                points: [start, end],
                uniformEI: flexuralEI,
                uniformGJ: torsionalGJ,
                uniformLinearMass: massPerLength,
                uniformRotaryInertia: rotaryInertiaPerLength
            )
        }

        /// Convert directly from `FEM.PlateStiffener1D`.
        public init(_ plateStiffener: FEM.PlateStiffener1D) {
            self.init(
                points: plateStiffener.points,
                uniformEI: plateStiffener.uniformEI,
                uniformGJ: plateStiffener.uniformGJ,
                uniformLinearMass: plateStiffener.uniformLinearMass,
                uniformRotaryInertia: plateStiffener.uniformRotaryInertia,
                flexuralEI: plateStiffener.flexuralEI,
                torsionalGJ: plateStiffener.torsionalGJ,
                linearMass: plateStiffener.linearMass,
                rotaryInertia: plateStiffener.rotaryInertia
            )
        }
    }

    /// 2D drive/observation pin with position [m] and unit tangent vector `direction` for directional slope
    /// coupling `∂_s φ_m(x_p) = direction · ∇φ_m(x_p)` `[1 / (m · √kg)]`.
    public struct Pin2D: Sendable, Hashable {
        public var position: SIMD2<Float64>
        public var direction: SIMD2<Float64>

        @inlinable
        public init(position: SIMD2<Float64>, direction: SIMD2<Float64> = SIMD2(0, 1)) {
            self.position = position
            let len = simd.length(direction)
            self.direction = len > 1e-12 ? (direction / len) : SIMD2(0, 1)
        }

        @inlinable
        public init(_ platePin: FEM.PlatePin2D) {
            self.position = platePin.position
            self.direction = platePin.direction
        }
    }

    // MARK: - Convenience Initializer Accepting `Pin2D`

    public init?(
        mesh: Geometry2D.Triangulation,
        tensionX: Float64,
        tensionY: Float64? = nil,
        tensionXY: Float64 = 0.0,
        arealDensity: Float64,
        bending: BendingSpec? = nil,
        curvature: ((SIMD2<Float64>) -> SIMD2<Float64>)? = nil,
        shellArchFactor: Float64 = 1.0,
        massLoadings: Array<MassLoading> = [],
        stiffeners: Array<Stiffener1D> = [],
        rimCondition: (Geometry2D.BoundaryEdge) -> RimCondition = { _ in .fixed },
        fluidLoading: FluidLoading = .none,
        slopePins: Array<Pin2D>,
        zoneCount requestedZones: Int = 4,
        lossFactor: Float64 = 0.002,
        maxModes: Int = 48,
        maxModalFreqHz: Float64 = 16_000.0,
        minElasticFreqHz: Float64 = 0.5
    ) {
        self.init(
            mesh: mesh,
            tensionX: tensionX,
            tensionY: tensionY,
            tensionXY: tensionXY,
            arealDensity: arealDensity,
            bending: bending,
            curvature: curvature,
            shellArchFactor: shellArchFactor,
            massLoadings: massLoadings,
            stiffeners: stiffeners,
            rimCondition: rimCondition,
            fluidLoading: fluidLoading,
            pins: slopePins.map(\.position),
            pinDirections: slopePins.map(\.direction),
            zoneCount: requestedZones,
            lossFactor: lossFactor,
            maxModes: maxModes,
            maxModalFreqHz: maxModalFreqHz,
            minElasticFreqHz: minElasticFreqHz
        )
    }

    // MARK: - Exact DKT Slope & Gradient Evaluation

    /// Build the `6 × 9` DKT P2 nodal slope mapping matrices `(hx, hy)` mapping element DOFs
    /// `[w₀, β_x0, β_y0, w₁, β_x1, β_y1, w₂, β_x2, β_y2]` (where `β_x = +∂w/∂x`, `β_y = +∂w/∂y`)
    /// to the 6 quadratic P2 slope nodes (3 vertices `0..2`, 3 edge midpoints `(0,1)->3, (1,2)->4, (2,0)->5`).
    internal static func buildDKTHMatrices(
        v0: SIMD2<Float64>,
        v1: SIMD2<Float64>,
        v2: SIMD2<Float64>
    ) -> (hx: Array<Float64>, hy: Array<Float64>) {
        var hx = [Float64](repeating: 0.0, count: 54)
        var hy = [Float64](repeating: 0.0, count: 54)
        for a in 0..<3 {
            hx[a * 9 + (3 * a + 1)] = 1.0
            hy[a * 9 + (3 * a + 2)] = 1.0
        }
        let edges: [(a: Int, b: Int, va: SIMD2<Float64>, vb: SIMD2<Float64>, midRow: Int)] = [
            (0, 1, v0, v1, 3),
            (1, 2, v1, v2, 4),
            (2, 0, v2, v0, 5)
        ]
        for ed in edges {
            let d = ed.vb - ed.va
            let len = max(1e-15, simd.length(d))
            let cx = d.x / len
            let sy = d.y / len
            let invL = 1.5 / len
            let r = ed.midRow
            let ca = 3 * ed.a
            let cb = 3 * ed.b
            hx[r * 9 + ca] = -invL * cx
            hx[r * 9 + cb] = invL * cx
            hy[r * 9 + ca] = -invL * sy
            hy[r * 9 + cb] = invL * sy
            let cxx = -0.25 * cx * cx + 0.5 * sy * sy
            let cxy = -0.25 * cx * sy - 0.5 * sy * cx
            let cyy = -0.25 * sy * sy + 0.5 * cx * cx
            hx[r * 9 + ca + 1] = cxx; hx[r * 9 + ca + 2] = cxy
            hx[r * 9 + cb + 1] = cxx; hx[r * 9 + cb + 2] = cxy
            hy[r * 9 + ca + 1] = cxy; hy[r * 9 + ca + 2] = cyy
            hy[r * 9 + cb + 1] = cxy; hy[r * 9 + cb + 2] = cyy
        }
        return (hx, hy)
    }

    /// Evaluate the exact 2D gradient `(∂φ_m/∂x, ∂φ_m/∂y)` `[1 / (m · √kg)]` of `modeIndex` at `point`.
    /// Uses quadratic P2 DKT slope interpolation when flexural bending is active, or P1 element gradient otherwise.
    public func evaluateModeGradient(_ modeIndex: Int, at point: SIMD2<Float64>) -> SIMD2<Float64> {
        guard modeIndex >= 0, modeIndex < modeCount, let loc = mesh.locate(point) else { return .zero }
        let nv = mesh.vertexCount
        let tri = mesh.triangles[loc.element]
        let i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z)
        let v0 = mesh.vertices[i0], v1 = mesh.vertices[i1], v2 = mesh.vertices[i2]
        let col = modeIndex * nv

        if nodalBetaX.count == nv * modeCount && nodalBetaY.count == nv * modeCount {
            let (hx, hy) = Self.buildDKTHMatrices(v0: v0, v1: v1, v2: v2)
            let u: [Float64] = [
                nodalModes[col + i0], nodalBetaX[col + i0], nodalBetaY[col + i0],
                nodalModes[col + i1], nodalBetaX[col + i1], nodalBetaY[col + i1],
                nodalModes[col + i2], nodalBetaX[col + i2], nodalBetaY[col + i2]
            ]
            let l0 = loc.weights.x, l1 = loc.weights.y, l2 = loc.weights.z
            let nP2: [Float64] = [
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0
            ]
            var bx = 0.0
            var by = 0.0
            for A in 0..<6 {
                var hxu = 0.0
                var hyu = 0.0
                let rowBase = A * 9
                for j in 0..<9 {
                    hxu = Darwin.fma(hx[rowBase + j], u[j], hxu)
                    hyu = Darwin.fma(hy[rowBase + j], u[j], hyu)
                }
                bx = Darwin.fma(nP2[A], hxu, bx)
                by = Darwin.fma(nP2[A], hyu, by)
            }
            return SIMD2(bx, by)
        } else {
            let e1 = v1 - v0
            let e2 = v2 - v0
            let det2 = e1.x * e2.y - e1.y * e2.x
            guard abs(det2) > 1e-18 else { return .zero }
            let invDet2 = 1.0 / det2
            let g0 = SIMD2<Float64>(v1.y - v2.y, v2.x - v1.x) * invDet2
            let g1 = SIMD2<Float64>(v2.y - v0.y, v0.x - v2.x) * invDet2
            let g2 = SIMD2<Float64>(v0.y - v1.y, v1.x - v0.x) * invDet2
            return nodalModes[col + i0] * g0 + nodalModes[col + i1] * g1 + nodalModes[col + i2] * g2
        }
    }

    /// Evaluate the directional slope `∂_s φ_m(point) = ŝ · ∇φ_m(point)` `[1 / (m · √kg)]` along `direction`.
    @inlinable
    public func evaluateModeSlope(_ modeIndex: Int, at point: SIMD2<Float64>, direction: SIMD2<Float64>) -> Float64 {
        let len = simd.length(direction)
        let dir = len > 1e-12 ? (direction / len) : SIMD2(0, 1)
        return simd.dot(evaluateModeGradient(modeIndex, at: point), dir)
    }

    /// Convenience `ModalPortBank` bridge accepting `Pin2D` pins with optional interleaved 2-port `[transverse, slope]` coupling.
    public func makeModalPortBank(
        sampleRate: Float64 = 48_000.0,
        slopePins: Array<Pin2D>,
        includeSlopePorts: Bool = true,
        includeZoneOutputs: Bool = true
    ) -> ModalPortBank? {
        makeModalPortBank(
            sampleRate: sampleRate,
            pins: slopePins.map(\.position),
            pinDirections: slopePins.map(\.direction),
            includeSlopePorts: includeSlopePorts,
            includeZoneOutputs: includeZoneOutputs
        )
    }

    // MARK: - Embedded 1D Beam Stiffener Assembly onto DKT / Membrane DOFs

    internal static func assembleStiffeners(
        _ stiffeners: Array<Stiffener1D>,
        mesh: Geometry2D.Triangulation,
        meshArea: Float64,
        hasBending: Bool,
        dofMap: Array<Int32>,
        emit: (Int32, Int32, Float64, Float64) -> Void
    ) {
        guard !stiffeners.isEmpty, mesh.elementCount > 0 else { return }
        let meanEdge = max(1e-5, (2.0 * meshArea / Float64(mesh.elementCount)).squareRoot())
        let qNodes = [gl3Nodes01.0, gl3Nodes01.1, gl3Nodes01.2]
        let qWeights = [gl3Weights01.0, gl3Weights01.1, gl3Weights01.2]

        for st in stiffeners {
            let np = st.points.count
            guard np >= 2 else { continue }
            let hasPerVertEI = (st.flexuralEI.count == np)
            let hasPerVertGJ = (st.torsionalGJ.count == np)
            let hasPerVertMu = (st.linearMass.count == np)
            let hasPerVertIr = (st.rotaryInertia.count == np)

            for seg in 0..<(np - 1) {
                let p0 = st.points[seg]
                let p1 = st.points[seg + 1]
                let dSeg = p1 - p0
                let segLen = simd.length(dSeg)
                guard segLen > 1e-12 else { continue }
                let tx = dSeg.x / segLen
                let ty = dSeg.y / segLen
                let nx = -ty
                let ny = tx
                let tx2 = tx * tx
                let ty2 = ty * ty
                let txy = tx * ty
                let halfTx2MinusTy2 = 0.5 * (tx2 - ty2)

                let ei0 = max(0.0, hasPerVertEI ? st.flexuralEI[seg] : st.uniformEI)
                let ei1 = max(0.0, hasPerVertEI ? st.flexuralEI[seg + 1] : st.uniformEI)
                let gj0 = max(0.0, hasPerVertGJ ? st.torsionalGJ[seg] : st.uniformGJ)
                let gj1 = max(0.0, hasPerVertGJ ? st.torsionalGJ[seg + 1] : st.uniformGJ)
                let mu0 = max(0.0, hasPerVertMu ? st.linearMass[seg] : st.uniformLinearMass)
                let mu1 = max(0.0, hasPerVertMu ? st.linearMass[seg + 1] : st.uniformLinearMass)
                let ir0 = max(0.0, hasPerVertIr ? st.rotaryInertia[seg] : st.uniformRotaryInertia)
                let ir1 = max(0.0, hasPerVertIr ? st.rotaryInertia[seg + 1] : st.uniformRotaryInertia)

                let nSub = max(2, Int(ceil(segLen / (0.35 * meanEdge))))
                let subLen = segLen / Float64(nSub)

                for sub in 0..<nSub {
                    let sBase = Float64(sub) / Float64(nSub)
                    let sSpan = 1.0 / Float64(nSub)
                    for q in 0..<3 {
                        let s = sBase + qNodes[q] * sSpan
                        let ds = qWeights[q] * subLen
                        let pt = p0 + s * dSeg
                        guard let loc = mesh.locate(pt) else { continue }

                        let ei = ei0 + s * (ei1 - ei0)
                        let gj = gj0 + s * (gj1 - gj0)
                        let mu = mu0 + s * (mu1 - mu0)
                        let ir = ir0 + s * (ir1 - ir0)
                        guard ei > 0.0 || gj > 0.0 || mu > 0.0 || ir > 0.0 else { continue }

                        let tri = mesh.triangles[loc.element]
                        let ids = [Int(tri.x), Int(tri.y), Int(tri.z)]
                        let l0 = loc.weights.x, l1 = loc.weights.y, l2 = loc.weights.z

                        if !hasBending {
                            guard mu > 0.0 else { continue }
                            let lams = [l0, l1, l2]
                            for a in 0..<3 {
                                let fr = dofMap[ids[a]]
                                guard fr >= 0 else { continue }
                                for b in 0..<3 {
                                    let fc = dofMap[ids[b]]
                                    guard fc >= 0 else { continue }
                                    emit(fr, fc, 0.0, ds * mu * lams[a] * lams[b])
                                }
                            }
                            continue
                        }

                        let v0 = mesh.vertices[ids[0]], v1 = mesh.vertices[ids[1]], v2 = mesh.vertices[ids[2]]
                        let e1 = v1 - v0, e2 = v2 - v0
                        let det2 = e1.x * e2.y - e1.y * e2.x
                        guard abs(det2) > 1e-18 else { continue }
                        let invDet2 = 1.0 / det2
                        let grad: [SIMD2<Float64>] = [
                            SIMD2(v1.y - v2.y, v2.x - v1.x) * invDet2,
                            SIMD2(v2.y - v0.y, v0.x - v2.x) * invDet2,
                            SIMD2(v0.y - v1.y, v1.x - v0.x) * invDet2
                        ]

                        let (hx, hy) = buildDKTHMatrices(v0: v0, v1: v1, v2: v2)
                        let lams = [l0, l1, l2]
                        let nP2: [Float64] = [
                            l0 * (2.0 * l0 - 1.0),
                            l1 * (2.0 * l1 - 1.0),
                            l2 * (2.0 * l2 - 1.0),
                            4.0 * l0 * l1,
                            4.0 * l1 * l2,
                            4.0 * l2 * l0
                        ]
                        var dNx = [Float64](repeating: 0.0, count: 6)
                        var dNy = [Float64](repeating: 0.0, count: 6)
                        for a in 0..<3 {
                            let sc = 4.0 * lams[a] - 1.0
                            dNx[a] = sc * grad[a].x
                            dNy[a] = sc * grad[a].y
                        }
                        let midPairs: [(Int, Int, Int)] = [(0, 1, 3), (1, 2, 4), (2, 0, 5)]
                        for (a, b, idx) in midPairs {
                            let g = 4.0 * (lams[a] * grad[b] + lams[b] * grad[a])
                            dNx[idx] = g.x
                            dNy[idx] = g.y
                        }

                        var nw = [Float64](repeating: 0.0, count: 9)
                        nw[0] = l0; nw[3] = l1; nw[6] = l2
                        var kTT = [Float64](repeating: 0.0, count: 9)
                        var kTN = [Float64](repeating: 0.0, count: 9)
                        var betaN = [Float64](repeating: 0.0, count: 9)

                        for j in 0..<9 {
                            var b0 = 0.0, b1 = 0.0, b2 = 0.0
                            var bxj = 0.0, byj = 0.0
                            for A in 0..<6 {
                                let hxj = hx[A * 9 + j]
                                let hyj = hy[A * 9 + j]
                                b0 = Darwin.fma(dNx[A], hxj, b0)
                                b1 = Darwin.fma(dNy[A], hyj, b1)
                                b2 = Darwin.fma(dNy[A], hxj, Darwin.fma(dNx[A], hyj, b2))
                                bxj = Darwin.fma(nP2[A], hxj, bxj)
                                byj = Darwin.fma(nP2[A], hyj, byj)
                            }
                            kTT[j] = tx2 * b0 + ty2 * b1 + txy * b2
                            kTN[j] = -txy * (b0 - b1) + halfTx2MinusTy2 * b2
                            betaN[j] = nx * bxj + ny * byj
                        }

                        let elemDOFs: [Int32] = [
                            dofMap[ids[0] * 3], dofMap[ids[0] * 3 + 1], dofMap[ids[0] * 3 + 2],
                            dofMap[ids[1] * 3], dofMap[ids[1] * 3 + 1], dofMap[ids[1] * 3 + 2],
                            dofMap[ids[2] * 3], dofMap[ids[2] * 3 + 1], dofMap[ids[2] * 3 + 2]
                        ]
                        for i in 0..<9 {
                            let fr = elemDOFs[i]
                            guard fr >= 0 else { continue }
                            let kTTi = ds * ei * kTT[i]
                            let kTNi = ds * gj * kTN[i]
                            let nwi = ds * mu * nw[i]
                            let bNi = ds * ir * betaN[i]
                            for j in 0..<9 {
                                let fc = elemDOFs[j]
                                guard fc >= 0 else { continue }
                                let kv = kTTi * kTT[j] + kTNi * kTN[j]
                                let mv = nwi * nw[j] + bNi * betaN[j]
                                emit(fr, fc, kv, mv)
                            }
                        }
                    }
                }
            }
        }
    }
}

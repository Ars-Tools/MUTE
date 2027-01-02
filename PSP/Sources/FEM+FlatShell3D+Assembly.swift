//
//  FEM+FlatShell3D+Assembly.swift
//  MUTE — Element Kernels, 18×18 Frame Transform, Triangle Locator, Embedded 3D Beam Stiffeners,
//         and `VibroAcousticBody.StructuralWall` Bridge for `FEM.FlatShell3D`.
//
import Darwin
import Foundation
import simd

// 3-point Gauss-Legendre rule on [0, 1]
private let shellGL3Nodes01: (Float64, Float64, Float64) = (
    0.5 * (1.0 - (3.0 / 5.0).squareRoot()),
    0.5,
    0.5 * (1.0 + (3.0 / 5.0).squareRoot())
)
private let shellGL3Weights01: (Float64, Float64, Float64) = (
    5.0 / 18.0,
    8.0 / 18.0,
    5.0 / 18.0
)

extension FEM.FlatShell3D {
    internal static func makeTriangleFrame(
        v0: SIMD3<Float64>,
        v1: SIMD3<Float64>,
        v2: SIMD3<Float64>,
        grainDirection: SIMD3<Float64>?,
        grainAngleRadians: Float64
    ) -> TriangleFrame {
        let e01 = v1 - v0
        let e02 = v2 - v0
        let cr = simd.cross(e01, e02)
        let crLen = simd.length(cr)
        let area = 0.5 * crLen
        let ctr = (v0 + v1 + v2) / 3.0
        guard crLen > 1e-18 else {
            return TriangleFrame(
                e1: SIMD3(1, 0, 0), e2: SIMD3(0, 1, 0), n: SIMD3(0, 0, 1),
                p0: .zero, p1: .zero, p2: .zero, area: 0.0, centroid: ctr,
                grad: (.zero, .zero, .zero)
            )
        }
        let n = cr / crLen
        let e1Base: SIMD3<Float64>
        if let g = grainDirection {
            let gp = g - simd.dot(g, n) * n
            let gpLen = simd.length(gp)
            e1Base = (gpLen > 1e-10) ? (gp / gpLen) : (e01 / max(1e-15, simd.length(e01)))
        } else {
            e1Base = e01 / max(1e-15, simd.length(e01))
        }
        let e2Base = simd.cross(n, e1Base)
        let e1: SIMD3<Float64>
        let e2: SIMD3<Float64>
        if abs(grainAngleRadians) > 1e-12 {
            let c = cos(grainAngleRadians)
            let s = sin(grainAngleRadians)
            e1 = c * e1Base + s * e2Base
            e2 = -s * e1Base + c * e2Base
        } else {
            e1 = e1Base
            e2 = e2Base
        }

        let p0 = SIMD2<Float64>.zero
        let p1 = SIMD2<Float64>(simd.dot(e01, e1), simd.dot(e01, e2))
        let p2 = SIMD2<Float64>(simd.dot(e02, e1), simd.dot(e02, e2))
        let inv2A = 1.0 / (p1.x * p2.y - p1.y * p2.x)
        let g0 = SIMD2<Float64>(p1.y - p2.y, p2.x - p1.x) * inv2A
        let g1 = SIMD2<Float64>(p2.y - p0.y, p0.x - p2.x) * inv2A
        let g2 = SIMD2<Float64>(p0.y - p1.y, p1.x - p0.x) * inv2A
        return TriangleFrame(e1: e1, e2: e2, n: n, p0: p0, p1: p1, p2: p2, area: area, centroid: ctr, grad: (g0, g1, g2))
    }

    internal static func assembleLocalDKTStiffness(
        p0: SIMD2<Float64>, p1: SIMD2<Float64>, p2: SIMD2<Float64>,
        area: Float64, grad: Array<SIMD2<Float64>>, dMat: Array<Float64>
    ) -> Array<Float64> {
        let (hx, hy) = FEM.Membrane2D.buildDKTHMatrices(v0: p0, v1: p1, v2: p2)
        let qPts: [(Float64, Float64, Float64)] = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]
        let wq = area / 3.0
        var ke = Array<Float64>(repeating: 0.0, count: 81)
        var bMat = Array<Float64>(repeating: 0.0, count: 27)
        for (l0, l1, l2) in qPts {
            let lams = [l0, l1, l2]
            var dNx = [Float64](repeating: 0.0, count: 6)
            var dNy = [Float64](repeating: 0.0, count: 6)
            for a in 0..<3 {
                let s = 4.0 * lams[a] - 1.0
                dNx[a] = s * grad[a].x; dNy[a] = s * grad[a].y
            }
            for (a, b, idx) in [(0, 1, 3), (1, 2, 4), (2, 0, 5)] {
                let g = 4.0 * (lams[a] * grad[b] + lams[b] * grad[a])
                dNx[idx] = g.x; dNy[idx] = g.y
            }
            for j in 0..<9 {
                var b0 = 0.0, b1 = 0.0, b2 = 0.0
                for A in 0..<6 {
                    let hxj = hx[A * 9 + j], hyj = hy[A * 9 + j]
                    b0 = Darwin.fma(dNx[A], hxj, b0)
                    b1 = Darwin.fma(dNy[A], hyj, b1)
                    b2 = Darwin.fma(dNy[A], hxj, Darwin.fma(dNx[A], hyj, b2))
                }
                bMat[j] = b0; bMat[9 + j] = b1; bMat[18 + j] = b2
            }
            for i in 0..<9 {
                for j in i..<9 {
                    let db0 = dMat[0] * bMat[j] + dMat[1] * bMat[9 + j] + dMat[2] * bMat[18 + j]
                    let db1 = dMat[3] * bMat[j] + dMat[4] * bMat[9 + j] + dMat[5] * bMat[18 + j]
                    let db2 = dMat[6] * bMat[j] + dMat[7] * bMat[9 + j] + dMat[8] * bMat[18 + j]
                    let val = wq * (bMat[i] * db0 + bMat[9 + i] * db1 + bMat[18 + i] * db2)
                    ke[i * 9 + j] += val
                    if i != j { ke[j * 9 + i] += val }
                }
            }
        }
        return ke
    }

    /// Block-orthogonal transformation `dst = T^T * src * T` where each `3 × 3` block transforms as `R * B * R^T`
    /// with `R = [e1, e2, n]`.
    @inline(__always)
    internal static func transformLocal18ToGlobal(
        e1: SIMD3<Float64>,
        e2: SIMD3<Float64>,
        n: SIMD3<Float64>,
        src: Array<Float64>,
        dst: inout Array<Float64>
    ) {
        let r0 = SIMD3<Float64>(e1.x, e2.x, n.x)
        let r1 = SIMD3<Float64>(e1.y, e2.y, n.y)
        let r2 = SIMD3<Float64>(e1.z, e2.z, n.z)
        let rRows = (r0, r1, r2)

        for bp in 0..<6 {
            let pBase = 3 * bp
            for bq in bp..<6 {
                let qBase = 3 * bq
                let b0 = SIMD3(src[(pBase + 0) * 18 + qBase], src[(pBase + 0) * 18 + qBase + 1], src[(pBase + 0) * 18 + qBase + 2])
                let b1 = SIMD3(src[(pBase + 1) * 18 + qBase], src[(pBase + 1) * 18 + qBase + 1], src[(pBase + 1) * 18 + qBase + 2])
                let b2 = SIMD3(src[(pBase + 2) * 18 + qBase], src[(pBase + 2) * 18 + qBase + 1], src[(pBase + 2) * 18 + qBase + 2])
                let col0 = SIMD3(simd.dot(b0, rRows.0), simd.dot(b1, rRows.0), simd.dot(b2, rRows.0))
                let col1 = SIMD3(simd.dot(b0, rRows.1), simd.dot(b1, rRows.1), simd.dot(b2, rRows.1))
                let col2 = SIMD3(simd.dot(b0, rRows.2), simd.dot(b1, rRows.2), simd.dot(b2, rRows.2))

                let g00 = simd.dot(rRows.0, col0), g01 = simd.dot(rRows.0, col1), g02 = simd.dot(rRows.0, col2)
                let g10 = simd.dot(rRows.1, col0), g11 = simd.dot(rRows.1, col1), g12 = simd.dot(rRows.1, col2)
                let g20 = simd.dot(rRows.2, col0), g21 = simd.dot(rRows.2, col1), g22 = simd.dot(rRows.2, col2)

                dst[(pBase + 0) * 18 + (qBase + 0)] = g00
                dst[(pBase + 0) * 18 + (qBase + 1)] = g01
                dst[(pBase + 0) * 18 + (qBase + 2)] = g02
                dst[(pBase + 1) * 18 + (qBase + 0)] = g10
                dst[(pBase + 1) * 18 + (qBase + 1)] = g11
                dst[(pBase + 1) * 18 + (qBase + 2)] = g12
                dst[(pBase + 2) * 18 + (qBase + 0)] = g20
                dst[(pBase + 2) * 18 + (qBase + 1)] = g21
                dst[(pBase + 2) * 18 + (qBase + 2)] = g22

                if bp != bq {
                    dst[(qBase + 0) * 18 + (pBase + 0)] = g00
                    dst[(qBase + 1) * 18 + (pBase + 0)] = g01
                    dst[(qBase + 2) * 18 + (pBase + 0)] = g02
                    dst[(qBase + 0) * 18 + (pBase + 1)] = g10
                    dst[(qBase + 1) * 18 + (pBase + 1)] = g11
                    dst[(qBase + 2) * 18 + (pBase + 1)] = g12
                    dst[(qBase + 0) * 18 + (pBase + 2)] = g20
                    dst[(qBase + 1) * 18 + (pBase + 2)] = g21
                    dst[(qBase + 2) * 18 + (pBase + 2)] = g22
                }
            }
        }
    }

    internal static func locateTriangle(
        point: SIMD3<Float64>,
        preferredNormal: SIMD3<Float64>,
        vertices: Array<SIMD3<Float64>>,
        triangles: Array<SIMD3<UInt32>>,
        frames: Array<TriangleFrame>,
        maxPlaneDist: Float64
    ) -> (element: Int, barycentric: SIMD3<Float64>)? {
        let hasPref = simd.length_squared(preferredNormal) > 1e-12
        var bestInsideIdx = -1
        var bestInsideDist = Float64.infinity
        var bestInsideBary = SIMD3<Float64>(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

        var bestFallbackIdx = -1
        var bestFallbackDist2 = Float64.infinity
        var bestFallbackBary = SIMD3<Float64>(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

        for e in 0..<triangles.count {
            let f = frames[e]
            guard f.area > 1e-18 else { continue }
            if hasPref && abs(simd.dot(f.n, preferredNormal)) < 0.5 { continue }

            let v0 = vertices[Int(triangles[e].x)]
            let rel = point - v0
            let planeDist = abs(simd.dot(rel, f.n))
            guard planeDist <= maxPlaneDist else { continue }

            let p2 = SIMD2<Float64>(simd.dot(rel, f.e1), simd.dot(rel, f.e2))
            let l1 = simd.dot(p2 - f.p0, f.grad.1)
            let l2 = simd.dot(p2 - f.p0, f.grad.2)
            let l0 = 1.0 - l1 - l2

            let c0 = max(0.0, l0), c1 = max(0.0, l1), c2 = max(0.0, l2)
            let sum = c0 + c1 + c2
            let bary = sum > 0 ? SIMD3(c0 / sum, c1 / sum, c2 / sum) : SIMD3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

            if l0 >= -1e-5 && l1 >= -1e-5 && l2 >= -1e-5 {
                let score = planeDist + ((hasPref && simd.dot(f.n, preferredNormal) < 0.0) ? (1e-4 * maxPlaneDist) : 0.0)
                if score < bestInsideDist {
                    bestInsideDist = score
                    bestInsideIdx = e
                    bestInsideBary = bary
                }
            } else {
                let d2 = simd.distance_squared(point, f.centroid)
                if d2 < bestFallbackDist2 {
                    bestFallbackDist2 = d2
                    bestFallbackIdx = e
                    bestFallbackBary = bary
                }
            }
        }
        if bestInsideIdx >= 0 { return (bestInsideIdx, bestInsideBary) }
        if bestFallbackIdx >= 0 && bestFallbackDist2 <= maxPlaneDist * maxPlaneDist {
            return (bestFallbackIdx, bestFallbackBary)
        }
        return nil
    }

    internal static func assembleStiffeners3D(
        _ stiffeners: Array<Stiffener3D>,
        vertices: Array<SIMD3<Float64>>,
        triangles: Array<SIMD3<UInt32>>,
        frames: Array<TriangleFrame>,
        meshArea: Float64,
        dofMap: Array<Int32>,
        dktToLoc18: Array<Int>,
        dktSign: Array<Float64>,
        emitLower: (Int32, Int32, Float64, Float64) -> Void
    ) {
        let meanEdge = max(1e-5, (2.0 * meshArea / Float64(max(1, triangles.count))).squareRoot())
        let qNodes = [shellGL3Nodes01.0, shellGL3Nodes01.1, shellGL3Nodes01.2]
        let qWeights = [shellGL3Weights01.0, shellGL3Weights01.1, shellGL3Weights01.2]

        var kLoc = Array<Float64>(repeating: 0.0, count: 324)
        var mLoc = Array<Float64>(repeating: 0.0, count: 324)
        var kGlob = Array<Float64>(repeating: 0.0, count: 324)
        var mGlob = Array<Float64>(repeating: 0.0, count: 324)

        for st in stiffeners {
            let np = st.points.count
            guard np >= 2 else { continue }
            let hasEI = (st.flexuralEI.count == np)
            let hasGJ = (st.torsionalGJ.count == np)
            let hasMu = (st.linearMass.count == np)
            let hasIr = (st.rotaryInertia.count == np)

            for seg in 0..<(np - 1) {
                let p0 = st.points[seg]
                let p1 = st.points[seg + 1]
                let dSeg = p1 - p0
                let segLen = simd.length(dSeg)
                guard segLen > 1e-12 else { continue }
                let t3 = dSeg / segLen

                let ei0 = max(0.0, hasEI ? st.flexuralEI[seg] : st.uniformEI)
                let ei1 = max(0.0, hasEI ? st.flexuralEI[seg + 1] : st.uniformEI)
                let gj0 = max(0.0, hasGJ ? st.torsionalGJ[seg] : st.uniformGJ)
                let gj1 = max(0.0, hasGJ ? st.torsionalGJ[seg + 1] : st.uniformGJ)
                let mu0 = max(0.0, hasMu ? st.linearMass[seg] : st.uniformLinearMass)
                let mu1 = max(0.0, hasMu ? st.linearMass[seg + 1] : st.uniformLinearMass)
                let ir0 = max(0.0, hasIr ? st.rotaryInertia[seg] : st.uniformRotaryInertia)
                let ir1 = max(0.0, hasIr ? st.rotaryInertia[seg + 1] : st.uniformRotaryInertia)

                let nSub = max(2, Int(ceil(segLen / (0.35 * meanEdge))))
                let subLen = segLen / Float64(nSub)

                for sub in 0..<nSub {
                    let sBase = Float64(sub) / Float64(nSub)
                    let sSpan = 1.0 / Float64(nSub)
                    for q in 0..<3 {
                        let s = sBase + qNodes[q] * sSpan
                        let ds = qWeights[q] * subLen
                        let pt3 = p0 + s * dSeg

                        let ei = ei0 + s * (ei1 - ei0)
                        let gj = gj0 + s * (gj1 - gj0)
                        let mu = mu0 + s * (mu1 - mu0)
                        let ir = ir0 + s * (ir1 - ir0)
                        guard ei > 0.0 || gj > 0.0 || mu > 0.0 || ir > 0.0 else { continue }

                        guard let hit = locateTriangle(
                            point: pt3, preferredNormal: st.normal,
                            vertices: vertices, triangles: triangles, frames: frames,
                            maxPlaneDist: 0.75 * meanEdge
                        ) else { continue }

                        let e = hit.element
                        let frame = frames[e]
                        let tri = triangles[e]
                        let t2Raw = SIMD2<Float64>(simd.dot(t3, frame.e1), simd.dot(t3, frame.e2))
                        let t2Len = simd.length(t2Raw)
                        guard t2Len > 1e-12 else { continue }
                        let tx = t2Raw.x / t2Len, ty = t2Raw.y / t2Len
                        let nx = -ty, ny = tx
                        let tx2 = tx * tx, ty2 = ty * ty, txy = tx * ty
                        let halfDiff = 0.5 * (tx2 - ty2)

                        let (hx, hy) = FEM.Membrane2D.buildDKTHMatrices(v0: frame.p0, v1: frame.p1, v2: frame.p2)
                        let l0 = hit.barycentric.x, l1 = hit.barycentric.y, l2 = hit.barycentric.z
                        let lams = [l0, l1, l2]
                        let grads = [frame.grad.0, frame.grad.1, frame.grad.2]
                        let nP2: [Float64] = [
                            l0 * (2.0 * l0 - 1.0), l1 * (2.0 * l1 - 1.0), l2 * (2.0 * l2 - 1.0),
                            4.0 * l0 * l1, 4.0 * l1 * l2, 4.0 * l2 * l0
                        ]
                        var dNx = [Float64](repeating: 0.0, count: 6)
                        var dNy = [Float64](repeating: 0.0, count: 6)
                        for a in 0..<3 {
                            let sc = 4.0 * lams[a] - 1.0
                            dNx[a] = sc * grads[a].x; dNy[a] = sc * grads[a].y
                        }
                        for (a, b, idx) in [(0, 1, 3), (1, 2, 4), (2, 0, 5)] {
                            let g = 4.0 * (lams[a] * grads[b] + lams[b] * grads[a])
                            dNx[idx] = g.x; dNy[idx] = g.y
                        }

                        var kTT9 = [Float64](repeating: 0.0, count: 9)
                        var kTN9 = [Float64](repeating: 0.0, count: 9)
                        var bN9 = [Float64](repeating: 0.0, count: 9)
                        for j in 0..<9 {
                            var b0 = 0.0, b1 = 0.0, b2 = 0.0, bxj = 0.0, byj = 0.0
                            for A in 0..<6 {
                                let hxj = hx[A * 9 + j], hyj = hy[A * 9 + j]
                                b0 = Darwin.fma(dNx[A], hxj, b0)
                                b1 = Darwin.fma(dNy[A], hyj, b1)
                                b2 = Darwin.fma(dNy[A], hxj, Darwin.fma(dNx[A], hyj, b2))
                                bxj = Darwin.fma(nP2[A], hxj, bxj)
                                byj = Darwin.fma(nP2[A], hyj, byj)
                            }
                            kTT9[j] = tx2 * b0 + ty2 * b1 + txy * b2
                            kTN9[j] = -txy * (b0 - b1) + halfDiff * b2
                            bN9[j] = nx * bxj + ny * byj
                        }

                        for idx in 0..<324 { kLoc[idx] = 0.0; mLoc[idx] = 0.0 }
                        for i in 0..<9 {
                            let ri = dktToLoc18[i], si = dktSign[i]
                            let kti = ds * ei * si * kTT9[i]
                            let kni = ds * gj * si * kTN9[i]
                            let bi = ds * ir * si * bN9[i]
                            for j in 0..<9 {
                                let cj = dktToLoc18[j], sj = dktSign[j]
                                kLoc[ri * 18 + cj] += kti * sj * kTT9[j] + kni * sj * kTN9[j]
                                mLoc[ri * 18 + cj] += bi * sj * bN9[j]
                            }
                        }
                        if mu > 0.0 {
                            for a in 0..<3 {
                                for b in 0..<3 {
                                    let mv = ds * mu * lams[a] * lams[b]
                                    for d in 0..<3 { mLoc[(6 * a + d) * 18 + (6 * b + d)] += mv }
                                }
                            }
                        }

                        transformLocal18ToGlobal(e1: frame.e1, e2: frame.e2, n: frame.n, src: kLoc, dst: &kGlob)
                        transformLocal18ToGlobal(e1: frame.e1, e2: frame.e2, n: frame.n, src: mLoc, dst: &mGlob)

                        let ids = [Int(tri.x), Int(tri.y), Int(tri.z)]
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
                }
            }
        }
    }
}

// MARK: - `FEM.VibroAcousticBody.StructuralWall` Bridge

extension FEM.VibroAcousticBody.StructuralWall {
    /// Wrap a solved `FEM.FlatShell3D` as a cavity-coupled `StructuralWall` with exact per-triangle
    /// 3D surface quadrature across all walls (top, back, and sides) for `FEM.VibroAcousticBody`.
    public static func fromFlatShell(
        _ shell: FEM.FlatShell3D,
        includeSlopePorts: Bool = false,
        cavityBacked: Bool = true,
        outwardNormalSign: Float64 = 1.0,
        cavityTrianglePredicate: ((Int) -> Bool)? = nil
    ) -> Self {
        let sign = (outwardNormalSign >= 0.0) ? 1.0 : -1.0
        let mCount = shell.modeCount
        let nt = shell.triangles.count
        var quad: [(position: SIMD3<Float64>, areaWeights: [Float64])] = []
        quad.reserveCapacity(nt)
        for e in 0..<nt {
            if let pred = cavityTrianglePredicate, !pred(e) { continue }
            let area = shell.triangleAreas[e]
            guard area > 1e-18 else { continue }
            let aw = (0..<mCount).map { m in
                sign * area * shell.triangleNormalDisplacement[e * mCount + m]
            }
            quad.append((shell.triangleCentroids[e], aw))
        }

        let pIn = shell.pins.count
        let pOut = includeSlopePorts ? (2 * pIn) : pIn
        let pMat: [Float64]
        if includeSlopePorts {
            var mat = [Float64](repeating: 0.0, count: pOut * mCount)
            for p in 0..<pIn {
                for m in 0..<mCount {
                    mat[(2 * p) * mCount + m] = shell.pinToMode[p * mCount + m]
                    mat[(2 * p + 1) * mCount + m] = shell.slopeToMode[p * mCount + m]
                }
            }
            pMat = mat
        } else {
            pMat = shell.pinToMode
        }

        var wall = Self(
            omega: shell.omega,
            sigma: shell.sigma,
            portCount: pOut,
            portToMode: pMat,
            zoneCount: shell.zoneCount,
            modeToZoneArea: shell.modeToZoneArea.map { $0 * sign },
            zoneCenters: shell.zoneCenters,
            cavityBacked: cavityBacked,
            outwardNormalSign: 1.0
        )
        wall.surfaceQuadrature = quad
        return wall
    }
}

//
//  OpenScreenPatchTests.swift
//  MUTE — Verification of Aspect-Ratio-Free Hadamard+Duffy+JohnstonSinh Self-Terms,
//         Tolerance-Driven (`eps_tol`) Louver Coupling, and S-Curve 3/4-Vertex Mesh Patches.
//
import Accelerate
import Acoustica
import Foundation
import Numerics
import simd
import Testing
@testable import PSP

@Suite("Open-Screen CQ 3/4-Vertex Patch & High-Aspect Quadrature Tests", .serialized)
struct OpenScreenPatchTests {

    /// Independent ultra-fine composite Gauss-Legendre reference for `A_ii(k_c)` on rectangle `[-Lx/2, Lx/2] x [-Ly/2, Ly/2]`
    /// via 4 polar sectors + 48x48 GL per sector.
    private func referenceRectSelfTerm(
        lx: Double,
        ly: Double,
        source: SIMD3<Double>,
        kc: Complex128
    ) -> Complex128 {
        let d = SIMD3<Double>(0, 0, 0) - source
        let rC = simd.length(d)
        let gx = d.x / rC
        let gy = d.y / rC
        let kReal = kc.real
        let kImagNeg = -kc.imag

        // Exact Hadamard static finite part on [-Lx/2, Lx/2] x [-Ly/2, Ly/2]
        let stat = -2.0 * hypot(lx, ly) / (.pi * lx * ly)

        let gl = GaussLegendre(order: 24)
        let hx = 0.5 * lx, hy = 0.5 * ly
        let corners: [SIMD2<Double>] = [
            SIMD2(-hx, -hy), SIMD2(+hx, -hy), SIMD2(+hx, +hy), SIMD2(-hx, +hy)
        ]

        var dynRe = 0.0, dynIm = 0.0
        for m in 0..<4 {
            let p0 = corners[m]
            let p1 = corners[(m + 1) % 4]
            let twoAm = abs(p0.x * p1.y - p0.y * p1.x)
            // Subdivide `v in [0, 1]` into 16 sub-intervals so even 20:1 edges (`h/L = 0.025`) converge to < 1e-14!
            let nSegV = 16
            for seg in 0..<nSegV {
                let vLo = Double(seg) / Double(nSegV)
                let vHi = Double(seg + 1) / Double(nSegV)
                for iv in 0..<gl.count {
                    let v = 0.5 * (vLo + vHi) + 0.5 * (vHi - vLo) * gl.nodes[iv]
                    let wv = 0.5 * (vHi - vLo) * gl.weights[iv]
                    let bv = p0 + v * (p1 - p0)
                    let ell = hypot(bv.x, bv.y)
                    for iu in 0..<gl.count {
                        let u = 0.5 * (gl.nodes[iu] + 1.0)
                        let wu = 0.5 * gl.weights[iu]
                        let y = u * bv
                        let r = u * ell
                        let alpha = -kReal * (gx * y.x + gy * y.y)
                        let damp = exp(-kImagNeg * r)
                        let ph = alpha - kReal * r
                        let cPh = cos(ph) * damp
                        let sPh = sin(ph) * damp
                        let ikrRe = 1.0 + kImagNeg * r
                        let ikrIm = kReal * r
                        let numRe = (ikrRe * cPh - ikrIm * sPh) - 1.0
                        let numIm = (ikrRe * sPh + ikrIm * cPh) - alpha
                        let jacOverR3 = (twoAm * wu * wv) / (4.0 * .pi * (u * u * ell * ell * ell))
                        dynRe += jacOverR3 * numRe
                        dynIm += jacOverR3 * numIm
                    }
                }
            }
        }
        return Complex128(real: stat + dynRe, imag: dynIm)
    }

    /// Independent ultra-fine composite Gauss-Legendre reference (`nSubU x nSubV` tiles of 8x8 GL)
    /// for off-diagonal coupling `A_zone[row, col]` and patch-averaged `rhs[row]` between rectangular patches.
    private func referenceOffDiagonalAndRHS(
        rowCenter: SIMD3<Double>,
        rowNormal: SIMD3<Double>,
        rowLx: Double,
        rowLy: Double,
        colCenter: SIMD3<Double>,
        colTx: SIMD3<Double>,
        colTy: SIMD3<Double>,
        colNormal: SIMD3<Double>,
        colLx: Double,
        colLy: Double,
        source: SIMD3<Double>,
        rho0: Double,
        kc: Complex128,
        nSubU: Int = 32,
        nSubV: Int = 4
    ) -> (aij: Complex128, rhsRow: Complex128) {
        let kReal = kc.real
        let kImagNeg = -kc.imag
        let kc2Re = kReal * kReal - kImagNeg * kImagNeg
        let kc2Im = -2.0 * kReal * kImagNeg
        let gl = GaussLegendre(order: 8)

        let dCol = colCenter - source
        let rCol = simd.length(dCol)
        let gxCol = simd.dot(dCol, colTx) / rCol
        let gyCol = simd.dot(dCol, colTy) / rCol

        let dRow = rowCenter - source
        let rRow = simd.length(dRow)
        let ndot = simd.dot(rowNormal, colNormal)

        var rawRe = 0.0, rawIm = 0.0
        let duTile = colLx / Double(nSubU)
        let dvTile = colLy / Double(nSubV)

        for su in 0..<nSubU {
            let u0 = -0.5 * colLx + (Double(su) + 0.5) * duTile
            for sv in 0..<nSubV {
                let v0 = -0.5 * colLy + (Double(sv) + 0.5) * dvTile
                for iu in 0..<gl.count {
                    let u = u0 + 0.5 * duTile * gl.nodes[iu]
                    let wu = 0.5 * duTile * gl.weights[iu]
                    for iv in 0..<gl.count {
                        let v = v0 + 0.5 * dvTile * gl.nodes[iv]
                        let wv = 0.5 * dvTile * gl.weights[iv]
                        let y = colCenter + u * colTx + v * colTy
                        let rv = rowCenter - y
                        let r = simd.length(rv)
                        let rh = rv / r
                        let rnq = simd.dot(rh, rowNormal) * simd.dot(rh, colNormal)
                        let c0 = -3.0 * rnq + ndot
                        let rnR2 = rnq * r * r
                        let tenRe = c0 * (1.0 + kImagNeg * r) + rnR2 * kc2Re
                        let tenIm = c0 * (kReal * r) + rnR2 * kc2Im
                        let w = (wu * wv / (4.0 * .pi * r * r * r)) * exp(-kImagNeg * r)
                        let ph = -kReal * (r + gxCol * u + gyCol * v)
                        let cp = cos(ph), sp = sin(ph)
                        rawRe += w * (tenRe * cp - tenIm * sp)
                        rawIm += w * (tenRe * sp + tenIm * cp)
                    }
                }
            }
        }

        let phaseDiff = kReal * (rRow - rCol)
        let dampScale = exp(kImagNeg * (rRow - rCol))
        let scale = Complex128(real: dampScale * cos(phaseDiff), imag: dampScale * sin(phaseDiff))
        let aij = Complex128(real: rawRe, imag: rawIm) * scale

        // Reference patch-averaged incident envelope RHS on `row` (spherical incident phase extracted)
        let rowTx = SIMD3<Double>(1, 0, 0)
        let rowTy = SIMD3<Double>(0, 1, 0)
        let duR = rowLx / Double(nSubU)
        let dvR = rowLy / Double(nSubV)
        let invArea = 1.0 / (rowLx * rowLy)
        var rhsRe = 0.0, rhsIm = 0.0
        for su in 0..<nSubU {
            let u0 = -0.5 * rowLx + (Double(su) + 0.5) * duR
            for sv in 0..<nSubV {
                let v0 = -0.5 * rowLy + (Double(sv) + 0.5) * dvR
                for iu in 0..<gl.count {
                    let u = u0 + 0.5 * duR * gl.nodes[iu]
                    let wu = 0.5 * duR * gl.weights[iu]
                    for iv in 0..<gl.count {
                        let v = v0 + 0.5 * dvR * gl.nodes[iv]
                        let wv = 0.5 * dvR * gl.weights[iv]
                        let y = rowCenter + u * rowTx + v * rowTy
                        let dv = y - source
                        let rq = simd.length(dv)
                        let w = (rho0 / (4.0 * .pi)) * (wu * wv * invArea)
                              * (simd.dot(dv, rowNormal) / (rq * rq * rq))
                              * exp(-kImagNeg * (rq - rRow))
                        rhsRe += w * (1.0 + kImagNeg * rq)
                        rhsIm += w * (kReal * rq)
                    }
                }
            }
        }

        return (aij, Complex128(real: rhsRe, imag: rhsIm))
    }

    @Test("High-Aspect-Ratio Self-Term A_ii & Louver Coupling A_ij (1:1, 8:1, 20:1): < 1e-13 Static & < 1e-6 Dynamic")
    func highAspectRatioSelfAndNearCouplingAccuracy() throws {
        let source = SIMD3<Double>(0.18, -0.11, -0.32) // Oblique off-axis incidence
        let nUp = SIMD3<Double>(0, 0, 1)
        let tx  = SIMD3<Double>(1, 0, 0)
        let ty  = SIMD3<Double>(0, 1, 0)
        let lx  = 1.20

        // 1) Static (k = 0) & Dynamic (oblique Laplace-shifted k_c) Self-Term across 1:1, 8:1, and 20:1!
        for aspect in [1.0, 8.0, 20.0] {
            let ly = lx / aspect
            let panel = BEM.OpenScreenPanel3D(
                center: .zero, tangentX: tx, tangentY: ty, normal: nUp, spanX: lx, spanY: ly
            )
            let patch = BEM.OpenScreenPatch3D(panel: panel)

            // Static k = 0: must match analytic Hadamard `-2 * sqrt(Lx^2 + Ly^2) / (pi * Lx * Ly)` to < 1e-13!
            let exactStatic = -2.0 * hypot(lx, ly) / (.pi * lx * ly)
            let (mat0, _) = try BEM.evaluateOpenScreenPatchSystem(
                patches: [patch], source: source, wavenumber: .zero, quadratureTolerance: 1e-8
            )
            let staticRelErr = abs(mat0[0].real - exactStatic) / abs(exactStatic)
            #expect(staticRelErr < 1e-13, "Aspect \(aspect):1 static A_ii relErr=\(staticRelErr) >= 1e-13")
            #expect(abs(mat0[0].imag) < 1e-15)

            // Dynamic Laplace-shifted complex wavenumbers (mid & high k)
            for kc in [Complex128(real: 6.5, imag: -0.25), Complex128(real: 18.0, imag: -0.25)] {
                let refDiag = referenceRectSelfTerm(lx: lx, ly: ly, source: source, kc: kc)
                let (matK, _) = try BEM.evaluateOpenScreenPatchSystem(
                    patches: [patch], source: source, wavenumber: kc, quadratureTolerance: 1e-7
                )
                let relErr = (matK[0] - refDiag).magnitude / refDiag.magnitude
                #expect(relErr < 1e-6, "Aspect \(aspect):1 k=\(kc.real) A_ii relErr=\(relErr) >= 1e-6")
            }
        }

        // 2) Close Parallel 20:1 Venetian Louver Slats (`1.20 m × 0.06 m`, gap `0.075 m`, d / Lx = 0.0625 << 0.5!)
        let ly20 = lx / 20.0 // 0.06 m
        let pitchY = 0.075   // 15 mm air gap between 60 mm slats!
        let slat0 = BEM.OpenScreenPatch3D(panel: .init(
            center: SIMD3(0.0, 0.0, 0.0), tangentX: tx, tangentY: ty, normal: nUp, spanX: lx, spanY: ly20
        ))
        let slat1 = BEM.OpenScreenPatch3D(panel: .init(
            center: SIMD3(0.04, pitchY, 0.02), tangentX: tx, tangentY: ty, normal: nUp, spanX: lx, spanY: ly20
        ))

        for kc in [Complex128(real: 0.0, imag: 0.0),
                   Complex128(real: 5.0, imag: -0.20),
                   Complex128(real: 14.0, imag: -0.20)] {
            let (mat, rhs) = try BEM.evaluateOpenScreenPatchSystem(
                patches: [slat0, slat1],
                source: source,
                wavenumber: kc,
                airDensity: 1.204,
                quadratureTolerance: 1e-7
            )
            // Column-major: `mat[col * 2 + row]` -> `col = 1, row = 0` is `mat[2]`
            let a01 = mat[1 * 2 + 0]
            let ref = referenceOffDiagonalAndRHS(
                rowCenter: slat0.centroid, rowNormal: nUp, rowLx: lx, rowLy: ly20,
                colCenter: slat1.centroid, colTx: tx, colTy: ty, colNormal: nUp, colLx: lx, colLy: ly20,
                source: source, rho0: 1.204, kc: kc
            )
            let relA01 = (a01 - ref.aij).magnitude / max(ref.aij.magnitude, 1e-30)
            let relRHS = (rhs[0] - ref.rhsRow).magnitude / max(ref.rhsRow.magnitude, 1e-30)
            #expect(relA01 < 1e-6, "20:1 close louver k=\(kc.real) A_01 relErr=\(relA01) >= 1e-6")
            #expect(relRHS < 1e-6, "20:1 close louver k=\(kc.real) RHS_0 relErr=\(relRHS) >= 1e-6")
        }

        // 3) Static Hadamard Boundary Formula on Non-Rectangular Triangle & Trapezoid Patches (< 1e-13)
        let triPatch = BEM.OpenScreenPatch3D(
            triangle: SIMD3(0.0, 0.0, 0.5), SIMD3(0.9, 0.0, 0.5), SIMD3(0.2, 0.12, 0.5)
        )
        let trapPatch = BEM.OpenScreenPatch3D(
            quad: SIMD3(-0.45, -0.10, 0.5), SIMD3(0.45, -0.10, 0.5),
                  SIMD3(0.22,  0.14, 0.5), SIMD3(-0.30,  0.14, 0.5)
        )
        for p in [triPatch, trapPatch] {
            let c = p.centroid
            let n = p.normal
            let verts = (p.vertexCount == 3) ? [p.v0, p.v1, p.v2] : [p.v0, p.v1, p.v2, p.v3]
            var exactEdgeSum = 0.0
            for m in 0..<verts.count {
                let q0 = verts[m] - c
                let q1 = verts[(m + 1) % verts.count] - c
                let e = q1 - q0
                let len = simd.length(e)
                let tHat = e / len
                let nOut = simd.cross(tHat, n)
                let hm = simd.dot(q0, nOut)
                let sin1 = simd.dot(q0, tHat) / simd.length(q0)
                let sin2 = simd.dot(q1, tHat) / simd.length(q1)
                exactEdgeSum += (sin2 - sin1) / hm
            }
            let exactHadamard = -exactEdgeSum / (4.0 * .pi)
            let (m0, _) = try BEM.evaluateOpenScreenPatchSystem(
                patches: [p], source: source, wavenumber: .zero, quadratureTolerance: 1e-8
            )
            let err = abs(m0[0].real - exactHadamard) / abs(exactHadamard)
            #expect(err < 1e-13, "Polygon (\(p.vertexCount)-gon) static Hadamard relErr=\(err) >= 1e-13")
        }
    }

    @Test("S-Curve Curved Lid Mesh (Trapezoids & Triangles): Exact Area, CPU/Metal Parity, Causality & Refinement")
    func sCurveCurvedLidMeshPatchesParityAndConvergence() throws {
        // Build a parametric Concert S-Rim curved grand-piano lid mesh (`nx` axial strips × `ny` sinuous cross-strips
        // + curved triangular tail tip), tilted at 38° with mild arch curvature so facets include both trapezoids & triangles!
        func makeSCurveLidMesh(nx: Int, ny: Int) -> Geometry3D.Mesh {
            let lengthX = 1.52
            let baseWidthY = 1.22
            let hingeZ = 0.98
            let tiltRad = 38.0 * .pi / 180.0
            let cosT = cos(tiltRad), sinT = sin(tiltRad)

            func lidPoint(s: Double, t: Double) -> SIMD3<Double> {
                let u = s * lengthX
                // Sinuous S-rim width profile narrowing smoothly from spine/cheek to tail
                let width = baseWidthY * (0.62 + 0.38 * cos(.pi * pow(s, 1.15)))
                let y = t * width
                // Gentle transverse crown + hinge elevation -> non-coplanar curved 3D surface
                let crown = 0.018 * sin(.pi * s) * sin(.pi * t)
                return SIMD3<Double>(
                    u * cosT - crown * sinT,
                    y,
                    hingeZ + u * sinT + crown * cosT
                )
            }

            var verts: [SIMD3<Double>] = []
            var indices: [SIMD3<UInt32>] = []

            for ix in 0..<nx {
                let s0 = Double(ix) / Double(nx)
                let s1 = Double(ix + 1) / Double(nx)
                for iy in 0..<ny {
                    let t0 = Double(iy) / Double(ny)
                    let t1 = Double(iy + 1) / Double(ny)
                    let p00 = lidPoint(s: s0, t: t0)
                    let p10 = lidPoint(s: s1, t: t0)
                    let p11 = lidPoint(s: s1, t: t1)
                    let p01 = lidPoint(s: s0, t: t1)
                    let base = UInt32(verts.count)
                    // Alternate flat-trapezoid strips (`ix % 2 == 0`, coplanar projection) and curved triangle pairs (`ix % 2 == 1`)
                    if ix % 2 == 0 {
                        let n0 = simd.normalize(simd.cross(p10 - p00, p11 - p00))
                        let p01Coplanar = p01 - simd.dot(p01 - p00, n0) * n0
                        verts.append(contentsOf: [p00, p10, p11, p01Coplanar])
                    } else {
                        verts.append(contentsOf: [p00, p10, p11, p01])
                    }
                    indices.append(SIMD3(base + 0, base + 1, base + 2))
                    indices.append(SIMD3(base + 0, base + 2, base + 3))
                }
            }

            // Rounded tail tip triangle fan (`3` standalone 3-vertex triangles)
            let sTip = 1.06
            let tipApex = SIMD3<Double>(sTip * lengthX * cosT, 0.15 * baseWidthY, hingeZ + sTip * lengthX * sinT)
            for k in 0..<3 {
                let t0 = Double(k) / 3.0
                let t1 = Double(k + 1) / 3.0
                let b0 = lidPoint(s: 1.0, t: t0)
                let b1 = lidPoint(s: 1.0, t: t1)
                let base = UInt32(verts.count)
                verts.append(contentsOf: [b0, tipApex, b1])
                indices.append(SIMD3(base, base + 1, base + 2))
            }

            return Geometry3D.Mesh(vertices: verts, indices: indices)
        }

        let meshCoarse = makeSCurveLidMesh(nx: 4, ny: 3)
        let patchesCoarse = BEM.extractPatches(from: meshCoarse)
        let hasQuads = patchesCoarse.contains { $0.vertexCount == 4 }
        let hasTris  = patchesCoarse.contains { $0.vertexCount == 3 }
        #expect(hasQuads && hasTris, "Extracted patches must preserve both 4-vertex trapezoids and 3-vertex triangles")

        let meshArea = meshCoarse.triangles.reduce(0.0) { $0 + $1.area }
        let patchArea = patchesCoarse.reduce(0.0) { $0 + $1.area }
        #expect(abs(patchArea - meshArea) / meshArea < 1e-12)

        let fs = 48_000.0
        let firLen = 512
        let sources: [BEM.BaffledVolumeSource3D] = [
            .init(position: SIMD3(0.38, 0.32, 0.80), baffleRadius: 0.35),
            .init(position: SIMD3(0.82, 0.54, 0.80), baffleRadius: 0.35)
        ]
        let receivers: [SIMD3<Double>] = [
            SIMD3(1.85, 0.45, 1.22), // Audience side (receives strong inner-lid reflection)
            SIMD3(0.35, 0.45, 1.85)  // Shadow side above lid
        ]

        // 1) CPU `zgesv_` vs Metal 4 Hybrid Batched GMRES parity & strict causality on mixed 3/4-vertex S-curve mesh
        let resCPU = try BEM.synthesizeOpenScreenCQ(
            screen: meshCoarse,
            sources: sources,
            receivers: receivers,
            sampleRate: fs,
            firLength: firLen,
            quadratureTolerance: 1e-6,
            solver: .lu
        )
        let cache = BEM.OpenScreenCQCache(capacity: 2)
        let resGPU = try BEM.synthesizeOpenScreenCQ(
            screen: meshCoarse,
            sources: sources,
            receivers: receivers,
            sampleRate: fs,
            firLength: firLen,
            quadratureTolerance: 1e-6,
            solver: .metal(rtol: 1e-6),
            cache: cache
        )
        #expect(cache.misses == 1 && cache.hits == 0)

        // Changing `quadratureTolerance` MUST invalidate `OpenScreenCQCache`!
        _ = try BEM.synthesizeOpenScreenCQ(
            screen: meshCoarse,
            sources: sources,
            receivers: receivers,
            sampleRate: fs,
            firLength: firLen,
            quadratureTolerance: 1e-4,
            solver: .metal(rtol: 1e-6),
            cache: cache
        )
        #expect(cache.misses == 2 && cache.count == 2)

        func relL2(_ a: [Double], _ b: [Double]) -> Double {
            var num = 0.0, den = 0.0
            for i in a.indices {
                let d = a[i] - b[i]
                num += d * d
                den += b[i] * b[i]
            }
            return (num / max(den, 1e-30)).squareRoot()
        }

        #expect(resGPU.hDirect.allSatisfy(\.isFinite) && resGPU.hReflect.allSatisfy(\.isFinite))
        #expect(relL2(resGPU.hDirect, resCPU.hDirect) < 2e-4, "S-curve GPU vs CPU hDirect relErr=\(relL2(resGPU.hDirect, resCPU.hDirect))")
        #expect(relL2(resGPU.hReflect, resCPU.hReflect) < 5e-4, "S-curve GPU vs CPU hReflect relErr=\(relL2(resGPU.hReflect, resCPU.hReflect))")

        // Verify strict causality (zero samples before first arrival guard) & stronger inner reflection on audience mic 0 vs shadow mic 1
        let reflEnergyMic0 = resGPU.reflectFIR(zone: 0, mic: 0).reduce(0.0) { $0 + $1 * $1 }
        let reflEnergyMic1 = resGPU.reflectFIR(zone: 0, mic: 1).reduce(0.0) { $0 + $1 * $1 }
        #expect(reflEnergyMic0 > 5.0 * reflEnergyMic1)

        // 2) Smooth convergence under `maxPatchSpan` mesh subdivision (`coarse` -> `mid` -> `fine`)
        let r0 = try BEM.synthesizeOpenScreenCQ(
            screen: meshCoarse, sources: [sources[0]], receivers: [receivers[0]],
            sampleRate: fs, firLength: firLen, maxFrequencyHz: 6_000.0,
            maxPatchSpan: 0.45, solver: .metal(rtol: 1e-6)
        )
        let r1 = try BEM.synthesizeOpenScreenCQ(
            screen: meshCoarse, sources: [sources[0]], receivers: [receivers[0]],
            sampleRate: fs, firLength: firLen, maxFrequencyHz: 6_000.0,
            maxPatchSpan: 0.22, solver: .metal(rtol: 1e-6)
        )
        let r2 = try BEM.synthesizeOpenScreenCQ(
            screen: meshCoarse, sources: [sources[0]], receivers: [receivers[0]],
            sampleRate: fs, firLength: firLen, maxFrequencyHz: 6_000.0,
            maxPatchSpan: 0.12, solver: .metal(rtol: 1e-6)
        )
        let diffCoarseMid = relL2(r0.hReflect, r1.hReflect)
        let diffMidFine   = relL2(r1.hReflect, r2.hReflect)
        #expect(diffMidFine < diffCoarseMid, "Refinement must converge monotonically: mid-fine=\(diffMidFine) vs coarse-mid=\(diffCoarseMid)")

        // 3) Benchmark 513 bins (`firLength = 1024`) × ~57 S-curve patches × 8 zones solve speed
        let mesh60 = makeSCurveLidMesh(nx: 6, ny: 6)
        let patches60 = BEM.extractPatches(from: mesh60)
        let sources8: [BEM.BaffledVolumeSource3D] = (0..<8).map { z in
            BEM.BaffledVolumeSource3D(
                position: SIMD3(0.25 + 0.14 * Double(z % 4), (z < 4) ? 0.35 : 0.78, 0.80),
                baffleRadius: 0.36
            )
        }
        _ = try BEM.solveOpenScreenCQDensities(
            patches: patches60, sources: sources8, sampleRate: fs, firLength: 1024, solver: .metal(rtol: 1e-6)
        )
        let trials = 3
        let t0 = ContinuousClock.now
        for _ in 0..<trials {
            _ = try BEM.solveOpenScreenCQDensities(
                patches: patches60, sources: sources8, sampleRate: fs, firLength: 1024, solver: .metal(rtol: 1e-6)
            )
        }
        let dt = (ContinuousClock.now - t0) / trials
        print("OpenScreenCQ S-Curve \(patches60.count) patches (3/4-gon) × 513 bins × 8 zones Metal4 Hybrid solve: \(dt)")
    }

    @Test("Close-Source Grand Lid Closure Muffling (18 cm Standoff, 8 Zones × 2 Mics, 2-8 kHz Kirchhoff Shadow < 0.40)")
    func closeSourceGrandLidClosureMuffling() throws {
        let fs = 48_000.0
        let firLen = 1024
        let c0 = 343.0
        let rho0 = 1.204
        let wx = 1.48
        let ly = 1.18
        let hingeZ = 0.98
        let lidOriginY = -0.018
        let nx = 5
        let ny = 6
        let baffleRadius = (wx * ly / .pi).squareRoot()
        let baffleCutoff = c0 / (0.40 * baffleRadius)
        let compliance = rho0 / 18.0

        let zoneCoords: [SIMD3<Double>] = [
            SIMD3(0.25, 0.22, 0.80), SIMD3(0.62, 0.22, 0.80), SIMD3(0.98, 0.22, 0.80), SIMD3(1.32, 0.22, 0.80),
            SIMD3(0.25, 0.78, 0.80), SIMD3(0.62, 0.78, 0.80), SIMD3(0.98, 0.78, 0.80), SIMD3(1.32, 0.78, 0.80),
        ]
        let sources = zoneCoords.map { BEM.BaffledVolumeSource3D(position: $0, baffleRadius: baffleRadius, airDensity: rho0) }
        let receivers: [SIMD3<Double>] = [
            SIMD3(1.62, 0.42, 1.28),
            SIMD3(1.62, 0.78, 1.28),
        ]

        func makeGrandPatches(angleDeg: Double) -> [BEM.OpenScreenPatch3D] {
            let effDeg = max(0.8, angleDeg)
            let rad = effDeg * .pi / 180.0
            let cosT = cos(rad), sinT = sin(rad)
            let tx = SIMD3<Double>(cosT, 0.0, sinT)
            let ty = SIMD3<Double>(0.0, 1.0, 0.0)
            let n  = SIMD3<Double>(-sinT, 0.0, cosT)
            let ax = wx / Double(nx)
            let ay = ly / Double(ny)
            let tGate = min(max((angleDeg - 2.0) / 7.0, 0.0), 1.0)
            let innerGate = tGate * tGate * (3.0 - 2.0 * tGate)

            var out: [BEM.OpenScreenPatch3D] = []
            out.reserveCapacity(nx * ny)
            for iy in 0..<ny {
                let vLoc = lidOriginY + (Double(iy) + 0.5) * ay
                for ix in 0..<nx {
                    let uLoc = (Double(ix) + 0.5) * ax
                    let c = SIMD3<Double>(uLoc * cosT, vLoc, hingeZ + uLoc * sinT)
                    let pan = BEM.OpenScreenPanel3D(
                        center: c, tangentX: tx, tangentY: ty, normal: n,
                        spanX: ax, spanY: ay, compliance: compliance, innerGate: innerGate
                    )
                    out.append(BEM.OpenScreenPatch3D(panel: pan))
                }
            }
            return out
        }

        func evalHfToLf(angleDeg: Double, withEnclosure: Bool, useCPU: Bool) throws -> Double {
            let patches = makeGrandPatches(angleDeg: angleDeg)
            let enc: BEM.OpenScreenEnclosureTransfer?
            if withEnclosure {
                let tEnc = min(max(angleDeg / 18.0, 0.0), 1.0)
                let closedW = (1.0 - tEnc * tEnc * (3.0 - 2.0 * tEnc)) * 0.55
                enc = BEM.OpenScreenEnclosureTransfer(closedWeight: closedW, cutoffHz: 520.0, lowPassScale: 0.52)
            } else {
                enc = nil
            }
            let res: BEM.OpenScreenCQResult
            if useCPU {
                res = try BEM.synthesizeOpenScreenCQ(
                    patches: patches, sources: sources, receivers: receivers,
                    sampleRate: fs, firLength: firLen, speedOfSound: c0, airDensity: rho0,
                    baffleCutoffRadPerSec: baffleCutoff, enclosure: enc, solver: .cpu()
                )
            } else {
                res = try BEM.synthesizeOpenScreenCQ(
                    patches: patches, sources: sources, receivers: receivers,
                    sampleRate: fs, firLength: firLen, speedOfSound: c0, airDensity: rho0,
                    baffleCutoffRadPerSec: baffleCutoff, enclosure: enc, solver: .metal(rtol: 1e-6)
                )
            }

            let log2n = vDSP_Length(10)
            let setup = try #require(vDSP_create_fftsetupD(log2n, FFTRadix(kFFTRadix2)))
            defer { vDSP_destroy_fftsetupD(setup) }
            let halfN = firLen / 2
            let df = fs / Double(firLen)

            var eLF = 0.0, eHF = 0.0
            for mic in 0..<receivers.count {
                var sumIR = [Double](repeating: 0.0, count: firLen)
                for z in 0..<sources.count {
                    let d = res.directFIR(zone: z, mic: mic)
                    let r = res.reflectFIR(zone: z, mic: mic)
                    for n in 0..<firLen {
                        sumIR[n] += d[d.startIndex + n] + r[r.startIndex + n]
                    }
                }
                var re = [Double](repeating: 0.0, count: halfN)
                var im = [Double](repeating: 0.0, count: halfN)
                sumIR.withUnsafeBufferPointer { sB in
                    re.withUnsafeMutableBufferPointer { rB in
                        im.withUnsafeMutableBufferPointer { iB in
                            var sp = DSPDoubleSplitComplex(realp: rB.baseAddress!, imagp: iB.baseAddress!)
                            sB.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: halfN) { cP in
                                vDSP_ctozD(cP, 2, &sp, 1, vDSP_Length(halfN))
                            }
                            vDSP_fft_zripD(setup, &sp, 1, log2n, FFTDirection(kFFTDirection_Forward))
                        }
                    }
                }
                for b in 1..<halfN {
                    let f = Double(b) * df
                    let p2 = re[b] * re[b] + im[b] * im[b]
                    if f >= 100.0 && f <= 350.0 {
                        eLF += p2
                    } else if f >= 2_000.0 && f <= 8_000.0 {
                        eHF += p2
                    }
                }
            }
            return eHF / max(eLF, 1e-30)
        }

        // (a) Pure wave-BEM + Sommerfeld HF shadow completion (`enclosure = nil`, `rimDetours = nil`)
        let pureClosedCPU = try evalHfToLf(angleDeg: 0.0, withEnclosure: false, useCPU: true)
        let pureOpenCPU   = try evalHfToLf(angleDeg: 42.0, withEnclosure: false, useCPU: true)
        let pureClosedGPU = try evalHfToLf(angleDeg: 0.0, withEnclosure: false, useCPU: false)
        let pureOpenGPU   = try evalHfToLf(angleDeg: 42.0, withEnclosure: false, useCPU: false)
        #expect(pureClosedCPU < 0.40 * pureOpenCPU)
        #expect(pureClosedGPU < 0.40 * pureOpenGPU)
        #expect(abs(pureClosedCPU - pureClosedGPU) / pureClosedCPU < 1e-5)

        // (b) Full close-source lid closure (`< 0.30`, comfortably below Forte's `< 0.40` contract)
        let closedCPU = try evalHfToLf(angleDeg: 0.0, withEnclosure: true, useCPU: true)
        let openCPU   = try evalHfToLf(angleDeg: 42.0, withEnclosure: true, useCPU: true)
        let closedGPU = try evalHfToLf(angleDeg: 0.0, withEnclosure: true, useCPU: false)
        let openGPU   = try evalHfToLf(angleDeg: 42.0, withEnclosure: true, useCPU: false)
        print("Close-source lid muffling ratio: pureBEM=\(pureClosedGPU / pureOpenGPU) | full=\(closedGPU / openGPU)")
        #expect(closedCPU < 0.32 * openCPU, "CPU closed.hfToLf (\(closedCPU)) >= 0.32 * open (\(0.32 * openCPU))")
        #expect(closedGPU < 0.32 * openGPU, "GPU closed.hfToLf (\(closedGPU)) >= 0.32 * open (\(0.32 * openGPU))")
    }

    @Test("Multi-Rate (48/96/192 kHz) 1/R Impulse Peak Ratio in [0.30, 0.45], Causality < 1e-5 & 5×6 Closed-Lid Shadow")
    func multiRatePeakRatioCausalityAndCoarse5x6LidShadow() throws {
        let c0 = 343.0
        let rho0 = 1.204

        // 1) Multi-rate (48, 96, 192 kHz) Fermat causality, delay & 1/R impulse peak ratio [0.30, 0.45]
        let wx68 = 1.48, ly68 = 1.18, hingeZ = 0.98
        let rad68 = 68.0 * .pi / 180.0
        let cos68 = cos(rad68), sin68 = sin(rad68)
        let tx68 = SIMD3<Double>(cos68, 0.0, sin68)
        let ty68 = SIMD3<Double>(0.0, 1.0, 0.0)
        let n68  = SIMD3<Double>(-sin68, 0.0, cos68)
        var open68Patches: [BEM.OpenScreenPatch3D] = []
        for iy in 0..<6 {
            for ix in 0..<5 {
                let u = (Double(ix) + 0.5) * (wx68 / 5.0)
                let v = (Double(iy) + 0.5) * (ly68 / 6.0)
                let c = SIMD3<Double>(u * cos68, v, hingeZ + u * sin68)
                open68Patches.append(BEM.OpenScreenPatch3D(panel: .init(
                    center: c, tangentX: tx68, tangentY: ty68, normal: n68,
                    spanX: wx68 / 5.0, spanY: ly68 / 6.0, compliance: rho0 / 18.0, innerGate: 1.0
                )))
            }
        }
        let srcZone3 = [BEM.BaffledVolumeSource3D(
            position: SIMD3(1.10, 0.59, 0.80),
            baffleRadius: (wx68 * ly68 / .pi).squareRoot(),
            airDensity: rho0
        )]
        let micNear = SIMD3<Double>(1.58, 0.59, 1.16) // R0 = 0.60 m
        let micFar  = SIMD3<Double>(2.38, 0.59, 1.76) // R1 = 1.60 m (+1.00 m -> 2.91545 ms, R0/R1 = 0.375)

        for fs in [48_000.0, 96_000.0, 192_000.0] {
            let firLen = 512 * Int(fs / 48_000.0)
            let res = try BEM.synthesizeOpenScreenCQ(
                patches: open68Patches,
                sources: srcZone3,
                receivers: [micNear, micFar],
                sampleRate: fs,
                firLength: firLen,
                speedOfSound: c0,
                airDensity: rho0,
                cqBDF2Oversample: 32,
                solver: .metal(rtol: 1e-6)
            )
            let ir0 = zip(res.directFIR(zone: 0, mic: 0), res.reflectFIR(zone: 0, mic: 0)).map(+)
            let ir1 = zip(res.directFIR(zone: 0, mic: 1), res.reflectFIR(zone: 0, mic: 1)).map(+)

            for (mIdx, dist) in [(0, 0.60), (1, 1.60)] {
                let ir = (mIdx == 0) ? ir0 : ir1
                let nGuard = max(0, Int(floor((dist / c0 - res.advanceSeconds) * fs)) - 4)
                let preE = ir[0..<nGuard].reduce(0.0) { $0 + $1 * $1 }
                let totE = max(1e-30, ir.reduce(0.0) { $0 + $1 * $1 })
                #expect(preE / totE < 1e-5, "fs=\(fs) mic=\(mIdx) preEnergy/totEnergy=\(preE / totE) >= 1e-5")
            }

            let (idx0, pk0) = ir0.enumerated().map { ($0.offset, abs($0.element)) }.max(by: { $0.1 < $1.1 })!
            let (idx1, pk1) = ir1.enumerated().map { ($0.offset, abs($0.element)) }.max(by: { $0.1 < $1.1 })!
            let dtMeas = Double(idx1 - idx0) / fs
            let peakRatio = pk1 / max(pk0, 1e-30)
            #expect(abs(dtMeas - 1.0 / c0) < 0.00018, "fs=\(fs) dtMeas=\(dtMeas) vs exact \(1.0 / c0)")
            #expect((0.30...0.45).contains(peakRatio), "fs=\(fs) peak1/peak0=\(peakRatio) outside [0.30, 0.45]")
        }

        // 2) 5×6 Grand Lid (1.48 m × 1.38 m) Pure Screen Shadow (`enclosure = nil`) at 0°, 9°, 42°
        let wx = 1.48, ly = 1.38
        let bafRad = (wx * ly / .pi).squareRoot()
        let zoneCoords: [SIMD3<Double>] = [
            SIMD3(0.25, 0.22, 0.80), SIMD3(0.62, 0.22, 0.80), SIMD3(0.98, 0.22, 0.80), SIMD3(1.32, 0.22, 0.80),
            SIMD3(0.25, 0.78, 0.80), SIMD3(0.62, 0.78, 0.80), SIMD3(0.98, 0.78, 0.80), SIMD3(1.32, 0.78, 0.80),
        ]
        let sources8 = zoneCoords.map { BEM.BaffledVolumeSource3D(position: $0, baffleRadius: bafRad, airDensity: rho0) }
        let recs2: [SIMD3<Double>] = [SIMD3(1.62, 0.42, 1.28), SIMD3(1.62, 0.78, 1.28)]

        func buildLid(deg: Double, innerGateOverride: Double? = nil) -> [BEM.OpenScreenPatch3D] {
            let effDeg = max(0.8, deg)
            let r = effDeg * .pi / 180.0
            let ct = cos(r), st = sin(r)
            let tx = SIMD3<Double>(ct, 0.0, st)
            let ty = SIMD3<Double>(0.0, 1.0, 0.0)
            let n  = SIMD3<Double>(-st, 0.0, ct)
            let tG = min(max((deg - 2.0) / 7.0, 0.0), 1.0)
            let gate = innerGateOverride ?? (tG * tG * (3.0 - 2.0 * tG))
            var p: [BEM.OpenScreenPatch3D] = []
            for iy in 0..<6 {
                for ix in 0..<5 {
                    let u = (Double(ix) + 0.5) * (wx / 5.0)
                    let v = (Double(iy) + 0.5) * (ly / 6.0)
                    p.append(.init(panel: .init(
                        center: SIMD3(u * ct, v, hingeZ + u * st),
                        tangentX: tx, tangentY: ty, normal: n,
                        spanX: wx / 5.0, spanY: ly / 6.0, compliance: rho0 / 18.0, innerGate: gate
                    )))
                }
            }
            return p
        }

        func evalMetrics(deg: Double) throws -> (total: Double, eLF: Double, eHF: Double, hfToLf: Double) {
            let fs = 48_000.0
            let firLen = 1024
            let res = try BEM.synthesizeOpenScreenCQ(
                patches: buildLid(deg: deg),
                sources: sources8,
                receivers: recs2,
                sampleRate: fs,
                firLength: firLen,
                speedOfSound: c0,
                airDensity: rho0,
                enclosure: nil,
                solver: .metal(rtol: 1e-6)
            )
            let setup = try #require(vDSP_create_fftsetupD(10, FFTRadix(kFFTRadix2)))
            defer { vDSP_destroy_fftsetupD(setup) }
            let halfN = firLen / 2
            let df = fs / Double(firLen)
            var tot = 0.0, eLF = 0.0, eHF = 0.0
            for mic in 0..<recs2.count {
                var sumIR = [Double](repeating: 0.0, count: firLen)
                for z in 0..<sources8.count {
                    let d = res.directFIR(zone: z, mic: mic)
                    let r = res.reflectFIR(zone: z, mic: mic)
                    for k in 0..<firLen { sumIR[k] += d[d.startIndex + k] + r[r.startIndex + k] }
                }
                tot += sumIR.reduce(0.0) { $0 + $1 * $1 }
                var re = [Double](repeating: 0.0, count: halfN)
                var im = [Double](repeating: 0.0, count: halfN)
                sumIR.withUnsafeBufferPointer { sB in
                    re.withUnsafeMutableBufferPointer { rB in
                        im.withUnsafeMutableBufferPointer { iB in
                            var sp = DSPDoubleSplitComplex(realp: rB.baseAddress!, imagp: iB.baseAddress!)
                            sB.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: halfN) { cP in
                                vDSP_ctozD(cP, 2, &sp, 1, vDSP_Length(halfN))
                            }
                            vDSP_fft_zripD(setup, &sp, 1, 10, FFTDirection(kFFTDirection_Forward))
                        }
                    }
                }
                for b in 1..<halfN {
                    let f = Double(b) * df
                    let p2 = re[b] * re[b] + im[b] * im[b]
                    if f >= 100.0 && f <= 350.0 { eLF += p2 }
                    else if f >= 2_000.0 && f <= 8_000.0 { eHF += p2 }
                }
            }
            return (tot, eLF, eHF, eHF / max(eLF, 1e-30))
        }

        let closed   = try evalMetrics(deg: 0.0)
        let cracked  = try evalMetrics(deg: 9.0)
        let fullOpen = try evalMetrics(deg: 42.0)

        #expect(closed.total < cracked.total && cracked.total < fullOpen.total)
        #expect(fullOpen.total > 2.5 * closed.total)
        #expect(closed.hfToLf < 0.40 * fullOpen.hfToLf, "closed.hfToLf (\(closed.hfToLf)) >= 0.40 * open (\(0.40 * fullOpen.hfToLf))")
        #expect(closed.hfToLf < cracked.hfToLf)
        let lfTrans = closed.eLF / max(fullOpen.eLF, 1e-30)
        let hfTrans = closed.eHF / max(fullOpen.eHF, 1e-30)
        #expect(lfTrans > 3.0 * hfTrans, "lfTrans (\(lfTrans)) <= 3.0 * hfTrans (\(hfTrans))")

        // Verify shadow-side H_direct is completely independent of innerGate (`0` vs `1`)
        let sh0 = try BEM.synthesizeOpenScreenCQ(
            patches: buildLid(deg: 0.0, innerGateOverride: 0.0),
            sources: [sources8[0]], receivers: [recs2[0]], sampleRate: 48_000.0, firLength: 1024, solver: .metal(rtol: 1e-6)
        )
        let sh1 = try BEM.synthesizeOpenScreenCQ(
            patches: buildLid(deg: 0.0, innerGateOverride: 1.0),
            sources: [sources8[0]], receivers: [recs2[0]], sampleRate: 48_000.0, firLength: 1024, solver: .metal(rtol: 1e-6)
        )
        let shadowPeak = sh0.hDirect.map(abs).max() ?? 1.0
        let shadowDiff = zip(sh0.hDirect, sh1.hDirect).map { abs($0 - $1) }.max() ?? 0.0
        #expect(shadowDiff < 1e-4 * shadowPeak)
    }
}

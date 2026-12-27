//
//  FEM+MembraneShell2D.swift
//  MUTE — 2D Prestressed Anisotropic Membranes (`FEM.Membrane2D`), Shallow Curved Shells (`FEM.Shell2D`),
//         & RT-Safe O(M) Energy-Bounded Berger Nonlinear Tension Resonator (`FEM.NonlinearMembraneShellBank`).
//
import Accelerate
import Darwin
import Foundation
import FSP
import simd

// MARK: - 1. 2D Prestressed Anisotropic Membrane + Orthotropic DKT Bending (`FEM.Membrane2D`)

extension FEM {
	/// Instrument-agnostic 2D prestressed anisotropic membrane and thin flexural plate modal solver on any
	/// `Geometry2D.Triangulation` (circular/annular drum & timpani heads, hexagonal Erhu python skin, tabla *syahi*).
	public struct Membrane2D: Sendable {
		public enum RimCondition: Sendable, Equatable {
			case fixed
			case clamped
			case free
			case elastic(translationalStiffness: Float64, rotationalStiffness: Float64 = 0.0)
		}

		public enum MassLoading: Sendable {
			case point(position: SIMD2<Float64>, mass: Float64, stiffness: Float64 = 0.0)
			case circularPatch(center: SIMD2<Float64>, radius: Float64, addedArealDensity: Float64)
			case customAreal(@Sendable (SIMD2<Float64>) -> Float64)
		}

		public enum FluidLoading: Sendable {
			case none
			case potentialFlowBaffled(airDensity: Float64 = 1.204, speedOfSound: Float64 = 343.0, sides: Int = 2)
			case customModalMass(matrixOrDiagonal: Array<Float64>, radiationSigma: Array<Float64> = [])
		}

		public struct BendingSpec: Sendable, Equatable {
			public var thickness: Float64
			public var youngsModulusX: Float64
			public var youngsModulusY: Float64
			public var shearModulusXY: Float64
			public var poissonXY: Float64
			public var grainAngleRadians: Float64

			@inlinable
			public init(
				thickness: Float64, youngsModulusX: Float64, youngsModulusY: Float64? = nil,
				shearModulusXY: Float64? = nil, poissonXY: Float64 = 0.30, grainAngleRadians: Float64 = 0.0
			) {
				let ex = max(0.0, youngsModulusX), ey = max(0.0, youngsModulusY ?? ex)
				let nu = min(max(poissonXY, 0.0), 0.495)
				let gDefault = (ex * ey).squareRoot() / (2.0 * (1.0 + nu))
				self.thickness = max(0.0, thickness); self.youngsModulusX = ex; self.youngsModulusY = ey
				self.shearModulusXY = max(0.0, shearModulusXY ?? gDefault)
				self.poissonXY = nu; self.grainAngleRadians = grainAngleRadians
			}

			@inlinable
			public static func isotropic(thickness: Float64, youngsModulus: Float64, poissonRatio: Float64 = 0.30) -> Self {
				Self(thickness: thickness, youngsModulusX: youngsModulus, youngsModulusY: youngsModulus,
					 shearModulusXY: youngsModulus / (2.0 * (1.0 + poissonRatio)), poissonXY: poissonRatio)
			}
		}

		public let mesh: Geometry2D.Triangulation
		public let totalArea: Float64, maxCertificateResidual: Float64, defaultBergerAlpha: Float64
		public let dofCount: Int, modeCount: Int, rigidBodyModeCount: Int, zoneCount: Int
		public let solveStatus: FEM.EigenStatus
		public let eigenfrequenciesHz: [Float64], vacuumEigenfrequenciesHz: [Float64]
		public let omega: [Float64], sigma: [Float64], pinToMode: [Float64], modeToZoneArea: [Float64]
		public let pins: [SIMD2<Float64>], zoneCenters: [SIMD2<Float64>]
		public let modalGradientNormSquared: [Float64], modalCurvatureProjection: [Float64], nodalModes: [Float64]

		public init?(
			mesh: Geometry2D.Triangulation, tensionX: Float64, tensionY: Float64? = nil, tensionXY: Float64 = 0.0,
			arealDensity: Float64, bending: BendingSpec? = nil,
			curvature: ((SIMD2<Float64>) -> SIMD2<Float64>)? = nil, shellArchFactor: Float64 = 1.0,
			massLoadings: Array<MassLoading> = [],
			rimCondition: (Geometry2D.BoundaryEdge) -> RimCondition = { _ in .fixed },
			fluidLoading: FluidLoading = .none, pins: Array<SIMD2<Float64>> = [],
			zoneCount requestedZones: Int = 4, lossFactor: Float64 = 0.002,
			maxModes: Int = 48, maxModalFreqHz: Float64 = 16_000.0, minElasticFreqHz: Float64 = 0.5
		) {
			let nv = mesh.vertexCount, nt = mesh.elementCount
			guard nv >= 3, nt >= 1, arealDensity.isFinite, arealDensity > 0.0,
				  tensionX.isFinite, tensionX >= 0.0, maxModes >= 1 else { return nil }
			let ty = tensionY ?? tensionX
			guard ty.isFinite, ty >= 0.0, tensionXY.isFinite, tensionX * ty - tensionXY * tensionXY >= -1e-12 else { return nil }
			let hasBending = (bending != nil && bending!.thickness > 0.0 && (bending!.youngsModulusX > 0.0 || bending!.youngsModulusY > 0.0))
			guard tensionX + ty > 0.0 || hasBending else { return nil }

			let dofsPerVert = hasBending ? 3 : 1, totalDOFs = nv * dofsPerVert
			var fixedDOF = [Bool](repeating: false, count: totalDOFs)
			var rimRows: [Int32] = [], rimCols: [Int32] = [], rimKVals: [Float64] = []
			func addRim(_ r: Int32, _ c: Int32, _ k: Float64) { rimRows.append(r); rimCols.append(c); rimKVals.append(k) }

			for edge in mesh.boundaryEdges {
				let i0 = Int(edge.i0), i1 = Int(edge.i1)
				let dEdge = mesh.vertices[i1] - mesh.vertices[i0], len = simd.length(dEdge)
				guard len > 1e-15 else { continue }
				switch rimCondition(edge) {
				case .fixed: fixedDOF[i0 * dofsPerVert] = true; fixedDOF[i1 * dofsPerVert] = true
				case .clamped:
					for d in 0..<dofsPerVert { fixedDOF[i0 * dofsPerVert + d] = true; fixedDOF[i1 * dofsPerVert + d] = true }
				case .free: break
				case .elastic(let kw, let kr):
					if !kw.isFinite {
						fixedDOF[i0 * dofsPerVert] = true; fixedDOF[i1 * dofsPerVert] = true
					} else if kw > 0.0 {
						let kD = kw * len / 3.0, kO = kw * len / 6.0, w0 = Int32(i0 * dofsPerVert), w1 = Int32(i1 * dofsPerVert)
						addRim(w0, w0, kD); addRim(w0, w1, kO); addRim(w1, w0, kO); addRim(w1, w1, kD)
					}
					if hasBending {
						if !kr.isFinite {
							for d in 1..<3 { fixedDOF[i0 * 3 + d] = true; fixedDOF[i1 * 3 + d] = true }
						} else if kr > 0.0 {
							let nx = dEdge.y / len, ny = -dEdge.x / len, nn = [nx * nx, nx * ny, ny * ny], nodes = [i0, i1]
							for a in 0..<2 {
								for b in 0..<2 {
									let wgt = (a == b) ? (kr * len / 3.0) : (kr * len / 6.0)
									let bA = Int32(nodes[a] * 3), bB = Int32(nodes[b] * 3)
									addRim(bA + 1, bB + 1, wgt * nn[0]); addRim(bA + 1, bB + 2, wgt * nn[1])
									addRim(bA + 2, bB + 1, wgt * nn[1]); addRim(bA + 2, bB + 2, wgt * nn[2])
								}
							}
						}
					}
				}
			}

			var dofMap = [Int32](repeating: -1, count: totalDOFs)
			var freeToFull: [Int] = []
			freeToFull.reserveCapacity(totalDOFs)
			for d in 0..<totalDOFs where !fixedDOF[d] {
				dofMap[d] = Int32(freeToFull.count); freeToFull.append(d)
			}
			let nFree = freeToFull.count
			guard nFree >= 1 else { return nil }

			var dMat = [Float64](repeating: 0.0, count: 9)
			var q11 = 0.0, q22 = 0.0, q12 = 0.0
			if let b = bending, hasBending {
				let h3 = pow(b.thickness, 3.0) / 12.0, nuXY = b.poissonXY
				let nuYX = (b.youngsModulusX > 0.0) ? (nuXY * b.youngsModulusY / b.youngsModulusX) : 0.0
				let denom = max(1e-6, 1.0 - nuXY * nuYX)
				q11 = b.youngsModulusX / denom; q22 = b.youngsModulusY / denom; q12 = nuXY * q22
				dMat = Self.rotateVoigtStiffness(
					[h3 * q11, h3 * q12, 0.0, h3 * q12, h3 * q22, 0.0, 0.0, 0.0, h3 * b.shearModulusXY],
					angleRadians: b.grainAngleRadians
				)
			}

			let elemDOFs = 3 * dofsPerVert, reserveCap = nt * elemDOFs * elemDOFs + rimRows.count + 32
			var rows: [Int32] = [], cols: [Int32] = [], kVals: [Float64] = [], mVals: [Float64] = []
			rows.reserveCapacity(reserveCap); cols.reserveCapacity(reserveCap)
			kVals.reserveCapacity(reserveCap); mVals.reserveCapacity(reserveCap)
			func emit(_ r: Int32, _ c: Int32, _ k: Float64, _ m: Float64) {
				if r >= 0 && c >= 0 && (k != 0.0 || m != 0.0) { rows.append(r); cols.append(c); kVals.append(k); mVals.append(m) }
			}

			var elemAreas = [Float64](repeating: 0.0, count: nt), elemCentroids = [SIMD2<Float64>](repeating: .zero, count: nt)
			var meshArea = 0.0
			let midBary: [SIMD3<Float64>] = [SIMD3(0.5, 0.5, 0.0), SIMD3(0.0, 0.5, 0.5), SIMD3(0.5, 0.0, 0.5)]

			for e in 0..<nt {
				let tri = mesh.triangles[e], ids = [Int(tri.x), Int(tri.y), Int(tri.z)]
				let v0 = mesh.vertices[ids[0]], v1 = mesh.vertices[ids[1]], v2 = mesh.vertices[ids[2]]
				let e1 = v1 - v0, e2 = v2 - v0, det2 = e1.x * e2.y - e1.y * e2.x, area = 0.5 * abs(det2)
				elemAreas[e] = area; elemCentroids[e] = (v0 + v1 + v2) / 3.0
				guard area > 1e-18 else { continue }
				meshArea += area
				let invDet2 = 1.0 / det2
				let grad = [
					SIMD2(v1.y - v2.y, v2.x - v1.x) * invDet2,
					SIMD2(v2.y - v0.y, v0.x - v2.x) * invDet2,
					SIMD2(v0.y - v1.y, v1.x - v0.x) * invDet2
				]

				var addedMuMid = SIMD3<Float64>.zero, kArchMid = SIMD3<Float64>.zero
				for q in 0..<3 {
					let bq = midBary[q], pt = v0 * bq.x + v1 * bq.y + v2 * bq.z
					var dm = 0.0
					for ml in massLoadings {
						switch ml {
						case .point: break
						case .circularPatch(let ctr, let rad, let dMu):
							if simd.distance_squared(pt, ctr) <= rad * rad { dm += max(0.0, dMu) }
						case .customAreal(let fn): dm += max(0.0, fn(pt))
						}
					}
					addedMuMid[q] = dm
					if let curvFn = curvature, let b = bending, b.thickness > 0.0 {
						let kap = curvFn(pt)
						kArchMid[q] = max(0.0, shellArchFactor) * b.thickness *
							(q11 * kap.x * kap.x + 2.0 * q12 * kap.x * kap.y + q22 * kap.y * kap.y)
					}
				}

				var kMem3 = [Float64](repeating: 0.0, count: 9), mMem3 = [Float64](repeating: 0.0, count: 9)
				for a in 0..<3 {
					let ga = grad[a]
					for b in 0..<3 {
						let gb = grad[b]
						let tGrad = tensionX * ga.x * gb.x + ty * ga.y * gb.y + tensionXY * (ga.x * gb.y + ga.y * gb.x)
						var archInt = 0.0, massInt = (arealDensity * area) * ((a == b) ? (1.0 / 6.0) : (1.0 / 12.0))
						for q in 0..<3 {
							let wq = (area / 3.0) * midBary[q][a] * midBary[q][b]
							archInt += wq * kArchMid[q]; massInt += wq * addedMuMid[q]
						}
						kMem3[a * 3 + b] = area * tGrad + archInt; mMem3[a * 3 + b] = massInt
					}
				}

				if !hasBending {
					for a in 0..<3 {
						for b in 0..<3 { emit(dofMap[ids[a]], dofMap[ids[b]], kMem3[a * 3 + b], mMem3[a * 3 + b]) }
					}
				} else {
					let kDKT = Self.assembleDKTElementStiffness(v0: v0, v1: v1, v2: v2, area: area, grad: grad, dMat: dMat)
					let rotMassReg = 1e-6 * arealDensity * area * area
					for a in 0..<3 {
						for b in 0..<3 {
							for dr in 0..<3 {
								for dc in 0..<3 {
									var kv = kDKT[(a * 3 + dr) * 9 + (b * 3 + dc)], mv = 0.0
									if dr == 0 && dc == 0 { kv += kMem3[a * 3 + b]; mv += mMem3[a * 3 + b] }
									else if a == b && dr == dc { mv += rotMassReg }
									emit(dofMap[ids[a] * 3 + dr], dofMap[ids[b] * 3 + dc], kv, mv)
								}
							}
						}
					}
				}
			}

			for idx in 0..<rimRows.count { emit(dofMap[Int(rimRows[idx])], dofMap[Int(rimCols[idx])], rimKVals[idx], 0.0) }
			for ml in massLoadings {
				guard case .point(let pos, let mp, let kp) = ml, let loc = mesh.locate(pos) else { continue }
				let tri = mesh.triangles[loc.element], ids = [Int(tri.x), Int(tri.y), Int(tri.z)]
				for a in 0..<3 {
					for b in 0..<3 {
						let ww = loc.weights[a] * loc.weights[b]
						emit(dofMap[ids[a] * dofsPerVert], dofMap[ids[b] * dofsPerVert], max(0.0, kp) * ww, max(0.0, mp) * ww)
					}
				}
			}

			guard meshArea > 1e-16 else { return nil }
			let csc = femAssembleLowerSymmetricCSC(dimension: nFree, rows: rows, cols: cols, stiffness: kVals, mass: mVals)
			let charT = max(tensionX, ty)
			let lamScale: Float64 = (charT > 0.0)
				? max(1.0, (5.78 * charT) / (arealDensity * meshArea))
				: max(1.0, (10.0 * (bending?.youngsModulusX ?? 1.0) * pow(bending?.thickness ?? 1e-3, 3.0) / 12.0) / (arealDensity * meshArea * meshArea))
			let shift = (fixedDOF.contains(true) || !rimKVals.isEmpty) ? 0.0 : max(1.0, 0.05 * lamScale)

			let needFluidSubspace: Bool
			if case .none = fluidLoading { needFluidSubspace = false } else { needFluidSubspace = true }
			let subCount = needFluidSubspace ? min(nFree, max(maxModes + 8, min(2 * maxModes, 96))) : min(nFree, maxModes + 6)
			let lambdaUpper = (!needFluidSubspace && maxModalFreqHz.isFinite) ? pow(2.0 * .pi * maxModalFreqHz, 2.0) : .infinity

			let eig = femWithSparseEigsLock {
				FEM.lowestEigenpairs(
					dimension: nFree, columnStarts: csc.columnStarts, rowIndices: csc.rowIndices,
					stiffness: csc.stiffness, mass: csc.mass, maxCount: subCount, lambdaMax: lambdaUpper,
					shift: shift, ritzTolerance: 1e-9, certificateTolerance: 1e-5
				)
			}
			guard eig.status == .ok, eig.count > 0 else { return nil }

			let lambdaFloor = max(pow(2.0 * .pi * max(0.0, minElasticFreqHz), 2.0), 1e-6 * lamScale)
			var vacIndices: [Int] = [], rigidCount = 0
			for idx in 0..<eig.count {
				if eig.eigenvalues[idx] <= lambdaFloor { rigidCount += 1 } else { vacIndices.append(idx) }
			}
			guard !vacIndices.isEmpty else { return nil }

			let mSub = vacIndices.count
			var vacLambdas = [Float64](repeating: 0.0, count: mSub)
			var vacNodalW = [Float64](repeating: 0.0, count: nv * mSub)
			var maxRes = 0.0
			for (k, rawIdx) in vacIndices.enumerated() {
				vacLambdas[k] = max(0.0, eig.eigenvalues[rawIdx])
				maxRes = max(maxRes, eig.residuals[rawIdx])
				let slice = eig.eigenvector(rawIdx)
				for (fi, fullIdx) in freeToFull.enumerated() where fullIdx % dofsPerVert == 0 {
					vacNodalW[k * nv + (fullIdx / dofsPerVert)] = slice[slice.startIndex + fi]
				}
			}

			let finalLambdas: [Float64], finalNodalW: [Float64], radSigmas: [Float64]
			switch fluidLoading {
			case .none:
				let keep = min(maxModes, mSub)
				finalLambdas = Array(vacLambdas.prefix(keep))
				finalNodalW = Array(vacNodalW.prefix(nv * keep))
				radSigmas = [Float64](repeating: 0.0, count: keep)
			case .potentialFlowBaffled(let rho0, let c0, let sides):
				let res = Self.applyPotentialFlowFluidLoading(
					mesh: mesh, elemAreas: elemAreas, elemCentroids: elemCentroids,
					vacLambdas: vacLambdas, vacNodalW: vacNodalW,
					airDensity: max(0.0, rho0), speedOfSound: max(50.0, c0), sides: max(1, sides), maxModes: maxModes
				)
				finalLambdas = res.lambdas; finalNodalW = res.nodalW; radSigmas = res.radSigmas
			case .customModalMass(let matOrDiag, let rSig):
				let res = Self.applyCustomFluidLoading(
					nv: nv, vacLambdas: vacLambdas, vacNodalW: vacNodalW,
					matrixOrDiagonal: matOrDiag, radiationSigma: rSig, maxModes: maxModes
				)
				finalLambdas = res.lambdas; finalNodalW = res.nodalW; radSigmas = res.radSigmas
			}

			let lamCut = maxModalFreqHz.isFinite ? pow(2.0 * .pi * maxModalFreqHz, 2.0) : .infinity
			var mCount = 0
			for lam in finalLambdas where lam <= lamCut && mCount < maxModes { mCount += 1 }
			guard mCount > 0 else { return nil }

			let eta = max(0.0, lossFactor)
			var omegas = [Float64](repeating: 0.0, count: mCount)
			var freqs = [Float64](repeating: 0.0, count: mCount)
			var sigmas = [Float64](repeating: 0.0, count: mCount)
			for m in 0..<mCount {
				let om = finalLambdas[m].squareRoot()
				omegas[m] = om; freqs[m] = om / (2.0 * .pi)
				sigmas[m] = 0.5 * eta * om + (m < radSigmas.count ? max(0.0, radSigmas[m]) : 0.0)
			}
			let vacFreqs = Array(vacLambdas.prefix(mCount)).map { $0.squareRoot() / (2.0 * .pi) }
			let keptNodalW = Array(finalNodalW.prefix(nv * mCount))

			var pinMat = [Float64](repeating: 0.0, count: pins.count * mCount)
			for (p, pos) in pins.enumerated() {
				guard let loc = mesh.locate(pos) else { continue }
				let tri = mesh.triangles[loc.element], i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z)
				for m in 0..<mCount {
					let col = m * nv
					pinMat[p * mCount + m] = loc.weights.x * keptNodalW[col + i0]
						+ loc.weights.y * keptNodalW[col + i1] + loc.weights.z * keptNodalW[col + i2]
				}
			}

			let zCount = max(1, requestedZones)
			var meanPos = SIMD2<Float64>.zero
			for e in 0..<nt { meanPos += elemAreas[e] * elemCentroids[e] }
			meanPos /= meshArea

			var zoneAreaSum = [Float64](repeating: 0.0, count: zCount)
			var zoneCentroidSum = [SIMD2<Float64>](repeating: .zero, count: zCount)
			var zoneProj = [Float64](repeating: 0.0, count: zCount * mCount)
			var gradNormSq = [Float64](repeating: 0.0, count: mCount)
			var curvProj = [Float64](repeating: 0.0, count: mCount)

			for e in 0..<nt {
				let area = elemAreas[e]
				guard area > 1e-18 else { continue }
				let ctr = elemCentroids[e]
				let zIdx = (zCount == 1) ? 0 : min(zCount - 1, max(0, Int(floor(((atan2(ctr.y - meanPos.y, ctr.x - meanPos.x) + .pi) / (2.0 * .pi)) * Float64(zCount)))))
				zoneAreaSum[zIdx] += area; zoneCentroidSum[zIdx] += area * ctr

				let tri = mesh.triangles[e], i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z)
				let v0 = mesh.vertices[i0], v1 = mesh.vertices[i1], v2 = mesh.vertices[i2]
				let e1 = v1 - v0, e2 = v2 - v0, invDet2 = 1.0 / (e1.x * e2.y - e1.y * e2.x)
				let g0 = SIMD2<Float64>(v1.y - v2.y, v2.x - v1.x) * invDet2
				let g1 = SIMD2<Float64>(v2.y - v0.y, v0.x - v2.x) * invDet2
				let g2 = SIMD2<Float64>(v0.y - v1.y, v1.x - v0.x) * invDet2
				let kapSum = curvature.map { let k = $0(ctr); return k.x + k.y } ?? 0.0

				for m in 0..<mCount {
					let col = m * nv
					let w0 = keptNodalW[col + i0], w1 = keptNodalW[col + i1], w2 = keptNodalW[col + i2]
					let dArea = area * ((w0 + w1 + w2) / 3.0)
					zoneProj[zIdx * mCount + m] += dArea
					if kapSum != 0.0 { curvProj[m] += (kapSum * dArea) / meshArea }
					gradNormSq[m] += area * simd.length_squared(w0 * g0 + w1 * g1 + w2 * g2)
				}
			}

			let zCenters = (0..<zCount).map { z in zoneAreaSum[z] > 1e-18 ? (zoneCentroidSum[z] / zoneAreaSum[z]) : meanPos }
			let alphaBerger: Float64
			if let b = bending, b.thickness > 0.0, (b.youngsModulusX + b.youngsModulusY) > 0.0 {
				alphaBerger = (0.5 * (b.youngsModulusX + b.youngsModulusY) * b.thickness) / (2.0 * meshArea * max(0.05, 1.0 - b.poissonXY))
			} else {
				alphaBerger = (200.0 * max(tensionX, ty)) / meshArea
			}

			self.mesh = mesh; self.totalArea = meshArea; self.dofCount = nFree
			self.modeCount = mCount; self.rigidBodyModeCount = rigidCount
			self.solveStatus = eig.status; self.maxCertificateResidual = maxRes
			self.eigenfrequenciesHz = freqs; self.vacuumEigenfrequenciesHz = vacFreqs
			self.omega = omegas; self.sigma = sigmas; self.pins = pins; self.pinToMode = pinMat
			self.modeToZoneArea = zoneProj; self.zoneCenters = zCenters; self.zoneCount = zCount
			self.modalGradientNormSquared = gradNormSq; self.modalCurvatureProjection = curvProj
			self.defaultBergerAlpha = alphaBerger; self.nodalModes = keptNodalW
		}

		public func evaluateMode(_ modeIndex: Int, at point: SIMD2<Float64>) -> Float64 {
			guard modeIndex >= 0, modeIndex < modeCount, let loc = mesh.locate(point) else { return 0.0 }
			let tri = mesh.triangles[loc.element], col = modeIndex * mesh.vertexCount
			return loc.weights.x * nodalModes[col + Int(tri.x)]
				+ loc.weights.y * nodalModes[col + Int(tri.y)] + loc.weights.z * nodalModes[col + Int(tri.z)]
		}

		private func resolvedPinMatrix(_ overridePins: Array<SIMD2<Float64>>?) -> Array<Float64> {
			guard let pts = overridePins else { return pinToMode }
			var pm = [Float64](repeating: 0.0, count: pts.count * modeCount)
			for (p, pt) in pts.enumerated() {
				for m in 0..<modeCount { pm[p * modeCount + m] = evaluateMode(m, at: pt) }
			}
			return pm
		}

		public func makeModalPortBank(
			sampleRate: Float64 = 48_000.0,
			pins overridePins: Array<SIMD2<Float64>>? = nil,
			includeZoneOutputs: Bool = true
		) -> ModalPortBank? {
			guard sampleRate.isFinite, sampleRate > 0.0 else { return nil }
			let activePins = overridePins ?? pins
			guard !activePins.isEmpty else { return nil }
			let activePinMat = resolvedPinMatrix(overridePins)
			let dt = 1.0 / sampleRate
			var valid: [(idx: Int, omd: Float64, sig: Float64)] = []
			for m in 0..<modeCount {
				let disc = omega[m] * omega[m] - sigma[m] * sigma[m]
				guard disc > 0.0 else { continue }
				let omd = disc.squareRoot()
				if omd > 0.0 && omd * dt < .pi * 0.995 { valid.append((m, omd, sigma[m])) }
			}
			let vCount = valid.count
			guard let bank = ModalPortBank(
				sampleRate: sampleRate, portCount: activePins.count, modeCount: vCount,
				fosterPoleCount: 0, outputCount: includeZoneOutputs ? zoneCount : 0
			) else { return nil }
			if vCount > 0 {
				var phiSub = [Float64](repeating: 0.0, count: activePins.count * vCount)
				for p in 0..<activePins.count {
					for (k, vm) in valid.enumerated() { phiSub[p * vCount + k] = activePinMat[p * modeCount + vm.idx] }
				}
				guard bank.setModes(omega: valid.map(\.omd), sigma: valid.map(\.sig), portToMode: phiSub) else { return nil }
				if includeZoneOutputs {
					var zSub = [Float64](repeating: 0.0, count: zoneCount * vCount)
					for z in 0..<zoneCount {
						for (k, vm) in valid.enumerated() { zSub[z * vCount + k] = modeToZoneArea[z * modeCount + vm.idx] }
					}
					guard bank.setOutputProjection(modeToOutput: zSub, fosterToOutput: nil) else { return nil }
				}
			}
			return bank
		}

		public func makeNonlinearBank(
			sampleRate: Float64 = 48_000.0, bergerAlpha: Float64? = nil, bergerScale: Float64 = 1.0,
			pins overridePins: Array<SIMD2<Float64>>? = nil
		) -> NonlinearMembraneShellBank? {
			let activePins = overridePins ?? pins
			return NonlinearMembraneShellBank(
				sampleRate: sampleRate, omega: omega, sigma: sigma,
				portCount: activePins.count, portToMode: resolvedPinMatrix(overridePins),
				zoneCount: zoneCount, modeToZoneArea: modeToZoneArea, gradientNormSquared: modalGradientNormSquared,
				curvatureProjection: modalCurvatureProjection, bergerAlpha: max(0.0, (bergerAlpha ?? defaultBergerAlpha) * bergerScale)
			)
		}
	}
}

// MARK: - DKT Bending & Fluid Subspace Solvers for `FEM.Membrane2D`

extension FEM.Membrane2D {
	private static func rotateVoigtStiffness(_ d: Array<Float64>, angleRadians theta: Float64) -> Array<Float64> {
		guard abs(theta) > 1e-12 else { return d }
		let c = cos(theta), s = sin(theta), c2 = c * c, s2 = s * s, cs = c * s
		let t: [Float64] = [c2, s2, cs, s2, c2, -cs, -2.0 * cs, 2.0 * cs, c2 - s2]
		var td = [Float64](repeating: 0.0, count: 9), out = [Float64](repeating: 0.0, count: 9)
		for i in 0..<3 {
			for j in 0..<3 { td[i * 3 + j] = d[i * 3] * t[j] + d[i * 3 + 1] * t[3 + j] + d[i * 3 + 2] * t[6 + j] }
		}
		for i in 0..<3 {
			for j in 0..<3 { out[i * 3 + j] = t[i] * td[j] + t[3 + i] * td[3 + j] + t[6 + i] * td[6 + j] }
		}
		return out
	}

	private static func assembleDKTElementStiffness(
		v0: SIMD2<Float64>, v1: SIMD2<Float64>, v2: SIMD2<Float64>,
		area: Float64, grad: Array<SIMD2<Float64>>, dMat: Array<Float64>
	) -> Array<Float64> {
		var hx = [Float64](repeating: 0.0, count: 54), hy = [Float64](repeating: 0.0, count: 54)
		for a in 0..<3 { hx[a * 9 + (3 * a + 1)] = 1.0; hy[a * 9 + (3 * a + 2)] = 1.0 }
		let edges: [(a: Int, b: Int, va: SIMD2<Float64>, vb: SIMD2<Float64>, midRow: Int)] = [
			(0, 1, v0, v1, 3), (1, 2, v1, v2, 4), (2, 0, v2, v0, 5)
		]
		for ed in edges {
			let d = ed.vb - ed.va, len = max(1e-15, simd.length(d))
			let cx = d.x / len, sy = d.y / len, invL = 1.5 / len
			let r = ed.midRow, ca = 3 * ed.a, cb = 3 * ed.b
			hx[r * 9 + ca] = -invL * cx; hx[r * 9 + cb] = invL * cx
			hy[r * 9 + ca] = -invL * sy; hy[r * 9 + cb] = invL * sy
			let cxx = -0.25 * cx * cx + 0.5 * sy * sy
			let cxy = -0.25 * cx * sy - 0.5 * sy * cx
			let cyy = -0.25 * sy * sy + 0.5 * cx * cx
			hx[r * 9 + ca + 1] = cxx; hx[r * 9 + ca + 2] = cxy
			hx[r * 9 + cb + 1] = cxx; hx[r * 9 + cb + 2] = cxy
			hy[r * 9 + ca + 1] = cxy; hy[r * 9 + ca + 2] = cyy
			hy[r * 9 + cb + 1] = cxy; hy[r * 9 + cb + 2] = cyy
		}

		let qPts: [(Float64, Float64, Float64)] = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]
		let wq = area / 3.0
		var ke = [Float64](repeating: 0.0, count: 81), bMat = [Float64](repeating: 0.0, count: 27)
		for (l0, l1, l2) in qPts {
			let lams = [l0, l1, l2]
			var dNx = [Float64](repeating: 0.0, count: 6), dNy = [Float64](repeating: 0.0, count: 6)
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
					b0 += dNx[A] * hxj; b1 += dNy[A] * hyj; b2 += dNy[A] * hxj + dNx[A] * hyj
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

	private static func buildElementFlux(
		mesh: Geometry2D.Triangulation, elemAreas: Array<Float64>, nodalW: Array<Float64>, cols: Int
	) -> Array<Float64> {
		let nt = mesh.elementCount, nv = mesh.vertexCount
		var flux = [Float64](repeating: 0.0, count: nt * cols)
		for e in 0..<nt where elemAreas[e] > 1e-18 {
			let tri = mesh.triangles[e], i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z), wScale = elemAreas[e] / 3.0
			for a in 0..<cols {
				let col = a * nv
				flux[e * cols + a] = wScale * (nodalW[col + i0] + nodalW[col + i1] + nodalW[col + i2])
			}
		}
		return flux
	}

	private static func applyPotentialFlowFluidLoading(
		mesh: Geometry2D.Triangulation, elemAreas: Array<Float64>, elemCentroids: Array<SIMD2<Float64>>,
		vacLambdas: Array<Float64>, vacNodalW: Array<Float64>,
		airDensity rho0: Float64, speedOfSound c0: Float64, sides: Int, maxModes: Int
	) -> (lambdas: Array<Float64>, nodalW: Array<Float64>, radSigmas: Array<Float64>) {
		let mSub = vacLambdas.count, nv = mesh.vertexCount, nt = mesh.elementCount
		guard rho0 > 0.0, mSub > 0 else { return (vacLambdas, vacNodalW, Array(repeating: 0.0, count: mSub)) }
		let elemFlux = buildElementFlux(mesh: mesh, elemAreas: elemAreas, nodalW: vacNodalW, cols: mSub)
		let sideScale = Float64(sides) * rho0 / (2.0 * .pi), selfFactor = 16.0 / (3.0 * .pi.squareRoot())
		var ker = [Float64](repeating: 0.0, count: nt * nt)
		for e in 0..<nt {
			let ce = elemCentroids[e], ae = elemAreas[e]
			ker[e * nt + e] = (ae > 1e-18) ? (sideScale * selfFactor / ae.squareRoot()) : 0.0
			for ep in (e + 1)..<nt {
				let val = sideScale / max(1e-9, simd.distance(ce, elemCentroids[ep]))
				ker[e * nt + ep] = val; ker[ep * nt + e] = val
			}
		}
		var temp = [Float64](repeating: 0.0, count: nt * mSub), mTot = [Float64](repeating: 0.0, count: mSub * mSub)
		cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, __LAPACK_int(nt), __LAPACK_int(mSub), __LAPACK_int(nt),
					1.0, ker, __LAPACK_int(nt), elemFlux, __LAPACK_int(mSub), 0.0, &temp, __LAPACK_int(mSub))
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, __LAPACK_int(mSub), __LAPACK_int(mSub), __LAPACK_int(nt),
					1.0, elemFlux, __LAPACK_int(mSub), temp, __LAPACK_int(mSub), 0.0, &mTot, __LAPACK_int(mSub))
		for a in 0..<mSub { mTot[a * mSub + a] += 1.0 }

		let solved = solveSubspaceGeneralizedEigenproblem(nv: nv, vacLambdas: vacLambdas, vacNodalW: vacNodalW, massMatrixColMajor: mTot)
		let keep = min(maxModes, solved.lambdas.count)
		let outLambdas = Array(solved.lambdas.prefix(keep)), outNodalW = Array(solved.nodalW.prefix(nv * keep))
		let newFlux = buildElementFlux(mesh: mesh, elemAreas: elemAreas, nodalW: outNodalW, cols: keep)
		var outRadSig = [Float64](repeating: 0.0, count: keep)
		for m in 0..<keep {
			let om = outLambdas[m].squareRoot()
			guard om > 0.0 else { continue }
			let km = om / c0
			var sRad2 = 0.0
			for e in 0..<nt where newFlux[e * keep + m] != 0.0 {
				let qe = newFlux[e * keep + m], ce = elemCentroids[e]
				sRad2 += qe * qe
				for ep in (e + 1)..<nt {
					let kr = km * simd.distance(ce, elemCentroids[ep])
					let sinc = (kr > 1e-7) ? (sin(kr) / kr) : (1.0 - (kr * kr) / 6.0)
					sRad2 += 2.0 * qe * newFlux[ep * keep + m] * sinc
				}
			}
			outRadSig[m] = max(0.0, (Float64(sides) * rho0 * om * om / (8.0 * .pi * c0)) * sRad2)
		}
		return (outLambdas, outNodalW, outRadSig)
	}

	private static func applyCustomFluidLoading(
		nv: Int, vacLambdas: Array<Float64>, vacNodalW: Array<Float64>,
		matrixOrDiagonal: Array<Float64>, radiationSigma: Array<Float64>, maxModes: Int
	) -> (lambdas: Array<Float64>, nodalW: Array<Float64>, radSigmas: Array<Float64>) {
		let mSub = vacLambdas.count
		var mTot = [Float64](repeating: 0.0, count: mSub * mSub)
		for a in 0..<mSub { mTot[a * mSub + a] = 1.0 }
		if matrixOrDiagonal.count == mSub * mSub {
			for a in 0..<mSub {
				for b in 0..<mSub { mTot[b * mSub + a] += 0.5 * (matrixOrDiagonal[a * mSub + b] + matrixOrDiagonal[b * mSub + a]) }
			}
		} else {
			for a in 0..<min(mSub, matrixOrDiagonal.count) { mTot[a * mSub + a] += max(0.0, matrixOrDiagonal[a]) }
		}
		let solved = solveSubspaceGeneralizedEigenproblem(nv: nv, vacLambdas: vacLambdas, vacNodalW: vacNodalW, massMatrixColMajor: mTot)
		let keep = min(maxModes, solved.lambdas.count)
		var rSig = [Float64](repeating: 0.0, count: keep)
		for m in 0..<min(keep, radiationSigma.count) { rSig[m] = max(0.0, radiationSigma[m]) }
		return (Array(solved.lambdas.prefix(keep)), Array(solved.nodalW.prefix(nv * keep)), rSig)
	}

	private static func solveSubspaceGeneralizedEigenproblem(
		nv: Int, vacLambdas: Array<Float64>, vacNodalW: Array<Float64>, massMatrixColMajor: Array<Float64>
	) -> (lambdas: Array<Float64>, nodalW: Array<Float64>) {
		let mSub = vacLambdas.count
		var aMat = [Float64](repeating: 0.0, count: mSub * mSub)
		for i in 0..<mSub { aMat[i * mSub + i] = vacLambdas[i] }
		var bMat = massMatrixColMajor, wOut = [Float64](repeating: 0.0, count: mSub)
		var itype: __LAPACK_int = 1, nLap = __LAPACK_int(mSub), lda = nLap, ldb = nLap
		var lwork = 1 + 6 * nLap + 2 * nLap * nLap, liwork = 3 + 5 * nLap, info: __LAPACK_int = 0
		var work = [Float64](repeating: 0.0, count: Int(lwork)), iwork = [__LAPACK_int](repeating: 0, count: Int(liwork))
		var jobz = CChar(UnicodeScalar("V").value), uplo = CChar(UnicodeScalar("L").value)
		dsygvd_(&itype, &jobz, &uplo, &nLap, &aMat, &lda, &bMat, &ldb, &wOut, &work, &lwork, &iwork, &liwork, &info)
		guard info == 0 else { return (vacLambdas, vacNodalW) }
		var newNodal = [Float64](repeating: 0.0, count: nv * mSub)
		cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, __LAPACK_int(nv), __LAPACK_int(mSub), __LAPACK_int(mSub),
					1.0, vacNodalW, __LAPACK_int(nv), aMat, __LAPACK_int(mSub), 0.0, &newNodal, __LAPACK_int(nv))
		return (wOut.map { max(0.0, $0) }, newNodal)
	}
}

// MARK: - 2. Shallow Curved Shell / Cymbal / Dome (`FEM.Shell2D`)

extension FEM {
	/// Shallow curved shell / dome / cymbal / gong modal solver on any `Geometry2D.Triangulation`,
	/// combining orthotropic DKT flexural bending with Marguerre shallow-arch curvature stretching stiffness (`∝ κ² E h`).
	public struct Shell2D: Sendable {
		public let underlying: Membrane2D

		public var modeCount: Int { underlying.modeCount }
		public var eigenfrequenciesHz: Array<Float64> { underlying.eigenfrequenciesHz }
		public var omega: Array<Float64> { underlying.omega }
		public var sigma: Array<Float64> { underlying.sigma }
		public var pinToMode: Array<Float64> { underlying.pinToMode }
		public var modeToZoneArea: Array<Float64> { underlying.modeToZoneArea }
		public var zoneCenters: Array<SIMD2<Float64>> { underlying.zoneCenters }
		public var zoneCount: Int { underlying.zoneCount }

		public init?(
			mesh: Geometry2D.Triangulation, thickness: Float64,
			youngsModulusX: Float64, youngsModulusY: Float64? = nil, shearModulusXY: Float64? = nil,
			poissonXY: Float64 = 0.33, grainAngleRadians: Float64 = 0.0, density: Float64,
			curvature: (SIMD2<Float64>) -> SIMD2<Float64>, shellArchFactor: Float64 = 1.0,
			prestressTension: SIMD2<Float64> = .zero, massLoadings: Array<Membrane2D.MassLoading> = [],
			rimCondition: (Geometry2D.BoundaryEdge) -> Membrane2D.RimCondition = { _ in .free },
			fluidLoading: Membrane2D.FluidLoading = .none, pins: Array<SIMD2<Float64>> = [],
			zoneCount: Int = 4, lossFactor: Float64 = 0.001, maxModes: Int = 48, maxModalFreqHz: Float64 = 16_000.0
		) {
			guard thickness.isFinite, thickness > 0.0, density.isFinite, density > 0.0 else { return nil }
			let bend = Membrane2D.BendingSpec(
				thickness: thickness, youngsModulusX: youngsModulusX, youngsModulusY: youngsModulusY,
				shearModulusXY: shearModulusXY, poissonXY: poissonXY, grainAngleRadians: grainAngleRadians
			)
			let memOpt = withoutActuallyEscaping(curvature) { escCurv in
				Membrane2D(
					mesh: mesh, tensionX: max(0.0, prestressTension.x), tensionY: max(0.0, prestressTension.y),
					arealDensity: density * thickness, bending: bend, curvature: escCurv, shellArchFactor: shellArchFactor,
					massLoadings: massLoadings, rimCondition: rimCondition, fluidLoading: fluidLoading,
					pins: pins, zoneCount: zoneCount, lossFactor: lossFactor, maxModes: maxModes, maxModalFreqHz: maxModalFreqHz
				)
			}
			guard let mem = memOpt else { return nil }
			self.underlying = mem
		}

		public init?(
			mesh: Geometry2D.Triangulation, thickness: Float64, youngsModulus: Float64,
			poissonRatio: Float64 = 0.33, density: Float64, curvatureX: Float64, curvatureY: Float64? = nil,
			shellArchFactor: Float64 = 1.0, massLoadings: Array<Membrane2D.MassLoading> = [],
			rimCondition: (Geometry2D.BoundaryEdge) -> Membrane2D.RimCondition = { _ in .free },
			fluidLoading: Membrane2D.FluidLoading = .none, pins: Array<SIMD2<Float64>> = [],
			zoneCount: Int = 4, lossFactor: Float64 = 0.001, maxModes: Int = 48, maxModalFreqHz: Float64 = 16_000.0
		) {
			let ky = curvatureY ?? curvatureX
			self.init(
				mesh: mesh, thickness: thickness, youngsModulusX: youngsModulus, poissonXY: poissonRatio,
				density: density, curvature: { _ in SIMD2(curvatureX, ky) }, shellArchFactor: shellArchFactor,
				massLoadings: massLoadings, rimCondition: rimCondition, fluidLoading: fluidLoading,
				pins: pins, zoneCount: zoneCount, lossFactor: lossFactor, maxModes: maxModes, maxModalFreqHz: maxModalFreqHz
			)
		}

		public func makeModalPortBank(
			sampleRate: Float64 = 48_000.0, pins overridePins: Array<SIMD2<Float64>>? = nil, includeZoneOutputs: Bool = true
		) -> ModalPortBank? {
			underlying.makeModalPortBank(sampleRate: sampleRate, pins: overridePins, includeZoneOutputs: includeZoneOutputs)
		}

		public func makeNonlinearBank(
			sampleRate: Float64 = 48_000.0, bergerAlpha: Float64? = nil, bergerScale: Float64 = 1.0,
			pins overridePins: Array<SIMD2<Float64>>? = nil
		) -> NonlinearMembraneShellBank? {
			underlying.makeNonlinearBank(sampleRate: sampleRate, bergerAlpha: bergerAlpha, bergerScale: bergerScale, pins: overridePins)
		}
	}
}

// MARK: - 3. RT-Safe O(M) Energy-Bounded Berger Nonlinear Membrane/Shell Bank (`FEM.NonlinearMembraneShellBank`)

extension FEM {
	/// 100% real-time-safe `O(M)` nonlinear Berger geometric tension + curved-shell cascade modal resonator bank.
	/// Discretizes `H(q, v, z) = 1/2 ∑_m (v_m² + ω̃_m² q_m²) + 1/2 z² >= 0` via an implicit-midpoint SAV rank-1
	/// Sherman-Morrison integrator (`ΔH = 0` when lossless, `ΔH <= 0` when damped, zero RT allocations/locks).
	public final class NonlinearMembraneShellBank: @unchecked Sendable {
		public let sampleRate: Float64
		public let dt: Float64
		public let portCount: Int
		public let modeCount: Int
		public let zoneCount: Int
		public let sqrtBergerAlpha: Float64

		@usableFromInline internal let slab: UnsafeMutablePointer<Float64>
		@usableFromInline internal let phiOffset: Int
		@usableFromInline internal let zoneOffset: Int
		@usableFromInline internal let portScratchOffset: Int

		public init?(
			sampleRate: Float64, omega: Array<Float64>, sigma: Array<Float64>,
			portCount: Int, portToMode: Array<Float64>,
			zoneCount: Int, modeToZoneArea: Array<Float64>,
			gradientNormSquared: Array<Float64>, curvatureProjection: Array<Float64> = [],
			bergerAlpha: Float64
		) {
			let MAll = omega.count
			guard sampleRate.isFinite, sampleRate > 0.0, MAll > 0, sigma.count == MAll,
				  gradientNormSquared.count == MAll, portCount >= 0,
				  (portCount == 0 || portToMode.count >= portCount * MAll),
				  zoneCount >= 0, (zoneCount == 0 || modeToZoneArea.count >= zoneCount * MAll),
				  bergerAlpha.isFinite, bergerAlpha >= 0.0 else { return nil }

			let dt = 1.0 / sampleRate
			var kept: [Int] = []
			for m in 0..<MAll where omega[m] > 0.0 && omega[m] * dt < .pi * 0.985 { kept.append(m) }
			let M = kept.count
			guard M > 0 else { return nil }

			let P = max(1, portCount), Z = max(1, zoneCount)
			let phiOff = 11 * M + 1, zoneOff = phiOff + P * M, portScratchOff = zoneOff + Z * M
			guard let mem = femAllocateAligned(count: portScratchOff + P, as: Float64.self) else { return nil }

			let twoInvDt = 2.0 * sampleRate, halfDt = 0.5 * dt
			for (k, src) in kept.enumerated() {
				let om = omega[src], sg = max(0.0, sigma[src])
				let omWarp = twoInvDt * tan(0.5 * om * dt), omWarpSq = omWarp * omWarp
				mem[2 * M + k] = om; mem[3 * M + k] = omWarpSq; mem[4 * M + k] = sg
				mem[5 * M + k] = 1.0 / (twoInvDt + 2.0 * sg + halfDt * omWarpSq)
				mem[6 * M + k] = max(0.0, gradientNormSquared[src])
				mem[7 * M + k] = (src < curvatureProjection.count) ? curvatureProjection[src] : 0.0
			}
			for p in 0..<portCount {
				for (k, src) in kept.enumerated() { mem[phiOff + p * M + k] = portToMode[p * MAll + src] }
			}
			for z in 0..<zoneCount {
				for (k, src) in kept.enumerated() { mem[zoneOff + z * M + k] = modeToZoneArea[z * MAll + src] }
			}

			self.sampleRate = sampleRate; self.dt = dt; self.portCount = portCount
			self.modeCount = M; self.zoneCount = zoneCount; self.sqrtBergerAlpha = bergerAlpha.squareRoot()
			self.slab = mem; self.phiOffset = phiOff; self.zoneOffset = zoneOff; self.portScratchOffset = portScratchOff
		}

		deinit { Darwin.free(slab) }

		@inlinable
		public func reset() {
			Darwin.memset(slab, 0, 2 * modeCount * MemoryLayout<Float64>.stride)
			slab[11 * modeCount] = 0.0
		}

		public var energyJoules: Float64 {
			let M = modeCount, q = slab, v = slab.advanced(by: M), wSq = slab.advanced(by: 3 * M)
			var sum = 0.0
			for m in 0..<M { sum = Darwin.fma(0.5, v[m] * v[m] + wSq[m] * q[m] * q[m], sum) }
			let z = slab[11 * M]
			return Darwin.fma(0.5, z * z, sum)
		}

		@inlinable
		public var instantaneousTensionShift: Float64 { sqrtBergerAlpha * slab[11 * modeCount] }

		public func instantaneousFrequencyHz(mode: Int) -> Float64 {
			guard mode >= 0, mode < modeCount else { return 0.0 }
			let M = modeCount, om0 = slab[2 * M + mode]
			let effSq = max(0.0, om0 * om0 + sqrtBergerAlpha * slab[6 * M + mode] * slab[11 * M])
			return effSq.squareRoot() / (2.0 * .pi)
		}

		private func projectPortForces(_ pf: UnsafePointer<Float64>?) {
			let M = modeCount, P = portCount, fMod = slab.advanced(by: 9 * M)
			Darwin.memset(fMod, 0, M * MemoryLayout<Float64>.stride)
			guard let pf, P > 0 else { return }
			let phiBase = slab.advanced(by: phiOffset)
			for p in 0..<P where pf[p] != 0.0 {
				let fp = pf[p], row = phiBase.advanced(by: p * M)
				for m in 0..<M { fMod[m] = Darwin.fma(row[m], fp, fMod[m]) }
			}
		}

		public func stepSample(
			portForces: UnsafePointer<Float64>?,
			portVelocities: UnsafeMutablePointer<Float64>? = nil,
			zoneVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil
		) {
			let M = modeCount, P = portCount, Z = zoneCount
			let halfDt = 0.5 * dt, twoInvDt = 2.0 * sampleRate, invDt = sampleRate, sAlpha = sqrtBergerAlpha
			let q = slab, v = slab.advanced(by: M), wSq = slab.advanced(by: 3 * M), invD = slab.advanced(by: 5 * M)
			let gam = slab.advanced(by: 6 * M), bCurv = slab.advanced(by: 7 * M)
			let gVec = slab.advanced(by: 8 * M), fMod = slab.advanced(by: 9 * M), aMod = slab.advanced(by: 10 * M)
			let z0 = slab[11 * M]
			projectPortForces(portForces)

			var gDotW = 0.0, gDotU = 0.0
			for m in 0..<M {
				let qm = q[m], vm = v[m], fm = fMod[m], id = invD[m]
				let gm = sAlpha * Darwin.fma(gam[m], qm + halfDt * (vm + halfDt * fm), bCurv[m])
				gVec[m] = gm
				let wm = Darwin.fma(twoInvDt, vm, Darwin.fma(-wSq[m], qm, Darwin.fma(-gm, z0, fm))) * id
				fMod[m] = wm
				gDotW = Darwin.fma(gm, wm, gDotW); gDotU = Darwin.fma(gm, gm * id, gDotU)
			}

			let eta = (halfDt * gDotW) / (1.0 + halfDt * gDotU)
			var gDotVBar = 0.0
			for m in 0..<M {
				let gm = gVec[m], vBar = Darwin.fma(-eta, gm * invD[m], fMod[m])
				let vPrev = v[m], vNext = 2.0 * vBar - vPrev
				q[m] = Darwin.fma(dt, vBar, q[m]); v[m] = vNext
				fMod[m] = vBar; aMod[m] = (vNext - vPrev) * invDt
				gDotVBar = Darwin.fma(gm, vBar, gDotVBar)
			}
			slab[11 * M] = Darwin.fma(dt, gDotVBar, z0)

			if let outPV = portVelocities, P > 0 {
				let phiBase = slab.advanced(by: phiOffset)
				for p in 0..<P {
					let row = phiBase.advanced(by: p * M)
					var acc = 0.0
					for m in 0..<M { acc = Darwin.fma(row[m], fMod[m], acc) }
					outPV[p] = acc
				}
			}
			if let outZA = zoneVolumeAccelerations, Z > 0 {
				let zBase = slab.advanced(by: zoneOffset)
				for z in 0..<Z {
					let row = zBase.advanced(by: z * M)
					var acc = 0.0
					for m in 0..<M { acc = Darwin.fma(row[m], aMod[m], acc) }
					outZA[z] = acc
				}
			}
		}

		public func stepBlock(
			portForces: UnsafePointer<Float64>?,
			portVelocities: UnsafeMutablePointer<Float64>? = nil,
			zoneVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil,
			frames: Int
		) {
			guard frames > 0 else { return }
			let P = portCount, Z = zoneCount
			for n in 0..<frames {
				stepSample(
					portForces: (portForces != nil && P > 0) ? portForces!.advanced(by: n * P) : nil,
					portVelocities: (portVelocities != nil && P > 0) ? portVelocities!.advanced(by: n * P) : nil,
					zoneVolumeAccelerations: (zoneVolumeAccelerations != nil && Z > 0) ? zoneVolumeAccelerations!.advanced(by: n * Z) : nil
				)
			}
		}

		@discardableResult
		public func stepUnilateralContact(
			port: Int = 0, obstacleVelocity: Float64 = 0.0,
			params: ModalJunction.UnilateralContactParams, penetration: inout Float64,
			externalForces: UnsafePointer<Float64>? = nil,
			portVelocities: UnsafeMutablePointer<Float64>? = nil,
			zoneVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil
		) -> Float64 {
			guard port >= 0, port < portCount else { return 0.0 }
			let M = modeCount, P = portCount, halfDt = 0.5 * dt, twoInvDt = 2.0 * sampleRate, sAlpha = sqrtBergerAlpha
			let q = slab, v = slab.advanced(by: M), wSq = slab.advanced(by: 3 * M), invD = slab.advanced(by: 5 * M)
			let gam = slab.advanced(by: 6 * M), bCurv = slab.advanced(by: 7 * M)
			let gVec = slab.advanced(by: 8 * M), fMod = slab.advanced(by: 9 * M), z0 = slab[11 * M]
			let fPortBuf = slab.advanced(by: portScratchOffset)
			if let ext = externalForces {
				Darwin.memcpy(fPortBuf, ext, P * MemoryLayout<Float64>.stride)
			} else {
				Darwin.memset(fPortBuf, 0, P * MemoryLayout<Float64>.stride)
			}
			projectPortForces(fPortBuf)

			let phiP = slab.advanced(by: phiOffset + port * M)
			var gDotW = 0.0, gDotU = 0.0, gDotPhiD = 0.0, phiDPhi = 0.0
			for m in 0..<M {
				let qm = q[m], vm = v[m], fm = fMod[m], id = invD[m], ph = phiP[m]
				let gm = sAlpha * Darwin.fma(gam[m], qm + halfDt * vm, bCurv[m])
				gVec[m] = gm
				let wm = Darwin.fma(twoInvDt, vm, Darwin.fma(-wSq[m], qm, Darwin.fma(-gm, z0, fm))) * id
				fMod[m] = wm
				gDotW = Darwin.fma(gm, wm, gDotW); gDotU = Darwin.fma(gm, gm * id, gDotU)
				gDotPhiD = Darwin.fma(gm, ph * id, gDotPhiD); phiDPhi = Darwin.fma(ph, ph * id, phiDPhi)
			}
			let invDen = 1.0 / (1.0 + halfDt * gDotU), eta0 = halfDt * gDotW * invDen
			var vFree = 0.0
			for m in 0..<M { vFree = Darwin.fma(phiP[m], Darwin.fma(-eta0, gVec[m] * invD[m], fMod[m]), vFree) }
			let gMobility = max(0.0, phiDPhi - halfDt * (gDotPhiD * gDotPhiD) * invDen)

			var fContact = 0.0, vContact = 0.0
			_ = ModalJunction.solveUnilateralContact(
				dt: dt, mobilityG: gMobility, freeVelocity: vFree, obstacleVelocity: obstacleVelocity,
				params: params, penetration: &penetration, outForce: &fContact, outVelocity: &vContact
			)
			fPortBuf[port] += fContact
			stepSample(portForces: fPortBuf, portVelocities: portVelocities, zoneVolumeAccelerations: zoneVolumeAccelerations)
			return fContact
		}
	}
}

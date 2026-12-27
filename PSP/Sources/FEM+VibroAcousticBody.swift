//
//  FEM+VibroAcousticBody.swift
//  MUTE — Coupled Structural Walls × Internal 3D Cavity × Real-Time Dynamic Variable-Area Soundhole Apertures
//         (`FEM.SoundholeAperture` & 100% RT-Safe `FEM.VibroAcousticBody`).
//
import Accelerate
import Darwin
import Foundation
import FSP
import simd

// MARK: - 1. Soundhole / Vent Aperture Descriptor (`FEM.SoundholeAperture`)

extension FEM {
	/// Acoustic soundhole, f-hole, bass-reflex port, or finger/thumb-modulatable wah-wah aperture connecting
	/// an internal instrument cavity to the exterior radiation field.
	public struct SoundholeAperture: Sendable, Equatable {
		public static let flangedBothSidesFactor: Float64 = 16.0 / (3.0 * .pi)
		public static let halfFlangedFactor: Float64 = (8.0 / (3.0 * .pi)) + 0.6133
		public static let unflangedFactor: Float64 = 1.2266

		public var position: SIMD3<Float64>
		public var area: Float64
		public var neckThickness: Float64
		public var flangeFactor: Float64
		public var initialOpening: Float64
		public var qualityFactor: Float64?

		@inlinable
		public init(
			position: SIMD3<Float64> = .zero, area: Float64, neckThickness: Float64 = 0.0025,
			flangeFactor: Float64 = SoundholeAperture.flangedBothSidesFactor,
			initialOpening: Float64 = 1.0, qualityFactor: Float64? = nil
		) {
			self.position = position; self.area = max(1e-10, area)
			self.neckThickness = max(0.0, neckThickness); self.flangeFactor = max(0.1, flangeFactor)
			self.initialOpening = min(max(initialOpening, 0.0), 1.0); self.qualityFactor = qualityFactor
		}

		@inlinable
		public init(
			position: SIMD3<Float64> = .zero, radius: Float64, neckThickness: Float64 = 0.0025,
			flangeFactor: Float64 = SoundholeAperture.flangedBothSidesFactor,
			initialOpening: Float64 = 1.0, qualityFactor: Float64? = nil
		) {
			let r = max(1e-5, radius)
			self.init(position: position, area: .pi * r * r, neckThickness: neckThickness,
					  flangeFactor: flangeFactor, initialOpening: initialOpening, qualityFactor: qualityFactor)
		}

		@inlinable
		public func effectiveLength(opening alpha: Float64 = 1.0) -> Float64 {
			let a = min(max(alpha, 0.0), 1.0)
			return neckThickness + flangeFactor * ((area * a) / .pi).squareRoot()
		}

		@inlinable
		public func inverseInertance(opening alpha: Float64 = 1.0, airDensity: Float64 = 1.204) -> Float64 {
			let a = min(max(alpha, 0.0), 1.0)
			guard a > 0.0 else { return 0.0 }
			let sOpen = area * a, lEff = neckThickness + flangeFactor * (sOpen / .pi).squareRoot()
			return (lEff > 0.0) ? (sOpen / (max(1e-9, airDensity) * lEff)) : 0.0
		}

		@inlinable
		public func helmholtzFrequencyHz(
			cavityVolume: Float64, speedOfSound: Float64 = 343.0, opening alpha: Float64? = nil
		) -> Float64 {
			let a = min(max(alpha ?? initialOpening, 0.0), 1.0)
			guard a > 0.0, cavityVolume > 0.0 else { return 0.0 }
			let sOpen = area * a, lEff = effectiveLength(opening: a)
			return (lEff > 0.0) ? ((speedOfSound / (2.0 * .pi)) * (sOpen / (cavityVolume * lEff)).squareRoot()) : 0.0
		}
	}
}

// MARK: - 2. Coupled Vibro-Acoustic Body (`FEM.VibroAcousticBody`)

extension FEM {
	/// 100% real-time-safe coupled Structural Walls × Internal 3D Cavity × Dynamic Variable-Area Soundholes resonator.
	public final class VibroAcousticBody: @unchecked Sendable {
		public struct StructuralWall: Sendable {
			public var omega: Array<Float64>
			public var sigma: Array<Float64>
			public var portCount: Int
			public var portToMode: Array<Float64>
			public var zoneCount: Int
			public var modeToZoneArea: Array<Float64>
			public var zoneCenters: Array<SIMD3<Float64>>
			public var cavityBacked: Bool
			public var outwardNormalSign: Float64
			internal var surfaceQuadrature: Array<(position: SIMD3<Float64>, areaWeights: Array<Float64>)>?

			public var modeCount: Int { omega.count }

			public init(
				omega: Array<Float64>, sigma: Array<Float64>,
				portCount: Int, portToMode: Array<Float64>,
				zoneCount: Int, modeToZoneArea: Array<Float64>,
				zoneCenters: Array<SIMD3<Float64>> = [],
				cavityBacked: Bool = true, outwardNormalSign: Float64 = 1.0
			) {
				self.omega = omega; self.sigma = sigma
				self.portCount = portCount; self.portToMode = portToMode
				self.zoneCount = zoneCount; self.modeToZoneArea = modeToZoneArea
				self.zoneCenters = zoneCenters; self.cavityBacked = cavityBacked
				self.outwardNormalSign = (outwardNormalSign >= 0.0) ? 1.0 : -1.0
				self.surfaceQuadrature = nil
			}

			public static func fromPlate(
				_ plate: GeneralPlate2D, includeSlopePorts: Bool = false,
				offset: SIMD3<Float64> = .zero, cavityBacked: Bool = true, outwardNormalSign: Float64 = 1.0
			) -> Self {
				let mCount = plate.modeCount, pIn = plate.pinCount, pOut = includeSlopePorts ? (2 * pIn) : pIn
				let phi = plate.phiToMode, slp = plate.slopeToMode
				var pMat = [Float64](repeating: 0.0, count: pOut * mCount)
				for p in 0..<pIn {
					for m in 0..<mCount {
						if includeSlopePorts {
							pMat[(2 * p) * mCount + m] = phi[p * mCount + m]
							pMat[(2 * p + 1) * mCount + m] = slp[p * mCount + m]
						} else {
							pMat[p * mCount + m] = phi[p * mCount + m]
						}
					}
				}
				let sign = (outwardNormalSign >= 0.0) ? 1.0 : -1.0
				return Self(
					omega: plate.omega, sigma: plate.sigma, portCount: pOut, portToMode: pMat,
					zoneCount: plate.zoneCount, modeToZoneArea: plate.modeToZoneArea.map { $0 * sign },
					zoneCenters: plate.zoneCentersMeters.map { $0 + offset },
					cavityBacked: cavityBacked, outwardNormalSign: 1.0
				)
			}

			public static func fromMembrane(
				_ membrane: Membrane2D, planeZ: Float64 = 0.0, offsetXY: SIMD2<Float64> = .zero,
				cavityBacked: Bool = true, outwardNormalSign: Float64 = 1.0
			) -> Self {
				let sign = (outwardNormalSign >= 0.0) ? 1.0 : -1.0
				let mesh = membrane.mesh, nv = mesh.vertexCount, mCount = membrane.modeCount
				var quad: [(position: SIMD3<Float64>, areaWeights: [Float64])] = []
				quad.reserveCapacity(mesh.elementCount)
				for tri in mesh.triangles {
					let i0 = Int(tri.x), i1 = Int(tri.y), i2 = Int(tri.z)
					let v0 = mesh.vertices[i0], v1 = mesh.vertices[i1], v2 = mesh.vertices[i2]
					let e1 = v1 - v0, e2 = v2 - v0, area = 0.5 * abs(e1.x * e2.y - e1.y * e2.x)
					guard area > 1e-18 else { continue }
					let ctr2 = (v0 + v1 + v2) / 3.0 + offsetXY, wScale = sign * (area / 3.0)
					let aw = (0..<mCount).map { m -> Float64 in
						let col = m * nv
						return wScale * (membrane.nodalModes[col + i0] + membrane.nodalModes[col + i1] + membrane.nodalModes[col + i2])
					}
					quad.append((SIMD3(ctr2.x, ctr2.y, planeZ), aw))
				}
				var wall = Self(
					omega: membrane.omega, sigma: membrane.sigma, portCount: membrane.pins.count,
					portToMode: membrane.pinToMode, zoneCount: membrane.zoneCount,
					modeToZoneArea: membrane.modeToZoneArea.map { $0 * sign },
					zoneCenters: membrane.zoneCenters.map { SIMD3($0.x + offsetXY.x, $0.y + offsetXY.y, planeZ) },
					cavityBacked: cavityBacked, outwardNormalSign: 1.0
				)
				wall.surfaceQuadrature = quad
				return wall
			}
		}

		public enum CavitySpec: Sendable {
			case lumped(volume: Float64, dampingHz: Float64 = 0.5)
			case tetrahedralMesh(
				mesh: Geometry3D.TetrahedralMesh, maxModes: Int = 12,
				maxModalFreqHz: Float64 = 4000.0, lossFactor: Float64 = 0.008, helmholtzDampingHz: Float64 = 0.5
			)
		}

		public let sampleRate: Float64
		public let dt: Float64
		public let airDensity: Float64
		public let speedOfSound: Float64
		public let cavityVolume: Float64
		public let cavityCompliance: Float64

		public let structuralModeCount: Int
		public let portCount: Int
		public let structuralZoneCount: Int
		public let cavityModeCount: Int
		public let apertureCount: Int
		public let cavityEigenfrequenciesHz: Array<Float64>
		public let apertures: Array<SoundholeAperture>

		@usableFromInline internal let slab: UnsafeMutablePointer<Float64>
		@usableFromInline internal let slewCoeff: Float64

		@usableFromInline internal let sQOff: Int
		@usableFromInline internal let sVOff: Int
		@usableFromInline internal let sWarpSqOff: Int
		@usableFromInline internal let sInvDOff: Int
		@usableFromInline internal let sFScratchOff: Int
		@usableFromInline internal let sV0ScratchOff: Int
		@usableFromInline internal let sAScratchOff: Int

		@usableFromInline internal let cEtaOff: Int
		@usableFromInline internal let cPiOff: Int
		@usableFromInline internal let cWarpSqOff: Int
		@usableFromInline internal let cDOff: Int

		@usableFromInline internal let apXiOff: Int
		@usableFromInline internal let apAlphaCurOff: Int
		@usableFromInline internal let apAlphaTargetOff: Int
		@usableFromInline internal let apAreaOff: Int
		@usableFromInline internal let apNeckOff: Int
		@usableFromInline internal let apFlangeOff: Int
		@usableFromInline internal let apBaseNuOff: Int
		@usableFromInline internal let apRadCoeffOff: Int
		@usableFromInline internal let apResInertOff: Int
		@usableFromInline internal let apGammaScratchOff: Int
		@usableFromInline internal let apInvDScratchOff: Int
		@usableFromInline internal let apXi0ScratchOff: Int

		@usableFromInline internal let cMatOff: Int
		@usableFromInline internal let psiHoleOff: Int
		@usableFromInline internal let sStructOff: Int
		@usableFromInline internal let aCavScratchOff: Int
		@usableFromInline internal let rCavScratchOff: Int
		@usableFromInline internal let piBarScratchOff: Int
		@usableFromInline internal let phiPortOff: Int
		@usableFromInline internal let zoneAreaOff: Int

		public init?(
			sampleRate: Float64 = 48_000.0,
			walls: Array<StructuralWall>,
			cavity: CavitySpec,
			apertures: Array<SoundholeAperture>,
			airDensity rho0: Float64 = 1.204,
			speedOfSound c0: Float64 = 343.0,
			apertureSmoothingSeconds: Float64 = 0.002
		) {
			guard sampleRate.isFinite, sampleRate > 0.0, rho0.isFinite, rho0 > 0.0, c0.isFinite, c0 > 0.0 else { return nil }
			let dt = 1.0 / sampleRate, halfDt = 0.5 * dt

			let cavVolume: Float64, cavCompliance: Float64
			var cavOmega: [Float64] = [], cavSigma: [Float64] = [], cavFreqsHz: [Float64] = []
			var tetMeshOpt: Geometry3D.TetrahedralMesh? = nil
			var cavNodalModes: [Float64] = []

			switch cavity {
			case .lumped(let vol, let dampHz):
				guard vol.isFinite, vol > 0.0 else { return nil }
				cavVolume = vol; cavCompliance = vol / (rho0 * c0 * c0)
				cavOmega = [0.0]; cavSigma = [max(0.0, 2.0 * .pi * dampHz)]; cavFreqsHz = [0.0]

			case .tetrahedralMesh(let mesh, let maxModes, let maxFreqHz, let lossFactor, let helmDampHz):
				let nv = mesh.vertexCount, vol = mesh.totalVolume
				guard nv >= 4, vol > 0.0, maxModes >= 1 else { return nil }
				cavVolume = vol; cavCompliance = vol / (rho0 * c0 * c0); tetMeshOpt = mesh

				let raw = Geometry3D.assembleVolumeMatrices(mesh: mesh)
				let invRho = 1.0 / rho0, invBulk = 1.0 / (rho0 * c0 * c0)
				let csc = femAssembleLowerSymmetricCSC(
					dimension: nv, rows: raw.rows, cols: raw.cols,
					stiffness: raw.stiffness.map { $0 * invRho }, mass: raw.mass.map { $0 * invBulk }
				)
				let lamScale = pow(.pi * c0 / max(1e-3, pow(vol, 1.0 / 3.0)), 2.0)
				let shift = max(1.0, 0.05 * lamScale), want = min(nv, maxModes)
				let lamMax = maxFreqHz.isFinite ? pow(2.0 * .pi * maxFreqHz, 2.0) : .infinity

				let eig = femWithSparseEigsLock {
					FEM.lowestEigenpairs(
						dimension: nv, columnStarts: csc.columnStarts, rowIndices: csc.rowIndices,
						stiffness: csc.stiffness, mass: csc.mass, maxCount: want, lambdaMax: lamMax, shift: shift
					)
				}
				guard eig.status == .ok, eig.count >= 1 else { return nil }
				let etaCav = max(0.0, lossFactor)
				for idx in 0..<eig.count {
					let lam = eig.eigenvalues[idx]
					if idx == 0 || lam <= 1e-4 * lamScale {
						if cavOmega.isEmpty {
							cavOmega.append(0.0); cavFreqsHz.append(0.0)
							cavSigma.append(max(0.0, 2.0 * .pi * helmDampHz))
							cavNodalModes.append(contentsOf: repeatElement(1.0 / cavCompliance.squareRoot(), count: nv))
						}
					} else {
						let om = lam.squareRoot()
						guard om * dt < .pi * 0.985 else { continue }
						cavOmega.append(om); cavFreqsHz.append(om / (2.0 * .pi))
						cavSigma.append(0.5 * etaCav * om)
						cavNodalModes.append(contentsOf: eig.eigenvector(idx))
					}
				}
			}

			let Nc = cavOmega.count
			guard Nc >= 1 else { return nil }
			let psi0Uniform = 1.0 / cavCompliance.squareRoot()

			func evalCavityMode(_ c: Int, at pt: SIMD3<Float64>) -> Float64 {
				if c == 0 { return psi0Uniform }
				guard let mesh = tetMeshOpt, let loc = mesh.locate(pt) else { return 0.0 }
				let tet = mesh.tetrahedra[loc.element], col = c * mesh.vertexCount
				return loc.weights.x * cavNodalModes[col + Int(tet.x)]
					+ loc.weights.y * cavNodalModes[col + Int(tet.y)]
					+ loc.weights.z * cavNodalModes[col + Int(tet.z)]
					+ loc.weights.w * cavNodalModes[col + Int(tet.w)]
			}

			var sOmegas: [Float64] = [], sSigmas: [Float64] = []
			var totalPorts = 0, totalZones = 0, Ns = 0
			var wallKept: [[Int]] = []
			for w in walls {
				totalPorts += max(0, w.portCount); totalZones += max(0, w.zoneCount)
				let kept = (0..<w.modeCount).filter { w.omega[$0] > 0.0 && w.omega[$0] * dt < .pi * 0.985 }
				wallKept.append(kept); Ns += kept.count
			}

			let H = apertures.count
			var phiPortMat = [Float64](repeating: 0.0, count: max(1, totalPorts * max(1, Ns)))
			var zoneAreaMat = [Float64](repeating: 0.0, count: max(1, totalZones * max(1, Ns)))
			var cCoupleMat = [Float64](repeating: 0.0, count: Nc * max(1, Ns))

			var sCursor = 0, pCursor = 0, zCursor = 0
			for (wIdx, w) in walls.enumerated() {
				let kept = wallKept[wIdx], mAll = w.modeCount, sign = w.outwardNormalSign
				for (k, srcM) in kept.enumerated() {
					let sGlobal = sCursor + k
					sOmegas.append(w.omega[srcM]); sSigmas.append(max(0.0, w.sigma[srcM]))
					for p in 0..<w.portCount { phiPortMat[(pCursor + p) * Ns + sGlobal] = w.portToMode[p * mAll + srcM] }
					var totalModeArea = 0.0
					for z in 0..<w.zoneCount {
						let za = w.modeToZoneArea[z * mAll + srcM] * sign
						zoneAreaMat[(zCursor + z) * Ns + sGlobal] = za; totalModeArea += za
					}
					if w.cavityBacked {
						cCoupleMat[sGlobal] = psi0Uniform * totalModeArea
						if Nc > 1 {
							if let quad = w.surfaceQuadrature {
								for c in 1..<Nc {
									var acc = 0.0
									for qp in quad { acc += evalCavityMode(c, at: qp.position) * qp.areaWeights[srcM] * sign }
									cCoupleMat[c * Ns + sGlobal] = acc
								}
							} else {
								for c in 1..<Nc {
									var acc = 0.0
									for z in 0..<w.zoneCount {
										let pt = (z < w.zoneCenters.count) ? w.zoneCenters[z] : .zero
										acc += evalCavityMode(c, at: pt) * (w.modeToZoneArea[z * mAll + srcM] * sign)
									}
									cCoupleMat[c * Ns + sGlobal] = acc
								}
							}
						}
					}
				}
				sCursor += kept.count; pCursor += w.portCount; zCursor += w.zoneCount
			}

			var psiHole = [Float64](repeating: 0.0, count: max(1, H * Nc))
			for h in 0..<H {
				for c in 0..<Nc { psiHole[h * Nc + c] = evalCavityMode(c, at: apertures[h].position) }
			}

			let NsAlloc = max(1, Ns), HAlloc = max(1, H), PAlloc = max(1, totalPorts), ZAlloc = max(1, totalZones)
			var cursor = 0
			func reserve(_ n: Int) -> Int { let start = cursor; cursor += n; return start }

			let sQ = reserve(NsAlloc), sV = reserve(NsAlloc), sWSq = reserve(NsAlloc), sInvD = reserve(NsAlloc)
			let sFS = reserve(NsAlloc), sV0S = reserve(NsAlloc), sAS = reserve(NsAlloc)
			let cEta = reserve(Nc), cPi = reserve(Nc), cWSq = reserve(Nc), cD = reserve(Nc)
			let apXi = reserve(HAlloc), apACur = reserve(HAlloc), apATgt = reserve(HAlloc)
			let apArea = reserve(HAlloc), apNeck = reserve(HAlloc), apFlng = reserve(HAlloc)
			let apBNu = reserve(HAlloc), apRCf = reserve(HAlloc), apResIn = reserve(HAlloc)
			let apGamS = reserve(HAlloc), apInvDS = reserve(HAlloc), apXi0S = reserve(HAlloc)
			let cMat = reserve(Nc * NsAlloc), psiH = reserve(HAlloc * Nc)
			let sStr = reserve(Nc * Nc), aCavS = reserve(Nc * Nc), rCavS = reserve(Nc), piBarS = reserve(Nc)
			let phiP = reserve(PAlloc * NsAlloc), zArea = reserve(ZAlloc * NsAlloc)

			guard let mem = femAllocateAligned(count: cursor, as: Float64.self) else { return nil }

			for s in 0..<Ns {
				let omWarp = (1.0 / halfDt) * tan(0.5 * sOmegas[s] * dt), wSq = omWarp * omWarp
				mem[sWSq + s] = wSq
				mem[sInvD + s] = 1.0 / (1.0 + dt * sSigmas[s] + halfDt * halfDt * wSq)
			}
			for c in 0..<Nc {
				let wSq = (cavOmega[c] > 0.0) ? pow((1.0 / halfDt) * tan(0.5 * cavOmega[c] * dt), 2.0) : 0.0
				mem[cWSq + c] = wSq; mem[cD + c] = 1.0 + dt * cavSigma[c] + halfDt * halfDt * wSq
			}

			let kinViscAir = 1.5e-5
			for h in 0..<H {
				let ap = apertures[h]
				mem[apACur + h] = ap.initialOpening; mem[apATgt + h] = ap.initialOpening
				mem[apArea + h] = ap.area; mem[apNeck + h] = ap.neckThickness; mem[apFlng + h] = ap.flangeFactor
				let fHelmFull = max(20.0, ap.helmholtzFrequencyHz(cavityVolume: cavVolume, speedOfSound: c0, opening: 1.0))
				let omHelmFull = 2.0 * .pi * fHelmFull
				if let qExp = ap.qualityFactor, qExp > 0.0 {
					mem[apBNu + h] = omHelmFull / qExp; mem[apRCf + h] = 0.0
				} else {
					let rFull = max(1e-4, (ap.area / .pi).squareRoot())
					mem[apBNu + h] = 2.0 * (2.0 * kinViscAir * omHelmFull).squareRoot() / rFull
					mem[apRCf + h] = (rho0 * omHelmFull * omHelmFull) / (2.0 * .pi * c0)
				}
				// Ingard (1953) modal-completion compensation: subtract resolved 3D mode interior inertance from interior flange
				var m3DOverRho = 0.0
				if Nc > 1 {
					for c in 1..<Nc where cavOmega[c] > 0.0 {
						let ps = psiHole[h * Nc + c]
						m3DOverRho += (ps * ps) / (rho0 * cavOmega[c] * cavOmega[c])
					}
				}
				mem[apResIn + h] = m3DOverRho
			}

			if Ns > 0 {
				for idx in 0..<(Nc * Ns) { mem[cMat + idx] = cCoupleMat[idx] }
				for idx in 0..<(totalPorts * Ns) { mem[phiP + idx] = phiPortMat[idx] }
				for idx in 0..<(totalZones * Ns) { mem[zArea + idx] = zoneAreaMat[idx] }
			}
			for idx in 0..<(H * Nc) { mem[psiH + idx] = psiHole[idx] }

			let tau2 = halfDt * halfDt
			for r in 0..<Nc {
				for c in r..<Nc {
					var sum = (r == c) ? mem[cD + r] : 0.0
					if Ns > 0 {
						let rowR = mem.advanced(by: cMat + r * Ns), rowC = mem.advanced(by: cMat + c * Ns)
						for s in 0..<Ns { sum += tau2 * rowR[s] * rowC[s] * mem[sInvD + s] }
					}
					mem[sStr + r * Nc + c] = sum; mem[sStr + c * Nc + r] = sum
				}
			}

			let tauSlew = max(0.0, apertureSmoothingSeconds)
			self.sampleRate = sampleRate; self.dt = dt; self.airDensity = rho0; self.speedOfSound = c0
			self.cavityVolume = cavVolume; self.cavityCompliance = cavCompliance
			self.structuralModeCount = Ns; self.portCount = totalPorts; self.structuralZoneCount = totalZones
			self.cavityModeCount = Nc; self.apertureCount = H
			self.cavityEigenfrequenciesHz = cavFreqsHz; self.apertures = apertures
			self.slab = mem; self.slewCoeff = (tauSlew <= 1e-7) ? 1.0 : (1.0 - exp(-dt / tauSlew))

			self.sQOff = sQ; self.sVOff = sV; self.sWarpSqOff = sWSq; self.sInvDOff = sInvD
			self.sFScratchOff = sFS; self.sV0ScratchOff = sV0S; self.sAScratchOff = sAS
			self.cEtaOff = cEta; self.cPiOff = cPi; self.cWarpSqOff = cWSq; self.cDOff = cD
			self.apXiOff = apXi; self.apAlphaCurOff = apACur; self.apAlphaTargetOff = apATgt
			self.apAreaOff = apArea; self.apNeckOff = apNeck; self.apFlangeOff = apFlng
			self.apBaseNuOff = apBNu; self.apRadCoeffOff = apRCf; self.apResInertOff = apResIn
			self.apGammaScratchOff = apGamS; self.apInvDScratchOff = apInvDS; self.apXi0ScratchOff = apXi0S
			self.cMatOff = cMat; self.psiHoleOff = psiH; self.sStructOff = sStr
			self.aCavScratchOff = aCavS; self.rCavScratchOff = rCavS; self.piBarScratchOff = piBarS
			self.phiPortOff = phiP; self.zoneAreaOff = zArea
		}

		deinit { Darwin.free(slab) }

		@inlinable
		public func setApertureOpening(_ alpha: Float64, index: Int = 0) {
			guard index >= 0, index < apertureCount, alpha.isFinite else { return }
			slab[apAlphaTargetOff + index] = min(max(alpha, 0.0), 1.0)
		}

		@inlinable
		public func setApertureOpeningImmediate(_ alpha: Float64, index: Int = 0) {
			guard index >= 0, index < apertureCount, alpha.isFinite else { return }
			let clamped = min(max(alpha, 0.0), 1.0)
			slab[apAlphaTargetOff + index] = clamped
			slab[apAlphaCurOff + index] = clamped
		}

		@inlinable
		public func apertureOpening(at index: Int = 0) -> Float64 {
			(index >= 0 && index < apertureCount) ? slab[apAlphaCurOff + index] : 0.0
		}

		@inlinable
		public func reset() {
			if structuralModeCount > 0 {
				Darwin.memset(slab.advanced(by: sQOff), 0, structuralModeCount * MemoryLayout<Float64>.stride)
				Darwin.memset(slab.advanced(by: sVOff), 0, structuralModeCount * MemoryLayout<Float64>.stride)
			}
			Darwin.memset(slab.advanced(by: cEtaOff), 0, cavityModeCount * MemoryLayout<Float64>.stride)
			Darwin.memset(slab.advanced(by: cPiOff), 0, cavityModeCount * MemoryLayout<Float64>.stride)
			if apertureCount > 0 {
				Darwin.memset(slab.advanced(by: apXiOff), 0, apertureCount * MemoryLayout<Float64>.stride)
			}
		}

		public var energyJoules: Float64 {
			var e = 0.0
			for s in 0..<structuralModeCount {
				let q = slab[sQOff + s], v = slab[sVOff + s]
				e = Darwin.fma(0.5, v * v + slab[sWarpSqOff + s] * q * q, e)
			}
			for c in 0..<cavityModeCount {
				let eta = slab[cEtaOff + c], pi = slab[cPiOff + c]
				e = Darwin.fma(0.5, pi * pi + slab[cWarpSqOff + c] * eta * eta, e)
			}
			for h in 0..<apertureCount {
				let xi = slab[apXiOff + h]
				e = Darwin.fma(0.5, xi * xi, e)
			}
			return e
		}

		@inline(__always)
		private static func solveSPDCholesky(
			order n: Int, matrix a: UnsafeMutablePointer<Float64>,
			rhs b: UnsafePointer<Float64>, into x: UnsafeMutablePointer<Float64>
		) {
			if n == 1 { x[0] = b[0] / a[0]; return }
			for i in 0..<n {
				for j in 0...i {
					var sum = a[i * n + j]
					for k in 0..<j { sum = Darwin.fma(-a[i * n + k], a[j * n + k], sum) }
					a[i * n + j] = (i == j) ? max(1e-18, sum).squareRoot() : (sum / a[j * n + j])
				}
			}
			for i in 0..<n {
				var sum = b[i]
				for k in 0..<i { sum = Darwin.fma(-a[i * n + k], x[k], sum) }
				x[i] = sum / a[i * n + i]
			}
			for i in stride(from: n - 1, through: 0, by: -1) {
				var sum = x[i]
				for k in (i + 1)..<n { sum = Darwin.fma(-a[k * n + i], x[k], sum) }
				x[i] = sum / a[i * n + i]
			}
		}

		public func stepSample(
			portForces: UnsafePointer<Float64>? = nil,
			apertureExternalPressures: UnsafePointer<Float64>? = nil,
			internalVolumeVelocity: Float64 = 0.0,
			portVelocities: UnsafeMutablePointer<Float64>? = nil,
			structuralZoneVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil,
			apertureVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil
		) {
			let Ns = structuralModeCount, Nc = cavityModeCount, H = apertureCount
			let P = portCount, Z = structuralZoneCount
			let tau = 0.5 * dt, tau2 = tau * tau, invDt = sampleRate, invRho = 1.0 / airDensity

			let sQ = slab.advanced(by: sQOff), sV = slab.advanced(by: sVOff)
			let sWSq = slab.advanced(by: sWarpSqOff), sInvD = slab.advanced(by: sInvDOff)
			let sF = slab.advanced(by: sFScratchOff), sV0 = slab.advanced(by: sV0ScratchOff), sA = slab.advanced(by: sAScratchOff)
			let cEta = slab.advanced(by: cEtaOff), cPi = slab.advanced(by: cPiOff), cWSq = slab.advanced(by: cWarpSqOff)
			let apXi = slab.advanced(by: apXiOff), apACur = slab.advanced(by: apAlphaCurOff), apATgt = slab.advanced(by: apAlphaTargetOff)
			let apArea = slab.advanced(by: apAreaOff), apNeck = slab.advanced(by: apNeckOff), apFlng = slab.advanced(by: apFlangeOff)
			let apBNu = slab.advanced(by: apBaseNuOff), apRCf = slab.advanced(by: apRadCoeffOff), apResIn = slab.advanced(by: apResInertOff)
			let apGam = slab.advanced(by: apGammaScratchOff), apInvD = slab.advanced(by: apInvDScratchOff), apXi0 = slab.advanced(by: apXi0ScratchOff)
			let cMat = slab.advanced(by: cMatOff), psiH = slab.advanced(by: psiHoleOff), sStr = slab.advanced(by: sStructOff)
			let aCav = slab.advanced(by: aCavScratchOff), rCav = slab.advanced(by: rCavScratchOff), piBar = slab.advanced(by: piBarScratchOff)

			if Ns > 0 {
				Darwin.memset(sF, 0, Ns * MemoryLayout<Float64>.stride)
				if let pf = portForces, P > 0 {
					let phiBase = slab.advanced(by: phiPortOff)
					for p in 0..<P where pf[p] != 0.0 {
						let fp = pf[p], row = phiBase.advanced(by: p * Ns)
						for s in 0..<Ns { sF[s] = Darwin.fma(row[s], fp, sF[s]) }
					}
				}
				for s in 0..<Ns {
					sV0[s] = Darwin.fma(-tau * sWSq[s], sQ[s], Darwin.fma(tau, sF[s], sV[s])) * sInvD[s]
				}
			}

			for h in 0..<H {
				let tgt = apATgt[h]
				var cur = apACur[h] + slewCoeff * (tgt - apACur[h])
				if tgt == 0.0 && cur < 1e-7 { cur = 0.0 }
				apACur[h] = cur
				let gam: Float64, nuTot: Float64
				if cur > 0.0 {
					let sOpen = apArea[h] * cur, aEff = (sOpen / .pi).squareRoot()
					let lAnalytical = apNeck[h] + apFlng[h] * aEff
					let maxIntFlange = min((8.0 / (3.0 * .pi)) * aEff, 0.5 * apFlng[h] * aEff)
					let lEff = max(1e-12, lAnalytical - min(maxIntFlange, sOpen * apResIn[h]))
					let invM = (sOpen * invRho) / lEff
					gam = invM.squareRoot()
					nuTot = apBNu[h] / max(0.25, cur.squareRoot()) + apRCf[h] * invM + 120.0 * pow(1.0 - cur, 4.0)
				} else {
					gam = 0.0; nuTot = 120.0
				}
				let invDh = 1.0 / (1.0 + tau * nuTot)
				apGam[h] = gam; apInvD[h] = invDh
				let extDrive = (apertureExternalPressures != nil) ? (-tau * gam * apertureExternalPressures![h]) : 0.0
				apXi0[h] = (apXi[h] + extDrive) * invDh
			}

			Darwin.memcpy(aCav, sStr, Nc * Nc * MemoryLayout<Float64>.stride)
			let psi0Uniform = 1.0 / cavityCompliance.squareRoot()
			for c in 0..<Nc {
				var rhs = Darwin.fma(-tau * cWSq[c], cEta[c], cPi[c])
				if c == 0 && internalVolumeVelocity != 0.0 { rhs += tau * psi0Uniform * internalVolumeVelocity }
				if Ns > 0 {
					let rowC = cMat.advanced(by: c * Ns)
					var cvSum = 0.0
					for s in 0..<Ns { cvSum = Darwin.fma(rowC[s], sV0[s], cvSum) }
					rhs -= tau * cvSum
				}
				rCav[c] = rhs
			}
			for h in 0..<H where apGam[h] > 0.0 {
				let gam = apGam[h], psiRow = psiH.advanced(by: h * Nc)
				let rankW = tau2 * (gam * gam) * apInvD[h], rhsW = tau * gam * apXi0[h]
				for r in 0..<Nc {
					let pr = psiRow[r]
					rCav[r] -= rhsW * pr
					for c in 0...r { aCav[r * Nc + c] = Darwin.fma(rankW * pr, psiRow[c], aCav[r * Nc + c]) }
				}
			}

			Self.solveSPDCholesky(order: Nc, matrix: aCav, rhs: rCav, into: piBar)
			for c in 0..<Nc {
				let pb = piBar[c]
				cEta[c] = Darwin.fma(dt, pb, cEta[c]); cPi[c] = 2.0 * pb - cPi[c]
			}

			if Ns > 0 {
				for s in 0..<Ns {
					var cDotPi = 0.0
					for c in 0..<Nc { cDotPi = Darwin.fma(cMat[c * Ns + s], piBar[c], cDotPi) }
					let vBar = Darwin.fma(tau * sInvD[s], cDotPi, sV0[s])
					let vPrev = sV[s], vNext = 2.0 * vBar - vPrev
					sQ[s] = Darwin.fma(dt, vBar, sQ[s]); sV[s] = vNext
					sV0[s] = vBar; sA[s] = (vNext - vPrev) * invDt
				}
				if let outPV = portVelocities, P > 0 {
					let phiBase = slab.advanced(by: phiPortOff)
					for p in 0..<P {
						let row = phiBase.advanced(by: p * Ns)
						var acc = 0.0
						for s in 0..<Ns { acc = Darwin.fma(row[s], sV0[s], acc) }
						outPV[p] = acc
					}
				}
				if let outZA = structuralZoneVolumeAccelerations, Z > 0 {
					let zBase = slab.advanced(by: zoneAreaOff)
					for z in 0..<Z {
						let row = zBase.advanced(by: z * Ns)
						var acc = 0.0
						for s in 0..<Ns { acc = Darwin.fma(row[s], sA[s], acc) }
						outZA[z] = acc
					}
				}
			} else {
				if let outPV = portVelocities, P > 0 { Darwin.memset(outPV, 0, P * MemoryLayout<Float64>.stride) }
				if let outZA = structuralZoneVolumeAccelerations, Z > 0 { Darwin.memset(outZA, 0, Z * MemoryLayout<Float64>.stride) }
			}

			for h in 0..<H {
				let gam = apGam[h], xiPrev = apXi[h]
				var pHole = 0.0
				if gam > 0.0 {
					let psiRow = psiH.advanced(by: h * Nc)
					for c in 0..<Nc { pHole = Darwin.fma(psiRow[c], piBar[c], pHole) }
				}
				let xiBar = Darwin.fma(tau * gam * apInvD[h], pHole, apXi0[h])
				let xiNext = 2.0 * xiBar - xiPrev
				apXi[h] = xiNext
				if let outApAcc = apertureVolumeAccelerations {
					outApAcc[h] = gam * (xiNext - xiPrev) * invDt
				}
			}
		}

		public func stepBlock(
			portForces: UnsafePointer<Float64>? = nil,
			apertureExternalPressures: UnsafePointer<Float64>? = nil,
			portVelocities: UnsafeMutablePointer<Float64>? = nil,
			structuralZoneVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil,
			apertureVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil,
			frameCount: Int
		) {
			guard frameCount > 0 else { return }
			let P = portCount, Z = structuralZoneCount, H = apertureCount
			for n in 0..<frameCount {
				stepSample(
					portForces: (portForces != nil && P > 0) ? portForces!.advanced(by: n * P) : nil,
					apertureExternalPressures: (apertureExternalPressures != nil && H > 0) ? apertureExternalPressures!.advanced(by: n * H) : nil,
					portVelocities: (portVelocities != nil && P > 0) ? portVelocities!.advanced(by: n * P) : nil,
					structuralZoneVolumeAccelerations: (structuralZoneVolumeAccelerations != nil && Z > 0) ? structuralZoneVolumeAccelerations!.advanced(by: n * Z) : nil,
					apertureVolumeAccelerations: (apertureVolumeAccelerations != nil && H > 0) ? apertureVolumeAccelerations!.advanced(by: n * H) : nil
				)
			}
		}
	}
}

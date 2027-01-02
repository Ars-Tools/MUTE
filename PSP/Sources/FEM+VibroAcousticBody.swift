//
//  FEM+VibroAcousticBody.swift
//  MUTE — Coupled Structural Walls × Internal 3D Cavity × Real-Time Dynamic Variable-Area Soundhole Apertures
//         (`FEM.SoundholeAperture` & 100% RT-Safe `FEM.VibroAcousticBody`).
//
import Accelerate
import Acoustica
import Darwin
import Foundation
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
				_ membrane: Membrane2D, includeSlopePorts: Bool = false,
				planeZ: Float64 = 0.0, offsetXY: SIMD2<Float64> = .zero,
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
				let pIn = membrane.pins.count
				let pOut = includeSlopePorts ? (2 * pIn) : pIn
				let pMat: [Float64]
				if includeSlopePorts {
					var mat = [Float64](repeating: 0.0, count: pOut * mCount)
					for p in 0..<pIn {
						for m in 0..<mCount {
							mat[(2 * p) * mCount + m] = membrane.pinToMode[p * mCount + m]
							mat[(2 * p + 1) * mCount + m] = membrane.slopeToMode[p * mCount + m]
						}
					}
					pMat = mat
				} else {
					pMat = membrane.pinToMode
				}
				var wall = Self(
					omega: membrane.omega, sigma: membrane.sigma, portCount: pOut,
					portToMode: pMat, zoneCount: membrane.zoneCount,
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

		@inline(__always)
		private var cLayout: PSPVibroAcousticLayout {
			PSPVibroAcousticLayout(
				structural_mode_count: structuralModeCount,
				cavity_mode_count: cavityModeCount,
				aperture_count: apertureCount,
				port_count: portCount,
				structural_zone_count: structuralZoneCount,
				dt: dt,
				sample_rate: sampleRate,
				air_density: airDensity,
				cavity_compliance: cavityCompliance,
				slew_coeff: slewCoeff,
				s_q_off: sQOff,
				s_v_off: sVOff,
				s_warp_sq_off: sWarpSqOff,
				s_inv_d_off: sInvDOff,
				s_f_scratch_off: sFScratchOff,
				s_v0_scratch_off: sV0ScratchOff,
				s_a_scratch_off: sAScratchOff,
				c_eta_off: cEtaOff,
				c_pi_off: cPiOff,
				c_warp_sq_off: cWarpSqOff,
				ap_xi_off: apXiOff,
				ap_alpha_cur_off: apAlphaCurOff,
				ap_alpha_target_off: apAlphaTargetOff,
				ap_area_off: apAreaOff,
				ap_neck_off: apNeckOff,
				ap_flange_off: apFlangeOff,
				ap_base_nu_off: apBaseNuOff,
				ap_rad_coeff_off: apRadCoeffOff,
				ap_res_inert_off: apResInertOff,
				ap_gamma_scratch_off: apGammaScratchOff,
				ap_inv_d_scratch_off: apInvDScratchOff,
				ap_xi0_scratch_off: apXi0ScratchOff,
				phi_port_off: phiPortOff,
				zone_area_off: zoneAreaOff,
				c_mat_off: cMatOff,
				psi_hole_off: psiHoleOff,
				s_struct_off: sStructOff,
				a_cav_scratch_off: aCavScratchOff,
				r_cav_scratch_off: rCavScratchOff,
				pi_bar_scratch_off: piBarScratchOff
			)
		}

		public var energyJoules: Float64 {
			var layout = cLayout
			return withUnsafePointer(to: &layout) { psp_vibroacoustic_body_energy(slab, $0) }
		}

		public func stepSample(
			portForces: UnsafePointer<Float64>? = nil,
			apertureExternalPressures: UnsafePointer<Float64>? = nil,
			internalVolumeVelocity: Float64 = 0.0,
			portVelocities: UnsafeMutablePointer<Float64>? = nil,
			structuralZoneVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil,
			apertureVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil
		) {
			var layout = cLayout
			withUnsafePointer(to: &layout) { lPtr in
				psp_vibroacoustic_body_step_sample(
					slab,
					lPtr,
					portForces,
					apertureExternalPressures,
					internalVolumeVelocity,
					portVelocities,
					structuralZoneVolumeAccelerations,
					apertureVolumeAccelerations
				)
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
			var layout = cLayout
			withUnsafePointer(to: &layout) { lPtr in
				psp_vibroacoustic_body_step_block(
					slab,
					lPtr,
					portForces,
					apertureExternalPressures,
					portVelocities,
					structuralZoneVolumeAccelerations,
					apertureVolumeAccelerations,
					frameCount
				)
			}
		}
	}
}

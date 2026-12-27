//
//  FEM+BeamAndDuct1D.swift
//  MUTE — Instrument-Agnostic 1D Structural Beam FEM (`FEM.Beam1D`) &
//         1D Variable-Area Webster Horn / Acoustic Bore FEM (`FEM.AcousticDuct1D`)
//         Exporting Directly to RT-Safe Multi-Port `FSP.ModalPortBank`.
//
import Accelerate
import Darwin
import Foundation
import FSP

// MARK: - Internal Shared FEM Assembly & Aligned Allocation Helpers

@usableFromInline
internal let femSparseEigsLock = NSLock()

@inline(__always)
internal func femWithSparseEigsLock<R>(_ body: () -> R) -> R {
	femSparseEigsLock.lock()
	defer { femSparseEigsLock.unlock() }
	return body()
}

@inline(__always)
internal func femAllocateAligned<T>(count: Int, as _: T.Type = T.self) -> UnsafeMutablePointer<T>? {
	let bytes = (max(1, count) * MemoryLayout<T>.stride + 63) & ~63
	var raw: UnsafeMutableRawPointer? = nil
	guard Darwin.posix_memalign(&raw, 64, bytes) == 0, let valid = raw else { return nil }
	Darwin.memset(valid, 0, bytes)
	return valid.assumingMemoryBound(to: T.self)
}

/// Assemble deduplicated, row-sorted lower-triangle CSC arrays `(columnStarts, rowIndices, stiffness, mass)`
/// from symmetric coordinate triplets `(rows, cols, kVals, mVals)` (`0 <= col <= row < dimension`).
internal func femAssembleLowerSymmetricCSC(
	dimension n: Int,
	rows: Array<Int32>,
	cols: Array<Int32>,
	stiffness: Array<Float64>,
	mass: Array<Float64>
) -> (columnStarts: Array<Int>, rowIndices: Array<Int32>, stiffness: Array<Float64>, mass: Array<Float64>) {
	guard n > 0 else { return ([0], [], [], []) }
	var perCol = Array<Array<(row: Int32, k: Float64, m: Float64)>>(repeating: [], count: n)
	for c in 0..<n {
		perCol[c].reserveCapacity(8)
		perCol[c].append((Int32(c), 0.0, 0.0))
	}
	let count = min(min(rows.count, cols.count), min(stiffness.count, mass.count))
	for idx in 0..<count {
		let r = Int(rows[idx]), c = Int(cols[idx])
		guard c >= 0, r >= c, r < n else { continue }
		perCol[c].append((Int32(r), stiffness[idx], mass[idx]))
	}
	var columnStarts = Array<Int>(repeating: 0, count: n + 1)
	var outRows: Array<Int32> = [], outK: Array<Float64> = [], outM: Array<Float64> = []
	outRows.reserveCapacity(count / 2 + n)
	outK.reserveCapacity(count / 2 + n)
	outM.reserveCapacity(count / 2 + n)

	for c in 0..<n {
		columnStarts[c] = outRows.count
		var entries = perCol[c]
		entries.sort { $0.row < $1.row }
		var curRow = entries[0].row, sumK = entries[0].k, sumM = entries[0].m
		for i in 1..<entries.count {
			let e = entries[i]
			if e.row == curRow {
				sumK += e.k; sumM += e.m
			} else {
				outRows.append(curRow); outK.append(sumK); outM.append(sumM)
				curRow = e.row; sumK = e.k; sumM = e.m
			}
		}
		outRows.append(curRow); outK.append(sumK); outM.append(sumM)
	}
	columnStarts[n] = outRows.count
	return (columnStarts, outRows, outK, outM)
}

// 4-point Gauss-Legendre quadrature mapped onto [0, 1] (exact up to polynomial degree 7)
private let gl4Nodes01: [Float64] = [
	0.5 * (1.0 - 0.86113631159405257522),
	0.5 * (1.0 - 0.33998104358485626480),
	0.5 * (1.0 + 0.33998104358485626480),
	0.5 * (1.0 + 0.86113631159405257522)
]
private let gl4Weights01: [Float64] = [
	0.5 * 0.34785484513745385737,
	0.5 * 0.65214515486254614263,
	0.5 * 0.65214515486254614263,
	0.5 * 0.34785484513745385737
]

// MARK: - 1. 1D Non-Uniform C¹ Cubic Hermite / Locking-Free Timoshenko Beam (`FEM.Beam1D`)

extension FEM {
	/// Instrument-agnostic 1D non-uniform structural beam modal solver (`[0, length]`) using 2-DOF/node `[w, θ]`
	/// locking-free C¹ Cubic Hermite / Timoshenko finite elements and certified Sparse Block Lanczos (`FEM.lowestEigenpairs`).
	public struct Beam1D: Sendable {
		public enum BoundaryCondition: Sendable, Equatable {
			case clamped
			case pinned
			case free
			case elastic(translationalStiffness: Float64, rotationalStiffness: Float64 = 0.0)
		}

		public enum PortKind: Sendable, Equatable {
			case transverse
			case slope
		}

		public struct Port: Sendable, Equatable {
			public var position: Float64
			public var kind: PortKind

			@inlinable
			public init(position: Float64, kind: PortKind = .transverse) {
				self.position = position; self.kind = kind
			}
		}

		public struct PointAttachment: Sendable, Equatable {
			public var position: Float64
			public var mass: Float64
			public var rotaryInertia: Float64
			public var translationalStiffness: Float64
			public var rotationalStiffness: Float64

			@inlinable
			public init(
				position: Float64, mass: Float64 = 0.0, rotaryInertia: Float64 = 0.0,
				translationalStiffness: Float64 = 0.0, rotationalStiffness: Float64 = 0.0
			) {
				self.position = position; self.mass = mass; self.rotaryInertia = rotaryInertia
				self.translationalStiffness = translationalStiffness; self.rotationalStiffness = rotationalStiffness
			}
		}

		public let length: Float64
		public let elementCount: Int
		public let dofCount: Int
		public let modeCount: Int
		public let rigidBodyModeCount: Int
		public let solveStatus: FEM.EigenStatus
		public let maxCertificateResidual: Float64
		public let eigenfrequenciesHz: Array<Float64>
		public let omega: Array<Float64>
		public let sigma: Array<Float64>
		public let ports: Array<Port>
		public let portToMode: Array<Float64>
		public let modeAreaIntegral: Array<Float64>

		@usableFromInline internal let fullModes: Array<Float64>
		@usableFromInline internal let elementShearPhi: Array<Float64>

		@inline(__always)
		private static func shapeFunctions(
			s: Float64, h: Float64, phiShear: Float64
		) -> (nw: SIMD4<Float64>, nt: SIMD4<Float64>, dntDx: SIMD4<Float64>, gamma: SIMD4<Float64>) {
			let mu = 1.0 / (1.0 + phiShear), s2 = s * s, s3 = s2 * s, invH = 1.0 / h
			let nw = SIMD4<Float64>(
				mu * (1.0 - 3.0 * s2 + 2.0 * s3 + phiShear * (1.0 - s)),
				h * mu * (s - 2.0 * s2 + s3 + 0.5 * phiShear * (s - s2)),
				mu * (3.0 * s2 - 2.0 * s3 + phiShear * s),
				h * mu * (-s2 + s3 + 0.5 * phiShear * (-s + s2))
			)
			let nt = SIMD4<Float64>(
				(6.0 * mu * invH) * (-s + s2),
				mu * (1.0 - 4.0 * s + 3.0 * s2 + phiShear * (1.0 - s)),
				(6.0 * mu * invH) * (s - s2),
				mu * (-2.0 * s + 3.0 * s2 + phiShear * s)
			)
			let dntDx = SIMD4<Float64>(
				(6.0 * mu * invH * invH) * (-1.0 + 2.0 * s),
				(mu * invH) * (-4.0 + 6.0 * s - phiShear),
				(6.0 * mu * invH * invH) * (1.0 - 2.0 * s),
				(mu * invH) * (-2.0 + 6.0 * s + phiShear)
			)
			let gScale = mu * phiShear
			let gamma = SIMD4<Float64>(-gScale * invH, -0.5 * gScale, gScale * invH, -0.5 * gScale)
			return (nw, nt, dntDx, gamma)
		}

		public init?(
			length: Float64,
			youngsModulus E: Float64,
			density rho: Float64,
			area: (Float64) -> Float64,
			inertia: (Float64) -> Float64,
			width: ((Float64) -> Float64)? = nil,
			shearModulus G: Float64? = nil,
			shearCorrectionFactor kappaS: Float64 = 5.0 / 6.0,
			includeRotaryInertia: Bool? = nil,
			leftBC: BoundaryCondition = .clamped,
			rightBC: BoundaryCondition = .free,
			attachments: Array<PointAttachment> = [],
			ports: Array<Port> = [],
			lossFactor: Float64 = 0.001,
			rayleighAlpha: Float64 = 0.0,
			rayleighBeta: Float64 = 0.0,
			elementCount: Int = 64,
			maxModes: Int = 32,
			maxModalFreqHz: Float64 = 20_000.0,
			minElasticFreqHz: Float64 = 0.5
		) {
			guard length.isFinite, length > 0.0, E.isFinite, E > 0.0, rho.isFinite, rho > 0.0, maxModes >= 1 else { return nil }
			let ne = max(4, elementCount), numNodes = ne + 1, totalDOFs = 2 * numNodes
			let h = length / Float64(ne)
			let useShear = (G != nil && G! > 0.0 && G!.isFinite && kappaS > 0.0 && kappaS.isFinite)
			let gMod = useShear ? G! : 0.0
			let useRotInertia = includeRotaryInertia ?? useShear

			var fixedDOF = Array<Bool>(repeating: false, count: totalDOFs)
			var bndSprings: Array<(dof: Int, k: Float64)> = []

			func applyBC(_ bc: BoundaryCondition, node: Int) {
				let wDOF = 2 * node, tDOF = 2 * node + 1
				switch bc {
				case .clamped: fixedDOF[wDOF] = true; fixedDOF[tDOF] = true
				case .pinned: fixedDOF[wDOF] = true
				case .free: break
				case .elastic(let kt, let kr):
					if !kt.isFinite { fixedDOF[wDOF] = true } else if kt > 0.0 { bndSprings.append((wDOF, kt)) }
					if !kr.isFinite { fixedDOF[tDOF] = true } else if kr > 0.0 { bndSprings.append((tDOF, kr)) }
				}
			}
			applyBC(leftBC, node: 0)
			applyBC(rightBC, node: ne)

			var dofMap = Array<Int32>(repeating: -1, count: totalDOFs)
			var freeToFull: Array<Int> = []
			freeToFull.reserveCapacity(totalDOFs)
			for d in 0..<totalDOFs where !fixedDOF[d] {
				dofMap[d] = Int32(freeToFull.count)
				freeToFull.append(d)
			}
			let nFree = freeToFull.count
			guard nFree >= 1 else { return nil }

			var rows: [Int32] = [], cols: [Int32] = [], kVals: [Float64] = [], mVals: [Float64] = []
			rows.reserveCapacity(ne * 16 + 16); cols.reserveCapacity(ne * 16 + 16)
			kVals.reserveCapacity(ne * 16 + 16); mVals.reserveCapacity(ne * 16 + 16)

			var elemPhi = Array<Float64>(repeating: 0.0, count: ne)
			var sumA = 0.0, sumI = 0.0

			for e in 0..<ne {
				let x0 = Float64(e) * h
				let aMid = max(1e-16, area(x0 + 0.5 * h)), iMid = max(1e-24, inertia(x0 + 0.5 * h))
				sumA += aMid; sumI += iMid
				let phiE = useShear ? ((12.0 * E * iMid) / (kappaS * gMod * aMid * h * h)) : 0.0
				elemPhi[e] = phiE

				var ke = [Float64](repeating: 0.0, count: 16), me = [Float64](repeating: 0.0, count: 16)
				for q in 0..<4 {
					let s = gl4Nodes01[q], wq = gl4Weights01[q] * h, xq = x0 + s * h
					let aq = max(1e-16, area(xq)), iq = max(1e-24, inertia(xq))
					let sf = Self.shapeFunctions(s: s, h: h, phiShear: phiE)
					let ei = E * iq
					let kga = useShear ? (kappaS * gMod * aq) : 0.0
					let rhoA = rho * aq
					let rhoI = useRotInertia ? (rho * iq) : 0.0
					for a in 0..<4 {
						for b in 0..<4 {
							ke[a * 4 + b] += wq * (ei * sf.dntDx[a] * sf.dntDx[b] + kga * sf.gamma[a] * sf.gamma[b])
							me[a * 4 + b] += wq * (rhoA * sf.nw[a] * sf.nw[b] + rhoI * sf.nt[a] * sf.nt[b])
						}
					}
				}
				let fullIDs = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
				for a in 0..<4 {
					let fr = dofMap[fullIDs[a]]
					guard fr >= 0 else { continue }
					for b in 0..<4 {
						let fc = dofMap[fullIDs[b]]
						guard fc >= 0 else { continue }
						rows.append(fr); cols.append(fc)
						kVals.append(ke[a * 4 + b]); mVals.append(me[a * 4 + b])
					}
				}
			}

			for sp in bndSprings where dofMap[sp.dof] >= 0 {
				let fd = dofMap[sp.dof]
				rows.append(fd); cols.append(fd); kVals.append(sp.k); mVals.append(0.0)
			}

			for att in attachments {
				let xp = min(max(att.position, 0.0), length)
				let e = min(ne - 1, max(0, Int(floor(xp / h))))
				let s = min(max((xp - Float64(e) * h) / h, 0.0), 1.0)
				let sf = Self.shapeFunctions(s: s, h: h, phiShear: elemPhi[e])
				let fullIDs = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
				for a in 0..<4 {
					let fr = dofMap[fullIDs[a]]
					guard fr >= 0 else { continue }
					for b in 0..<4 {
						let fc = dofMap[fullIDs[b]]
						guard fc >= 0 else { continue }
						let ka = max(0.0, att.translationalStiffness) * sf.nw[a] * sf.nw[b]
							+ max(0.0, att.rotationalStiffness) * sf.nt[a] * sf.nt[b]
						let ma = max(0.0, att.mass) * sf.nw[a] * sf.nw[b]
							+ max(0.0, att.rotaryInertia) * sf.nt[a] * sf.nt[b]
						if ka != 0.0 || ma != 0.0 {
							rows.append(fr); cols.append(fc); kVals.append(ka); mVals.append(ma)
						}
					}
				}
			}

			let csc = femAssembleLowerSymmetricCSC(dimension: nFree, rows: rows, cols: cols, stiffness: kVals, mass: mVals)
			let meanA = sumA / Float64(ne), meanI = sumI / Float64(ne)
			let lambdaChar = max(1.0, (12.0 * E * meanI) / (rho * meanA * pow(length, 4.0)))
			let hasFullClamp = (fixedDOF[0] && fixedDOF[1]) || (fixedDOF[2 * ne] && fixedDOF[2 * ne + 1])
				|| (fixedDOF[0] && fixedDOF[2 * ne])
			let shift = hasFullClamp ? 0.0 : max(1.0, 10.0 * lambdaChar)
			let wantRaw = min(nFree, maxModes + 4)
			let lambdaUpper = maxModalFreqHz.isFinite ? pow(2.0 * .pi * maxModalFreqHz, 2.0) : .infinity

			let eig = femWithSparseEigsLock {
				FEM.lowestEigenpairs(
					dimension: nFree, columnStarts: csc.columnStarts, rowIndices: csc.rowIndices,
					stiffness: csc.stiffness, mass: csc.mass, maxCount: wantRaw, lambdaMax: lambdaUpper,
					shift: shift, ritzTolerance: 1e-9, certificateTolerance: 1e-5
				)
			}
			guard eig.status == .ok, eig.count > 0 else { return nil }

			let lambdaRigidFloor = max(pow(2.0 * .pi * max(0.0, minElasticFreqHz), 2.0), 1e-6 * lambdaChar)
			var keptIndices: [Int] = []
			var rigidCount = 0
			for idx in 0..<eig.count {
				if eig.eigenvalues[idx] <= lambdaRigidFloor {
					rigidCount += 1
				} else if keptIndices.count < maxModes {
					keptIndices.append(idx)
				}
			}
			guard !keptIndices.isEmpty else { return nil }

			let mCount = keptIndices.count
			var freqs = [Float64](repeating: 0.0, count: mCount)
			var omegas = [Float64](repeating: 0.0, count: mCount)
			var sigmas = [Float64](repeating: 0.0, count: mCount)
			var fullPhi = [Float64](repeating: 0.0, count: totalDOFs * mCount)
			var maxRes = 0.0
			let eta = max(0.0, lossFactor), alphaR = max(0.0, rayleighAlpha), betaR = max(0.0, rayleighBeta)

			for (m, rawIdx) in keptIndices.enumerated() {
				let lam = max(0.0, eig.eigenvalues[rawIdx]), om = lam.squareRoot()
				omegas[m] = om; freqs[m] = om / (2.0 * .pi)
				sigmas[m] = 0.5 * alphaR + 0.5 * eta * om + 0.5 * betaR * lam
				maxRes = max(maxRes, eig.residuals[rawIdx])
				let slice = eig.eigenvector(rawIdx), colBase = m * totalDOFs
				for (fi, fullIdx) in freeToFull.enumerated() {
					fullPhi[colBase + fullIdx] = slice[slice.startIndex + fi]
				}
			}

			var areaInt = [Float64](repeating: 0.0, count: mCount)
			for e in 0..<ne {
				let x0 = Float64(e) * h, phiE = elemPhi[e]
				for q in 0..<4 {
					let s = gl4Nodes01[q], wq = gl4Weights01[q] * h, xq = x0 + s * h
					let bEff = width?(xq) ?? max(1e-6, area(xq).squareRoot())
					let sf = Self.shapeFunctions(s: s, h: h, phiShear: phiE)
					for m in 0..<mCount {
						let base = m * totalDOFs + 2 * e
						let wVal = sf.nw[0] * fullPhi[base] + sf.nw[1] * fullPhi[base + 1]
							+ sf.nw[2] * fullPhi[base + 2] + sf.nw[3] * fullPhi[base + 3]
						areaInt[m] += wq * bEff * wVal
					}
				}
			}

			self.length = length; self.elementCount = ne; self.dofCount = nFree
			self.modeCount = mCount; self.rigidBodyModeCount = rigidCount
			self.solveStatus = eig.status; self.maxCertificateResidual = maxRes
			self.eigenfrequenciesHz = freqs; self.omega = omegas; self.sigma = sigmas
			self.ports = ports; self.modeAreaIntegral = areaInt
			self.fullModes = fullPhi; self.elementShearPhi = elemPhi
			self.portToMode = Self.buildPortMatrix(
				ports: ports, length: length, elementCount: ne, modeCount: mCount,
				fullModes: fullPhi, elementShearPhi: elemPhi
			)
		}

		public init?(
			length: Float64, width: Float64, thickness: Float64,
			youngsModulus: Float64, density: Float64,
			shearModulus: Float64? = nil, shearCorrectionFactor: Float64 = 5.0 / 6.0,
			leftBC: BoundaryCondition = .clamped, rightBC: BoundaryCondition = .free,
			attachments: Array<PointAttachment> = [], ports: Array<Port> = [],
			lossFactor: Float64 = 0.001, elementCount: Int = 64,
			maxModes: Int = 32, maxModalFreqHz: Float64 = 20_000.0
		) {
			guard width.isFinite, width > 0.0, thickness.isFinite, thickness > 0.0 else { return nil }
			let A0 = width * thickness, I0 = width * (thickness * thickness * thickness) / 12.0
			self.init(
				length: length, youngsModulus: youngsModulus, density: density,
				area: { _ in A0 }, inertia: { _ in I0 }, width: { _ in width },
				shearModulus: shearModulus, shearCorrectionFactor: shearCorrectionFactor,
				leftBC: leftBC, rightBC: rightBC, attachments: attachments, ports: ports,
				lossFactor: lossFactor, elementCount: elementCount, maxModes: maxModes, maxModalFreqHz: maxModalFreqHz
			)
		}

		public func evaluateMode(_ modeIndex: Int, at position: Float64) -> (displacement: Float64, rotation: Float64) {
			guard modeIndex >= 0, modeIndex < modeCount else { return (0.0, 0.0) }
			let h = length / Float64(elementCount), xp = min(max(position, 0.0), length)
			let e = min(elementCount - 1, max(0, Int(floor(xp / h))))
			let s = min(max((xp - Float64(e) * h) / h, 0.0), 1.0)
			let sf = Self.shapeFunctions(s: s, h: h, phiShear: elementShearPhi[e])
			let base = modeIndex * (2 * (elementCount + 1)) + 2 * e
			let d0 = fullModes[base], d1 = fullModes[base + 1], d2 = fullModes[base + 2], d3 = fullModes[base + 3]
			return (
				sf.nw[0] * d0 + sf.nw[1] * d1 + sf.nw[2] * d2 + sf.nw[3] * d3,
				sf.nt[0] * d0 + sf.nt[1] * d1 + sf.nt[2] * d2 + sf.nt[3] * d3
			)
		}

		private static func buildPortMatrix(
			ports: Array<Port>, length: Float64, elementCount: Int, modeCount: Int,
			fullModes: Array<Float64>, elementShearPhi: Array<Float64>
		) -> Array<Float64> {
			guard !ports.isEmpty, modeCount > 0 else { return [] }
			let h = length / Float64(elementCount), totalDOFs = 2 * (elementCount + 1)
			var mat = [Float64](repeating: 0.0, count: ports.count * modeCount)
			for (p, port) in ports.enumerated() {
				let xp = min(max(port.position, 0.0), length)
				let e = min(elementCount - 1, max(0, Int(floor(xp / h))))
				let s = min(max((xp - Float64(e) * h) / h, 0.0), 1.0)
				let sf = shapeFunctions(s: s, h: h, phiShear: elementShearPhi[e])
				let weights = (port.kind == .transverse) ? sf.nw : sf.nt
				for m in 0..<modeCount {
					let base = m * totalDOFs + 2 * e
					mat[p * modeCount + m] = weights[0] * fullModes[base] + weights[1] * fullModes[base + 1]
						+ weights[2] * fullModes[base + 2] + weights[3] * fullModes[base + 3]
				}
			}
			return mat
		}

		public func makeModalPortBank(
			sampleRate: Float64 = 48_000.0,
			ports overridePorts: Array<Port>? = nil,
			includeAreaOutput: Bool = false
		) -> ModalPortBank? {
			guard sampleRate.isFinite, sampleRate > 0.0 else { return nil }
			let activePorts = overridePorts ?? ports
			guard !activePorts.isEmpty else { return nil }
			let activePortMatrix = overridePorts.map {
				Self.buildPortMatrix(ports: $0, length: length, elementCount: elementCount,
									 modeCount: modeCount, fullModes: fullModes, elementShearPhi: elementShearPhi)
			} ?? portToMode

			let dt = 1.0 / sampleRate
			var validModes: [(idx: Int, omDamped: Float64, sig: Float64)] = []
			for m in 0..<modeCount {
				let disc = omega[m] * omega[m] - sigma[m] * sigma[m]
				guard disc > 0.0 else { continue }
				let omd = disc.squareRoot()
				if omd > 0.0 && omd * dt < .pi * 0.995 { validModes.append((m, omd, sigma[m])) }
			}
			let vCount = validModes.count
			guard let bank = ModalPortBank(
				sampleRate: sampleRate, portCount: activePorts.count, modeCount: vCount,
				fosterPoleCount: 0, outputCount: includeAreaOutput ? 1 : 0
			) else { return nil }

			if vCount > 0 {
				var phiSub = [Float64](repeating: 0.0, count: activePorts.count * vCount)
				for p in 0..<activePorts.count {
					for (k, vm) in validModes.enumerated() {
						phiSub[p * vCount + k] = activePortMatrix[p * modeCount + vm.idx]
					}
				}
				guard bank.setModes(omega: validModes.map(\.omDamped), sigma: validModes.map(\.sig), portToMode: phiSub) else { return nil }
				if includeAreaOutput {
					guard bank.setOutputProjection(modeToOutput: validModes.map { modeAreaIntegral[$0.idx] }, fosterToOutput: nil) else { return nil }
				}
			}
			return bank
		}
	}
}

// MARK: - 2. 1D Variable-Area Webster Horn / Acoustic Pipe Bore FEM (`FEM.AcousticDuct1D`)

extension FEM {
	/// Instrument-agnostic 1D variable-area Webster horn / acoustic pipe bore modal solver (`[0, length]`)
	/// using P1 linear or P2 quadratic Lagrange finite elements (`∫ (S(x)/ρ_0) p' q' dx` and `∫ (S(x)/(ρ_0 c_0²)) p q dx`).
	public struct AcousticDuct1D: Sendable {
		public enum BoundaryCondition: Sendable, Equatable {
			case closed
			case open(endCorrectionLength: Float64 = 0.0, flanged: Bool = false)

			@inlinable public static var openIdeal: Self { .open(endCorrectionLength: 0.0, flanged: false) }
			@inlinable public static func openUnflanged(radius: Float64) -> Self {
				.open(endCorrectionLength: 0.6133 * max(0.0, radius), flanged: false)
			}
			@inlinable public static func openFlanged(radius: Float64) -> Self {
				.open(endCorrectionLength: (8.0 / (3.0 * .pi)) * max(0.0, radius), flanged: true)
			}
		}

		public enum ElementOrder: Int, Sendable, Equatable {
			case p1 = 1
			case p2 = 2
		}

		public enum Profile: Sendable {
			case cylindrical(area: Float64)
			case cylindricalRadius(Float64)
			case conical(throatRadius: Float64, mouthRadius: Float64)
			case exponential(throatArea: Float64, mouthArea: Float64)
			case bessel(throatRadius: Float64, mouthRadius: Float64, flareExponent: Float64)
			case custom(@Sendable (Float64) -> Float64)

			public func areaFunction(length: Float64) -> @Sendable (Float64) -> Float64 {
				let invL = 1.0 / max(length, 1e-12)
				switch self {
				case .cylindrical(let s0):
					let area = max(1e-12, s0); return { _ in area }
				case .cylindricalRadius(let r0):
					let area = .pi * max(1e-8, r0) * max(1e-8, r0); return { _ in area }
				case .conical(let r0, let r1):
					let a = max(1e-8, r0), b = max(1e-8, r1)
					return { x in let r = a + (b - a) * min(max(x * invL, 0.0), 1.0); return .pi * r * r }
				case .exponential(let s0, let s1):
					let a0 = max(1e-12, s0), ratio = max(1e-12, s1) / a0
					return { x in a0 * pow(ratio, min(max(x * invL, 0.0), 1.0)) }
				case .bessel(let r0, let r1, let eps):
					let a = max(1e-8, r0), b = max(1e-8, r1), gamma = max(0.05, eps)
					return { x in
						let t = min(max(x * invL, 0.0), 1.0), q = pow(a / b, 1.0 / gamma)
						let r = a / pow(max(1e-9, 1.0 - (1.0 - q) * t), gamma)
						return .pi * r * r
					}
				case .custom(let fn): return fn
				}
			}
		}

		public enum PortKind: Sendable, Equatable {
			case pressure
			case volumeAcceleration
		}

		public enum ModalRepresentation: Sendable, Equatable {
			case impedance
			case admittance
		}

		public struct Port: Sendable, Equatable {
			public var position: Float64
			public var kind: PortKind

			@inlinable
			public init(position: Float64, kind: PortKind = .pressure) {
				self.position = position; self.kind = kind
			}
		}

		public let length: Float64
		public let speedOfSound: Float64
		public let airDensity: Float64
		public let elementOrder: ElementOrder
		public let elementCount: Int
		public let dofCount: Int
		public let modeCount: Int
		public let solveStatus: FEM.EigenStatus
		public let maxCertificateResidual: Float64
		public let eigenfrequenciesHz: Array<Float64>
		public let omega: Array<Float64>
		public let sigma: Array<Float64>
		public let ports: Array<Port>
		public let portToMode: Array<Float64>
		public let openEndVolumeAccelWeights: Array<Float64>
		public let openEndCount: Int

		@usableFromInline internal let fullModes: Array<Float64>
		@usableFromInline internal let nodalAreas: Array<Float64>

		@inline(__always)
		private static func lagrangeBasis(order: ElementOrder, s: Float64, h: Float64) -> (n: SIMD3<Float64>, dnDx: SIMD3<Float64>, count: Int) {
			let invH = 1.0 / h
			switch order {
			case .p1: return (SIMD3(1.0 - s, s, 0.0), SIMD3(-invH, invH, 0.0), 2)
			case .p2:
				return (
					SIMD3((1.0 - s) * (1.0 - 2.0 * s), 4.0 * s * (1.0 - s), s * (2.0 * s - 1.0)),
					SIMD3((-3.0 + 4.0 * s) * invH, (4.0 - 8.0 * s) * invH, (4.0 * s - 1.0) * invH),
					3
				)
			}
		}

		public init?(
			length: Float64,
			area: (Float64) -> Float64,
			leftBC: BoundaryCondition = .closed,
			rightBC: BoundaryCondition = .openIdeal,
			ports: Array<Port> = [],
			speedOfSound c0: Float64 = 343.0,
			airDensity rho0: Float64 = 1.204,
			lossFactor: Float64 = 0.001,
			includeRadiationDamping: Bool = true,
			includeWallLosses: Bool = false,
			elementOrder: ElementOrder = .p2,
			elementCount: Int = 48,
			maxModes: Int = 32,
			maxModalFreqHz: Float64 = 20_000.0,
			minModalFreqHz: Float64 = 1.0
		) {
			guard length.isFinite, length > 0.0, c0.isFinite, c0 > 0.0, rho0.isFinite, rho0 > 0.0, maxModes >= 1 else { return nil }
			let ne = max(4, elementCount), stridePerElem = elementOrder.rawValue
			let numNodes = ne * stridePerElem + 1, h = length / Float64(ne)

			var nodeArea = [Float64](repeating: 0.0, count: numNodes)
			for i in 0..<numNodes {
				nodeArea[i] = max(1e-12, area(Float64(i) * (length / Float64(numNodes - 1))))
			}

			var fixedNode = [Bool](repeating: false, count: numNodes)
			var robinEnds: [(node: Int, stiffness: Float64, areaEnd: Float64, deltaL: Float64, flanged: Bool, normalSign: Float64)] = []
			var idealOpenEnds: [(node: Int, areaEnd: Float64, flanged: Bool, normalSign: Float64)] = []

			func registerBC(_ bc: BoundaryCondition, node: Int, normalSign: Float64) {
				let sEnd = nodeArea[node]
				switch bc {
				case .closed: break
				case .open(let dL, let flanged):
					if dL > 1e-9 && dL.isFinite {
						robinEnds.append((node, sEnd / (rho0 * dL), sEnd, dL, flanged, normalSign))
					} else {
						fixedNode[node] = true
						idealOpenEnds.append((node, sEnd, flanged, normalSign))
					}
				}
			}
			registerBC(leftBC, node: 0, normalSign: -1.0)
			registerBC(rightBC, node: numNodes - 1, normalSign: +1.0)

			var dofMap = [Int32](repeating: -1, count: numNodes)
			var freeToFull: [Int] = []
			for i in 0..<numNodes where !fixedNode[i] {
				dofMap[i] = Int32(freeToFull.count)
				freeToFull.append(i)
			}
			let nFree = freeToFull.count
			guard nFree >= 1 else { return nil }

			let invRho = 1.0 / rho0, invBulk = 1.0 / (rho0 * c0 * c0), localCount = stridePerElem + 1
			var rows: [Int32] = [], cols: [Int32] = [], kVals: [Float64] = [], mVals: [Float64] = []
			rows.reserveCapacity(ne * localCount * localCount + 4)
			cols.reserveCapacity(ne * localCount * localCount + 4)
			kVals.reserveCapacity(ne * localCount * localCount + 4)
			mVals.reserveCapacity(ne * localCount * localCount + 4)

			for e in 0..<ne {
				let x0 = Float64(e) * h
				var ke = [Float64](repeating: 0.0, count: 9), me = [Float64](repeating: 0.0, count: 9)
				for q in 0..<4 {
					let s = gl4Nodes01[q], wq = gl4Weights01[q] * h, sq = max(1e-12, area(x0 + s * h))
					let basis = Self.lagrangeBasis(order: elementOrder, s: s, h: h)
					let kScale = wq * sq * invRho, mScale = wq * sq * invBulk
					for a in 0..<basis.count {
						for b in 0..<basis.count {
							ke[a * 3 + b] += kScale * basis.dnDx[a] * basis.dnDx[b]
							me[a * 3 + b] += mScale * basis.n[a] * basis.n[b]
						}
					}
				}
				let baseNode = e * stridePerElem
				for a in 0..<localCount {
					let fr = dofMap[baseNode + a]
					guard fr >= 0 else { continue }
					for b in 0..<localCount {
						let fc = dofMap[baseNode + b]
						guard fc >= 0 else { continue }
						rows.append(fr); cols.append(fc); kVals.append(ke[a * 3 + b]); mVals.append(me[a * 3 + b])
					}
				}
			}

			for rb in robinEnds where dofMap[rb.node] >= 0 {
				let fd = dofMap[rb.node]
				rows.append(fd); cols.append(fd); kVals.append(rb.stiffness); mVals.append(0.0)
			}

			let csc = femAssembleLowerSymmetricCSC(dimension: nFree, rows: rows, cols: cols, stiffness: kVals, mass: mVals)
			let lamChar = pow(2.0 * .pi * (c0 / (4.0 * length)), 2.0)
			let isClosedClosed = !fixedNode[0] && !fixedNode[numNodes - 1] && robinEnds.isEmpty
			let shift = isClosedClosed ? max(1.0, 0.05 * lamChar) : 0.0
			let wantRaw = min(nFree, maxModes + (isClosedClosed ? 2 : 0))
			let lambdaUpper = maxModalFreqHz.isFinite ? pow(2.0 * .pi * maxModalFreqHz, 2.0) : .infinity

			let eig = femWithSparseEigsLock {
				FEM.lowestEigenpairs(
					dimension: nFree, columnStarts: csc.columnStarts, rowIndices: csc.rowIndices,
					stiffness: csc.stiffness, mass: csc.mass, maxCount: wantRaw, lambdaMax: lambdaUpper, shift: shift
				)
			}
			guard eig.status == .ok, eig.count > 0 else { return nil }

			let lambdaFloor = pow(2.0 * .pi * max(0.0, minModalFreqHz), 2.0)
			var keptIndices: [Int] = []
			for idx in 0..<eig.count where eig.eigenvalues[idx] > lambdaFloor && keptIndices.count < maxModes {
				keptIndices.append(idx)
			}
			guard !keptIndices.isEmpty else { return nil }

			let mCount = keptIndices.count
			var freqs = [Float64](repeating: 0.0, count: mCount)
			var omegas = [Float64](repeating: 0.0, count: mCount)
			var sigmas = [Float64](repeating: 0.0, count: mCount)
			var fullPhi = [Float64](repeating: 0.0, count: numNodes * mCount)
			var maxRes = 0.0
			let meanRadius = max(1e-4, nodeArea.reduce(0.0) { $0 + ($1 / .pi).squareRoot() } / Float64(numNodes))

			for (m, rawIdx) in keptIndices.enumerated() {
				let lam = max(0.0, eig.eigenvalues[rawIdx]), om = lam.squareRoot()
				omegas[m] = om; freqs[m] = om / (2.0 * .pi)
				maxRes = max(maxRes, eig.residuals[rawIdx])
				let slice = eig.eigenvector(rawIdx), colBase = m * numNodes
				for (fi, fullIdx) in freeToFull.enumerated() {
					fullPhi[colBase + fullIdx] = slice[slice.startIndex + fi]
				}
			}

			var openEnds: [(isRight: Bool, areaEnd: Float64, deltaL: Float64, flanged: Bool, normalSign: Float64)] = []
			for ie in idealOpenEnds { openEnds.append((ie.node > 0, ie.areaEnd, 0.0, ie.flanged, ie.normalSign)) }
			for re in robinEnds { openEnds.append((re.node > 0, re.areaEnd, re.deltaL, re.flanged, re.normalSign)) }
			openEnds.sort { ($0.isRight ? 1 : 0) < ($1.isRight ? 1 : 0) }

			var openWeights = [Float64](repeating: 0.0, count: openEnds.count * mCount)
			let eta = max(0.0, lossFactor)
			for m in 0..<mCount {
				let om = omegas[m]
				var sig = 0.5 * eta * om
				if includeWallLosses { sig += (3.0e-5 * freqs[m].squareRoot() / meanRadius) * c0 }
				for (oeIdx, oe) in openEnds.enumerated() {
					let eval = Self.evaluateBasisAt(
						position: oe.isRight ? length : 0.0, length: length,
						elementOrder: elementOrder, elementCount: ne, modeIndex: m, fullModes: fullPhi
					)
					let chi = (oe.deltaL > 1e-9)
						? ((oe.areaEnd / (rho0 * oe.deltaL)) * eval.value)
						: (-(oe.areaEnd * invRho) * (oe.normalSign * eval.gradient))
					openWeights[oeIdx * mCount + m] = chi
					if includeRadiationDamping && om > 0.0 {
						let ka = (om / c0) * (oe.areaEnd / .pi).squareRoot()
						let ka2 = (oe.flanged ? 0.5 : 0.25) * ka * ka
						let rRad = (rho0 * c0 / oe.areaEnd) * (ka2 / (1.0 + ka2))
						sig += 0.5 * rRad * (chi * chi) / (om * om)
					}
				}
				sigmas[m] = sig
			}

			self.length = length; self.speedOfSound = c0; self.airDensity = rho0
			self.elementOrder = elementOrder; self.elementCount = ne; self.dofCount = nFree
			self.modeCount = mCount; self.solveStatus = eig.status; self.maxCertificateResidual = maxRes
			self.eigenfrequenciesHz = freqs; self.omega = omegas; self.sigma = sigmas; self.ports = ports
			self.openEndVolumeAccelWeights = openWeights; self.openEndCount = openEnds.count
			self.fullModes = fullPhi; self.nodalAreas = nodeArea
			self.portToMode = Self.buildPortMatrix(
				ports: ports, length: length, rho0: rho0, nodalAreas: nodeArea,
				elementOrder: elementOrder, elementCount: ne, modeCount: mCount, fullModes: fullPhi, areaFn: area
			)
		}

		public init?(
			length: Float64, profile: Profile,
			leftBC: BoundaryCondition = .closed, rightBC: BoundaryCondition = .openIdeal,
			ports: Array<Port> = [], speedOfSound: Float64 = 343.0, airDensity: Float64 = 1.204,
			lossFactor: Float64 = 0.001, includeRadiationDamping: Bool = true, includeWallLosses: Bool = false,
			elementOrder: ElementOrder = .p2, elementCount: Int = 48,
			maxModes: Int = 32, maxModalFreqHz: Float64 = 20_000.0, minModalFreqHz: Float64 = 1.0
		) {
			self.init(
				length: length, area: profile.areaFunction(length: length), leftBC: leftBC, rightBC: rightBC,
				ports: ports, speedOfSound: speedOfSound, airDensity: airDensity, lossFactor: lossFactor,
				includeRadiationDamping: includeRadiationDamping, includeWallLosses: includeWallLosses,
				elementOrder: elementOrder, elementCount: elementCount, maxModes: maxModes,
				maxModalFreqHz: maxModalFreqHz, minModalFreqHz: minModalFreqHz
			)
		}

		private static func evaluateBasisAt(
			position: Float64, length: Float64, elementOrder: ElementOrder,
			elementCount: Int, modeIndex: Int, fullModes: Array<Float64>
		) -> (value: Float64, gradient: Float64) {
			let h = length / Float64(elementCount), xp = min(max(position, 0.0), length)
			let e = min(elementCount - 1, max(0, Int(floor(xp / h))))
			let s = min(max((xp - Float64(e) * h) / h, 0.0), 1.0)
			let stridePerElem = elementOrder.rawValue, numNodes = elementCount * stridePerElem + 1
			let basis = lagrangeBasis(order: elementOrder, s: s, h: h)
			let colBase = modeIndex * numNodes + e * stridePerElem
			var val = 0.0, grad = 0.0
			for a in 0..<basis.count {
				let c = fullModes[colBase + a]
				val += basis.n[a] * c; grad += basis.dnDx[a] * c
			}
			return (val, grad)
		}

		public func evaluateMode(_ modeIndex: Int, at position: Float64) -> (pressureBasis: Float64, gradientBasis: Float64) {
			guard modeIndex >= 0, modeIndex < modeCount else { return (0.0, 0.0) }
			let r = Self.evaluateBasisAt(position: position, length: length, elementOrder: elementOrder,
										 elementCount: elementCount, modeIndex: modeIndex, fullModes: fullModes)
			return (r.value, r.gradient)
		}

		private static func buildPortMatrix(
			ports: Array<Port>, length: Float64, rho0: Float64, nodalAreas: Array<Float64>,
			elementOrder: ElementOrder, elementCount: Int, modeCount: Int, fullModes: Array<Float64>,
			areaFn: (Float64) -> Float64 = { _ in -1.0 }
		) -> Array<Float64> {
			guard !ports.isEmpty, modeCount > 0 else { return [] }
			let invRho = 1.0 / rho0, numNodes = elementCount * elementOrder.rawValue + 1
			var mat = [Float64](repeating: 0.0, count: ports.count * modeCount)
			for (p, port) in ports.enumerated() {
				let xp = min(max(port.position, 0.0), length), fnVal = areaFn(xp)
				let sAtP: Float64
				if fnVal > 0.0 {
					sAtP = max(1e-12, fnVal)
				} else if nodalAreas.count == numNodes {
					let u = (xp / length) * Float64(numNodes - 1)
					let i0 = min(numNodes - 1, max(0, Int(floor(u)))), i1 = min(numNodes - 1, i0 + 1)
					let frac = u - Float64(i0)
					sAtP = (1.0 - frac) * nodalAreas[i0] + frac * nodalAreas[i1]
				} else {
					sAtP = 1e-4
				}
				for m in 0..<modeCount {
					let ev = evaluateBasisAt(position: xp, length: length, elementOrder: elementOrder,
											 elementCount: elementCount, modeIndex: m, fullModes: fullModes)
					mat[p * modeCount + m] = (port.kind == .pressure) ? ev.value : (-(sAtP * invRho) * ev.gradient)
				}
			}
			return mat
		}

		public func makeModalPortBank(
			sampleRate: Float64 = 48_000.0,
			ports overridePorts: Array<Port>? = nil,
			representation: ModalRepresentation = .impedance,
			includeOpenEndOutputs: Bool = false
		) -> ModalPortBank? {
			guard sampleRate.isFinite, sampleRate > 0.0 else { return nil }
			let activePorts = overridePorts ?? ports
			guard !activePorts.isEmpty else { return nil }
			let basePortMatrix = overridePorts.map {
				Self.buildPortMatrix(ports: $0, length: length, rho0: airDensity, nodalAreas: nodalAreas,
									 elementOrder: elementOrder, elementCount: elementCount, modeCount: modeCount, fullModes: fullModes)
			} ?? portToMode

			let dt = 1.0 / sampleRate
			var validModes: [(idx: Int, om0: Float64, omDamped: Float64, sig: Float64)] = []
			for m in 0..<modeCount {
				let om0 = omega[m], sg = sigma[m], disc = om0 * om0 - sg * sg
				guard disc > 0.0 else { continue }
				let omd = disc.squareRoot()
				if omd > 0.0 && omd * dt < .pi * 0.995 { validModes.append((m, om0, omd, sg)) }
			}
			let vCount = validModes.count
			let outCount = (includeOpenEndOutputs && representation == .admittance) ? openEndCount : 0
			guard let bank = ModalPortBank(
				sampleRate: sampleRate, portCount: activePorts.count, modeCount: vCount,
				fosterPoleCount: 0, outputCount: outCount
			) else { return nil }

			if vCount > 0 {
				var phiSub = [Float64](repeating: 0.0, count: activePorts.count * vCount)
				switch representation {
				case .impedance:
					for p in 0..<activePorts.count {
						for (k, vm) in validModes.enumerated() {
							phiSub[p * vCount + k] = basePortMatrix[p * modeCount + vm.idx]
						}
					}
				case .admittance:
					let vAccPorts = activePorts.map { Port(position: $0.position, kind: .volumeAcceleration) }
					let chiMat = Self.buildPortMatrix(
						ports: vAccPorts, length: length, rho0: airDensity, nodalAreas: nodalAreas,
						elementOrder: elementOrder, elementCount: elementCount, modeCount: modeCount, fullModes: fullModes
					)
					for p in 0..<activePorts.count {
						for (k, vm) in validModes.enumerated() {
							phiSub[p * vCount + k] = chiMat[p * modeCount + vm.idx] / vm.om0
						}
					}
				}
				guard bank.setModes(omega: validModes.map(\.omDamped), sigma: validModes.map(\.sig), portToMode: phiSub) else { return nil }
				if outCount > 0 {
					var outProj = [Float64](repeating: 0.0, count: outCount * vCount)
					for oe in 0..<outCount {
						for (k, vm) in validModes.enumerated() {
							outProj[oe * vCount + k] = openEndVolumeAccelWeights[oe * modeCount + vm.idx] / vm.om0
						}
					}
					guard bank.setOutputProjection(modeToOutput: outProj, fosterToOutput: nil) else { return nil }
				}
			}
			return bank
		}
	}
}

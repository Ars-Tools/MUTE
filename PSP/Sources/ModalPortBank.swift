//
//  ModalPortBank.swift
//  MUTE
//
//  Instrument-Agnostic RT-Safe Multi-Port Modal + Passive Foster State-Space Bank
//  & Implicit Schur-Complement Junction Solvers.
//
import Darwin
import KSP

private typealias Tuple4<T> = (T, T, T, T)
private typealias Tuple16<T> = Tuple4<Tuple4<T>>
private typealias Tuple256<T> = Tuple16<Tuple16<T>>

@inline(__always) private func makeTuple4<T>(_ v: T) -> Tuple4<T> { (v, v, v, v) }
@inline(__always) private func makeTuple16<T>(_ v: T) -> Tuple16<T> { makeTuple4(makeTuple4(v)) }
@inline(__always) private func makeTuple256<T>(_ v: T) -> Tuple256<T> { makeTuple16(makeTuple16(v)) }

@inline(__always)
private func withStackBuffer<S, E, R>(_ s: inout S, as _: E.Type, _ body: (UnsafeMutablePointer<E>) -> R) -> R {
	withUnsafeMutablePointer(to: &s) { body(UnsafeMutableRawPointer($0).assumingMemoryBound(to: E.self)) }
}

@inline(__always)
private func allocateAligned<T>(count: Int, as _: T.Type = T.self) -> UnsafeMutablePointer<T>? {
	let alignedBytes = (max(1, count) * MemoryLayout<T>.stride + 31) & ~31
	var raw: UnsafeMutableRawPointer? = nil
	guard Darwin.posix_memalign(&raw, 32, alignedBytes) == 0, let valid = raw else { return nil }
	Darwin.memset(valid, 0, alignedBytes)
	return valid.assumingMemoryBound(to: T.self)
}

@inline(__always)
private func solveSmallLinearSystem(
	count K: Int,
	matrix A: UnsafeMutablePointer<Float64>,
	rhs b: UnsafePointer<Float64>,
	into xOut: UnsafeMutablePointer<Float64>
) -> Bool {
	if K == 1 {
		let d = A[0]
		if abs(d) <= 1.0e-30 {
			guard abs(b[0]) <= 1.0e-30 else { return false }
			xOut[0] = 0.0
			return true
		}
		xOut[0] = b[0] / d
		return true
	}
	var rhsStorage = makeTuple16(0.0 as Float64)
	return withStackBuffer(&rhsStorage, as: Float64.self) { rhs in
		for i in 0..<K { rhs[i] = b[i] }
		for col in 0..<K {
			var piv = col, maxAbs = abs(A[col * K + col])
			for r in (col + 1)..<K {
				let v = abs(A[r * K + col])
				if v > maxAbs { maxAbs = v; piv = r }
			}
			if maxAbs <= 1.0e-24 { return false }
			if piv != col {
				for c in col..<K {
					let t = A[col * K + c]; A[col * K + c] = A[piv * K + c]; A[piv * K + c] = t
				}
				let tr = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = tr
			}
			let invPiv = 1.0 / A[col * K + col]
			for r in (col + 1)..<K {
				let f = A[r * K + col] * invPiv
				if f != 0.0 {
					for c in (col + 1)..<K { A[r * K + c] -= f * A[col * K + c] }
					rhs[r] -= f * rhs[col]
				}
			}
		}
		for r in stride(from: K - 1, through: 0, by: -1) {
			var s = rhs[r]
			for c in (r + 1)..<K { s = Darwin.fma(-A[r * K + c], xOut[c], s) }
			xOut[r] = s / A[r * K + r]
		}
		return true
	}
}

// MARK: - ModalPortBank

/// Instrument-agnostic, 100% real-time-safe multi-port damped modal + passive Foster state-space resonator bank.
///
/// Wraps `KSPModalBank` with exact discrete power-conjugate port collocation `v_port = v_free + G * f_port`.
/// All stored properties are immutable `let` values backed by aligned C memory (zero RT heap allocations,
/// zero locks, and zero Swift `Array` dynamic exclusivity checks on the audio thread).
public final class ModalPortBank: @unchecked Sendable {
	public static let maxJunctionPorts: Int = Int(KSP_MAX_JUNCTION_PORTS)

	public let sampleRate: Float64
	public let dt: Float64
	public let portCount: Int
	public let modeCount: Int
	public let fosterPoleCount: Int
	public let outputCount: Int

	@usableFromInline internal let handle: OpaquePointer
	@usableFromInline internal let rtPortScratch: UnsafeMutablePointer<Float64>

	@inlinable public var energyJoules: Float64 { ksp_modal_bank_energy_J(handle) }
	@inlinable public var mobilityMatrixPointer: UnsafePointer<Float64> { ksp_modal_bank_mobility_matrix(handle) }

	public var mobilityMatrix: [Float64] {
		Array(UnsafeBufferPointer(start: ksp_modal_bank_mobility_matrix(handle), count: portCount * portCount))
	}

	public init?(sampleRate: Float64, portCount: Int, modeCount: Int, fosterPoleCount: Int = 0, outputCount: Int = 0) {
		guard sampleRate.isFinite, sampleRate > 0.0, portCount >= 1, portCount <= Int(Int32.max),
			  modeCount >= 0, modeCount <= Int(Int32.max), fosterPoleCount >= 0, fosterPoleCount <= Int(Int32.max),
			  outputCount >= 0, outputCount <= Int(Int32.max),
			  let bank = ksp_modal_bank_create(
				sampleRate, Int32(portCount), Int32(modeCount), Int32(fosterPoleCount), Int32(outputCount)
			  ) else { return nil }
		guard let scratch = allocateAligned(count: 2 * portCount, as: Float64.self) else {
			ksp_modal_bank_destroy(bank); return nil
		}
		self.sampleRate = sampleRate; self.dt = ksp_modal_bank_dt(bank)
		self.portCount = portCount; self.modeCount = modeCount
		self.fosterPoleCount = fosterPoleCount; self.outputCount = outputCount
		self.handle = bank; self.rtPortScratch = scratch
	}

	deinit { ksp_modal_bank_destroy(handle); Darwin.free(rtPortScratch) }

	@inlinable
	public func admittanceReal(port: Int, omega: Float64) -> Float64 {
		guard port >= 0, port < portCount else { return 0.0 }
		return ksp_modal_bank_admittance_real(handle, Int32(port), omega)
	}

	@discardableResult
	public func setModes(omega: UnsafeBufferPointer<Float64>, sigma: UnsafeBufferPointer<Float64>, portToMode: UnsafeBufferPointer<Float64>) -> Bool {
		guard omega.count >= modeCount, sigma.count >= modeCount, portToMode.count >= portCount * modeCount else { return false }
		if modeCount == 0 { return true }
		guard let om = omega.baseAddress, let sg = sigma.baseAddress, let phi = portToMode.baseAddress else { return false }
		return ksp_modal_bank_set_modes(handle, om, sg, phi)
	}

	@discardableResult
	public func setModes(omega: [Float64], sigma: [Float64], portToMode: [Float64]) -> Bool {
		omega.withUnsafeBufferPointer { om in
			sigma.withUnsafeBufferPointer { sg in portToMode.withUnsafeBufferPointer { setModes(omega: om, sigma: sg, portToMode: $0) } }
		}
	}

	@discardableResult
	public func setFosterPoles(omega: UnsafeBufferPointer<Float64>, sigma: UnsafeBufferPointer<Float64>, portToPole: UnsafeBufferPointer<Float64>) -> Bool {
		guard omega.count >= fosterPoleCount, sigma.count >= fosterPoleCount, portToPole.count >= portCount * fosterPoleCount else { return false }
		if fosterPoleCount == 0 { return true }
		guard let om = omega.baseAddress, let sg = sigma.baseAddress, let psi = portToPole.baseAddress else { return false }
		return ksp_modal_bank_set_foster_poles(handle, om, sg, psi)
	}

	@discardableResult
	public func setFosterPoles(omega: [Float64], sigma: [Float64], portToPole: [Float64]) -> Bool {
		omega.withUnsafeBufferPointer { om in
			sigma.withUnsafeBufferPointer { sg in portToPole.withUnsafeBufferPointer { setFosterPoles(omega: om, sigma: sg, portToPole: $0) } }
		}
	}

	@discardableResult
	public func setResidualCompliance(_ compliance: [Float64]?) -> Bool {
		guard let compliance else { return ksp_modal_bank_set_residual_compliance(handle, nil) }
		guard compliance.count >= portCount else { return false }
		return compliance.withUnsafeBufferPointer { ksp_modal_bank_set_residual_compliance(handle, $0.baseAddress) }
	}

	@discardableResult
	public func setOutputProjection(modeToOutput: [Float64]?, fosterToOutput: [Float64]?) -> Bool {
		if outputCount == 0 { return true }
		if let mArr = modeToOutput, mArr.count < outputCount * modeCount { return false }
		if let fArr = fosterToOutput, fArr.count < outputCount * fosterPoleCount { return false }
		return (modeToOutput ?? []).withUnsafeBufferPointer { mBuf in
			(fosterToOutput ?? []).withUnsafeBufferPointer { fBuf in
				let mPtr = (modeToOutput != nil && modeCount > 0) ? mBuf.baseAddress : nil
				let fPtr = (fosterToOutput != nil && fosterPoleCount > 0) ? fBuf.baseAddress : nil
				return ksp_modal_bank_set_output_projection(handle, mPtr, fPtr)
			}
		}
	}

	// MARK: RT-Safe Stepping & Schur-Complement Port Interface

	@inlinable public func reset() { ksp_modal_bank_reset(handle) }

	@inlinable
	public func extractSubMobility(ports: UnsafePointer<Int32>, count: Int, into outG: UnsafeMutablePointer<Float64>) {
		guard count > 0 else { return }
		ksp_modal_bank_extract_sub_mobility(handle, ports, Int32(count), outG)
	}

	@inlinable
	public func predictPortVelocities(into outFreeVelocities: UnsafeMutablePointer<Float64>) {
		ksp_modal_bank_predict_port_velocities(handle, outFreeVelocities)
	}

	@inlinable
	public func predictPortVelocities(
		withExternalForces externalForces: UnsafePointer<Float64>,
		into outLoadedFreeVelocities: UnsafeMutablePointer<Float64>
	) {
		ksp_modal_bank_predict_port_velocities(handle, outLoadedFreeVelocities)
		let G = ksp_modal_bank_mobility_matrix(handle), P = portCount
		for p in 0..<P {
			var acc = outLoadedFreeVelocities[p]
			let gRow = G.advanced(by: p * P)
			for q in 0..<P { acc = Darwin.fma(gRow[q], externalForces[q], acc) }
			outLoadedFreeVelocities[p] = acc
		}
	}

	@inlinable
	public func commitPortForces(_ forces: UnsafePointer<Float64>, portVelocities: UnsafeMutablePointer<Float64>? = nil, auxiliaryOutputs: UnsafeMutablePointer<Float64>? = nil) {
		ksp_modal_bank_commit_port_forces_ex(handle, forces, portVelocities, auxiliaryOutputs)
	}

	@inlinable
	public func stepBlock(portForces: UnsafePointer<Float64>, portVelocities: UnsafeMutablePointer<Float64>? = nil, auxiliaryOutputs: UnsafeMutablePointer<Float64>? = nil, frames: Int) {
		guard frames > 0 else { return }
		ksp_modal_bank_step_block(handle, portForces, portVelocities, auxiliaryOutputs, Int32(frames))
	}

	@inlinable
	public func stepSampleWithExternalForces(_ externalForces: UnsafePointer<Float64>, portVelocities: UnsafeMutablePointer<Float64>? = nil, auxiliaryOutputs: UnsafeMutablePointer<Float64>? = nil) {
		ksp_modal_bank_commit_port_forces_ex(handle, externalForces, portVelocities, auxiliaryOutputs)
	}

	@inline(__always)
	internal func prepareRTScratch(
		externalForces: UnsafePointer<Float64>?
	) -> (vFree: UnsafeMutablePointer<Float64>, forces: UnsafeMutablePointer<Float64>) {
		let P = portCount, vFree = rtPortScratch, fFull = rtPortScratch.advanced(by: P)
		if let ext = externalForces {
			predictPortVelocities(withExternalForces: ext, into: vFree)
			Darwin.memcpy(fFull, ext, P * MemoryLayout<Float64>.stride)
		} else {
			predictPortVelocities(into: vFree)
			Darwin.memset(fFull, 0, P * MemoryLayout<Float64>.stride)
		}
		return (vFree, fFull)
	}
}

// MARK: - ModalJunction

/// Reusable 100% RT-safe implicit Schur-complement nonlinear & multi-bank linear junction solvers.
public enum ModalJunction {
	public static let maxPorts: Int = Int(KSP_MAX_JUNCTION_PORTS)

	public struct UnilateralContactParams: Sendable, Equatable {
		public var stiffness: Float64
		public var exponent: Float64
		public var damping: Float64

		@inlinable
		public init(stiffness: Float64, exponent: Float64 = 1.5, damping: Float64 = 0.0) {
			self.stiffness = stiffness; self.exponent = exponent; self.damping = damping
		}
		@inlinable
		public init(cParams: KSPUnilateralContactParams) {
			self.stiffness = cParams.stiffness; self.exponent = cParams.exponent; self.damping = cParams.damping
		}
		@inlinable
		public var cValue: KSPUnilateralContactParams {
			KSPUnilateralContactParams(stiffness: stiffness, exponent: exponent, damping: damping)
		}
	}

	public struct BristleFrictionParams: Sendable, Equatable {
		public var sigma0: Float64
		public var sigma1: Float64
		public var sigma2: Float64
		public var muStatic: Float64
		public var muDynamic: Float64
		public var stribeckVelocity: Float64
		public var regularizationVelocity: Float64

		@inlinable
		public init(
			sigma0: Float64, sigma1: Float64, sigma2: Float64 = 0.0,
			muStatic: Float64, muDynamic: Float64,
			stribeckVelocity: Float64, regularizationVelocity: Float64 = 1.0e-6
		) {
			self.sigma0 = sigma0; self.sigma1 = sigma1; self.sigma2 = sigma2
			self.muStatic = muStatic; self.muDynamic = muDynamic
			self.stribeckVelocity = stribeckVelocity; self.regularizationVelocity = regularizationVelocity
		}
		@inlinable
		public init(cParams: KSPBristleFrictionParams) {
			self.sigma0 = cParams.sigma_0; self.sigma1 = cParams.sigma_1; self.sigma2 = cParams.sigma_2
			self.muStatic = cParams.mu_s; self.muDynamic = cParams.mu_d
			self.stribeckVelocity = cParams.stribeck_vel; self.regularizationVelocity = cParams.reg_vel
		}
		@inlinable
		public var cValue: KSPBristleFrictionParams {
			KSPBristleFrictionParams(
				sigma_0: sigma0, sigma_1: sigma1, sigma_2: sigma2,
				mu_s: muStatic, mu_d: muDynamic,
				stribeck_vel: stribeckVelocity, reg_vel: regularizationVelocity
			)
		}
	}

	public struct LinearCouplingParams: Sendable, Equatable {
		public var compliance: Float64
		public var damping: Float64
		public static let rigid = LinearCouplingParams(compliance: 0.0, damping: 0.0)

		@inlinable
		public init(compliance: Float64 = 0.0, damping: Float64 = 0.0) {
			self.compliance = compliance; self.damping = damping
		}
		@inlinable
		public static func springDamper(stiffness: Float64, damping: Float64 = 0.0) -> LinearCouplingParams {
			LinearCouplingParams(compliance: (stiffness > 0.0) ? (1.0 / stiffness) : .infinity, damping: damping)
		}
	}

	// MARK: Static RT-Safe Solvers

	@discardableResult
	public static func solveUnilateralContact(
		count: Int, dt: Float64, mobilityG: UnsafePointer<Float64>,
		freeVelocities: UnsafePointer<Float64>, obstacleVelocities: UnsafePointer<Float64>? = nil,
		params: UnsafePointer<UnilateralContactParams>, penetrations: UnsafeMutablePointer<Float64>,
		outForces: UnsafeMutablePointer<Float64>, outVelocities: UnsafeMutablePointer<Float64>
	) -> Bool {
		guard count >= 1, count <= maxPorts, dt > 0.0 else { return false }
		var cStorage = makeTuple16(KSPUnilateralContactParams(stiffness: 0, exponent: 1, damping: 0))
		return withStackBuffer(&cStorage, as: KSPUnilateralContactParams.self) { cPtr in
			for i in 0..<count { cPtr[i] = params[i].cValue }
			return ksp_junction_solve_unilateral_contact(
				Int32(count), dt, mobilityG, freeVelocities, obstacleVelocities, cPtr, penetrations, outForces, outVelocities
			)
		}
	}

	@discardableResult @inlinable
	public static func solveUnilateralContact(
		dt: Float64, mobilityG: Float64, freeVelocity: Float64, obstacleVelocity: Float64 = 0.0,
		params: UnilateralContactParams, penetration: inout Float64,
		outForce: inout Float64, outVelocity: inout Float64
	) -> Bool {
		var g = mobilityG, vf = freeVelocity, vo = obstacleVelocity, cp = params.cValue
		return ksp_junction_solve_unilateral_contact(1, dt, &g, &vf, &vo, &cp, &penetration, &outForce, &outVelocity)
	}

	public static func unilateralPotentialEnergy(
		count: Int, params: UnsafePointer<UnilateralContactParams>, penetrations: UnsafePointer<Float64>
	) -> Float64 {
		guard count >= 1 else { return 0.0 }
		var total = 0.0, offset = 0
		while offset < count {
			let chunk = min(maxPorts, count - offset)
			var cStorage = makeTuple16(KSPUnilateralContactParams(stiffness: 0, exponent: 1, damping: 0))
			total += withStackBuffer(&cStorage, as: KSPUnilateralContactParams.self) { cPtr in
				for i in 0..<chunk { cPtr[i] = params[offset + i].cValue }
				return ksp_junction_unilateral_potential_energy(Int32(chunk), cPtr, penetrations.advanced(by: offset))
			}
			offset += chunk
		}
		return total
	}

	@inlinable
	public static func unilateralPotentialEnergy(params: UnilateralContactParams, penetration: Float64) -> Float64 {
		var cp = params.cValue, pen = penetration
		return ksp_junction_unilateral_potential_energy(1, &cp, &pen)
	}

	@discardableResult
	public static func solveBristleFriction(
		count: Int, dt: Float64, mobilityG: UnsafePointer<Float64>,
		freeVelocities: UnsafePointer<Float64>, driveVelocities: UnsafePointer<Float64>,
		normalForces: UnsafePointer<Float64>, params: UnsafePointer<BristleFrictionParams>,
		bristleStates: UnsafeMutablePointer<Float64>,
		outForces: UnsafeMutablePointer<Float64>, outVelocities: UnsafeMutablePointer<Float64>
	) -> Bool {
		guard count >= 1, count <= maxPorts, dt > 0.0 else { return false }
		var cStorage = makeTuple16(
			KSPBristleFrictionParams(sigma_0: 0, sigma_1: 0, sigma_2: 0, mu_s: 0, mu_d: 0, stribeck_vel: 0.1, reg_vel: 1e-6)
		)
		return withStackBuffer(&cStorage, as: KSPBristleFrictionParams.self) { cPtr in
			for i in 0..<count { cPtr[i] = params[i].cValue }
			return ksp_junction_solve_bristle_friction(
				Int32(count), dt, mobilityG, freeVelocities, driveVelocities, normalForces, cPtr, bristleStates, outForces, outVelocities
			)
		}
	}

	@discardableResult @inlinable
	public static func solveBristleFriction(
		dt: Float64, mobilityG: Float64, freeVelocity: Float64, driveVelocity: Float64, normalForce: Float64,
		params: BristleFrictionParams, bristleState: inout Float64,
		outForce: inout Float64, outVelocity: inout Float64
	) -> Bool {
		var g = mobilityG, vf = freeVelocity, vd = driveVelocity, fn = normalForce, cp = params.cValue
		return ksp_junction_solve_bristle_friction(1, dt, &g, &vf, &vd, &fn, &cp, &bristleState, &outForce, &outVelocity)
	}

	/// Solve `(G_A + G_B + diag(c_compliance)) * f = v_free_B - v_free_A` (`outForcesOnA = +f`, `outForcesOnB = -f`).
	@discardableResult
	public static func coupleLinearPorts(
		count: Int,
		mobilityA: UnsafePointer<Float64>, mobilityB: UnsafePointer<Float64>,
		freeVelocitiesA: UnsafePointer<Float64>, freeVelocitiesB: UnsafePointer<Float64>,
		complianceMobility: UnsafePointer<Float64>? = nil,
		outForcesOnA: UnsafeMutablePointer<Float64>, outForcesOnB: UnsafeMutablePointer<Float64>? = nil
	) -> Bool {
		guard count >= 1, count <= maxPorts else { return false }
		if count == 1 {
			let c0 = max(0.0, complianceMobility?[0] ?? 0.0)
			if !c0.isFinite { outForcesOnA[0] = 0.0; outForcesOnB?[0] = 0.0; return true }
			let denom = mobilityA[0] + mobilityB[0] + c0, rhs = freeVelocitiesB[0] - freeVelocitiesA[0]
			if abs(denom) <= 1.0e-30 {
				guard abs(rhs) <= 1.0e-30 else { return false }
				outForcesOnA[0] = 0.0; outForcesOnB?[0] = 0.0; return true
			}
			let f0 = rhs / denom
			outForcesOnA[0] = f0; outForcesOnB?[0] = -f0
			return true
		}
		var matStorage = makeTuple256(0.0 as Float64), rhsStorage = makeTuple16(0.0 as Float64)
		let ok = withStackBuffer(&matStorage, as: Float64.self) { A in
			withStackBuffer(&rhsStorage, as: Float64.self) { rhs in
				for i in 0..<count {
					let ci = max(0.0, complianceMobility?[i] ?? 0.0)
					if !ci.isFinite {
						for j in 0..<count { A[i * count + j] = (i == j) ? 1.0 : 0.0 }
						rhs[i] = 0.0
					} else {
						rhs[i] = freeVelocitiesB[i] - freeVelocitiesA[i]
						for j in 0..<count {
							let idx = i * count + j
							A[idx] = mobilityA[idx] + mobilityB[idx] + ((i == j) ? ci : 0.0)
						}
					}
				}
				return solveSmallLinearSystem(count: count, matrix: A, rhs: rhs, into: outForcesOnA)
			}
		}
		guard ok else { return false }
		if let outB = outForcesOnB { for i in 0..<count { outB[i] = -outForcesOnA[i] } }
		return true
	}

	@discardableResult
	public static func coupleLinearPorts(
		bankA: ModalPortBank, portsA: UnsafePointer<Int32>,
		bankB: ModalPortBank, portsB: UnsafePointer<Int32>,
		count: Int, complianceMobility: UnsafePointer<Float64>? = nil,
		externalForcesA: UnsafePointer<Float64>? = nil, externalForcesB: UnsafePointer<Float64>? = nil,
		outCouplingForcesOnA: UnsafeMutablePointer<Float64>? = nil,
		portVelocitiesA: UnsafeMutablePointer<Float64>? = nil, auxiliaryOutputsA: UnsafeMutablePointer<Float64>? = nil,
		portVelocitiesB: UnsafeMutablePointer<Float64>? = nil, auxiliaryOutputsB: UnsafeMutablePointer<Float64>? = nil
	) -> Bool {
		var scratch = makeTuple256((0.0, 0.0, 0.0) as (Float64, Float64, Float64))
		return withStackBuffer(&scratch, as: Float64.self) { buf in
			let subGA = buf, subGB = buf.advanced(by: 256)
			let vfA = buf.advanced(by: 512), vfB = vfA.advanced(by: 16), fA = vfB.advanced(by: 16)
			return stepCoupledBanksRT(
				bankA: bankA, portsA: portsA, bankB: bankB, portsB: portsB, count: count,
				subGA: subGA, subGB: subGB, vfSubA: vfA, vfSubB: vfB, fSubA: fA,
				externalForcesA: externalForcesA, externalForcesB: externalForcesB,
				outCouplingForcesOnA: outCouplingForcesOnA,
				portVelocitiesA: portVelocitiesA, auxiliaryOutputsA: auxiliaryOutputsA,
				portVelocitiesB: portVelocitiesB, auxiliaryOutputsB: auxiliaryOutputsB
			) {
				coupleLinearPorts(
					count: count, mobilityA: subGA, mobilityB: subGB,
					freeVelocitiesA: vfA, freeVelocitiesB: vfB,
					complianceMobility: complianceMobility, outForcesOnA: fA
				)
			}
		}
	}

	@discardableResult
	public static func coupleSpringDamperPorts(
		count: Int, dt: Float64,
		mobilityA: UnsafePointer<Float64>, mobilityB: UnsafePointer<Float64>,
		freeVelocitiesA: UnsafePointer<Float64>, freeVelocitiesB: UnsafePointer<Float64>,
		params: UnsafePointer<LinearCouplingParams>, elongations: UnsafeMutablePointer<Float64>,
		outForcesOnA: UnsafeMutablePointer<Float64>, outForcesOnB: UnsafeMutablePointer<Float64>? = nil
	) -> Bool {
		guard count >= 1, count <= maxPorts, dt > 0.0 else { return false }
		var vecStorage = makeTuple16((0.0, 0.0) as (Float64, Float64))
		let solved = withStackBuffer(&vecStorage, as: Float64.self) { vecs in
			let cEff = vecs, shiftedVB = vecs.advanced(by: 16)
			for i in 0..<count {
				let C = max(0.0, params[i].compliance), Rd = max(0.0, params[i].damping)
				if C == 0.0 {
					cEff[i] = 0.0; shiftedVB[i] = freeVelocitiesB[i]
				} else if C.isFinite {
					let ce = 1.0 / (0.5 * dt / C + Rd)
					cEff[i] = ce; shiftedVB[i] = freeVelocitiesB[i] + ce * (elongations[i] / C)
				} else {
					cEff[i] = (Rd > 0.0) ? (1.0 / Rd) : .infinity; shiftedVB[i] = freeVelocitiesB[i]
				}
			}
			return coupleLinearPorts(
				count: count, mobilityA: mobilityA, mobilityB: mobilityB,
				freeVelocitiesA: freeVelocitiesA, freeVelocitiesB: shiftedVB,
				complianceMobility: cEff, outForcesOnA: outForcesOnA, outForcesOnB: outForcesOnB
			)
		}
		guard solved else { return false }
		for i in 0..<count {
			var gfSum = 0.0
			for j in 0..<count {
				let idx = i * count + j
				gfSum = Darwin.fma(mobilityA[idx] + mobilityB[idx], outForcesOnA[j], gfSum)
			}
			elongations[i] = Darwin.fma(dt, (freeVelocitiesB[i] - freeVelocitiesA[i]) - gfSum, elongations[i])
		}
		return true
	}

	public static func springPotentialEnergy(
		count: Int, params: UnsafePointer<LinearCouplingParams>, elongations: UnsafePointer<Float64>
	) -> Float64 {
		guard count >= 1 else { return 0.0 }
		var energy = 0.0
		for i in 0..<count {
			let C = params[i].compliance
			if C > 0.0 && C.isFinite { energy += 0.5 * (elongations[i] * elongations[i]) / C }
		}
		return energy
	}

	// MARK: Internal RT Stepper Helpers

	private struct SingleBankArena<CParam> {
		let count: Int
		let portsPtr: UnsafeMutablePointer<Int32>
		let cParamsPtr: UnsafeMutablePointer<CParam>
		let slabPtr: UnsafeMutablePointer<Float64>

		init?(ports: [Int32], cParams: [CParam], stateVectors: Int) {
			let K = ports.count
			guard K >= 1, K <= ModalJunction.maxPorts, cParams.count == K, ports.allSatisfy({ $0 >= 0 }),
				  let pBuf = allocateAligned(count: K, as: Int32.self),
				  let cpBuf = allocateAligned(count: K, as: CParam.self) else { return nil }
			guard let slab = allocateAligned(count: (stateVectors + 3) * K + K * K, as: Float64.self) else {
				Darwin.free(pBuf); Darwin.free(cpBuf); return nil
			}
			for i in 0..<K { pBuf[i] = ports[i]; cpBuf[i] = cParams[i] }
			self.count = K; self.portsPtr = pBuf; self.cParamsPtr = cpBuf; self.slabPtr = slab
		}

		func destroy() { Darwin.free(portsPtr); Darwin.free(cParamsPtr); Darwin.free(slabPtr) }

		@inline(__always)
		func step(
			bank: ModalPortBank, stateVectors: Int, externalForces: UnsafePointer<Float64>?,
			outForces: UnsafeMutablePointer<Float64>?, portVelocities: UnsafeMutablePointer<Float64>?,
			auxiliaryOutputs: UnsafeMutablePointer<Float64>?,
			solveSub: (
				UnsafeMutablePointer<Float64>, UnsafeMutablePointer<Float64>,
				UnsafeMutablePointer<Float64>, UnsafeMutablePointer<Float64>
			) -> Bool
		) -> Bool {
			let K = count, P = bank.portCount
			for i in 0..<K where Int(portsPtr[i]) >= P { return false }
			let (vFreeFull, fFull) = bank.prepareRTScratch(externalForces: externalForces)
			let subG = slabPtr.advanced(by: stateVectors * K)
			let vfSub = subG.advanced(by: K * K), fSub = vfSub.advanced(by: K), vSub = fSub.advanced(by: K)
			bank.extractSubMobility(ports: portsPtr, count: K, into: subG)
			for i in 0..<K { vfSub[i] = vFreeFull[Int(portsPtr[i])] }
			guard solveSub(subG, vfSub, fSub, vSub) else { return false }
			for i in 0..<K {
				let fi = fSub[i]; fFull[Int(portsPtr[i])] += fi; outForces?[i] = fi
			}
			bank.commitPortForces(fFull, portVelocities: portVelocities, auxiliaryOutputs: auxiliaryOutputs)
			return true
		}
	}

	@inline(__always)
	private static func stepCoupledBanksRT(
		bankA: ModalPortBank, portsA: UnsafePointer<Int32>, bankB: ModalPortBank, portsB: UnsafePointer<Int32>,
		count K: Int, subGA: UnsafeMutablePointer<Float64>, subGB: UnsafeMutablePointer<Float64>,
		vfSubA: UnsafeMutablePointer<Float64>, vfSubB: UnsafeMutablePointer<Float64>, fSubA: UnsafeMutablePointer<Float64>,
		externalForcesA: UnsafePointer<Float64>?, externalForcesB: UnsafePointer<Float64>?,
		outCouplingForcesOnA: UnsafeMutablePointer<Float64>?,
		portVelocitiesA: UnsafeMutablePointer<Float64>?, auxiliaryOutputsA: UnsafeMutablePointer<Float64>?,
		portVelocitiesB: UnsafeMutablePointer<Float64>?, auxiliaryOutputsB: UnsafeMutablePointer<Float64>?,
		solveSub: () -> Bool
	) -> Bool {
		guard bankA !== bankB, K >= 1, K <= maxPorts else { return false }
		let P_A = bankA.portCount, P_B = bankB.portCount
		for i in 0..<K {
			let pa = Int(portsA[i]), pb = Int(portsB[i])
			guard pa >= 0, pa < P_A, pb >= 0, pb < P_B else { return false }
		}
		let (vFreeFullA, fFullA) = bankA.prepareRTScratch(externalForces: externalForcesA)
		let (vFreeFullB, fFullB) = bankB.prepareRTScratch(externalForces: externalForcesB)
		bankA.extractSubMobility(ports: portsA, count: K, into: subGA)
		bankB.extractSubMobility(ports: portsB, count: K, into: subGB)
		for i in 0..<K { vfSubA[i] = vFreeFullA[Int(portsA[i])]; vfSubB[i] = vFreeFullB[Int(portsB[i])] }
		guard solveSub() else { return false }
		for i in 0..<K {
			let fi = fSubA[i]
			fFullA[Int(portsA[i])] += fi; fFullB[Int(portsB[i])] -= fi; outCouplingForcesOnA?[i] = fi
		}
		bankA.commitPortForces(fFullA, portVelocities: portVelocitiesA, auxiliaryOutputs: auxiliaryOutputsA)
		bankB.commitPortForces(fFullB, portVelocities: portVelocitiesB, auxiliaryOutputs: auxiliaryOutputsB)
		return true
	}

	// MARK: Stateful RT-Safe Junction Classes

	public final class UnilateralContact: @unchecked Sendable {
		public let count: Int
		private let arena: SingleBankArena<KSPUnilateralContactParams>

		public var penetrationsPointer: UnsafeMutablePointer<Float64> { arena.slabPtr }
		public var potentialEnergyJoules: Float64 {
			ksp_junction_unilateral_potential_energy(Int32(count), arena.cParamsPtr, arena.slabPtr)
		}

		public init?(ports: [Int32], params: [UnilateralContactParams], initialPenetrations: [Float64]? = nil) {
			if let initP = initialPenetrations, initP.count != ports.count { return nil }
			guard let a = SingleBankArena(ports: ports, cParams: params.map(\.cValue), stateVectors: 2) else { return nil }
			for i in 0..<a.count {
				let p0 = initialPenetrations?[i] ?? 0.0
				a.slabPtr[i] = p0; a.slabPtr[a.count + i] = p0
			}
			self.count = a.count; self.arena = a
		}

		public convenience init?(port: Int32 = 0, params: UnilateralContactParams, initialPenetration: Float64 = 0.0) {
			self.init(ports: [port], params: [params], initialPenetrations: [initialPenetration])
		}

		deinit { arena.destroy() }

		public func reset() { Darwin.memcpy(arena.slabPtr, arena.slabPtr.advanced(by: count), count * MemoryLayout<Float64>.stride) }
		public func penetration(at index: Int = 0) -> Float64 { (index >= 0 && index < count) ? arena.slabPtr[index] : 0.0 }
		public func setPenetration(_ value: Float64, at index: Int = 0) {
			if index >= 0 && index < count { arena.slabPtr[index] = value }
		}
		public func setParams(_ params: UnilateralContactParams, at index: Int = 0) {
			if index >= 0 && index < count { arena.cParamsPtr[index] = params.cValue }
		}

		@discardableResult
		public func solve(
			dt: Float64, mobilityG: UnsafePointer<Float64>, freeVelocities: UnsafePointer<Float64>,
			obstacleVelocities: UnsafePointer<Float64>? = nil,
			outForces: UnsafeMutablePointer<Float64>, outVelocities: UnsafeMutablePointer<Float64>
		) -> Bool {
			ksp_junction_solve_unilateral_contact(
				Int32(count), dt, mobilityG, freeVelocities, obstacleVelocities, arena.cParamsPtr, arena.slabPtr, outForces, outVelocities
			)
		}

		@discardableResult
		public func step(
			bank: ModalPortBank, obstacleVelocities: UnsafePointer<Float64>? = nil,
			externalForces: UnsafePointer<Float64>? = nil, outContactForces: UnsafeMutablePointer<Float64>? = nil,
			portVelocities: UnsafeMutablePointer<Float64>? = nil, auxiliaryOutputs: UnsafeMutablePointer<Float64>? = nil
		) -> Bool {
			arena.step(
				bank: bank, stateVectors: 2, externalForces: externalForces, outForces: outContactForces,
				portVelocities: portVelocities, auxiliaryOutputs: auxiliaryOutputs
			) { subG, vf, f, v in
				ksp_junction_solve_unilateral_contact(
					Int32(count), bank.dt, subG, vf, obstacleVelocities, arena.cParamsPtr, arena.slabPtr, f, v
				)
			}
		}
	}

	public final class BristleFriction: @unchecked Sendable {
		public let count: Int
		private let arena: SingleBankArena<KSPBristleFrictionParams>

		public var bristleStatesPointer: UnsafeMutablePointer<Float64> { arena.slabPtr }

		public init?(ports: [Int32], params: [BristleFrictionParams]) {
			guard let a = SingleBankArena(ports: ports, cParams: params.map(\.cValue), stateVectors: 1) else { return nil }
			self.count = a.count; self.arena = a
		}

		public convenience init?(port: Int32 = 0, params: BristleFrictionParams) { self.init(ports: [port], params: [params]) }
		deinit { arena.destroy() }

		public func reset() { Darwin.memset(arena.slabPtr, 0, count * MemoryLayout<Float64>.stride) }
		public func bristleDeflection(at index: Int = 0) -> Float64 { (index >= 0 && index < count) ? arena.slabPtr[index] : 0.0 }
		public func setParams(_ params: BristleFrictionParams, at index: Int = 0) {
			if index >= 0 && index < count { arena.cParamsPtr[index] = params.cValue }
		}

		@discardableResult
		public func solve(
			dt: Float64, mobilityG: UnsafePointer<Float64>, freeVelocities: UnsafePointer<Float64>,
			driveVelocities: UnsafePointer<Float64>, normalForces: UnsafePointer<Float64>,
			outForces: UnsafeMutablePointer<Float64>, outVelocities: UnsafeMutablePointer<Float64>
		) -> Bool {
			ksp_junction_solve_bristle_friction(
				Int32(count), dt, mobilityG, freeVelocities, driveVelocities, normalForces, arena.cParamsPtr, arena.slabPtr, outForces, outVelocities
			)
		}

		@discardableResult
		public func step(
			bank: ModalPortBank, driveVelocities: UnsafePointer<Float64>, normalForces: UnsafePointer<Float64>,
			externalForces: UnsafePointer<Float64>? = nil, outFrictionForces: UnsafeMutablePointer<Float64>? = nil,
			portVelocities: UnsafeMutablePointer<Float64>? = nil, auxiliaryOutputs: UnsafeMutablePointer<Float64>? = nil
		) -> Bool {
			arena.step(
				bank: bank, stateVectors: 1, externalForces: externalForces, outForces: outFrictionForces,
				portVelocities: portVelocities, auxiliaryOutputs: auxiliaryOutputs
			) { subG, vf, f, v in
				ksp_junction_solve_bristle_friction(
					Int32(count), bank.dt, subG, vf, driveVelocities, normalForces, arena.cParamsPtr, arena.slabPtr, f, v
				)
			}
		}
	}

	public final class LinearPortCoupler: @unchecked Sendable {
		public let count: Int
		private let portsPtr: UnsafeMutablePointer<Int32>
		private let paramsPtr: UnsafeMutablePointer<LinearCouplingParams>
		private let slabPtr: UnsafeMutablePointer<Float64>

		public var elongationsPointer: UnsafeMutablePointer<Float64> { slabPtr }
		public var potentialEnergyJoules: Float64 {
			ModalJunction.springPotentialEnergy(count: count, params: paramsPtr, elongations: slabPtr)
		}

		public init?(portsA: [Int32], portsB: [Int32], params: [LinearCouplingParams]? = nil) {
			let K = portsA.count
			guard K >= 1, K <= ModalJunction.maxPorts, portsB.count == K else { return nil }
			if let prm = params, prm.count != K { return nil }
			guard portsA.allSatisfy({ $0 >= 0 }), portsB.allSatisfy({ $0 >= 0 }),
				  let pBuf = allocateAligned(count: 2 * K, as: Int32.self),
				  let prmBuf = allocateAligned(count: K, as: LinearCouplingParams.self) else { return nil }
			guard let slab = allocateAligned(count: 4 * K + 2 * K * K, as: Float64.self) else {
				Darwin.free(pBuf); Darwin.free(prmBuf); return nil
			}
			for i in 0..<K {
				pBuf[i] = portsA[i]; pBuf[K + i] = portsB[i]; prmBuf[i] = params?[i] ?? .rigid
			}
			self.count = K; self.portsPtr = pBuf; self.paramsPtr = prmBuf; self.slabPtr = slab
		}

		public convenience init?(portA: Int32 = 0, portB: Int32 = 0, params: LinearCouplingParams = .rigid) {
			self.init(portsA: [portA], portsB: [portB], params: [params])
		}

		deinit { Darwin.free(portsPtr); Darwin.free(paramsPtr); Darwin.free(slabPtr) }

		public func reset() { Darwin.memset(slabPtr, 0, count * MemoryLayout<Float64>.stride) }
		public func elongation(at index: Int = 0) -> Float64 { (index >= 0 && index < count) ? slabPtr[index] : 0.0 }
		public func setParams(_ params: LinearCouplingParams, at index: Int = 0) {
			if index >= 0 && index < count { paramsPtr[index] = params }
		}

		@discardableResult
		public func step(
			bankA: ModalPortBank, bankB: ModalPortBank,
			externalForcesA: UnsafePointer<Float64>? = nil, externalForcesB: UnsafePointer<Float64>? = nil,
			outCouplingForcesOnA: UnsafeMutablePointer<Float64>? = nil,
			portVelocitiesA: UnsafeMutablePointer<Float64>? = nil, auxiliaryOutputsA: UnsafeMutablePointer<Float64>? = nil,
			portVelocitiesB: UnsafeMutablePointer<Float64>? = nil, auxiliaryOutputsB: UnsafeMutablePointer<Float64>? = nil
		) -> Bool {
			let K = count
			let subGA = slabPtr.advanced(by: K), subGB = subGA.advanced(by: K * K)
			let vfSubA = subGB.advanced(by: K * K), vfSubB = vfSubA.advanced(by: K), fSubA = vfSubB.advanced(by: K)
			return ModalJunction.stepCoupledBanksRT(
				bankA: bankA, portsA: portsPtr, bankB: bankB, portsB: portsPtr.advanced(by: K), count: K,
				subGA: subGA, subGB: subGB, vfSubA: vfSubA, vfSubB: vfSubB, fSubA: fSubA,
				externalForcesA: externalForcesA, externalForcesB: externalForcesB,
				outCouplingForcesOnA: outCouplingForcesOnA,
				portVelocitiesA: portVelocitiesA, auxiliaryOutputsA: auxiliaryOutputsA,
				portVelocitiesB: portVelocitiesB, auxiliaryOutputsB: auxiliaryOutputsB
			) {
				ModalJunction.coupleSpringDamperPorts(
					count: K, dt: bankA.dt, mobilityA: subGA, mobilityB: subGB,
					freeVelocitiesA: vfSubA, freeVelocitiesB: vfSubB,
					params: paramsPtr, elongations: slabPtr, outForcesOnA: fSubA
				)
			}
		}
	}
}

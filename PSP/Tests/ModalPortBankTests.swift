//
//  ModalPortBankTests.swift
//  MUTE — Unit Tests for ModalPortBank & ModalJunction
//
import Foundation
import PSP
import Testing

@Suite("ModalPortBank & ModalJunction Tests")
struct ModalPortBankTests {

	@Test("Passivity (admittanceReal >= 0), exact Schur velocity identity, and external force block/sample equivalence")
	func passivitySchurIdentityAndExternalForceEquivalence() {
		let fs = 48_000.0
		let P = 3
		let M = 8
		let L = 4
		let Z = 2

		guard let bankSample = ModalPortBank(
			sampleRate: fs, portCount: P, modeCount: M, fosterPoleCount: L, outputCount: Z
		),
		let bankBlock = ModalPortBank(
			sampleRate: fs, portCount: P, modeCount: M, fosterPoleCount: L, outputCount: Z
		) else {
			Issue.record("Failed to initialize ModalPortBank")
			return
		}

		#expect(bankSample.sampleRate == fs)
		#expect(abs(bankSample.dt - 1.0 / fs) < 1.0e-18)
		#expect(bankSample.portCount == P)
		#expect(bankSample.modeCount == M)
		#expect(bankSample.fosterPoleCount == L)
		#expect(bankSample.outputCount == Z)

		let freqsHz: [Float64] = [105, 310, 780, 1950, 4800, 9200, 14_100, 19_000]
		let omegaM = freqsHz.map { 2.0 * .pi * $0 }
		let sigmaM = freqsHz.map { 0.0025 * 2.0 * .pi * $0 }
		var phi = [Float64](repeating: 0.0, count: P * M)
		for p in 0..<P {
			for m in 0..<M {
				phi[p * M + m] = 0.42 * sin(Float64((p + 1) * (m + 2)) * 0.61)
			}
		}

		let omegaF: [Float64] = [0.0, 0.0, 2.0 * .pi * 15_500.0, 2.0 * .pi * 21_000.0]
		let sigmaF: [Float64] = [1100.0, 7800.0, 1650.0, 2400.0]
		var psi = [Float64](repeating: 0.0, count: P * L)
		for p in 0..<P {
			for l in 0..<L {
				psi[p * L + l] = 0.16 * cos(Float64(p * 3 + l + 1) * 0.77)
			}
		}
		let cRes: [Float64] = [1.4e-7, 0.0, 2.1e-7]
		var modeOut = [Float64](repeating: 0.0, count: Z * M)
		var fosterOut = [Float64](repeating: 0.0, count: Z * L)
		for z in 0..<Z {
			for m in 0..<M { modeOut[z * M + m] = 0.025 * Float64(m + z + 1) }
			for l in 0..<L { fosterOut[z * L + l] = 0.012 * Float64(l + z + 1) }
		}

		// Configure bankSample with Array overloads and bankBlock with UnsafeBufferPointer overloads
		#expect(bankSample.setModes(omega: omegaM, sigma: sigmaM, portToMode: phi))
		#expect(bankSample.setFosterPoles(omega: omegaF, sigma: sigmaF, portToPole: psi))
		#expect(bankSample.setResidualCompliance(cRes))
		#expect(bankSample.setOutputProjection(modeToOutput: modeOut, fosterToOutput: fosterOut))

		#expect(omegaM.withUnsafeBufferPointer { om in
			sigmaM.withUnsafeBufferPointer { sg in
				phi.withUnsafeBufferPointer { ph in bankBlock.setModes(omega: om, sigma: sg, portToMode: ph) }
			}
		})
		#expect(omegaF.withUnsafeBufferPointer { om in
			sigmaF.withUnsafeBufferPointer { sg in
				psi.withUnsafeBufferPointer { ps in bankBlock.setFosterPoles(omega: om, sigma: sg, portToPole: ps) }
			}
		})
		#expect(bankBlock.setResidualCompliance(cRes))
		#expect(bankBlock.setOutputProjection(modeToOutput: modeOut, fosterToOutput: fosterOut))

		// Verify symmetric positive-definite mobility matrix G, sub-mobility extraction, and Re Y(omega) >= 0
		let G = bankSample.mobilityMatrix
		let GPtr = bankSample.mobilityMatrixPointer
		#expect(G.count == P * P)
		for p in 0..<P {
			#expect(G[p * P + p] > 0.0)
			for q in 0..<P {
				#expect(abs(G[p * P + q] - GPtr[p * P + q]) == 0.0)
				#expect(abs(G[p * P + q] - G[q * P + p]) < 1.0e-15)
			}
			for fTest in stride(from: 0.0, through: 23_500.0, by: 250.0) {
				let reY = bankSample.admittanceReal(port: p, omega: 2.0 * .pi * fTest)
				#expect(reY >= 0.0)
				if fTest > 0.0 {
					#expect(reY > 0.0)
				}
			}
		}

		let subPorts: [Int32] = [2, 0]
		var subG = [Float64](repeating: 0.0, count: 4)
		bankSample.extractSubMobility(ports: subPorts, count: 2, into: &subG)
		#expect(abs(subG[0] - G[2 * P + 2]) < 1.0e-16)
		#expect(abs(subG[1] - G[2 * P + 0]) < 1.0e-16)
		#expect(abs(subG[2] - G[0 * P + 2]) < 1.0e-16)
		#expect(abs(subG[3] - G[0 * P + 0]) < 1.0e-16)

		// External hydrodynamic / mechanical force time series [frames * P]
		let frames = 240
		var extForces = [Float64](repeating: 0.0, count: frames * P)
		for n in 0..<90 {
			let t = Float64(n)
			for p in 0..<P {
				extForces[n * P + p] = 3.2 * sin(0.17 * (t + Float64(p))) * exp(-0.025 * t)
					+ 0.8 * cos(0.43 * t + Float64(2 * p))
			}
		}

		var vSample = [Float64](repeating: 0.0, count: frames * P)
		var aSample = [Float64](repeating: 0.0, count: frames * Z)
		var vFree = [Float64](repeating: 0.0, count: P)
		var vLoaded = [Float64](repeating: 0.0, count: P)
		var maxSchurErr = 0.0
		var maxLoadedErr = 0.0
		var prevDecayEnergy = Float64.infinity

		extForces.withUnsafeBufferPointer { fBuf in
			vSample.withUnsafeMutableBufferPointer { vBuf in
				aSample.withUnsafeMutableBufferPointer { aBuf in
					for n in 0..<frames {
						let fPtr = fBuf.baseAddress!.advanced(by: n * P)
						let vPtr = vBuf.baseAddress!.advanced(by: n * P)
						let aPtr = aBuf.baseAddress!.advanced(by: n * Z)

						bankSample.predictPortVelocities(into: &vFree)
						bankSample.predictPortVelocities(withExternalForces: fPtr, into: &vLoaded)
						bankSample.stepSampleWithExternalForces(fPtr, portVelocities: vPtr, auxiliaryOutputs: aPtr)

						for p in 0..<P {
							var gf = 0.0
							for q in 0..<P { gf += G[p * P + q] * fPtr[q] }
							let expectedV = vFree[p] + gf
							maxSchurErr = max(maxSchurErr, abs(vPtr[p] - expectedV))
							maxLoadedErr = max(maxLoadedErr, abs(vLoaded[p] - expectedV))
						}

						if n >= 92 {
							let eCur = bankSample.energyJoules
							#expect(eCur <= prevDecayEnergy + 1.0e-15)
							prevDecayEnergy = eCur
						}
					}
				}
			}
		}
		#expect(maxSchurErr < 1.0e-14)
		#expect(maxLoadedErr < 1.0e-14)

		// Step bankBlock in irregular frame chunks to verify exact sample/block equivalence
		var vBlock = [Float64](repeating: 0.0, count: frames * P)
		var aBlock = [Float64](repeating: 0.0, count: frames * Z)
		let chunks = [1, 7, 19, 32, 64, 13, 45, 59]
		var cursor = 0
		var cIdx = 0
		extForces.withUnsafeBufferPointer { fBuf in
			vBlock.withUnsafeMutableBufferPointer { vBuf in
				aBlock.withUnsafeMutableBufferPointer { aBuf in
					while cursor < frames {
						let blk = min(chunks[cIdx % chunks.count], frames - cursor)
						cIdx += 1
						bankBlock.stepBlock(
							portForces: fBuf.baseAddress!.advanced(by: cursor * P),
							portVelocities: vBuf.baseAddress!.advanced(by: cursor * P),
							auxiliaryOutputs: aBuf.baseAddress!.advanced(by: cursor * Z),
							frames: blk
						)
						cursor += blk
					}
				}
			}
		}

		var maxVelDiff = 0.0
		var maxAuxDiff = 0.0
		for i in 0..<(frames * P) { maxVelDiff = max(maxVelDiff, abs(vBlock[i] - vSample[i])) }
		for i in 0..<(frames * Z) { maxAuxDiff = max(maxAuxDiff, abs(aBlock[i] - aSample[i])) }
		#expect(maxVelDiff < 1.0e-14)
		#expect(maxAuxDiff < 1.0e-11)
		#expect(abs(bankBlock.energyJoules - bankSample.energyJoules) < 1.0e-14)
	}

	@Test("Implicit 2-bank Schur coupling (tine <-> plate, rigid & spring) has zero 1-sample delay & conserves energy (< 1e-11)")
	func implicitTwoBankCouplingZeroDelayAndEnergyConservation() {
		let fs = 48_000.0

		// Bank A: 2-port lossless cantilever tine (port 0 = free tip pluck, port 1 = bridge root)
		// Bank B: 3-port lossless box soundboard plate (ports 0, 1 = bridge attachment points, port 2 = body sensor)
		guard let tine = ModalPortBank(sampleRate: fs, portCount: 2, modeCount: 5),
			  let plate = ModalPortBank(sampleRate: fs, portCount: 3, modeCount: 8) else {
			Issue.record("Failed to create tine/plate ModalPortBanks")
			return
		}

		let tineFreqs: [Float64] = [330.0, 2068.0, 5790.0, 9850.0, 15_200.0]
		let tineOmega = tineFreqs.map { 2.0 * .pi * $0 }
		let tineZeroSigma = [Float64](repeating: 0.0, count: tineFreqs.count)
		let tinePhi: [Float64] = [
			1.8, -1.1,  0.65, -0.40,  0.25, // port 0: tine tip
			0.45, 0.38, -0.32, 0.24, -0.18  // port 1: bridge root
		]
		#expect(tine.setModes(omega: tineOmega, sigma: tineZeroSigma, portToMode: tinePhi))

		let plateFreqs: [Float64] = [145.0, 260.0, 415.0, 690.0, 1180.0, 2340.0, 4900.0, 9600.0]
		let plateOmega = plateFreqs.map { 2.0 * .pi * $0 }
		let plateZeroSigma = [Float64](repeating: 0.0, count: plateFreqs.count)
		var platePhi = [Float64](repeating: 0.0, count: 3 * plateFreqs.count)
		for p in 0..<3 {
			for m in 0..<plateFreqs.count {
				platePhi[p * plateFreqs.count + m] = 0.55 * cos(Float64((p + 1) * (m + 1)) * 0.53)
			}
		}
		#expect(plate.setModes(omega: plateOmega, sigma: plateZeroSigma, portToMode: platePhi))

		// 1) Rigid implicit coupling: tine port 1 <-> plate port 0 via static ModalJunction.coupleLinearPorts
		var portA: Int32 = 1
		var portB: Int32 = 0
		var vA = [Float64](repeating: 0.0, count: 2)
		var vB = [Float64](repeating: 0.0, count: 3)
		var fCoup: Float64 = 0.0

		// Drive tine tip (port 0) for 20 samples with smooth raised-cosine pluck force
		let pluckSamples = 20
		for n in 0..<pluckSamples {
			let fPluck = 45.0 * 0.5 * (1.0 - cos(2.0 * .pi * Float64(n + 1) / Float64(pluckSamples + 1)))
			let extA: [Float64] = [fPluck, 0.0]
			let ok = extA.withUnsafeBufferPointer { extPtr in
				ModalJunction.coupleLinearPorts(
					bankA: tine, portsA: &portA,
					bankB: plate, portsB: &portB,
					count: 1,
					complianceMobility: nil,
					externalForcesA: extPtr.baseAddress,
					outCouplingForcesOnA: &fCoup,
					portVelocitiesA: &vA,
					portVelocitiesB: &vB
				)
			}
			#expect(ok)
			#expect(abs(vA[1] - vB[0]) < 1.0e-13)
			if n == 0 {
				// Zero 1-sample delay: plate responds on sample 0 of tine tip excitation!
				#expect(abs(fCoup) > 1.0e-4)
				#expect(plate.energyJoules > 0.0)
			}
		}

		let initialRigidEnergy = tine.energyJoules + plate.energyJoules
		#expect(initialRigidEnergy > 1.0e-4)

		var maxVelMismatch = 0.0
		var maxRigidEnergyDrift = 0.0
		var peakPlateEnergy = plate.energyJoules

		for _ in 0..<8000 {
			let ok = ModalJunction.coupleLinearPorts(
				bankA: tine, portsA: &portA,
				bankB: plate, portsB: &portB,
				count: 1,
				complianceMobility: nil,
				outCouplingForcesOnA: &fCoup,
				portVelocitiesA: &vA,
				portVelocitiesB: &vB
			)
			#expect(ok)
			maxVelMismatch = max(maxVelMismatch, abs(vA[1] - vB[0]))
			let ePlate = plate.energyJoules
			peakPlateEnergy = max(peakPlateEnergy, ePlate)
			let totalEnergy = tine.energyJoules + ePlate
			maxRigidEnergyDrift = max(maxRigidEnergyDrift, abs(totalEnergy - initialRigidEnergy) / initialRigidEnergy)
		}
		#expect(maxVelMismatch < 1.0e-13)
		#expect(peakPlateEnergy > 0.05 * initialRigidEnergy)
		#expect(maxRigidEnergyDrift < 1.0e-11, "Rigid 2-bank relative energy drift \(maxRigidEnergyDrift) >= 1e-11")

		// 2) Multi-port 2x2 lossless spring coupling via stateful ModalJunction.LinearPortCoupler
		tine.reset()
		plate.reset()
		guard let springCoupler = ModalJunction.LinearPortCoupler(
			portsA: [0, 1],
			portsB: [1, 2],
			params: [
				.springDamper(stiffness: 2.5e5, damping: 0.0),
				.rigid
			]
		) else {
			Issue.record("Failed to create LinearPortCoupler")
			return
		}

		// Inject initial impulse into tine port 0
		let impulseA: [Float64] = [500.0, 0.0]
		#expect(impulseA.withUnsafeBufferPointer {
			springCoupler.step(bankA: tine, bankB: plate, externalForcesA: $0.baseAddress, portVelocitiesA: &vA, portVelocitiesB: &vB)
		})
		let initialSpringTotal = tine.energyJoules + plate.energyJoules + springCoupler.potentialEnergyJoules
		#expect(initialSpringTotal > 1.0e-4)

		var maxSpringEnergyDrift = 0.0
		var peakSpringPotential = 0.0
		for _ in 0..<6000 {
			#expect(springCoupler.step(bankA: tine, bankB: plate, portVelocitiesA: &vA, portVelocitiesB: &vB))
			#expect(abs(vA[1] - vB[2]) < 1.0e-13) // link 1 is rigid
			let ePot = springCoupler.potentialEnergyJoules
			peakSpringPotential = max(peakSpringPotential, ePot)
			let eTot = tine.energyJoules + plate.energyJoules + ePot
			maxSpringEnergyDrift = max(maxSpringEnergyDrift, abs(eTot - initialSpringTotal) / initialSpringTotal)
		}
		#expect(peakSpringPotential > 1.0e-6)
		#expect(maxSpringEnergyDrift < 1.0e-11, "Spring-coupled 2-bank relative energy drift \(maxSpringEnergyDrift) >= 1e-11")

		// Adding dashpot damping strictly dissipates total energy
		springCoupler.setParams(.springDamper(stiffness: 2.5e5, damping: 1.8), at: 0)
		var prevDampedTotal = tine.energyJoules + plate.energyJoules + springCoupler.potentialEnergyJoules
		for _ in 0..<1000 {
			#expect(springCoupler.step(bankA: tine, bankB: plate))
			let curTotal = tine.energyJoules + plate.energyJoules + springCoupler.potentialEnergyJoules
			#expect(curTotal <= prevDampedTotal + 1.0e-13)
			prevDampedTotal = curTotal
		}
		#expect(prevDampedTotal < initialSpringTotal)
	}

	@Test("Unilateral chattering contact (buzz-ring / chien) conserves lossless energy & bounds damped chattering")
	func unilateralChatteringContactStability() {
		let fs = 48_000.0

		// 1) Lossless elastic power-law impact & rebound via stateful ModalJunction.UnilateralContact
		guard let losslessBank = ModalPortBank(sampleRate: fs, portCount: 1, modeCount: 4) else {
			Issue.record("Failed to create lossless ModalPortBank")
			return
		}
		let om1: [Float64] = [2.0 * .pi * 110.0, 2.0 * .pi * 275.0, 2.0 * .pi * 640.0, 2.0 * .pi * 1520.0]
		let sg1: [Float64] = [0.0, 0.0, 0.0, 0.0]
		let phi1: [Float64] = [1.0, 0.72, -0.48, 0.32]
		#expect(losslessBank.setModes(omega: om1, sigma: sg1, portToMode: phi1))

		let initKick: [Float64] = [5500.0]
		initKick.withUnsafeBufferPointer { losslessBank.commitPortForces($0.baseAddress!) }
		let e0 = losslessBank.energyJoules
		#expect(e0 > 0.01)

		let elasticParams = ModalJunction.UnilateralContactParams(stiffness: 4.5e7, exponent: 1.5, damping: 0.0)
		guard let elasticStop = ModalJunction.UnilateralContact(
			port: 0, params: elasticParams, initialPenetration: -4.5e-5
		) else {
			Issue.record("Failed to create UnilateralContact")
			return
		}

		var bounceCount = 0
		var wasInContact = false
		var maxLosslessDrift = 0.0
		var fContact: Float64 = 0.0
		var vPort: Float64 = 0.0

		for _ in 0..<4000 {
			#expect(elasticStop.step(bank: losslessBank, outContactForces: &fContact, portVelocities: &vPort))
			#expect(fContact <= 0.0)
			#expect(vPort.isFinite)
			let inContact = (fContact < 0.0)
			if inContact && !wasInContact { bounceCount += 1 }
			wasInContact = inContact

			let eTot = losslessBank.energyJoules + elasticStop.potentialEnergyJoules
			maxLosslessDrift = max(maxLosslessDrift, abs(eTot - e0) / e0)
		}
		#expect(bounceCount >= 3, "Expected >= 3 unilateral bounces, got \(bounceCount)")
		#expect(maxLosslessDrift < 1.0e-11, "Lossless unilateral energy drift \(maxLosslessDrift) >= 1e-11")

		// 2) Multi-port 2-contact viscoelastic buzz-ring / chien chattering
		guard let buzzBank = ModalPortBank(sampleRate: fs, portCount: 2, modeCount: 6, fosterPoleCount: 2) else {
			Issue.record("Failed to create buzz ModalPortBank")
			return
		}
		let om2 = (0..<6).map { 2.0 * .pi * (130.0 * Float64($0 + 1)) }
		let sg2 = (0..<6).map { 0.9 * Float64($0 + 1) }
		let phi2: [Float64] = [
			0.92, -0.58,  0.42, 0.31, -0.24,  0.19,
			0.48,  0.71, -0.44, 0.36,  0.22, -0.16
		]
		#expect(buzzBank.setModes(omega: om2, sigma: sg2, portToMode: phi2))
		#expect(buzzBank.setFosterPoles(
			omega: [0.0, 2.0 * .pi * 9200.0],
			sigma: [3200.0, 950.0],
			portToPole: [0.2, 0.1, 0.1, 0.2]
		))

		let buzzInit: [Float64] = [4500.0, 3500.0]
		buzzInit.withUnsafeBufferPointer { buzzBank.commitPortForces($0.baseAddress!) }

		let buzzParams = [
			ModalJunction.UnilateralContactParams(stiffness: 1.8e7, exponent: 2.2, damping: 1.6),
			ModalJunction.UnilateralContactParams(stiffness: 2.6e7, exponent: 1.5, damping: 2.4)
		]
		guard let buzzContact = ModalJunction.UnilateralContact(
			ports: [0, 1], params: buzzParams, initialPenetrations: [-8.0e-5, -1.2e-4]
		) else {
			Issue.record("Failed to create 2-port buzz UnilateralContact")
			return
		}

		var prevTot = buzzBank.energyJoules + buzzContact.potentialEnergyJoules
		var fBuzz = [0.0, 0.0]
		var vBuzz = [0.0, 0.0]
		var activeHits = 0

		for _ in 0..<2500 {
			#expect(buzzContact.step(bank: buzzBank, outContactForces: &fBuzz, portVelocities: &vBuzz))
			#expect(fBuzz[0] <= 0.0 && fBuzz[1] <= 0.0)
			if fBuzz[0] < 0.0 || fBuzz[1] < 0.0 { activeHits += 1 }
			let curTot = buzzBank.energyJoules + buzzContact.potentialEnergyJoules
			#expect(curTot <= prevTot + 1.0e-13)
			prevTot = curTot
		}
		#expect(activeHits > 20, "Expected active buzz-ring chattering impacts, got \(activeHits)")
	}

	@Test("Bristle / LuGre stick-slip friction drives stable Helmholtz limit cycle through ModalPortBank")
	func bristleFrictionStickSlipLimitCycle() {
		let fs = 48_000.0
		let numModes = 16
		guard let stringBank = ModalPortBank(sampleRate: fs, portCount: 1, modeCount: numModes) else {
			Issue.record("Failed to create bowed-string ModalPortBank")
			return
		}

		let f0 = 220.0
		let stringMass = 0.0006 * 0.325
		let bowRatio = 1.0 / 7.2
		var om = [Float64](repeating: 0.0, count: numModes)
		var sg = [Float64](repeating: 0.0, count: numModes)
		var phi = [Float64](repeating: 0.0, count: numModes)
		for m in 0..<numModes {
			let n = Float64(m + 1)
			om[m] = 2.0 * .pi * f0 * n * sqrt(1.0 + 0.00012 * n * n)
			sg[m] = 1.2 + 0.015 * n * n
			phi[m] = sqrt(2.0 / stringMass) * sin(.pi * n * bowRatio)
		}
		#expect(stringBank.setModes(omega: om, sigma: sg, portToMode: phi))

		let vBow = 0.22
		let fNormal = 0.75
		let bristleParams = ModalJunction.BristleFrictionParams(
			sigma0: 1.0e5,
			sigma1: 1.5,
			sigma2: 0.05,
			muStatic: 0.85,
			muDynamic: 0.30,
			stribeckVelocity: 0.10,
			regularizationVelocity: 1.0e-6
		)
		guard let bowJunction = ModalJunction.BristleFriction(port: 0, params: bristleParams) else {
			Issue.record("Failed to create BristleFriction junction")
			return
		}

		let g00 = stringBank.mobilityMatrixPointer[0]
		let zMaxBound = (fNormal * bristleParams.muStatic / bristleParams.sigma0) * 1.02
		var vDrive = vBow
		var fn = fNormal
		var fFric = 0.0
		var vPort = 0.0
		var vFree = 0.0

		let totalSamples = 24_000
		let measureStart = 12_000
		var stickSamples = 0
		var slipBackSamples = 0
		var sumSqVel = 0.0
		var maxAbsZ = 0.0
		var maxSchurRes = 0.0

		for n in 0..<totalSamples {
			stringBank.predictPortVelocities(into: &vFree)
			let ok = bowJunction.step(
				bank: stringBank,
				driveVelocities: &vDrive,
				normalForces: &fn,
				outFrictionForces: &fFric,
				portVelocities: &vPort
			)
			#expect(ok)
			let zCur = bowJunction.bristleDeflection(at: 0)
			#expect(vPort.isFinite && fFric.isFinite && zCur.isFinite)
			maxAbsZ = max(maxAbsZ, abs(zCur))
			maxSchurRes = max(maxSchurRes, abs(vPort - (vFree + g00 * fFric)))

			if n >= measureStart {
				sumSqVel += vPort * vPort
				if abs(vPort - vBow) < 0.04 * vBow {
					stickSamples += 1
				} else if vPort < -0.25 * vBow {
					slipBackSamples += 1
				}
			}
		}

		let rmsVel = sqrt(sumSqVel / Float64(totalSamples - measureStart))
		#expect(maxAbsZ <= zMaxBound)
		#expect(maxSchurRes < 1.0e-12)
		#expect(rmsVel > 0.08 && rmsVel < 5.0, "Unexpected bowed string RMS velocity \(rmsVel)")
		#expect(stickSamples > 2000, "Expected sustained sticking phase, got \(stickSamples) samples")
		#expect(slipBackSamples > 400, "Expected Helmholtz slip-back phase, got \(slipBackSamples) samples")
		#expect(stringBank.energyJoules < 10.0)
	}

	@Test("Static 3-port Schur LU coupling, scalar static nonlinear helpers, and zero-mode/reset edge cases")
	func staticHelpersMultiPortLUAndEdgeCases() {
		let fs = 48_000.0

		// 3-port coupled bank A <-> bank B exercising K = 3 general partial-pivoting LU path
		guard let bankA = ModalPortBank(sampleRate: fs, portCount: 4, modeCount: 6),
			  let bankB = ModalPortBank(sampleRate: fs, portCount: 4, modeCount: 7) else {
			Issue.record("Failed to create 4-port ModalPortBanks")
			return
		}

		let omA = (0..<6).map { 2.0 * .pi * (180.0 * Float64($0 + 1)) }
		let omB = (0..<7).map { 2.0 * .pi * (135.0 * Float64($0 + 1)) }
		var phiA = [Float64](repeating: 0.0, count: 4 * 6)
		var phiB = [Float64](repeating: 0.0, count: 4 * 7)
		for p in 0..<4 {
			for m in 0..<6 { phiA[p * 6 + m] = 0.5 * sin(Float64((p + 2) * (m + 1)) * 0.71) }
			for m in 0..<7 { phiB[p * 7 + m] = 0.5 * cos(Float64((p + 1) * (m + 2)) * 0.59) }
		}
		#expect(bankA.setModes(omega: omA, sigma: [Float64](repeating: 0.0, count: 6), portToMode: phiA))
		#expect(bankB.setModes(omega: omB, sigma: [Float64](repeating: 0.0, count: 7), portToMode: phiB))

		let portsA: [Int32] = [0, 2, 3]
		let portsB: [Int32] = [1, 0, 3]
		let kickA: [Float64] = [0.0, 400.0, 0.0, 0.0] // excite uncoupled port 1 on bank A
		var vA = [Float64](repeating: 0.0, count: 4)
		var vB = [Float64](repeating: 0.0, count: 4)

		#expect(kickA.withUnsafeBufferPointer {
			ModalJunction.coupleLinearPorts(
				bankA: bankA, portsA: portsA,
				bankB: bankB, portsB: portsB,
				count: 3,
				externalForcesA: $0.baseAddress,
				portVelocitiesA: &vA,
				portVelocitiesB: &vB
			)
		})
		let eInit = bankA.energyJoules + bankB.energyJoules
		#expect(eInit > 1.0e-5)

		var maxRelDrift = 0.0
		var maxPortVelDiff = 0.0
		for _ in 0..<3000 {
			#expect(ModalJunction.coupleLinearPorts(
				bankA: bankA, portsA: portsA,
				bankB: bankB, portsB: portsB,
				count: 3,
				portVelocitiesA: &vA,
				portVelocitiesB: &vB
			))
			for k in 0..<3 {
				maxPortVelDiff = max(maxPortVelDiff, abs(vA[Int(portsA[k])] - vB[Int(portsB[k])]))
			}
			let eCur = bankA.energyJoules + bankB.energyJoules
			maxRelDrift = max(maxRelDrift, abs(eCur - eInit) / eInit)
		}
		#expect(maxPortVelDiff < 1.0e-13)
		#expect(maxRelDrift < 1.0e-11)

		// Static scalar unilateral & bristle helpers + Foster-only (modeCount == 0) bank + reset()
		guard let fosterOnly = ModalPortBank(sampleRate: fs, portCount: 1, modeCount: 0, fosterPoleCount: 2) else {
			Issue.record("Failed to create Foster-only ModalPortBank")
			return
		}
		#expect(fosterOnly.setModes(omega: [], sigma: [], portToMode: []))
		#expect(fosterOnly.setFosterPoles(omega: [0.0, 2.0 * .pi * 4000.0], sigma: [1500.0, 600.0], portToPole: [0.6, 0.4]))
		#expect(fosterOnly.setResidualCompliance([1.0e-7]))
		#expect(fosterOnly.setResidualCompliance(nil))

		let dt = fosterOnly.dt
		let g = fosterOnly.mobilityMatrixPointer[0]
		let cp = ModalJunction.UnilateralContactParams(stiffness: 1.0e6, exponent: 1.5, damping: 0.5)
		var pen = 2.0e-5
		var fUni = 0.0, vUni = 0.0
		#expect(ModalJunction.solveUnilateralContact(
			dt: dt, mobilityG: g, freeVelocity: 0.25, params: cp,
			penetration: &pen, outForce: &fUni, outVelocity: &vUni
		))
		#expect(fUni < 0.0)
		#expect(ModalJunction.unilateralPotentialEnergy(params: cp, penetration: pen) > 0.0)

		let bp = ModalJunction.BristleFrictionParams(
			sigma0: 5.0e4, sigma1: 1.0, sigma2: 0.02,
			muStatic: 0.7, muDynamic: 0.3, stribeckVelocity: 0.1
		)
		var z = 0.0, fBr = 0.0, vBr = 0.0
		#expect(ModalJunction.solveBristleFriction(
			dt: dt, mobilityG: g, freeVelocity: 0.0, driveVelocity: 0.3, normalForce: 1.0,
			params: bp, bristleState: &z, outForce: &fBr, outVelocity: &vBr
		))
		#expect(fBr > 0.0 && z < 0.0)

		bankA.reset()
		#expect(bankA.energyJoules == 0.0)
	}
}

//
//  GA+HybridAndClusters.swift
//  MUTE — Hybrid Wave-Modal + Geometrical Room Engine, Coupled Swell-Box Sub-Enclosure & Emitter Clustering
//         1. `GA.HybridRoom3D`: Low-frequency 3D P1 Tetrahedral FEM standing-wave modal solver
//            (`psp_fem_3d_assemble_p1` + `FEM.lowestEigenpairs(..., shift: 1.0)` -> causal LR4 low-pass FIRs
//            on `DSP.MIMOConvolver`) crossed over seamlessly (complementary LR4 allpass) into `GA.MIMORoomProcessor`
//         2. `GA.CoupledSubEnclosure`: 100% RT-safe Swell-Box / Coupled-Volume pre-stage with modulatable louvers
//         3. `GA.EmitterCluster`: 100% RT-safe N-voice -> K-anchor energy-preserving spatial projection
//
import Acoustica
import Darwin
import DSP
import Foundation
import Synchronization
import simd

@inline(__always)
private func allocateHybridAligned<T>(count: Int, as _: T.Type = T.self) -> UnsafeMutablePointer<T>? {
    let bytes = (max(1, count) * MemoryLayout<T>.stride + 63) & ~63
    var raw: UnsafeMutableRawPointer? = nil
    guard Darwin.posix_memalign(&raw, 64, bytes) == 0, let valid = raw else { return nil }
    Darwin.memset(valid, 0, bytes)
    return valid.assumingMemoryBound(to: T.self)
}

@inline(__always)
private func clampPowerOfTwoFIR(_ n: Int) -> Int {
    var v = max(MIMOConvolver.minFIRLength, min(n, MIMOConvolver.maxSupportedFIRLength))
    if (v & (v - 1)) == 0 { return v }
    v -= 1
    v |= v >> 1
    v |= v >> 2
    v |= v >> 4
    v |= v >> 8
    v |= v >> 16
    return min(v + 1, MIMOConvolver.maxSupportedFIRLength)
}

/// Exact 2nd-order Butterworth lowpass & highpass biquad coefficients (`Q = 1 / √2`).
/// Cascading two identical stages yields a 4th-order Linkwitz-Riley (`LR4`, -6 dB at `fc`, 24 dB/oct, exact allpass sum).
@inline(__always)
private func butterworth2Biquads(cutoffHz: Float64, sampleRate: Float64) -> (
    lp: (b0: Float64, b1: Float64, b2: Float64, a1: Float64, a2: Float64),
    hp: (b0: Float64, b1: Float64, b2: Float64, a1: Float64, a2: Float64)
) {
    let fc = min(max(cutoffHz, 5.0), 0.45 * sampleRate)
    let k = Darwin.tan(.pi * fc / sampleRate)
    let k2 = k * k
    let root2K = 2.0.squareRoot() * k
    let norm = 1.0 / (1.0 + root2K + k2)

    let a1 = 2.0 * (k2 - 1.0) * norm
    let a2 = (1.0 - root2K + k2) * norm

    let lpB0 = k2 * norm
    let lpB1 = 2.0 * lpB0
    let lpB2 = lpB0

    let hpB0 = norm
    let hpB1 = -2.0 * norm
    let hpB2 = norm

    return ((lpB0, lpB1, lpB2, a1, a2), (hpB0, hpB1, hpB2, a1, a2))
}

// MARK: - 1. Hybrid Low-Frequency 3D FEM Wave + Mid/High GA Room (`GA.HybridRoom3D`)

extension GA {
    /// 100% RT-safe Hybrid 3D Room Processor uniting exact 3D P1 Tetrahedral FEM room standing-wave modes below
    /// `crossoverHz` (e.g. `120..200 Hz`, essential for 16 Hz 32' Organ Pedal pipes, Timpani, Kick & Bass)
    /// with `GA.MIMORoomProcessor` early specular reflections + diffuse FDN above `crossoverHz`.
    public final class HybridRoom3D: @unchecked Sendable {
        public let sampleRate: Float64
        public let emitterCount: Int
        public let maxReceiverCount: Int
        public let maxLowFIRLength: Int
        public let crossoverHz: Float64

        public let lowConvolver: MIMOConvolver
        public let highRoom: MIMORoomProcessor

        /// Certified positive acoustic standing-wave eigenfrequencies [Hz] from the most recent `prepare(...)`.
        public private(set) var modalFrequenciesHz: Array<Float64> = []
        private let rtSlab: UnsafeMutablePointer<Float64>

        public init?(sampleRate: Float64 = 48_000.0,
                     emitterCount: Int,
                     maxReceiverCount: Int = 16,
                     crossoverHz: Float64 = 160.0,
                     maxLowFIRLength: Int = 16_384,
                     maxDelaySeconds: Float64 = 0.35,
                     crossfadeSeconds: Float64 = 0.05) {
            let firCap = clampPowerOfTwoFIR(maxLowFIRLength)
            let xfadeSamples = max(64, Int(Darwin.round(crossfadeSeconds * sampleRate)))
            guard (1...MIMORoomProcessor.maxEmitters).contains(emitterCount),
                  (1...MIMORoomProcessor.maxReceivers).contains(maxReceiverCount),
                  let low = MIMOConvolver(inputCount: emitterCount,
                                          outputCount: maxReceiverCount,
                                          maxFIRLength: firCap,
                                          crossfadeSamples: xfadeSamples),
                  let high = MIMORoomProcessor(sampleRate: sampleRate,
                                               emitterCount: emitterCount,
                                               maxReceiverCount: maxReceiverCount,
                                               maxDelaySeconds: maxDelaySeconds,
                                               crossfadeSeconds: crossfadeSeconds) else {
                return nil
            }

            let B = MIMOConvolver.partitionLength
            let slabDoubles = 5 + 4 * emitterCount + B * emitterCount
            guard let slab = allocateHybridAligned(count: slabDoubles, as: Float64.self) else {
                return nil
            }

            let (_, hp) = butterworth2Biquads(cutoffHz: crossoverHz, sampleRate: sampleRate)
            slab[0] = hp.b0
            slab[1] = hp.b1
            slab[2] = hp.b2
            slab[3] = hp.a1
            slab[4] = hp.a2

            self.sampleRate = sampleRate
            self.emitterCount = emitterCount
            self.maxReceiverCount = maxReceiverCount
            self.maxLowFIRLength = firCap
            self.crossoverHz = min(max(crossoverHz, 20.0), 0.45 * sampleRate)
            self.lowConvolver = low
            self.highRoom = high
            self.rtSlab = slab
        }

        deinit {
            Darwin.free(rtSlab)
        }

        public func reset() {
            lowConvolver.reset()
            highRoom.reset()
            Darwin.memset(rtSlab.advanced(by: 5), 0, 4 * emitterCount * MemoryLayout<Float64>.stride)
        }

        /// Off-thread: solve 3D tetrahedral room acoustic eigenmodes (`psp_fem_3d_assemble_p1` +
        /// `FEM.lowestEigenpairs(..., shift: 1.0)`), synthesize causal LR4 low-passed modal FIRs into `lowConvolver`,
        /// and stage mid/high early reflections + diffuse FDN into `highRoom`.
        @discardableResult
        public func prepare(
            mesh: Geometry3D.TetrahedralMesh,
            imageSource: GA.ImageSource3D? = nil,
            emitters: Array<GA.Transducer3D>,
            receivers: Array<GA.Transducer3D>,
            obstacles: Array<GA.ObstacleScreen3D> = [],
            medium: GA.Medium = .init(),
            material: (Int) -> GA.Material = { _ in .plaster },
            firLength: Int? = nil,
            maxModes: Int = 96,
            modalFreqMargin: Float64 = 1.45,
            fallbackModalT60: Float64 = 1.8,
            directPath: GA.DirectPathPolicy = .freeField,
            includeFDN: Bool = true,
            fdn: GA.FDN? = nil
        ) -> Bool {
            let nEm = emitters.count
            let nRx = receivers.count
            let nv = mesh.vertexCount
            guard nEm == emitterCount,
                  (1...maxReceiverCount).contains(nRx),
                  nv >= 4,
                  mesh.elementCount >= 1 else {
                return false
            }

            let ism = imageSource ?? GA.ImageSource3D(
                mesh: mesh,
                medium: medium,
                options: .init(maxOrder: 2, includeDirect: true),
                material: material
            )
            let c0 = max(1.0, ism.medium.speedOfSound)
            let rho0 = max(1e-6, ism.medium.airDensity)
            let c0Sq = c0 * c0
            let firLen = min(maxLowFIRLength, clampPowerOfTwoFIR(firLength ?? maxLowFIRLength))

            // 1) Assemble P1 3D volume stiffness & mass via `psp_fem_3d_assemble_p1` and scale stiffness by `c0²`
            //    so `(c0² K) φ_k = ω_k² M φ_k` yields eigenvalues `λ_k = ω_k²` [rad²/s²] directly!
            let raw = Geometry3D.assembleVolumeMatrices(mesh: mesh)
            let csc = femAssembleLowerSymmetricCSC(
                dimension: nv,
                rows: raw.rows,
                cols: raw.cols,
                stiffness: raw.stiffness.map { $0 * c0Sq },
                mass: raw.mass
            )

            let fUpper = min(0.45 * sampleRate, crossoverHz * max(1.05, modalFreqMargin))
            let lambdaMax = (2.0 * .pi * fUpper) * (2.0 * .pi * fUpper)
            let want = min(nv, max(4, maxModes))

            let eig = femWithSparseEigsLock {
                FEM.lowestEigenpairs(
                    dimension: nv,
                    columnStarts: csc.columnStarts,
                    rowIndices: csc.rowIndices,
                    stiffness: csc.stiffness,
                    mass: csc.mass,
                    maxCount: want,
                    lambdaMax: lambdaMax,
                    shift: 1.0
                )
            }
            guard eig.status == .ok, eig.count >= 1 else { return false }

            // 2) Pre-locate emitters and receivers inside the 3D tetrahedral mesh (value + P1 spatial gradient)
            struct ProbeLoc {
                let tetIdx: Int
                let weights: SIMD4<Float64>
                let invJacT: simd_double3x3
                let dir: SIMD3<Float64>
                let polar: Float64
            }
            func makeProbe(_ tr: GA.Transducer3D) -> ProbeLoc? {
                guard let loc = mesh.locate(tr.position) else { return nil }
                let tet = mesh.tetrahedra[loc.element]
                let v0 = mesh.vertices[Int(tet.x)]
                let v1 = mesh.vertices[Int(tet.y)]
                let v2 = mesh.vertices[Int(tet.z)]
                let v3 = mesh.vertices[Int(tet.w)]
                let jMat = simd_double3x3(v1 - v0, v2 - v0, v3 - v0)
                let invJT = abs(simd_determinant(jMat)) > 1e-18 ? jMat.inverse.transpose : simd_double3x3(0.0)
                let dLen = simd.length(tr.direction)
                let uDir = dLen > 1e-12 ? (tr.direction / dLen) : .zero
                return ProbeLoc(tetIdx: loc.element,
                                weights: loc.weights,
                                invJacT: invJT,
                                dir: uDir,
                                polar: min(max(tr.polarPattern, 0.0), 1.0))
            }

            let emProbes = emitters.map(makeProbe)
            let rxProbes = receivers.map(makeProbe)

            func evalMode(_ modeSlice: ArraySlice<Float64>, probe: ProbeLoc?) -> (phi: Float64, dPhi: Float64) {
                guard let pr = probe else { return (0.0, 0.0) }
                let tet = mesh.tetrahedra[pr.tetIdx]
                let base = modeSlice.startIndex
                let f0 = modeSlice[base + Int(tet.x)]
                let f1 = modeSlice[base + Int(tet.y)]
                let f2 = modeSlice[base + Int(tet.z)]
                let f3 = modeSlice[base + Int(tet.w)]
                let val = pr.weights.x * f0 + pr.weights.y * f1 + pr.weights.z * f2 + pr.weights.w * f3
                guard pr.polar > 1e-12 else { return (val, 0.0) }
                let grad = pr.invJacT * SIMD3<Float64>(f1 - f0, f2 - f0, f3 - f0)
                return (val, simd.dot(pr.dir, grad))
            }

            // 3) Derive low-frequency modal T60 from Eyring formula (falling back to `fallbackModalT60` on rigid walls)
            let meanAbsLF = 0.5 * (ism.meanAbsorption[0] + ism.meanAbsorption[1])
            let t60LF: Float64
            if meanAbsLF > 1e-4 {
                let ey = ism.eyringT60
                t60LF = min(max(0.5 * (ey[0] + ey[1]), 0.08), 15.0)
            } else {
                t60LF = max(0.15, fallbackModalT60)
            }
            let sigmaModal = (3.0 * Darwin.log(10.0)) / t60LF

            // 4) Collect standing-wave modes (`f_k >= 1.0 Hz`) and synthesize `[emitterCount * maxReceiverCount * firLen]`
            //    Note: `lowConvolver` was created with `outputCount = maxReceiverCount`, so row stride is `maxReceiverCount`.
            var posFreqs: Array<Float64> = []
            var irBank = Array<Float64>(repeating: 0.0, count: nEm * maxReceiverCount * firLen)
            let scaleBase = (rho0 * c0Sq) / sampleRate
            let dt = 1.0 / sampleRate

            let advanceSec: Float64
            if case .external(let adv) = directPath {
                advanceSec = max(0.0, adv)
            } else {
                advanceSec = 0.0
            }

            for mIdx in 0..<eig.count {
                let lam = eig.eigenvalues[mIdx]
                guard lam > 4.0 * .pi * .pi else { continue } // skip ω_0 ≈ 0 rigid-body constant mode (< 1 Hz)
                let omega = lam.squareRoot()
                let fHz = omega / (2.0 * .pi)
                guard fHz <= fUpper else { continue }
                posFreqs.append(fHz)

                let omegaD = max(1e-3, max(0.0, omega * omega - sigmaModal * sigmaModal).squareRoot())
                let modeVec = eig.eigenvector(mIdx)
                let emVals = emProbes.map { evalMode(modeVec, probe: $0) }
                let rxVals = rxProbes.map { evalMode(modeVec, probe: $0) }

                // Time-stepping recurrence for exp(-σ dt) * exp(i ω_d dt) avoids per-sample sin/cos/exp!
                let rStep = Darwin.exp(-sigmaModal * dt)
                let cosStep = rStep * Darwin.cos(omegaD * dt)
                let sinStep = rStep * Darwin.sin(omegaD * dt)
                let t0 = advanceSec
                let r0 = Darwin.exp(-sigmaModal * t0)
                let cInit = r0 * Darwin.cos(omegaD * t0)
                let sInit = r0 * Darwin.sin(omegaD * t0)

                for z in 0..<nEm {
                    let pEm = emProbes[z]?.polar ?? 0.0
                    let txMono = (1.0 - pEm) * emVals[z].phi
                    let txDip  = pEm * (c0 / max(omega, 1.0)) * emVals[z].dPhi

                    for m in 0..<nRx {
                        let pRx = rxProbes[m]?.polar ?? 0.0
                        let rxMono = (1.0 - pRx) * rxVals[m].phi
                        let rxDip  = pRx * (c0 / max(omega, 1.0)) * rxVals[m].dPhi

                        let sinAmp = scaleBase * (txMono * rxMono + txDip * rxDip) / omegaD
                        let cosAmp = scaleBase * (txMono * rxDip - txDip * rxMono) / max(omega, 1.0)
                        guard abs(sinAmp) > 1e-18 || abs(cosAmp) > 1e-18 else { continue }

                        let rowBase = (z * maxReceiverCount + m) * firLen
                        var cCur = cInit
                        var sCur = sInit
                        for n in 0..<firLen {
                            irBank[rowBase + n] += sinAmp * sCur + cosAmp * cCur
                            let cNext = cCur * cosStep - sCur * sinStep
                            let sNext = sCur * cosStep + cCur * sinStep
                            cCur = cNext
                            sCur = sNext
                        }
                    }
                }
            }
            self.modalFrequenciesHz = posFreqs

            // 5) Apply smooth C1 raised-cosine tail taper over final 12.5% of FIR + exact causal LR4 lowpass at `crossoverHz`
            let (lp, _) = butterworth2Biquads(cutoffHz: crossoverHz, sampleRate: sampleRate)
            let taperLen = max(16, firLen / 8)
            let taperStart = firLen - taperLen

            for z in 0..<nEm {
                for m in 0..<nRx {
                    let rowBase = (z * maxReceiverCount + m) * firLen
                    var z1a = 0.0, z2a = 0.0
                    var z1b = 0.0, z2b = 0.0
                    for n in 0..<firLen {
                        var x = irBank[rowBase + n]
                        if n >= taperStart {
                            let u = Float64(n - taperStart) / Float64(taperLen)
                            x *= 0.5 * (1.0 + Darwin.cos(.pi * u))
                        }
                        // Stage A (Butterworth 2nd-order LP)
                        let ya = lp.b0 * x + z1a
                        z1a = lp.b1 * x - lp.a1 * ya + z2a
                        z2a = lp.b2 * x - lp.a2 * ya
                        // Stage B (Butterworth 2nd-order LP -> LR4 LP)
                        let yb = lp.b0 * ya + z1b
                        z1b = lp.b1 * ya - lp.a1 * yb + z2b
                        z2b = lp.b2 * ya - lp.a2 * yb
                        irBank[rowBase + n] = yb
                    }
                }
            }

            let okLow = lowConvolver.stage(irs: irBank, firLength: firLen)
            let okHigh = highRoom.prepare(imageSource: ism,
                                          emitters: emitters,
                                          receivers: receivers,
                                          obstacles: obstacles,
                                          directPath: directPath,
                                          includeFDN: includeFDN,
                                          fdn: fdn)
            return okLow && okHigh
        }

        /// 100% RT-safe (zero allocations, zero locks, zero Swift Array exclusivity checks):
        /// Render interleaved volume acceleration `acceleration` (`[frames × emitterCount]`, `[m³/s²]`)
        /// into planar `pressure` (`[channels × stride]`, `[Pa]`) across both modal FEM LF and GA mid/high paths.
        public func render(acceleration: UnsafePointer<Float64>,
                           pressure: UnsafeMutablePointer<Float64>,
                           frames: Int,
                           channels: Int,
                           stride: Int,
                           accumulate: Bool = false) {
            guard frames > 0, channels > 0, stride >= frames else { return }

            // 1) Low-frequency 3D FEM modal path (LR4 LP already baked into staged FIRs)
            lowConvolver.process(inputInterleaved: acceleration,
                                 outputPlanar: pressure,
                                 outputChannels: channels,
                                 outputStride: stride,
                                 frames: frames,
                                 accumulate: accumulate)

            // 2) High-frequency GA path: filter interleaved emitters through causal LR4 HP in 64-frame chunks
            let b0 = rtSlab[0], b1 = rtSlab[1], b2 = rtSlab[2], a1 = rtSlab[3], a2 = rtSlab[4]
            let Z = emitterCount
            let B = MIMOConvolver.partitionLength
            let statePtr = rtSlab.advanced(by: 5)
            let hpChunk = statePtr.advanced(by: 4 * Z)

            var offset = 0
            while offset < frames {
                let chunk = min(B, frames - offset)
                let srcBase = acceleration.advanced(by: offset * Z)

                for z in 0..<Z {
                    var z1a = statePtr[4 * z + 0]
                    var z2a = statePtr[4 * z + 1]
                    var z1b = statePtr[4 * z + 2]
                    var z2b = statePtr[4 * z + 3]
                    var pIn = srcBase.advanced(by: z)
                    var pOut = hpChunk.advanced(by: z)

                    for _ in 0..<chunk {
                        let x = pIn.pointee
                        let ya = b0 * x + z1a
                        z1a = b1 * x - a1 * ya + z2a
                        z2a = b2 * x - a2 * ya

                        let yb = b0 * ya + z1b
                        z1b = b1 * ya - a1 * yb + z2b
                        z2b = b2 * ya - a2 * yb

                        pOut.pointee = yb
                        pIn = pIn.advanced(by: Z)
                        pOut = pOut.advanced(by: Z)
                    }

                    statePtr[4 * z + 0] = z1a
                    statePtr[4 * z + 1] = z2a
                    statePtr[4 * z + 2] = z1b
                    statePtr[4 * z + 3] = z2b
                }

                highRoom.render(acceleration: hpChunk,
                                pressure: pressure.advanced(by: offset),
                                frames: chunk,
                                channels: channels,
                                stride: stride,
                                accumulate: true)
                offset += chunk
            }
        }
    }

    // MARK: - 2. Coupled Swell-Box / Stage Sub-Enclosure (`GA.CoupledSubEnclosure`)

    /// 100% RT-safe Coupled Sub-Enclosure pre-stage (Church Organ Swell Box, Orchestra Pit, Coupled Chamber)
    /// with internal diffuse decay `subT60` and lock-free real-time modulatable louver `opening ∈ [0, 1]`.
    public final class CoupledSubEnclosure: @unchecked Sendable {
        private static let lineCount = 8
        private static let primeBaseDelaysSec: [Float64] = [
            0.0073, 0.0097, 0.0127, 0.0157, 0.0191, 0.0229, 0.0269, 0.0313
        ]

        private struct RTSubState {
            var curOpening: Float64
            var lastTargetOpening: Float64
            var stepOpening: Float64
            var slewRemaining: Int
            var writePos: (Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32)
        }

        public let sampleRate: Float64
        public let channelCount: Int
        public let subT60: Float64
        public let closedTransmission: Float64
        public let closedCutoffHz: Float64
        public let openCutoffHz: Float64
        public let diffuseBleed: Float64
        public let slewSamples: Int

        private let targetOpeningBits: Atomic<UInt64>
        private let rtState: UnsafeMutablePointer<RTSubState>
        private let lineLengths: UnsafeMutablePointer<Int32>
        private let delayCapacity: Int
        private let slab: UnsafeMutablePointer<Float64>

        /// Lock-free target louver / shutter opening in `[0.0, 1.0]` (`0.0` = closed, `1.0` = fully open).
        public var opening: Float64 {
            get { Float64(bitPattern: targetOpeningBits.load(ordering: .acquiring)) }
            set {
                let clean = newValue.isFinite ? min(max(newValue, 0.0), 1.0) : 0.0
                targetOpeningBits.store(clean.bitPattern, ordering: .releasing)
            }
        }

        public init?(sampleRate: Float64 = 48_000.0,
                     channelCount: Int,
                     subT60: Float64 = 0.45,
                     initialOpening: Float64 = 1.0,
                     closedTransmission: Float64 = 0.08,
                     closedCutoffHz: Float64 = 260.0,
                     openCutoffHz: Float64 = 18_000.0,
                     diffuseBleed: Float64 = 0.28,
                     slewSeconds: Float64 = 0.008) {
            guard sampleRate > 1000.0, (1...64).contains(channelCount) else { return nil }
            let L = Self.lineCount
            let delays = Self.primeBaseDelaysSec.map { max(5, Int(Darwin.round($0 * sampleRate)) | 1) }
            let cap = (delays.max() ?? 64) + 8

            let totalDoubles = 2 * channelCount + 5 * L + L * cap
            guard let mem = allocateHybridAligned(count: totalDoubles, as: Float64.self),
                  let lenPtr = allocateHybridAligned(count: L, as: Int32.self),
                  let stRaw = Darwin.calloc(1, MemoryLayout<RTSubState>.stride) else {
                return nil
            }

            let initOp = min(max(initialOpening, 0.0), 1.0)
            let st = stRaw.assumingMemoryBound(to: RTSubState.self)
            st.pointee = RTSubState(
                curOpening: initOp,
                lastTargetOpening: initOp,
                stepOpening: 0.0,
                slewRemaining: 0,
                writePos: (0, 0, 0, 0, 0, 0, 0, 0)
            )

            let tLo = max(0.04, subT60)
            let tHi = max(0.025, tLo * 0.45)
            let dampPole = Darwin.exp(-2.0 * .pi * min(2400.0, 0.42 * sampleRate) / sampleRate)
            let coeffBase = mem.advanced(by: 2 * channelCount)
            for i in 0..<L {
                lenPtr[i] = Int32(delays[i])
                let gDC = min(0.9995, Darwin.pow(10.0, -3.0 * Float64(delays[i]) / (sampleRate * tLo)))
                let gHF = min(gDC, Darwin.pow(10.0, -3.0 * Float64(delays[i]) / (sampleRate * tHi)))
                coeffBase[0 * L + i] = 0.5 * (gDC * (1.0 - dampPole) + gHF * (1.0 + dampPole)) // a0
                coeffBase[1 * L + i] = 0.5 * (gDC * (1.0 - dampPole) - gHF * (1.0 + dampPole)) // a1
                coeffBase[2 * L + i] = dampPole
            }

            self.sampleRate = sampleRate
            self.channelCount = channelCount
            self.subT60 = tLo
            self.closedTransmission = min(max(closedTransmission, 0.0), 1.0)
            self.closedCutoffHz = min(max(closedCutoffHz, 40.0), 0.45 * sampleRate)
            self.openCutoffHz = min(max(openCutoffHz, self.closedCutoffHz), 0.48 * sampleRate)
            self.diffuseBleed = max(0.0, diffuseBleed)
            self.slewSamples = max(1, Int(Darwin.round(max(0.0, slewSeconds) * sampleRate)))
            self.targetOpeningBits = Atomic<UInt64>(initOp.bitPattern)
            self.rtState = st
            self.lineLengths = lenPtr
            self.delayCapacity = cap
            self.slab = mem
        }

        deinit {
            Darwin.free(slab)
            Darwin.free(lineLengths)
            Darwin.free(rtState)
        }

        public func reset() {
            let L = Self.lineCount
            Darwin.memset(slab, 0, 2 * channelCount * MemoryLayout<Float64>.stride)
            let coeffBase = slab.advanced(by: 2 * channelCount)
            Darwin.memset(coeffBase.advanced(by: 3 * L), 0, (2 * L + L * delayCapacity) * MemoryLayout<Float64>.stride)
            let op = opening
            rtState.pointee = RTSubState(
                curOpening: op,
                lastTargetOpening: op,
                stepOpening: 0.0,
                slewRemaining: 0,
                writePos: (0, 0, 0, 0, 0, 0, 0, 0)
            )
        }

        /// 100% RT-safe (zero allocations, zero locks, in-place alias-safe): process interleaved `[frames × channelCount]`
        /// volume acceleration through the modulatable swell-box louvers + internal diffuse sub-chamber.
        public func process(inputInterleaved: UnsafePointer<Float64>,
                            outputInterleaved: UnsafeMutablePointer<Float64>,
                            frames: Int) {
            guard frames > 0 else { return }
            let C = channelCount
            let L = Self.lineCount
            let cap = delayCapacity

            let tgt = Float64(bitPattern: targetOpeningBits.load(ordering: .acquiring))
            if tgt != rtState.pointee.lastTargetOpening {
                rtState.pointee.lastTargetOpening = tgt
                rtState.pointee.slewRemaining = slewSamples
                rtState.pointee.stepOpening = (tgt - rtState.pointee.curOpening) / Float64(slewSamples)
            }

            let lpDirect = slab
            let lpBleed = slab.advanced(by: C)
            let coeffBase = slab.advanced(by: 2 * C)
            let a0Ptr = coeffBase
            let a1Ptr = coeffBase.advanced(by: L)
            let pDampPtr = coeffBase.advanced(by: 2 * L)
            let xPrevPtr = coeffBase.advanced(by: 3 * L)
            let yPrevPtr = coeffBase.advanced(by: 4 * L)
            let fdnBufBase = coeffBase.advanced(by: 5 * L)

            let logRatio = Darwin.log(openCutoffHz / max(closedCutoffHz, 1.0))
            let twoPiOverFs = -2.0 * .pi / sampleRate
            let invSqrt8 = (0.125).squareRoot()
            let invSqrtC = 1.0 / Float64(C).squareRoot()

            withUnsafeMutableBytes(of: &rtState.pointee.writePos) { wpRaw in
                let wp = wpRaw.bindMemory(to: Int32.self)
                var mixed: (Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64) = (0, 0, 0, 0, 0, 0, 0, 0)

                withUnsafeMutableBytes(of: &mixed) { mRaw in
                    let mVec = mRaw.bindMemory(to: Float64.self)

                    for f in 0..<frames {
                        if rtState.pointee.slewRemaining > 0 {
                            rtState.pointee.slewRemaining -= 1
                            rtState.pointee.curOpening = (rtState.pointee.slewRemaining == 0)
                                ? rtState.pointee.lastTargetOpening
                                : min(max(rtState.pointee.curOpening + rtState.pointee.stepOpening, 0.0), 1.0)
                        }
                        let alpha = rtState.pointee.curOpening
                        let gDirect = closedTransmission + (1.0 - closedTransmission) * alpha
                        let fc = closedCutoffHz * Darwin.exp(logRatio * alpha)
                        let shutterPole = min(0.9995, Darwin.exp(twoPiOverFs * fc))
                        let oneMinusP = 1.0 - shutterPole

                        // Escape loss: as louvers open, internal chamber energy escapes faster into the main hall
                        let chamberRetention = 1.0 - 0.22 * alpha
                        let gBleed = diffuseBleed * (closedTransmission + (1.0 - closedTransmission) * alpha).squareRoot()

                        // 1) Read & damp internal 8-line sub-chamber FDN
                        for i in 0..<L {
                            let pos = Int(wp[i])
                            let raw = fdnBufBase[i * cap + pos]
                            let filt = chamberRetention * (a0Ptr[i] * raw + a1Ptr[i] * xPrevPtr[i]) + pDampPtr[i] * yPrevPtr[i]
                            xPrevPtr[i] = raw
                            yPrevPtr[i] = filt
                            mVec[i] = filt
                        }

                        // 2) Process channels (in-place safe: read x first, accumulate sub-chamber injection, write y)
                        let frameOff = f * C
                        var monoIn = 0.0
                        for ch in 0..<C {
                            let x = inputInterleaved[frameOff + ch]
                            monoIn += x

                            // Direct shutter-occluded stream
                            let sd = shutterPole * lpDirect[ch] + oneMinusP * x
                            lpDirect[ch] = sd

                            // Decorrelated sub-chamber bleed per channel (Walsh-Hadamard sign row `ch & 7`)
                            var subSum = 0.0
                            let row = ch & 7
                            for i in 0..<L {
                                let sign: Float64 = (((row & i).nonzeroBitCount & 1) == 0) ? 1.0 : -1.0
                                subSum += sign * mVec[i]
                            }
                            let sb = shutterPole * lpBleed[ch] + oneMinusP * (subSum * invSqrt8)
                            lpBleed[ch] = sb

                            outputInterleaved[frameOff + ch] = gDirect * sd + gBleed * sb
                        }

                        // 3) Unitary 8x8 Walsh-Hadamard feedback + input injection
                        for step in [1, 2, 4] {
                            var i = 0
                            while i < 8 {
                                for j in 0..<step {
                                    let a = mVec[i + j]
                                    let b = mVec[i + j + step]
                                    mVec[i + j] = a + b
                                    mVec[i + j + step] = a - b
                                }
                                i += step << 1
                            }
                        }
                        let inj = monoIn * invSqrtC * invSqrt8
                        for i in 0..<L {
                            let pos = Int(wp[i])
                            fdnBufBase[i * cap + pos] = mVec[i] * invSqrt8 + inj * ((i & 1) == 0 ? 1.0 : -1.0)
                            let nextPos = pos + 1
                            wp[i] = Int32(nextPos < Int(lineLengths[i]) ? nextPos : 0)
                        }
                    }
                }
            }
        }

        /// Convenience non-RT array processing (`[frames * channelCount]`).
        public func process(_ inputInterleaved: Array<Float64>, frames: Int) -> Array<Float64> {
            guard frames > 0, inputInterleaved.count >= frames * channelCount else { return [] }
            var out = Array<Float64>(repeating: 0.0, count: frames * channelCount)
            inputInterleaved.withUnsafeBufferPointer { inBuf in
                out.withUnsafeMutableBufferPointer { outBuf in
                    process(inputInterleaved: inBuf.baseAddress.unsafelyUnwrapped,
                            outputInterleaved: outBuf.baseAddress.unsafelyUnwrapped,
                            frames: frames)
                }
            }
            return out
        }
    }

    // MARK: - 3. Multi-Voice Spatial Emitter Clustering (`GA.EmitterCluster`)

    /// 100% RT-safe spatial voice-to-emitter cluster projection mapping `N` individual instrument voices/pipes
    /// (`voicePositions`, e.g. hundreds of Organ pipes across Windchests or multi-piece Drum kit) onto `K`
    /// `GA.Transducer3D` room anchors via inverse-distance / barycentric energy-preserving weights.
    public final class EmitterCluster: @unchecked Sendable {
        public enum WeightNormalization: Sendable, Hashable {
            /// Constant-power / diffuse energy conservation: `Σ_k w_{v,k}² = 1` for every voice `v`.
            case energyPreserving
            /// Coherent monopole sum conservation: `Σ_k w_{v,k} = 1` for every voice `v`.
            case amplitudePreserving
        }

        public let voiceCount: Int
        public let anchorCount: Int
        public let maxAnchorsPerVoice: Int
        public let normalization: WeightNormalization
        public let anchors: Array<GA.Transducer3D>

        private let indicesPtr: UnsafeMutablePointer<Int32>
        private let weightsPtr: UnsafeMutablePointer<Float64>

        /// Deterministically partition `voicePositions` into `K` spatial cluster anchor `Transducer3D`s
        /// via farthest-point initialization + Lloyd K-means refinement.
        public static func makeAnchors(
            from voicePositions: Array<SIMD3<Float64>>,
            count K: Int,
            direction: SIMD3<Float64> = .zero,
            polarPattern: Float64 = 0.0,
            iterations: Int = 12
        ) -> Array<GA.Transducer3D> {
            let kClamped = max(1, min(K, max(1, voicePositions.count)))
            guard !voicePositions.isEmpty else {
                return (0..<kClamped).map { _ in GA.Transducer3D(position: .zero, direction: direction, polarPattern: polarPattern) }
            }
            if voicePositions.count <= kClamped {
                return voicePositions.map { GA.Transducer3D(position: $0, direction: direction, polarPattern: polarPattern) }
            }

            // 1) Deterministic centroid + farthest-point seeding
            let meanPos = voicePositions.reduce(.zero, +) / Float64(voicePositions.count)
            var firstIdx = 0
            var bestD2 = -1.0
            for (i, p) in voicePositions.enumerated() {
                let d2 = simd.length_squared(p - meanPos)
                if d2 > bestD2 { bestD2 = d2; firstIdx = i }
            }
            var centers: Array<SIMD3<Float64>> = [voicePositions[firstIdx]]
            centers.reserveCapacity(kClamped)

            var minDist2 = voicePositions.map { simd.length_squared($0 - centers[0]) }
            while centers.count < kClamped {
                var farthest = 0
                var maxD = -1.0
                for i in 0..<voicePositions.count {
                    if minDist2[i] > maxD {
                        maxD = minDist2[i]
                        farthest = i
                    }
                }
                let nextC = voicePositions[farthest]
                centers.append(nextC)
                for i in 0..<voicePositions.count {
                    let d2 = simd.length_squared(voicePositions[i] - nextC)
                    if d2 < minDist2[i] { minDist2[i] = d2 }
                }
            }

            // 2) Lloyd K-means refinement
            var sums = Array<SIMD3<Float64>>(repeating: .zero, count: kClamped)
            var counts = Array<Int>(repeating: 0, count: kClamped)
            for _ in 0..<max(0, iterations) {
                for k in 0..<kClamped { sums[k] = .zero; counts[k] = 0 }
                for p in voicePositions {
                    var bestK = 0
                    var best = Float64.infinity
                    for k in 0..<kClamped {
                        let d2 = simd.length_squared(p - centers[k])
                        if d2 < best { best = d2; bestK = k }
                    }
                    sums[bestK] += p
                    counts[bestK] += 1
                }
                for k in 0..<kClamped where counts[k] > 0 {
                    centers[k] = sums[k] / Float64(counts[k])
                }
            }

            return centers.map { GA.Transducer3D(position: $0, direction: direction, polarPattern: polarPattern) }
        }

        public init?(voicePositions: Array<SIMD3<Float64>>,
                     anchors: Array<GA.Transducer3D>,
                     maxAnchorsPerVoice: Int = 4,
                     distanceExponent: Float64 = 1.5,
                     normalization: WeightNormalization = .energyPreserving) {
            let nV = voicePositions.count
            let nK = anchors.count
            let stencil = max(1, min(maxAnchorsPerVoice, nK))
            guard nV >= 1, nK >= 1,
                  let idxMem = allocateHybridAligned(count: nV * stencil, as: Int32.self),
                  let wgtMem = allocateHybridAligned(count: nV * stencil, as: Float64.self) else {
                return nil
            }

            let expP = max(0.25, distanceExponent)
            for (v, pos) in voicePositions.enumerated() {
                var dists: Array<(idx: Int, d: Float64)> = []
                dists.reserveCapacity(nK)
                for (k, anc) in anchors.enumerated() {
                    dists.append((k, simd.distance(pos, anc.position)))
                }
                dists.sort {
                    if abs($0.d - $1.d) > 1e-12 { return $0.d < $1.d }
                    return $0.idx < $1.idx
                }

                let base = v * stencil
                if dists[0].d < 1e-9 {
                    idxMem[base] = Int32(dists[0].idx)
                    wgtMem[base] = 1.0
                    for s in 1..<stencil {
                        idxMem[base + s] = Int32(dists[s].idx)
                        wgtMem[base + s] = 0.0
                    }
                } else {
                    var rawW = Array<Float64>(repeating: 0.0, count: stencil)
                    for s in 0..<stencil {
                        idxMem[base + s] = Int32(dists[s].idx)
                        rawW[s] = 1.0 / Darwin.pow(max(dists[s].d, 1e-9), expP)
                    }
                    let denom: Float64
                    switch normalization {
                    case .energyPreserving:
                        denom = max(1e-30, rawW.map { $0 * $0 }.reduce(0.0, +).squareRoot())
                    case .amplitudePreserving:
                        denom = max(1e-30, rawW.reduce(0.0, +))
                    }
                    for s in 0..<stencil {
                        wgtMem[base + s] = rawW[s] / denom
                    }
                }
            }

            self.voiceCount = nV
            self.anchorCount = nK
            self.maxAnchorsPerVoice = stencil
            self.normalization = normalization
            self.anchors = anchors
            self.indicesPtr = idxMem
            self.weightsPtr = wgtMem
        }

        public convenience init?(voicePositions: Array<SIMD3<Float64>>,
                                 anchorCount K: Int,
                                 anchorDirection: SIMD3<Float64> = .zero,
                                 anchorPolarPattern: Float64 = 0.0,
                                 maxAnchorsPerVoice: Int = 4,
                                 distanceExponent: Float64 = 1.5,
                                 normalization: WeightNormalization = .energyPreserving) {
            let genAnchors = Self.makeAnchors(from: voicePositions,
                                              count: K,
                                              direction: anchorDirection,
                                              polarPattern: anchorPolarPattern)
            self.init(voicePositions: voicePositions,
                      anchors: genAnchors,
                      maxAnchorsPerVoice: maxAnchorsPerVoice,
                      distanceExponent: distanceExponent,
                      normalization: normalization)
        }

        deinit {
            Darwin.free(indicesPtr)
            Darwin.free(weightsPtr)
        }

        /// Active `(anchor, weight)` pairs for voice `v`.
        public func weights(forVoice v: Int) -> Array<(anchor: Int, weight: Float64)> {
            guard (0..<voiceCount).contains(v) else { return [] }
            let base = v * maxAnchorsPerVoice
            var out: Array<(anchor: Int, weight: Float64)> = []
            out.reserveCapacity(maxAnchorsPerVoice)
            for s in 0..<maxAnchorsPerVoice {
                let w = weightsPtr[base + s]
                if abs(w) > 0.0 {
                    out.append((Int(indicesPtr[base + s]), w))
                }
            }
            return out
        }

        /// 100% RT-safe (zero allocations, zero locks): project interleaved voice streams `[frames × voiceCount]`
        /// into interleaved anchor volume-acceleration streams `[frames × anchorCount]` ready for `MIMORoomProcessor.render`.
        public func project(voicesInterleaved: UnsafePointer<Float64>,
                            anchorsInterleaved: UnsafeMutablePointer<Float64>,
                            frames: Int,
                            accumulate: Bool = false) {
            guard frames > 0 else { return }
            let N = voiceCount
            let K = anchorCount
            let S = maxAnchorsPerVoice
            if !accumulate {
                Darwin.memset(anchorsInterleaved, 0, frames * K * MemoryLayout<Float64>.stride)
            }
            for f in 0..<frames {
                let inFrame = voicesInterleaved.advanced(by: f * N)
                let outFrame = anchorsInterleaved.advanced(by: f * K)
                for v in 0..<N {
                    let x = inFrame[v]
                    guard x != 0.0 else { continue }
                    let base = v * S
                    for s in 0..<S {
                        let k = Int(indicesPtr[base + s])
                        outFrame[k] = outFrame[k].addingProduct(weightsPtr[base + s], x)
                    }
                }
            }
        }

        /// 100% RT-safe (zero allocations, zero locks): project planar voice streams `[voiceCount × voiceStride]`
        /// into interleaved anchor streams `[frames × anchorCount]`.
        public func project(voicesPlanar: UnsafePointer<Float64>,
                            voiceStride: Int,
                            anchorsInterleaved: UnsafeMutablePointer<Float64>,
                            frames: Int,
                            accumulate: Bool = false) {
            guard frames > 0, voiceStride >= frames else { return }
            let N = voiceCount
            let K = anchorCount
            let S = maxAnchorsPerVoice
            if !accumulate {
                Darwin.memset(anchorsInterleaved, 0, frames * K * MemoryLayout<Float64>.stride)
            }
            for v in 0..<N {
                let srcRow = voicesPlanar.advanced(by: v * voiceStride)
                let base = v * S
                for f in 0..<frames {
                    let x = srcRow[f]
                    guard x != 0.0 else { continue }
                    let outFrame = anchorsInterleaved.advanced(by: f * K)
                    for s in 0..<S {
                        let k = Int(indicesPtr[base + s])
                        outFrame[k] = outFrame[k].addingProduct(weightsPtr[base + s], x)
                    }
                }
            }
        }
    }
}

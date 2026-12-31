//
//  GA+MIMO.swift
//  MUTE — Instrument-Agnostic Z-Emitter × M-Receiver MIMO Geometrical Acoustics Room Engine
//         - Exact SI pressure scaling ρ₀ / (4π r) from volume acceleration [m³/s²] to pressure [Pa]
//         - 3D Emitter & Receiver Polar Directivity (omni .. cardioid)
//         - Octave-band 1-pole shelf filtering on every early reflection tap (`bandGains: SIMD8<Float64>`)
//         - Orthogonal Walsh-Hadamard multi-channel decorrelated FDN tap-out (up to 16ch surround)
//         - Time-origin alignment (`includeDirect`, `advanceSeconds`) with external near-field BEM
//         - Arbitrary 3D movable obstacle / reflector screen meshes (`GA.ObstacleScreen3D`)
//         - Lock-free 4-slot off-thread staging + C1 raised-cosine audio-thread crossfade
//
import Acoustica
import Foundation
import simd

extension GA {
    /// 3D point acoustic emitter or receiver with generalized 1st-order polar directivity pattern:
    /// `G(θ) = (1 - polarPattern) + polarPattern * cos(θ)` for `polarPattern ∈ [0, 1]`:
    /// - `0.0`: omnidirectional
    /// - `0.25`: subcardioid
    /// - `0.5`: cardioid
    /// - `0.634` (`(3 - √3)/2`): supercardioid
    /// - `0.75`: hypercardioid
    /// - `1.0`: bidirectional Figure-8 (Blumlein / Mid-Side)
    public struct Transducer3D: Sendable, Hashable {
        /// Exact classical supercardioid pattern weight `(3 - √3) / 2 ≈ 0.6339745962155614`.
        public static let supercardioidPolarPattern: Float64 = (3.0 - 3.0.squareRoot()) * 0.5

        public var position: SIMD3<Float64>
        public var direction: SIMD3<Float64>
        public var polarPattern: Float64

        /// Backward-compatible `[0, 1]` omni-to-cardioid weight (`cardioid = min(1, 2 * polarPattern)`).
        @inlinable
        public var cardioid: Float64 {
            get { min(1.0, polarPattern * 2.0) }
            set { polarPattern = 0.5 * min(max(newValue, 0.0), 1.0) }
        }

        public init(position: SIMD3<Float64>,
                    direction: SIMD3<Float64> = .zero,
                    cardioid: Float64 = 0.0) {
            self.position = position
            self.direction = direction
            self.polarPattern = 0.5 * min(max(cardioid, 0.0), 1.0)
        }

        public init(position: SIMD3<Float64>,
                    direction: SIMD3<Float64> = .zero,
                    polarPattern: Float64) {
            self.position = position
            self.direction = direction
            self.polarPattern = min(max(polarPattern, 0.0), 1.0)
        }

        @inlinable
        public static func omni(position: SIMD3<Float64>, direction: SIMD3<Float64> = .zero) -> Self {
            Self(position: position, direction: direction, polarPattern: 0.0)
        }

        @inlinable
        public static func subcardioid(position: SIMD3<Float64>, direction: SIMD3<Float64>) -> Self {
            Self(position: position, direction: direction, polarPattern: 0.25)
        }

        @inlinable
        public static func cardioid(position: SIMD3<Float64>, direction: SIMD3<Float64>) -> Self {
            Self(position: position, direction: direction, polarPattern: 0.5)
        }

        @inlinable
        public static func supercardioid(position: SIMD3<Float64>, direction: SIMD3<Float64>) -> Self {
            Self(position: position, direction: direction, polarPattern: Self.supercardioidPolarPattern)
        }

        @inlinable
        public static func hypercardioid(position: SIMD3<Float64>, direction: SIMD3<Float64>) -> Self {
            Self(position: position, direction: direction, polarPattern: 0.75)
        }

        @inlinable
        public static func figure8(position: SIMD3<Float64>, direction: SIMD3<Float64>) -> Self {
            Self(position: position, direction: direction, polarPattern: 1.0)
        }

        /// Evaluate polar gain along unit/non-unit ray `ray` pointing away from transducer.
        @inlinable
        public func gain(along ray: SIMD3<Float64>) -> Float64 {
            let p = min(max(polarPattern, 0.0), 1.0)
            guard p > 1e-12 else { return 1.0 }
            let d2 = simd.length_squared(direction) * simd.length_squared(ray)
            guard d2 > 1e-24 else { return 1.0 - p }
            let cosTheta = min(max(simd.dot(direction, ray) / d2.squareRoot(), -1.0), 1.0)
            return (1.0 - p) + p * cosTheta
        }

        /// Exact isotropic diffuse-field RMS pickup factor `sqrt((1/(4π)) ∫_{S²} G(θ)² dΩ) = sqrt((1 - p)² + p²/3)`.
        @inlinable
        public var diffuseFieldGain: Float64 {
            let p = min(max(polarPattern, 0.0), 1.0)
            let om = 1.0 - p
            return (om * om + (p * p) / 3.0).squareRoot()
        }
    }

    /// Arbitrary 3D movable near-field obstacle / reflector screen mesh inside a room
    /// (e.g., open lid, diffuser panel, acoustic gobo, louver slats).
    /// Triangle outward normals `+n` point toward the outer/shadow side; `-n` is the inner reflective face.
    public struct ObstacleScreen3D: Sendable {
        public var mesh: Geometry3D.Mesh
        /// Specular reflection amplitude on inner face (`-n`) in `[0, 1.2]`.
        public var reflectivity: Float64
        /// Pressure transmission past an occluded ray in `[0, 1]` (`0` = opaque, `1` = transparent).
        public var transmission: Float64

        public init(mesh: Geometry3D.Mesh,
                    reflectivity: Float64 = 0.88,
                    transmission: Float64 = 0.18) {
            self.mesh = mesh
            self.reflectivity = min(max(reflectivity, 0.0), 1.2)
            self.transmission = min(max(transmission, 0.0), 1.0)
        }
    }

    /// Time-origin & direct-path sharing policy between `GA.MIMORoomProcessor` and an external near-field BEM.
    public enum DirectPathPolicy: Sendable, Hashable {
        /// GA renders the direct path `ρ₀ / (4π r)` with zero phase advance.
        case freeField
        /// External near-field solver (e.g. `BEM.OpenScreenConvolver`) owns the direct path + near-field diffraction;
        /// GA omits the direct path and subtracts `advanceSeconds` from all early reflection and FDN delays.
        case external(advanceSeconds: Float64)
    }

    /// RT-safe lock-free 4-slot `Z`-Emitter × `M`-Receiver MIMO geometrical room processor.
    /// Allocate once; stage new room/microphone/obstacle scenes on any serial background thread via `prepare(...)`;
    /// call `render(...)` on the real-time audio thread with zero allocations, zero locks, and clickless crossfade.
    public final class MIMORoomProcessor: @unchecked Sendable {
        public static let maxEmitters = Int(PSP_GA_MIMO_MAX_EMITTERS)
        public static let maxReceivers = Int(PSP_GA_MIMO_MAX_RECEIVERS)

        public let sampleRate: Float64
        public let emitterCount: Int
        public let maxReceiverCount: Int
        private let handle: OpaquePointer

        /// Underlying C `PSPGAMIMORoom` handle for external lock-free staging or C-kernel audio rendering.
        public var rawHandle: OpaquePointer { handle }

        public init?(sampleRate: Float64 = 48_000.0,
                     emitterCount: Int,
                     maxReceiverCount: Int = 16,
                     maxDelaySeconds: Float64 = 1.0,
                     crossfadeSeconds: Float64 = 0.05) {
            guard (1...Self.maxEmitters).contains(emitterCount),
                  (1...Self.maxReceivers).contains(maxReceiverCount),
                  let ptr = psp_ga_mimo_create(sampleRate,
                                               Int32(emitterCount),
                                               Int32(maxReceiverCount),
                                               maxDelaySeconds,
                                               Int32(max(1, Int(round(crossfadeSeconds * sampleRate))))) else {
                return nil
            }
            self.sampleRate = sampleRate
            self.emitterCount = emitterCount
            self.maxReceiverCount = maxReceiverCount
            self.handle = ptr
        }

        deinit {
            psp_ga_mimo_destroy(handle)
        }

        public func reset() {
            psp_ga_mimo_reset(handle)
        }

        /// Off-thread: trace early reflections (with 8-band shelf filtering, 3D polar directivity,
        /// optional near-field 3D obstacle/screen occlusion + inner specular reflections, optional GPU BVH
        /// ray-traced echogram late-tail FDN calibration, and shared `advanceSeconds`) and stage into `self.handle`.
        @discardableResult
        public func prepare(imageSource: GA.ImageSource3D,
                            emitters: Array<Transducer3D>,
                            receivers: Array<Transducer3D>,
                            obstacles: Array<ObstacleScreen3D> = [],
                            rayTraceEchograms: Array<GA.Echogram>? = nil,
                            directPath: DirectPathPolicy = .freeField,
                            includeFDN: Bool = true,
                            fdn: GA.FDN? = nil,
                            shelfCrossoverHz: Float64 = 1800.0) -> Bool {
            Self.stage(into: handle,
                       sampleRate: sampleRate,
                       emitterCount: emitterCount,
                       maxReceiverCount: maxReceiverCount,
                       imageSource: imageSource,
                       emitters: emitters,
                       receivers: receivers,
                       obstacles: obstacles,
                       rayTraceEchograms: rayTraceEchograms,
                       directPath: directPath,
                       includeFDN: includeFDN,
                       fdn: fdn,
                       shelfCrossoverHz: shelfCrossoverHz)
        }

        /// Off-thread static scene staging into any valid `PSPGAMIMORoom *` (`OpaquePointer`) handle.
        @discardableResult
        public static func stage(into roomHandle: OpaquePointer,
                                 sampleRate: Float64,
                                 emitterCount: Int,
                                 maxReceiverCount: Int,
                                 imageSource: GA.ImageSource3D,
                                 emitters: Array<Transducer3D>,
                                 receivers: Array<Transducer3D>,
                                 obstacles: Array<ObstacleScreen3D> = [],
                                 rayTraceEchograms: Array<GA.Echogram>? = nil,
                                 directPath: DirectPathPolicy = .freeField,
                                 includeFDN: Bool = true,
                                 fdn: GA.FDN? = nil,
                                 shelfCrossoverHz: Float64 = 1800.0) -> Bool {
            guard sampleRate > 0.0,
                  (1...Self.maxEmitters).contains(emitterCount),
                  (1...Self.maxReceivers).contains(maxReceiverCount),
                  emitters.count == emitterCount,
                  (1...maxReceiverCount).contains(receivers.count) else {
                return false
            }

            let c0 = max(1.0, imageSource.medium.speedOfSound)
            let rho0 = max(1e-6, imageSource.medium.airDensity)
            let mAir = imageSource.medium.airAbsorption.energyNpPerMeter
            let includeDirect: Bool
            let advanceSec: Float64
            switch directPath {
            case .freeField:
                includeDirect = true
                advanceSec = 0.0
            case .external(let adv):
                includeDirect = false
                advanceSec = max(0.0, adv)
            }

            // Pre-extract obstacle triangle data & cluster each obstacle's coplanar faces into reflector groups
            struct ObsTri {
                let v0: SIMD3<Float64>
                let v1: SIMD3<Float64>
                let v2: SIMD3<Float64>
                let normal: SIMD3<Float64> // +n outer shadow face, -n inner reflective face
            }
            struct ObsReflectorGroup {
                let id: Int
                let point: SIMD3<Float64>
                let normal: SIMD3<Float64>
                let reflectivity: Float64
                let transmission: Float64
                var triangles: Array<ObsTri>
            }
            var obsGroups: Array<ObsReflectorGroup> = []
            for obs in obstacles {
                var localGroups: Array<ObsReflectorGroup> = []
                for tri in obs.mesh.triangles {
                    let cr = simd.cross(tri.v1 - tri.v0, tri.v2 - tri.v0)
                    let len = simd.length(cr)
                    guard len > 1e-12 else { continue }
                    let n = cr / len
                    let ot = ObsTri(v0: tri.v0, v1: tri.v1, v2: tri.v2, normal: n)
                    if let existing = localGroups.firstIndex(where: { g in
                        simd.dot(g.normal, n) > 0.999
                            && abs(simd.dot(g.normal, tri.v0 - g.point)) < 1e-4
                    }) {
                        localGroups[existing].triangles.append(ot)
                    } else {
                        let gid = obsGroups.count + localGroups.count
                        localGroups.append(ObsReflectorGroup(id: gid,
                                                             point: tri.v0,
                                                             normal: n,
                                                             reflectivity: obs.reflectivity,
                                                             transmission: obs.transmission,
                                                             triangles: [ot]))
                    }
                }
                obsGroups.append(contentsOf: localGroups)
            }

            func rayTriHit(_ o: SIMD3<Float64>, _ dir: SIMD3<Float64>, _ t: ObsTri) -> Float64? {
                let e1 = t.v1 - t.v0
                let e2 = t.v2 - t.v0
                let p = simd.cross(dir, e2)
                let det = simd.dot(e1, p)
                guard abs(det) > 1e-12 else { return nil }
                let invDet = 1.0 / det
                let s = o - t.v0
                let u = simd.dot(s, p) * invDet
                guard u >= -1e-6 && u <= 1.0 + 1e-6 else { return nil }
                let q = simd.cross(s, e1)
                let v = simd.dot(dir, q) * invDet
                guard v >= -1e-6 && (u + v) <= 1.0 + 1e-6 else { return nil }
                return simd.dot(e2, q) * invDet
            }

            func segmentTransmission(_ a: SIMD3<Float64>, _ b: SIMD3<Float64>, ignoreGroup: Int = -1) -> Float64 {
                guard !obsGroups.isEmpty else { return 1.0 }
                let ab = b - a
                var trans = 1.0
                for g in obsGroups where g.id != ignoreGroup {
                    for tri in g.triangles {
                        if let t = rayTriHit(a, ab, tri), t > 1e-3 && t < 1.0 - 1e-3 {
                            trans *= g.transmission
                            break
                        }
                    }
                    if trans <= 1e-12 { return 0.0 }
                }
                return trans
            }

            let shelfPole = exp(-2.0 * .pi * min(max(shelfCrossoverHz, 100.0), 0.45 * sampleRate) / sampleRate)

            func makeShelfTap(emitter z: Int,
                              receiver m: Int,
                              delaySec: Float64,
                              bandGains: SIMD8<Float64>,
                              scalarScale: Float64) -> PSPGAMIMOTap? {
                let gDC = ((bandGains[0] + bandGains[1] + bandGains[2]) / 3.0) * scalarScale
                let gHF = ((bandGains[5] + bandGains[6] + bandGains[7]) / 3.0) * scalarScale
                guard abs(gDC) > 1e-12 || abs(gHF) > 1e-12 else { return nil }

                let delaySamples = max(1.0, (delaySec - advanceSec) * sampleRate)
                let base = floor(delaySamples)
                let u = delaySamples - base
                let w0 = -u * (u - 1.0) * (u - 2.0) / 6.0
                let w1 =  (u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0
                let w2 = -(u + 1.0) * u * (u - 2.0) / 2.0
                let w3 =  (u + 1.0) * u * (u - 1.0) / 6.0
                return PSPGAMIMOTap(emitter: Int32(z),
                                    receiver: Int32(m),
                                    delay: Int32(base),
                                    w: (w0, w1, w2, w3),
                                    g_dc: gDC,
                                    g_hf: gHF,
                                    pole: shelfPole)
            }

            // 1) Trace early reflections for every (emitter z, receiver m) pair
            let maxTapsPerPair = Int(PSP_GA_MIMO_MAX_TAPS_PAIR)
            var allTaps: Array<PSPGAMIMOTap> = []
            for (z, em) in emitters.enumerated() {
                for (m, rx) in receivers.enumerated() {
                    var pairTaps: Array<PSPGAMIMOTap> = []
                    let paths = imageSource.tracePaths(source: em.position, receiver: rx.position)
                    for path in paths {
                        if path.order == 0 && !includeDirect { continue }

                        // Polar directivity on receiver (`arrivalDirection` points from receiver toward apparent source)
                        // and exact departure directivity from real emitter toward first bounce point!
                        let rxGain = rx.gain(along: path.arrivalDirection)
                        let txGain = em.gain(along: path.departureDirection)

                        // Obstacle occlusion along actual departure & arrival rays (bounded by distance to first/last room wall)
                        let occ: Float64
                        if obsGroups.isEmpty {
                            occ = 1.0
                        } else if path.order == 0 {
                            occ = segmentTransmission(em.position, rx.position)
                        } else {
                            let depLen = min(
                                path.distance,
                                imageSource.firstBoundaryDistance(from: em.position, direction: path.departureDirection)
                                    ?? (0.5 * path.distance)
                            )
                            let arrLen = min(
                                path.distance,
                                imageSource.firstBoundaryDistance(from: rx.position, direction: path.arrivalDirection)
                                    ?? (0.5 * path.distance)
                            )
                            let depEnd = em.position + path.departureDirection * depLen
                            let arrEnd = rx.position + path.arrivalDirection * arrLen
                            occ = segmentTransmission(em.position, depEnd) * segmentTransmission(rx.position, arrEnd)
                        }
                        guard occ > 1e-12 else { continue }

                        // Physical SI pressure scale: ρ₀ * (bandGains already includes 1 / (4π r) & air absorption)
                        let scale = rho0 * rxGain * txGain * occ
                        if let tap = makeShelfTap(emitter: z, receiver: m,
                                                  delaySec: path.delaySeconds,
                                                  bandGains: path.bandGains,
                                                  scalarScale: scale) {
                            pairTaps.append(tap)
                        }
                    }

                    // Specular inner-face screen reflection per coplanar reflector group
                    // (supports multi-slat Venetian louvers, organ swell boxes, bi-fold lids, and gobo arrays!)
                    if !obsGroups.isEmpty {
                        for group in obsGroups where group.reflectivity > 1e-4 {
                            let pPlane = group.point
                            let nPlane = group.normal
                            let hSrc = simd.dot(em.position - pPlane, nPlane)
                            guard hSrc < -0.005 else { continue } // Emitter must be on inner (-n) reflective side

                            let mirroredSrc = em.position - (2.0 * hSrc) * nPlane
                            let mirroredDir = em.direction - (2.0 * simd.dot(em.direction, nPlane)) * nPlane
                            let mirroredEm = Transducer3D(position: mirroredSrc,
                                                          direction: mirroredDir,
                                                          polarPattern: em.polarPattern)

                            func groupHitPoint(_ target: SIMD3<Float64>) -> SIMD3<Float64>? {
                                let d = target - mirroredSrc
                                for ot in group.triangles {
                                    if let t = rayTriHit(mirroredSrc, d, ot), t > 1e-4 && t < 1.0 - 1e-4 {
                                        return mirroredSrc + t * d
                                    }
                                }
                                return nil
                            }

                            // (a) Direct inner-screen reflection (only if includeDirect == true; when external BEM owns it, skip)
                            if includeDirect,
                               simd.dot(rx.position - pPlane, nPlane) < -0.005,
                               let hitPt = groupHitPoint(rx.position) {
                                let interOcc = segmentTransmission(em.position, hitPt, ignoreGroup: group.id)
                                    * segmentTransmission(hitPt, rx.position, ignoreGroup: group.id)
                                if interOcc > 1e-9 {
                                    let diff = mirroredSrc - rx.position
                                    let dist = max(1e-3, simd.length(diff))
                                    let arrDir = diff / dist
                                    let spread = 1.0 / (4.0 * .pi * dist)
                                    var bg = SIMD8<Float64>(repeating: group.reflectivity * spread)
                                    for b in 0..<8 { bg[b] *= exp(-0.5 * mAir[b] * dist) }
                                    let scale = rho0 * interOcc * rx.gain(along: arrDir) * mirroredEm.gain(along: -arrDir)
                                    if let tap = makeShelfTap(emitter: z, receiver: m,
                                                              delaySec: dist / c0,
                                                              bandGains: bg,
                                                              scalarScale: scale) {
                                        pairTaps.append(tap)
                                    }
                                }
                            }

                            // (b) Coupled emitter -> inner screen group -> 1st-order room walls -> receiver
                            if imageSource.options.maxOrder >= 1 {
                                let coupledPaths = imageSource.tracePaths(source: mirroredSrc, receiver: rx.position)
                                for cp in coupledPaths where cp.order == 1 {
                                    let imgVec = cp.imagePosition - mirroredSrc
                                    let imgVecLen = simd.length(imgVec)
                                    guard imgVecLen > 1e-9 else { continue }
                                    let nWall = imgVec / imgVecLen
                                    let pWall = 0.5 * (mirroredSrc + cp.imagePosition)
                                    let denom = simd.dot(cp.departureDirection, nWall)
                                    guard denom > 1e-9 else { continue }
                                    let dWall = simd.dot(pWall - mirroredSrc, nWall) / denom
                                    guard dWall > 1e-4 && dWall < cp.distance else { continue }
                                    let wallHit = mirroredSrc + dWall * cp.departureDirection

                                    if simd.dot(wallHit - pPlane, nPlane) < -1e-4,
                                       let screenHit = groupHitPoint(wallHit) {
                                        let interOcc = segmentTransmission(em.position, screenHit, ignoreGroup: group.id)
                                            * segmentTransmission(screenHit, wallHit, ignoreGroup: group.id)
                                            * segmentTransmission(wallHit, rx.position)
                                        guard interOcc > 1e-9 else { continue }
                                        let scale = rho0 * group.reflectivity * interOcc
                                            * rx.gain(along: cp.arrivalDirection)
                                            * mirroredEm.gain(along: cp.departureDirection)
                                        if let tap = makeShelfTap(emitter: z, receiver: m,
                                                                  delaySec: cp.delaySeconds,
                                                                  bandGains: cp.bandGains,
                                                                  scalarScale: scale) {
                                            pairTaps.append(tap)
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if pairTaps.count > maxTapsPerPair {
                        pairTaps.sort { max(abs($0.g_dc), abs($0.g_hf)) > max(abs($1.g_dc), abs($1.g_hf)) }
                        pairTaps.removeSubrange(maxTapsPerPair..<pairTaps.count)
                        pairTaps.sort { $0.delay < $1.delay }
                    }
                    allTaps.append(contentsOf: pairTaps)
                }
            }

            // 2) Configure calibrated 16-line MIMO FDN with staggered physical ray-to-wall injection & recirculation-safe diffuse taps
            let fdnModel = fdn ?? imageSource.makeFDN(sampleRate: sampleRate, lineCount: 16)
            let rawPredelaySec = fdnModel.predelaySeconds
            let lineCount = fdnModel.lineCount

            var cFDN = PSPGAMIMOFDNConfig()
            cFDN.line_count = Int32(lineCount)
            cFDN.use_hadamard = (fdnModel.matrix == .hadamard)
            cFDN.enable_fdn = includeFDN

            let fcDamp = min(max(fdnModel.dampingCrossoverHz, 50.0), 0.45 * sampleRate)
            let fdnPole = exp(-2.0 * .pi * fcDamp / sampleRate)

            // 16 quasi-uniform Fibonacci sphere directions for physical emitter-to-FDN injection
            let fibDirs: Array<SIMD3<Float64>> = (0..<lineCount).map { k in
                let z = 1.0 - (2.0 * Float64(k) + 1.0) / Float64(lineCount)
                let r = sqrt(max(0.0, 1.0 - z * z))
                let phi = Float64(k) * 2.39996322972865332 // golden angle
                return SIMD3(r * cos(phi), r * sin(phi), z)
            }

            let invSqrtL = 1.0 / sqrt(Float64(lineCount))
            let alphaMean = min(
                max((imageSource.meanAbsorption[2] + imageSource.meanAbsorption[3] + imageSource.meanAbsorption[4]) / 3.0, 0.03),
                0.98
            )
            let mAirMid = mAir[3]
            let fallbackDist = (4.0 * imageSource.volume) / max(imageSource.surfaceArea, 1.0)
            let maxDelaySamples = max(1, Int(psp_ga_mimo_max_delay_samples(roomHandle)))

            var meanG2 = 0.0
            withUnsafeMutableBytes(of: &cFDN.lengths) { lBytes in
                withUnsafeMutableBytes(of: &cFDN.g_dc) { dcBytes in
                    withUnsafeMutableBytes(of: &cFDN.g_hf) { hfBytes in
                        withUnsafeMutableBytes(of: &cFDN.pole) { pBytes in
                            let lBuf = lBytes.bindMemory(to: Int32.self)
                            let dcBuf = dcBytes.bindMemory(to: Double.self)
                            let hfBuf = hfBytes.bindMemory(to: Double.self)
                            let pBuf = pBytes.bindMemory(to: Double.self)
                            for i in 0..<lineCount {
                                let len = max(4, fdnModel.delayLengths[i])
                                lBuf[i] = Int32(len)
                                let gDC = pow(10.0, -3.0 * Float64(len) / max(sampleRate * fdnModel.t60Low, 1.0))
                                let gHF = pow(10.0, -3.0 * Float64(len) / max(sampleRate * fdnModel.t60High, 1.0))
                                let clampedDC = min(max(gDC, 0.0), 0.999999)
                                dcBuf[i] = clampedDC
                                hfBuf[i] = min(max(gHF, 0.0), clampedDC)
                                pBuf[i] = fdnPole
                                meanG2 += clampedDC * clampedDC
                            }
                        }
                    }
                }
            }
            meanG2 /= Float64(max(1, lineCount))

            withUnsafeMutableBytes(of: &cFDN.inject_delay) { idBytes in
                withUnsafeMutableBytes(of: &cFDN.inject_gain) { igBytes in
                    let idBuf = idBytes.bindMemory(to: Int32.self)
                    let igBuf = igBytes.bindMemory(to: Double.self)
                    let strideL = Int(PSP_GA_FDN_MAX_LINES)
                    let wallRefl = (1.0 - alphaMean).squareRoot()
                    for (z, em) in emitters.enumerated() {
                        for k in 0..<lineCount {
                            let dir = fibDirs[k]
                            let dWall = imageSource.firstBoundaryDistance(from: em.position, direction: dir) ?? fallbackDist
                            var screenW = 1.0
                            if !obsGroups.isEmpty {
                                // Weight directional FDN injection by near-field obstacle occlusion / reflection
                                let probeEnd = em.position + dir * min(2.0, dWall)
                                let trans = segmentTransmission(em.position, probeEnd)
                                screenW = max(trans, obstacles.map(\.reflectivity).max() ?? trans)
                            }
                            let dSamp = min(maxDelaySamples, max(1, Int(round((dWall / c0 - advanceSec) * sampleRate))))
                            idBuf[z * strideL + k] = Int32(dSamp)
                            igBuf[z * strideL + k] = invSqrtL * em.gain(along: dir) * screenW * wallRefl * exp(-0.5 * mAirMid * dWall)
                        }
                    }
                }
            }

            // Optional per-receiver late-tail FDN modulation from Metal 4 BVH `GA.RayTrace3D` echograms
            var tailModulation = Array<Float64>(repeating: 1.0, count: receivers.count)
            if let echos = rayTraceEchograms, echos.count == receivers.count, !echos.isEmpty {
                var tailEnergies = Array<Float64>(repeating: 0.0, count: receivers.count)
                let tailStartSec = max(0.020, rawPredelaySec)
                for (ch, echo) in echos.enumerated() where !echo.bins.isEmpty {
                    let dtBin = max(echo.binDuration, 1e-6)
                    let startBin = min(max(0, echo.bins.count / 2), max(1, Int(floor(tailStartSec / dtBin))))
                    var sumE = 0.0
                    for bIdx in startBin..<echo.bins.count {
                        let v = echo.bins[bIdx]
                        for band in 0..<8 where v[band].isFinite && v[band] > 0.0 {
                            sumE += v[band]
                        }
                    }
                    tailEnergies[ch] = sumE / 8.0
                }
                let meanTail = tailEnergies.reduce(0.0, +) / Float64(receivers.count)
                if meanTail > 1e-30 {
                    for ch in 0..<receivers.count {
                        let ampRatio = min((tailEnergies[ch] / meanTail).squareRoot(), 2.5)
                        tailModulation[ch] = 0.20 + 0.80 * ampRatio
                    }
                }
            }

            withUnsafeMutableBytes(of: &cFDN.output_gain) { ogBytes in
                let ogBuf = ogBytes.bindMemory(to: Double.self)
                let strideL = Int(PSP_GA_FDN_MAX_LINES)
                // Exact 3D scalar Green's function `1 / (4π)` monopole-to-diffuse normalization + Sabine wall factor
                // `sqrt((1 - alphaMean) / S)` + `[15 ms, 72 ms]` mean-free-path clamping compensation `mfpClampComp`
                // + `sqrt(0.5 * L / sumSq)` tap normalization (`lineCount`-invariant across `L in {4, 8, 16}`).
                let invFourPi = 1.0 / (4.0 * .pi)
                let sabineWallFactor = ((1.0 - alphaMean) / max(imageSource.surfaceArea, 1.0)).squareRoot()
                let mfpPhysSec = fallbackDist / c0
                let gPhys = min(max(pow(10.0, -3.0 * mfpPhysSec / max(fdnModel.t60Low, 1e-3)), 0.0), 0.999999)
                let mfpClampComp = (max(1.0 - meanG2, 1e-6) / max(1.0 - gPhys * gPhys, 1e-6)).squareRoot()
                for (ch, rx) in receivers.enumerated() {
                    let diffGain = invFourPi * rho0 * rx.diffuseFieldGain * tailModulation[ch] * sabineWallFactor * mfpClampComp
                    let basePh = 0.71 + simd.dot(rx.position, SIMD3<Float64>(1.7, 2.1, 0.8))
                    var rawWeights = Array<Float64>(repeating: 0.0, count: lineCount)
                    var sumSq = 0.0
                    for k in 0..<lineCount {
                        let kd = Float64(k)
                        let w = sin((kd + 1.0) * basePh + 0.37 * kd * kd)
                        rawWeights[k] = w
                        sumSq += w * w
                    }
                    let norm = sumSq > 1e-12 ? ((0.5 * Float64(lineCount)) / sumSq).squareRoot() : 1.0
                    let scale = diffGain * norm
                    for k in 0..<lineCount {
                        ogBuf[ch * strideL + k] = scale * rawWeights[k]
                    }
                }
            }

            return allTaps.withUnsafeBufferPointer { tapBuf in
                psp_ga_mimo_stage(roomHandle,
                                  Int32(receivers.count),
                                  &cFDN,
                                  tapBuf.baseAddress,
                                  Int32(allTaps.count))
            }
        }

        /// RT-safe (zero allocations, zero locks): render `frames` samples from interleaved volume acceleration
        /// `acceleration` (`[frames × emitterCount]`, `[m³/s²]`) into planar `pressure` (`[channels × stride]`, `[Pa]`).
        public func render(acceleration: UnsafePointer<Float64>,
                           pressure: UnsafeMutablePointer<Float64>,
                           frames: Int,
                           channels: Int,
                           stride: Int,
                           accumulate: Bool = true) {
            guard frames > 0, channels > 0, stride >= frames else { return }
            psp_ga_mimo_render(handle,
                               acceleration,
                               pressure,
                               Int32(stride),
                               Int32(channels),
                               Int32(frames),
                               accumulate)
        }
    }
}

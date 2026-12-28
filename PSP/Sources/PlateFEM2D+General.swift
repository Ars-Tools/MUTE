//
//  PlateFEM2D+General.swift
//  MUTE — Arbitrary-Planform 2-Port Orthotropic C1 Hermite Plate FEM (`FEM.GeneralPlate2D`)
//         + Passive 2-Port Foster Above-Band Continuum (`FEM.PlateContinuum`)
//         Supports arbitrary 2D polygons/callbacks, oblique boundary normal-slope folding,
//         discrete 1D scalloped ribs & curved/torsional bridges, 2-port reciprocal pin coupling,
//         Rayleigh fluid loading, GPU surface mode-shape grids, and passive Foster continuation.
//
import Acoustica
import Darwin
import Foundation
import simd

@_exported import struct Acoustica.PSPPlateParamsSI
@_exported import struct Acoustica.PSPPlateZoneBounds
@_exported import struct Acoustica.PSPPlateFEM

extension FEM {
    /// 2D plate planform specification (pure geometry; completely instrument-agnostic).
    public enum PlatePlanform: Sendable {
        /// Axis-aligned rectangle `[0, width] × [0, length]` [m].
        case rectangle(width: Float64, length: Float64)
        /// Arbitrary closed 2D polygon defined by counter-clockwise vertices `[SIMD2<Float64>]` inside `[0, width] × [0, length]` [m].
        case polygon(width: Float64, length: Float64, vertices: Array<SIMD2<Float64>>)
        /// Arbitrary domain membership predicate `(SIMD2<Float64>) -> Bool` inside `[0, width] × [0, length]` [m].
        case custom(width: Float64, length: Float64, contains: @Sendable (SIMD2<Float64>) -> Bool)

        public var boundingSize: SIMD2<Float64> {
            switch self {
            case .rectangle(let w, let l), .polygon(let w, let l, _), .custom(let w, let l, _):
                return SIMD2(w, l)
            }
        }

        public func contains(_ point: SIMD2<Float64>) -> Bool {
            switch self {
            case .rectangle(let w, let l):
                return point.x > 0 && point.x < w && point.y > 0 && point.y < l
            case .polygon(_, _, let verts):
                return Self.pointInPolygon(point, vertices: verts)
            case .custom(_, _, let fn):
                return fn(point)
            }
        }

        private static func pointInPolygon(_ p: SIMD2<Float64>, vertices: Array<SIMD2<Float64>>) -> Bool {
            let n = vertices.count
            guard n >= 3 else { return false }
            var inside = false
            var j = n - 1
            for i in 0..<n {
                let vi = vertices[i]
                let vj = vertices[j]
                if ((vi.y > p.y) != (vj.y > p.y)) &&
                    (p.x < (vj.x - vi.x) * (p.y - vi.y) / (vj.y - vi.y) + vi.x) {
                    inside.toggle()
                }
                j = i
            }
            return inside
        }
    }

    /// Discrete 1D structural stiffener (scalloped rib or curved/split bridge) embedded onto the 2D C1 Hermite plate.
    public struct PlateStiffener1D: Sendable {
        public var points: Array<SIMD2<Float64>>
        /// Per-vertex flexural rigidity `EI(s)` [N·m²] (if empty, uses `uniformEI`).
        public var flexuralEI: Array<Float64>
        /// Per-vertex torsional rigidity `GJ(s)` [N·m²] (if empty, uses `uniformGJ`).
        public var torsionalGJ: Array<Float64>
        /// Per-vertex linear mass density `μ(s)` [kg/m] (if empty, uses `uniformLinearMass`).
        public var linearMass: Array<Float64>
        /// Per-vertex rotary inertia `I_θ(s)` [kg·m] (if empty, uses `uniformRotaryInertia`).
        public var rotaryInertia: Array<Float64>

        public var uniformEI: Float64
        public var uniformGJ: Float64
        public var uniformLinearMass: Float64
        public var uniformRotaryInertia: Float64

        public init(points: Array<SIMD2<Float64>>,
                    uniformEI: Float64 = 0,
                    uniformGJ: Float64 = 0,
                    uniformLinearMass: Float64 = 0,
                    uniformRotaryInertia: Float64 = 0,
                    flexuralEI: Array<Float64> = [],
                    torsionalGJ: Array<Float64> = [],
                    linearMass: Array<Float64> = [],
                    rotaryInertia: Array<Float64> = []) {
            self.points = points
            self.uniformEI = uniformEI
            self.uniformGJ = uniformGJ
            self.uniformLinearMass = uniformLinearMass
            self.uniformRotaryInertia = uniformRotaryInertia
            self.flexuralEI = flexuralEI
            self.torsionalGJ = torsionalGJ
            self.linearMass = linearMass
            self.rotaryInertia = rotaryInertia
        }
    }

    /// Drive pin with 2D position [m] and unit tangent vector `direction` for 2-port slope coupling `∂_s φ_m(x_p)`.
    public struct PlatePin2D: Sendable, Hashable {
        public var position: SIMD2<Float64>
        public var direction: SIMD2<Float64>

        public init(position: SIMD2<Float64>, direction: SIMD2<Float64> = SIMD2(0, 1)) {
            self.position = position
            let len = simd.length(direction)
            self.direction = len > 1e-12 ? (direction / len) : SIMD2(0, 1)
        }
    }

    /// Generalized 2D orthotropic C1 Hermite plate modal resonator supporting arbitrary 2D planforms,
    /// oblique boundary folding, rotated principal axes, discrete 1D ribs & torsional bridges,
    /// 2-port reciprocal pin coupling, Rayleigh fluid loading, and GPU visualization sampling.
    public final class GeneralPlate2D: @unchecked Sendable {
        /// Configuration for `FEM.GeneralPlate2D` supporting arbitrary planforms, thickness distribution, and custom radiation-zone mapping.
        public struct Config: Sendable {
            public var params: PSPPlateParamsSI
            public var planform: PlatePlanform?
            public var grainAngleRadians: Float64
            public var nx: Int
            public var ny: Int
            public var stiffeners: Array<PlateStiffener1D>
            public var pins: Array<PlatePin2D>
            public var zones: Array<PSPPlateZoneBounds>?
            public var zoneCount: Int
            public var defaultPlaneZ: Float64
            public var maxModes: Int
            public var maxModalFreqHz: Float64
            public var airDensity: Float64
            public var speedOfSound: Float64
            public var sampleRate: Float64
            public var visGridSize: SIMD2<Int>
            public var thickness: (@Sendable (SIMD2<Float64>) -> Float64)?
            public var zoneFunction: (@Sendable (SIMD2<Float64>) -> Int)?

            public init(
                params: PSPPlateParamsSI,
                planform: PlatePlanform? = nil,
                grainAngleRadians: Float64 = 0.0,
                nx: Int = 20,
                ny: Int = 16,
                stiffeners: Array<PlateStiffener1D> = [],
                pins: Array<PlatePin2D>,
                zones: Array<PSPPlateZoneBounds>? = nil,
                zoneCount: Int = 4,
                defaultPlaneZ: Float64 = 0.80,
                maxModes: Int = 160,
                maxModalFreqHz: Float64 = 3400.0,
                airDensity: Float64 = 1.204,
                speedOfSound: Float64 = 343.0,
                sampleRate: Float64 = 48_000.0,
                visGridSize: SIMD2<Int> = .zero,
                thickness: (@Sendable (SIMD2<Float64>) -> Float64)? = nil,
                zoneFunction: (@Sendable (SIMD2<Float64>) -> Int)? = nil
            ) {
                self.params = params
                self.planform = planform
                self.grainAngleRadians = grainAngleRadians
                self.nx = nx
                self.ny = ny
                self.stiffeners = stiffeners
                self.pins = pins
                self.zones = zones
                self.zoneCount = zoneCount
                self.defaultPlaneZ = defaultPlaneZ
                self.maxModes = maxModes
                self.maxModalFreqHz = maxModalFreqHz
                self.airDensity = airDensity
                self.speedOfSound = speedOfSound
                self.sampleRate = sampleRate
                self.visGridSize = visGridSize
                self.thickness = thickness
                self.zoneFunction = zoneFunction
            }
        }

        public let rawPointer: OpaquePointer
        public let solveStatus: FEM.EigenStatus

        public convenience init?(config: Config) {
            self.init(
                params: config.params,
                planform: config.planform,
                grainAngleRadians: config.grainAngleRadians,
                nx: config.nx,
                ny: config.ny,
                stiffeners: config.stiffeners,
                pins: config.pins,
                zones: config.zones,
                zoneCount: config.zoneCount,
                defaultPlaneZ: config.defaultPlaneZ,
                maxModes: config.maxModes,
                maxModalFreqHz: config.maxModalFreqHz,
                airDensity: config.airDensity,
                speedOfSound: config.speedOfSound,
                sampleRate: config.sampleRate,
                visGridSize: config.visGridSize,
                thickness: config.thickness,
                zoneFunction: config.zoneFunction
            )
        }

        public init?(
            params: PSPPlateParamsSI,
            planform: PlatePlanform? = nil,
            grainAngleRadians: Float64 = 0.0,
            nx: Int = 20,
            ny: Int = 16,
            stiffeners: Array<PlateStiffener1D> = [],
            pins: Array<PlatePin2D>,
            zones: Array<PSPPlateZoneBounds>? = nil,
            zoneCount: Int = 4,
            defaultPlaneZ: Float64 = 0.80,
            maxModes: Int = 160,
            maxModalFreqHz: Float64 = 3400.0,
            airDensity: Float64 = 1.204,
            speedOfSound: Float64 = 343.0,
            sampleRate: Float64 = 48_000.0,
            visGridSize: SIMD2<Int> = .zero,
            thickness: (@Sendable (SIMD2<Float64>) -> Float64)? = nil,
            zoneFunction: (@Sendable (SIMD2<Float64>) -> Int)? = nil
        ) {
            FEM.installKSPHooks()
            guard !pins.isEmpty else { return nil }
            var si = params
            if let planform {
                si.width_x_m = planform.boundingSize.x
                si.length_y_m = planform.boundingSize.y
            }

            final class CallbackBox {
                let planform: PlatePlanform?
                let thickness: (@Sendable (SIMD2<Float64>) -> Float64)?
                let zoneFunction: (@Sendable (SIMD2<Float64>) -> Int)?
                init(planform: PlatePlanform?,
                     thickness: (@Sendable (SIMD2<Float64>) -> Float64)?,
                     zoneFunction: (@Sendable (SIMD2<Float64>) -> Int)?) {
                    self.planform = planform
                    self.thickness = thickness
                    self.zoneFunction = zoneFunction
                }
            }
            let box = CallbackBox(planform: planform, thickness: thickness, zoneFunction: zoneFunction)
            let boxPtr = Unmanaged.passUnretained(box).toOpaque()

            var cfg = PSPGeneralPlateConfig()
            cfg.base = si
            cfg.grain_angle_rad = grainAngleRadians
            cfg.nx = Int32(nx)
            cfg.ny = Int32(ny)
            cfg.max_modes = Int32(maxModes)
            cfg.max_modal_freq_hz = maxModalFreqHz
            cfg.air_density_kg_m3 = airDensity
            cfg.speed_of_sound_m_s = speedOfSound
            cfg.sample_rate_hz = sampleRate
            cfg.vis_nx = Int32(max(0, visGridSize.x))
            cfg.vis_ny = Int32(max(0, visGridSize.y))

            if planform != nil {
                cfg.contains_ctx = boxPtr
                cfg.contains_fn = { x, y, ctx in
                    guard let ctx else { return false }
                    let b = Unmanaged<CallbackBox>.fromOpaque(ctx).takeUnretainedValue()
                    return b.planform?.contains(SIMD2(x, y)) ?? false
                }
            }
            if thickness != nil {
                cfg.thickness_ctx = boxPtr
                cfg.thickness_fn = { x, y, ctx in
                    guard let ctx else { return 0.008 }
                    let b = Unmanaged<CallbackBox>.fromOpaque(ctx).takeUnretainedValue()
                    return b.thickness?(SIMD2(x, y)) ?? 0.008
                }
            }
            if zoneFunction != nil {
                cfg.zone_ctx = boxPtr
                cfg.zone_fn = { x, y, ctx in
                    guard let ctx else { return 0 }
                    let b = Unmanaged<CallbackBox>.fromOpaque(ctx).takeUnretainedValue()
                    return Int32(b.zoneFunction?(SIMD2(x, y)) ?? 0)
                }
            }

            let cPins = pins.map { p in
                PSPPlatePinSpec(x_m: p.position.x, y_m: p.position.y, dir_x: p.direction.x, dir_y: p.direction.y)
            }

            // Pin all stiffener coordinate/property arrays into contiguous storage for the duration of init
            var xsArrays: Array<Array<Float64>> = []
            var ysArrays: Array<Array<Float64>> = []
            var eiArrays: Array<Array<Float64>> = []
            var gjArrays: Array<Array<Float64>> = []
            var muArrays: Array<Array<Float64>> = []
            var irArrays: Array<Array<Float64>> = []
            for st in stiffeners where st.points.count >= 2 {
                xsArrays.append(st.points.map(\.x))
                ysArrays.append(st.points.map(\.y))
                eiArrays.append(st.flexuralEI.count == st.points.count ? st.flexuralEI : [])
                gjArrays.append(st.torsionalGJ.count == st.points.count ? st.torsionalGJ : [])
                muArrays.append(st.linearMass.count == st.points.count ? st.linearMass : [])
                irArrays.append(st.rotaryInertia.count == st.points.count ? st.rotaryInertia : [])
            }

            var statusRaw = PSP_EIGS_INVALID_ARGUMENT
            let validStiffeners = stiffeners.filter { $0.points.count >= 2 }

            // Allocate temporary C buffers for stiffener descriptors (used synchronously inside create only)
            var cStiffeners: Array<PSPPlateStiffener1D> = []
            var allocatedPtrs: Array<UnsafeMutableRawPointer> = []
            defer {
                for p in allocatedPtrs { Darwin.free(p) }
            }
            func copyDoubles(_ arr: Array<Float64>) -> UnsafePointer<Double>? {
                guard !arr.isEmpty else { return nil }
                let bytes = arr.count * MemoryLayout<Double>.stride
                guard let mem = Darwin.malloc(bytes) else { return nil }
                allocatedPtrs.append(mem)
                _ = arr.withUnsafeBytes { raw in
                    memcpy(mem, raw.baseAddress!, bytes)
                }
                return UnsafePointer(mem.assumingMemoryBound(to: Double.self))
            }

            for (idx, st) in validStiffeners.enumerated() {
                guard let xPtr = copyDoubles(xsArrays[idx]),
                      let yPtr = copyDoubles(ysArrays[idx]) else { continue }
                cStiffeners.append(PSPPlateStiffener1D(
                    num_points: Int32(st.points.count),
                    x_m: xPtr,
                    y_m: yPtr,
                    EI_Nm2: copyDoubles(eiArrays[idx]),
                    GJ_Nm2: copyDoubles(gjArrays[idx]),
                    mu_kg_m: copyDoubles(muArrays[idx]),
                    I_rot_kg_m: copyDoubles(irArrays[idx]),
                    uniform_EI_Nm2: st.uniformEI,
                    uniform_GJ_Nm2: st.uniformGJ,
                    uniform_mu_kg_m: st.uniformLinearMass,
                    uniform_I_rot_kg_m: st.uniformRotaryInertia
                ))
            }

            let created: OpaquePointer? = withExtendedLifetime(box) {
                cPins.withUnsafeBufferPointer { pinBuf in
                    let callWithZones: (UnsafePointer<PSPPlateStiffener1D>?, Int32) -> OpaquePointer? = { stPtr, stCount in
                        if let zones, !zones.isEmpty {
                            return zones.withUnsafeBufferPointer { zBuf in
                                psp_general_plate_create(&cfg, stPtr, stCount,
                                                         pinBuf.baseAddress.unsafelyUnwrapped, Int32(cPins.count),
                                                         zBuf.baseAddress, Int32(zones.count),
                                                         defaultPlaneZ, &statusRaw)
                            }
                        } else {
                            return psp_general_plate_create(&cfg, stPtr, stCount,
                                                            pinBuf.baseAddress.unsafelyUnwrapped, Int32(cPins.count),
                                                            nil, Int32(max(1, zoneCount)),
                                                            defaultPlaneZ, &statusRaw)
                        }
                    }
                    if cStiffeners.isEmpty {
                        return callWithZones(nil, 0)
                    } else {
                        return cStiffeners.withUnsafeBufferPointer { stBuf in
                            callWithZones(stBuf.baseAddress, Int32(cStiffeners.count))
                        }
                    }
                }
            }

            guard let ptr = created else { return nil }
            self.rawPointer = ptr
            self.solveStatus = FEM.EigenStatus(rawValue: Int32(statusRaw.rawValue)) ?? .ok
        }

        deinit {
            psp_general_plate_destroy(rawPointer)
        }

        public var pinCount: Int { Int(psp_general_plate_num_pins(rawPointer)) }
        public var zoneCount: Int { Int(psp_general_plate_num_zones(rawPointer)) }
        public var modeCount: Int { Int(psp_general_plate_num_modes(rawPointer)) }
        public var dofCount: Int { Int(psp_general_plate_num_dofs(rawPointer)) }
        public var areaMetersSquared: Float64 { psp_general_plate_area_m2(rawPointer) }
        public var baffleRadiusMeters: Float64 { psp_general_plate_baffle_radius_m(rawPointer) }
        public var maxCertificateResidual: Float64 { psp_general_plate_max_cert_residual(rawPointer) }
        public var energyJoules: Float64 { psp_general_plate_energy_J(rawPointer) }

        public var eigenfrequenciesHz: Array<Float64> {
            let m = modeCount
            return Array(UnsafeBufferPointer(start: psp_general_plate_eigenfrequencies_hz(rawPointer), count: m))
        }

        public var omega: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_omega(rawPointer), count: modeCount))
        }

        public var sigma: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_sigma(rawPointer), count: modeCount))
        }

        /// `[pinCount × modeCount]` row-major transverse coupling `φ_m(x_p)` [kg^-0.5].
        public var phiToMode: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_phi_to_mode(rawPointer), count: pinCount * modeCount))
        }

        /// `[pinCount × modeCount]` row-major directional slope coupling `∂_{s_p} φ_m(x_p)` [m^-1 · kg^-0.5].
        public var slopeToMode: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_slope_to_mode(rawPointer), count: pinCount * modeCount))
        }

        /// `[zoneCount × modeCount]` row-major zone radiation area integrals [m² · kg^-0.5].
        public var modeToZoneArea: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_mode_to_zone_area(rawPointer), count: zoneCount * modeCount))
        }

        public var zoneCentersMeters: Array<SIMD3<Float64>> {
            let zc = zoneCount
            let ptr = psp_general_plate_zone_centers_xyz(rawPointer)
            return (0..<zc).map { z in SIMD3(ptr[z * 3], ptr[z * 3 + 1], ptr[z * 3 + 2]) }
        }

        /// 2-port Gram diagonals for implicit Schur-complement string-to-plate coupling.
        public var gramPhiSquared: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_gram_phi_sq(rawPointer), count: pinCount))
        }

        public var gramSlopeSquared: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_gram_slope_sq(rawPointer), count: pinCount))
        }

        public var gramCross: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_gram_cross(rawPointer), count: pinCount))
        }

        public var rayleighRadiationAreaSquared: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_rayleigh_s2(rawPointer), count: modeCount))
        }

        public var airAddedMassPerRho: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_general_plate_air_mass_per_rho(rawPointer), count: modeCount))
        }

        /// Optional 2D surface mode-shape basis `(width, height, values: [width * height * modeCount])` for GPU visualization.
        public var visualizationBasis: (width: Int, height: Int, values: Array<Float32>)? {
            var nx: Int32 = 0
            var ny: Int32 = 0
            guard let ptr = psp_general_plate_vis_phi(rawPointer, &nx, &ny), nx > 0, ny > 0 else { return nil }
            let total = Int(nx) * Int(ny) * modeCount
            return (Int(nx), Int(ny), Array(UnsafeBufferPointer(start: ptr, count: total)))
        }

        /// Evaluate exact driving-point 2-port admittance real parts `(Re Y_00(ω), Re Y_11(ω))` at pin `pinIndex`
        /// (always >= 0 by passivity of modal expansion).
        public func drivingPointAdmittanceReal(pin pinIndex: Int, omega w: Float64) -> (transverse: Float64, slope: Float64) {
            guard pinIndex >= 0, pinIndex < pinCount else { return (0, 0) }
            let mCount = modeCount
            let omPtr = psp_general_plate_omega(rawPointer)
            let sigPtr = psp_general_plate_sigma(rawPointer)
            let phiRow = psp_general_plate_phi_to_mode(rawPointer).advanced(by: pinIndex * mCount)
            let slpRow = psp_general_plate_slope_to_mode(rawPointer).advanced(by: pinIndex * mCount)
            let w2 = w * w
            var y0 = 0.0
            var y1 = 0.0
            for m in 0..<mCount {
                let om = omPtr[m]
                let sig = sigPtr[m]
                let dr = om * om + sig * sig - w2
                let di = 2.0 * sig * w
                let ker = (2.0 * sig * w2) / max(1e-30, dr * dr + di * di)
                y0 += (phiRow[m] * phiRow[m]) * ker
                y1 += (slpRow[m] * slpRow[m]) * ker
            }
            return (y0, y1)
        }

        public func reset() {
            psp_general_plate_reset(rawPointer)
        }

        public func updateDamping(lossFactor: Float64,
                                  airDensity: Float64 = 1.204,
                                  speedOfSound: Float64 = 343.0) {
            psp_general_plate_update_damping_air(rawPointer, lossFactor, airDensity, speedOfSound)
        }

        /// Export solved modal/radiation arrays into a fixed-capacity C `PSPPlateFEM` struct
        /// (plus optional row-strided `slopeToMode` `[pinCount * maxModesStride]` and `visPhi` `[visCells * maxModesStride]`).
        public func export(to dst: UnsafeMutablePointer<PSPPlateFEM>,
                           slopeToMode: UnsafeMutablePointer<Float64>? = nil,
                           maxModesStride: Int = Int(PSP_PLATE_MAX_MODES),
                           visPhi: UnsafeMutablePointer<Float32>? = nil,
                           visCells: Int = 0) {
            psp_general_plate_export_fem(rawPointer, dst, slopeToMode, Int32(maxModesStride), visPhi, Int32(visCells))
        }

        /// RT-safe 1-port block stepping (`pinForces`: `[frameCount × pinCount]` -> `zoneVolumeAccelerations`: `[frameCount × zoneCount]`).
        public func stepBlock(pinForces: UnsafePointer<Float64>,
                              zoneVolumeAccelerations: UnsafeMutablePointer<Float64>,
                              frameCount: Int) {
            guard frameCount > 0 else { return }
            psp_general_plate_step_block(rawPointer, pinForces, zoneVolumeAccelerations, Int32(frameCount))
        }

        /// RT-safe 2-port single-sample stepping:
        /// `portForces` (`2 * pinCount` interleaved `[F_trans, M_slope]`), optional `outPortVelocities` (`2 * pinCount`),
        /// optional `outZoneVolumeAccelerations` (`zoneCount`).
        public func stepPortsSample(portForces: UnsafePointer<Float64>,
                                    portVelocities: UnsafeMutablePointer<Float64>? = nil,
                                    zoneVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil) {
            psp_general_plate_step_ports_sample(rawPointer, portForces, portVelocities, zoneVolumeAccelerations)
        }
    }

    /// Passive 2-port Foster above-band continuum bank complementing `FEM.GeneralPlate2D` from its modal ceiling
    /// `f_cut` up to `min(0.47 * fs, 16 kHz)` with Cremer-Heckl orthotropic plate + finite-taper beam mobilities
    /// and Kramers-Kronig static residual compliance.
    public final class PlateContinuum: @unchecked Sendable {
        /// Configuration for `FEM.PlateContinuum` above-band passive 2-port Foster continuation.
        public struct Config: Sendable {
            public var poleCount: Int
            public var cutoffHz: Float64
            public var maxFrequencyHz: Float64
            public var beamEI: Float64
            public var beamGJ: Float64
            public var beamLinearMass: Float64
            public var beamRotaryInertia: Float64
            public var ribEIPerSpacing: Float64
            public var airDensity: Float64
            public var speedOfSound: Float64
            public var totalBeamMass: Float64
            public var pinEndDistancesMeters: Array<Float64>?

            public init(
                poleCount: Int = 8,
                cutoffHz: Float64 = 0.0,
                maxFrequencyHz: Float64 = 0.0,
                beamEI: Float64 = 0.0,
                beamGJ: Float64 = 0.0,
                beamLinearMass: Float64 = 0.0,
                beamRotaryInertia: Float64 = 0.0,
                ribEIPerSpacing: Float64 = 0.0,
                airDensity: Float64 = 1.204,
                speedOfSound: Float64 = 343.0,
                totalBeamMass: Float64 = 0.0,
                pinEndDistancesMeters: Array<Float64>? = nil
            ) {
                self.poleCount = poleCount
                self.cutoffHz = cutoffHz
                self.maxFrequencyHz = maxFrequencyHz
                self.beamEI = beamEI
                self.beamGJ = beamGJ
                self.beamLinearMass = beamLinearMass
                self.beamRotaryInertia = beamRotaryInertia
                self.ribEIPerSpacing = ribEIPerSpacing
                self.airDensity = airDensity
                self.speedOfSound = speedOfSound
                self.totalBeamMass = totalBeamMass
                self.pinEndDistancesMeters = pinEndDistancesMeters
            }
        }

        public let rawPointer: OpaquePointer

        public convenience init?(plate: GeneralPlate2D, config: Config) {
            self.init(
                plate: plate,
                poleCount: config.poleCount,
                cutoffHz: config.cutoffHz,
                maxFrequencyHz: config.maxFrequencyHz,
                beamEI: config.beamEI,
                beamGJ: config.beamGJ,
                beamLinearMass: config.beamLinearMass,
                beamRotaryInertia: config.beamRotaryInertia,
                ribEIPerSpacing: config.ribEIPerSpacing,
                airDensity: config.airDensity,
                speedOfSound: config.speedOfSound,
                pinEndDistancesMeters: config.pinEndDistancesMeters,
                totalBeamMass: config.totalBeamMass
            )
        }

        public init?(plate: GeneralPlate2D,
                     poleCount: Int = 8,
                     cutoffHz: Float64 = 0.0,
                     maxFrequencyHz: Float64 = 0.0,
                     beamEI: Float64 = 0.0,
                     beamGJ: Float64 = 0.0,
                     beamLinearMass: Float64 = 0.0,
                     beamRotaryInertia: Float64 = 0.0,
                     ribEIPerSpacing: Float64 = 0.0,
                     airDensity: Float64 = 1.204,
                     speedOfSound: Float64 = 343.0,
                     pinEndDistancesMeters: Array<Float64>? = nil,
                     totalBeamMass: Float64 = 0.0) {
            var cfg = PSPPlateContinuumConfig(
                num_poles: Int32(poleCount),
                f_cut_hz: cutoffHz,
                f_max_hz: maxFrequencyHz,
                beam_EI_Nm2: beamEI,
                beam_GJ_Nm2: beamGJ,
                beam_mu_kg_m: beamLinearMass,
                beam_I_rot_kg_m: beamRotaryInertia,
                rib_EI_per_spacing: ribEIPerSpacing,
                air_density_kg_m3: airDensity,
                speed_of_sound_m_s: speedOfSound,
                total_beam_mass_kg: totalBeamMass
            )
            let created: OpaquePointer?
            if let dists = pinEndDistancesMeters, dists.count == plate.pinCount {
                created = dists.withUnsafeBufferPointer { buf in
                    psp_plate_continuum_create(plate.rawPointer, &cfg, buf.baseAddress)
                }
            } else {
                created = psp_plate_continuum_create(plate.rawPointer, &cfg, nil)
            }
            guard let ptr = created else { return nil }
            self.rawPointer = ptr
        }

        deinit {
            psp_plate_continuum_destroy(rawPointer)
        }

        public var pinCount: Int { Int(psp_plate_continuum_num_pins(rawPointer)) }
        public var poleCount: Int { Int(psp_plate_continuum_num_poles(rawPointer)) }
        public var cutoffHz: Float64 { psp_plate_continuum_f_cut_hz(rawPointer) }
        public var maxFrequencyHz: Float64 { psp_plate_continuum_f_max_hz(rawPointer) }
        public var energyJoules: Float64 { psp_plate_continuum_energy_J(rawPointer) }

        public var gramPort0Squared: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_gram_b0_sq(rawPointer), count: pinCount))
        }

        public var gramSlopeSquared: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_gram_bslp_sq(rawPointer), count: pinCount))
        }

        public var staticResidualCompliancePort0: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_c_res_port0(rawPointer), count: pinCount))
        }

        public var staticResidualComplianceSlope: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_c_res_slope(rawPointer), count: pinCount))
        }

        public var pinZone: Array<Int32> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_pin_zone(rawPointer), count: pinCount))
        }

        public var omega: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_omega(rawPointer), count: pinCount * poleCount))
        }

        public var sigma: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_sigma(rawPointer), count: pinCount * poleCount))
        }

        public var rotCos: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_rot_cos(rawPointer), count: pinCount * poleCount))
        }

        public var rotSin: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_rot_sin(rawPointer), count: pinCount * poleCount))
        }

        public var b0: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_b0(rawPointer), count: pinCount * poleCount))
        }

        public var bSlope: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_bslp(rawPointer), count: pinCount * poleCount))
        }

        public var zoneArea: Array<Float64> {
            Array(UnsafeBufferPointer(start: psp_plate_continuum_zone_area(rawPointer), count: pinCount * poleCount))
        }

        /// Exact real part of the passive Foster 2-port driving-point admittance at `pinIndex` (`>= 0` for all `omega`).
        public func drivingPointAdmittanceReal(pin pinIndex: Int, omega w: Float64) -> (transverse: Float64, slope: Float64) {
            var y0 = 0.0
            var y1 = 0.0
            psp_plate_continuum_admittance_real(rawPointer, Int32(pinIndex), w, &y0, &y1)
            return (y0, y1)
        }

        public func reset() {
            psp_plate_continuum_reset(rawPointer)
        }

        /// RT-safe 2-port single-sample stepping (accumulates into `portVelocities` & `zoneVolumeAccelerations`).
        public func stepPortsSample(portForces: UnsafePointer<Float64>,
                                    portVelocities: UnsafeMutablePointer<Float64>? = nil,
                                    zoneVolumeAccelerations: UnsafeMutablePointer<Float64>? = nil) {
            psp_plate_continuum_step_ports_sample(rawPointer, portForces, portVelocities, zoneVolumeAccelerations)
        }

        /// RT-safe 1-port block stepping accumulating into `zoneVolumeAccelerations` (`[frameCount × zoneCount]`).
        public func stepBlock(pinForces: UnsafePointer<Float64>,
                              zoneVolumeAccelerations: UnsafeMutablePointer<Float64>,
                              frameCount: Int) {
            guard frameCount > 0 else { return }
            psp_plate_continuum_step_block(rawPointer, pinForces, zoneVolumeAccelerations, Int32(frameCount))
        }
    }
}

// MARK: - `ModalPortBank` Bridge for `FEM.GeneralPlate2D`

extension FEM.GeneralPlate2D {
    /// Export this solved plate's modes, pin couplings, and zone radiation area integrals directly into an RT-safe
    /// `ModalPortBank` (supporting both 1-port transverse `[pinCount]` and 2-port interleaved `[transverse, slope]`
    /// `[2 * pinCount]` port layouts, plus optional static residual compliance from a companion `PlateContinuum`).
    public func makeModalPortBank(
        sampleRate: Float64 = 48_000.0,
        includeSlopePorts: Bool = false,
        includeZoneOutputs: Bool = true,
        continuumResidualCompliance: FEM.PlateContinuum? = nil
    ) -> ModalPortBank? {
        guard sampleRate.isFinite, sampleRate > 0.0, pinCount >= 1 else { return nil }
        let dt = 1.0 / sampleRate
        let omAll = omega
        let sgAll = sigma
        let phiAll = phiToMode
        let slpAll = slopeToMode
        let zAll = modeToZoneArea
        let mTotal = modeCount

        var kept: Array<Int> = []
        kept.reserveCapacity(mTotal)
        for m in 0..<mTotal where omAll[m] > 0.0 && omAll[m] * dt < .pi * 0.995 {
            kept.append(m)
        }

        let pOut = includeSlopePorts ? (2 * pinCount) : pinCount
        let zOut = includeZoneOutputs ? zoneCount : 0
        let vCount = kept.count
        guard let bank = ModalPortBank(
            sampleRate: sampleRate,
            portCount: pOut,
            modeCount: vCount,
            fosterPoleCount: 0,
            outputCount: zOut
        ) else { return nil }

        if vCount > 0 {
            let omSub = kept.map { omAll[$0] }
            let sgSub = kept.map { sgAll[$0] }
            var portMat = Array<Float64>(repeating: 0.0, count: pOut * vCount)
            for p in 0..<pinCount {
                for (k, m) in kept.enumerated() {
                    if includeSlopePorts {
                        portMat[(2 * p + 0) * vCount + k] = phiAll[p * mTotal + m]
                        portMat[(2 * p + 1) * vCount + k] = slpAll[p * mTotal + m]
                    } else {
                        portMat[p * vCount + k] = phiAll[p * mTotal + m]
                    }
                }
            }
            guard bank.setModes(omega: omSub, sigma: sgSub, portToMode: portMat) else { return nil }

            if includeZoneOutputs && zoneCount > 0 {
                var zMat = Array<Float64>(repeating: 0.0, count: zoneCount * vCount)
                for z in 0..<zoneCount {
                    for (k, m) in kept.enumerated() {
                        zMat[z * vCount + k] = zAll[z * mTotal + m]
                    }
                }
                guard bank.setOutputProjection(modeToOutput: zMat, fosterToOutput: nil) else { return nil }
            }
        }

        if let cont = continuumResidualCompliance, cont.pinCount == pinCount {
            let c0 = cont.staticResidualCompliancePort0
            let c1 = cont.staticResidualComplianceSlope
            var cRes = Array<Float64>(repeating: 0.0, count: pOut)
            for p in 0..<pinCount {
                if includeSlopePorts {
                    cRes[2 * p + 0] = max(0.0, c0[p])
                    cRes[2 * p + 1] = max(0.0, c1[p])
                } else {
                    cRes[p] = max(0.0, c0[p])
                }
            }
            guard bank.setResidualCompliance(cRes) else { return nil }
        }
        return bank
    }
}

//
//  PlateFEM2D.swift
//  MUTE — Generic 2D Orthotropic C1 Hermite Plate FEM Modal Resonator Wrapper
//
import Acoustica
import Darwin
import simd

@_exported import struct Acoustica.PSPPlateParamsSI
@_exported import struct Acoustica.PSPPlateZoneBounds
@_exported import struct Acoustica.PSPPlateFEM

extension FEM {
    /// Heap-managed 2D orthotropic C1 Hermite plate modal resonator solved via LAPACK `dsygvd_` and stepped via AMX `cblas_dgemm`.
    public final class Plate2D: @unchecked Sendable {
        public let rawPointer: UnsafeMutablePointer<PSPPlateFEM>

        public init?(
            params: PSPPlateParamsSI,
            nx: Int = Int(PSP_PLATE_DEFAULT_NX),
            ny: Int = Int(PSP_PLATE_DEFAULT_NY),
            pinNormalizedX: [Double],
            pinNormalizedY: [Double],
            zoneCount: Int = 4,
            customZones: [PSPPlateZoneBounds]? = nil,
            defaultPlaneZ: Double = 0.80,
            maxModalFreqHz: Double = 3400.0,
            sampleRate: Double = 48_000.0
        ) {
            let pinCount = max(1, min(Int(PSP_PLATE_MAX_PINS), min(pinNormalizedX.count, pinNormalizedY.count)))
            guard let raw = Darwin.calloc(1, MemoryLayout<PSPPlateFEM>.stride) else { return nil }
            let ptr = raw.assumingMemoryBound(to: PSPPlateFEM.self)

            let ok: Bool = withUnsafePointer(to: params) { pPtr in
                pinNormalizedX.withUnsafeBufferPointer { xBuf in
                    pinNormalizedY.withUnsafeBufferPointer { yBuf in
                        if let customZones, !customZones.isEmpty {
                            let zc = min(Int(PSP_PLATE_MAX_ZONES), customZones.count)
                            return customZones.withUnsafeBufferPointer { zBuf in
                                psp_plate_fem_init(
                                    ptr,
                                    pPtr,
                                    Int32(nx),
                                    Int32(ny),
                                    Int32(pinCount),
                                    xBuf.baseAddress,
                                    yBuf.baseAddress,
                                    Int32(zc),
                                    zBuf.baseAddress,
                                    defaultPlaneZ,
                                    maxModalFreqHz,
                                    sampleRate
                                )
                            }
                        } else {
                            return psp_plate_fem_init(
                                ptr,
                                pPtr,
                                Int32(nx),
                                Int32(ny),
                                Int32(pinCount),
                                xBuf.baseAddress,
                                yBuf.baseAddress,
                                Int32(max(1, min(Int(PSP_PLATE_MAX_ZONES), zoneCount))),
                                nil,
                                defaultPlaneZ,
                                maxModalFreqHz,
                                sampleRate
                            )
                        }
                    }
                }
            }

            guard ok else {
                Darwin.free(ptr)
                return nil
            }
            self.rawPointer = ptr
        }

        deinit {
            Darwin.free(rawPointer)
        }

        public var pinCount: Int { Int(rawPointer.pointer(to: \.num_pins)!.pointee) }
        public var zoneCount: Int { Int(rawPointer.pointer(to: \.num_zones)!.pointee) }
        public var modeCount: Int { Int(rawPointer.pointer(to: \.num_modes)!.pointee) }
        public var dofCount: Int { Int(rawPointer.pointer(to: \.num_dofs)!.pointee) }

        public var eigenfrequenciesHz: [Double] {
            let count = modeCount
            let tuplePtr = rawPointer.pointer(to: \.mode_freq_hz)!
            return UnsafeRawPointer(tuplePtr).withMemoryRebound(to: Double.self, capacity: Int(PSP_PLATE_MAX_MODES)) { base in
                Array(UnsafeBufferPointer(start: base, count: count))
            }
        }

        public var zoneCentersMeters: [SIMD3<Double>] {
            let zc = zoneCount
            let tuplePtr = rawPointer.pointer(to: \.zone_center_xyz_m)!
            return UnsafeRawPointer(tuplePtr).withMemoryRebound(to: (Double, Double, Double).self, capacity: Int(PSP_PLATE_MAX_ZONES)) { base in
                (0..<zc).map { z in
                    let c = base[z]
                    return SIMD3<Double>(c.0, c.1, c.2)
                }
            }
        }

        public func reset() {
            psp_plate_fem_reset_state(rawPointer)
        }

        public func updateDamping(lossFactor: Double) {
            psp_plate_fem_update_damping(rawPointer, lossFactor)
        }

        public func stepBlock(
            pinForces: UnsafePointer<Double>,
            zoneVolumeAccelerations: UnsafeMutablePointer<Double>,
            frameCount: Int
        ) {
            guard frameCount > 0 else { return }
            psp_plate_fem_step_block(rawPointer, pinForces, zoneVolumeAccelerations, Int32(frameCount))
        }
    }
}

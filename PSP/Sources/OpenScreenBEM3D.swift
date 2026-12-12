//
//  OpenScreenBEM3D.swift
//  MUTE — Generic 3D Phase-Extracted Open-Screen Helmholtz BEM & Arbitrary N-Mic FIR Convolver Wrapper
//
import Acoustica
import Darwin
import simd

@_exported import struct Acoustica.PSPScreenBEMParamsSI
@_exported import struct Acoustica.PSPScreenBEM

extension BEM {
    /// Heap-managed 3D open-screen Helmholtz BEM solver & arbitrary M-zone-to-N-mic real-time FIR convolver.
    public final class OpenScreen3D: @unchecked Sendable {
        public let rawPointer: UnsafeMutablePointer<PSPScreenBEM>

        public init?(
            params: PSPScreenBEMParamsSI,
            zoneCentersMeters: [SIMD3<Double>],
            sampleRate: Double = 48_000.0
        ) {
            guard !zoneCentersMeters.isEmpty else { return nil }
            let zCount = min(Int(PSP_BEM_MAX_ZONES), zoneCentersMeters.count)
            let flatZones: [(Double, Double, Double)] = zoneCentersMeters.prefix(zCount).map { ($0.x, $0.y, $0.z) }

            guard let raw = Darwin.calloc(1, MemoryLayout<PSPScreenBEM>.stride) else { return nil }
            let ptr = raw.assumingMemoryBound(to: PSPScreenBEM.self)

            let ok = withUnsafePointer(to: params) { pPtr in
                flatZones.withUnsafeBufferPointer { zBuf in
                    psp_screen_bem_init(
                        ptr,
                        pPtr,
                        Int32(zCount),
                        zBuf.baseAddress!,
                        sampleRate
                    )
                }
            }
            guard ok else {
                Darwin.free(ptr)
                return nil
            }
            self.rawPointer = ptr
        }

        deinit {
            psp_screen_bem_destroy(rawPointer)
            Darwin.free(rawPointer)
        }

        public var zoneCount: Int { Int(rawPointer.pointer(to: \.num_zones)!.pointee) }
        public var micCount: Int { Int(rawPointer.pointer(to: \.si.num_mics)!.pointee) }

        public func resolve(params: PSPScreenBEMParamsSI, zoneCentersMeters: [SIMD3<Double>]) -> Bool {
            guard !zoneCentersMeters.isEmpty else { return false }
            let zCount = min(Int(PSP_BEM_MAX_ZONES), zoneCentersMeters.count)
            rawPointer.pointer(to: \.si)!.pointee = params
            rawPointer.pointer(to: \.num_zones)!.pointee = Int32(zCount)
            let flatZones: [(Double, Double, Double)] = zoneCentersMeters.prefix(zCount).map { ($0.x, $0.y, $0.z) }
            return flatZones.withUnsafeBufferPointer { zBuf in
                psp_screen_bem_solve_firs(rawPointer, zBuf.baseAddress!)
            }
        }

        public func setSurfaceCharacter(reflectivity: Double, brightness: Double, subvectorFrames: Int = 32) {
            psp_screen_bem_set_surface_character(rawPointer, reflectivity, brightness, Int32(subvectorFrames))
        }

        public func reset() {
            psp_screen_bem_reset_state(rawPointer)
        }

        public func stepBlock(
            zoneVolumeAccelerations: UnsafePointer<Double>,
            channelCount: Int,
            frameCount: Int,
            receive: (Int, UnsafeBufferPointer<Double>) -> Void
        ) {
            let nFrames = max(0, min(32, frameCount))
            guard nFrames > 0 else { return }
            let nCh = max(1, min(Int(PSP_BEM_MAX_MICS), channelCount))
            withUnsafeTemporaryAllocation(of: Double.self, capacity: Int(PSP_BEM_MAX_MICS) * 32) { scratch in
                scratch.initialize(repeating: 0.0)
                scratch.baseAddress!.withMemoryRebound(
                    to: (
                        Double, Double, Double, Double, Double, Double, Double, Double,
                        Double, Double, Double, Double, Double, Double, Double, Double,
                        Double, Double, Double, Double, Double, Double, Double, Double,
                        Double, Double, Double, Double, Double, Double, Double, Double
                    ).self,
                    capacity: Int(PSP_BEM_MAX_MICS)
                ) { rowPtr in
                    psp_screen_bem_step_block_multich(
                        rawPointer,
                        zoneVolumeAccelerations,
                        rowPtr,
                        Int32(nCh),
                        Int32(nFrames)
                    )
                }
                for ch in 0..<nCh {
                    let slice = UnsafeBufferPointer(start: scratch.baseAddress!.advanced(by: ch * 32), count: nFrames)
                    receive(ch, slice)
                }
            }
        }
    }
}

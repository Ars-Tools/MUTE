//
//  StiffString.swift
//  MUTE — Generic 1D Dispersive Stiff String & Hunt-Crossley Contact Exciter Wrapper
//
import Acoustica
import simd

@_exported import struct Acoustica.PSPStringParamsSI
@_exported import struct Acoustica.PSPHammerParamsSI
@_exported import struct Acoustica.PSPModalString

/// Instrument-agnostic 1D dispersive stiff string course (1..4 coupled strings) with Hunt-Crossley nonlinear contact excitation.
public final class StiffStringVoice: @unchecked Sendable {
    private let stringsPtr: UnsafeMutablePointer<PSPModalString>
    public let unisonCount: Int
    public let sampleRate: Double
    public let dt: Double

    public private(set) var stringParams: PSPStringParamsSI
    public private(set) var hammerParams: PSPHammerParamsSI

    private var hammerK: Double = 0.0
    private var hammerP: Double = 2.4
    private var hammerPosMeters: Double = 0.0
    private var hammerVelMetersPerSec: Double = 0.0
    public private(set) var isHammerActive: Bool = false
    private var damperResistanceNsPerM: Double = 0.0
    public var damperPositionRatio: Double
    public var bridgeCharacteristicImpedance: Double

    public init(
        string: PSPStringParamsSI,
        hammer: PSPHammerParamsSI,
        unisonCount: Int = 1,
        unisonDetuneCents: [Double] = [],
        damperPositionRatio: Double = 0.092,
        bridgeCharacteristicImpedance: Double = 1100.0,
        sampleRate: Double = 48_000.0
    ) {
        let count = max(1, min(Int(PSP_MAX_COUPLED_STRINGS), unisonCount))
        let fs = sampleRate > 8_000.0 ? sampleRate : 48_000.0
        self.unisonCount = count
        self.sampleRate = fs
        self.dt = 1.0 / fs
        self.stringParams = string
        self.hammerParams = hammer
        self.damperPositionRatio = damperPositionRatio
        self.bridgeCharacteristicImpedance = bridgeCharacteristicImpedance

        self.stringsPtr = UnsafeMutablePointer<PSPModalString>.allocate(capacity: count)
        self.stringsPtr.initialize(repeating: PSPModalString(), count: count)

        var kVal = 0.0
        var pVal = 2.4
        withUnsafePointer(to: self.hammerParams) { hPtr in
            psp_hammer_derive_felt_contact_law(hPtr, 0.0, &kVal, &pVal)
        }
        self.hammerK = kVal
        self.hammerP = pVal

        let modes = withUnsafePointer(to: self.stringParams) { sPtr in
            psp_stiff_string_recommended_modes(sPtr, fs)
        }
        for idx in 0..<count {
            let cents = idx < unisonDetuneCents.count ? unisonDetuneCents[idx] : 0.0
            let ratio = exp2(cents / 1200.0)
            var s = self.stringParams
            s.tension_N *= ratio * ratio
            self.stringsPtr[idx].base_si = s
            self.stringsPtr[idx].cur_si = s
            self.stringsPtr[idx].num_modes = modes
            psp_stiff_string_update_modes_vforce(
                self.stringsPtr.advanced(by: idx),
                self.dt,
                self.sampleRate,
                0.0,
                damperPositionRatio,
                bridgeCharacteristicImpedance,
                true
            )
            psp_stiff_string_update_strike_weights(
                self.stringsPtr.advanced(by: idx),
                hammer.strike_ratio,
                hammer.contact_width_m
            )
        }
    }

    deinit {
        stringsPtr.deinitialize(count: unisonCount)
        stringsPtr.deallocate()
    }

    public var fundamentalHz: Double {
        withUnsafePointer(to: stringParams) { psp_stiff_string_fundamental_hz($0) }
    }

    public var inharmonicityB: Double {
        withUnsafePointer(to: stringParams) { psp_stiff_string_inharmonicity_B($0) }
    }

    public var activeEnergyJoules: Double {
        psp_stiff_string_total_energy_J(stringsPtr, Int32(unisonCount), Int32(PSP_MAX_MODES_PER_STRING))
    }

    public func tune(toHz targetHz: Double) {
        let newTension = withUnsafePointer(to: stringParams) {
            psp_stiff_string_tension_for_hz($0, targetHz)
        }
        stringParams.tension_N = max(12.0, min(4800.0, newTension))
        let modes = withUnsafePointer(to: stringParams) {
            psp_stiff_string_recommended_modes($0, sampleRate)
        }
        for idx in 0..<unisonCount {
            stringsPtr[idx].base_si = stringParams
            stringsPtr[idx].cur_si = stringParams
            stringsPtr[idx].num_modes = modes
            psp_stiff_string_update_modes_vforce(
                stringsPtr.advanced(by: idx),
                dt,
                sampleRate,
                damperResistanceNsPerM,
                damperPositionRatio,
                bridgeCharacteristicImpedance,
                true
            )
            psp_stiff_string_update_strike_weights(
                stringsPtr.advanced(by: idx),
                hammerParams.strike_ratio,
                hammerParams.contact_width_m
            )
        }
    }

    public func setDamperResistance(_ resistanceNsPerM: Double) {
        damperResistanceNsPerM = max(0.0, resistanceNsPerM)
        for idx in 0..<unisonCount {
            psp_stiff_string_update_modes_vforce(
                stringsPtr.advanced(by: idx),
                dt,
                sampleRate,
                damperResistanceNsPerM,
                damperPositionRatio,
                bridgeCharacteristicImpedance,
                false
            )
        }
    }

    public func strike(velocityMetersPerSec: Double) {
        let v0 = max(0.02, min(10.0, velocityMetersPerSec))
        var minY = 0.0
        for idx in 0..<unisonCount {
            let y = psp_stiff_string_displacement_at_strike(stringsPtr.advanced(by: idx))
            if y < minY { minY = y }
        }
        hammerPosMeters = minY - 1.0e-5
        hammerVelMetersPerSec = v0
        isHammerActive = true
    }

    public func stepSample() -> Double {
        if isHammerActive {
            let kPerString = hammerK / Double(max(1, unisonCount))
            return psp_stiff_string_step_hammer_sub4(
                stringsPtr,
                Int32(unisonCount),
                nil,
                &hammerPosMeters,
                &hammerVelMetersPerSec,
                &isHammerActive,
                hammerParams.mass_kg,
                kPerString,
                hammerP,
                hammerParams.hysteresis_s_m,
                dt
            )
        }
        let cpl = unisonCount > 1 ? (0.42 / Double(unisonCount)) : 0.0
        return psp_stiff_string_step_free_coupled(
            stringsPtr,
            Int32(unisonCount),
            Int32(PSP_MAX_MODES_PER_STRING),
            cpl,
            dt,
            nil
        )
    }

    public func stepBlock(into outBridgeForces: UnsafeMutableBufferPointer<Double>) {
        guard let dst = outBridgeForces.baseAddress, outBridgeForces.count > 0 else { return }
        let cpl = unisonCount > 1 ? (0.42 / Double(unisonCount)) : 0.0
        psp_stiff_string_step_voice_block(
            stringsPtr,
            Int32(unisonCount),
            &hammerPosMeters,
            &hammerVelMetersPerSec,
            &isHammerActive,
            hammerParams.mass_kg,
            hammerK,
            hammerP,
            hammerParams.hysteresis_s_m,
            cpl,
            dt,
            dst,
            outBridgeForces.count
        )
    }

    public func sampleWave(stringIndex: Int = 0, pointCount: Int = 64) -> [Float] {
        guard pointCount > 0, stringIndex >= 0, stringIndex < unisonCount else { return [] }
        var out = [Float](repeating: 0, count: pointCount)
        out.withUnsafeMutableBufferPointer { buf in
            if let base = buf.baseAddress {
                psp_stiff_string_sample_wave(stringsPtr.advanced(by: stringIndex), base, Int32(pointCount))
            }
        }
        return out
    }
}

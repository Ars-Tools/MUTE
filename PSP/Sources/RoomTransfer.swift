import Acoustica
import Foundation
@_exported import struct Acoustica.PSPRoomParams

/// A point radiator driven by volume acceleration in m³/s².
/// A receiver uses the same coordinates and pickup pattern. Z is up.
public struct AcousticEmitter: Equatable, Sendable {
    public var position: SIMD3<Double>
    public var direction: SIMD3<Double>
    public var cardioid: Double

    public init(position: SIMD3<Double>, direction: SIMD3<Double> = .zero, cardioid: Double = 0) {
        self.position = position
        self.direction = direction
        self.cardioid = cardioid
    }
}

/// Optional 3D hinged screen / lid coupling near-field occlusion and specular reflection into geometrical room paths.
public struct RoomScreen: Equatable, Sendable {
    public enum HingeAxis: Int32, Equatable, Sendable {
        case spineY = 0
        case rearX = 1
        case frontZ = 2
    }

    public var hingeAxis: HingeAxis
    public var widthX: Double
    public var lengthY: Double
    public var hingeX: Double
    public var hingeY: Double
    public var hingeZ: Double
    public var originY: Double
    public var openAngleDegrees: Double
    public var reflectivity: Double
    public var caseRimDepth: Double

    public init(
        hingeAxis: HingeAxis = .spineY,
        widthX: Double,
        lengthY: Double,
        hingeX: Double = 0,
        hingeY: Double = 0,
        hingeZ: Double = 0.98,
        originY: Double = 0,
        openAngleDegrees: Double,
        reflectivity: Double = 0.88,
        caseRimDepth: Double = 0.18
    ) {
        self.hingeAxis = hingeAxis
        self.widthX = widthX
        self.lengthY = lengthY
        self.hingeX = hingeX
        self.hingeY = hingeY
        self.hingeZ = hingeZ
        self.originY = originY
        self.openAngleDegrees = openAngleDegrees
        self.reflectivity = reflectivity
        self.caseRimDepth = caseRimDepth
    }
}

public struct RoomDesign: Codable, Equatable, Sendable {
    public var enabled = false
    public var width = 7.0, length = 9.0, height = 3.6
    public var walls = 0.42, floor = 0.12, ceiling = 0.65, air = 0.006

    public init() {}

    private init(_ w: Double, _ l: Double, _ h: Double, _ a: Double, _ b: Double, _ c: Double, _ loss: Double) {
        enabled = true
        width = w
        length = l
        height = h
        walls = a
        floor = b
        ceiling = c
        air = loss
    }

    // Starting points for listening comparisons, not measurements of specific venues.
    public static let presets: [(name: String, design: Self)] = [
        ("Anechoic", Self()),
        ("Recording Studio", Self(7, 9, 3.6, 0.42, 0.12, 0.65, 0.006)),
        ("Living Room", Self(5, 6, 2.8, 0.23, 0.34, 0.12, 0.008)),
        ("Recital Hall", Self(13, 20, 8, 0.25, 0.25, 0.19, 0.004)),
        ("Concert Hall", Self(23, 35, 14, 0.26, 0.36, 0.21, 0.003)),
        ("Cathedral", Self(26, 44, 23, 0.13, 0.10, 0.12, 0.002))
    ]

    public var name: String {
        enabled ? Self.presets.first(where: { $0.design == self })?.name ?? "Custom Room" : "Anechoic"
    }

    public var limited: Self {
        var result = Self(min(36, max(5, width)), min(48, max(5, length)), min(24, max(2.6, height)),
                          min(0.98, max(0.03, walls)), min(0.98, max(0.03, floor)),
                          min(0.98, max(0.03, ceiling)), min(0.05, max(0, air)))
        result.enabled = enabled
        return result
    }

    public var decaySeconds: Double {
        let absorption = 2 * height * (width + length) * walls + width * length * (floor + ceiling)
        let t60 = max(0.12, min(12, 0.161 * width * length * height / absorption))
        return enabled ? 60 / (60 / t60 + air * 343) : 0
    }

    public func parameters(patterns: [Double]) -> PSPRoomParams {
        var p = PSPRoomParams()
        p.enabled = enabled
        p.width = width
        p.length = length
        p.height = height
        p.walls = walls
        p.floor = floor
        p.ceiling = ceiling
        p.air = air
        withUnsafeMutableBytes(of: &p.cardioid) { bytes in
            let buffer = bytes.bindMemory(to: Double.self)
            for i in patterns.indices.prefix(buffer.count) { buffer[i] = patterns[i] }
        }
        return p
    }
}

/// One serial solver and one render consumer. Configure the first scene before rendering.
/// Do not destroy or reset the processor while rendering.
public final class RoomTransfer: @unchecked Sendable {
    public static let maxReceivers = Int(PSP_ROOM_MAX_RECEIVERS)
    public static let maxEmitters = Int(PSP_ROOM_MAX_EMITTERS)
    private let handle: OpaquePointer
    public let emitterCount: Int

    public init?(sampleRate: Double, emitterCount: Int) {
        guard (1...Self.maxEmitters).contains(emitterCount),
              let ptr = psp_room_create(sampleRate, Int32(emitterCount)) else { return nil }
        handle = ptr
        self.emitterCount = emitterCount
    }

    deinit { psp_room_destroy(handle) }

    public enum DirectPath: Sendable {
        case freeField
        case external(advanceSeconds: Double)
    }

    @discardableResult
    public func prepare(room: RoomDesign, floorCenter: SIMD3<Double> = .zero,
                        emitters: [AcousticEmitter], microphones: [AcousticEmitter],
                        screen: RoomScreen? = nil,
                        direct: DirectPath = .freeField,
                        soundSpeed: Double = 343, airDensity: Double = 1.204) -> Bool {
        guard emitters.count == emitterCount, (1...Self.maxReceivers).contains(microphones.count) else { return false }
        var p = room.limited.parameters(patterns: microphones.map(\.cardioid))
        var g = PSPRoomGeometry()
        g.floor_center = (floorCenter.x, floorCenter.y, floorCenter.z)
        g.speed_of_sound_m_s = soundSpeed
        g.air_density_kg_m3 = airDensity
        switch direct {
        case .freeField: g.include_direct = true
        case .external(let advance): g.advance_seconds = advance
        }
        g.num_mics = Int32(microphones.count)
        if let screen {
            g.screen.enabled = 1
            g.screen.hinge_axis = screen.hingeAxis.rawValue
            g.screen.width_x_m = screen.widthX
            g.screen.length_y_m = screen.lengthY
            g.screen.hinge_x_m = screen.hingeX
            g.screen.hinge_y_m = screen.hingeY
            g.screen.hinge_z_m = screen.hingeZ
            g.screen.origin_y_m = screen.originY
            g.screen.open_angle_deg = screen.openAngleDegrees
            g.screen.reflectivity = screen.reflectivity
            g.screen.case_rim_depth_m = screen.caseRimDepth
        }
        withUnsafeMutableBytes(of: &g.emitters) { bytes in
            let buf = bytes.bindMemory(to: PSPAcousticEmitter.self)
            for (i, source) in emitters.enumerated() {
                let a = source.position, d = source.direction
                buf[i].position = (a.x, a.y, a.z)
                buf[i].direction = (d.x, d.y, d.z)
                buf[i].cardioid = source.cardioid
            }
        }
        withUnsafeMutableBytes(of: &g.mic_xyz_m) { positions in
            withUnsafeMutableBytes(of: &g.mic_axis) { axes in
                let xyz = positions.bindMemory(to: Double.self)
                let aim = axes.bindMemory(to: Double.self)
                for (i, mic) in microphones.enumerated() {
                    for j in 0..<3 {
                        xyz[3*i+j] = mic.position[j]
                        aim[3*i+j] = mic.direction[j]
                    }
                }
            }
        }
        return psp_room_prepare(handle, &p, &g)
    }

    public func reset() { psp_room_reset(handle) }

    /// Caller owns all buffers. Adds pressure in Pa to each planar output.
    public func render(acceleration: UnsafeBufferPointer<Double>, pressure: UnsafeMutableBufferPointer<Double>,
                       frames: Int, channels: Int, stride: Int) {
        guard frames > 0, frames <= stride, stride <= Int32.max, (1...Self.maxReceivers).contains(channels),
              acceleration.count >= frames * emitterCount, pressure.count >= stride * channels else { return }
        psp_room_render(handle, acceleration.baseAddress, pressure.baseAddress, Int32(stride), Int32(channels), Int32(frames))
    }
}

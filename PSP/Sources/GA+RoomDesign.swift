//
//  GA+RoomDesign.swift
//  MUTE — Architectural Room Preset & Sabine/Eyring Decay Descriptor
//
import Foundation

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
}

extension GA {
    public typealias RoomDesign = PSP.RoomDesign
}

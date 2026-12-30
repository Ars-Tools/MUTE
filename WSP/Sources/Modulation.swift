//
//  Modulation.swift
//  MUTE.WSP — Instrument-Agnostic MIDI Modulation Source, Polarity, Destination Protocol & Route
//

import Foundation

/// Standard MIDI control source for arbitrary synth/instrument modulation matrices.
public enum MIDIModulationSource: Codable, Equatable, Hashable, Sendable {
	public enum MessageScope: String, Codable, CaseIterable, Sendable {
		case channel
		case note
	}

	case pitchBend
	case channelPressure
	case noteVelocity
	case noteKeyTrack
	case cc(UInt8)

	/// Compact integer encoding for lock-free real-time evaluation & MIDI Learn capture:
	/// `0..127` = MIDI CC, `128` = Pitch Bend, `129` = Channel Pressure, `130` = Velocity, `131` = Key Track.
	public var rawCode: Int32 {
		switch self {
		case .cc(let idx):     return Int32(min(127, idx))
		case .pitchBend:       return 128
		case .channelPressure: return 129
		case .noteVelocity:    return 130
		case .noteKeyTrack:    return 131
		}
	}

	public init?(rawCode: Int32) {
		switch rawCode {
		case 0...127: self = .cc(UInt8(rawCode))
		case 128:     self = .pitchBend
		case 129:     self = .channelPressure
		case 130:     self = .noteVelocity
		case 131:     self = .noteKeyTrack
		default:      return nil
		}
	}

	public var messageScope: MessageScope {
		switch self {
		case .pitchBend, .channelPressure, .cc:
			return .channel
		case .noteVelocity, .noteKeyTrack:
			return .note
		}
	}

	public var isChannelMessage: Bool { messageScope == .channel }

	public var isNoteMessage: Bool { messageScope == .note }

	public var isNaturallyBipolar: Bool {
		self == .pitchBend
	}

	public var displayName: String {
		switch self {
		case .pitchBend:       return "Pitch Bend Wheel"
		case .channelPressure: return "Channel Aftertouch"
		case .noteVelocity:    return "Strike Velocity"
		case .noteKeyTrack:    return "Key Tracking (A0–C8)"
		case .cc(let n):
			if let name = Self.standardCCName(n) {
				return "CC \(n) · \(name)"
			}
			return "CC \(n)"
		}
	}

	public var shortLabel: String {
		switch self {
		case .pitchBend:       return "Pitch Bend"
		case .channelPressure: return "Aftertouch"
		case .noteVelocity:    return "Velocity"
		case .noteKeyTrack:    return "Key Track"
		case .cc(let n):
			if let name = Self.shortCCName(n) {
				return "CC\(n) \(name)"
			}
			return "CC \(n)"
		}
	}

	public static func standardCCName(_ cc: UInt8) -> String? {
		switch cc {
		case 1:  return "Mod Wheel"
		case 2:  return "Breath"
		case 4:  return "Foot Pedal"
		case 5:  return "Portamento Time"
		case 7:  return "Channel Volume"
		case 10: return "Pan"
		case 11: return "Expression"
		case 64: return "Damper (Sustain)"
		case 65: return "Portamento"
		case 66: return "Sostenuto"
		case 67: return "Una Corda (Soft)"
		case 68: return "Legato Footswitch"
		case 69: return "Hold 2 (Harmonic)"
		case 71: return "Timbre / Resonance"
		case 72: return "Release Time"
		case 73: return "Attack Time"
		case 74: return "Brightness (MPE Y)"
		case 84: return "Portamento Control"
		case 91: return "Reverb Send"
		case 93: return "Chorus Send"
		default: return nil
		}
	}

	public static func shortCCName(_ cc: UInt8) -> String? {
		switch cc {
		case 1:  return "Mod"
		case 2:  return "Breath"
		case 4:  return "Foot"
		case 7:  return "Vol"
		case 11: return "Expr"
		case 64: return "Damper"
		case 66: return "Sost"
		case 67: return "Soft"
		case 69: return "Hold2"
		case 71: return "Timbre"
		case 74: return "Slide"
		default: return nil
		}
	}

	public static let channelFeaturedSources: [MIDIModulationSource] = [
		.pitchBend,
		.cc(11),
		.cc(1),
		.cc(4),
		.cc(2),
		.channelPressure,
		.cc(74),
		.cc(71),
		.cc(67),
		.cc(64),
		.cc(69),
	]

	public static let noteFeaturedSources: [MIDIModulationSource] = [
		.noteVelocity,
		.noteKeyTrack,
	]

	public static let featuredSources: [MIDIModulationSource] = [
		.pitchBend,
		.cc(11),
		.cc(1),
		.cc(4),
		.cc(2),
		.channelPressure,
		.cc(74),
		.cc(71),
		.cc(67),
		.cc(64),
		.cc(69),
		.noteVelocity,
		.noteKeyTrack,
	]
}

/// Signal mapping curve / polarity applied to a modulation source before scaling by destination `amount`.
public enum MIDIModulationPolarity: Int32, Codable, CaseIterable, Identifiable, Sendable {
	case unipolar = 0 // [0 .. 1]
	case bipolar  = 1 // [-1 .. +1]
	case inverted = 2 // [1 .. 0]

	public var id: Int32 { rawValue }

	public var label: String {
		switch self {
		case .unipolar: return "0 → 1"
		case .bipolar:  return "−1 ↔ +1"
		case .inverted: return "1 → 0"
		}
	}

	@inlinable
	@inline(__always)
	public func shape(rawValue x: Float, sourceIsBipolar: Bool) -> Double {
		let u01: Double
		let b11: Double
		if sourceIsBipolar {
			b11 = max(-1.0, min(1.0, Double(x)))
			u01 = 0.5 * (b11 + 1.0)
		} else {
			u01 = max(0.0, min(1.0, Double(x)))
			b11 = 2.0 * u01 - 1.0
		}
		switch self {
		case .unipolar: return u01
		case .bipolar:  return b11
		case .inverted: return 1.0 - u01
		}
	}
}

/// Protocol implemented by each instrument's modulation destination enum.
public protocol MIDIModulationDestinationDescriptor: Codable, Hashable, CaseIterable, Identifiable, Sendable {
	var displayName: String { get }
	var unitSuffix: String { get }
	var categoryTitle: String { get }
	var amountRange: ClosedRange<Double> { get }
	var defaultAmount: Double { get }
	func formatAmount(_ value: Double) -> String
}

/// Generic serializable MIDI -> Instrument Destination modulation route.
public struct MIDIModulationRoute<Destination: MIDIModulationDestinationDescriptor>: Codable, Equatable, Identifiable, Sendable {
	public var id: UUID
	public var isEnabled: Bool
	public var source: MIDIModulationSource
	public var polarity: MIDIModulationPolarity
	public var destination: Destination
	public var amount: Double

	public init(
		id: UUID = UUID(),
		isEnabled: Bool = true,
		source: MIDIModulationSource,
		polarity: MIDIModulationPolarity = .unipolar,
		destination: Destination,
		amount: Double
	) {
		self.id = id
		self.isEnabled = isEnabled
		self.source = source
		self.polarity = polarity
		self.destination = destination
		let r = destination.amountRange
		self.amount = max(r.lowerBound, min(r.upperBound, amount))
	}
}

//
//  PitchClass.swift
//  MUTE.MSP — Chromatic Pitch Class Primitives
//

@_exported public import Numerics

/// Standard 12-tone chromatic pitch class (`C = 0 ... B = 11`).
public enum PitchClass: Int, CaseIterable, Hashable, Comparable, Codable, Sendable {
    case c      = 0
    case cSharp = 1
    case d      = 2
    case eFlat  = 3
    case e      = 4
    case f      = 5
    case fSharp = 6
    case g      = 7
    case aFlat  = 8
    case a      = 9
    case bFlat  = 10
    case b      = 11

    /// Euclidean modulo-12 pitch class from any signed semitone offset (`0 == .c`, `-1 == .b`).
    @inlinable
    public init(wrapping semitone: Int) {
        let remainder = ((semitone % 12) + 12) % 12
        self = Self(rawValue: remainder).unsafelyUnwrapped
    }

    /// Pitch class corresponding to a standard MIDI note number (`60 == .c`, `69 == .a`).
    @inlinable
    public init(midiNote: Int) {
        self.init(wrapping: midiNote)
    }

    /// Canonical sharp-spelled pitch-class label (`"C"`, `"C♯"`, ...).
    public var sharpName: String {
        switch self {
        case .c:      return "C"
        case .cSharp: return "C♯"
        case .d:      return "D"
        case .eFlat:  return "D♯"
        case .e:      return "E"
        case .f:      return "F"
        case .fSharp: return "F♯"
        case .g:      return "G"
        case .aFlat:  return "G♯"
        case .a:      return "A"
        case .bFlat:  return "A♯"
        case .b:      return "B"
        }
    }

    /// Canonical flat-spelled pitch-class label (`"C"`, `"D♭"`, ...).
    public var flatName: String {
        switch self {
        case .c:      return "C"
        case .cSharp: return "D♭"
        case .d:      return "D"
        case .eFlat:  return "E♭"
        case .e:      return "E"
        case .f:      return "F"
        case .fSharp: return "G♭"
        case .g:      return "G"
        case .aFlat:  return "A♭"
        case .a:      return "A"
        case .bFlat:  return "B♭"
        case .b:      return "B"
        }
    }

    @inlinable
    public static func < (lhs: Self, rhs: Self) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

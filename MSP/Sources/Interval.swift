//
//  Interval.swift
//  MUTE.MSP — Exact Unquantized Musical Frequency Ratios Backed by Radical128
//

import Numerics

/// Exact, unquantized strictly-positive musical frequency ratio backed by canonical prime-rational powers (`Radical128`).
///
/// All algebraic combinations (`*`, `/`, `inverted`, `pow`, `shiftedOctaves`, `octaveNormalized`)
/// preserve exact symbolic prime-exponent representation with zero floating-point rounding error
/// until explicitly evaluated via `.ratio`, `.log2Ratio`, `.cents`, or `.semitones`.
@frozen public struct Interval: Hashable, Comparable, CustomStringConvertible, Sendable {
    public let radical: Radical128

    /// Wraps a strictly positive `Radical128` (`radical > .zero`).
    @inlinable
    public init(radical: Radical128) {
        precondition(radical > .zero, "Interval requires a strictly positive radical (> 0)")
        self.radical = radical
    }

    /// Exact rational interval `numerator / denominator` (`> 0`).
    @inlinable
    public init(_ numerator: Int64, _ denominator: Int64 = 1) {
        precondition(
            denominator != 0 && ((numerator > 0) == (denominator > 0)),
            "Interval requires a strictly positive finite rational ratio"
        )
        self.radical = Radical128(Rational128(numerator: numerator, denominator: denominator))
    }

    /// Exact rational interval from any strictly positive finite `RationalNumber`.
    @inlinable
    public init(_ rational: some RationalNumber) {
        precondition(rational.isFinite && rational > .zero, "Interval requires a strictly positive finite rational")
        self.radical = Radical128(rational)
    }

    /// Exact fractional-power interval `base^{exponent}` (`base > 0`, finite `exponent`).
    @inlinable
    public init(base: some RationalNumber, exponent: Rational128) {
        precondition(
            base.isFinite && base > .zero && exponent.isFinite,
            "Interval(base:exponent:) requires a strictly positive finite base and finite exponent"
        )
        self.radical = Radical128(base: base, exponent: exponent)
    }

    // MARK: - Comparable & CustomStringConvertible

    @inlinable
    public static func < (lhs: Self, rhs: Self) -> Bool {
        lhs.radical < rhs.radical
    }

    public var description: String {
        switch exactRational {
        case .some(let q):
            return q.denominator == 1 ? "\(q.numerator)" : "\(q.numerator)/\(q.denominator)"
        case .none:
            return radical.description
        }
    }
}

// MARK: - Exact Musical Interval & Comma Constants

extension Interval {
    // Pure harmonic & diatonic intervals
    public static let unison              = Interval(radical: .one)
    public static let octave              = Interval(2)
    public static let tritave             = Interval(3)
    public static let fifth               = Interval(3, 2)
    public static let fourth              = Interval(4, 3)
    public static let majorThird          = Interval(5, 4)
    public static let minorThird          = Interval(6, 5)
    public static let majorSixth          = Interval(5, 3)
    public static let minorSixth          = Interval(8, 5)
    public static let majorWholeTone      = Interval(9, 8)
    public static let minorWholeTone      = Interval(10, 9)
    public static let diatonicSemitone    = Interval(16, 15)
    public static let chromaticSemitone   = Interval(25, 24)
    public static let pythagoreanLimma    = Interval(256, 243)
    public static let pythagoreanApotome  = Interval(2187, 2048)
    public static let harmonicSeventh     = Interval(7, 4)
    public static let septimalMinorThird  = Interval(7, 6)

    // Exact commas ($3^{12}/2^{19}$, $81/80$, $\kappa_P / \kappa_S$, etc.)
    public static let syntonicComma       = Interval(81, 80)
    public static let pythagoreanComma    = Interval(531_441, 524_288)
    public static let schisma             = Interval(32_805, 32_768)
    public static let diesis              = Interval(128, 125)
    public static let diaschisma          = Interval(2048, 2025)
    public static let septimalComma       = Interval(64, 63)
}

// MARK: - Exact Algebraic Multiplicative Group Operations

extension Interval {
    @inlinable
    public static func * (lhs: Self, rhs: Self) -> Self {
        Self(radical: lhs.radical * rhs.radical)
    }

    @inlinable
    public static func *= (lhs: inout Self, rhs: Self) {
        lhs = lhs * rhs
    }

    @inlinable
    public static func / (lhs: Self, rhs: Self) -> Self {
        Self(radical: lhs.radical / rhs.radical)
    }

    @inlinable
    public static func /= (lhs: inout Self, rhs: Self) {
        lhs = lhs / rhs
    }

    /// Exact multiplicative inverse `1 / self`.
    @inlinable
    public var inverted: Self {
        Self(radical: radical.inverse)
    }

    /// Exact rational power `self^{exponent}`.
    @inlinable
    public func pow(_ exponent: Rational128) -> Self {
        Self(radical: radical.pow(exponent))
    }

    /// Exact integer power `self^{exponent}`.
    @inlinable
    public func pow(_ exponent: Int) -> Self {
        Self(radical: radical.pow(Rational128(numerator: Int64(exponent), denominator: 1)))
    }

    /// Multiplies `self` by `2^{octaves}` in $O(k)$ without prime factorization.
    @inlinable
    public func shiftedOctaves(_ octaves: Int) -> Self {
        Self(radical: radical.shiftedTwoPower(Rational128(numerator: Int64(octaves), denominator: 1)))
    }

    /// Reduces `self` into exact octave-equivalence `self == interval * 2^{octaves}` with `interval` in `[1, 2)`.
    @inlinable
    public func octaveNormalized() -> (interval: Self, octaves: Int) {
        let (norm, oct) = radical.octaveNormalized()
        return (Self(radical: norm), oct)
    }

    /// `true` iff all prime exponents in `self` are integers.
    @inlinable
    public var isRational: Bool {
        radical.isRational
    }

    /// Exact reduced `Rational128` when `isRational` and numerator/denominator fit `Int64`, else `nil`.
    @inlinable
    public var exactRational: Rational128? {
        radical.exactRational()
    }
}

// MARK: - Floating-Point Quantization Boundary (FP64)

extension Interval {
    /// IEEE-754 `Float64` frequency ratio (`0.5 ULP` exact division for 53-bit rationals & quadratic surds).
    @inlinable
    public var ratio: Float64 {
        Float64(radical)
    }

    /// Base-2 logarithm `log2(ratio)` in octaves.
    @inlinable
    public var log2Ratio: Float64 {
        radical.log2Magnitude
    }

    /// Logarithmic interval width in cents (`1200 * log2(ratio)`).
    @inlinable
    public var cents: Float64 {
        1200.0 * radical.log2Magnitude
    }

    /// Logarithmic interval width in 12-TET semitones (`12 * log2(ratio)`).
    @inlinable
    public var semitones: Float64 {
        12.0 * radical.log2Magnitude
    }
}

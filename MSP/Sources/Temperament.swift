//
//  Temperament.swift
//  MUTE.MSP — Exact Periodic Musical Temperament, Circle-of-Fifths Solver & Pitch Queries
//

import Numerics

/// Instrument-agnostic periodic musical temperament or scale with exact symbolic `Interval` degrees.
///
/// Every scale step and every two-note vibration ratio is evaluated algebraically in `Radical128`
/// without intermediate floating-point quantization; conversion to `Float64` [Hz] occurs only
/// at the final `.frequency(...)` / `.frequencies(...)` query boundary.
public struct Temperament: Hashable, Sendable {
    public let name: String
    public let period: Interval
    public let degrees: [Interval]

    /// Number of scale divisions per `period` (`degrees.count >= 1`).
    @inlinable
    public var divisionCount: Int {
        degrees.count
    }

    /// Creates a temperament over `[1, period)` starting at `degrees[0] == .unison`.
    public init(name: String, degrees: [Interval], period: Interval = .octave) {
        precondition(!degrees.isEmpty, "Temperament requires at least one degree")
        precondition(period > .unison, "Temperament period must be strictly greater than unison (1)")
        precondition(degrees[0] == .unison, "Temperament degrees[0] must be unison (1)")
        precondition(
            degrees.allSatisfy { $0 >= .unison && $0 < period },
            "All temperament degrees must lie strictly within [1, period)"
        )
        self.name = name
        self.period = period
        self.degrees = degrees
    }

    // MARK: - Equal Division & Circle-of-Fifths Generators

    /// Equal division of `period` into `divisions` logarithmically equal steps:
    /// $d_k = \text{period}^{k / \text{divisions}}$ for $k \in 0..<\text{divisions}$.
    public static func equalDivision(
        name: String? = nil,
        of period: Interval = .octave,
        divisions: Int
    ) -> Temperament {
        precondition(divisions >= 1, "equalDivision requires divisions >= 1")
        precondition(period > .unison, "equalDivision requires period > unison")
        let resolvedName: String = switch name {
        case .some(let custom):
            custom
        case .none:
            switch period {
            case .octave:  "\(divisions)-TET"
            case .tritave: "\(divisions)-EDT"
            default:       "\(divisions)-ED(\(period))"
            }
        }
        let degs = (0..<divisions).map { k -> Interval in
            switch k {
            case 0:
                return .unison
            default:
                let exp = Rational128(numerator: Int64(k), denominator: Int64(divisions))
                return period == .octave
                    ? Interval(radical: Radical128.one.shiftedTwoPower(exp))
                    : period.pow(exp)
            }
        }
        return Temperament(name: resolvedName, degrees: degs, period: period)
    }

    /// Builds a 12-tone octave temperament from the 12 fifths starting at tonic `C`:
    /// `0: C–G, 1: G–D, 2: D–A, 3: A–E, 4: E–B, 5: B–F♯, 6: F♯–C♯, 7: C♯–G♯, 8: G♯–E♭, 9: E♭–B♭, 10: B♭–F, 11: F–C`.
    ///
    /// - Parameter closingWolfIndex: When non-`nil` (e.g. `8` for `G♯–E♭` in Pythagorean and Meantone),
    ///   `fifths[closingWolfIndex]` is solved algebraically as $2^7 / \prod_{j \neq \text{wolf}} V_j$
    ///   so the 12-fifth circle closes to $128$ with zero error. When `nil`, preconditions that
    ///   $\prod_{j=0}^{11} V_j = 128$ holds identically.
    public static func circleOfFifths(
        name: String,
        fifthsFromC: [Interval],
        closingWolfIndex: Int? = nil
    ) -> Temperament {
        precondition(fifthsFromC.count == 12, "circleOfFifths requires 12 fifth intervals")
        let closedTarget = Interval(128, 1)
        var fifths = fifthsFromC
        switch closingWolfIndex {
        case .some(let wolfIndex):
            precondition((0..<12).contains(wolfIndex), "closingWolfIndex must lie in 0..<12")
            var otherProduct: Interval = .unison
            for idx in 0..<12 where idx != wolfIndex {
                otherProduct *= fifths[idx]
            }
            fifths[wolfIndex] = closedTarget / otherProduct
        case .none:
            let totalProduct = fifths.reduce(Interval.unison, *)
            precondition(
                totalProduct == closedTarget,
                "12-fifth circle does not close to 2^7 = 128 (got \(totalProduct))"
            )
        }

        var degs = Array<Interval>(repeating: .unison, count: 12)
        var acc: Interval = .unison
        for idx in 0..<12 {
            degs[(7 * idx) % 12] = acc.octaveNormalized().interval
            acc *= fifths[idx]
        }
        return Temperament(name: name, degrees: degs, period: .octave)
    }

    // MARK: - Exact Scale Step, 2-Note Vibration Ratio & FP64 Pitch Queries

    /// Exact interval from tonic (`step 0`) to arbitrary signed scale step `stepFromRoot`
    /// using Euclidean floor division `stepFromRoot = q * N + r` ($0 \le r < N$).
    public func degreeInterval(_ stepFromRoot: Int) -> Interval {
        let n = degrees.count
        let (q0, r0) = stepFromRoot.quotientAndRemainder(dividingBy: n)
        let q: Int
        let r: Int
        switch r0 < 0 {
        case true:
            q = q0 - 1
            r = r0 + n
        case false:
            q = q0
            r = r0
        }
        let base = degrees[r]
        switch q {
        case 0:
            return base
        default:
            return period == .octave ? base.shiftedOctaves(q) : (base * period.pow(q))
        }
    }

    /// Exact, unquantized vibration ratio $f(\text{targetNote}) / f(\text{sourceNote})$ between any two scale notes.
    public func exactRatio(
        from sourceNote: Int,
        to targetNote: Int,
        rootNote: Int = 60
    ) -> Interval {
        switch sourceNote == targetNote {
        case true:
            return .unison
        case false:
            return degreeInterval(targetNote - rootNote) / degreeInterval(sourceNote - rootNote)
        }
    }

    /// Exact, unquantized vibration ratio between any two MIDI notes under tonic pitch class `root`.
    @inlinable
    public func exactRatio(
        fromMIDI sourceMIDI: Int,
        toMIDI targetMIDI: Int,
        root: PitchClass = .c
    ) -> Interval {
        exactRatio(from: sourceMIDI, to: targetMIDI, rootNote: 60 + root.rawValue)
    }

    /// Evaluates the exact `Float64` frequency [Hz] of `note` anchored to `(referenceNote, referenceHz)`.
    ///
    /// When `note == referenceNote`, `exactRatio == .unison`, guaranteeing exact `referenceHz`
    /// across all temperaments and all tonic roots.
    @inlinable
    public func frequency(
        ofNote note: Int,
        rootNote: Int = 60,
        referenceNote: Int = 69,
        referenceHz: Float64 = 440.0
    ) -> Float64 {
        switch note == referenceNote {
        case true:
            return referenceHz
        case false:
            return referenceHz * exactRatio(from: referenceNote, to: note, rootNote: rootNote).ratio
        }
    }

    /// Evaluates the exact `Float64` frequency [Hz] of MIDI note `midi` under tonic `root` and concert reference `(referenceMIDI, referenceHz)`.
    @inlinable
    public func frequency(
        ofMIDI midi: Int,
        root: PitchClass = .c,
        referenceMIDI: Int = 69,
        referenceHz: Float64 = 440.0
    ) -> Float64 {
        frequency(
            ofNote: midi,
            rootNote: 60 + root.rawValue,
            referenceNote: referenceMIDI,
            referenceHz: referenceHz
        )
    }

    /// Evaluates exact `Float64` frequencies [Hz] across `midiRange` under tonic `root` and concert reference `(referenceMIDI, referenceHz)`.
    public func frequencies(
        midiRange: ClosedRange<Int>,
        root: PitchClass = .c,
        referenceMIDI: Int = 69,
        referenceHz: Float64 = 440.0
    ) -> [Float64] {
        let rootNote = 60 + root.rawValue
        let refInterval = degreeInterval(referenceMIDI - rootNote)
        var out = Array<Float64>()
        out.reserveCapacity(midiRange.count)
        for midi in midiRange {
            switch midi == referenceMIDI {
            case true:
                out.append(referenceHz)
            case false:
                let ratio = (degreeInterval(midi - rootNote) / refInterval).ratio
                out.append(referenceHz * ratio)
            }
        }
        return out
    }
}

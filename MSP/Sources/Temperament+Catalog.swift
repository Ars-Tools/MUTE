//
//  Temperament+Catalog.swift
//  MUTE.MSP — Standard Music-Theory Temperament & Scale Catalog
//

import Numerics

extension Temperament {
    // MARK: - Equal Divisions

    /// 12-tone equal temperament (`12-TET`, $2^{k/12}$).
    public static let equal12: Temperament = .equalDivision(name: "12-TET", of: .octave, divisions: 12)

    /// Bohlen–Pierce 13-step equal division of the tritave (`13-EDT`, $3^{k/13}$).
    public static let bohlenPierce: Temperament = .equalDivision(name: "Bohlen-Pierce", of: .tritave, divisions: 13)

    // MARK: - Pythagorean & Just Intonation

    /// 3-limit Pythagorean tuning: 11 pure `3/2` fifths (`E♭..G♯`) with exact wolf `G♯–E♭` $= 262\,144 / 177\,147$.
    public static let pythagorean: Temperament = .circleOfFifths(
        name: "Pythagorean",
        fifthsFromC: Array(repeating: .fifth, count: 12),
        closingWolfIndex: 8
    )

    /// 5-limit Ptolemaic intensive diatonic + symmetric chromatic Just Intonation:
    /// `[1, 16/15, 9/8, 6/5, 5/4, 4/3, 45/32, 3/2, 8/5, 5/3, 9/5, 15/8]`.
    public static let justIntonation: Temperament = Temperament(
        name: "5-Limit Just Intonation",
        degrees: [
            .unison,
            Interval(16, 15),
            Interval(9, 8),
            Interval(6, 5),
            Interval(5, 4),
            Interval(4, 3),
            Interval(45, 32),
            Interval(3, 2),
            Interval(8, 5),
            Interval(5, 3),
            Interval(9, 5),
            Interval(15, 8),
        ]
    )

    /// 7-limit Septimal Just Intonation:
    /// `[1, 15/14, 9/8, 6/5, 5/4, 4/3, 7/5, 3/2, 8/5, 5/3, 7/4, 15/8]`.
    public static let septimalJust: Temperament = Temperament(
        name: "7-Limit Septimal Just",
        degrees: [
            .unison,
            Interval(15, 14),
            Interval(9, 8),
            Interval(6, 5),
            Interval(5, 4),
            Interval(4, 3),
            Interval(7, 5),
            Interval(3, 2),
            Interval(8, 5),
            Interval(5, 3),
            Interval(7, 4),
            Interval(15, 8),
        ]
    )

    // MARK: - Regular Meantone Family

    /// Regular meantone temperament with 11 fifths tempered by `commaFraction` of the syntonic comma ($81/80$)
    /// and exact algebraic closing wolf at `G♯–E♭` (index `8`).
    public static func meantone(
        commaFraction: Rational128,
        name: String? = nil
    ) -> Temperament {
        let temperedFifth = Interval.fifth / Interval.syntonicComma.pow(commaFraction)
        let resolvedName: String = switch name {
        case .some(let custom):
            custom
        case .none:
            "\(commaFraction.numerator)/\(commaFraction.denominator)-Comma Meantone"
        }
        return .circleOfFifths(
            name: resolvedName,
            fifthsFromC: Array(repeating: temperedFifth, count: 12),
            closingWolfIndex: 8
        )
    }

    /// Pietro Aaron (1523) `1/4`-comma meantone: 8 exact `5/4` pure major thirds (`5^(1/4)` fifths).
    public static let quarterCommaMeantone: Temperament = .meantone(
        commaFraction: Rational128(numerator: 1, denominator: 4),
        name: "1/4-Comma Meantone"
    )

    /// `1/6`-comma meantone (Silbermann / Baroque organ & string continuo temperament).
    public static let sixthCommaMeantone: Temperament = .meantone(
        commaFraction: Rational128(numerator: 1, denominator: 6),
        name: "1/6-Comma Meantone"
    )

    /// Salinas `1/3`-comma meantone: pure `6/5` minor thirds.
    public static let thirdCommaMeantone: Temperament = .meantone(
        commaFraction: Rational128(numerator: 1, denominator: 3),
        name: "1/3-Comma Meantone"
    )

    // MARK: - Circulating Well Temperaments (Zero Wolf, Exact Circle Closure)

    /// Francesco Antonio Vallotti (1754): 6 fifths `F–C–G–D–A–E–B` (indices `11, 0, 1, 2, 3, 4`)
    /// narrowed by $1/6$ Pythagorean comma, 6 pure `3/2` fifths (`B–F♯–C♯–G♯–E♭–B♭–F`).
    public static let vallotti: Temperament = {
        let sixthPC = Interval.pythagoreanComma.pow(Rational128(numerator: 1, denominator: 6))
        let narrowed = Interval.fifth / sixthPC
        var fifths = Array<Interval>(repeating: .fifth, count: 12)
        for idx in [11, 0, 1, 2, 3, 4] {
            fifths[idx] = narrowed
        }
        return .circleOfFifths(name: "Vallotti", fifthsFromC: fifths, closingWolfIndex: nil)
    }()

    /// Thomas Young No. 2 (1800): 6 fifths `C–G–D–A–E–B–F♯` (indices `0, 1, 2, 3, 4, 5`)
    /// narrowed by $1/6$ Pythagorean comma, 6 pure `3/2` fifths (`F♯–C♯–G♯–E♭–B♭–F–C`).
    public static let youngII: Temperament = {
        let sixthPC = Interval.pythagoreanComma.pow(Rational128(numerator: 1, denominator: 6))
        let narrowed = Interval.fifth / sixthPC
        var fifths = Array<Interval>(repeating: .fifth, count: 12)
        for idx in 0...5 {
            fifths[idx] = narrowed
        }
        return .circleOfFifths(name: "Young II", fifthsFromC: fifths, closingWolfIndex: nil)
    }()

    /// Andreas Werckmeister III (1691): 4 fifths `C–G, G–D, D–A, B–F♯` (indices `0, 1, 2, 5`)
    /// narrowed by $1/4$ Pythagorean comma, remaining 8 fifths pure `3/2`.
    public static let werckmeisterIII: Temperament = {
        let quarterPC = Interval.pythagoreanComma.pow(Rational128(numerator: 1, denominator: 4))
        let narrowed = Interval.fifth / quarterPC
        var fifths = Array<Interval>(repeating: .fifth, count: 12)
        for idx in [0, 1, 2, 5] {
            fifths[idx] = narrowed
        }
        return .circleOfFifths(name: "Werckmeister III", fifthsFromC: fifths, closingWolfIndex: nil)
    }()

    /// Johann Philipp Kirnberger II (1771): `D–A, A–E` (indices `2, 3`) narrowed by $1/2$ syntonic comma,
    /// `F♯–C♯` (index `6`) narrowed by the schisma ($32\,805 / 32\,768$), remaining 9 fifths pure `3/2`.
    public static let kirnbergerII: Temperament = {
        let halfSC = Interval.syntonicComma.pow(Rational128(numerator: 1, denominator: 2))
        let narrowedSC = Interval.fifth / halfSC
        var fifths = Array<Interval>(repeating: .fifth, count: 12)
        fifths[2] = narrowedSC
        fifths[3] = narrowedSC
        fifths[6] = Interval.fifth / Interval.schisma
        return .circleOfFifths(name: "Kirnberger II", fifthsFromC: fifths, closingWolfIndex: nil)
    }()

    /// Johann Philipp Kirnberger III (1779): `C–G, G–D, D–A, A–E` (indices `0, 1, 2, 3`) narrowed by
    /// $1/4$ syntonic comma (yielding exact `5/4` `C–E`), `F♯–C♯` (index `6`) narrowed by the schisma
    /// ($16\,384 / 10\,935$), remaining 7 fifths pure `3/2`.
    public static let kirnbergerIII: Temperament = {
        let quarterSC = Interval.syntonicComma.pow(Rational128(numerator: 1, denominator: 4))
        let narrowedSC = Interval.fifth / quarterSC
        var fifths = Array<Interval>(repeating: .fifth, count: 12)
        for idx in 0...3 {
            fifths[idx] = narrowedSC
        }
        fifths[6] = Interval.fifth / Interval.schisma
        return .circleOfFifths(name: "Kirnberger III", fifthsFromC: fifths, closingWolfIndex: nil)
    }()
}

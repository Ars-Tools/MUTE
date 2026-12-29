//
//  MSPTests.swift
//  MUTE.MSPTests — Exact Unquantized Musical Intervals, Commas & Temperament Verification
//

import Testing
import MSP

@Suite("MUTE.MSP Musical Symbol Processing")
struct MSPTests {

    @Test("PitchClass wrapping, MIDI mapping, and accidental spellings")
    func pitchClassMappingAndSpellings() {
        #expect(PitchClass.allCases.count == 12)
        #expect(PitchClass(midiNote: 60) == .c)
        #expect(PitchClass(midiNote: 69) == .a)
        #expect(PitchClass(midiNote: 21) == .a)
        #expect(PitchClass(midiNote: 108) == .c)
        #expect(PitchClass(wrapping: -1) == .b)
        #expect(PitchClass(wrapping: -12) == .c)
        #expect(PitchClass(wrapping: -15) == .a)

        #expect(PitchClass.cSharp.sharpName == "C♯")
        #expect(PitchClass.cSharp.flatName == "D♭")
        #expect(PitchClass.eFlat.sharpName == "D♯")
        #expect(PitchClass.eFlat.flatName == "E♭")
        #expect(PitchClass.aFlat.sharpName == "G♯")
        #expect(PitchClass.aFlat.flatName == "A♭")
        #expect(PitchClass.c < PitchClass.b)
    }

    @Test("Exact Interval algebra and fundamental comma identities")
    func exactIntervalAndCommaIdentities() {
        // Syntonic comma: (3/2)^4 / (4 * 5/4) == 81/80
        let fourFifthsNormalized = Interval.fifth.pow(4).shiftedOctaves(-2)
        #expect(fourFifthsNormalized / Interval.majorThird == .syntonicComma)
        #expect((fourFifthsNormalized / Interval.majorThird).exactRational == Rational128(numerator: 81, denominator: 80))

        // Pythagorean comma: (3/2)^12 / 2^7 == 531_441 / 524_288
        let twelveFifths = Interval.fifth.pow(12)
        let sevenOctaves = Interval.octave.pow(7)
        #expect(twelveFifths / sevenOctaves == .pythagoreanComma)
        #expect(Interval.pythagoreanComma.exactRational == Rational128(numerator: 531_441, denominator: 524_288))

        // Schisma: pythagoreanComma / syntonicComma == 32_805 / 32_768
        #expect(Interval.pythagoreanComma / Interval.syntonicComma == .schisma)
        #expect(Interval.schisma.exactRational == Rational128(numerator: 32_805, denominator: 32_768))

        // Diesis: octave / (5/4)^3 == 128/125
        #expect(Interval.octave / Interval.majorThird.pow(3) == .diesis)
        #expect(Interval.diesis.exactRational == Rational128(numerator: 128, denominator: 125))

        // Diaschisma: syntonicComma / schisma^-1 -> 2^11 / (3^4 * 5^2) == 2048/2025
        #expect(Interval.octave / (Interval.fifth.pow(4).shiftedOctaves(-2) * Interval.majorThird.pow(2)) == .diaschisma)
        #expect(Interval.diaschisma.exactRational == Rational128(numerator: 2048, denominator: 2025))

        // Septimal comma (Archytas): (16/9) / (7/4) == 64/63
        let pythagMinorSeventh = Interval.fourth.pow(2)
        #expect(pythagMinorSeventh / Interval.harmonicSeventh == .septimalComma)
        #expect(Interval.septimalComma.exactRational == Rational128(numerator: 64, denominator: 63))

        // Pythagorean apotome * limma == 9/8 major whole tone
        #expect(Interval.pythagoreanApotome * Interval.pythagoreanLimma == .majorWholeTone)
        // Diatonic semitone * chromatic semitone == 10/9 minor whole tone
        #expect(Interval.diatonicSemitone * Interval.chromaticSemitone == .minorWholeTone)
        // Major third * minor third == fifth; fifth * fourth == octave
        #expect(Interval.majorThird * Interval.minorThird == .fifth)
        #expect(Interval.fifth * Interval.fourth == .octave)
        #expect(Interval.fifth.inverted * Interval.fifth == .unison)

        // FP64 boundary properties
        #expect(Interval.octave.ratio == 2.0)
        #expect(Interval.octave.log2Ratio == 1.0)
        #expect(Interval.octave.cents == 1200.0)
        #expect(Interval.octave.semitones == 12.0)
        #expect(Interval.fifth.ratio == 1.5)
    }

    @Test("Pythagorean tuning: 12 rational degrees, 11 exact 3/2 fifths, and exact 262144/177147 wolf")
    func pythagoreanExactness() {
        let pyth = Temperament.pythagorean
        #expect(pyth.divisionCount == 12)
        for deg in pyth.degrees {
            #expect(deg.isRational)
            #expect(deg.exactRational != nil)
        }

        // Circle-of-fifths MIDI start notes in [60, 71]:
        // 0:C(60), 1:G(67), 2:D(62), 3:A(69), 4:E(64), 5:B(71), 6:F♯(66), 7:C♯(61), 8:G♯(68), 9:E♭(63), 10:B♭(70), 11:F(65)
        for idx in 0..<12 {
            let startMIDI = 60 + ((7 * idx) % 12)
            let endMIDI = startMIDI + 7
            let ratio = pyth.exactRatio(fromMIDI: startMIDI, toMIDI: endMIDI)
            switch idx {
            case 8:
                // Wolf G♯4 (68) -> E♭5 (75) == 2^18 / 3^11 == 262_144 / 177_147
                #expect(startMIDI == 68 && endMIDI == 75)
                #expect(ratio.exactRational == Rational128(numerator: 262_144, denominator: 177_147))
            default:
                #expect(ratio.exactRational == Rational128(numerator: 3, denominator: 2))
            }
        }
    }

    @Test("5-limit and 7-limit Just Intonation exact ratios across roots and A4=440 reference")
    func justIntonationExactness() {
        let ji5 = Temperament.justIntonation
        #expect(ji5.exactRatio(fromMIDI: 60, toMIDI: 64).exactRational == Rational128(numerator: 5, denominator: 4))
        #expect(ji5.exactRatio(fromMIDI: 60, toMIDI: 67).exactRational == Rational128(numerator: 3, denominator: 2))
        #expect(ji5.exactRatio(fromMIDI: 65, toMIDI: 69).exactRational == Rational128(numerator: 5, denominator: 4))
        #expect(ji5.exactRatio(fromMIDI: 67, toMIDI: 71).exactRational == Rational128(numerator: 5, denominator: 4))

        // Anchored at A4 = 440 Hz: F4 -> A4 is exact 5/4 -> F4 = 440 * 4/5 = 352.0 Hz
        let f4Hz = ji5.frequency(ofMIDI: 65, root: .c, referenceMIDI: 69, referenceHz: 440.0)
        let a4Hz = ji5.frequency(ofMIDI: 69, root: .c, referenceMIDI: 69, referenceHz: 440.0)
        #expect(a4Hz == 440.0)
        #expect(f4Hz == 352.0)

        // Transposed to root G: G4 (67) -> B4 (71) == 5/4, G4 (67) -> D5 (74) == 3/2
        #expect(ji5.exactRatio(fromMIDI: 67, toMIDI: 71, root: .g).exactRational == Rational128(numerator: 5, denominator: 4))
        #expect(ji5.exactRatio(fromMIDI: 67, toMIDI: 74, root: .g).exactRational == Rational128(numerator: 3, denominator: 2))
        #expect(ji5.frequency(ofMIDI: 69, root: .g, referenceMIDI: 69, referenceHz: 440.0) == 440.0)

        // 7-limit Septimal Just: C4 (60) -> B♭4 (70) == 7/4, E4 (64) -> G4 (67) == 6/5, D4 (62) -> F4 (65) == 32/27 -> (4/3)/(9/8) = 32/27, C4 -> F♯4 == 7/5
        let ji7 = Temperament.septimalJust
        #expect(ji7.exactRatio(fromMIDI: 60, toMIDI: 70).exactRational == Rational128(numerator: 7, denominator: 4))
        #expect(ji7.exactRatio(fromMIDI: 60, toMIDI: 66).exactRational == Rational128(numerator: 7, denominator: 5))
    }

    @Test("Quarter-, Third-, and Sixth-Comma Meantone exact pure thirds with 0 ULP error")
    func meantoneExactThirds() {
        let qcm = Temperament.quarterCommaMeantone
        // All 8 major thirds: E♭–G, B♭–D, F–A, C–E, G–B, D–F♯, A–C♯, E–G♯
        let eightMajorThirdBases = [63, 70, 65, 60, 67, 62, 69, 64]
        for base in eightMajorThirdBases {
            let third = qcm.exactRatio(fromMIDI: base, toMIDI: base + 4)
            #expect(third.isRational)
            #expect(third.exactRational == Rational128(numerator: 5, denominator: 4))
            #expect(third.ratio == 1.25)
        }

        // Diminished fourth G♯4 (68) -> C5 (72) == diesis * 5/4 == (128/125) * (5/4) == 32/25
        let wolfThird = qcm.exactRatio(fromMIDI: 68, toMIDI: 72)
        #expect(wolfThird.exactRational == Rational128(numerator: 32, denominator: 25))

        // 1/3-Comma Meantone has exact 6/5 pure minor thirds (e.g. C–E♭, G–B♭, D–F, A–C, E–G, B–D, F♯–A, C♯–E, G♯–B)
        let tcm = Temperament.thirdCommaMeantone
        for minorBase in [60, 67, 62, 69, 64, 71, 66, 61, 68] {
            let minorThird = tcm.exactRatio(fromMIDI: minorBase, toMIDI: minorBase + 3)
            #expect(minorThird.exactRational == Rational128(numerator: 6, denominator: 5))
        }

        // 1/6-Comma Meantone closes octave identically
        let scm = Temperament.sixthCommaMeantone
        #expect(scm.exactRatio(fromMIDI: 60, toMIDI: 72) == .octave)
    }

    @Test("Kirnberger II & III exact rational thirds, schismatic fifth, and 7/9 pure fifths")
    func kirnbergerExactness() {
        let k3 = Temperament.kirnbergerIII
        // C4 -> E4 is exact 5/4
        #expect(k3.exactRatio(fromMIDI: 60, toMIDI: 64).exactRational == Rational128(numerator: 5, denominator: 4))
        // F♯4 (66) -> C♯5 (73) is exact (3/2) / (32805/32768) == 16_384 / 10_935
        #expect(k3.exactRatio(fromMIDI: 66, toMIDI: 73).exactRational == Rational128(numerator: 16_384, denominator: 10_935))
        // Remaining 7 fifths (indices 4, 5, 7, 8, 9, 10, 11) are exact 3/2
        for pureIdx in [4, 5, 7, 8, 9, 10, 11] {
            let m0 = 60 + ((7 * pureIdx) % 12)
            #expect(k3.exactRatio(fromMIDI: m0, toMIDI: m0 + 7).exactRational == Rational128(numerator: 3, denominator: 2))
        }

        let k2 = Temperament.kirnbergerII
        #expect(k2.exactRatio(fromMIDI: 60, toMIDI: 64).exactRational == Rational128(numerator: 5, denominator: 4))
        #expect(k2.exactRatio(fromMIDI: 66, toMIDI: 73).exactRational == Rational128(numerator: 16_384, denominator: 10_935))
        for pureIdx in [0, 1, 4, 5, 7, 8, 9, 10, 11] {
            let m0 = 60 + ((7 * pureIdx) % 12)
            #expect(k2.exactRatio(fromMIDI: m0, toMIDI: m0 + 7).exactRational == Rational128(numerator: 3, denominator: 2))
        }
    }

    @Test("Circulating well temperaments, equal divisions (12-TET, 31-TET, Bohlen-Pierce), and exact reference pitch")
    func wellTemperamentsAndEqualDivisions() {
        let octaveTemperaments: [Temperament] = [
            .equal12,
            .pythagorean,
            .justIntonation,
            .septimalJust,
            .quarterCommaMeantone,
            .sixthCommaMeantone,
            .thirdCommaMeantone,
            .vallotti,
            .youngII,
            .werckmeisterIII,
            .kirnbergerII,
            .kirnbergerIII,
        ]

        for temp in octaveTemperaments {
            // Exact octave closure across negative and positive MIDI notes
            #expect(temp.exactRatio(fromMIDI: 60, toMIDI: 72) == .octave)
            #expect(temp.exactRatio(fromMIDI: 21, toMIDI: 33) == .octave)
            #expect(temp.exactRatio(fromMIDI: -12, toMIDI: 0) == .octave)

            // Exact reference pitch (442.0 Hz at MIDI 69) across ALL 12 roots!
            for root in PitchClass.allCases {
                let ref = temp.frequency(ofMIDI: 69, root: root, referenceMIDI: 69, referenceHz: 442.0)
                #expect(ref == 442.0)
            }

            // Batch frequencies(midiRange:) matches individual frequency(ofMIDI:) bit-for-bit
            let batch = temp.frequencies(midiRange: 21...108, root: .d, referenceMIDI: 69, referenceHz: 442.0)
            #expect(batch.count == 88)
            for (offset, hz) in batch.enumerated() {
                let expected = temp.frequency(ofMIDI: 21 + offset, root: .d, referenceMIDI: 69, referenceHz: 442.0)
                #expect(hz == expected)
            }
        }

        // Check Vallotti, Young II, Werckmeister III pure fifth subsets
        for pureIdx in 5...10 {
            let m0 = 60 + ((7 * pureIdx) % 12)
            #expect(Temperament.vallotti.exactRatio(fromMIDI: m0, toMIDI: m0 + 7) == .fifth)
        }
        for pureIdx in 6...11 {
            let m0 = 60 + ((7 * pureIdx) % 12)
            #expect(Temperament.youngII.exactRatio(fromMIDI: m0, toMIDI: m0 + 7) == .fifth)
        }
        for pureIdx in [3, 4, 6, 7, 8, 9, 10, 11] {
            let m0 = 60 + ((7 * pureIdx) % 12)
            #expect(Temperament.werckmeisterIII.exactRatio(fromMIDI: m0, toMIDI: m0 + 7) == .fifth)
        }

        // 31-TET (Huygens / Fokker)
        let tet31 = Temperament.equalDivision(of: .octave, divisions: 31)
        #expect(tet31.name == "31-TET")
        #expect(tet31.divisionCount == 31)
        #expect(tet31.exactRatio(from: 60, to: 91, rootNote: 60) == .octave)
        #expect(abs(tet31.exactRatio(from: 60, to: 70, rootNote: 60).cents - (12000.0 / 31.0)) < 1e-12)

        // Bohlen–Pierce (13-EDT: tritave = 3)
        let bp = Temperament.bohlenPierce
        #expect(bp.divisionCount == 13)
        #expect(bp.period == .tritave)
        #expect(bp.exactRatio(fromMIDI: 60, toMIDI: 73) == .tritave)
        #expect(bp.exactRatio(fromMIDI: 47, toMIDI: 60) == .tritave)
        for root in PitchClass.allCases {
            #expect(bp.frequency(ofMIDI: 69, root: root, referenceMIDI: 69, referenceHz: 442.0) == 442.0)
        }
    }
}

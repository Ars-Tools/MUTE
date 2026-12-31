//
//  Model+Cascade+Design+Rn.swift
//  MUTE.FSP — Sample-Rate-Deferred (`Rn`) Control-Rate Biquad Cascade Design
//

import Accelerate
import CLK
import DSP
import Signal

extension Model.Cascade {
	public struct Rn: Sendable {
		@usableFromInline
		let rawValue: [Section]

		public init(rawValue: [Section]) {
			self.rawValue = rawValue
		}

		public struct Section: Sendable {
			@usableFromInline
			let closure: @Sendable (CMTime) -> AnySignal<Model.Biquad>

			public init(closure: @escaping @Sendable (CMTime) -> AnySignal<Model.Biquad>) {
				self.closure = closure
			}
		}
	}
}

extension Model.Cascade.Rn: DSP.Filter.BiquadSeries {
	public typealias BiquadSeriesCollection = CollectionOfOne<(b: SIMD3<Float64>, a: SIMD3<Float64>)>
	public typealias BiquadSeriesCoefficients = MergeSignal<(Range<Int>, BiquadSeriesCollection)>
	public typealias A = [Float64]
	public typealias B = [Float64]
	public typealias Scalar = Float64

	@inlinable
	public var count: Int { rawValue.count }

	@inlinable
	public func coefficients(for Tₛ: CMTime) -> BiquadSeriesCoefficients {
		MergeSignal(
			rawValue.enumerated().map { idx, section in
				let range = idx..<(idx + 1)
				return section.closure(Tₛ).map { (range, CollectionOfOne((b: $0.b, a: $0.a))) }
			}
		)
	}
}

// MARK: - BPF / LPF / HPF / APF / BSF

extension Model.Cascade.Rn.Section {
	// BPF
	public static func bpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(Q)
		return Self { Tₛ in latest.map { Model.Biquad.BPF(ω₀: $0.increment(for: Tₛ), Q: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func bpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64) -> Self { bpf(ω₀: ω₀, Q: JustSignal(Q)) }
	@inlinable public static func bpf<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>) -> Self { bpf(ω₀: JustSignal(ω₀), Q: Q) }
	@inlinable public static func bpf<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64) -> Self { bpf(ω₀: JustSignal(ω₀), Q: JustSignal(Q)) }

	public static func bpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(BW)
		return Self { Tₛ in latest.map { Model.Biquad.BPF(ω₀: $0.increment(for: Tₛ), BW: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func bpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64) -> Self { bpf(ω₀: ω₀, BW: JustSignal(BW)) }
	@inlinable public static func bpf<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>) -> Self { bpf(ω₀: JustSignal(ω₀), BW: BW) }
	@inlinable public static func bpf<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64) -> Self { bpf(ω₀: JustSignal(ω₀), BW: JustSignal(BW)) }

	// LPF
	public static func lpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(Q)
		return Self { Tₛ in latest.map { Model.Biquad.LPF(ω₀: $0.increment(for: Tₛ), Q: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func lpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64) -> Self { lpf(ω₀: ω₀, Q: JustSignal(Q)) }
	@inlinable public static func lpf<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>) -> Self { lpf(ω₀: JustSignal(ω₀), Q: Q) }
	@inlinable public static func lpf<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64) -> Self { lpf(ω₀: JustSignal(ω₀), Q: JustSignal(Q)) }

	public static func lpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(BW)
		return Self { Tₛ in latest.map { Model.Biquad.LPF(ω₀: $0.increment(for: Tₛ), BW: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func lpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64) -> Self { lpf(ω₀: ω₀, BW: JustSignal(BW)) }
	@inlinable public static func lpf<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>) -> Self { lpf(ω₀: JustSignal(ω₀), BW: BW) }
	@inlinable public static func lpf<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64) -> Self { lpf(ω₀: JustSignal(ω₀), BW: JustSignal(BW)) }

	// HPF
	public static func hpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(Q)
		return Self { Tₛ in latest.map { Model.Biquad.HPF(ω₀: $0.increment(for: Tₛ), Q: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func hpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64) -> Self { hpf(ω₀: ω₀, Q: JustSignal(Q)) }
	@inlinable public static func hpf<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>) -> Self { hpf(ω₀: JustSignal(ω₀), Q: Q) }
	@inlinable public static func hpf<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64) -> Self { hpf(ω₀: JustSignal(ω₀), Q: JustSignal(Q)) }

	public static func hpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(BW)
		return Self { Tₛ in latest.map { Model.Biquad.HPF(ω₀: $0.increment(for: Tₛ), BW: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func hpf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64) -> Self { hpf(ω₀: ω₀, BW: JustSignal(BW)) }
	@inlinable public static func hpf<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>) -> Self { hpf(ω₀: JustSignal(ω₀), BW: BW) }
	@inlinable public static func hpf<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64) -> Self { hpf(ω₀: JustSignal(ω₀), BW: JustSignal(BW)) }

	// APF
	public static func apf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(Q)
		return Self { Tₛ in latest.map { Model.Biquad.APF(ω₀: $0.increment(for: Tₛ), Q: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func apf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64) -> Self { apf(ω₀: ω₀, Q: JustSignal(Q)) }
	@inlinable public static func apf<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>) -> Self { apf(ω₀: JustSignal(ω₀), Q: Q) }
	@inlinable public static func apf<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64) -> Self { apf(ω₀: JustSignal(ω₀), Q: JustSignal(Q)) }

	public static func apf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(BW)
		return Self { Tₛ in latest.map { Model.Biquad.APF(ω₀: $0.increment(for: Tₛ), BW: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func apf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64) -> Self { apf(ω₀: ω₀, BW: JustSignal(BW)) }
	@inlinable public static func apf<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>) -> Self { apf(ω₀: JustSignal(ω₀), BW: BW) }
	@inlinable public static func apf<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64) -> Self { apf(ω₀: JustSignal(ω₀), BW: JustSignal(BW)) }

	// BSF
	public static func bsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(Q)
		return Self { Tₛ in latest.map { Model.Biquad.BSF(ω₀: $0.increment(for: Tₛ), Q: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func bsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64) -> Self { bsf(ω₀: ω₀, Q: JustSignal(Q)) }
	@inlinable public static func bsf<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>) -> Self { bsf(ω₀: JustSignal(ω₀), Q: Q) }
	@inlinable public static func bsf<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64) -> Self { bsf(ω₀: JustSignal(ω₀), Q: JustSignal(Q)) }

	public static func bsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(BW)
		return Self { Tₛ in latest.map { Model.Biquad.BSF(ω₀: $0.increment(for: Tₛ), BW: $1) }.eraseToAnySignal() }
	}
	@inlinable public static func bsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64) -> Self { bsf(ω₀: ω₀, BW: JustSignal(BW)) }
	@inlinable public static func bsf<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>) -> Self { bsf(ω₀: JustSignal(ω₀), BW: BW) }
	@inlinable public static func bsf<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64) -> Self { bsf(ω₀: JustSignal(ω₀), BW: JustSignal(BW)) }
}

// MARK: - LSF / HSF / PEQ / EMA / RAW

extension Model.Cascade.Rn.Section {
	// LSF (Q / BW / S)
	public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>, dB: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(Q, dB)
		return Self { Tₛ in latest.map { Model.Biquad.LSF(ω₀: $0.increment(for: Tₛ), Q: $1, dB: $2) }.eraseToAnySignal() }
	}
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>, dB: Float64) -> Self { lsf(ω₀: ω₀, Q: Q, dB: JustSignal(dB)) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64, dB: some Signal<Float64>) -> Self { lsf(ω₀: ω₀, Q: JustSignal(Q), dB: dB) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64, dB: Float64) -> Self { lsf(ω₀: ω₀, Q: JustSignal(Q), dB: JustSignal(dB)) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>, dB: some Signal<Float64>) -> Self { lsf(ω₀: JustSignal(ω₀), Q: Q, dB: dB) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>, dB: Float64) -> Self { lsf(ω₀: JustSignal(ω₀), Q: Q, dB: JustSignal(dB)) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64, dB: some Signal<Float64>) -> Self { lsf(ω₀: JustSignal(ω₀), Q: JustSignal(Q), dB: dB) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64, dB: Float64) -> Self { lsf(ω₀: JustSignal(ω₀), Q: JustSignal(Q), dB: JustSignal(dB)) }

	public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>, dB: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(BW, dB)
		return Self { Tₛ in latest.map { Model.Biquad.LSF(ω₀: $0.increment(for: Tₛ), BW: $1, dB: $2) }.eraseToAnySignal() }
	}
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>, dB: Float64) -> Self { lsf(ω₀: ω₀, BW: BW, dB: JustSignal(dB)) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64, dB: some Signal<Float64>) -> Self { lsf(ω₀: ω₀, BW: JustSignal(BW), dB: dB) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64, dB: Float64) -> Self { lsf(ω₀: ω₀, BW: JustSignal(BW), dB: JustSignal(dB)) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>, dB: some Signal<Float64>) -> Self { lsf(ω₀: JustSignal(ω₀), BW: BW, dB: dB) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>, dB: Float64) -> Self { lsf(ω₀: JustSignal(ω₀), BW: BW, dB: JustSignal(dB)) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64, dB: some Signal<Float64>) -> Self { lsf(ω₀: JustSignal(ω₀), BW: JustSignal(BW), dB: dB) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64, dB: Float64) -> Self { lsf(ω₀: JustSignal(ω₀), BW: JustSignal(BW), dB: JustSignal(dB)) }

	public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: some Signal<Float64>, dB: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(S, dB)
		return Self { Tₛ in latest.map { Model.Biquad.LSF(ω₀: $0.increment(for: Tₛ), S: $1, dB: $2) }.eraseToAnySignal() }
	}
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: some Signal<Float64>, dB: Float64) -> Self { lsf(ω₀: ω₀, S: S, dB: JustSignal(dB)) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: Float64, dB: some Signal<Float64>) -> Self { lsf(ω₀: ω₀, S: JustSignal(S), dB: dB) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: Float64, dB: Float64) -> Self { lsf(ω₀: ω₀, S: JustSignal(S), dB: JustSignal(dB)) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, S: some Signal<Float64>, dB: some Signal<Float64>) -> Self { lsf(ω₀: JustSignal(ω₀), S: S, dB: dB) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, S: some Signal<Float64>, dB: Float64) -> Self { lsf(ω₀: JustSignal(ω₀), S: S, dB: JustSignal(dB)) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, S: Float64, dB: some Signal<Float64>) -> Self { lsf(ω₀: JustSignal(ω₀), S: JustSignal(S), dB: dB) }
	@inlinable public static func lsf<Freq: DSP.Frequency>(ω₀: Freq, S: Float64, dB: Float64) -> Self { lsf(ω₀: JustSignal(ω₀), S: JustSignal(S), dB: JustSignal(dB)) }

	// HSF (Q / BW / S)
	public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>, dB: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(Q, dB)
		return Self { Tₛ in latest.map { Model.Biquad.HSF(ω₀: $0.increment(for: Tₛ), Q: $1, dB: $2) }.eraseToAnySignal() }
	}
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>, dB: Float64) -> Self { hsf(ω₀: ω₀, Q: Q, dB: JustSignal(dB)) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64, dB: some Signal<Float64>) -> Self { hsf(ω₀: ω₀, Q: JustSignal(Q), dB: dB) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64, dB: Float64) -> Self { hsf(ω₀: ω₀, Q: JustSignal(Q), dB: JustSignal(dB)) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>, dB: some Signal<Float64>) -> Self { hsf(ω₀: JustSignal(ω₀), Q: Q, dB: dB) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>, dB: Float64) -> Self { hsf(ω₀: JustSignal(ω₀), Q: Q, dB: JustSignal(dB)) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64, dB: some Signal<Float64>) -> Self { hsf(ω₀: JustSignal(ω₀), Q: JustSignal(Q), dB: dB) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64, dB: Float64) -> Self { hsf(ω₀: JustSignal(ω₀), Q: JustSignal(Q), dB: JustSignal(dB)) }

	public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>, dB: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(BW, dB)
		return Self { Tₛ in latest.map { Model.Biquad.HSF(ω₀: $0.increment(for: Tₛ), BW: $1, dB: $2) }.eraseToAnySignal() }
	}
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>, dB: Float64) -> Self { hsf(ω₀: ω₀, BW: BW, dB: JustSignal(dB)) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64, dB: some Signal<Float64>) -> Self { hsf(ω₀: ω₀, BW: JustSignal(BW), dB: dB) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64, dB: Float64) -> Self { hsf(ω₀: ω₀, BW: JustSignal(BW), dB: JustSignal(dB)) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>, dB: some Signal<Float64>) -> Self { hsf(ω₀: JustSignal(ω₀), BW: BW, dB: dB) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>, dB: Float64) -> Self { hsf(ω₀: JustSignal(ω₀), BW: BW, dB: JustSignal(dB)) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64, dB: some Signal<Float64>) -> Self { hsf(ω₀: JustSignal(ω₀), BW: JustSignal(BW), dB: dB) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64, dB: Float64) -> Self { hsf(ω₀: JustSignal(ω₀), BW: JustSignal(BW), dB: JustSignal(dB)) }

	public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: some Signal<Float64>, dB: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(S, dB)
		return Self { Tₛ in latest.map { Model.Biquad.HSF(ω₀: $0.increment(for: Tₛ), S: $1, dB: $2) }.eraseToAnySignal() }
	}
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: some Signal<Float64>, dB: Float64) -> Self { hsf(ω₀: ω₀, S: S, dB: JustSignal(dB)) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: Float64, dB: some Signal<Float64>) -> Self { hsf(ω₀: ω₀, S: JustSignal(S), dB: dB) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: Float64, dB: Float64) -> Self { hsf(ω₀: ω₀, S: JustSignal(S), dB: JustSignal(dB)) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, S: some Signal<Float64>, dB: some Signal<Float64>) -> Self { hsf(ω₀: JustSignal(ω₀), S: S, dB: dB) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, S: some Signal<Float64>, dB: Float64) -> Self { hsf(ω₀: JustSignal(ω₀), S: S, dB: JustSignal(dB)) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, S: Float64, dB: some Signal<Float64>) -> Self { hsf(ω₀: JustSignal(ω₀), S: JustSignal(S), dB: dB) }
	@inlinable public static func hsf<Freq: DSP.Frequency>(ω₀: Freq, S: Float64, dB: Float64) -> Self { hsf(ω₀: JustSignal(ω₀), S: JustSignal(S), dB: JustSignal(dB)) }

	// PEQ (Q / BW / S)
	public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>, dB: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(Q, dB)
		return Self { Tₛ in latest.map { Model.Biquad.PEQ(ω₀: $0.increment(for: Tₛ), Q: $1, dB: $2) }.eraseToAnySignal() }
	}
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: some Signal<Float64>, dB: Float64) -> Self { peq(ω₀: ω₀, Q: Q, dB: JustSignal(dB)) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64, dB: some Signal<Float64>) -> Self { peq(ω₀: ω₀, Q: JustSignal(Q), dB: dB) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, Q: Float64, dB: Float64) -> Self { peq(ω₀: ω₀, Q: JustSignal(Q), dB: JustSignal(dB)) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>, dB: some Signal<Float64>) -> Self { peq(ω₀: JustSignal(ω₀), Q: Q, dB: dB) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, Q: some Signal<Float64>, dB: Float64) -> Self { peq(ω₀: JustSignal(ω₀), Q: Q, dB: JustSignal(dB)) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64, dB: some Signal<Float64>) -> Self { peq(ω₀: JustSignal(ω₀), Q: JustSignal(Q), dB: dB) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, Q: Float64, dB: Float64) -> Self { peq(ω₀: JustSignal(ω₀), Q: JustSignal(Q), dB: JustSignal(dB)) }

	public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>, dB: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(BW, dB)
		return Self { Tₛ in latest.map { Model.Biquad.PEQ(ω₀: $0.increment(for: Tₛ), BW: $1, dB: $2) }.eraseToAnySignal() }
	}
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: some Signal<Float64>, dB: Float64) -> Self { peq(ω₀: ω₀, BW: BW, dB: JustSignal(dB)) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64, dB: some Signal<Float64>) -> Self { peq(ω₀: ω₀, BW: JustSignal(BW), dB: dB) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, BW: Float64, dB: Float64) -> Self { peq(ω₀: ω₀, BW: JustSignal(BW), dB: JustSignal(dB)) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>, dB: some Signal<Float64>) -> Self { peq(ω₀: JustSignal(ω₀), BW: BW, dB: dB) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, BW: some Signal<Float64>, dB: Float64) -> Self { peq(ω₀: JustSignal(ω₀), BW: BW, dB: JustSignal(dB)) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64, dB: some Signal<Float64>) -> Self { peq(ω₀: JustSignal(ω₀), BW: JustSignal(BW), dB: dB) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, BW: Float64, dB: Float64) -> Self { peq(ω₀: JustSignal(ω₀), BW: JustSignal(BW), dB: JustSignal(dB)) }

	public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: some Signal<Float64>, dB: some Signal<Float64>) -> Self {
		let latest = ω₀.combineLatest(S, dB)
		return Self { Tₛ in latest.map { Model.Biquad.PEQ(ω₀: $0.increment(for: Tₛ), S: $1, dB: $2) }.eraseToAnySignal() }
	}
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: some Signal<Float64>, dB: Float64) -> Self { peq(ω₀: ω₀, S: S, dB: JustSignal(dB)) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: Float64, dB: some Signal<Float64>) -> Self { peq(ω₀: ω₀, S: JustSignal(S), dB: dB) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: some Signal<Freq>, S: Float64, dB: Float64) -> Self { peq(ω₀: ω₀, S: JustSignal(S), dB: JustSignal(dB)) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, S: some Signal<Float64>, dB: some Signal<Float64>) -> Self { peq(ω₀: JustSignal(ω₀), S: S, dB: dB) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, S: some Signal<Float64>, dB: Float64) -> Self { peq(ω₀: JustSignal(ω₀), S: S, dB: JustSignal(dB)) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, S: Float64, dB: some Signal<Float64>) -> Self { peq(ω₀: JustSignal(ω₀), S: JustSignal(S), dB: dB) }
	@inlinable public static func peq<Freq: DSP.Frequency>(ω₀: Freq, S: Float64, dB: Float64) -> Self { peq(ω₀: JustSignal(ω₀), S: JustSignal(S), dB: JustSignal(dB)) }

	// EMA & RAW
	public static func ema<Dur: DSP.Duration>(dB attenuation: some Signal<Float64>, in samples: some Signal<Dur>) -> Self {
		let latest = attenuation.combineLatest(samples)
		return Self { Tₛ in latest.map { Model.Biquad.EMA(dB: $0, in: $1.samples(for: Tₛ)) }.eraseToAnySignal() }
	}

	public static func raw(_ object: Model.Biquad) -> Self {
		let rawSig = JustSignal(object).eraseToAnySignal()
		return Self { _ in rawSig }
	}

	public static func raw(b: SIMD3<Float64>, a: SIMD3<Float64>) -> Self {
		.raw(Model.Biquad(b: b, a: a))
	}

	public static let identity: Self = .raw(b: SIMD3<Float64>(1, 0, 0), a: SIMD3<Float64>(1, 0, 0))
}

public func filter<S: DSP.Stream, Seq: Sequence<Model.Cascade.Rn.Section> & Sendable>(
	_ source: S,
	sos series: Seq
) -> some DSP.Stream<S.Element> {
	DSP.filter(source, sos: Model.Cascade.Rn(rawValue: Array(series)))
}

@inlinable
@_disfavoredOverload
public func filter<S: DSP.Stream>(
	_ source: S,
	sos series: Model.Cascade.Rn.Section...
) -> some DSP.Stream<S.Element> {
	filter(source, sos: series)
}

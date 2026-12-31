//
//  Filter+ZPK.swift
//  MUTE.FSP — Zero-Pole-Gain Cascade Adapter (`Filter.ZPK.Rn`)
//

import Accelerate
import CLK
import DSP
import Numerics
import Signal

extension DSP.Filter {
	public enum ZPK {
		public struct Rn<Sig: Signal<Model.ZPK>>: DSP.Filter.BiquadSeries, Sendable {
			public typealias BiquadSeriesCollection = [(b: SIMD3<Float64>, a: SIMD3<Float64>)]
			public typealias BiquadSeriesCoefficients = MapSignal<Sig, (Range<Int>, BiquadSeriesCollection)>
			public typealias Scalar = Float64
			public typealias B = [Float64]
			public typealias A = [Float64]

			public let signal: Sig
			public let count: Int

			public init(signal: Sig, count: Int) {
				self.signal = signal
				self.count = count
			}

			@inlinable
			public func coefficients(for Tₛ: CMTime) -> MapSignal<Sig, (Range<Int>, BiquadSeriesCollection)> {
				signal.map { zpk in
					let cascade = Model.Cascade(zpk: zpk)
					return (0..<cascade.count, cascade.map { (b: $0.b, a: $0.a) })
				}
			}
		}
	}
}

public func filter<S: DSP.Stream, Sig: Signal<Model.ZPK>>(
	_ source: S,
	zpk: Sig,
	count: Int
) -> some DSP.Stream<S.Element> {
	DSP.filter(source, sos: DSP.Filter.ZPK.Rn(signal: zpk, count: count))
}

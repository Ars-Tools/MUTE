//
//  Filter+XOF.swift
//  MUTE.FSP — Linkwitz-Riley Crossover Filter Bank (`xof`)
//

import CoreMedia
import DSP
import Signal

public func filter<S: DSP.Stream, Freq: DSP.Frequency, Sig: Signal<Freq>>(
	_ source: S,
	xof M: [Sig]
) -> some DSP.Stream<S.Element> {
	let Q = JustSignal(0.5.squareRoot())
	let bands = (0...M.count).map { channel in
		Model.Cascade.Rn(rawValue: (0..<M.count).reduce(into: [Model.Cascade.Rn.Section]()) { accum, index in
			if channel < index {
				accum.append(.apf(ω₀: M[index], Q: Q))
				accum.append(.identity)
			} else if channel > index {
				accum.append(.hpf(ω₀: M[index], Q: Q))
				accum.append(.hpf(ω₀: M[index], Q: Q))
			} else {
				accum.append(.lpf(ω₀: M[index], Q: Q))
				accum.append(.lpf(ω₀: M[index], Q: Q))
			}
		})
	}
	return DSP.filter(DSP.`repeat`(source, count: M.count + 1), sos: bands, count: 2 * M.count)
}

@inlinable
public func filter<S: DSP.Stream, C: Collection>(
	_ source: S,
	xof model: C
) -> some DSP.Stream<S.Element> where C.Element: DSP.Frequency {
	filter(source, xof: model.map(JustSignal.init))
}

@inlinable
@_disfavoredOverload
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(
	_ source: S,
	xof model: Freq...
) -> some DSP.Stream<S.Element> {
	filter(source, xof: model)
}

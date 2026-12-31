//
//  Prototype+Bessel.swift
//  MUTE
//
//  Created by Kota on 8/13/R7.
//
import typealias ESP.Polynomial
import protocol Accelerate.AccelerateBuffer
import DSP
import func simd.length_squared
import Signal
import typealias Numerics.Complex128
@inlinable
func bessel(count: Int) -> Array<Int> {
	sequence(state: (Array(repeating: 1, count: 1), Array(repeating: 1, count: 2))) { s in
		defer {
			s.0.append(contentsOf: repeatElement(0, count: 2))
			for (offset, element) in s.1.enumerated() {
				s.0[1+offset] += ( s.1.count * 2 - 1 ) * element
			}
			(s.0, s.1) = (s.1, s.0)
		}
		return.some(s.0)
	}.dropFirst(count).prefix(1).flatMap(\.self)
}
@inlinable
func bessel(lpf order: Int) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	let r = Polynomial.roots(poly: bessel(count: order).map(Float64.init))
	let q = order.isMultiple(of: 2) ? 0 : 1
    assert(r.prefix(q).allSatisfy { $0.imag.magnitude < .ulpOfOne })
	return (r.prefix(q).map {
		(SIMD2<Float64>(0, -$0.real), SIMD2<Float64>(1, -$0.real))
	}, r.dropFirst(q).filter { $0.imag.sign == .plus }.map {
        (SIMD3<Float64>(0, 0, $0.magnitudeSquared), SIMD3<Float64>(1, -2*$0.real, $0.magnitudeSquared))
	})
}
@inlinable
func bessel(hpf order: Int) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	let r = Polynomial.roots(poly: bessel(count: order).map(Float64.init))
	let q = order.isMultiple(of: 2) ? 0 : 1
    assert(r.prefix(q).allSatisfy { $0.imag.magnitude < .ulpOfOne })
    return (r.prefix(q).map {
        (SIMD2<Float64>(-$0.real, 0), SIMD2<Float64>(-$0.real, 1))
    }, r.dropFirst(q).filter { $0.imag.sign == .plus }.map {
        (SIMD3<Float64>($0.magnitudeSquared, 0, 0), SIMD3<Float64>($0.magnitudeSquared, -2*$0.real, 1))
    })
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: some Signal<(Int, Freq)>, bessel order: Int) -> some DSP.Stream<S.Element> {
	let Aₛ = bessel(count: order).map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let last = Aₛ.last { Bₛ[Bₛ.count - 1] = last }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: some Signal<Freq>, bessel order: Int) -> some DSP.Stream<S.Element> {
	let Aₛ = bessel(count: order).map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let last = Aₛ.last { Bₛ[Bₛ.count - 1] = last }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, lpf ω₀: Seq, bessel order: Int) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let Aₛ = bessel(count: order).map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let last = Aₛ.last { Bₛ[Bₛ.count - 1] = last }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: Freq, bessel order: Int) -> some DSP.Stream<S.Element> {
	let Aₛ = bessel(count: order).map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let last = Aₛ.last { Bₛ[Bₛ.count - 1] = last }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}
@_disfavoredOverload
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: Freq..., bessel order: Int) -> some DSP.Stream<S.Element> {
	filter(source, lpf: ω₀, bessel: order)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, lpf ω₀: C, bessel order: Int) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let Aₛ = bessel(count: order).map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let last = Aₛ.last { Bₛ[Bₛ.count - 1] = last }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: some Signal<(Int, Freq)>, bessel order: Int) -> some DSP.Stream<S.Element> {
	let Aₛ = bessel(count: order).reversed().map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let first = Aₛ.first { Bₛ[0] = first }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: some Signal<Freq>, bessel order: Int) -> some DSP.Stream<S.Element> {
	let Aₛ = bessel(count: order).reversed().map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let first = Aₛ.first { Bₛ[0] = first }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, hpf ω₀: Seq, bessel order: Int) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let Aₛ = bessel(count: order).reversed().map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let first = Aₛ.first { Bₛ[0] = first }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: Freq, bessel order: Int) -> some DSP.Stream<S.Element> {
	let Aₛ = bessel(count: order).reversed().map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let first = Aₛ.first { Bₛ[0] = first }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}
@_disfavoredOverload
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: Freq..., bessel order: Int) -> some DSP.Stream<S.Element> {
	filter(source, hpf: ω₀, bessel: order)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, hpf ω₀: C, bessel order: Int) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let Aₛ = bessel(count: order).reversed().map(Float64.init)
	var Bₛ = [Float64](repeating: 0.0, count: Aₛ.count)
	if let first = Aₛ.first { Bₛ[0] = first }
	return filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}

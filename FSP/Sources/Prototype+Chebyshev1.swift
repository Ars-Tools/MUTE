//
//  Prototype+Chebyshev1.swift
//  MUTE
//
//  Created by Kota on 8/13/R7.
//
import func simd.fma
import func simd.sin
import func simd.cos
import func simd.tan
import func simd.asin
import func simd.acos
import func simd.atan
import func simd.sinh
import func simd.cosh
import func simd.tanh
import func simd.asinh
import func simd.acosh
import func simd.atanh
import func simd.exp
import func simd.hypot
import func simd.sqrt
import func simd.recip
import func simd.__sincos_stret
import func simd.length_squared
import DSP
import Signal
import os.log
@inlinable // SOS
func chebyshev1(lpf n: Int, ε: Float64) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	let β = sinh(asinh(recip(ε)) / .init(n))
	let H₁ = n.isMultiple(of: 2) ? [] : [
		(SIMD2<Float64>(0, β), SIMD2<Float64>(1, β))
	]
	let H₂ = (0..<n/2).map {
		let θ = Float64(n - 2 * $0 - 1) / Float64(2 * n)
		let e = __sincospi_stret(θ)
		let αₖ = 2 * β * e.__cosval
		let βₖ = length_squared(SIMD2(β, e.__sinval))
		return (SIMD3<Float64>(0, 0, βₖ), SIMD3<Float64>(1, αₖ, βₖ))
	}
	return (H₁, H₂)
}
@inlinable // SOS
func chebyshev1(hpf n: Int, ε: Float64) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	let β = sinh(asinh(recip(ε)) / .init(n))
	let H₁ = n.isMultiple(of: 2) ? [] : [
		(SIMD2<Float64>(β, 0), SIMD2<Float64>(β, 1))
	]
	let H₂ = (0..<n/2).map {
		let θ = Float64(n - 2 * $0 - 1) / Float64(2 * n)
		let e = __sincospi_stret(θ)
		let αₖ = 2 * β * e.__cosval
		let βₖ = length_squared(SIMD2(β, e.__sinval))
		return (SIMD3<Float64>(βₖ, 0, 0), SIMD3<Float64>(βₖ, αₖ, 1))
	}
	return (H₁, H₂)
}
@inlinable // SOS
func chebyshev1(hdf n: Int, ε: Float64) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
    let β = sinh(asinh(recip(ε)) / .init(n))
    let H₁ = n.isMultiple(of: 2) ? [] : [
        (SIMD2<Float64>(β, 0), SIMD2<Float64>(β, 1))
    ]
    let H₂ = (0..<n/2).map {
        let θ = Float64(n - 2 * $0 - 1) / Float64(2 * n)
        let e = __sincospi_stret(θ)
        let αₖ = 2 * β * e.__cosval
        let βₖ = length_squared(SIMD2(β, e.__sinval))
        return (SIMD3<Float64>(1, -αₖ, βₖ), SIMD3<Float64>(1, αₖ, βₖ))
    }
    return (H₁, H₂)
}
@inlinable // SOS
func chebyshev1(ldf n: Int, ε: Float64) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
    let β = sinh(asinh(recip(ε)) / .init(n))
    let H₁ = n.isMultiple(of: 2) ? [] : [
        (SIMD2<Float64>(β, 0), SIMD2<Float64>(β, 1))
    ]
    let H₂ = (0..<n/2).map {
        let θ = Float64(n - 2 * $0 - 1) / Float64(2 * n)
        let e = __sincospi_stret(θ)
        let αₖ = 2 * β * e.__cosval
        let βₖ = length_squared(SIMD2(β, e.__sinval))
        return (SIMD3<Float64>(βₖ, -αₖ, 1), SIMD3<Float64>(βₖ, αₖ, 1))
    }
    return (H₁, H₂)
}
// LPF
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: some Signal<(Int, Freq)>, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(lpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: some Signal<Freq>, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(lpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, lpf ω₀: Seq, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = chebyshev1(lpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: Freq, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(lpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
@_disfavoredOverload
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: Freq..., chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	filter(source, lpf: ω₀, chebyshev1: order, ε: ε)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, lpf ω₀: C, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = chebyshev1(lpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
// HPF
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: some Signal<(Int, Freq)>, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(hpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: some Signal<Freq>, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(hpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, hpf ω₀: Seq, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = chebyshev1(hpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: Freq, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(hpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, hpf ω₀: C, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = chebyshev1(hpf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
// LDF
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, ldf ω₀: some Signal<(Int, Freq)>, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(ldf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, ldf ω₀: some Signal<Freq>, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(ldf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, ldf ω₀: Seq, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = chebyshev1(ldf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, ldf ω₀: Freq, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(ldf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
@_disfavoredOverload
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, ldf ω₀: Freq..., chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	filter(source, ldf: ω₀, chebyshev1: order, ε: ε)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, ldf ω₀: C, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = chebyshev1(ldf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
// HDF
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hdf ω₀: some Signal<(Int, Freq)>, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(hdf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hdf ω₀: some Signal<Freq>, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(hdf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, hdf ω₀: Seq, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = chebyshev1(hdf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hdf ω₀: Freq, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = chebyshev1(hdf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
@_disfavoredOverload
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hdf ω₀: Freq..., chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> {
	filter(source, hdf: ω₀, chebyshev1: order, ε: ε)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, hdf ω₀: C, chebyshev1 order: Int, ε: Float64) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = chebyshev1(hdf: order, ε: ε)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}

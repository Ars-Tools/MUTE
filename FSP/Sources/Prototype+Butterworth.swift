//
//  Prototype+Butterworth.swift
//  MUTE
//
//  Created by Kota on 8/13/R7.
//
import func simd.__cospi
import func simd.__sincospi_stret
import func simd.hypot
import func simd.sqrt
import protocol DSP.Stream
import protocol DSP.Frequency
import Signal
import os.log

@usableFromInline
@inline(__always)
func _butterworthBandpassPolePairs(order n: Int, bandwidth B: Float64) -> [(a1: Float64, a2: Float64)] {
	guard n > 0 else { return [] }
	let bw = Swift.max(1e-9, B)
	var pairs: [(a1: Float64, a2: Float64)] = []
	pairs.reserveCapacity(n)
	if !n.isMultiple(of: 2) {
		// Real LP pole p = -1 -> s^2 + B*s + 1 = 0
		pairs.append((a1: bw, a2: 1.0))
	}
	for k in 0..<(n / 2) {
		let θ = Float64(n - 2 * k - 1) / Float64(2 * n)
		let sc = __sincospi_stret(θ)
		// LP pole in upper half-plane: p = -cos(pi*theta) + i*sin(pi*theta)
		// Solve s^2 - B*p*s + 1 = 0 => s = u +/- w, where u = 0.5*B*p, w = sqrt(u^2 - 1)
		let ur = -0.5 * bw * sc.__cosval
		let ui =  0.5 * bw * sc.__sinval
		let dr = ur * ur - ui * ui - 1.0
		let di = 2.0 * ur * ui
		let dm = hypot(dr, di)
		let wr: Float64
		let wi: Float64
		if dr >= 0.0 {
			wr = sqrt(0.5 * (dm + dr))
			wi = (wr > 0.0) ? (di / (2.0 * wr)) : 0.0
		} else {
			let absWi = sqrt(0.5 * (dm - dr))
			wi = di >= 0.0 ? absWi : -absWi
			wr = (absWi > 0.0) ? (di / (2.0 * wi)) : 0.0
		}
		let r1 = ur + wr, i1 = ui + wi
		let r2 = ur - wr, i2 = ui - wi
		let om1Sq = r1 * r1 + i1 * i1
		let om2Sq = r2 * r2 + i2 * i2
		pairs.append((a1: -2.0 * r1, a2: om1Sq))
		pairs.append((a1: -2.0 * r2, a2: om2Sq))
	}
	return pairs
}
@inlinable // SOS
func butterworth(lpf n: Int) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	(n.isMultiple(of: 2) ? [] : [
		(SIMD2<Float64>(0, 1), SIMD2<Float64>(1, 1))
	], (0..<n/2).map {
		let θ = Float64(n - 2 * $0 - 1) / Float64(2 * n)
		let α = 2 * __cospi(θ)
		return (SIMD3<Float64>(0, 0, 1), SIMD3<Float64>(1, α, 1))
	})
}
@inlinable // SOS
func butterworth(hpf n: Int) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	(n.isMultiple(of: 2) ? [] : [
		(SIMD2<Float64>(1, 0), SIMD2<Float64>(1, 1))
	], (0..<n/2).map {
		let θ = Float64(n - 2 * $0 - 1) / Float64(2 * n)
		let α = 2 * __cospi(θ)
		return (SIMD3<Float64>(1, 0, 0), SIMD3<Float64>(1, α, 1))
	})
}
@inlinable // SOS — exact order-2n LP-to-BP substitution s_LP = (s^2 + 1) / (B * s), B = 1 / Q
func butterworth(bpf n: Int, Q: Float64 = 1.0) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	let B = 1.0 / Swift.max(1e-9, Q)
	let pairs = _butterworthBandpassPolePairs(order: n, bandwidth: B)
	return ([], pairs.map { (SIMD3<Float64>(0, B, 0), SIMD3<Float64>(1, $0.a1, $0.a2)) })
}
@inlinable // SOS — exact order-2n LP-to-BS substitution s_LP = (B * s) / (s^2 + 1), B = 1 / Q
func butterworth(bsf n: Int, Q: Float64 = 1.0) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	let B = 1.0 / Swift.max(1e-9, Q)
	let pairs = _butterworthBandpassPolePairs(order: n, bandwidth: B)
	return ([], pairs.map { (SIMD3<Float64>(1, 0, 1), SIMD3<Float64>(1, $0.a1, $0.a2)) })
}
@inlinable // SOS
func butterworth(apf n: Int) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	(n.isMultiple(of: 2) ? [] : [
		(SIMD2<Float64>(1, -1), SIMD2<Float64>(1,  1))
	], (0..<n/2).map {
		let θ = Float64(n - 2 * $0 - 1) / Float64(2 * n)
		let α = 2 * __cospi(θ)
		return (SIMD3<Float64>(1, -α, 1), SIMD3<Float64>(1, α, 1))
	})
}
// LPF
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: some Signal<(Int, Freq)>, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(lpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: some Signal<Freq>, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(lpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, lpf ω₀: Seq, butterworth order: Int) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = butterworth(lpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, lpf ω₀: Freq, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(lpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, lpf ω₀: C, butterworth order: Int) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = butterworth(lpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
// HPF
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: some Signal<(Int, Freq)>, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(hpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: some Signal<Freq>, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(hpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, hpf ω₀: Seq, butterworth order: Int) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = butterworth(hpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, hpf ω₀: Freq, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(hpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, hpf ω₀: C, butterworth order: Int) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = butterworth(hpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
@_disfavoredOverload
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, hpf ω₀: C, butterwoth order: Int) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	filter(source, hpf: ω₀, butterworth: order)
}
// BPF (Order 2 * order via LP-to-BP transformation; Q = f0 / BW defaults to 1.0)
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, bpf ω₀: some Signal<(Int, Freq)>, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(bpf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, bpf ω₀: some Signal<Freq>, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(bpf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, bpf ω₀: Seq, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = butterworth(bpf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, bpf ω₀: Freq, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(bpf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, bpf ω₀: C, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = butterworth(bpf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
@_disfavoredOverload
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, bpf ω₀: C, butterwoth order: Int) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	filter(source, bpf: ω₀, butterworth: order)
}
// BSF (Order 2 * order via LP-to-BS transformation; Q = f0 / BW defaults to 1.0)
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, bsf ω₀: some Signal<(Int, Freq)>, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(bsf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, bsf ω₀: some Signal<Freq>, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(bsf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, bsf ω₀: Seq, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = butterworth(bsf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, bsf ω₀: Freq, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(bsf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, bsf ω₀: C, butterworth order: Int, Q: Float64 = 1.0) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = butterworth(bsf: order, Q: Q)
	assert(H₁.isEmpty && H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
// APF
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, apf ω₀: some Signal<(Int, Freq)>, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(apf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, apf ω₀: some Signal<Freq>, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(apf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, apf ω₀: Seq, butterworth order: Int) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = butterworth(apf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, apf ω₀: Freq, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(apf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, apf ω₀: C, butterworth order: Int) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = butterworth(apf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}

//
//  Prototype+Butterworth.swift
//  MUTE
//
//  Created by Kota on 8/13/R7.
//
import func simd.__cospi
import protocol DSP.Stream
import protocol DSP.Frequency
import Signal
import os.log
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
@inlinable // SOS
func butterworth(bpf n: Int) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	(n.isMultiple(of: 2) ? [] : [
		(SIMD2<Float64>(1, 0), SIMD2<Float64>(1, 0))
	], (0..<n/2).map {
		let θ = Float64(n - 2 * $0 - 1) / Float64(2 * n)
		let α = 2 * __cospi(θ)
		return (SIMD3<Float64>(0, α, 0), SIMD3<Float64>(1, α, 1))
	})
}
@inlinable // SOS
func butterworth(bsf n: Int) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
	(n.isMultiple(of: 2) ? [] : [
		(SIMD2<Float64>(1, 0), SIMD2<Float64>(1, 0))
	], (0..<n/2).map {
		let θ = Float64(n - 2 * $0 - 1) / Float64(2 * n)
		let α = 2 * __cospi(θ)
		return (SIMD3<Float64>(1, 0, 1), SIMD3<Float64>(1, α, 1))
	})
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
// BPF
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, bpf ω₀: some Signal<(Int, Freq)>, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(bpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, bpf ω₀: some Signal<Freq>, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(bpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Seq: Sequence>(_ source: S, bpf ω₀: Seq, butterworth order: Int) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let (H₁, H₂) = butterworth(bpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, Freq: DSP.Frequency>(_ source: S, bpf ω₀: Freq, butterworth order: Int) -> some DSP.Stream<S.Element> {
	let (H₁, H₂) = butterworth(bpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, bpf ω₀: C, butterworth order: Int) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	let (H₁, H₂) = butterworth(bpf: order)
	assert(H₁.count + 2 * H₂.count == order)
	return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
@_disfavoredOverload
public func filter<S: DSP.Stream, C: DSP.Stream>(_ source: S, bpf ω₀: C, butterwoth order: Int) -> some DSP.Stream<S.Element> where S.Element == C.Element {
	filter(source, bpf: ω₀, butterworth: order)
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

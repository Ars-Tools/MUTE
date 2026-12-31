//
//  Framewise.swift
//  MUTE.DSP — Overlap-Add STFT Windowing & Hop Stride Specifications
//

import Accelerate
import CoreMedia
import Foundation
import Numerics
import func KSP.i0
import func KSP.vvi0

public enum Framewise {
	public enum Window: Sendable {
		case rectangular(any Duration)
		case bartlett(any Duration)
		case jonathan(any Duration)
		case hanning(any Duration)
		case hamming(any Duration)
		case blackman(any Duration)
		case kaiser(any Duration, Float64)
		case gauss(Int, Float64)
		case sinc(Int, Float64)
		case raw([Float64])
	}

	public enum Stride: Sendable {
		case absolute(any Duration)
		case relative(Rational64)

		@inlinable
		public func hopSamples(windowLength: Int, sampleRate: Float64) -> Int {
			switch self {
			case .absolute(let d):
				return max(1, d.samples(sampleRate: sampleRate))
			case .relative(let r):
				return max(1, (windowLength * Int(r.numerator) - 1) / max(1, Int(r.denominator)) + 1)
			}
		}
	}
}

extension Framewise.Window {
	public func coefficients(sampleRate: Float64) -> [Float64] {
		coefficients(for: sampleIntervalCMTime(sampleRate: sampleRate))
	}

	public func coefficients(for T₀: CMTime) -> [Float64] {
		switch self {
		case .rectangular(let duration):
			let n = max(1, duration.samples(for: T₀))
			return [Float64](repeating: 1.0, count: n)
		case .bartlett(let duration):
			let n = max(1, duration.samples(for: T₀))
			if n == 1 { return [1.0] }
			return [Float64](unsafeUninitializedCapacity: n) { buf, count in
				let half = n / 2 + 1
				vDSP.formRamp(withInitialValue: 0, increment: 1, result: &buf[..<half])
				if half < n {
					vDSP.formRamp(withInitialValue: Float64((n + 1) / 2 - 1), increment: -1, result: &buf[half...])
				}
				vDSP.divide(buf, Float64(max(1, n / 2)), result: &buf)
				count = n
			}
		case .jonathan(let duration):
			let n = max(1, duration.samples(for: T₀))
			var w = vDSP.window(ofType: Float64.self, usingSequence: .hanningDenormalized, count: n, isHalfWindow: false)
			vForce.sqrt(w, result: &w)
			return w
		case .hanning(let duration):
			return vDSP.window(ofType: Float64.self, usingSequence: .hanningDenormalized, count: max(1, duration.samples(for: T₀)), isHalfWindow: false)
		case .hamming(let duration):
			return vDSP.window(ofType: Float64.self, usingSequence: .hamming, count: max(1, duration.samples(for: T₀)), isHalfWindow: false)
		case .blackman(let duration):
			return vDSP.window(ofType: Float64.self, usingSequence: .blackman, count: max(1, duration.samples(for: T₀)), isHalfWindow: false)
		case .kaiser(let duration, let alpha):
			let n = max(1, duration.samples(for: T₀))
			if n == 1 { return [1.0] }
			return [Float64](unsafeUninitializedCapacity: n) { buf, count in
				guard let memory = buf.baseAddress else { count = 0; return }
				vDSP.formRamp(withInitialValue: -1.0, increment: 2.0 / Float64(max(1, n - 1)), result: &buf)
				vDSP.square(buf, result: &buf)
				vDSP.add(multiplication: (buf, -1.0), 1.0, result: &buf)
				for i in 0..<n { if buf[i] < 0 { buf[i] = 0 } }
				vForce.sqrt(buf, result: &buf)
				vDSP.multiply(alpha * .pi, buf, result: &buf)
				vvi0(memory, memory, n)
				vDSP.divide(buf, i0(alpha * .pi), result: &buf)
				count = n
			}
		case .gauss(let length, let factor):
			return Oversample.SmoothWindow.gauss(length, factor).coefficients
		case .sinc(let length, let factor):
			return Oversample.SmoothWindow.sinc(length, factor).coefficients
		case .raw(let coeffs):
			return coeffs
		}
	}
}

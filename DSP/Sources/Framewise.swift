//
//  Framewise.swift
//  MUTE.DSP — Overlap-Add STFT Windowing & Hop Stride Specifications
//

import Accelerate
import CoreMedia
import Foundation
import Numerics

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
				guard let memory = buf.baseAddress else { count = 0; return }
				let half = n / 2 + 1
				Float64.Ramp(initial: 0.0, increment: 1.0, result: memory, inc: 1, length: half)
				if half < n {
					Float64.Ramp(initial: Float64((n + 1) / 2 - 1), increment: -1.0, result: memory.advanced(by: half), inc: 1, length: n - half)
				}
				Float64.Scale(x: UnsafePointer(memory), inc: 1, y: 1.0 / Float64(max(1, n / 2)), z: memory, inc: 1, length: n)
				count = n
			}
		case .jonathan(let duration):
			let n = max(1, duration.samples(for: T₀))
			var w = vDSP.window(ofType: Float64.self, usingSequence: .hanningDenormalized, count: n, isHalfWindow: false)
			w.withUnsafeMutableBufferPointer { buf in
				guard let p = buf.baseAddress else { return }
				Float64.sqrt(UnsafePointer(p), 1, p, 1, n)
			}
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
				Float64.Ramp(initial: -1.0, increment: 2.0 / Float64(n - 1), result: memory, inc: 1, length: n)
				Float64.Mul(x: UnsafePointer(memory), inc: 1, y: UnsafePointer(memory), inc: 1, z: memory, inc: 1, length: n)
				Float64.FMA(x: UnsafePointer(memory), inc: 1, scalarY: -1.0, scalarZ: 1.0, w: memory, inc: 1, length: n)
				Float64.Clip(x: UnsafePointer(memory), inc: 1, low: 0.0, high: .greatestFiniteMagnitude, z: memory, inc: 1, length: n)
				Float64.sqrt(UnsafePointer(memory), 1, memory, 1, n)
				let beta = alpha * .pi
				Float64.Scale(x: UnsafePointer(memory), inc: 1, y: beta, z: memory, inc: 1, length: n)
				Float64.besselI0(UnsafePointer(memory), 1, memory, 1, n)
				let invDen = 1.0 / max(1e-12, Float64.besselI0(beta))
				Float64.Scale(x: UnsafePointer(memory), inc: 1, y: invDen, z: memory, inc: 1, length: n)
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

extension Framewise {
	@usableFromInline
	enum Ring {
		@inlinable @inline(__always)
		static func writeInput<Element: DSPScalar>(
			from src: UnsafePointer<Element>,
			into ringBase: UnsafeMutablePointer<Float64>,
			period: Int,
			startIndex: Int,
			count: Int
		) {
			guard count > 0, period > 0 else { return }
			let s0 = ((startIndex % period) + period) % period
			let head = min(count, period - s0)
			Element.Copy(x: src, inc: 1, y: ringBase.advanced(by: s0), inc: 1, length: head)
			let tail = count - head
			if tail > 0 {
				Element.Copy(x: src.advanced(by: head), inc: 1, y: ringBase, inc: 1, length: tail)
			}
		}

		@inlinable @inline(__always)
		static func gatherWindowedF64(
			from ringBase: UnsafePointer<Float64>,
			period: Int,
			startIndex: Int,
			window: UnsafePointer<Float64>,
			into dst: UnsafeMutablePointer<Float64>,
			winLen: Int
		) {
			guard winLen > 0, period > 0 else { return }
			let s0 = ((startIndex % period) + period) % period
			let head = min(winLen, period - s0)
			Float64.Mul(x: ringBase.advanced(by: s0), inc: 1, y: window, inc: 1, z: dst, inc: 1, length: head)
			let tail = winLen - head
			if tail > 0 {
				Float64.Mul(x: ringBase, inc: 1, y: window.advanced(by: head), inc: 1, z: dst.advanced(by: head), inc: 1, length: tail)
			}
		}

		@inlinable @inline(__always)
		static func gatherWindowedF32(
			from ringBase: UnsafePointer<Float64>,
			period: Int,
			startIndex: Int,
			windowF32: UnsafePointer<Float32>,
			into dst: UnsafeMutablePointer<Float32>,
			winLen: Int
		) {
			guard winLen > 0, period > 0 else { return }
			let s0 = ((startIndex % period) + period) % period
			let head = min(winLen, period - s0)
			Float64.Copy(x: ringBase.advanced(by: s0), inc: 1, y: dst, inc: 1, length: head)
			let tail = winLen - head
			if tail > 0 {
				Float64.Copy(x: ringBase, inc: 1, y: dst.advanced(by: head), inc: 1, length: tail)
			}
			Float32.Mul(x: UnsafePointer(dst), inc: 1, y: windowF32, inc: 1, z: dst, inc: 1, length: winLen)
		}

		@inlinable @inline(__always)
		static func overlapAddF64(
			from src: UnsafePointer<Float64>,
			synthWindow: UnsafePointer<Float64>,
			into ringBase: UnsafeMutablePointer<Float64>,
			period: Int,
			startIndex: Int,
			winLen: Int
		) {
			guard winLen > 0, period > 0 else { return }
			let s0 = ((startIndex % period) + period) % period
			let head = min(winLen, period - s0)
			let rHead = ringBase.advanced(by: s0)
			vDSP_vmaD(src, 1, synthWindow, 1, rHead, 1, rHead, 1, vDSP_Length(head))
			let tail = winLen - head
			if tail > 0 {
				vDSP_vmaD(src.advanced(by: head), 1, synthWindow.advanced(by: head), 1, ringBase, 1, ringBase, 1, vDSP_Length(tail))
			}
		}

		@inlinable @inline(__always)
		static func overlapAddF32(
			from src: UnsafePointer<Float32>,
			synthWindow: UnsafePointer<Float64>,
			scratchF64: UnsafeMutablePointer<Float64>,
			into ringBase: UnsafeMutablePointer<Float64>,
			period: Int,
			startIndex: Int,
			winLen: Int
		) {
			guard winLen > 0, period > 0 else { return }
			Float32.Copy(x: src, inc: 1, y: scratchF64, inc: 1, length: winLen)
			overlapAddF64(from: UnsafePointer(scratchF64), synthWindow: synthWindow, into: ringBase, period: period, startIndex: startIndex, winLen: winLen)
		}

		@inlinable @inline(__always)
		static func drainAndClear<Element: DSPScalar>(
			from ringBase: UnsafeMutablePointer<Float64>,
			period: Int,
			startIndex: Int,
			into dst: UnsafeMutablePointer<Element>,
			count: Int
		) {
			guard count > 0, period > 0 else { return }
			let s0 = ((startIndex % period) + period) % period
			let head = min(count, period - s0)
			let rHead = ringBase.advanced(by: s0)
			Element.Copy(x: UnsafePointer(rHead), inc: 1, y: dst, inc: 1, length: head)
			Float64.Zero(x: rHead, inc: 1, length: head)
			let tail = count - head
			if tail > 0 {
				Element.Copy(x: UnsafePointer(ringBase), inc: 1, y: dst.advanced(by: head), inc: 1, length: tail)
				Float64.Zero(x: ringBase, inc: 1, length: tail)
			}
		}
	}
}

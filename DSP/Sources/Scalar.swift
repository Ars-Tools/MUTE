//
//  Scalar.swift
//  MUTE.DSP — Generic Single & Double Precision Accelerate / vDSP / vForce Primitives
//

import Accelerate
import Darwin
import simd

/// Scalar floating-point element supported by `DSP.Stream` (`Float32` and `Float64`).
public protocol DSPScalar: BinaryFloatingPoint, SIMDScalar, Codable, Sendable {
	init(_ value: Float64)
	var float64Value: Float64 { get }
	var rawBits64: UInt64 { get }
	init(rawBits64: UInt64)

	static func clear(_ dst: UnsafeMutablePointer<Self>, count: Int)
	static func fill(_ value: Self, into dst: UnsafeMutablePointer<Self>, count: Int)
	static func copy(from src: UnsafePointer<Self>, to dst: UnsafeMutablePointer<Self>, count: Int)
	static func copyPlanar(
		from src: UnsafePointer<Self>, srcStride: Int,
		to dst: UnsafeMutablePointer<Self>, dstStride: Int,
		channels: Int, frames: Int
	)
	static func ramp(initial: Self, increment: Self, into dst: UnsafeMutablePointer<Self>, count: Int)

	static func vNeg(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vAbs(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vNabs(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)

	static func vAdd(_ a: UnsafePointer<Self>, _ b: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vSub(_ a: UnsafePointer<Self>, _ b: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vMul(_ a: UnsafePointer<Self>, _ b: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vDiv(_ a: UnsafePointer<Self>, _ b: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)

	static func vsAdd(_ a: UnsafePointer<Self>, _ s: Self, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vsSub(_ a: UnsafePointer<Self>, _ s: Self, into y: UnsafeMutablePointer<Self>, count: Int)
	static func svSub(_ s: Self, _ b: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vsMul(_ a: UnsafePointer<Self>, _ s: Self, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vsDiv(_ a: UnsafePointer<Self>, _ s: Self, into y: UnsafeMutablePointer<Self>, count: Int)
	static func svDiv(_ s: Self, _ b: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)

	/// `y = a * b + c`
	static func vma(_ a: UnsafePointer<Self>, _ b: UnsafePointer<Self>, _ c: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	/// `y = a * b + s`
	static func vmsa(_ a: UnsafePointer<Self>, _ b: UnsafePointer<Self>, _ s: Self, into y: UnsafeMutablePointer<Self>, count: Int)
	/// `y = a * s + c`
	static func vsma(_ a: UnsafePointer<Self>, _ s: Self, _ c: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	/// `y = a * s1 + s2`
	static func vsmsa(_ a: UnsafePointer<Self>, _ s1: Self, _ s2: Self, into y: UnsafeMutablePointer<Self>, count: Int)

	static func vMax(_ a: UnsafePointer<Self>, _ b: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vMin(_ a: UnsafePointer<Self>, _ b: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vsClip(_ x: UnsafePointer<Self>, low: Self, high: Self, into y: UnsafeMutablePointer<Self>, count: Int)

	static func vvSin(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvCos(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvTan(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvSinPi(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvCosPi(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvTanPi(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvSinh(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvCosh(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvTanh(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvAsin(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvAcos(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvAtan(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvAsinh(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvAcosh(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvAtanh(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvAtan2(y: UnsafePointer<Self>, x: UnsafePointer<Self>, into dst: UnsafeMutablePointer<Self>, count: Int)

	static func vvExp(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvExp2(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvExp10(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvExpm1(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvLog(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvLog2(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvLog10(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvLog1p(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvSqrt(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvPow(base: UnsafePointer<Self>, exp: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvPows(base: UnsafePointer<Self>, exp: Self, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvCopysign(mag: UnsafePointer<Self>, sign: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)

	static func vvFloor(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvCeil(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvRound(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)
	static func vvTrunc(_ x: UnsafePointer<Self>, into y: UnsafeMutablePointer<Self>, count: Int)

	/// Sliding correlation/convolution: `y[n] = sum_{k=0..<kernelLen} signal[n + k] * kernel[kernelLen - 1 - k]` when `kernel` is passed reversed or via `vDSP_conv`.
	static func convCausal(
		signalWithHistory: UnsafePointer<Self>,
		reversedKernel: UnsafePointer<Self>,
		kernelLength: Int,
		into dst: UnsafeMutablePointer<Self>,
		frames: Int
	)

	/// Dense matrix mix: `Y[outCh, frame] = sum_{inCh} W[outCh + outCount * inCh] * X[inCh, frame]`
	static func gemmMix(
		frames: Int, outChannels: Int, inChannels: Int,
		weightsColMajor: UnsafePointer<Self>,
		x: UnsafePointer<Self>, ldx: Int,
		y: UnsafeMutablePointer<Self>, ldy: Int
	)
}

// MARK: - Float64 Conformance

extension Float64: DSPScalar {
	@inlinable @inline(__always) public var float64Value: Float64 { self }
	@inlinable @inline(__always) public var rawBits64: UInt64 { bitPattern }
	@inlinable @inline(__always) public init(rawBits64: UInt64) { self.init(bitPattern: rawBits64) }

	@inlinable @inline(__always)
	public static func clear(_ dst: UnsafeMutablePointer<Float64>, count: Int) {
		guard count > 0 else { return }
		vDSP_vclrD(dst, 1, vDSP_Length(count))
	}

	@inlinable @inline(__always)
	public static func fill(_ value: Float64, into dst: UnsafeMutablePointer<Float64>, count: Int) {
		guard count > 0 else { return }
		var v = value
		vDSP_vfillD(&v, dst, 1, vDSP_Length(count))
	}

	@inlinable @inline(__always)
	public static func copy(from src: UnsafePointer<Float64>, to dst: UnsafeMutablePointer<Float64>, count: Int) {
		guard count > 0, UnsafePointer(dst) != src else { return }
		Darwin.memmove(dst, src, count * MemoryLayout<Float64>.stride)
	}

	@inlinable @inline(__always)
	public static func copyPlanar(
		from src: UnsafePointer<Float64>, srcStride: Int,
		to dst: UnsafeMutablePointer<Float64>, dstStride: Int,
		channels: Int, frames: Int
	) {
		guard channels > 0, frames > 0 else { return }
		if srcStride == 0 {
			for ch in 0..<channels {
				copy(from: src, to: dst.advanced(by: ch * dstStride), count: frames)
			}
		} else if UnsafePointer(dst) == src && srcStride == dstStride {
			return
		} else {
			vDSP_mmovD(src, dst, vDSP_Length(frames), vDSP_Length(channels), vDSP_Length(srcStride), vDSP_Length(dstStride))
		}
	}

	@inlinable @inline(__always)
	public static func ramp(initial: Float64, increment: Float64, into dst: UnsafeMutablePointer<Float64>, count: Int) {
		guard count > 0 else { return }
		var a = initial
		var b = increment
		vDSP_vrampD(&a, &b, dst, 1, vDSP_Length(count))
	}

	@inlinable @inline(__always) public static func vNeg(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vnegD(x, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vAbs(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vabsD(x, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vNabs(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vnabsD(x, 1, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vAdd(_ a: UnsafePointer<Float64>, _ b: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vaddD(a, 1, b, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vSub(_ a: UnsafePointer<Float64>, _ b: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vsubD(b, 1, a, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vMul(_ a: UnsafePointer<Float64>, _ b: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vmulD(a, 1, b, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vDiv(_ a: UnsafePointer<Float64>, _ b: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vdivD(b, 1, a, 1, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vsAdd(_ a: UnsafePointer<Float64>, _ s: Float64, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vsaddD(a, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsSub(_ a: UnsafePointer<Float64>, _ s: Float64, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var v = -s; vDSP_vsaddD(a, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func svSub(_ s: Float64, _ b: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var neg = -1.0; var off = s; vDSP_vsmsaD(b, 1, &neg, &off, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsMul(_ a: UnsafePointer<Float64>, _ s: Float64, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vsmulD(a, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsDiv(_ a: UnsafePointer<Float64>, _ s: Float64, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vsdivD(a, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func svDiv(_ s: Float64, _ b: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_svdivD(&v, b, 1, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vma(_ a: UnsafePointer<Float64>, _ b: UnsafePointer<Float64>, _ c: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vmaD(a, 1, b, 1, c, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vmsa(_ a: UnsafePointer<Float64>, _ b: UnsafePointer<Float64>, _ s: Float64, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vmsaD(a, 1, b, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsma(_ a: UnsafePointer<Float64>, _ s: Float64, _ c: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vsmaD(a, 1, &v, c, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsmsa(_ a: UnsafePointer<Float64>, _ s1: Float64, _ s2: Float64, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var u = s1; var v = s2; vDSP_vsmsaD(a, 1, &u, &v, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vMax(_ a: UnsafePointer<Float64>, _ b: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vmaxD(a, 1, b, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vMin(_ a: UnsafePointer<Float64>, _ b: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; vDSP_vminD(a, 1, b, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsClip(_ x: UnsafePointer<Float64>, low: Float64, high: Float64, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var lo = low; var hi = high; vDSP_vclipD(x, 1, &lo, &hi, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vvSin(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvsin(y, x, &n) }
	@inlinable @inline(__always) public static func vvCos(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvcos(y, x, &n) }
	@inlinable @inline(__always) public static func vvTan(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvtan(y, x, &n) }
	@inlinable @inline(__always) public static func vvSinPi(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvsinpi(y, x, &n) }
	@inlinable @inline(__always) public static func vvCosPi(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvcospi(y, x, &n) }
	@inlinable @inline(__always) public static func vvTanPi(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvtanpi(y, x, &n) }
	@inlinable @inline(__always) public static func vvSinh(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvsinh(y, x, &n) }
	@inlinable @inline(__always) public static func vvCosh(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvcosh(y, x, &n) }
	@inlinable @inline(__always) public static func vvTanh(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvtanh(y, x, &n) }
	@inlinable @inline(__always) public static func vvAsin(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvasin(y, x, &n) }
	@inlinable @inline(__always) public static func vvAcos(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvacos(y, x, &n) }
	@inlinable @inline(__always) public static func vvAtan(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvatan(y, x, &n) }
	@inlinable @inline(__always) public static func vvAsinh(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvasinh(y, x, &n) }
	@inlinable @inline(__always) public static func vvAcosh(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvacosh(y, x, &n) }
	@inlinable @inline(__always) public static func vvAtanh(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvatanh(y, x, &n) }
	@inlinable @inline(__always) public static func vvAtan2(y: UnsafePointer<Float64>, x: UnsafePointer<Float64>, into dst: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvatan2(dst, y, x, &n) }

	@inlinable @inline(__always) public static func vvExp(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvexp(y, x, &n) }
	@inlinable @inline(__always) public static func vvExp2(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvexp2(y, x, &n) }
	@inlinable @inline(__always) public static func vvExp10(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); var ln10 = M_LN10; vDSP_vsmulD(x, 1, &ln10, y, 1, vDSP_Length(count)); vvexp(y, y, &n) }
	@inlinable @inline(__always) public static func vvExpm1(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvexpm1(y, x, &n) }
	@inlinable @inline(__always) public static func vvLog(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvlog(y, x, &n) }
	@inlinable @inline(__always) public static func vvLog2(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvlog2(y, x, &n) }
	@inlinable @inline(__always) public static func vvLog10(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvlog10(y, x, &n) }
	@inlinable @inline(__always) public static func vvLog1p(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvlog1p(y, x, &n) }
	@inlinable @inline(__always) public static func vvSqrt(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvsqrt(y, x, &n) }
	@inlinable @inline(__always) public static func vvPow(base: UnsafePointer<Float64>, exp: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvpow(y, exp, base, &n) }
	@inlinable @inline(__always) public static func vvPows(base: UnsafePointer<Float64>, exp: Float64, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); var e = exp; vvpows(y, &e, base, &n) }
	@inlinable @inline(__always) public static func vvCopysign(mag: UnsafePointer<Float64>, sign: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvcopysign(y, mag, sign, &n) }

	@inlinable @inline(__always) public static func vvFloor(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvfloor(y, x, &n) }
	@inlinable @inline(__always) public static func vvCeil(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvceil(y, x, &n) }
	@inlinable @inline(__always) public static func vvRound(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvnint(y, x, &n) }
	@inlinable @inline(__always) public static func vvTrunc(_ x: UnsafePointer<Float64>, into y: UnsafeMutablePointer<Float64>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvint(y, x, &n) }

	@inlinable @inline(__always)
	public static func convCausal(
		signalWithHistory: UnsafePointer<Float64>,
		reversedKernel: UnsafePointer<Float64>,
		kernelLength: Int,
		into dst: UnsafeMutablePointer<Float64>,
		frames: Int
	) {
		guard frames > 0, kernelLength > 0 else { return }
		vDSP_convD(signalWithHistory, 1, reversedKernel, 1, dst, 1, vDSP_Length(frames), vDSP_Length(kernelLength))
	}

	@inlinable @inline(__always)
	public static func gemmMix(
		frames: Int, outChannels: Int, inChannels: Int,
		weightsColMajor: UnsafePointer<Float64>,
		x: UnsafePointer<Float64>, ldx: Int,
		y: UnsafeMutablePointer<Float64>, ldy: Int
	) {
		guard frames > 0, outChannels > 0, inChannels > 0 else { return }
		cblas_dgemm(
			CblasColMajor, CblasNoTrans, CblasTrans,
			__LAPACK_int(frames), __LAPACK_int(outChannels), __LAPACK_int(inChannels),
			1.0, x, __LAPACK_int(ldx),
			weightsColMajor, __LAPACK_int(outChannels),
			0.0, y, __LAPACK_int(ldy)
		)
	}
}

// MARK: - Float32 Conformance

extension Float32: DSPScalar {
	@inlinable @inline(__always) public var float64Value: Float64 { Float64(self) }
	@inlinable @inline(__always) public var rawBits64: UInt64 { UInt64(bitPattern) }
	@inlinable @inline(__always) public init(rawBits64: UInt64) { self.init(bitPattern: UInt32(truncatingIfNeeded: rawBits64)) }

	@inlinable @inline(__always)
	public static func clear(_ dst: UnsafeMutablePointer<Float32>, count: Int) {
		guard count > 0 else { return }
		vDSP_vclr(dst, 1, vDSP_Length(count))
	}

	@inlinable @inline(__always)
	public static func fill(_ value: Float32, into dst: UnsafeMutablePointer<Float32>, count: Int) {
		guard count > 0 else { return }
		var v = value
		vDSP_vfill(&v, dst, 1, vDSP_Length(count))
	}

	@inlinable @inline(__always)
	public static func copy(from src: UnsafePointer<Float32>, to dst: UnsafeMutablePointer<Float32>, count: Int) {
		guard count > 0, UnsafePointer(dst) != src else { return }
		Darwin.memmove(dst, src, count * MemoryLayout<Float32>.stride)
	}

	@inlinable @inline(__always)
	public static func copyPlanar(
		from src: UnsafePointer<Float32>, srcStride: Int,
		to dst: UnsafeMutablePointer<Float32>, dstStride: Int,
		channels: Int, frames: Int
	) {
		guard channels > 0, frames > 0 else { return }
		if srcStride == 0 {
			for ch in 0..<channels {
				copy(from: src, to: dst.advanced(by: ch * dstStride), count: frames)
			}
		} else if UnsafePointer(dst) == src && srcStride == dstStride {
			return
		} else {
			vDSP_mmov(src, dst, vDSP_Length(frames), vDSP_Length(channels), vDSP_Length(srcStride), vDSP_Length(dstStride))
		}
	}

	@inlinable @inline(__always)
	public static func ramp(initial: Float32, increment: Float32, into dst: UnsafeMutablePointer<Float32>, count: Int) {
		guard count > 0 else { return }
		var a = initial
		var b = increment
		vDSP_vramp(&a, &b, dst, 1, vDSP_Length(count))
	}

	@inlinable @inline(__always) public static func vNeg(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vneg(x, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vAbs(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vabs(x, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vNabs(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vnabs(x, 1, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vAdd(_ a: UnsafePointer<Float32>, _ b: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vadd(a, 1, b, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vSub(_ a: UnsafePointer<Float32>, _ b: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vsub(b, 1, a, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vMul(_ a: UnsafePointer<Float32>, _ b: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vmul(a, 1, b, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vDiv(_ a: UnsafePointer<Float32>, _ b: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vdiv(b, 1, a, 1, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vsAdd(_ a: UnsafePointer<Float32>, _ s: Float32, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vsadd(a, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsSub(_ a: UnsafePointer<Float32>, _ s: Float32, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var v = -s; vDSP_vsadd(a, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func svSub(_ s: Float32, _ b: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var neg: Float32 = -1.0; var off = s; vDSP_vsmsa(b, 1, &neg, &off, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsMul(_ a: UnsafePointer<Float32>, _ s: Float32, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vsmul(a, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsDiv(_ a: UnsafePointer<Float32>, _ s: Float32, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vsdiv(a, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func svDiv(_ s: Float32, _ b: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_svdiv(&v, b, 1, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vma(_ a: UnsafePointer<Float32>, _ b: UnsafePointer<Float32>, _ c: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vma(a, 1, b, 1, c, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vmsa(_ a: UnsafePointer<Float32>, _ b: UnsafePointer<Float32>, _ s: Float32, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vmsa(a, 1, b, 1, &v, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsma(_ a: UnsafePointer<Float32>, _ s: Float32, _ c: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var v = s; vDSP_vsma(a, 1, &v, c, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsmsa(_ a: UnsafePointer<Float32>, _ s1: Float32, _ s2: Float32, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var u = s1; var v = s2; vDSP_vsmsa(a, 1, &u, &v, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vMax(_ a: UnsafePointer<Float32>, _ b: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vmax(a, 1, b, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vMin(_ a: UnsafePointer<Float32>, _ b: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; vDSP_vmin(a, 1, b, 1, y, 1, vDSP_Length(count)) }
	@inlinable @inline(__always) public static func vsClip(_ x: UnsafePointer<Float32>, low: Float32, high: Float32, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var lo = low; var hi = high; vDSP_vclip(x, 1, &lo, &hi, y, 1, vDSP_Length(count)) }

	@inlinable @inline(__always) public static func vvSin(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvsinf(y, x, &n) }
	@inlinable @inline(__always) public static func vvCos(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvcosf(y, x, &n) }
	@inlinable @inline(__always) public static func vvTan(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvtanf(y, x, &n) }
	@inlinable @inline(__always) public static func vvSinPi(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvsinpif(y, x, &n) }
	@inlinable @inline(__always) public static func vvCosPi(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvcospif(y, x, &n) }
	@inlinable @inline(__always) public static func vvTanPi(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvtanpif(y, x, &n) }
	@inlinable @inline(__always) public static func vvSinh(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvsinhf(y, x, &n) }
	@inlinable @inline(__always) public static func vvCosh(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvcoshf(y, x, &n) }
	@inlinable @inline(__always) public static func vvTanh(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvtanhf(y, x, &n) }
	@inlinable @inline(__always) public static func vvAsin(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvasinf(y, x, &n) }
	@inlinable @inline(__always) public static func vvAcos(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvacosf(y, x, &n) }
	@inlinable @inline(__always) public static func vvAtan(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvatanf(y, x, &n) }
	@inlinable @inline(__always) public static func vvAsinh(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvasinhf(y, x, &n) }
	@inlinable @inline(__always) public static func vvAcosh(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvacoshf(y, x, &n) }
	@inlinable @inline(__always) public static func vvAtanh(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvatanhf(y, x, &n) }
	@inlinable @inline(__always) public static func vvAtan2(y: UnsafePointer<Float32>, x: UnsafePointer<Float32>, into dst: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvatan2f(dst, y, x, &n) }

	@inlinable @inline(__always) public static func vvExp(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvexpf(y, x, &n) }
	@inlinable @inline(__always) public static func vvExp2(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvexp2f(y, x, &n) }
	@inlinable @inline(__always) public static func vvExp10(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); var ln10 = Float32(M_LN10); vDSP_vsmul(x, 1, &ln10, y, 1, vDSP_Length(count)); vvexpf(y, y, &n) }
	@inlinable @inline(__always) public static func vvExpm1(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvexpm1f(y, x, &n) }
	@inlinable @inline(__always) public static func vvLog(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvlogf(y, x, &n) }
	@inlinable @inline(__always) public static func vvLog2(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvlog2f(y, x, &n) }
	@inlinable @inline(__always) public static func vvLog10(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvlog10f(y, x, &n) }
	@inlinable @inline(__always) public static func vvLog1p(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvlog1pf(y, x, &n) }
	@inlinable @inline(__always) public static func vvSqrt(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvsqrtf(y, x, &n) }
	@inlinable @inline(__always) public static func vvPow(base: UnsafePointer<Float32>, exp: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvpowf(y, exp, base, &n) }
	@inlinable @inline(__always) public static func vvPows(base: UnsafePointer<Float32>, exp: Float32, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); var e = exp; vvpowsf(y, &e, base, &n) }
	@inlinable @inline(__always) public static func vvCopysign(mag: UnsafePointer<Float32>, sign: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvcopysignf(y, mag, sign, &n) }

	@inlinable @inline(__always) public static func vvFloor(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvfloorf(y, x, &n) }
	@inlinable @inline(__always) public static func vvCeil(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvceilf(y, x, &n) }
	@inlinable @inline(__always) public static func vvRound(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvnintf(y, x, &n) }
	@inlinable @inline(__always) public static func vvTrunc(_ x: UnsafePointer<Float32>, into y: UnsafeMutablePointer<Float32>, count: Int) { guard count > 0 else { return }; var n = Int32(count); vvintf(y, x, &n) }

	@inlinable @inline(__always)
	public static func convCausal(
		signalWithHistory: UnsafePointer<Float32>,
		reversedKernel: UnsafePointer<Float32>,
		kernelLength: Int,
		into dst: UnsafeMutablePointer<Float32>,
		frames: Int
	) {
		guard frames > 0, kernelLength > 0 else { return }
		vDSP_conv(signalWithHistory, 1, reversedKernel, 1, dst, 1, vDSP_Length(frames), vDSP_Length(kernelLength))
	}

	@inlinable @inline(__always)
	public static func gemmMix(
		frames: Int, outChannels: Int, inChannels: Int,
		weightsColMajor: UnsafePointer<Float32>,
		x: UnsafePointer<Float32>, ldx: Int,
		y: UnsafeMutablePointer<Float32>, ldy: Int
	) {
		guard frames > 0, outChannels > 0, inChannels > 0 else { return }
		cblas_sgemm(
			CblasColMajor, CblasNoTrans, CblasTrans,
			__LAPACK_int(frames), __LAPACK_int(outChannels), __LAPACK_int(inChannels),
			1.0, x, __LAPACK_int(ldx),
			weightsColMajor, __LAPACK_int(outChannels),
			0.0, y, __LAPACK_int(ldy)
		)
	}
}

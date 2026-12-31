//
//  KSP+Dispatch.swift
//  MUTE.DSP — Compile-Time Specialized `Float32` / `Float64` Dispatch to `KSP` C11 Kernels
//

import KSP
import simd

@usableFromInline
enum KSPDispatch {
	@inlinable @inline(__always)
	static func phasorKr<Element: DSPScalar>(
		phase: UnsafeMutablePointer<Float64>,
		increment: Float64,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.phasor_kr(phase, increment, UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self), length)
		case 4:
			KSP.phasor_kr(phase, increment, UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self), length)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func phasorAr<Element: DSPScalar>(
		phase: UnsafeMutablePointer<Float64>,
		invSR: Float64,
		freqs: UnsafePointer<Element>,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.phasor_ar(
				phase, invSR,
				UnsafeRawPointer(freqs).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.phasor_ar(
				phase, invSR,
				UnsafeRawPointer(freqs).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func pulseFromPhasor<Element: DSPScalar>(
		prev: UnsafeMutablePointer<Float64>,
		phase: UnsafePointer<Element>,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.pulse_from_phasor(
				prev,
				UnsafeRawPointer(phase).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.pulse_from_phasor(
				prev,
				UnsafeRawPointer(phase).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func triWave<Element: DSPScalar>(
		p: UnsafePointer<Element>, incp: Int,
		r: UnsafePointer<Element>, incr: Int,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.tri_wave(
				UnsafeRawPointer(p).assumingMemoryBound(to: Float64.self), incp,
				UnsafeRawPointer(r).assumingMemoryBound(to: Float64.self), incr,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.tri_wave(
				UnsafeRawPointer(p).assumingMemoryBound(to: Float32.self), incp,
				UnsafeRawPointer(r).assumingMemoryBound(to: Float32.self), incr,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func recWave<Element: DSPScalar>(
		p: UnsafePointer<Element>, incp: Int,
		r: UnsafePointer<Element>, incr: Int,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.rec_wave(
				UnsafeRawPointer(p).assumingMemoryBound(to: Float64.self), incp,
				UnsafeRawPointer(r).assumingMemoryBound(to: Float64.self), incr,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.rec_wave(
				UnsafeRawPointer(p).assumingMemoryBound(to: Float32.self), incp,
				UnsafeRawPointer(r).assumingMemoryBound(to: Float32.self), incr,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func foldingBounds<Element: DSPScalar>(
		x: UnsafePointer<Element>, incx: Int,
		y: UnsafeMutablePointer<Element>,
		z: UnsafePointer<Element>, incz: Int,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.folding_bounds(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self), incx,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				UnsafeRawPointer(z).assumingMemoryBound(to: Float64.self), incz,
				length
			)
		case 4:
			KSP.folding_bounds(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self), incx,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				UnsafeRawPointer(z).assumingMemoryBound(to: Float32.self), incz,
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func foldingSup<Element: DSPScalar>(
		x: UnsafePointer<Element>, incx: Int,
		y: UnsafeMutablePointer<Element>,
		z: UnsafePointer<Element>, incz: Int,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.folding_sup(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self), incx,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				UnsafeRawPointer(z).assumingMemoryBound(to: Float64.self), incz,
				length
			)
		case 4:
			KSP.folding_sup(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self), incx,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				UnsafeRawPointer(z).assumingMemoryBound(to: Float32.self), incz,
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func foldingInf<Element: DSPScalar>(
		x: UnsafePointer<Element>, incx: Int,
		y: UnsafeMutablePointer<Element>,
		z: UnsafePointer<Element>, incz: Int,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.folding_inf(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self), incx,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				UnsafeRawPointer(z).assumingMemoryBound(to: Float64.self), incz,
				length
			)
		case 4:
			KSP.folding_inf(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self), incx,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				UnsafeRawPointer(z).assumingMemoryBound(to: Float32.self), incz,
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func clipFixNaN<Element: DSPScalar>(
		x: UnsafePointer<Element>,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.clip_fix_nan(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.clip_fix_nan(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func clipInverted<Element: DSPScalar>(
		x: UnsafePointer<Element>,
		lo: Element,
		hi: Element,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.clip_inverted(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self),
				lo.float64, hi.float64,
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.clip_inverted(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self),
				Float32(lo), Float32(hi),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func wrapUnit<Element: DSPScalar>(
		x: UnsafePointer<Element>,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.wrap_unit(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.wrap_unit(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func copysignSV<Element: DSPScalar>(
		mag: Element,
		signs: UnsafePointer<Element>,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.copysign_sv(
				mag.float64,
				UnsafeRawPointer(signs).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.copysign_sv(
				Float32(mag),
				UnsafeRawPointer(signs).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func atan2VS<Element: DSPScalar>(
		yVec: UnsafePointer<Element>,
		xScalar: Element,
		out: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.atan2_vs(
				UnsafeRawPointer(yVec).assumingMemoryBound(to: Float64.self),
				xScalar.float64,
				UnsafeMutableRawPointer(out).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.atan2_vs(
				UnsafeRawPointer(yVec).assumingMemoryBound(to: Float32.self),
				Float32(xScalar),
				UnsafeMutableRawPointer(out).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func atan2SV<Element: DSPScalar>(
		yScalar: Element,
		xVec: UnsafePointer<Element>,
		out: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.atan2_sv(
				yScalar.float64,
				UnsafeRawPointer(xVec).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(out).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.atan2_sv(
				Float32(yScalar),
				UnsafeRawPointer(xVec).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(out).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func edgeHold<Element: DSPScalar>(
		x: UnsafePointer<Element>,
		g: UnsafePointer<Element>,
		z: UnsafeMutablePointer<Element>,
		state: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.edge_hold(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self), 0,
				UnsafeRawPointer(g).assumingMemoryBound(to: Float64.self), 0,
				UnsafeMutableRawPointer(z).assumingMemoryBound(to: Float64.self), 0,
				UnsafeMutableRawPointer(state).assumingMemoryBound(to: Float64.self),
				1, length
			)
		case 4:
			KSP.edge_hold(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self), 0,
				UnsafeRawPointer(g).assumingMemoryBound(to: Float32.self), 0,
				UnsafeMutableRawPointer(z).assumingMemoryBound(to: Float32.self), 0,
				UnsafeMutableRawPointer(state).assumingMemoryBound(to: Float32.self),
				1, length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func edgeRise<Element: DSPScalar>(
		x: UnsafePointer<Element>,
		y: UnsafeMutablePointer<Element>,
		state: UnsafeMutablePointer<Bool>,
		length: Int
	) -> Int {
		switch MemoryLayout<Element>.size {
		case 8:
			return KSP.edge_rise(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				state,
				length
			)
		case 4:
			return KSP.edge_rise(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				state,
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func edgeFall<Element: DSPScalar>(
		x: UnsafePointer<Element>,
		y: UnsafeMutablePointer<Element>,
		state: UnsafeMutablePointer<Bool>,
		length: Int
	) -> Int {
		switch MemoryLayout<Element>.size {
		case 8:
			return KSP.edge_fall(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				state,
				length
			)
		case 4:
			return KSP.edge_fall(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				state,
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func polyphaseDecimate<Element: DSPScalar>(
		x: UnsafePointer<Element>,
		factor: Int,
		taps: UnsafePointer<Element>,
		y: UnsafeMutablePointer<Element>,
		outLength: Int,
		tapLength: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.polyphase_decimate(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self),
				factor,
				UnsafeRawPointer(taps).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				outLength,
				tapLength
			)
		case 4:
			KSP.polyphase_decimate(
				UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self),
				factor,
				UnsafeRawPointer(taps).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				outLength,
				tapLength
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func undersampleNearest<Element: DSPScalar>(
		table: UnsafePointer<Element>,
		indices: UnsafePointer<Element>,
		y: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			KSP.undersample_nearest(
				UnsafeRawPointer(table).assumingMemoryBound(to: Float64.self),
				UnsafeRawPointer(indices).assumingMemoryBound(to: Float64.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float64.self),
				length
			)
		case 4:
			KSP.undersample_nearest(
				UnsafeRawPointer(table).assumingMemoryBound(to: Float32.self),
				UnsafeRawPointer(indices).assumingMemoryBound(to: Float32.self),
				UnsafeMutableRawPointer(y).assumingMemoryBound(to: Float32.self),
				length
			)
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}

	@inlinable @inline(__always)
	static func slerp<Element: DSPScalar>(
		shortest: Bool,
		q0: SIMD4<Float64>,
		q1: SIMD4<Float64>,
		x: UnsafePointer<Element>,
		y0: UnsafeMutablePointer<Element>,
		y1: UnsafeMutablePointer<Element>,
		y2: UnsafeMutablePointer<Element>,
		y3: UnsafeMutablePointer<Element>,
		length: Int
	) {
		switch MemoryLayout<Element>.size {
		case 8:
			let dq0 = simd_quatd(vector: simd_normalize(q0))
			let dq1 = simd_quatd(vector: simd_normalize(q1))
			let xp = UnsafeRawPointer(x).assumingMemoryBound(to: Float64.self)
			let p0 = UnsafeMutableRawPointer(y0).assumingMemoryBound(to: Float64.self)
			let p1 = UnsafeMutableRawPointer(y1).assumingMemoryBound(to: Float64.self)
			let p2 = UnsafeMutableRawPointer(y2).assumingMemoryBound(to: Float64.self)
			let p3 = UnsafeMutableRawPointer(y3).assumingMemoryBound(to: Float64.self)
			if shortest {
				KSP.slerp_shortest(dq0, dq1, xp, p0, p1, p2, p3, length)
			} else {
				KSP.slerp_longest(dq0, dq1, xp, p0, p1, p2, p3, length)
			}
		case 4:
			let fq0 = simd_quatf(vector: simd_normalize(SIMD4<Float32>(Float32(q0.x), Float32(q0.y), Float32(q0.z), Float32(q0.w))))
			let fq1 = simd_quatf(vector: simd_normalize(SIMD4<Float32>(Float32(q1.x), Float32(q1.y), Float32(q1.z), Float32(q1.w))))
			let xp = UnsafeRawPointer(x).assumingMemoryBound(to: Float32.self)
			let p0 = UnsafeMutableRawPointer(y0).assumingMemoryBound(to: Float32.self)
			let p1 = UnsafeMutableRawPointer(y1).assumingMemoryBound(to: Float32.self)
			let p2 = UnsafeMutableRawPointer(y2).assumingMemoryBound(to: Float32.self)
			let p3 = UnsafeMutableRawPointer(y3).assumingMemoryBound(to: Float32.self)
			if shortest {
				KSP.slerp_shortest(fq0, fq1, xp, p0, p1, p2, p3, length)
			} else {
				KSP.slerp_longest(fq0, fq1, xp, p0, p1, p2, p3, length)
			}
		default:
			preconditionFailure("Unsupported DSPScalar")
		}
	}
}

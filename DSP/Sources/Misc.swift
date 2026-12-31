//
//  Misc.swift
//  MUTE.DSP — RT-Safe Planar Helpers (Zero GCD Thread Dispatch on Render Paths)
//

import Accelerate
import Darwin

@inlinable
@inline(__always)
func copy(
	x: UnsafePointer<Float64>, ldx: Int,
	y: UnsafeMutablePointer<Float64>, ldy: Int,
	rows: Int, cols: Int
) {
	Float64.copyPlanar(from: x, srcStride: ldx, to: y, dstStride: ldy, channels: rows, frames: cols)
}

@inlinable
@inline(__always)
func move(
	x: UnsafePointer<Float64>, ldx: Int,
	y: UnsafeMutablePointer<Float64>, ldy: Int,
	rows: Int, cols: Int
) {
	guard rows > 0, cols > 0 else { return }
	for ch in 0..<rows {
		Darwin.memmove(
			y.advanced(by: ch * ldy),
			x.advanced(by: ch * ldx),
			cols * MemoryLayout<Float64>.stride
		)
	}
}

@inlinable
@inline(__always)
func zero(
	x: UnsafeMutablePointer<Float64>, ldx: Int,
	rows: Int, cols: Int
) {
	guard rows > 0, cols > 0 else { return }
	for ch in 0..<rows {
		Float64.Zero(x: x.advanced(by: ch * ldx), inc: 1, length: cols)
	}
}

@inlinable
@inline(__always)
func fold<T>(
	start: UnsafePointer<T>, count: Int, stream: Int, period: Int
) -> LazyMapSequence<StrideTo<Int>, UnsafeBufferPointer<T>> {
	stride(from: 0, to: stream * period, by: period).lazy.map {
		UnsafeBufferPointer(start: start.advanced(by: $0), count: count)
	}
}

@inlinable
@inline(__always)
func fold<T>(
	start: UnsafeMutablePointer<T>, count: Int, stream: Int, period: Int
) -> LazyMapSequence<StrideTo<Int>, UnsafeMutableBufferPointer<T>> {
	stride(from: 0, to: stream * period, by: period).lazy.map {
		UnsafeMutableBufferPointer(start: start.advanced(by: $0), count: count)
	}
}

@inlinable
@inline(__always)
func fold(target: Buffer) -> LazyMapSequence<StrideTo<Int>, UnsafeMutableBufferPointer<Float64>> {
	fold(start: target.start, count: target.period, stream: target.stream, period: target.period)
}

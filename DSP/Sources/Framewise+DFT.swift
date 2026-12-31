//
//  Framewise+DFT.swift
//  MUTE.DSP — General-Length STFT Overlap-Add Frame Processor (`Framewise.DFT.Ne`)
//

import CoreMedia
import Foundation
import Numerics

extension Framewise {
	public typealias DFT = FFT
}

public func framewise<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output count: Int,
	margin: Rational64 = 1,
	factor scale: Float64 = 1,
	ioproc value: @escaping @Sendable (CMTime, Int) throws -> @Sendable (
		CMTime,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>
	) -> Void
) -> Framewise.FFT.Ne<S> {
	fft(source, window: window, stride: stride, output: count, margin: margin, factor: scale, ioproc: value)
}

public func framewise<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output count: Int,
	margin: Rational64 = 1,
	factor scale: Float64 = 1,
	ioproc value: @escaping @Sendable (
		CMTime,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>,
		inout ArraySlice<UnsafeMutableBufferPointer<Float64>>
	) -> Void
) -> Framewise.FFT.Ne<S> {
	fft(source, window: window, stride: stride, output: count, margin: margin, factor: scale, ioproc: value)
}

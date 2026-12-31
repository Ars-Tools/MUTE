//
//  IO+Writer.swift
//  MUTE.ASP — Offline `DSP.Stream` Rendering to `AVAudioFile`
//

@preconcurrency import AVFoundation
@preconcurrency import CoreAudio
import CoreMedia
import DSP
import Foundation

extension AVAudioFile {
	public func write<S: DSP.Stream>(
		stream: S,
		for duration: any DSP.Duration,
		process each: any DSP.Duration
	) throws {
		let sampleRate = processingFormat.sampleRate
		let capacity = max(1, each.samples(sampleRate: sampleRate))
		let totalFrames = max(0, duration.samples(sampleRate: sampleRate))
		let channels = Int(processingFormat.channelCount)

		let f64Stream: any DSP.Stream<Float64>
		if let direct = stream as? any DSP.Stream<Float64> {
			f64Stream = direct
		} else if let s32 = stream as? any DSP.Stream<Float32> {
			f64Stream = DSP.cast(AnyStream(erasing: s32), to: Float64.self)
		} else {
			throw Error.unsupportedFormat
		}

		let kernel = try f64Stream(sampleRate: sampleRate, capacity: capacity)
		guard kernel.count == channels else {
			throw Error.unsupportedFormat
		}
		let workspace = kernel.makeWorkspace()
		let staging = Buffer(stream: channels, period: capacity)

		guard let f64Format = AVAudioFormat(
			commonFormat: .pcmFormatFloat64,
			sampleRate: sampleRate,
			discreteChannels: channels,
			interleaved: false
		),
		let targetPCM = AVAudioPCMBuffer(
			pcmFormat: f64Format,
			length: capacity,
			target: staging.start,
			stride: capacity
		) else {
			throw Error.pcmBufferNotAllocated
		}

		if processingFormat.commonFormat == .pcmFormatFloat64 && !processingFormat.isInterleaved {
			while isOpen, Int(framePosition) < totalFrames {
				let cur = Int(framePosition)
				let len = min(capacity, totalFrames - cur)
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cur),
					frameCount: len,
					flags: [.offline],
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: staging.start,
					channelCount: channels,
					frameCount: len,
					stride: capacity
				)
				kernel(ctx, into: outBuf)
				targetPCM.frameLength = AVAudioFrameCount(len)
				try write(from: targetPCM)
			}
		} else {
			guard let conv = AVAudioConverter(from: f64Format, to: processingFormat),
				  let convPCM = AVAudioPCMBuffer(pcmFormat: processingFormat, frameCapacity: AVAudioFrameCount(capacity)) else {
				throw Error.converterNotAllocated
			}
			while isOpen, Int(framePosition) < totalFrames {
				let cur = Int(framePosition)
				let len = min(capacity, totalFrames - cur)
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cur),
					frameCount: len,
					flags: [.offline],
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: staging.start,
					channelCount: channels,
					frameCount: len,
					stride: capacity
				)
				kernel(ctx, into: outBuf)
				targetPCM.frameLength = AVAudioFrameCount(len)
				convPCM.frameLength = AVAudioFrameCount(len)
				try conv.convert(to: convPCM, from: targetPCM)
				try write(from: convPCM)
			}
		}
	}
}

//
//  IO+Reader.swift
//  MUTE.ASP — Streaming Audio File Reader (`Playback`)
//

@preconcurrency import AVFoundation
@preconcurrency import CoreAudio
import Accelerate
import CoreMedia
import DSP
import Foundation
import Signal
import os.log

public struct Playback: DSP.Stream, Sendable {
	public typealias Element = Float64

	@usableFromInline let rawValue: AVAudioFile
	@usableFromInline let infinite: Bool

	@inlinable
	public init(path: URL, loop: Bool = true) throws {
		self.rawValue = try AVAudioFile(forReading: path)
		self.infinite = loop
	}

	@inlinable
	public var framePosition: some Signal<AVAudioFramePosition> {
		rawValue.kvoSignal(for: \.framePosition, emitInitial: true)
	}

	@usableFromInline
	static let subsystem = OSLog(subsystem: #file, category: .pointsOfInterest)

	@inlinable
	public var count: Int {
		Int(rawValue.processingFormat.channelCount)
	}

	public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Float64> {
		try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
		let chCount = Int(rawValue.processingFormat.channelCount)
		guard let outFormat = AVAudioFormat(
			commonFormat: .pcmFormatFloat64,
			sampleRate: sampleRate,
			discreteChannels: chCount,
			interleaved: false
		) else {
			throw Error.unsupportedFormat
		}
		guard let converter = AVAudioConverter(from: rawValue.processingFormat, to: outFormat) else {
			throw Error.converterNotAllocated
		}
		let staging = Buffer(stream: chCount, period: capacity)
		guard let targetPCM = AVAudioPCMBuffer(
			pcmFormat: outFormat,
			length: capacity,
			target: staging.start,
			stride: capacity
		) else {
			throw Error.pcmBufferNotAllocated
		}

		let file = rawValue
		let loop = infinite
		let loader: @Sendable (AVAudioPacketCount, UnsafeMutablePointer<AVAudioConverterInputStatus>) -> AVAudioBuffer? = { packets, outStatus in
			guard let readBuf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: packets) else {
				outStatus.pointee = .endOfStream
				return nil
			}
			if loop {
				while file.isOpen {
					do {
						try file.read(into: readBuf)
						if readBuf.frameLength > 0 {
							outStatus.pointee = .haveData
							return readBuf
						}
						file.framePosition = 0
					} catch {
						file.framePosition = 0
					}
				}
				outStatus.pointee = .endOfStream
				return nil
			} else {
				guard file.isOpen else {
					outStatus.pointee = .endOfStream
					return nil
				}
				do {
					try file.read(into: readBuf)
					if readBuf.frameLength > 0 {
						outStatus.pointee = .haveData
						return readBuf
					}
					outStatus.pointee = .endOfStream
					return nil
				} catch {
					outStatus.pointee = .noDataNow
					return nil
				}
			}
		}

		return DSP.Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
			let n = ctx.frameCount
			targetPCM.frameLength = AVAudioFrameCount(n)
			var err: NSError? = nil
			switch converter.convert(to: targetPCM, error: &err, withInputFrom: loader) {
			case .haveData:
				for ch in 0..<chCount {
					Float64.copy(
						from: UnsafePointer(staging.start.advanced(by: ch * capacity)),
						to: out.channelPointer(ch),
						count: n
					)
				}
			case .error, .endOfStream:
				os_log(.error, log: Playback.subsystem, "no longer load signal")
				out.clear(frames: n)
			case .inputRanDry:
				out.clear(frames: n)
			@unknown default:
				out.clear(frames: n)
			}
		}
	}
}

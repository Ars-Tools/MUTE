//
//  Generator+TTS.swift
//  MUTE.ASP — Speech Synthesis Stream (`TTS.Kr`)
//

@preconcurrency import AVFoundation
import CLK
import DSP
import Foundation
import Signal
import Synchronization
import os.log

extension AVSpeechUtterance: @retroactive @unchecked Sendable {}

public enum TTS {
	private final class SynthBox: @unchecked Sendable {
		let synth = AVSpeechSynthesizer()
	}
	@usableFromInline
	static let subsystem = OSLog(subsystem: String(describing: TTS.self), category: .pointsOfInterest)

	@usableFromInline
	final class Bridge: @unchecked Sendable {
		@usableFromInline let converter: AVAudioConverter
		@usableFromInline var queue: ArraySlice<AVAudioBuffer>

		@inlinable
		init(from: AVAudioFormat, to: AVAudioFormat) throws {
			guard let conv = AVAudioConverter(from: from, to: to) else {
				throw Error.converterNotAllocated
			}
			self.converter = conv
			self.queue = ArraySlice()
		}

		@inlinable
		func render(to buffer: AVAudioPCMBuffer) {
			var err: NSError? = nil
			let status = converter.convert(to: buffer, error: &err) { [unowned self] _, outStatus in
				if queue.isEmpty {
					outStatus.pointee = .noDataNow
					return nil
				} else {
					outStatus.pointee = .haveData
					return queue.popFirst()
				}
			}
			let resolved: AVAudioConverterOutputStatus = (err != nil) ? .error : status
			switch resolved {
			case .haveData, .inputRanDry:
				break
			case .endOfStream:
				os_log(.error, log: TTS.subsystem, "AVConverter Status: EOF")
			case .error:
				os_log(.error, log: TTS.subsystem, "AVConverter Status: ERR")
			@unknown default:
				break
			}
		}
	}

	public struct Kr<Source: Signal<AVSpeechUtterance>>: DSP.Stream, Sendable {
		public typealias Element = Float64
		public let signal: Source

		public init(signal: Source) {
			self.signal = signal
		}

		@inlinable
		public var count: Int { 1 }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Float64> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard let format = AVAudioFormat(
				commonFormat: .pcmFormatFloat64,
				sampleRate: sampleRate,
				discreteChannels: 1,
				interleaved: false
			) else {
				throw Error.unsupportedFormat
			}
			let staging = Buffer(stream: 1, period: capacity)
			guard let targetPCM = AVAudioPCMBuffer(
				pcmFormat: format,
				length: capacity,
				target: staging.start,
				stride: capacity
			) else {
				throw Error.pcmBufferNotAllocated
			}

			let handler = try Mutex<TTS.Bridge>(TTS.Bridge(from: format, to: format))
			let synthBox = SynthBox()
			let bag = SubscriptionBag()
			bag.insert(signal.subscribe { [synthBox] utterance in
				synthBox.synth.write(utterance) { packet in
					handler.withLock { bridge in
						if bridge.converter.inputFormat != packet.format {
							if let next = try? TTS.Bridge(from: packet.format, to: format) {
								bridge = next
							} else {
								os_log(.error, log: TTS.subsystem, "no converter allocated")
								return
							}
						}
						bridge.queue.append(packet)
					}
				}
			})

			return DSP.Kernel(count: 1, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				let n = ctx.frameCount
				Float64.Zero(x: staging.start, inc: 1, length: n)
				targetPCM.frameLength = AVAudioFrameCount(n)
				withExtendedLifetime((synthBox, bag)) {
					handler.withLock { $0.render(to: targetPCM) }
				}
				Float64.Copy(x: UnsafePointer(staging.start), inc: 1, y: out.channelPointer(0), inc: 1, length: n)
			}
		}
	}
}

public func tts<Sig: Signal<AVSpeechUtterance>>(text signal: Sig) -> TTS.Kr<Sig> {
	TTS.Kr(signal: signal)
}

@inlinable
public func tts<Sig: Signal<String>>(
	text signal: Sig,
	voice: AVSpeechSynthesisVoice? = nil
) -> TTS.Kr<MapSignal<Sig, AVSpeechUtterance>> {
	tts(text: signal.map { str in
		let utterance = AVSpeechUtterance(string: str)
		utterance.voice = voice
		return utterance
	})
}

@inlinable
public func tts(text string: String) -> TTS.Kr<MapSignal<JustSignal<String>, AVSpeechUtterance>> {
	tts(text: JustSignal(string))
}

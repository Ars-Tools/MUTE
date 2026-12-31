//
//  AUv3+Bus+Input.swift
//  MUTE.ASP — AUv3 Input Bus Bridges (`Input.Direct` & `Input.WithConverter`)
//

@preconcurrency import AVFoundation
@preconcurrency import AudioUnit
import Accelerate
import CoreMedia
import DSP
import Foundation
import KSP
import Signal
import Synchronization
import os.log

public enum Input {
	protocol `Protocol`: AUAudioUnitBus {
		func allocate() throws
		func deallocate()
		func fetch(
			flags: UnsafeMutablePointer<AudioUnitRenderActionFlags>,
			stamp: UnsafePointer<AudioTimeStamp>,
			count: AUAudioFrameCount,
			block: @escaping AURenderPullInputBlock
		) -> AUAudioUnitStatus
	}

	public final class Direct: AUAudioUnitBus, @unchecked Sendable {
		@usableFromInline
		var buffer: AVAudioPCMBuffer

		@inlinable
		public init(sampleRate: Float64, target: Int) throws {
			buffer = AVAudioPCMBuffer()
			guard let format = AVAudioFormat(sampleRate: sampleRate, discreteChannels: target) else {
				throw Error.unsupportedFormat
			}
			try super.init(format: format)
		}
	}

	public final class WithConverter: AUAudioUnitBus, @unchecked Sendable {
		@usableFromInline
		var latest: (AudioUnitRenderActionFlags, AudioTimeStamp, AURenderPullInputBlock)

		@inlinable
		public init(sampleRate: Float64, target: Int) throws {
			guard let format = AVAudioFormat(sampleRate: sampleRate, discreteChannels: target) else {
				throw Error.unsupportedFormat
			}
			latest = (
				AudioUnitRenderActionFlags(),
				AudioTimeStamp(),
				type(of: self).UninitializedRenderPullInputBlock
			)
			try super.init(format: format)
		}
	}
}

extension Input.Direct {
	@usableFromInline
	static let subsystem = OSLog(subsystem: String(describing: Input.Direct.self), category: .pointsOfInterest)
}

extension Input.Direct: Input.`Protocol` {
	@inlinable
	func allocate() throws {
		guard let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: ownerAudioUnit.maximumFramesToRender) else {
			throw Error.unsupportedFormat
		}
		buffer = pcm
	}

	@inlinable
	func deallocate() {
		buffer = AVAudioPCMBuffer()
	}

	@inlinable
	func fetch(
		flags: UnsafeMutablePointer<AudioUnitRenderActionFlags>,
		stamp: UnsafePointer<AudioTimeStamp>,
		count: AUAudioFrameCount,
		block: AURenderPullInputBlock
	) -> AUAudioUnitStatus {
		buffer.frameLength = count
		return block(flags, stamp, count, index, buffer.mutableAudioBufferList)
	}
}

extension Input.Direct: DSP.Stream {
	public typealias Element = Float64

	public var count: Int {
		Int(format.channelCount)
	}

	public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Float64> {
		try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
		let chCount = Int(format.channelCount)
		let validFlag = Atomic<Bool>(false)
		let bag = SubscriptionBag()
		bag.insert(
			kvoSignal(for: \.format, emitInitial: true)
				.map { abs($0.sampleRate - sampleRate) < 1e-3 }
				.subscribe { ok in
					validFlag.store(ok, ordering: .releasing)
				}
		)
		let scratchBytes = align64(chCount * capacity * MemoryLayout<Float64>.stride)

		return DSP.Kernel(
			count: chCount,
			sampleRate: sampleRate,
			capacity: capacity,
			workspaceByteCount: scratchBytes
		) { [unowned self] ctx, out in
			guard let ws = ctx.workspace else { return }
			let n = ctx.frameCount
			let isOk = withExtendedLifetime(bag) { validFlag.load(ordering: .acquiring) }
			guard isOk else {
				out.clear(frames: n)
				return
			}
			let tmp = ws.assumingMemoryBound(to: Float64.self)
			buffer.copy(length: n, target: tmp, stride: n)
			for ch in 0..<chCount {
				Float64.Copy(x: UnsafePointer(tmp.advanced(by: ch * n)), inc: 1, y: out.channelPointer(ch), inc: 1, length: n)
			}
		}
	}
}

extension Input.WithConverter {
	@usableFromInline
	static let subsystem = OSLog(subsystem: String(describing: Input.WithConverter.self), category: .pointsOfInterest)

	@usableFromInline
	nonisolated(unsafe) static let UninitializedRenderPullInputBlock: AURenderPullInputBlock = { _, _, _, _, _ in
		kAudioUnitErr_FormatNotSupported
	}
}

extension Input.WithConverter: Input.`Protocol` {
	@inlinable func allocate() throws {}
	@inlinable func deallocate() {}

	@inlinable
	func fetch(
		flags: UnsafeMutablePointer<AudioUnitRenderActionFlags>,
		stamp: UnsafePointer<AudioTimeStamp>,
		count: AUAudioFrameCount,
		block: @escaping AURenderPullInputBlock
	) -> AUAudioUnitStatus {
		latest = (flags.pointee, stamp.pointee, block)
		return kAudio_NoError
	}
}

extension Input.WithConverter: DSP.Stream {
	public typealias Element = Float64

	public var count: Int {
		Int(format.channelCount)
	}

	public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Float64> {
		try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
		let chCount = Int(format.channelCount)
		guard let targetFmt = AVAudioFormat(
			commonFormat: .pcmFormatFloat64,
			sampleRate: sampleRate,
			discreteChannels: chCount,
			interleaved: false
		) else {
			throw Error.unsupportedFormat
		}

		let targetStorage = Buffer(stream: chCount, period: capacity)
		guard let targetPCM = AVAudioPCMBuffer(
			pcmFormat: targetFmt,
			length: capacity,
			target: targetStorage.start,
			stride: capacity
		) else {
			throw Error.pcmBufferNotAllocated
		}

		final class ConverterRing: @unchecked Sendable {
			let slots: UnsafeMutablePointer<(AVAudioPCMBuffer, AVAudioConverter)>
			let active = Atomic<Int>(0)
			init() {
				slots = .allocate(capacity: 2)
				slots.initialize(repeating: (AVAudioPCMBuffer(), AVAudioConverter()), count: 2)
			}
			deinit {
				slots.deinitialize(count: 2)
				slots.deallocate()
			}
			func publish(_ pair: (AVAudioPCMBuffer, AVAudioConverter)) {
				let next = 1 - active.load(ordering: .relaxed)
				slots[next] = pair
				active.store(next, ordering: .releasing)
			}
			@inline(__always)
			func current() -> (AVAudioPCMBuffer, AVAudioConverter) {
				slots[active.load(ordering: .acquiring)]
			}
		}

		let ring = ConverterRing()
		let bag = SubscriptionBag()
		bag.insert(
			kvoSignal(for: \.format, emitInitial: true)
				.combineLatest(ownerAudioUnit.kvoSignal(for: \.maximumFramesToRender, emitInitial: true))
				.map { ($0, AVAudioFrameCount(fma(Float64($1), $0.sampleRate / targetFmt.sampleRate, 0.5))) }
				.compactMap { AVAudioPCMBuffer(pcmFormat: $0.0, frameCapacity: $0.1) }
				.compactMap { src in AVAudioConverter(from: src.format, to: targetFmt).map { (src, $0) } }
				.subscribe { pair in
					pair.1.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_MinimumPhase
					ring.publish(pair)
				}
		)

		return DSP.Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { [unowned self] ctx, out in
			let n = ctx.frameCount
			let (b, c) = withExtendedLifetime(bag) { ring.current() }
			targetPCM.frameLength = AVAudioFrameCount(n)
			let _ = targetStorage

			var err: NSError? = nil
			let factor = c.inputFormat.sampleRate / c.outputFormat.sampleRate
			var t = Int64((Float64(ctx.sampleTime) * factor).rounded(.up))
			let status = c.convert(to: targetPCM, error: &err) { [unowned self] reqFrames, outStatus in
				var ts = AudioTimeStamp(
					mSampleTime: Float64(t + Int64(reqFrames)),
					mHostTime: latest.1.mHostTime,
					mRateScalar: latest.1.mRateScalar * factor,
					mWordClockTime: latest.1.mWordClockTime,
					mSMPTETime: latest.1.mSMPTETime,
					mFlags: latest.1.mFlags,
					mReserved: latest.1.mReserved
				)
				t += Int64(reqFrames)
				b.frameLength = reqFrames
				switch latest.2(&latest.0, &ts, reqFrames, index, b.mutableAudioBufferList) {
				case kAudio_NoError:
					outStatus.pointee = .haveData
					return b
				default:
					outStatus.pointee = .noDataNow
					return nil
				}
			}

			let resolved: AVAudioConverterOutputStatus = (err != nil) ? .error : status
			switch resolved {
			case .haveData:
				for ch in 0..<chCount {
					Float64.Copy(x: UnsafePointer(targetStorage.start.advanced(by: ch * capacity)), inc: 1, y: out.channelPointer(ch), inc: 1, length: n)
				}
			case .inputRanDry, .endOfStream, .error:
				out.clear(frames: n)
			@unknown default:
				out.clear(frames: n)
			}
		}
	}
}

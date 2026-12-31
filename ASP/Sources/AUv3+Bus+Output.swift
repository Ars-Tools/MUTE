//
//  AUv3+Bus+Output.swift
//  MUTE.ASP — Zero-Allocation AUv3 Output Bus Bridges (`Output.Direct` & `Output.WithConverter`)
//

@preconcurrency import AVFoundation
@preconcurrency import AudioUnit
@preconcurrency import CoreAudio
import Accelerate
import CoreMedia
import DSP
import Foundation
import os.log

public enum Output {
	protocol `Protocol`: AUAudioUnitBus, Sendable {
		func allocate() throws
		func deallocate()
		func callAsFunction(at: Float64, to: AVAudioFrameCount, of: UnsafeMutablePointer<AudioBufferList>) -> AUAudioUnitStatus
	}

	public final class Direct: AUAudioUnitBus, @unchecked Sendable {
		@usableFromInline let source: any DSP.Stream<Float64>
		@usableFromInline var kernel: @Sendable (Float64, Int, UnsafeMutableAudioBufferListPointer) -> AUAudioUnitStatus

		public init<S: DSP.Stream>(sampleRate: Float64, source stream: S) throws where S.Element == Float64 {
			self.source = stream
			self.kernel = type(of: self).UninitializedKernel
			guard let format = AVAudioFormat(sampleRate: sampleRate, discreteChannels: stream.count) else {
				throw Error.unsupportedFormat
			}
			try super.init(format: format)
		}

		public init<S: DSP.Stream>(sampleRate: Float64, source stream: S) throws where S.Element == Float32 {
			self.source = DSP.cast(stream, to: Float64.self)
			self.kernel = type(of: self).UninitializedKernel
			guard let format = AVAudioFormat(sampleRate: sampleRate, discreteChannels: stream.count) else {
				throw Error.unsupportedFormat
			}
			try super.init(format: format)
		}

		@_disfavoredOverload
		public init(sampleRate: Float64, source stream: any DSP.Stream<Float64>) throws {
			self.source = stream
			self.kernel = type(of: self).UninitializedKernel
			guard let format = AVAudioFormat(sampleRate: sampleRate, discreteChannels: stream.count) else {
				throw Error.unsupportedFormat
			}
			try super.init(format: format)
		}
	}

	public final class WithConverter: AUAudioUnitBus, @unchecked Sendable {
		@usableFromInline let source: any DSP.Stream<Float64>
		@usableFromInline let desire: Float64
		@usableFromInline var kernel: @Sendable (Float64, Int, UnsafeMutablePointer<AudioBufferList>) -> AUAudioUnitStatus

		public init<S: DSP.Stream>(sampleRate: Float64, source stream: S) throws where S.Element == Float64 {
			self.source = stream
			self.desire = sampleRate
			self.kernel = type(of: self).UninitializedKernel
			guard let format = AVAudioFormat(sampleRate: sampleRate, discreteChannels: stream.count) else {
				throw Error.unsupportedFormat
			}
			try super.init(format: format)
		}

		public init<S: DSP.Stream>(sampleRate: Float64, source stream: S) throws where S.Element == Float32 {
			self.source = DSP.cast(stream, to: Float64.self)
			self.desire = sampleRate
			self.kernel = type(of: self).UninitializedKernel
			guard let format = AVAudioFormat(sampleRate: sampleRate, discreteChannels: stream.count) else {
				throw Error.unsupportedFormat
			}
			try super.init(format: format)
		}

		@_disfavoredOverload
		public init(sampleRate: Float64, source stream: any DSP.Stream<Float64>) throws {
			self.source = stream
			self.desire = sampleRate
			self.kernel = type(of: self).UninitializedKernel
			guard let format = AVAudioFormat(sampleRate: sampleRate, discreteChannels: stream.count) else {
				throw Error.unsupportedFormat
			}
			try super.init(format: format)
		}
	}
}

extension Output.Direct {
	@usableFromInline
	static let UninitializedKernel: @Sendable (Float64, Int, UnsafeMutableAudioBufferListPointer) -> AUAudioUnitStatus = { _, _, _ in
		kAudioUnitErr_Uninitialized
	}

	@usableFromInline
	static let subsystem = OSLog(subsystem: String(describing: Output.Direct.self), category: .pointsOfInterest)
}

extension Output.Direct: Output.`Protocol` {
	@inlinable
	func allocate() throws {
		let sampleRate = format.sampleRate
		let channels = Int(format.channelCount)
		let capacity = max(1, Int(ownerAudioUnit.maximumFramesToRender))
		let compiled = try source(sampleRate: sampleRate, capacity: capacity)
		guard compiled.count == channels else {
			throw Error.unsupportedFormat
		}
		// Pre-allocate caller workspace and planar Float64 staging buffer ONCE off-RT:
		let workspace = compiled.makeWorkspace()
		let planarScratch = Buffer(stream: channels, period: capacity)

		kernel = switch (format.commonFormat, format.isInterleaved) {
		case (.pcmFormatFloat64, false):
			{ cursor, length, target in
				guard length <= capacity else { return kAudioUnitErr_TooManyFramesToProcess }
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cursor.rounded(.toNearestOrAwayFromZero)),
					frameCount: length,
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: planarScratch.start,
					channelCount: channels,
					frameCount: length,
					stride: capacity
				)
				compiled(ctx, into: outBuf)
				for ch in 0..<min(channels, target.count) {
					if let dst = target[ch].mData?.assumingMemoryBound(to: Float64.self) {
						Float64.Copy(x: UnsafePointer(planarScratch.start.advanced(by: ch * capacity)), inc: 1, y: dst, inc: 1, length: length)
					}
				}
				return kAudio_NoError
			}

		case (.pcmFormatFloat64, true):
			{ cursor, length, target in
				guard length <= capacity,
					  let dst = target.first?.mData?.assumingMemoryBound(to: Float64.self) else {
					return kAudioUnitErr_Unauthorized
				}
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cursor.rounded(.toNearestOrAwayFromZero)),
					frameCount: length,
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: planarScratch.start,
					channelCount: channels,
					frameCount: length,
					stride: capacity
				)
				compiled(ctx, into: outBuf)
				for ch in 0..<channels {
					cblas_dcopy(length, planarScratch.start.advanced(by: ch * capacity), 1, dst.advanced(by: ch), channels)
				}
				return kAudio_NoError
			}

		case (.pcmFormatFloat32, false):
			{ cursor, length, target in
				guard length <= capacity else { return kAudioUnitErr_TooManyFramesToProcess }
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cursor.rounded(.toNearestOrAwayFromZero)),
					frameCount: length,
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: planarScratch.start,
					channelCount: channels,
					frameCount: length,
					stride: capacity
				)
				compiled(ctx, into: outBuf)
				for ch in 0..<min(channels, target.count) {
					if let dst = target[ch].mData?.assumingMemoryBound(to: Float32.self) {
						vDSP_vdpsp(planarScratch.start.advanced(by: ch * capacity), 1, dst, 1, vDSP_Length(length))
					}
				}
				return kAudio_NoError
			}

		case (.pcmFormatFloat32, true):
			{ cursor, length, target in
				guard length <= capacity,
					  let dst = target.first?.mData?.assumingMemoryBound(to: Float32.self) else {
					return kAudioUnitErr_Unauthorized
				}
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cursor.rounded(.toNearestOrAwayFromZero)),
					frameCount: length,
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: planarScratch.start,
					channelCount: channels,
					frameCount: length,
					stride: capacity
				)
				compiled(ctx, into: outBuf)
				for ch in 0..<channels {
					vDSP_vdpsp(planarScratch.start.advanced(by: ch * capacity), 1, dst.advanced(by: ch), vDSP_Stride(channels), vDSP_Length(length))
				}
				return kAudio_NoError
			}

		case (.pcmFormatInt32, false):
			{ cursor, length, target in
				guard length <= capacity else { return kAudioUnitErr_TooManyFramesToProcess }
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cursor.rounded(.toNearestOrAwayFromZero)),
					frameCount: length,
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: planarScratch.start,
					channelCount: channels,
					frameCount: length,
					stride: capacity
				)
				compiled(ctx, into: outBuf)
				for ch in 0..<min(channels, target.count) {
					if let dst = target[ch].mData?.assumingMemoryBound(to: Int32.self) {
						let row = planarScratch.start.advanced(by: ch * capacity)
						Float64.Scale(x: UnsafePointer(row), inc: 1, y: 0x1.0p31, z: row, inc: 1, length: length)
						Float64.Clip(x: UnsafePointer(row), inc: 1, low: -2_147_483_648.0, high: 2_147_483_647.0, z: row, inc: 1, length: length)
						vDSP_vfixr32D(row, 1, dst, 1, vDSP_Length(length))
					}
				}
				return kAudio_NoError
			}

		case (.pcmFormatInt32, true):
			{ cursor, length, target in
				guard length <= capacity,
					  let dst = target.first?.mData?.assumingMemoryBound(to: Int32.self) else {
					return kAudioUnitErr_Unauthorized
				}
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cursor.rounded(.toNearestOrAwayFromZero)),
					frameCount: length,
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: planarScratch.start,
					channelCount: channels,
					frameCount: length,
					stride: capacity
				)
				compiled(ctx, into: outBuf)
				for ch in 0..<channels {
					let row = planarScratch.start.advanced(by: ch * capacity)
					Float64.Scale(x: UnsafePointer(row), inc: 1, y: 0x1.0p31, z: row, inc: 1, length: length)
					Float64.Clip(x: UnsafePointer(row), inc: 1, low: -2_147_483_648.0, high: 2_147_483_647.0, z: row, inc: 1, length: length)
					vDSP_vfixr32D(row, 1, dst.advanced(by: ch), vDSP_Stride(channels), vDSP_Length(length))
				}
				return kAudio_NoError
			}

		case (.pcmFormatInt16, false):
			{ cursor, length, target in
				guard length <= capacity else { return kAudioUnitErr_TooManyFramesToProcess }
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cursor.rounded(.toNearestOrAwayFromZero)),
					frameCount: length,
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: planarScratch.start,
					channelCount: channels,
					frameCount: length,
					stride: capacity
				)
				compiled(ctx, into: outBuf)
				for ch in 0..<min(channels, target.count) {
					if let dst = target[ch].mData?.assumingMemoryBound(to: Int16.self) {
						let row = planarScratch.start.advanced(by: ch * capacity)
						Float64.Scale(x: UnsafePointer(row), inc: 1, y: 0x1.0p15, z: row, inc: 1, length: length)
						Float64.Clip(x: UnsafePointer(row), inc: 1, low: -32_768.0, high: 32_767.0, z: row, inc: 1, length: length)
						vDSP_vfixr16D(row, 1, dst, 1, vDSP_Length(length))
					}
				}
				return kAudio_NoError
			}

		case (.pcmFormatInt16, true):
			{ cursor, length, target in
				guard length <= capacity,
					  let dst = target.first?.mData?.assumingMemoryBound(to: Int16.self) else {
					return kAudioUnitErr_Unauthorized
				}
				let ctx = RenderContext<Float64>(
					sampleTime: Int64(cursor.rounded(.toNearestOrAwayFromZero)),
					frameCount: length,
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: planarScratch.start,
					channelCount: channels,
					frameCount: length,
					stride: capacity
				)
				compiled(ctx, into: outBuf)
				for ch in 0..<channels {
					let row = planarScratch.start.advanced(by: ch * capacity)
					Float64.Scale(x: UnsafePointer(row), inc: 1, y: 0x1.0p15, z: row, inc: 1, length: length)
					Float64.Clip(x: UnsafePointer(row), inc: 1, low: -32_768.0, high: 32_767.0, z: row, inc: 1, length: length)
					vDSP_vfixr16D(row, 1, dst.advanced(by: ch), vDSP_Stride(channels), vDSP_Length(length))
				}
				return kAudio_NoError
			}

		case (.otherFormat, false), (.otherFormat, true):
			throw Error.unsupportedFormat
		@unknown default:
			throw Error.unsupportedFormat
		}
	}

	@inlinable
	func deallocate() {
		kernel = type(of: self).UninitializedKernel
	}

	@inlinable
	func callAsFunction(at moment: Float64, to length: AVAudioFrameCount, of buffer: UnsafeMutablePointer<AudioBufferList>) -> AUAudioUnitStatus {
		kernel(moment, Int(length), UnsafeMutableAudioBufferListPointer(buffer))
	}
}

extension Output.WithConverter {
	@usableFromInline
	static let UninitializedKernel: @Sendable (Float64, Int, UnsafeMutablePointer<AudioBufferList>) -> AUAudioUnitStatus = { _, _, _ in
		kAudioUnitErr_Uninitialized
	}

	@usableFromInline
	static let subsystem = OSLog(subsystem: String(describing: Output.WithConverter.self), category: .pointsOfInterest)
}

extension Output.WithConverter: Output.`Protocol` {
	@inlinable
	func allocate() throws {
		guard let srcFormat = AVAudioFormat(commonFormat: .pcmFormatFloat64, sampleRate: desire, discreteChannels: source.count, interleaved: false),
			  let converter = AVAudioConverter(from: srcFormat, to: format) else {
			throw Error.unsupportedFormat
		}
		let factor = converter.inputFormat.sampleRate / converter.outputFormat.sampleRate
		converter.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_MinimumPhase
		let capacity = max(1, Int(fma(factor, Float64(ownerAudioUnit.maximumFramesToRender), 0.5)))
		let channels = Int(srcFormat.channelCount)
		let compiled = try source(sampleRate: converter.inputFormat.sampleRate, capacity: capacity)
		let workspace = compiled.makeWorkspace()
		let planarStorage = Buffer(stream: channels, period: capacity)

		let maxOutFrames = max(1, Int(ownerAudioUnit.maximumFramesToRender))
		let bytesPerFrame = Int(converter.outputFormat.streamDescription.pointee.mBytesPerFrame)
		guard let pcmBuffer = AVAudioPCMBuffer(
			pcmFormat: converter.inputFormat,
			length: capacity,
			target: planarStorage.start,
			stride: capacity
		),
		let outPCM = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: AVAudioFrameCount(maxOutFrames)) else {
			throw Error.unsupportedFormat
		}

		kernel = { cursor, length, targetABL in
			guard length <= maxOutFrames else { return kAudioUnitErr_TooManyFramesToProcess }
			outPCM.frameLength = AVAudioFrameCount(length)
			var samplePos = Int64((cursor * factor).rounded(.up))
			var err: NSError? = nil
			let status = converter.convert(to: outPCM, error: &err) { reqPackets, outStatus in
				let n = min(capacity, Int(reqPackets))
				let ctx = RenderContext<Float64>(
					sampleTime: samplePos,
					frameCount: n,
					workspace: workspace.baseAddress
				)
				let outBuf = PlanarMutableBuffer<Float64>.strided(
					base: planarStorage.start,
					channelCount: channels,
					frameCount: n,
					stride: capacity
				)
				compiled(ctx, into: outBuf)
				samplePos += Int64(n)
				pcmBuffer.frameLength = AVAudioFrameCount(n)
				outStatus.pointee = .haveData
				return pcmBuffer
			}
			let resolved: AVAudioConverterOutputStatus = (err != nil) ? .error : status
			switch resolved {
			case .haveData:
				let srcList = UnsafeMutableAudioBufferListPointer(outPCM.mutableAudioBufferList)
				let dstList = UnsafeMutableAudioBufferListPointer(targetABL)
				let copyBytes = length * max(1, bytesPerFrame)
				for i in 0..<min(srcList.count, dstList.count) {
					if let s = srcList[i].mData, let d = dstList[i].mData {
						let nBytes = min(copyBytes, min(Int(srcList[i].mDataByteSize), Int(dstList[i].mDataByteSize)))
						Darwin.memcpy(d, s, nBytes)
					}
				}
				return kAudio_NoError
			case .inputRanDry:
				return kAudioUnitErr_TooManyFramesToProcess
			case .endOfStream:
				return kAudioUnitErr_CannotDoInCurrentContext
			case .error:
				return kAudioUnitErr_Unauthorized
			@unknown default:
				return kAudioUnitErr_Unauthorized
			}
		}
	}

	@inlinable
	func deallocate() {
		kernel = type(of: self).UninitializedKernel
	}

	@inlinable
	func callAsFunction(at moment: Float64, to length: AVAudioFrameCount, of buffer: UnsafeMutablePointer<AudioBufferList>) -> AUAudioUnitStatus {
		kernel(moment, Int(length), buffer)
	}
}

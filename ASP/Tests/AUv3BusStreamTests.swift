//
//  AUv3BusStreamTests.swift
//  MUTE.ASP — Offline AUv3 `internalRenderBlock`, `AVAudioFile.write`, `Playback`, & `BSP`/`FSP` Stream Verification
//

@preconcurrency import AVFoundation
@preconcurrency import AudioUnit
@testable import ASP
import BSP
import DSP
import FSP
import Foundation
import Signal
import Testing

private final class TestSynthAU: Universal {}

@Suite("MUTE.ASP AUv3 Stream Bus & File I/O Integration Tests")
struct AUv3BusStreamTests {
	@Test("ASP.Universal + Output.Direct renders DSP/FSP/BSP stream via internalRenderBlock and drops Signal subscription on deallocate")
	func auv3InternalRenderBlockAndSignalTeardown() throws {
		let cutoffProp = Property<Float64>(2_400.0)
		let gainProp = Property<Float64>(0.5)
		#expect(cutoffProp.subscriberCount == 0)
		#expect(gainProp.subscriberCount == 0)

		let desc = AudioComponentDescription(
			componentType: kAudioUnitType_Generator,
			componentSubType: FourCharCode(four: "tsts"),
			componentManufacturer: FourCharCode(four: "@ars"),
			componentFlags: 0,
			componentFlagsMask: 0
		)
		AUAudioUnit.registerSubclass(TestSynthAU.self, as: desc, name: "TestSynthAU", version: 1)
		let au = try TestSynthAU(componentDescription: desc, options: [])
		au.maximumFramesToRender = 64

		// Build stereo stream combining DSP + FSP (Property-driven Rn cascade) + BSP (Comb APF):
		let osc = stack(
			DSP.sin(Float64.self, freqs: 440.0, ratio: 0.0),
			DSP.tri(Float64.self, freqs: 660.0, ratio: 0.5)
		)
		let shaped = filter(
			filter(osc, sos: .lpf(ω₀: cutoffProp, Q: 0.707)),
			apf: (lag: 8 as Samples, gain: 0.4)
		) * const(gainProp)

		let outBus = try Output.Direct(sampleRate: 48_000.0, source: shaped)
		// Configure host format to standard CoreAudio non-interleaved Float32 stereo:
		let hostFmt = AVAudioFormat(standardFormatWithSampleRate: 48_000.0, channels: 2)!
		try outBus.setFormat(hostFmt)
		au.append(outBus)

		try au.allocateRenderResources()
		#expect(cutoffProp.subscriberCount == 1)
		#expect(gainProp.subscriberCount == 1)

		let renderBlock = au.internalRenderBlock
		let pcm = AVAudioPCMBuffer(pcmFormat: hostFmt, frameCapacity: 64)!
		pcm.frameLength = 64

		var flags = AudioUnitRenderActionFlags()
		var ts = AudioTimeStamp()
		ts.mSampleTime = 0
		ts.mFlags = .sampleTimeValid

		let status = renderBlock(&flags, &ts, 64, 0, pcm.mutableAudioBufferList, nil, nil)
		#expect(status == noErr)

		let ch0 = Array(UnsafeBufferPointer(start: pcm.floatChannelData![0], count: 64))
		let ch1 = Array(UnsafeBufferPointer(start: pcm.floatChannelData![1], count: 64))
		#expect(ch0.contains { abs($0) > 0.05 })
		#expect(ch1.contains { abs($0) > 0.05 })

		au.deallocateRenderResources()
		#expect(cutoffProp.subscriberCount == 0)
		#expect(gainProp.subscriberCount == 0)
	}

	@Test("AVAudioFile.write(stream:for:process:) and Playback(path:loop:) roundtrip cleanly")
	func audioFileWriteAndPlaybackRoundtrip() throws {
		let tmpURL = FileManager.default.temporaryDirectory
			.appendingPathComponent("mute_asp_stream_\(UUID().uuidString).caf")
		defer { try? FileManager.default.removeItem(at: tmpURL) }

		let sr = 48_000.0
		let src = DSP.sin(Float32.self, freqs: 1_000.0, ratio: 0.0) * Float32(0.5)
		do {
			let settings: [String: Any] = [
				AVFormatIDKey: kAudioFormatLinearPCM,
				AVSampleRateKey: sr,
				AVNumberOfChannelsKey: 1,
				AVLinearPCMBitDepthKey: 32,
				AVLinearPCMIsFloatKey: true,
				AVLinearPCMIsNonInterleaved: true
			]
			let outFile = try AVAudioFile(forWriting: tmpURL, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
			try outFile.write(stream: src, for: 256 as Samples, process: 64 as Samples)
		}

		let player = try Playback(path: tmpURL, loop: false)
		let kernel = try player(sampleRate: sr, capacity: 256)
		var readBack = [Float64](repeating: 0, count: 256)
		readBack.withUnsafeMutableBufferPointer { ptr in
			let out = PlanarMutableBuffer<Float64>.strided(base: ptr.baseAddress!, channelCount: 1, frameCount: 256, stride: 256)
			kernel(RenderContext(sampleTime: 0, frameCount: 256), into: out)
		}
		let peak = readBack.map(abs).max() ?? 0.0
		#expect(abs(peak - 0.5) < 1e-2)
	}
}

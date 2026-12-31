//
//  SignalPolyphony.swift
//  MUTE
//
import Signal
import Synchronization
import Testing
@testable import DSP

@Suite("MUCE.Signal Symbolic Polyphony")
struct SignalPolyphonyTests {
	@Test("Single symbolic Stream spawns independent Kernel closures receiving Signal updates")
	func independentInstancesFromSymbolicStream() throws {
		let sr = 48_000.0
		let frames = 256
		let freqSignal = Property<any Frequency>(440.0)

		// 1 symbolic DSP.Stream definition (immutable struct)
		let symbol = DSP.sin(freqs: freqSignal, ratio: 0.0)
		#expect(symbol.count == 1)

		var kernelA: DSP.Kernel<Float64>? = try symbol(sampleRate: sr, capacity: frames)
		let kernelB = try symbol(sampleRate: sr, capacity: frames)
		let wsA = kernelA!.makeWorkspace()
		let wsB = kernelB.makeWorkspace()
		#expect(freqSignal.subscriberCount == 2)

		var bufA0 = [Float64](repeating: 0, count: frames)
		var bufA1 = [Float64](repeating: 0, count: frames)
		var bufB0 = [Float64](repeating: 0, count: frames)

		// Render block 0 and block 1 on kernel A, then block 0 on kernel B.
		// Because phases are independent per Kernel closure, bufB0 must match bufA0 (not bufA1).
		bufA0.withUnsafeMutableBufferPointer { p in
			let out = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: frames, stride: frames)
			kernelA?(RenderContext(sampleTime: 0, frameCount: frames, workspace: wsA.baseAddress), into: out)
		}
		bufA1.withUnsafeMutableBufferPointer { p in
			let out = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: frames, stride: frames)
			kernelA?(RenderContext(sampleTime: Int64(frames), frameCount: frames, workspace: wsA.baseAddress), into: out)
		}
		bufB0.withUnsafeMutableBufferPointer { p in
			let out = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: frames, stride: frames)
			kernelB(RenderContext(sampleTime: 0, frameCount: frames, workspace: wsB.baseAddress), into: out)
		}

		let diffAB0 = zip(bufA0, bufB0).map { abs($0 - $1) }.max() ?? 1.0
		let diffA01 = zip(bufA0, bufA1).map { abs($0 - $1) }.max() ?? 0.0
		#expect(diffAB0 < 1e-12)
		#expect(diffA01 > 0.1)

		// Release kernel A: subscriberCount drops immediately to 1, and surviving kernel B receives 1500 Hz!
		kernelA = nil
		#expect(freqSignal.subscriberCount == 1)
		freqSignal.send(1500.0)

		var bufB1 = [Float64](repeating: 0, count: frames)
		bufB1.withUnsafeMutableBufferPointer { p in
			let out = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: frames, stride: frames)
			kernelB(RenderContext(sampleTime: Int64(frames), frameCount: frames, workspace: wsB.baseAddress), into: out)
		}
		let energyB1 = bufB1.reduce(0.0) { $0 + $1 * $1 }
		#expect(energyB1 > 50.0)

		var crossingsB0 = 0
		var crossingsB1 = 0
		for i in 1..<frames {
			if (bufB0[i - 1] <= 0 && bufB0[i] > 0) || (bufB0[i - 1] >= 0 && bufB0[i] < 0) {
				crossingsB0 += 1
			}
			if (bufB1[i - 1] <= 0 && bufB1[i] > 0) || (bufB1[i - 1] >= 0 && bufB1[i] < 0) {
				crossingsB1 += 1
			}
		}
		#expect(crossingsB1 > crossingsB0 * 2)
	}

	@Test("Polyphonic mix routes indexed Signal events independently per voice")
	func polyphonicIndexedVoiceRouting() throws {
		let sr = 48_000.0
		let frames = 256
		let voiceGains = Relay<(Int, Float64)>()

		let polyStream = mix(poly: 4, each: voiceGains) { gainSig in
			const(gainSig)
		}

		let kernel = try polyStream(sampleRate: sr, capacity: frames)
		let ws = kernel.makeWorkspace()

		voiceGains.send((0, 0.25))
		voiceGains.send((1, 0.50))
		voiceGains.send((2, 0.00))
		voiceGains.send((3, 0.75))

		var out = [Float64](repeating: 0, count: frames)
		out.withUnsafeMutableBufferPointer { p in
			let dst = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: frames, stride: frames)
			kernel(RenderContext(sampleTime: 0, frameCount: frames, workspace: ws.baseAddress), into: dst)
		}
		// Expected sum = 0.25 + 0.50 + 0.00 + 0.75 = 1.50
		#expect(abs(out[frames - 1] - 1.50) < 1e-9)
	}
}

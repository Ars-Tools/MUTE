//
//  SignalPolyphony.swift
//  MUTE
//
import Testing
import Synchronization
import Signal
import typealias CoreMedia.CMTime
@testable import DSP

@Suite("MUCE.Signal Symbolic Polyphony")
struct SignalPolyphonyTests {
	@Test("Single symbolic Stream spawns independent render instances receiving Signal updates")
	func independentInstancesFromSymbolicStream() throws {
		let interval = CMTime(value: 1, timescale: 48_000)
		let frames = 256
		let freqSignal = Property<any Frequency>(440.0)

		// 1 symbolic DSP.Stream definition
		let symbol = DSP.sin(freqs: freqSignal, ratio: 0.0)
		#expect(symbol.count == 1)

		var instA: Instance = [:]
		var instB: Instance = [:]
		var renderA: Optional<@Sendable (CMTime, Int, UnsafeMutablePointer<Float64>, Int) -> Void> =
			try symbol(interval: interval, capacity: frames, instance: &instA)
		let renderB = try symbol(interval: interval, capacity: frames, instance: &instB)

		var bufA0 = [Float64](repeating: 0, count: frames)
		var bufA1 = [Float64](repeating: 0, count: frames)
		var bufB0 = [Float64](repeating: 0, count: frames)

		// Render block 0 and block 1 on instance A, then block 0 on instance B.
		// Because phases are independent per render closure, bufB0 must match bufA0 (not bufA1).
		let t0 = CMTime(value: 0, timescale: 48_000)
		let t1 = CMTime(value: Int64(frames), timescale: 48_000)
		renderA?(t0, frames, &bufA0, frames)
		renderA?(t1, frames, &bufA1, frames)
		renderB(t0, frames, &bufB0, frames)

		let diffAB0 = zip(bufA0, bufB0).map { abs($0 - $1) }.max() ?? 1.0
		let diffA01 = zip(bufA0, bufA1).map { abs($0 - $1) }.max() ?? 0.0
		#expect(diffAB0 < 1e-12)
		#expect(diffA01 > 0.1)

		// Release instance A and push a new frequency (1500 Hz) through MUCE.Signal.
		// Surviving instance B must still receive the update and change oscillation rate cleanly.
		renderA = nil
		freqSignal.send(1500.0)

		var bufB1 = [Float64](repeating: 0, count: frames)
		renderB(t1, frames, &bufB1, frames)
		let energyB1 = bufB1.reduce(0.0) { $0 + $1 * $1 }
		#expect(energyB1 > 50.0)

		// Count zero crossings: 1500 Hz over 256 samples @ 48 kHz = 8 full cycles (~16 zero crossings),
		// whereas 440 Hz over 256 samples = 2.35 cycles (~4-5 zero crossings).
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
		let interval = CMTime(value: 1, timescale: 48_000)
		let frames = 256
		let voiceGains = Relay<(Int, Float64)>()

		let polyStream = mix(poly: 4, each: voiceGains) { gainSig in
			const(gainSig)
		}

		var inst: Instance = [:]
		let render = try polyStream(interval: interval, capacity: frames, instance: &inst)

		voiceGains.send((0, 0.25))
		voiceGains.send((1, 0.50))
		voiceGains.send((2, 0.00))
		voiceGains.send((3, 0.75))

		var out = [Float64](repeating: 0, count: frames)
		render(CMTime(value: 0, timescale: 48_000), frames, &out, frames)
		// Expected sum = 0.25 + 0.50 + 0.00 + 0.75 = 1.50
		#expect(abs(out[frames - 1] - 1.50) < 1e-9)
	}
}

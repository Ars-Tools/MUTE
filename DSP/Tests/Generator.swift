//
//  Generator.swift
//  MUTE
//
//  Created by Kota on 7/14/R7.
//
import CoreMedia
import Foundation
import Testing
@testable import DSP

@Suite
struct GeneratorTestCases {
	@discardableResult
	func render<S: DSP.Stream>(
		stream: S,
		interval: CMTime,
		capacity: any DSP.Duration,
		progress: Optional<any DSP.Duration>
	) throws -> Buffer where S.Element == Float64 {
		let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("mute_gen_\(UUID().uuidString).raw")
		return try Buffer(stream: stream, interval: interval, capacity: capacity, progress: progress, backing: tmpURL.path, release: true)
	}

	let interval: CMTime = .init(value: 1, timescale: 16000)

	@Test
	func tri2() throws {
		let x = DSP.tri(freqs: 1, 3, ratio: 0.5)
		let y = DSP.sin(freqs: 2, 4, ratio: 0.3)
		let w = Σ(x, y, axis: .term)
		let buf = try render(stream: w, interval: interval, capacity: 2.0, progress: 0.1)
		#expect(buf.stream == 2)
		#expect(buf.period == 32_000)
	}

	@Test
	func ramp() throws {
		let r = line(order:
			.init(position: 200, duration: 0.3),
			.init(position: 6400, duration: 5.3),
			.init(duration: 1.8),
			.init(position: 400, duration: 0.7)
		)
		let q = buffer(r)
		let m = buffer(fma(tri(freqs: 4, ratio: 0.9), 0.45, 0.5))
		let combined = stack(q, m)
		let buf = try Buffer(stream: combined, sampleRate: 1_000.0, capacity: 1.0, blockSize: 100)
		#expect(buf.stream == 2)
		#expect(abs(buf[0, 300] - 200.0) < 25.0)
	}
}

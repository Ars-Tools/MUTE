//
//  Comb.swift
//  MUTE
//
//  Created by Kota on 10/15/25.
//
import BSP
import DSP
import Foundation
import Testing

@Suite
struct CombTestCases {
	@Test
	func apf() throws {
		let x = pulse(freqs: 1e-6)
		let y = filter(x, apf: (64 as Samples, 0.9))
		let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("mute_comb_\(UUID().uuidString).raw")
		let m = try Buffer(stream: 1, period: 8192, backing: tmp.path, release: true)
		try m.import(stream: y, interval: .init(value: 1, timescale: 1024))
		#expect(m.period == 8192)
	}
}

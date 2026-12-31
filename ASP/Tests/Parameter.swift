//
//  Parameter.swift
//  MUTE
//
//  Created by Kota on 7/21/R7.
//
import Testing
import Synchronization
import Signal
import ASP
import DSP
import CoreAudioKit

@Suite
struct ParameterSignalTests {
	@Test("AUParameter conforms to MUCE.Signal and multicasts to multiple subscribers and DSP instances")
	func auParameterMulticastAndPolyphony() throws {
		let tree = AUParameterTree {
			AUParameter(identifier: "cutoff", name: "Cutoff", address: 0, range: 20...20_000)
		}
		let param = try #require(tree.parameter(withAddress: 0))
		param.value = 440

		let log1 = Mutex<[AUValue]>([])
		let log2 = Mutex<[AUValue]>([])

		let c1 = param.sink { v in log1.withLock { $0.append(v) } }
		let c2 = param.sink { v in log2.withLock { $0.append(v) } }

		param.value = 880
		c1.cancel()
		param.value = 1760
		c2.cancel()

		#expect(log1.withLock(\.self) == [440, 880])
		#expect(log2.withLock(\.self) == [440, 880, 1760])

		// Symbolic stream driven directly by AUParameter Signal
		let stream = DSP.const(param.map(Float64.init))
		let r1 = try stream(sampleRate: 48_000, capacity: 64)
		let r2 = try stream(sampleRate: 48_000, capacity: 64)
		let ws1 = r1.makeWorkspace()
		let ws2 = r2.makeWorkspace()

		param.value = 1234
		var b1 = [Float64](repeating: 0, count: 64)
		var b2 = [Float64](repeating: 0, count: 64)
		b1.withUnsafeMutableBufferPointer { p in
			let out = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 64, stride: 64)
			r1(RenderContext(sampleTime: 0, frameCount: 64, workspace: ws1.baseAddress), into: out)
		}
		b2.withUnsafeMutableBufferPointer { p in
			let out = PlanarMutableBuffer<Float64>.strided(base: p.baseAddress!, channelCount: 1, frameCount: 64, stride: 64)
			r2(RenderContext(sampleTime: 0, frameCount: 64, workspace: ws2.baseAddress), into: out)
		}
		#expect(abs(b1[63] - 1234.0) < 1e-5)
		#expect(abs(b2[63] - 1234.0) < 1e-5)
		_ = tree
	}

	@Test("AUParameterStore & AUParameterSlot synchronize with AUParameterTree")
	@MainActor
	func parameterStoreRoundTrip() throws {
		let tree = AUParameterTree {
			AUParameter(identifier: "gain", name: "Gain", address: 10, range: -24...24)
		}
		let param = try #require(tree.parameter(withAddress: 10))
		param.value = 3.5

		let store = AUParameterStore(parameterTree: tree)
		let slot = store.slot(forAddress: 10, defaultValue: 0.0)
		#expect(abs(slot.currentValue - 3.5) < 1e-4)

		slot.setValue(-6.0)
		#expect(abs(param.value - (-6.0)) < 1e-4)

		param.value = 9.25
		store.syncAllFromTree()
		#expect(abs(slot.currentValue - 9.25) < 1e-4)
	}
}

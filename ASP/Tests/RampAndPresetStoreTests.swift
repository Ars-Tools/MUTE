//
//  RampAndPresetStoreTests.swift
//  MUTE.ASPTests
//

import ASP
import AudioToolbox
import Foundation
import Testing

private struct MockSynthPreset: AUIdentifiablePreset {
	var id: String
	var name: String
	var cutoffHz: Double
}

@Suite("MUTE.ASP Parameter Ramp & Generic User Preset Store Tests")
struct RampAndPresetStoreTests {
	@Test("AUParameterRampTable interpolates linearly in steps and converges to exact target")
	func parameterRampTableInterpolation() {
		var table = AUParameterRampTable(stepQuantum: 8)
		var values: [UInt64: Double] = [10: 0.0]

		table.start(
			address: 10,
			fallbackCurrentValue: { values[$0] ?? 0.0 },
			targetValue: 1.0,
			durationFrames: 32,
			preElapsedFrames: 0
		) { addr, val in
			values[addr] = Double(val)
		}
		#expect(table.count == 1)
		#expect(table.nextStep(maxFrames: 64) == 8)

		for expected in [0.25, 0.50, 0.75, 1.0] {
			table.advance(by: 8) { addr, val in
				values[addr] = Double(val)
			}
			#expect(abs((values[10] ?? -1) - expected) < 1e-6)
		}
		#expect(table.count == 0)
	}

	@Test("AUUserPresetStore saves, recalls, deletes, and migrates negative-numbered presets")
	func genericUserPresetStoreLifecycle() throws {
		let fm = FileManager.default
		let legacyDir = fm.temporaryDirectory.appendingPathComponent("MUTELegacy-\(UUID().uuidString)", isDirectory: true)
		let targetDir = fm.temporaryDirectory.appendingPathComponent("MUTETarget-\(UUID().uuidString)", isDirectory: true)
		defer {
			try? fm.removeItem(at: legacyDir)
			try? fm.removeItem(at: targetDir)
		}

		let legacyStore = AUUserPresetStore<MockSynthPreset>(
			directoryURL: legacyDir,
			relativeSubpath: "Ars/Mock/UserPresets"
		)
		let saved1 = try legacyStore.save(preset: MockSynthPreset(id: "init", name: "Warm Lead", cutoffHz: 1_200))
		#expect(saved1.number == -1 && saved1.preset.id == "user.1")

		let migratedStore = AUUserPresetStore<MockSynthPreset>(
			directoryURL: targetDir,
			legacyDirectoryURL: legacyDir,
			relativeSubpath: "Ars/Mock/UserPresets"
		)
		let loaded = migratedStore.loadAll()
		#expect(loaded.count == 1 && loaded[0].preset.name == "Warm Lead")
		#expect(migratedStore.nextAvailableNumber() == -2)

		try migratedStore.delete(number: -1)
		#expect(migratedStore.loadAll().isEmpty)
	}
}

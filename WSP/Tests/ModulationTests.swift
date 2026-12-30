//
//  ModulationTests.swift
//  MUTE.WSPTests
//

import Foundation
import Testing
import WSP

@Suite("MUTE.WSP MIDIModulationSource Scope & Featured Sources Tests")
struct MIDIModulationTests {
	@Test("MessageScope classifies channel vs. note modulation sources")
	func messageScopeClassification() throws {
		#expect(MIDIModulationSource.MessageScope.allCases == [.channel, .note])
		#expect(MIDIModulationSource.MessageScope.channel.rawValue == "channel")
		#expect(MIDIModulationSource.MessageScope.note.rawValue == "note")

		let encoded = try JSONEncoder().encode(MIDIModulationSource.MessageScope.note)
		let decoded = try JSONDecoder().decode(MIDIModulationSource.MessageScope.self, from: encoded)
		#expect(decoded == .note)

		let channelCases: [MIDIModulationSource] = [
			.pitchBend,
			.channelPressure,
			.cc(0),
			.cc(1),
			.cc(64),
			.cc(127),
		]
		for src in channelCases {
			#expect(src.messageScope == .channel)
			#expect(src.isChannelMessage)
			#expect(!src.isNoteMessage)
		}

		let noteCases: [MIDIModulationSource] = [
			.noteVelocity,
			.noteKeyTrack,
		]
		for src in noteCases {
			#expect(src.messageScope == .note)
			#expect(src.isNoteMessage)
			#expect(!src.isChannelMessage)
		}
	}

	@Test("channelFeaturedSources and noteFeaturedSources partition featuredSources cleanly")
	func scopedFeaturedSources() {
		let expectedChannel: [MIDIModulationSource] = [
			.pitchBend,
			.cc(11),
			.cc(1),
			.cc(4),
			.cc(2),
			.channelPressure,
			.cc(74),
			.cc(71),
			.cc(67),
			.cc(64),
			.cc(69),
		]
		let expectedNote: [MIDIModulationSource] = [
			.noteVelocity,
			.noteKeyTrack,
		]

		#expect(MIDIModulationSource.channelFeaturedSources == expectedChannel)
		#expect(MIDIModulationSource.noteFeaturedSources == expectedNote)
		#expect(
			MIDIModulationSource.channelFeaturedSources + MIDIModulationSource.noteFeaturedSources
				== MIDIModulationSource.featuredSources
		)
		#expect(MIDIModulationSource.channelFeaturedSources.allSatisfy { $0.isChannelMessage })
		#expect(MIDIModulationSource.noteFeaturedSources.allSatisfy { $0.isNoteMessage })
	}
}

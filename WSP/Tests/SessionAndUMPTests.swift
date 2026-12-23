//
//  SessionAndUMPTests.swift
//  MUTE.WSPTests
//

import CoreMIDI
import Dispatch
import Foundation
import Synchronization
import Testing
import WSP

@Suite("MUTE.WSP UMP Walker, Virtual Devices & Session Tests")
struct MIDISessionAndUMPTests {
	@Test("In-place UMP walker traverses packed MIDI 1.0 and MIDI 2.0 channel-voice packets without allocation")
	func inPlaceUMPWalker() {
		let capacity = 256
		let raw = UnsafeMutableRawPointer.allocate(
			byteCount: capacity,
			alignment: MemoryLayout<MIDIEventList>.alignment
		)
		defer { raw.deallocate() }
		raw.initializeMemory(as: UInt8.self, repeating: 0, count: capacity)
		let list = raw.assumingMemoryBound(to: MIDIEventList.self)
		var pkt = MIDIEventListInit(list, ._2_0)
		let w1: [UInt32] = [0x2090_3C64] // MIDI 1.0 Ch1 Note On C4 vel 100
		pkt = MIDIEventListAdd(list, capacity, pkt, 100, 1, w1)
		let w2: [UInt32] = [0x4090_4000, 0xC000_0000] // MIDI 2.0 Ch1 Note On E4
		_ = MIDIEventListAdd(list, capacity, pkt, 200, 2, w2)

		var captured: [(MIDITimeStamp, UInt32, UInt32)] = []
		UMP.forEachChannelVoiceMessage(in: UnsafePointer(list)) { ts, word0, word1 in
			captured.append((ts, word0, word1))
		}
		#expect(captured.count == 2)
		#expect(captured[0] == (100, 0x2090_3C64, 0))
		#expect(captured[1] == (200, 0x4090_4000, 0xC000_0000))
	}

	@Test("Virtual Destination + Transmitter and Virtual Source + MIDISession exchange UMPs off-main-thread for Max/MSP interop")
	@MainActor
	func virtualEndpointsAndSessionLoopbackSafety() throws {
		let received = Mutex<[(UInt32, UInt32)]>([])
		let arrived = DispatchSemaphore(value: 0)

		// Instantiate MIDISession directly on @MainActor to prove SE-0423 never traps on MIDIInPortThread.
		let config = MIDISessionConfiguration(
			name: "MUTETestSynth-\(UUID().uuidString.prefix(6))",
			midiProtocol: ._1_0,
			autoConnectSources: true,
			exposeVirtualDestination: true,
			exposeVirtualSource: true
		)
		let session = try MIDISession(configuration: config) { _, word0, word1 in
			received.withLock { $0.append((word0, word1)) }
			arrived.signal()
		}

		// Verify self-exclusion: MIDISession must NOT connect its own virtualSource ("Out") back into its input port.
		if let ownSourceID = session.virtualSource?.id {
			#expect(!session.status.value.connectedSources.contains(where: { $0.id == ownSourceID }))
			// Sending on our own virtualSource must NOT feed back into our own session!
			session.sendVirtualChannelVoice1(word0: 0x2090_307F)
			#expect(arrived.wait(timeout: .now() + .milliseconds(80)) == .timedOut)
		}

		// External sender (simulating Max/MSP `midiout` sending into `"<name> In"` virtual destination):
		if let virtualIn = session.virtualDestination {
			let tx = try Transmitter(name: "MaxMSPSimTx", client: session.client)
			let msg = WSP.Buffer(msg: [MSG_1_0(note: 60, velocity: 100, channel: 0)], as: ._1_0, at: 0)
			try tx.send(msg: msg, to: virtualIn.id)
			#expect(arrived.wait(timeout: .now() + .seconds(2)) == .success)
			let items = received.withLock(\.self)
			#expect(items.contains { $0.0 == 0x2090_3C64 })
		}
	}
}

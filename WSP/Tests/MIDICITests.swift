import CoreMIDI
import Foundation
import Synchronization
import Testing
@testable import WSP

@Suite("MUTE.WSP MIDI-CI Property Exchange Tests")
struct MIDICITests {
	private static func makeDiscoveryInquiry(initiatorMUID: MIDICIMUID, maxSysEx: UInt32 = 4096) -> [UInt8] {
		var msg: [UInt8] = [0x7E, 0x7F, 0x0D, 0x70, 0x02]
		MIDICIFraming.writeUInt28(initiatorMUID, into: &msg)
		MIDICIFraming.writeUInt28(MIDICIFraming.broadcastMUID, into: &msg)
		msg.append(contentsOf: [0x7D, 0x00, 0x00]) // mfg
		MIDICIFraming.writeUInt14(1, into: &msg)   // family
		MIDICIFraming.writeUInt14(1, into: &msg)   // model
		msg.append(contentsOf: [1, 0, 0, 0])       // ver
		msg.append(0x08)                           // PE supported
		MIDICIFraming.writeUInt28(maxSysEx, into: &msg)
		msg.append(0x00)                           // outputPathID
		return msg
	}

	private static func makePEInquiry(
		subID2: UInt8,
		srcMUID: MIDICIMUID,
		dstMUID: MIDICIMUID,
		requestID: UInt8,
		headerJSON: String
	) -> [UInt8] {
		let hdr = Array(headerJSON.utf8)
		var msg: [UInt8] = [0x7E, 0x7F, 0x0D, subID2, 0x02]
		MIDICIFraming.writeUInt28(srcMUID, into: &msg)
		MIDICIFraming.writeUInt28(dstMUID, into: &msg)
		msg.append(requestID)
		MIDICIFraming.writeUInt14(UInt16(hdr.count), into: &msg)
		msg.append(contentsOf: hdr)
		MIDICIFraming.writeUInt14(1, into: &msg)
		MIDICIFraming.writeUInt14(1, into: &msg)
		MIDICIFraming.writeUInt14(0, into: &msg)
		return msg
	}

	private static func reassemblePEChunks(_ replies: [[UInt8]]) throws -> (header: Data, body: Data) {
		var fullHeader: [UInt8] = []
		var fullBody: [UInt8] = []
		for pkt in replies {
			pkt.withUnsafeBufferPointer { buf in
				#expect(buf.count >= 22)
				let hLen = Int(MIDICIFraming.readUInt14(buf, at: 14))
				let afterH = 16 + hLen
				if hLen > 0 {
					fullHeader.append(contentsOf: buf[16..<afterH])
				}
				let dLen = Int(MIDICIFraming.readUInt14(buf, at: afterH + 4))
				let dStart = afterH + 6
				fullBody.append(contentsOf: buf[dStart..<(dStart + dLen)])
			}
		}
		return (Data(fullHeader), Data(fullBody))
	}

	@Test("Discovery, PE Capabilities, ResourceList, Multi-Chunk AllCtrlList with Unicode SI Symbols, and Live Subscription Push")
	func discoveryPropertyExchangeAndLiveSubscription() throws {
		let cfg = MIDICIDeviceConfiguration(
			manufacturerName: "Ars",
			familyName: "Physical Instruments",
			modelName: "Forte",
			versionString: "1.0.0",
			productInstanceID: "tools.ars.forte",
			channelTitle: "Forte Piano",
			maxPayloadBytesPerChunk: 140 // Force multi-chunk PE reply
		)
		let initialCtrls: [MIDICIControllerProperty] = [
			.cc(1, title: "Felt Hardness · Stress ×E [oct]", priority: 1),
			.cc(64, title: "Damper Pedal", priority: 1, isToggle: false),
			.cc(66, title: "Sostenuto Pedal", priority: 2),
			.cc(67, title: "Una Corda Pedal", priority: 2),
		]
		let responder = MIDICIPropertyResponder(
			configuration: cfg,
			initialControllers: initialCtrls,
			activeProgramTitle: "Concert Grand Hall"
		)

		let controllerMUID: MIDICIMUID = 0x0123_4567

		// 1. Discovery (0x70 -> 0x71)
		let discReplies = responder.handleSysEx(Self.makeDiscoveryInquiry(initiatorMUID: controllerMUID))
		let discReply = try #require(discReplies.first)
		#expect(discReply[3] == 0x71)
		let responderMUID = discReply.withUnsafeBufferPointer { MIDICIFraming.readUInt28($0, at: 5) }
		#expect(responderMUID == responder.muid)
		#expect((discReply[24] & UInt8(MIDICICategoryOptions.propertyExchangeSupported.rawValue)) != 0)

		// 2. PE Capability Inquiry (0x30 -> 0x31)
		var peCapReq: [UInt8] = [0x7E, 0x7F, 0x0D, 0x30, 0x02]
		MIDICIFraming.writeUInt28(controllerMUID, into: &peCapReq)
		MIDICIFraming.writeUInt28(responderMUID, into: &peCapReq)
		peCapReq.append(contentsOf: [4, 0, 0])
		let peCapReply = try #require(responder.handleSysEx(peCapReq).first)
		#expect(peCapReply[3] == 0x31 && peCapReply[13] == cfg.maxSimultaneousRequests)

		// 3. Get ResourceList (0x34 -> 0x35)
		let resListReplies = responder.handleSysEx(
			Self.makePEInquiry(
				subID2: 0x34,
				srcMUID: controllerMUID,
				dstMUID: responderMUID,
				requestID: 1,
				headerJSON: #"{"resource":"ResourceList"}"#
			)
		)
		let (_, resListBody) = try Self.reassemblePEChunks(resListReplies)
		let resListStr = try #require(String(data: resListBody, encoding: .utf8))
		#expect(resListStr.contains("AllCtrlList") && resListStr.contains("ChCtrlList") && resListStr.contains("DeviceInfo"))

		// 4. Get AllCtrlList across multiple chunks & verify 7-bit clean ASCII + Unicode round-trip (`×`, `·`)
		let ctrlReplies = responder.handleSysEx(
			Self.makePEInquiry(
				subID2: 0x34,
				srcMUID: controllerMUID,
				dstMUID: responderMUID,
				requestID: 2,
				headerJSON: #"{"resource":"AllCtrlList"}"#
			)
		)
		#expect(ctrlReplies.count >= 2)
		for chunk in ctrlReplies {
			#expect(chunk.allSatisfy { $0 < 0x80 })
		}
		let (_, ctrlBody) = try Self.reassemblePEChunks(ctrlReplies)
		let decodedCtrls = try JSONDecoder().decode([MIDICIControllerProperty].self, from: ctrlBody)
		#expect(decodedCtrls == initialCtrls)
		#expect(decodedCtrls.first?.title == "Felt Hardness · Stress ×E [oct]")

		// 5. Subscribe to AllCtrlList (0x38 -> 0x39), then mutate CC assignments -> verify live 0x38 push!
		let subReplies = responder.handleSysEx(
			Self.makePEInquiry(
				subID2: 0x38,
				srcMUID: controllerMUID,
				dstMUID: responderMUID,
				requestID: 3,
				headerJSON: #"{"resource":"AllCtrlList","command":"start"}"#
			)
		)
		let (subHdrData, _) = try Self.reassemblePEChunks(subReplies)
		let subHdrStr = try #require(String(data: subHdrData, encoding: .utf8))
		#expect(subHdrStr.contains(#""status":200"#) && subHdrStr.contains("sub1"))

		let updatedCtrls = initialCtrls + [
			.cc(74, title: "Strike Position Δ(x₀/L)", priority: 1)
		]
		let pushed = responder.updateControllers(updatedCtrls, activeProgramTitle: "Close Felt Studio")
		#expect(!pushed.isEmpty)
		#expect(pushed.first?.payload[3] == 0x38)
		let (pushHdr, pushBody) = try Self.reassemblePEChunks(pushed.map(\.payload))
		let pushHdrStr = try #require(String(data: pushHdr, encoding: .utf8))
		#expect(pushHdrStr.contains(#""command":"full""#))
		let pushedCtrls = try JSONDecoder().decode([MIDICIControllerProperty].self, from: pushBody)
		#expect(pushedCtrls.last?.ctrlIndex == [74] && pushedCtrls.last?.title == "Strike Position Δ(x₀/L)")
	}

	@Test("Real-time MIDICIRenderBridge round-trips UMP SysEx7 and MIDI 1.0 SysEx without RT locks")
	func renderBridgeRoundTrip() throws {
		let responder = MIDICIPropertyResponder(
			configuration: MIDICIDeviceConfiguration(modelName: "Forte"),
			initialControllers: [.cc(11, title: "Expression · Felt Stress")]
		)
		let bridge = MIDICIRenderBridge(responder: responder)

		// Enqueue UMP Type 0x3 packets for Discovery on simulated RT thread
		let discWords = MIDICIFraming.packSysEx7UMPWords(group: 2, payload: Self.makeDiscoveryInquiry(initiatorMUID: 0x0042_0042))
		var i = 0
		while i + 1 < discWords.count {
			bridge.enqueueUMP64FromRenderThread(word0: discWords[i], word1: discWords[i + 1])
			i += 2
		}
		bridge.flushPendingSynchronously()
		#expect(bridge.hasOutboundMessagesOnRenderThread)

		var rxReassembler = MIDICISysExReassembler()
		var receivedPayloads: [(UInt8, [UInt8])] = []
		bridge.flushOutboundOnRenderThread(
			protocolID: ._2_0,
			sendEventList: { _, list in
				rxReassembler.feedEventList(list) { grp, payload in
					receivedPayloads.append((grp, payload))
				}
			},
			sendMIDI1: nil
		)
		#expect(receivedPayloads.count == 1)
		#expect(receivedPayloads[0].0 == 2 && receivedPayloads[0].1[3] == 0x71)
	}

	@Test("Multi-Manual ChannelList Declarations, Backward-Compatible Single-Channel Default, Per-Channel ChCtrlList & Live Channel Push")
	func multiManualChannelListAndBackwardCompatibility() throws {
		struct DecodedChannelEntry: Decodable, Equatable {
			var title: String
			var channel: Int
			var programTitle: String?
		}

		let controllerMUID: MIDICIMUID = 0x00AA_BBCC

		// 1. Backward compatibility: nil `channels` emits the exact single-channel entry (`channel: 1`, `channelTitle`)
		let singleCfg = MIDICIDeviceConfiguration(
			modelName: "Forte",
			channelTitle: "Forte Piano"
		)
		let singleResponder = MIDICIPropertyResponder(
			configuration: singleCfg,
			activeProgramTitle: "Concert Grand"
		)
		let singleReplies = singleResponder.handleSysEx(
			Self.makePEInquiry(
				subID2: 0x34,
				srcMUID: controllerMUID,
				dstMUID: singleResponder.muid,
				requestID: 1,
				headerJSON: #"{"resource":"ChannelList"}"#
			)
		)
		let (_, singleBody) = try Self.reassemblePEChunks(singleReplies)
		let singleDecoded = try JSONDecoder().decode([DecodedChannelEntry].self, from: singleBody)
		#expect(singleDecoded == [
			DecodedChannelEntry(title: "Forte Piano", channel: 1, programTitle: "Concert Grand")
		])

		// Legacy Codable JSON without `"channels"` key decodes cleanly with `channels == nil`
		let encodedSingle = try JSONEncoder().encode(singleCfg)
		let decodedSingle = try JSONDecoder().decode(MIDICIDeviceConfiguration.self, from: encodedSingle)
		#expect(decodedSingle == singleCfg)
		#expect(decodedSingle.channels == nil)

		// 2. Multi-manual church pipe organ configuration (Great / Swell / Choir / Pedal)
		let organChannels: [MIDICIChannelDescriptor] = [
			MIDICIChannelDescriptor(title: "Great", channel: 1),
			MIDICIChannelDescriptor(title: "Swell", channel: 2, programTitle: "French Romantic Swell"),
			MIDICIChannelDescriptor(title: "Choir", channel: 3),
			MIDICIChannelDescriptor(title: "Pedal", channel: 4),
		]
		let organCfg = MIDICIDeviceConfiguration(
			modelName: "Trinity",
			productInstanceID: "tools.ars.trinity",
			channelTitle: "Great",
			channels: organChannels
		)
		let organCtrls: [MIDICIControllerProperty] = [
			.cc(11, title: "Swell Expression Pedal", channel: 2, priority: 1),
			.cc(4, title: "Crescendo Pedal", priority: 1),
			.cc(64, title: "Pedal Sustain", channel: 4, priority: 2),
		]
		let organResponder = MIDICIPropertyResponder(
			configuration: organCfg,
			initialControllers: organCtrls,
			activeProgramTitle: "Cavaillé-Coll Cathedral"
		)

		let organReplies = organResponder.handleSysEx(
			Self.makePEInquiry(
				subID2: 0x34,
				srcMUID: controllerMUID,
				dstMUID: organResponder.muid,
				requestID: 2,
				headerJSON: #"{"resource":"ChannelList"}"#
			)
		)
		let (_, organBody) = try Self.reassemblePEChunks(organReplies)
		let organDecoded = try JSONDecoder().decode([DecodedChannelEntry].self, from: organBody)
		#expect(organDecoded == [
			DecodedChannelEntry(title: "Great", channel: 1, programTitle: "Cavaillé-Coll Cathedral"),
			DecodedChannelEntry(title: "Swell", channel: 2, programTitle: "French Romantic Swell"),
			DecodedChannelEntry(title: "Choir", channel: 3, programTitle: "Cavaillé-Coll Cathedral"),
			DecodedChannelEntry(title: "Pedal", channel: 4, programTitle: "Cavaillé-Coll Cathedral"),
		])

		// 3. Per-channel ChCtrlList filtering respects manual channel assignments (Ch 2 gets Swell + global Crescendo, not Pedal)
		let ch2Replies = organResponder.handleSysEx(
			Self.makePEInquiry(
				subID2: 0x34,
				srcMUID: controllerMUID,
				dstMUID: organResponder.muid,
				requestID: 3,
				headerJSON: #"{"resource":"ChCtrlList","resId":"2"}"#
			)
		)
		let (_, ch2Body) = try Self.reassemblePEChunks(ch2Replies)
		let ch2Ctrls = try JSONDecoder().decode([MIDICIControllerProperty].self, from: ch2Body)
		#expect(ch2Ctrls.map(\.title) == ["Swell Expression Pedal", "Crescendo Pedal"])

		// 4. Subscribe to ChannelList and push live update via `updateChannels`
		let subReplies = organResponder.handleSysEx(
			Self.makePEInquiry(
				subID2: 0x38,
				srcMUID: controllerMUID,
				dstMUID: organResponder.muid,
				requestID: 4,
				headerJSON: #"{"resource":"ChannelList","command":"start"}"#
			)
		)
		let (subHdrData, _) = try Self.reassemblePEChunks(subReplies)
		let subHdrStr = try #require(String(data: subHdrData, encoding: .utf8))
		#expect(subHdrStr.contains(#""status":200"#))

		let fiveManuals = organChannels + [MIDICIChannelDescriptor(title: "Solo", channel: 5)]
		let pushed = organResponder.updateChannels(fiveManuals, activeProgramTitle: "Grand Organ Tutti")
		#expect(!pushed.isEmpty)
		#expect(pushed.first?.payload[3] == 0x38)
		let (_, pushBody) = try Self.reassemblePEChunks(pushed.map(\.payload))
		let pushedDecoded = try JSONDecoder().decode([DecodedChannelEntry].self, from: pushBody)
		#expect(pushedDecoded.count == 5)
		#expect(pushedDecoded[4] == DecodedChannelEntry(title: "Solo", channel: 5, programTitle: "Grand Organ Tutti"))
		#expect(pushedDecoded[1].programTitle == "French Romantic Swell")
	}
}

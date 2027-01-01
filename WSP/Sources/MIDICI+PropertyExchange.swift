//
//  MIDICI+PropertyExchange.swift
//  MUTE.WSP — MIDI-CI v1.2 Discovery & Property Exchange Responder (`M2-104-UM`, `M2-103-UM`, `M2-105-UM`, `M2-117-UM`)
//

@preconcurrency import CoreMIDI
import Foundation
import Synchronization

/// Single MIDI channel declaration published in MIDI-CI Property Exchange `ChannelList` (`M2-105-UM`).
public struct MIDICIChannelDescriptor: Sendable, Equatable, Codable {
	/// Display title for this MIDI channel (e.g. `"Great"`, `"Swell"`, `"Choir"`, `"Pedal"`).
	public var title: String
	/// 1-based MIDI channel number (`1...16`).
	public var channel: UInt8
	/// Optional per-channel program title overriding `activeProgramTitle` when set.
	public var programTitle: String?

	public init(
		title: String,
		channel: UInt8,
		programTitle: String? = nil
	) {
		self.title = title
		self.channel = min(max(channel, 1), 16)
		self.programTitle = programTitle
	}
}

/// Device identity and Property Exchange limits published over MIDI-CI Discovery & `DeviceInfo`.
public struct MIDICIDeviceConfiguration: Sendable, Equatable, Codable {
	/// 3-byte MIDI Manufacturer SysEx ID (`0x7D, 0x00, 0x00` non-commercial/educational default, or assigned 1-byte `[id, 0, 0]` / 3-byte `[0x00, msb, lsb]`).
	public var manufacturerSysExID: [UInt8]
	public var familyID: UInt16
	public var modelID: UInt16
	public var versionID: [UInt8]
	public var manufacturerName: String
	public var familyName: String
	public var modelName: String
	public var versionString: String
	public var productInstanceID: String
	public var channelTitle: String
	/// Optional multi-channel declarations for `ChannelList` (e.g. multi-manual organ Great/Swell/Choir/Pedal).
	/// When `nil` or empty, `ChannelList` falls back to a single channel `1` named `channelTitle`.
	public var channels: [MIDICIChannelDescriptor]?
	public var maxSysExSize: UInt32
	public var maxSimultaneousRequests: UInt8
	public var maxPayloadBytesPerChunk: Int

	public init(
		manufacturerSysExID: [UInt8] = [0x7D, 0x00, 0x00],
		familyID: UInt16 = 0x0001,
		modelID: UInt16 = 0x0001,
		versionID: [UInt8] = [1, 0, 0, 0],
		manufacturerName: String = "Ars",
		familyName: String = "Physical Instruments",
		modelName: String = "Instrument",
		versionString: String = "1.0.0",
		productInstanceID: String = "tools.ars.instrument",
		channelTitle: String = "Main",
		channels: [MIDICIChannelDescriptor]? = nil,
		maxSysExSize: UInt32 = 4_096,
		maxSimultaneousRequests: UInt8 = 8,
		maxPayloadBytesPerChunk: Int = 512
	) {
		var mfg = Array(manufacturerSysExID.prefix(3)).map { $0 & 0x7F }
		while mfg.count < 3 { mfg.append(0) }
		var ver = Array(versionID.prefix(4)).map { $0 & 0x7F }
		while ver.count < 4 { ver.append(0) }
		self.manufacturerSysExID = mfg
		self.familyID = familyID & 0x3FFF
		self.modelID = modelID & 0x3FFF
		self.versionID = ver
		self.manufacturerName = manufacturerName
		self.familyName = familyName
		self.modelName = modelName
		self.versionString = versionString
		self.productInstanceID = String(productInstanceID.prefix(42))
		self.channelTitle = channelTitle
		self.channels = channels
		self.maxSysExSize = max(256, min(UInt32(kMIDIUInteger28Max), maxSysExSize))
		self.maxSimultaneousRequests = max(1, min(127, maxSimultaneousRequests))
		self.maxPayloadBytesPerChunk = max(128, min(4_096, maxPayloadBytesPerChunk))
	}
}

/// Controller Property descriptor conforming to MIDI Association `M2-117-UM` (`AllCtrlList` & `ChCtrlList`).
public struct MIDICIControllerProperty: Sendable, Equatable, Codable {
	public var title: String
	public var description: String?
	/// Standard `M2-117-UM` control types: `"cc"`, `"pBend"`, `"chPress"`, `"pPress"`, `"nrpn"`, `"rpn"`.
	public var ctrlType: String
	/// Controller message index array (`[0..127]` for CC, `[msb, lsb]` for RPN/NRPN).
	public var ctrlIndex: [UInt8]?
	/// 1-based MIDI channel (`1..16`), or `nil` when applicable across channels / in `ChCtrlList`.
	public var channel: UInt8?
	/// Controller display priority (`1` highest .. `5` lowest).
	public var priority: UInt8?
	/// Default 32-bit unsigned controller value (`0 .. UInt32.max`).
	public var defaultValue: UInt32
	public var transmit: String?
	public var recognize: String?
	public var numSigBits: Int?
	/// `"continuous"`, `"toggle"`, `"momentary"`, `"relative"`, `"valueSelect"`.
	public var typeHint: String?
	public var minMax: [UInt32]?

	private enum CodingKeys: String, CodingKey {
		case title
		case description
		case ctrlType
		case ctrlIndex
		case channel
		case priority
		case defaultValue = "default"
		case transmit
		case recognize
		case numSigBits
		case typeHint
		case minMax
	}

	public init(
		title: String,
		description: String? = nil,
		ctrlType: String = "cc",
		ctrlIndex: [UInt8]? = nil,
		channel: UInt8? = nil,
		priority: UInt8? = nil,
		defaultValue: UInt32 = 0,
		transmit: String? = "none",
		recognize: String? = "absolute",
		numSigBits: Int? = nil,
		typeHint: String? = "continuous",
		minMax: [UInt32]? = nil
	) {
		self.title = title
		self.description = description
		self.ctrlType = ctrlType
		self.ctrlIndex = ctrlIndex
		self.channel = channel
		self.priority = priority
		self.defaultValue = defaultValue
		self.transmit = transmit
		self.recognize = recognize
		self.numSigBits = numSigBits
		self.typeHint = typeHint
		self.minMax = minMax
	}

	/// Convenience constructor for a MIDI Control Change (`CC 0..127`) parameter assignment.
	public static func cc(
		_ index: UInt8,
		title: String,
		description: String? = nil,
		channel: UInt8? = nil,
		priority: UInt8? = nil,
		defaultNormalized: Double = 0.0,
		isToggle: Bool = false,
		transmits: Bool = false
	) -> Self {
		let clamped = max(0.0, min(1.0, defaultNormalized))
		let scaled32 = UInt32((clamped * Double(UInt32.max)).rounded())
		return Self(
			title: title,
			description: description,
			ctrlType: "cc",
			ctrlIndex: [index & 0x7F],
			channel: channel,
			priority: priority,
			defaultValue: scaled32,
			transmit: transmits ? "absolute" : "none",
			recognize: "absolute",
			typeHint: isToggle ? "toggle" : "continuous"
		)
	}

	/// Convenience constructor for Channel Pitch Bend.
	public static func pitchBend(
		title: String,
		description: String? = nil,
		channel: UInt8? = nil,
		priority: UInt8? = nil
	) -> Self {
		Self(
			title: title,
			description: description,
			ctrlType: "pBend",
			ctrlIndex: nil,
			channel: channel,
			priority: priority,
			defaultValue: 0x8000_0000,
			transmit: "none",
			recognize: "absolute",
			typeHint: "continuous"
		)
	}

	/// Convenience constructor for Channel Pressure (Aftertouch).
	public static func channelPressure(
		title: String,
		description: String? = nil,
		channel: UInt8? = nil,
		priority: UInt8? = nil
	) -> Self {
		Self(
			title: title,
			description: description,
			ctrlType: "chPress",
			ctrlIndex: nil,
			channel: channel,
			priority: priority,
			defaultValue: 0,
			transmit: "none",
			recognize: "absolute",
			typeHint: "continuous"
		)
	}
}

// MARK: - Internal PE JSON Wire Structs

private struct PERequestHeader: Decodable {
	var resource: String?
	var resId: String?
	var mutualEncoding: String?
	var mediaType: String?
	var offset: Int?
	var limit: Int?
	var command: String?
	var subscribeId: String?
}

private struct PEReplyHeader: Encodable {
	var status: Int
	var message: String?
	var mutualEncoding: String?
	var cacheTime: String?
	var subscribeId: String?
	var totalCount: Int?
}

private struct PESubscriptionPushHeader: Encodable {
	var command: String
	var subscribeId: String
	var mutualEncoding: String?
}

private struct PEResourceEntry: Encodable {
	var resource: String
	var canGet: Bool?
	var canSet: String?
	var canSubscribe: Bool?
	var canPaginate: Bool?
	var encodings: [String]?
}

private struct PEDeviceInfoBody: Encodable {
	var manufacturerId: [UInt8]
	var familyId: [UInt8]
	var modelId: [UInt8]
	var versionId: [UInt8]
	var manufacturer: String
	var family: String
	var model: String
	var version: String
	var serialNumber: String?
}

private struct PEChannelEntry: Encodable {
	var title: String
	var channel: Int
	var programTitle: String?
}

/// Thread-safe MIDI-CI v1.2 Discovery & Property Exchange Responder publishing `ResourceList`, `DeviceInfo`,
/// `ChannelList`, `AllCtrlList`, and `ChCtrlList` (`M2-104-UM` / `M2-103-UM` / `M2-105-UM` / `M2-117-UM`),
/// including live controller-list subscription push updates (`0x38`).
public final class MIDICIPropertyResponder: Sendable {
	private struct PendingInboundChunk {
		var header: [UInt8]
		var body: [UInt8]
	}

	private struct ActiveSubscription {
		var subscribeId: String
		var subscriberMUID: MIDICIMUID
		var ciVersion: UInt8
		var group: UInt8
		var resource: String
		var resId: String?
		var mutualEncoding: String?
	}

	private struct State {
		var muid: MIDICIMUID
		var config: MIDICIDeviceConfiguration
		var controllers: [MIDICIControllerProperty]
		var activeProgramTitle: String?
		var customResources: [String: Data] = [:]
		var initiatorMaxSysEx: [MIDICIMUID: Int] = [:]
		var pendingChunks: [UInt64: PendingInboundChunk] = [:]
		var subscriptions: [String: ActiveSubscription] = [:]
		var nextSubscribeIndex: UInt32 = 1
		var outboundRequestID: UInt8 = 0
		var notificationSink: (@Sendable (_ group: UInt8, _ payload: [UInt8]) -> Void)?
	}

	private let state: Mutex<State>

	public init(
		configuration: MIDICIDeviceConfiguration,
		muid: MIDICIMUID = MIDICIFraming.randomMUID(),
		initialControllers: [MIDICIControllerProperty] = [],
		activeProgramTitle: String? = nil
	) {
		let validMUID = (muid == 0 || muid >= MIDICIFraming.broadcastMUID) ? MIDICIFraming.randomMUID() : muid
		self.state = Mutex(
			State(
				muid: validMUID,
				config: configuration,
				controllers: initialControllers,
				activeProgramTitle: activeProgramTitle
			)
		)
	}

	public var muid: MIDICIMUID {
		state.withLock { $0.muid }
	}

	public var controllers: [MIDICIControllerProperty] {
		state.withLock { $0.controllers }
	}

	/// Registers a sink invoked whenever `updateControllers` pushes spontaneous subscription updates (`0x38`) to active subscribers.
	public func setNotificationSink(_ sink: (@Sendable (_ group: UInt8, _ payload: [UInt8]) -> Void)?) {
		state.withLock { $0.notificationSink = sink }
	}

	/// Registers or updates an additional read-only custom JSON resource published in `ResourceList`.
	public func setCustomJSONResource(name: String, jsonData: Data?) {
		state.withLock { st in
			if let jsonData {
				st.customResources[name] = jsonData
			} else {
				st.customResources.removeValue(forKey: name)
			}
		}
	}

	/// Updates the published multi-channel list (`ChannelList`), pushing live `0x38` subscription updates
	/// to any subscribed MIDI-CI controllers when changed.
	@discardableResult
	public func updateChannels(
		_ newChannels: [MIDICIChannelDescriptor]?,
		activeProgramTitle: String? = nil
	) -> [(group: UInt8, payload: [UInt8])] {
		let (outbound, sink) = state.withLock { st -> ([(group: UInt8, payload: [UInt8])], (@Sendable (UInt8, [UInt8]) -> Void)?) in
			let programChanged = activeProgramTitle != nil && st.activeProgramTitle != activeProgramTitle
			let channelsChanged = st.config.channels != newChannels
			if let activeProgramTitle {
				st.activeProgramTitle = activeProgramTitle
			}
			guard channelsChanged || programChanged else {
				return ([], nil)
			}
			st.config.channels = newChannels
			let notifications = Self.buildSubscriptionPushes(
				forResources: ["ChannelList"],
				state: &st
			)
			return (notifications, st.notificationSink)
		}
		if let sink {
			for item in outbound {
				sink(item.group, item.payload)
			}
		}
		return outbound
	}

	private static func buildSubscriptionPushes(
		forResources targetResources: Set<String>,
		state st: inout State
	) -> [(group: UInt8, payload: [UInt8])] {
		var notifications: [(group: UInt8, payload: [UInt8])] = []
		for sub in st.subscriptions.values where targetResources.contains(sub.resource) {
			guard let rawJSON = Self.buildResourceJSONData(
				resource: sub.resource,
				resId: sub.resId,
				offset: nil,
				limit: nil,
				state: st
			)?.data else { continue }

			let useMcoded7 = sub.mutualEncoding == "Mcoded7"
			let encodedBody = useMcoded7
				? MIDICIMcoded7.encode(Array(rawJSON))
				: MIDICIFraming.encodeJSONDataToASCII7(rawJSON)

			let pushHdr = PESubscriptionPushHeader(
				command: "full",
				subscribeId: sub.subscribeId,
				mutualEncoding: useMcoded7 ? "Mcoded7" : nil
			)
			guard let hdrJSON = try? JSONEncoder().encode(pushHdr) else { continue }
			let hdrBytes = MIDICIFraming.encodeJSONDataToASCII7(hdrJSON)

			let reqID = st.outboundRequestID & 0x7F
			st.outboundRequestID = (st.outboundRequestID &+ 1) & 0x7F
			let maxChunk = Self.effectiveChunkLimit(for: sub.subscriberMUID, state: st)
			let payloads = Self.buildPEChunkedMessages(
				subID2: UInt8(MIDICIPropertyExchangeMessageType.subscription.rawValue),
				ciVersion: sub.ciVersion,
				sourceMUID: st.muid,
				destMUID: sub.subscriberMUID,
				requestID: reqID,
				headerBytes: hdrBytes,
				bodyBytes: encodedBody,
				maxBodyBytesPerChunk: maxChunk
			)
			for p in payloads {
				notifications.append((sub.group, p))
			}
		}
		return notifications
	}

	/// Updates the published CC / controller list and active preset title, returning any spontaneous subscription update payloads
	/// (`0x38` `Subscription` messages) for connected MIDI-CI subscribers and forwarding them to `notificationSink` if set.
	@discardableResult
	public func updateControllers(
		_ newControllers: [MIDICIControllerProperty],
		activeProgramTitle: String? = nil
	) -> [(group: UInt8, payload: [UInt8])] {
		let (outbound, sink) = state.withLock { st -> ([(group: UInt8, payload: [UInt8])], (@Sendable (UInt8, [UInt8]) -> Void)?) in
			let programChanged = activeProgramTitle != nil && st.activeProgramTitle != activeProgramTitle
			let ctrlChanged = st.controllers != newControllers
			if let activeProgramTitle {
				st.activeProgramTitle = activeProgramTitle
			}
			guard ctrlChanged || programChanged else {
				return ([], nil)
			}
			st.controllers = newControllers

			var targets: Set<String> = []
			if ctrlChanged {
				targets.insert("AllCtrlList")
				targets.insert("ChCtrlList")
			}
			if programChanged {
				targets.insert("ChannelList")
			}
			let notifications = Self.buildSubscriptionPushes(forResources: targets, state: &st)
			return (notifications, st.notificationSink)
		}
		if let sink {
			for item in outbound {
				sink(item.group, item.payload)
			}
		}
		return outbound
	}

	/// Processes a reassembled MIDI-CI Universal SysEx payload (`0x7E <devID> 0x0D <subID2> ...`, without `0xF0`/`0xF7`)
	/// and returns zero or more response MIDI-CI SysEx payloads (also without `0xF0`/`0xF7`).
	public func handleSysEx(_ payload: [UInt8], group: UInt8 = 0) -> [[UInt8]] {
		payload.withUnsafeBufferPointer { buf in
			guard buf.count >= 13,
			      buf[0] == MIDICIFraming.universalNonRealtimeID,
			      buf[2] == MIDICIFraming.midiCISubID1 else {
				return []
			}
			let deviceID = buf[1] & 0x7F
			let subID2 = buf[3] & 0x7F
			let reqCIVer = max(1, buf[4] & 0x7F)
			let replyCIVer: UInt8 = min(reqCIVer, 0x02)
			let srcMUID = MIDICIFraming.readUInt28(buf, at: 5)
			let dstMUID = MIDICIFraming.readUInt28(buf, at: 9)
			guard srcMUID != 0, srcMUID != MIDICIFraming.broadcastMUID else {
				return []
			}

			return state.withLock { st in
				// Self-originated loop guard
				if srcMUID == st.muid {
					return []
				}

				if subID2 == UInt8(MIDICIManagementMessageType.invalidateMUID.rawValue), buf.count >= 17 {
					let invalidated = MIDICIFraming.readUInt28(buf, at: 13)
					st.initiatorMaxSysEx.removeValue(forKey: invalidated)
					st.subscriptions = st.subscriptions.filter { $0.value.subscriberMUID != invalidated }
					if invalidated == st.muid {
						st.muid = MIDICIFraming.randomMUID()
					}
					return []
				}

				let addressedToUs = (dstMUID == st.muid) || (dstMUID == MIDICIFraming.broadcastMUID)
				guard addressedToUs else { return [] }

				switch subID2 {
				case UInt8(MIDICIManagementMessageType.discovery.rawValue):
					return Self.handleDiscovery(buf: buf, replyCIVer: replyCIVer, srcMUID: srcMUID, state: &st)

				case UInt8(MIDICIManagementMessageType.inquiryEndpointInformation.rawValue):
					guard replyCIVer >= 0x02, buf.count >= 14 else { return [] }
					return Self.handleEndpointInfo(status: buf[13] & 0x7F, replyCIVer: replyCIVer, srcMUID: srcMUID, state: st)

				case UInt8(MIDICIPropertyExchangeMessageType.inquiryPropertyExchangeCapabilities.rawValue):
					return [Self.buildPECapabilityReply(replyCIVer: replyCIVer, srcMUID: st.muid, dstMUID: srcMUID, config: st.config)]

				case UInt8(MIDICIPropertyExchangeMessageType.inquiryGetPropertyData.rawValue):
					guard dstMUID == st.muid else { return [] }
					return Self.handlePEGet(buf: buf, replyCIVer: replyCIVer, srcMUID: srcMUID, state: &st)

				case UInt8(MIDICIPropertyExchangeMessageType.inquirySetPropertyData.rawValue):
					guard dstMUID == st.muid else { return [] }
					return Self.handlePESetReadOnly(buf: buf, replyCIVer: replyCIVer, srcMUID: srcMUID, state: &st)

				case UInt8(MIDICIPropertyExchangeMessageType.subscription.rawValue):
					guard dstMUID == st.muid else { return [] }
					return Self.handlePESubscription(buf: buf, group: group, replyCIVer: replyCIVer, srcMUID: srcMUID, state: &st)

				case UInt8(MIDICIPropertyExchangeMessageType.replyToSubscription.rawValue),
				     UInt8(MIDICIManagementMessageType.midiCIACK.rawValue),
				     UInt8(MIDICIManagementMessageType.midiNAK.rawValue):
					return []

				default:
					// If directly addressed to our MUID with an unsupported inquiry, reply NAK on CI v1.2 so Initiators don't stall.
					if dstMUID == st.muid && replyCIVer >= 0x02 {
						return [Self.buildNAK(deviceID: deviceID, replyCIVer: replyCIVer, srcMUID: st.muid, dstMUID: srcMUID, originalSubID2: subID2)]
					}
					return []
				}
			}
		}
	}

	// MARK: - Management & Capability Builders

	private static func writeCIHeader(
		deviceID: UInt8,
		subID2: UInt8,
		ciVersion: UInt8,
		sourceMUID: MIDICIMUID,
		destMUID: MIDICIMUID,
		into out: inout [UInt8]
	) {
		out.append(MIDICIFraming.universalNonRealtimeID)
		out.append(deviceID & 0x7F)
		out.append(MIDICIFraming.midiCISubID1)
		out.append(subID2 & 0x7F)
		out.append(ciVersion & 0x7F)
		MIDICIFraming.writeUInt28(sourceMUID, into: &out)
		MIDICIFraming.writeUInt28(destMUID, into: &out)
	}

	private static func handleDiscovery(
		buf: UnsafeBufferPointer<UInt8>,
		replyCIVer: UInt8,
		srcMUID: MIDICIMUID,
		state: inout State
	) -> [[UInt8]] {
		// Bytes 13..23: identity (11B), byte 24: ciSupport, bytes 25..28: initiator maxSysEx (28-bit), byte 29: outputPathID
		guard buf.count >= 29 else { return [] }
		let remoteMaxSysEx = Int(MIDICIFraming.readUInt28(buf, at: 25))
		if remoteMaxSysEx >= 128 {
			state.initiatorMaxSysEx[srcMUID] = remoteMaxSysEx
		}
		let outputPathID: UInt8 = buf.count >= 30 ? (buf[29] & 0x7F) : 0

		var out: [UInt8] = []
		out.reserveCapacity(31)
		writeCIHeader(
			deviceID: kMIDIDeviceIDFunctionBlock,
			subID2: UInt8(MIDICIManagementMessageType.replyToDiscovery.rawValue),
			ciVersion: replyCIVer,
			sourceMUID: state.muid,
			destMUID: srcMUID,
			into: &out
		)
		out.append(contentsOf: state.config.manufacturerSysExID)
		MIDICIFraming.writeUInt14(state.config.familyID, into: &out)
		MIDICIFraming.writeUInt14(state.config.modelID, into: &out)
		out.append(contentsOf: state.config.versionID)
		out.append(UInt8(MIDICICategoryOptions.propertyExchangeSupported.rawValue))
		MIDICIFraming.writeUInt28(state.config.maxSysExSize, into: &out)
		if replyCIVer >= 0x02 {
			out.append(outputPathID)
			out.append(kMIDIDeviceIDFunctionBlock) // function block 0x7F (whole endpoint)
		}
		return [out]
	}

	private static func handleEndpointInfo(
		status: UInt8,
		replyCIVer: UInt8,
		srcMUID: MIDICIMUID,
		state: State
	) -> [[UInt8]] {
		let infoText: String = switch status {
		case 0x00: state.config.productInstanceID
		default:   state.config.modelName
		}
		let infoBytes = infoText.utf8.map { $0 & 0x7F }
		var out: [UInt8] = []
		out.reserveCapacity(16 + infoBytes.count)
		writeCIHeader(
			deviceID: kMIDIDeviceIDFunctionBlock,
			subID2: UInt8(MIDICIManagementMessageType.replyToEndpointInformation.rawValue),
			ciVersion: replyCIVer,
			sourceMUID: state.muid,
			destMUID: srcMUID,
			into: &out
		)
		out.append(status)
		MIDICIFraming.writeUInt14(UInt16(clamping: infoBytes.count), into: &out)
		out.append(contentsOf: infoBytes)
		return [out]
	}

	private static func buildPECapabilityReply(
		replyCIVer: UInt8,
		srcMUID: MIDICIMUID,
		dstMUID: MIDICIMUID,
		config: MIDICIDeviceConfiguration
	) -> [UInt8] {
		var out: [UInt8] = []
		out.reserveCapacity(16)
		writeCIHeader(
			deviceID: kMIDIDeviceIDFunctionBlock,
			subID2: UInt8(MIDICIPropertyExchangeMessageType.replyToPropertyExchangeCapabilities.rawValue),
			ciVersion: replyCIVer,
			sourceMUID: srcMUID,
			destMUID: dstMUID,
			into: &out
		)
		out.append(config.maxSimultaneousRequests & 0x7F)
		if replyCIVer >= 0x02 {
			out.append(0x00) // PE Major Version 0.0 (M2-103-UM v1.0/v1.1)
			out.append(0x00) // PE Minor Version
		}
		return out
	}

	private static func buildNAK(
		deviceID: UInt8,
		replyCIVer: UInt8,
		srcMUID: MIDICIMUID,
		dstMUID: MIDICIMUID,
		originalSubID2: UInt8
	) -> [UInt8] {
		var out: [UInt8] = []
		out.reserveCapacity(26)
		writeCIHeader(
			deviceID: deviceID,
			subID2: UInt8(MIDICIManagementMessageType.midiNAK.rawValue),
			ciVersion: replyCIVer,
			sourceMUID: srcMUID,
			destMUID: dstMUID,
			into: &out
		)
		if replyCIVer >= 0x02 {
			out.append(originalSubID2 & 0x7F)
			out.append(0x01) // Message not supported
			out.append(0x00)
			out.append(contentsOf: [0, 0, 0, 0, 0])
			MIDICIFraming.writeUInt14(0, into: &out)
		}
		return out
	}

	// MARK: - Property Exchange Parsing & Chunking

	private static func assemblePEChunk(
		buf: UnsafeBufferPointer<UInt8>,
		srcMUID: MIDICIMUID,
		state: inout State
	) -> (requestID: UInt8, header: [UInt8], body: [UInt8])? {
		// [13]: requestID, [14..15]: headerLen, [16..16+headerLen): header,
		// then numChunks (2B), thisChunk (2B), dataLen (2B), data (dataLen B)
		guard buf.count >= 22 else { return nil }
		let requestID = buf[13] & 0x7F
		let headerLen = Int(MIDICIFraming.readUInt14(buf, at: 14))
		let afterHeader = 16 + headerLen
		guard afterHeader + 6 <= buf.count else { return nil }
		let numChunks = max(1, Int(MIDICIFraming.readUInt14(buf, at: afterHeader)))
		let thisChunk = max(1, Int(MIDICIFraming.readUInt14(buf, at: afterHeader + 2)))
		let dataLen = Int(MIDICIFraming.readUInt14(buf, at: afterHeader + 4))
		let dataStart = afterHeader + 6
		guard dataStart + dataLen <= buf.count else { return nil }

		let headerSlice = Array(buf[16..<afterHeader])
		let bodySlice = Array(buf[dataStart..<(dataStart + dataLen)])

		if numChunks <= 1 {
			return (requestID, headerSlice, bodySlice)
		}
		let key = (UInt64(srcMUID) << 8) | UInt64(requestID)
		if thisChunk == 1 {
			state.pendingChunks[key] = PendingInboundChunk(header: headerSlice, body: bodySlice)
			return nil
		}
		guard var pending = state.pendingChunks[key] else { return nil }
		if !headerSlice.isEmpty && pending.header.isEmpty {
			pending.header = headerSlice
		}
		if pending.body.count + bodySlice.count <= MIDICISysExReassembler.maxPayloadBytes {
			pending.body.append(contentsOf: bodySlice)
		}
		if thisChunk >= numChunks {
			state.pendingChunks.removeValue(forKey: key)
			return (requestID, pending.header, pending.body)
		}
		state.pendingChunks[key] = pending
		return nil
	}

	private static func effectiveChunkLimit(for initiator: MIDICIMUID, state: State) -> Int {
		let remoteMax = state.initiatorMaxSysEx[initiator] ?? Int(state.config.maxSysExSize)
		// Reserve 96 bytes for CI header + JSON reply header + chunk counters.
		return max(96, min(state.config.maxPayloadBytesPerChunk, remoteMax - 96))
	}

	private static func buildPEChunkedMessages(
		subID2: UInt8,
		ciVersion: UInt8,
		sourceMUID: MIDICIMUID,
		destMUID: MIDICIMUID,
		requestID: UInt8,
		headerBytes: [UInt8],
		bodyBytes: [UInt8],
		maxBodyBytesPerChunk: Int
	) -> [[UInt8]] {
		if bodyBytes.isEmpty {
			var out: [UInt8] = []
			out.reserveCapacity(22 + headerBytes.count)
			writeCIHeader(
				deviceID: kMIDIDeviceIDFunctionBlock,
				subID2: subID2,
				ciVersion: ciVersion,
				sourceMUID: sourceMUID,
				destMUID: destMUID,
				into: &out
			)
			out.append(requestID & 0x7F)
			MIDICIFraming.writeUInt14(UInt16(clamping: headerBytes.count), into: &out)
			out.append(contentsOf: headerBytes)
			MIDICIFraming.writeUInt14(1, into: &out)
			MIDICIFraming.writeUInt14(1, into: &out)
			MIDICIFraming.writeUInt14(0, into: &out)
			return [out]
		}

		let step = max(64, maxBodyBytesPerChunk)
		let numChunks = (bodyBytes.count + step - 1) / step
		var messages: [[UInt8]] = []
		messages.reserveCapacity(numChunks)
		var offset = 0
		var chunkIdx = 1
		while offset < bodyBytes.count {
			let take = min(step, bodyBytes.count - offset)
			let hdr = chunkIdx == 1 ? headerBytes : []
			var out: [UInt8] = []
			out.reserveCapacity(22 + hdr.count + take)
			writeCIHeader(
				deviceID: kMIDIDeviceIDFunctionBlock,
				subID2: subID2,
				ciVersion: ciVersion,
				sourceMUID: sourceMUID,
				destMUID: destMUID,
				into: &out
			)
			out.append(requestID & 0x7F)
			MIDICIFraming.writeUInt14(UInt16(clamping: hdr.count), into: &out)
			out.append(contentsOf: hdr)
			MIDICIFraming.writeUInt14(UInt16(clamping: numChunks), into: &out)
			MIDICIFraming.writeUInt14(UInt16(clamping: chunkIdx), into: &out)
			MIDICIFraming.writeUInt14(UInt16(clamping: take), into: &out)
			out.append(contentsOf: bodyBytes[offset..<(offset + take)])
			messages.append(out)
			offset += take
			chunkIdx += 1
		}
		return messages
	}

	private static func encodeReplyHeader(_ header: PEReplyHeader) -> [UInt8] {
		guard let data = try? JSONEncoder().encode(header) else {
			return Array("{\"status\":500}".utf8)
		}
		return MIDICIFraming.encodeJSONDataToASCII7(data)
	}

	private static func buildResourceJSONData(
		resource: String,
		resId: String?,
		offset: Int?,
		limit: Int?,
		state: State
	) -> (data: Data, totalCount: Int?)? {
		let encoder = JSONEncoder()
		switch resource {
		case "ResourceList":
			var entries: [PEResourceEntry] = [
				PEResourceEntry(resource: "DeviceInfo"),
				PEResourceEntry(resource: "ChannelList", canSubscribe: true),
				PEResourceEntry(
					resource: "AllCtrlList",
					canSubscribe: true,
					canPaginate: true,
					encodings: ["ASCII", "Mcoded7"]
				),
				PEResourceEntry(
					resource: "ChCtrlList",
					canSubscribe: true,
					canPaginate: true,
					encodings: ["ASCII", "Mcoded7"]
				),
			]
			for name in state.customResources.keys.sorted() {
				entries.append(PEResourceEntry(resource: name))
			}
			guard let data = try? encoder.encode(entries) else { return nil }
			return (data, nil)

		case "DeviceInfo":
			let cfg = state.config
			let mfgBytes: [UInt8] = (cfg.manufacturerSysExID[0] != 0)
				? [cfg.manufacturerSysExID[0]]
				: cfg.manufacturerSysExID
			let body = PEDeviceInfoBody(
				manufacturerId: mfgBytes,
				familyId: [UInt8(cfg.familyID & 0x7F), UInt8((cfg.familyID >> 7) & 0x7F)],
				modelId: [UInt8(cfg.modelID & 0x7F), UInt8((cfg.modelID >> 7) & 0x7F)],
				versionId: cfg.versionID,
				manufacturer: cfg.manufacturerName,
				family: cfg.familyName,
				model: cfg.modelName,
				version: cfg.versionString,
				serialNumber: cfg.productInstanceID
			)
			guard let data = try? encoder.encode(body) else { return nil }
			return (data, nil)

		case "ChannelList":
			let channels: [PEChannelEntry]
			if let custom = state.config.channels, !custom.isEmpty {
				channels = custom.map { desc in
					PEChannelEntry(
						title: desc.title,
						channel: Int(min(max(desc.channel, 1), 16)),
						programTitle: desc.programTitle ?? state.activeProgramTitle
					)
				}
			} else {
				channels = [
					PEChannelEntry(
						title: state.config.channelTitle,
						channel: 1,
						programTitle: state.activeProgramTitle
					)
				]
			}
			guard let data = try? encoder.encode(channels) else { return nil }
			return (data, nil)

		case "AllCtrlList", "ChCtrlList":
			let filtered: [MIDICIControllerProperty]
			if resource == "ChCtrlList" {
				let requestedCh = resId.flatMap { Int($0.filter(\.isNumber)) }
				filtered = state.controllers.compactMap { item in
					if let ch = item.channel, let req = requestedCh, Int(ch) != req {
						return nil
					}
					var stripped = item
					stripped.channel = nil
					return stripped
				}
			} else {
				filtered = state.controllers
			}
			if let offset {
				let start = max(0, min(filtered.count, offset))
				let end = limit.map { min(filtered.count, start + max(0, $0)) } ?? filtered.count
				let slice = Array(filtered[start..<end])
				guard let data = try? encoder.encode(slice) else { return nil }
				return (data, filtered.count)
			}
			guard let data = try? encoder.encode(filtered) else { return nil }
			return (data, nil)

		default:
			if let custom = state.customResources[resource] {
				return (custom, nil)
			}
			return nil
		}
	}

	private static func handlePEGet(
		buf: UnsafeBufferPointer<UInt8>,
		replyCIVer: UInt8,
		srcMUID: MIDICIMUID,
		state: inout State
	) -> [[UInt8]] {
		guard let assembled = assemblePEChunk(buf: buf, srcMUID: srcMUID, state: &state) else {
			return []
		}
		guard let reqHeader = try? JSONDecoder().decode(PERequestHeader.self, from: Data(assembled.header)),
		      let resource = reqHeader.resource, !resource.isEmpty else {
			let errHdr = encodeReplyHeader(PEReplyHeader(status: 400, message: "Invalid Header"))
			return buildPEChunkedMessages(
				subID2: UInt8(MIDICIPropertyExchangeMessageType.replyToGetProperty.rawValue),
				ciVersion: replyCIVer,
				sourceMUID: state.muid,
				destMUID: srcMUID,
				requestID: assembled.requestID,
				headerBytes: errHdr,
				bodyBytes: [],
				maxBodyBytesPerChunk: state.config.maxPayloadBytesPerChunk
			)
		}

		guard let built = buildResourceJSONData(
			resource: resource,
			resId: reqHeader.resId,
			offset: reqHeader.offset,
			limit: reqHeader.limit,
			state: state
		) else {
			let notFound = encodeReplyHeader(PEReplyHeader(status: 404, message: "Resource Not Found"))
			return buildPEChunkedMessages(
				subID2: UInt8(MIDICIPropertyExchangeMessageType.replyToGetProperty.rawValue),
				ciVersion: replyCIVer,
				sourceMUID: state.muid,
				destMUID: srcMUID,
				requestID: assembled.requestID,
				headerBytes: notFound,
				bodyBytes: [],
				maxBodyBytesPerChunk: state.config.maxPayloadBytesPerChunk
			)
		}

		let useMcoded7 = reqHeader.mutualEncoding == "Mcoded7"
		let encodedBody = useMcoded7
			? MIDICIMcoded7.encode(Array(built.data))
			: MIDICIFraming.encodeJSONDataToASCII7(built.data)

		let okHdr = encodeReplyHeader(
			PEReplyHeader(
				status: 200,
				mutualEncoding: useMcoded7 ? "Mcoded7" : nil,
				totalCount: built.totalCount
			)
		)
		return buildPEChunkedMessages(
			subID2: UInt8(MIDICIPropertyExchangeMessageType.replyToGetProperty.rawValue),
			ciVersion: replyCIVer,
			sourceMUID: state.muid,
			destMUID: srcMUID,
			requestID: assembled.requestID,
			headerBytes: okHdr,
			bodyBytes: encodedBody,
			maxBodyBytesPerChunk: effectiveChunkLimit(for: srcMUID, state: state)
		)
	}

	private static func handlePESetReadOnly(
		buf: UnsafeBufferPointer<UInt8>,
		replyCIVer: UInt8,
		srcMUID: MIDICIMUID,
		state: inout State
	) -> [[UInt8]] {
		guard let assembled = assemblePEChunk(buf: buf, srcMUID: srcMUID, state: &state) else {
			return []
		}
		let hdr = encodeReplyHeader(PEReplyHeader(status: 405, message: "Read-Only Resource"))
		return buildPEChunkedMessages(
			subID2: UInt8(MIDICIPropertyExchangeMessageType.replyToSetPropertyData.rawValue),
			ciVersion: replyCIVer,
			sourceMUID: state.muid,
			destMUID: srcMUID,
			requestID: assembled.requestID,
			headerBytes: hdr,
			bodyBytes: [],
			maxBodyBytesPerChunk: state.config.maxPayloadBytesPerChunk
		)
	}

	private static func handlePESubscription(
		buf: UnsafeBufferPointer<UInt8>,
		group: UInt8,
		replyCIVer: UInt8,
		srcMUID: MIDICIMUID,
		state: inout State
	) -> [[UInt8]] {
		guard let assembled = assemblePEChunk(buf: buf, srcMUID: srcMUID, state: &state) else {
			return []
		}
		guard let reqHeader = try? JSONDecoder().decode(PERequestHeader.self, from: Data(assembled.header)) else {
			let errHdr = encodeReplyHeader(PEReplyHeader(status: 400, message: "Invalid Subscription Header"))
			return buildPEChunkedMessages(
				subID2: UInt8(MIDICIPropertyExchangeMessageType.replyToSubscription.rawValue),
				ciVersion: replyCIVer,
				sourceMUID: state.muid,
				destMUID: srcMUID,
				requestID: assembled.requestID,
				headerBytes: errHdr,
				bodyBytes: [],
				maxBodyBytesPerChunk: state.config.maxPayloadBytesPerChunk
			)
		}

		let cmd = reqHeader.command ?? "start"
		if cmd == "end" {
			if let subID = reqHeader.subscribeId {
				state.subscriptions.removeValue(forKey: subID)
			} else if let res = reqHeader.resource {
				state.subscriptions = state.subscriptions.filter {
					!($0.value.subscriberMUID == srcMUID && $0.value.resource == res)
				}
			}
			let okHdr = encodeReplyHeader(PEReplyHeader(status: 200, subscribeId: reqHeader.subscribeId))
			return buildPEChunkedMessages(
				subID2: UInt8(MIDICIPropertyExchangeMessageType.replyToSubscription.rawValue),
				ciVersion: replyCIVer,
				sourceMUID: state.muid,
				destMUID: srcMUID,
				requestID: assembled.requestID,
				headerBytes: okHdr,
				bodyBytes: [],
				maxBodyBytesPerChunk: state.config.maxPayloadBytesPerChunk
			)
		}

		let resource = reqHeader.resource ?? ""
		guard resource == "AllCtrlList" || resource == "ChCtrlList" || resource == "ChannelList" else {
			let errHdr = encodeReplyHeader(PEReplyHeader(status: 404, message: "Resource Not Subscribable"))
			return buildPEChunkedMessages(
				subID2: UInt8(MIDICIPropertyExchangeMessageType.replyToSubscription.rawValue),
				ciVersion: replyCIVer,
				sourceMUID: state.muid,
				destMUID: srcMUID,
				requestID: assembled.requestID,
				headerBytes: errHdr,
				bodyBytes: [],
				maxBodyBytesPerChunk: state.config.maxPayloadBytesPerChunk
			)
		}

		let subID = "sub\(state.nextSubscribeIndex)"
		state.nextSubscribeIndex &+= 1
		state.subscriptions[subID] = ActiveSubscription(
			subscribeId: subID,
			subscriberMUID: srcMUID,
			ciVersion: replyCIVer,
			group: group & 0x0F,
			resource: resource,
			resId: reqHeader.resId,
			mutualEncoding: reqHeader.mutualEncoding
		)
		let okHdr = encodeReplyHeader(PEReplyHeader(status: 200, subscribeId: subID))
		return buildPEChunkedMessages(
			subID2: UInt8(MIDICIPropertyExchangeMessageType.replyToSubscription.rawValue),
			ciVersion: replyCIVer,
			sourceMUID: state.muid,
			destMUID: srcMUID,
			requestID: assembled.requestID,
			headerBytes: okHdr,
			bodyBytes: [],
			maxBodyBytesPerChunk: state.config.maxPayloadBytesPerChunk
		)
	}
}

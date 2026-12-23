//
//  Session.swift
//  MUTE.WSP — Unified CoreMIDI Hardware Auto-Connect + Virtual Source/Destination Session (Max/MSP & DAW Interop)
//

@preconcurrency import CoreMIDI
import Dispatch
import Foundation
import Signal
import Synchronization

/// Configuration for a standalone or hosted application's MIDI session.
public struct MIDISessionConfiguration: Sendable, Equatable {
	/// Display prefix used for CoreMIDI ports and virtual endpoints (e.g. `"Forte"`).
	public var name: String
	/// UMP protocol version negotiated on the input port and virtual endpoints.
	public var midiProtocol: MIDIProtocolID
	/// Automatically connect all online external hardware/software `MIDISource`s and track hot-plug changes.
	public var autoConnectSources: Bool
	/// Expose a virtual MIDI Destination (`"<name> In"`) so Max/MSP (`midiout` / `noteout`) or DAWs can send MIDI directly to this app.
	public var exposeVirtualDestination: Bool
	/// Expose a virtual MIDI Source (`"<name> Out"`) so this app can transmit MIDI to Max/MSP (`midiin` / `notein`) or DAWs.
	public var exposeVirtualSource: Bool
	/// Optional MIDI-CI v1.2 & Property Exchange device identity (`ResourceList`, `DeviceInfo`, `ChannelList`, `AllCtrlList`, `ChCtrlList`).
	public var midiCIDevice: MIDICIDeviceConfiguration?

	public init(
		name: String,
		midiProtocol: MIDIProtocolID = ._1_0,
		autoConnectSources: Bool = true,
		exposeVirtualDestination: Bool = true,
		exposeVirtualSource: Bool = true,
		midiCIDevice: MIDICIDeviceConfiguration? = nil
	) {
		self.name = name
		self.midiProtocol = midiProtocol
		self.autoConnectSources = autoConnectSources
		self.exposeVirtualDestination = exposeVirtualDestination
		self.exposeVirtualSource = exposeVirtualSource
		self.midiCIDevice = midiCIDevice
	}
}

/// Snapshot of active external and virtual CoreMIDI connections.
public struct MIDISessionStatus: Sendable, Equatable {
	public let connectedSources: [EntityView]
	public let virtualDestinationName: String?
	public let virtualSourceName: String?

	public init(
		connectedSources: [EntityView] = [],
		virtualDestinationName: String? = nil,
		virtualSourceName: String? = nil
	) {
		self.connectedSources = connectedSources
		self.virtualDestinationName = virtualDestinationName
		self.virtualSourceName = virtualSourceName
	}

	public var connectedSourceCount: Int { connectedSources.count }

	/// Concise human-readable status summary suitable for instrument header/settings chrome.
	public var summaryText: String {
		let hw = connectedSources.count
		let hasVirtual = virtualDestinationName != nil || virtualSourceName != nil
		if hw > 0 && hasVirtual {
			return "\(hw) MIDI Source\(hw == 1 ? "" : "s") + Virtual + QWERTY"
		} else if hw > 0 {
			return "\(hw) MIDI Source\(hw == 1 ? "" : "s") + QWERTY"
		} else if hasVirtual {
			return "Virtual MIDI + QWERTY"
		}
		return "QWERTY"
	}
}

/// Self-contained CoreMIDI session unifying:
/// 1. External hardware/software MIDI auto-connect with live hot-plug rescanning (`Subscriber`),
/// 2. Virtual MIDI Destination (`Receiver`, e.g. `"Forte In"` for Max/MSP -> App),
/// 3. Virtual MIDI Source (`Publisher`, e.g. `"Forte Out"` for App -> Max/MSP),
/// 4. Lock-free real-time UMP delivery (`onChannelVoice` / `onEventList`) without `@MainActor` bridging traps,
/// 5. Optional MIDI-CI v1.2 Discovery & Property Exchange Responder (`midiCIResponder`).
public final class MIDISession: Sendable {
	public let configuration: MIDISessionConfiguration
	public let client: Client
	public let subscriber: Subscriber?
	public let transmitter: Transmitter?
	public let virtualDestination: Receiver?
	public let virtualSource: Publisher?
	public let midiCIResponder: MIDICIPropertyResponder?
	public let status: Property<MIDISessionStatus>

	private let hotPlugToken: (any CancellableToken)?

	/// Resolves the paired `MIDIDestination` belonging to the same CoreMIDI `MIDIEntityRef` as `sourceEndpoint`, if any.
	private static func pairedDestination(for sourceEndpoint: MIDIEndpointRef) -> MIDIEndpointRef {
		guard sourceEndpoint != .zero else { return .zero }
		var entity: MIDIEntityRef = .zero
		guard MIDIEndpointGetEntity(sourceEndpoint, &entity) == noErr, entity != .zero else {
			return .zero
		}
		guard MIDIEntityGetNumberOfDestinations(entity) > 0 else {
			return .zero
		}
		return MIDIEntityGetDestination(entity, 0)
	}

	@inline(__always)
	private static func extractSysEx7UMPWords(from list: UnsafePointer<MIDIEventList>) -> [UInt32]? {
		var collected: [UInt32]?
		UMP.forEachMessage(in: list) { _, words in
			if words.count == 2 && (words[0] >> 28) == 0x3 {
				if collected == nil { collected = [] }
				collected?.append(words[0])
				collected?.append(words[1])
			}
		}
		return collected
	}

	public init(
		configuration: MIDISessionConfiguration,
		client: Client? = nil,
		onChannelVoice: ChannelVoiceSink? = nil,
		onEventList: EventListSink? = nil
	) throws {
		let resolvedClient = try client ?? Client(name: "\(configuration.name)MIDIClient")
		self.configuration = configuration
		self.client = resolvedClient

		let pub: Publisher? = if configuration.exposeVirtualSource {
			try? Publisher(
				name: "\(configuration.name) Out",
				as: configuration.midiProtocol,
				client: resolvedClient
			)
		} else {
			nil
		}
		self.virtualSource = pub

		let tx: Transmitter? = if configuration.midiCIDevice != nil {
			try? Transmitter(name: "\(configuration.name)OutputPort", client: resolvedClient)
		} else {
			nil
		}
		self.transmitter = tx

		let ciResponder: MIDICIPropertyResponder? = configuration.midiCIDevice.map {
			MIDICIPropertyResponder(configuration: $0)
		}
		self.midiCIResponder = ciResponder

		// Nonisolated serial MIDI-CI transport router for hardware entities and virtual endpoints.
		let ciSourceSink: (@Sendable (UnsafePointer<MIDIEventList>, MIDIEndpointRef) -> Void)?
		let ciVirtualEventSink: EventListSink?
		if let ciResponder {
			let ciQueue = DispatchQueue(label: "ars.mute.wsp.midici.session", qos: .userInitiated)
			let knownPeerDests = Mutex<Set<MIDIEndpointRef>>([])
			let proto = configuration.midiProtocol
			let reassemblers = Mutex<[MIDIEndpointRef: MIDICISysExReassembler]>([:])

			ciResponder.setNotificationSink { group, payload in
				let words = MIDICIFraming.packSysEx7UMPWords(group: group, payload: payload)
				words.withUnsafeBufferPointer { buf in
					try? pub?.publishUMPWords(buf, as: proto)
					let peers = knownPeerDests.withLock { Array($0) }
					for dst in peers where dst != .zero {
						try? tx?.sendUMPWords(buf, to: dst, as: proto)
					}
				}
			}

			ciSourceSink = { listPtr, sourceEndpoint in
				if let userSink = onEventList {
					userSink(listPtr)
				}
				guard let words = Self.extractSysEx7UMPWords(from: listPtr) else { return }
				ciQueue.async {
					let replies = reassemblers.withLock { map -> [(UInt8, [UInt8])] in
						var r = map[sourceEndpoint] ?? MIDICISysExReassembler()
						var out: [(UInt8, [UInt8])] = []
						var i = 0
						while i + 1 < words.count {
							r.feedUMP64(word0: words[i], word1: words[i + 1]) { grp, payload in
								for rep in ciResponder.handleSysEx(payload, group: grp) {
									out.append((grp, rep))
								}
							}
							i += 2
						}
						map[sourceEndpoint] = r
						return out
					}
					guard !replies.isEmpty else { return }
					let paired = Self.pairedDestination(for: sourceEndpoint)
					if paired != .zero {
						_ = knownPeerDests.withLock { $0.insert(paired) }
					}
					for (grp, rep) in replies {
						let outWords = MIDICIFraming.packSysEx7UMPWords(group: grp, payload: rep)
						outWords.withUnsafeBufferPointer { buf in
							if paired != .zero {
								try? tx?.sendUMPWords(buf, to: paired, as: proto)
							} else {
								try? pub?.publishUMPWords(buf, as: proto)
							}
						}
					}
				}
			}

			ciVirtualEventSink = { listPtr in
				onEventList?(listPtr)
				guard let words = Self.extractSysEx7UMPWords(from: listPtr) else { return }
				ciQueue.async {
					let replies = reassemblers.withLock { map -> [(UInt8, [UInt8])] in
						var r = map[.zero] ?? MIDICISysExReassembler()
						var out: [(UInt8, [UInt8])] = []
						var i = 0
						while i + 1 < words.count {
							r.feedUMP64(word0: words[i], word1: words[i + 1]) { grp, payload in
								for rep in ciResponder.handleSysEx(payload, group: grp) {
									out.append((grp, rep))
								}
							}
							i += 2
						}
						map[.zero] = r
						return out
					}
					for (grp, rep) in replies {
						let outWords = MIDICIFraming.packSysEx7UMPWords(group: grp, payload: rep)
						outWords.withUnsafeBufferPointer { buf in
							try? pub?.publishUMPWords(buf, as: proto)
						}
					}
				}
			}
		} else {
			if let onEventList {
				ciSourceSink = { (listPtr: UnsafePointer<MIDIEventList>, _: MIDIEndpointRef) in
					onEventList(listPtr)
				}
			} else {
				ciSourceSink = nil
			}
			ciVirtualEventSink = onEventList
		}

		let destName = "\(configuration.name) In"
		let recv: Receiver? = if configuration.exposeVirtualDestination {
			try? Receiver(
				name: destName,
				as: configuration.midiProtocol,
				client: resolvedClient,
				onEventList: ciVirtualEventSink,
				onChannelVoice: onChannelVoice
			)
		} else {
			nil
		}
		self.virtualDestination = recv

		let sub: Subscriber? = if configuration.autoConnectSources {
			try? Subscriber(
				name: "\(configuration.name)InputPort",
				as: configuration.midiProtocol,
				client: resolvedClient,
				onSourceEventList: ciSourceSink,
				onChannelVoice: onChannelVoice
			)
		} else {
			nil
		}
		self.subscriber = sub

		let excludedEndpoints: Set<MIDIEndpointRef> = pub.map { [$0.id] } ?? []
		let excludedUniqueIDs: Set<Int32> = if let uid = pub?.uniqueID { [uid] } else { [] }
		let vInLabel: String? = recv != nil ? destName : nil
		let vOutLabel: String? = pub != nil ? "\(configuration.name) Out" : nil

		let initialSources = sub?.syncAllSources(
			excludingEndpoints: excludedEndpoints,
			excludingUniqueIDs: excludedUniqueIDs
		) ?? []
		let statusProp = Property(
			MIDISessionStatus(
				connectedSources: initialSources,
				virtualDestinationName: vInLabel,
				virtualSourceName: vOutLabel
			)
		)
		self.status = statusProp

		if let sub {
			self.hotPlugToken = resolvedClient.subscribe { note in
				switch note {
				case .add, .remove, .setupChanged:
					let active = sub.syncAllSources(
						excludingEndpoints: excludedEndpoints,
						excludingUniqueIDs: excludedUniqueIDs
					)
					let next = MIDISessionStatus(
						connectedSources: active,
						virtualDestinationName: vInLabel,
						virtualSourceName: vOutLabel
					)
					if statusProp.value != next {
						statusProp.send(next)
					}
				default:
					break
				}
			}
		} else {
			self.hotPlugToken = nil
		}
	}

	deinit {
		midiCIResponder?.setNotificationSink(nil)
		hotPlugToken?.cancel()
	}

	/// Updates the controller assignments published over MIDI-CI Property Exchange (`AllCtrlList` & `ChCtrlList`),
	/// automatically pushing live subscription updates to any subscribed MIDI-CI controllers.
	public func updateMIDICIControllers(
		_ controllers: [MIDICIControllerProperty],
		activeProgramTitle: String? = nil
	) {
		midiCIResponder?.updateControllers(controllers, activeProgramTitle: activeProgramTitle)
	}

	/// Manually triggers a source rescan and updates `status`.
	@discardableResult
	public func refreshSources() -> MIDISessionStatus {
		let excludedEndpoints: Set<MIDIEndpointRef> = virtualSource.map { [$0.id] } ?? []
		let excludedUniqueIDs: Set<Int32> = if let uid = virtualSource?.uniqueID { [uid] } else { [] }
		let active = subscriber?.syncAllSources(
			excludingEndpoints: excludedEndpoints,
			excludingUniqueIDs: excludedUniqueIDs
		) ?? []
		let next = MIDISessionStatus(
			connectedSources: active,
			virtualDestinationName: virtualDestination != nil ? "\(configuration.name) In" : nil,
			virtualSourceName: virtualSource != nil ? "\(configuration.name) Out" : nil
		)
		if status.value != next {
			status.send(next)
		}
		return next
	}

	/// Transmits a 1-word MIDI 1.0 Channel Voice UMP out through `virtualSource` (`"<name> Out"`), if enabled.
	@inlinable
	public func sendVirtualChannelVoice1(word0: UInt32, at timestamp: MIDITimeStamp = 0) {
		try? virtualSource?.publishChannelVoice1(word0: word0, at: timestamp)
	}

	/// Transmits a 2-word MIDI 2.0 Channel Voice UMP out through `virtualSource` (`"<name> Out"`), if enabled.
	@inlinable
	public func sendVirtualChannelVoice2(word0: UInt32, word1: UInt32, at timestamp: MIDITimeStamp = 0) {
		try? virtualSource?.publishChannelVoice2(word0: word0, word1: word1, at: timestamp)
	}

	/// Transmits any `WSP.Payload` out through `virtualSource` (`"<name> Out"`), if enabled.
	@inlinable
	public func sendVirtual(msg: some Payload) throws {
		guard let virtualSource else { throw MIDIError.noEndpoint }
		try virtualSource.publish(msg: msg)
	}
}

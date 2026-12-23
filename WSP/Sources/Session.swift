//
//  Session.swift
//  MUTE.WSP — Unified CoreMIDI Hardware Auto-Connect + Virtual Source/Destination Session (Max/MSP & DAW Interop)
//

@preconcurrency import CoreMIDI
import Foundation
import Signal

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

	public init(
		name: String,
		midiProtocol: MIDIProtocolID = ._1_0,
		autoConnectSources: Bool = true,
		exposeVirtualDestination: Bool = true,
		exposeVirtualSource: Bool = true
	) {
		self.name = name
		self.midiProtocol = midiProtocol
		self.autoConnectSources = autoConnectSources
		self.exposeVirtualDestination = exposeVirtualDestination
		self.exposeVirtualSource = exposeVirtualSource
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
/// 4. Lock-free real-time UMP delivery (`onChannelVoice` / `onEventList`) without `@MainActor` bridging traps.
public final class MIDISession: Sendable {
	public let configuration: MIDISessionConfiguration
	public let client: Client
	public let subscriber: Subscriber?
	public let virtualDestination: Receiver?
	public let virtualSource: Publisher?
	public let status: Property<MIDISessionStatus>

	private let hotPlugToken: (any CancellableToken)?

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

		let destName = "\(configuration.name) In"
		let recv: Receiver? = if configuration.exposeVirtualDestination {
			try? Receiver(
				name: destName,
				as: configuration.midiProtocol,
				client: resolvedClient,
				onEventList: onEventList,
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
				onEventList: onEventList,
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
		hotPlugToken?.cancel()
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

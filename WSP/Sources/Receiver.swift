//
//  Receiver.swift
//  MUTE.WSP — Virtual CoreMIDI Destination Endpoint (e.g. Max/MSP -> App)
//

@preconcurrency import typealias CoreFoundation.CFString
@preconcurrency import CoreMIDI
import Signal
import Synchronization

@usableFromInline
final class ReceiverRouter: Sendable {
	@usableFromInline let relay = Relay<(MIDITimeStamp, MIDIUniversalMessage)>()
	@usableFromInline let activeSubscribers = Atomic<Int>(0)
	@usableFromInline let onEventList: EventListSink?
	@usableFromInline let onChannelVoice: ChannelVoiceSink?

	init(onEventList: EventListSink?, onChannelVoice: ChannelVoiceSink?) {
		self.onEventList = onEventList
		self.onChannelVoice = onChannelVoice
	}
}

private func makeVirtualDestinationBlock(router: ReceiverRouter) -> CoreMIDIReceiveObjCBlock {
	{ eventListPtr, _ in
		router.onEventList?(eventListPtr)
		if let onChannelVoice = router.onChannelVoice {
			UMP.forEachChannelVoiceMessage(in: eventListPtr, onChannelVoice)
		}
		if router.activeSubscribers.load(ordering: .relaxed) > 0 {
			MIDIEventListForEachEvent(eventListPtr, { ctx, ts, msg in
				guard let ctx else { return }
				Unmanaged<Relay<(MIDITimeStamp, MIDIUniversalMessage)>>
					.fromOpaque(ctx)
					.takeUnretainedValue()
					.send((ts, msg))
			}, Unmanaged.passUnretained(router.relay).toOpaque())
		}
	}
}

private func createVirtualDestination(
	clientID: MIDIClientRef,
	name: String,
	version: MIDIProtocolID,
	router: ReceiverRouter
) throws -> MIDIEndpointRef {
	var endpoint: MIDIEndpointRef = 0
	let block = makeVirtualDestinationBlock(router: router)
	let status = MIDIDestinationCreateWithProtocol(clientID, name as CFString, version, &endpoint, block)
	guard status == .zero else {
		throw Error.native(status)
	}
	return endpoint
}

/// Virtual CoreMIDI Destination endpoint visible to external apps such as Max/MSP, Ableton Live, or Logic Pro.
/// Supports both zero-allocation real-time UMP callbacks (`onChannelVoice`, `onEventList`) and reactive `MUCE.Signal` subscriptions.
public final class Receiver: Entity {
	public let id: MIDIEndpointRef
	public let client: Client
	@usableFromInline let router: ReceiverRouter

	public init(
		name: String,
		as version: MIDIProtocolID = ._1_0,
		client: Client = .default,
		onEventList: EventListSink? = nil,
		onChannelVoice: ChannelVoiceSink? = nil
	) throws {
		let router = ReceiverRouter(onEventList: onEventList, onChannelVoice: onChannelVoice)
		self.client = client
		self.router = router
		self.id = try createVirtualDestination(
			clientID: client.id,
			name: name,
			version: version,
			router: router
		)
	}

	deinit {
		if id != .zero {
			MIDIEndpointDispose(id)
		}
	}
}

extension Receiver: Signal {
	public typealias Element = (MIDITimeStamp, MIDIUniversalMessage)
	public typealias Output = (MIDITimeStamp, MIDIUniversalMessage)

	@discardableResult
	public func subscribe(_ yield: @escaping @Sendable ((MIDITimeStamp, MIDIUniversalMessage)) -> Void) -> any CancellableToken {
		_ = router.activeSubscribers.wrappingAdd(1, ordering: .acquiringAndReleasing)
		let token = router.relay.subscribe(yield)
		return SubscriptionToken { [self] in
			withExtendedLifetime(self) {
				token.cancel()
				_ = self.router.activeSubscribers.wrappingSubtract(1, ordering: .acquiringAndReleasing)
			}
		}
	}
}

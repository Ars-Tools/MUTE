//
//  Subscriber.swift
//  MUTE.WSP — Hardware & External CoreMIDI Input Port (with Safe Endpoint Routing & Lock-Free Fast Path)
//

@preconcurrency import typealias CoreFoundation.CFString
@preconcurrency import CoreMIDI
import Signal
import Synchronization

/// Thread-safe endpoint relay registry avoiding dangling `Unmanaged.passUnretained` `connRefCon` pointers.
@usableFromInline
final class SubscriberRouter: Sendable {
	public typealias Output = (MIDITimeStamp, MIDIUniversalMessage)

	private let routes = Mutex<[MIDIEndpointRef: Relay<Output>]>([:])
	@usableFromInline let activeRouteCount = Atomic<Int>(0)
	@usableFromInline let onEventList: EventListSink?
	@usableFromInline let onSourceEventList: (@Sendable (_ list: UnsafePointer<MIDIEventList>, _ sourceEndpoint: MIDIEndpointRef) -> Void)?
	@usableFromInline let onChannelVoice: ChannelVoiceSink?

	init(
		onEventList: EventListSink?,
		onSourceEventList: (@Sendable (_ list: UnsafePointer<MIDIEventList>, _ sourceEndpoint: MIDIEndpointRef) -> Void)? = nil,
		onChannelVoice: ChannelVoiceSink?
	) {
		self.onEventList = onEventList
		self.onSourceEventList = onSourceEventList
		self.onChannelVoice = onChannelVoice
	}

	func relay(for endpoint: MIDIEndpointRef) -> Relay<Output> {
		routes.withLock { map in
			if let existing = map[endpoint] {
				return existing
			}
			let created = Relay<Output>()
			map[endpoint] = created
			_ = activeRouteCount.wrappingAdd(1, ordering: .acquiringAndReleasing)
			return created
		}
	}

	func removeRelayIfUnused(for endpoint: MIDIEndpointRef) {
		routes.withLock { map in
			if let existing = map[endpoint], existing.subscriberCount == 0 {
				map.removeValue(forKey: endpoint)
				_ = activeRouteCount.wrappingSubtract(1, ordering: .acquiringAndReleasing)
			}
		}
	}

	func lookupRelay(for endpoint: MIDIEndpointRef) -> Relay<Output>? {
		routes.withLock { $0[endpoint] }
	}
}

private func makeInputPortBlock(router: SubscriberRouter) -> CoreMIDIReceiveObjCBlock {
	{ eventListPtr, srcConnRefCon in
		let endpoint = MIDIEndpointRef(truncatingIfNeeded: UInt(bitPattern: srcConnRefCon))
		router.onEventList?(eventListPtr)
		router.onSourceEventList?(eventListPtr, endpoint)
		if let onChannelVoice = router.onChannelVoice {
			UMP.forEachChannelVoiceMessage(in: eventListPtr, onChannelVoice)
		}
		if router.activeRouteCount.load(ordering: .relaxed) > 0 {
			if let relay = router.lookupRelay(for: endpoint), relay.subscriberCount > 0 {
				MIDIEventListForEachEvent(eventListPtr, { ctx, ts, msg in
					guard let ctx else { return }
					Unmanaged<Relay<SubscriberRouter.Output>>
						.fromOpaque(ctx)
						.takeUnretainedValue()
						.send((ts, msg))
				}, Unmanaged.passUnretained(relay).toOpaque())
			}
		}
	}
}

private func createCoreMIDIInputPort(
	clientID: MIDIClientRef,
	name: String,
	version: MIDIProtocolID,
	router: SubscriberRouter
) throws -> MIDIPortRef {
	var port: MIDIPortRef = 0
	let block = makeInputPortBlock(router: router)
	let status = MIDIInputPortCreateWithProtocol(clientID, name as CFString, version, &port, block)
	guard status == .zero else {
		throw Error.native(status)
	}
	return port
}

public final class Subscriber: Instance {
	public typealias Output = (MIDITimeStamp, MIDIUniversalMessage)

	public let id: MIDIPortRef
	public let client: Client
	@usableFromInline let router: SubscriberRouter
	private let connectedEndpoints = Mutex<Set<MIDIEndpointRef>>([])

	public init(
		name: String,
		as version: MIDIProtocolID = ._1_0,
		client parent: Client = .default,
		onEventList: EventListSink? = nil,
		onSourceEventList: (@Sendable (_ list: UnsafePointer<MIDIEventList>, _ sourceEndpoint: MIDIEndpointRef) -> Void)? = nil,
		onChannelVoice: ChannelVoiceSink? = nil
	) throws {
		let router = SubscriberRouter(
			onEventList: onEventList,
			onSourceEventList: onSourceEventList,
			onChannelVoice: onChannelVoice
		)
		self.id = try createCoreMIDIInputPort(clientID: parent.id, name: name, version: version, router: router)
		self.client = parent
		self.router = router
	}

	deinit {
		if id != .zero {
			MIDIPortDispose(id)
		}
	}

	/// Connects a specific source endpoint using its integer `MIDIEndpointRef` as `connRefCon` (never an object pointer).
	@discardableResult
	public func connect(source endpoint: MIDIEndpointRef) -> Bool {
		guard endpoint != .zero else { return false }
		return connectedEndpoints.withLock { connected in
			if connected.contains(endpoint) {
				return true
			}
			let refCon = UnsafeMutableRawPointer(bitPattern: UInt(endpoint))
			if MIDIPortConnectSource(id, endpoint, refCon) == .zero {
				connected.insert(endpoint)
				return true
			}
			return false
		}
	}

	/// Disconnects a previously connected source endpoint.
	public func disconnect(source endpoint: MIDIEndpointRef) {
		let wasConnected = connectedEndpoints.withLock { $0.remove(endpoint) != nil }
		if wasConnected {
			MIDIPortDisconnectSource(id, endpoint)
		}
	}

	/// Synchronizes connected sources to all currently available `Client.Source` endpoints, excluding any self-published endpoints.
	@discardableResult
	public func syncAllSources(
		excludingEndpoints excludedIDs: Set<MIDIEndpointRef> = [],
		excludingUniqueIDs excludedUniqueIDs: Set<Int32> = []
	) -> [EntityView] {
		let candidates = Client.Source.filter { view in
			guard view.id != .zero, !excludedIDs.contains(view.id) else { return false }
			if let uid = view.uniqueID, excludedUniqueIDs.contains(uid) { return false }
			return true
		}
		let desiredIDs = Set(candidates.map(\.id))
		connectedEndpoints.withLock { connected in
			for stale in connected.subtracting(desiredIDs) {
				MIDIPortDisconnectSource(id, stale)
				connected.remove(stale)
			}
			for target in desiredIDs where !connected.contains(target) {
				let refCon = UnsafeMutableRawPointer(bitPattern: UInt(target))
				if MIDIPortConnectSource(id, target, refCon) == .zero {
					connected.insert(target)
				}
			}
		}
		let activeSet = connectedEndpoints.withLock { $0 }
		return candidates.filter { activeSet.contains($0.id) }
	}
}

extension Subscriber {
	@usableFromInline
	final class Connection: Signal {
		@usableFromInline typealias Element = Output
		@usableFromInline let subscriber: Subscriber
		@usableFromInline let endpoint: MIDIEndpointRef
		@usableFromInline let rx: Relay<Output>

		@usableFromInline
		init(subscriber: Subscriber, endpoint: MIDIEndpointRef) throws {
			let relay = subscriber.router.relay(for: endpoint)
			guard subscriber.connect(source: endpoint) else {
				subscriber.router.removeRelayIfUnused(for: endpoint)
				throw Error.noEndpoint
			}
			self.subscriber = subscriber
			self.endpoint = endpoint
			self.rx = relay
		}

		deinit {
			subscriber.router.removeRelayIfUnused(for: endpoint)
		}

		@usableFromInline
		@discardableResult
		func subscribe(_ yield: @escaping @Sendable (Output) -> Void) -> any CancellableToken {
			let token = rx.subscribe(yield)
			return SubscriptionToken { [self] in
				withExtendedLifetime(self) {
					token.cancel()
					self.subscriber.router.removeRelayIfUnused(for: self.endpoint)
				}
			}
		}
	}

	public func subscribe(from endpoint: MIDIEndpointRef) throws -> some Source {
		try Connection(subscriber: self, endpoint: endpoint)
	}

	public func subscribe(from displayName: String) throws -> some Source {
		client.Source
			.map {
				$0.first { $0.displayName == displayName }
			}
			.removeDuplicates()
			.switchLatest { [self] entity -> AnySignal<Output> in
				guard let endpoint = entity?.id, let source = try? subscribe(from: endpoint) else {
					return EmptySignal().eraseToAnySignal()
				}
				return source.eraseToAnySignal()
			}
	}
}

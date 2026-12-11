//
//  Subscriber.swift
//  MUTE
//
//  Created by Kota on 7/18/R7.
//
@preconcurrency import typealias CoreFoundation.CFString
import Signal
@preconcurrency import typealias CoreMIDI.MIDIPortRef
@preconcurrency import typealias CoreMIDI.MIDIProtocolID
@preconcurrency import typealias CoreMIDI.MIDITimeStamp
@preconcurrency import typealias CoreMIDI.MIDIUniversalMessage
@preconcurrency import typealias CoreMIDI.MIDIEndpointRef
@preconcurrency import func CoreMIDI.MIDIInputPortCreateWithProtocol
@preconcurrency import func CoreMIDI.MIDIEventListForEachEvent
@preconcurrency import func CoreMIDI.MIDIPortConnectSource
@preconcurrency import func CoreMIDI.MIDIPortDisconnectSource
@preconcurrency import func CoreMIDI.MIDIPortDispose
public final class Subscriber: Instance {
	public let id: MIDIPortRef
	public let client: Client
	@inlinable
	public init(name: String, as version: MIDIProtocolID, client parent: Client = .default) throws {
		id = try withUnsafePointer(to: 0 as MIDIPortRef) {
			let status = MIDIInputPortCreateWithProtocol(parent.id, name as CFString, version, .init(mutating: $0)) {
				MIDIEventListForEachEvent($0, {
					guard let target = $0 else { return }
					Unmanaged<Relay<(MIDITimeStamp, MIDIUniversalMessage)>>
						.fromOpaque(target)
						.takeUnretainedValue()
						.send(($1, $2))
				}, $1)
			}
			return switch status {
			case.zero:
				$0.pointee
			case let status:
				throw Error.native(status)
			}
		}
		client = parent
	}
	deinit {
		MIDIPortDispose(id)
	}
}
extension Subscriber {
	public typealias Output = (MIDITimeStamp, MIDIUniversalMessage)
	@usableFromInline
	final class Connection: Signal {
		@usableFromInline typealias Element = Output
		@usableFromInline let subscriber: Subscriber
		@usableFromInline let endpoint: MIDIEndpointRef
		@usableFromInline let rx: Relay<Output>
		@usableFromInline
		init(subscriber: Subscriber, endpoint: MIDIEndpointRef) throws {
			let relay = Relay<Output>()
			switch MIDIPortConnectSource(subscriber.id, endpoint, Unmanaged.passUnretained(relay).toOpaque()) {
			case.zero:
				self.subscriber = subscriber
				self.endpoint = endpoint
				self.rx = relay
			case let status:
				throw Error.native(status)
			}
		}
		deinit {
			MIDIPortDisconnectSource(subscriber.id, endpoint)
		}
		@usableFromInline
		@discardableResult
		func subscribe(_ yield: @escaping @Sendable (Output) -> Void) -> any CancellableToken {
			let token = rx.subscribe(yield)
			return SubscriptionToken { [self] in
				withExtendedLifetime(self) {
					token.cancel()
				}
			}
		}
	}
	public func subscribe(from endpoint: MIDIEndpointRef) throws -> some Source {
		try Connection(subscriber: self, endpoint: endpoint)
	}
}
extension Subscriber {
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

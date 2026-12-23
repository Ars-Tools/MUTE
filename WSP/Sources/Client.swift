//
//  Client.swift
//  MUTE.WSP — CoreMIDI Client & Hot-Plug Endpoint Discovery
//

@preconcurrency import CoreMIDI
import class Foundation.ProcessInfo
import Signal

private func makeClientNotifyBlock(relay: Relay<Client.Notification>) -> CoreMIDINotifyObjCBlock {
	{ notification in
		switch notification.pointee.messageID {
		case .msgIOError:
			notification.withMemoryRebound(to: MIDIIOErrorNotification.self, capacity: 1) { ptr in
				relay.send(.ioError(device: ptr.pointee.driverDevice, status: ptr.pointee.errorCode))
			}
		case .msgObjectAdded:
			notification.withMemoryRebound(to: MIDIObjectAddRemoveNotification.self, capacity: 1) { ptr in
				relay.send(.add(
					parentType: ptr.pointee.parentType,
					parent: ptr.pointee.parent,
					childType: ptr.pointee.childType,
					child: ptr.pointee.child
				))
			}
		case .msgObjectRemoved:
			notification.withMemoryRebound(to: MIDIObjectAddRemoveNotification.self, capacity: 1) { ptr in
				relay.send(.remove(
					parentType: ptr.pointee.parentType,
					parent: ptr.pointee.parent,
					childType: ptr.pointee.childType,
					child: ptr.pointee.child
				))
			}
		case .msgPropertyChanged:
			notification.withMemoryRebound(to: MIDIObjectPropertyChangeNotification.self, capacity: 1) { ptr in
				relay.send(.property(
					type: ptr.pointee.objectType,
					object: ptr.pointee.object,
					property: ptr.pointee.propertyName.takeUnretainedValue() as String
				))
			}
		case .msgSetupChanged:
			relay.send(.setupChanged)
		case .msgSerialPortOwnerChanged:
			relay.send(.serialPortOwnerChanged)
		case .msgThruConnectionsChanged:
			relay.send(.thruConnectionsChanged)
		@unknown default:
			break
		}
	}
}

private func createCoreMIDIClient(name: String, relay: Relay<Client.Notification>) throws -> MIDIClientRef {
	var outClient: MIDIClientRef = 0
	let block = makeClientNotifyBlock(relay: relay)
	let status = MIDIClientCreateWithBlock(name as CFString, &outClient, block)
	guard status == .zero else {
		throw Error.native(status)
	}
	return outClient
}

public final class Client: Entity {
	public typealias Element = Notification
	public typealias Output = Notification

	public enum Notification: Sendable, Equatable {
		case ioError(device: MIDIDeviceRef, status: OSStatus)
		case add(parentType: MIDIObjectType, parent: MIDIObjectRef, childType: MIDIObjectType, child: MIDIObjectRef)
		case remove(parentType: MIDIObjectType, parent: MIDIObjectRef, childType: MIDIObjectType, child: MIDIObjectRef)
		case property(type: MIDIObjectType, object: MIDIObjectRef, property: String)
		case setupChanged
		case serialPortOwnerChanged
		case thruConnectionsChanged
	}

	public let id: MIDIClientRef
	@usableFromInline let tx: Relay<Notification>

	public init(name: String) throws {
		let rx = Relay<Notification>()
		self.id = try createCoreMIDIClient(name: name, relay: rx)
		self.tx = rx
	}

	deinit {
		if id != .zero {
			MIDIClientDispose(id)
		}
	}
}

extension Client: Signal {
	@inlinable
	@discardableResult
	public func subscribe(_ yield: @escaping @Sendable (Notification) -> Void) -> any CancellableToken {
		let token = tx.subscribe(yield)
		return SubscriptionToken { [self] in
			withExtendedLifetime(self) {
				token.cancel()
			}
		}
	}
}

extension Client {
	@inlinable
	public static var Source: [EntityView] {
		let count = MIDIGetNumberOfSources()
		guard count > 0 else { return [] }
		return (0..<count).compactMap { idx in
			let ref = MIDIGetSource(idx)
			return ref != .zero ? EntityView(rawValue: ref) : nil
		}
	}

	public var Source: some Signal<Set<EntityView>> {
		JustSignal(Notification.setupChanged).merge(with: self).scan(Set<EntityView>()) { current, note in
			switch note {
			case .add(_, _, .source, let idx), .add(_, _, .externalSource, let idx):
				idx != .zero ? current.union(CollectionOfOne(EntityView(rawValue: idx))) : current
			case .remove(_, _, .source, let idx), .remove(_, _, .externalSource, let idx):
				current.subtracting(CollectionOfOne(EntityView(rawValue: idx)))
			case .setupChanged:
				Set(Self.Source)
			default:
				current
			}
		}
	}

	@inlinable
	public static var Target: [EntityView] {
		let count = MIDIGetNumberOfDestinations()
		guard count > 0 else { return [] }
		return (0..<count).compactMap { idx in
			let ref = MIDIGetDestination(idx)
			return ref != .zero ? EntityView(rawValue: ref) : nil
		}
	}

	public var Target: some Signal<Set<EntityView>> {
		JustSignal(Notification.setupChanged).merge(with: self).scan(Set<EntityView>()) { current, note in
			switch note {
			case .add(_, _, .destination, let idx), .add(_, _, .externalDestination, let idx):
				idx != .zero ? current.union(CollectionOfOne(EntityView(rawValue: idx))) : current
			case .remove(_, _, .destination, let idx), .remove(_, _, .externalDestination, let idx):
				current.subtracting(CollectionOfOne(EntityView(rawValue: idx)))
			case .setupChanged:
				Set(Self.Target)
			default:
				current
			}
		}
	}
}

extension ProcessInfo {
	@usableFromInline
	var processDescription: String {
		"\(processName)(\(processIdentifier))"
	}
}

extension Client {
	public static let `default`: Client = {
		if let created = try? Client(name: ProcessInfo.processInfo.processDescription) {
			return created
		}
		return try! Client(name: "MUTE")
	}()
}

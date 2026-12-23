//
//  Publisher.swift
//  MUTE.WSP — Virtual CoreMIDI Source Endpoint (e.g. App -> Max/MSP)
//

@preconcurrency import typealias CoreFoundation.CFString
@preconcurrency import CoreMIDI

/// Virtual CoreMIDI Source endpoint visible to external apps such as Max/MSP (`notein` / `midiin`), DAWs, and Thru bridges.
public final class Publisher: Entity {
	public let id: MIDIEndpointRef
	public let client: Client
	public let version: MIDIProtocolID

	public init(name: String, as version: MIDIProtocolID = ._1_0, client: Client = .default) throws {
		var endpoint: MIDIEndpointRef = 0
		let status = MIDISourceCreateWithProtocol(client.id, name as CFString, version, &endpoint)
		guard status == .zero else {
			throw Error.native(status)
		}
		self.id = endpoint
		self.client = client
		self.version = version
	}

	deinit {
		if id != .zero {
			MIDIEndpointDispose(id)
		}
	}
}

extension Publisher {
	/// Publishes an existing `MIDIEventList` directly to all connected external receivers.
	@inlinable
	public func publish(eventList: UnsafePointer<MIDIEventList>) throws {
		let status = MIDIReceivedEventList(id, eventList)
		if status != .zero {
			throw Error.native(status)
		}
	}

	/// Publishes a payload conforming to `WSP.Payload`.
	@inlinable
	public func publish(msg: some Payload) throws {
		try msg.withUnsafeEventListPointer(publish(eventList:))
	}

	/// Publishes raw 32-bit UMP words using stack-only temporary storage (zero heap allocation).
	@inlinable
	public func publishUMPWords(
		_ words: UnsafeBufferPointer<UInt32>,
		as protocolID: MIDIProtocolID? = nil,
		at timestamp: MIDITimeStamp = 0
	) throws {
		guard let base = words.baseAddress, !words.isEmpty else { return }
		let proto = protocolID ?? version
		try withUnsafeTemporaryAllocation(byteCount: MemoryLayout<MIDIEventList>.size + 64, alignment: MemoryLayout<MIDIEventList>.alignment) { scratch in
			let list = scratch.baseAddress.unsafelyUnwrapped.assumingMemoryBound(to: MIDIEventList.self)
			let pkt = MIDIEventListInit(list, proto)
			let next = MIDIEventListAdd(list, scratch.count, pkt, timestamp, words.count, base)
			guard Int(bitPattern: next) != 0 else { return }
			try publish(eventList: UnsafePointer(list))
		}
	}

	/// Publishes a 1-word MIDI 1.0 Channel Voice UMP (`messageType == 0x2`) with zero heap allocation.
	@inlinable
	public func publishChannelVoice1(word0: UInt32, at timestamp: MIDITimeStamp = 0) throws {
		try withUnsafePointer(to: word0) { ptr in
			try publishUMPWords(UnsafeBufferPointer(start: ptr, count: 1), as: ._1_0, at: timestamp)
		}
	}

	/// Publishes a 2-word MIDI 2.0 Channel Voice UMP (`messageType == 0x4`) with zero heap allocation.
	@inlinable
	public func publishChannelVoice2(word0: UInt32, word1: UInt32, at timestamp: MIDITimeStamp = 0) throws {
		let pair: (UInt32, UInt32) = (word0, word1)
		try withUnsafeBytes(of: pair) { raw in
			let buf = raw.assumingMemoryBound(to: UInt32.self)
			try publishUMPWords(buf, as: ._2_0, at: timestamp)
		}
	}

	@inlinable
	public func publish<T: MSG>(msg: some Collection<(MIDITimeStamp, T)>, as version: MIDIProtocolID) throws {
		try msg.withUnsafeMIDIEventList(as: version, publish(msg:))
	}
}

extension Publisher: Processor {
	public var `protocol`: MIDIProtocolID {
		EntityView(rawValue: id).protocol ?? version
	}

	public func process(msg: some Payload) throws {
		try publish(msg: msg)
	}
}

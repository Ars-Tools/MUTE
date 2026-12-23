//
//  MIDICI+RenderBridge.swift
//  MUTE.WSP — Lock-Free, Zero-Allocation Real-Time SPSC MIDI-CI Bridge for AUv3 Render Blocks
//

@preconcurrency import CoreMIDI
import Dispatch
import Foundation
import Synchronization

/// Fixed-capacity Single-Producer Single-Consumer byte ring buffer for wait-free real-time MIDI SysEx handoff.
@usableFromInline
final class MIDICISPSCRing: @unchecked Sendable {
	private let capacity: UInt32
	private let mask: UInt32
	private let storage: UnsafeMutablePointer<UInt8>
	@usableFromInline let writePos = Atomic<UInt32>(0)
	@usableFromInline let readPos = Atomic<UInt32>(0)

	init(capacityPowerOfTwo: UInt32) {
		precondition(capacityPowerOfTwo >= 256 && (capacityPowerOfTwo & (capacityPowerOfTwo - 1)) == 0)
		self.capacity = capacityPowerOfTwo
		self.mask = capacityPowerOfTwo - 1
		self.storage = .allocate(capacity: Int(capacityPowerOfTwo))
		self.storage.initialize(repeating: 0, count: Int(capacityPowerOfTwo))
	}

	deinit {
		storage.deallocate()
	}

	@inlinable
	@inline(__always)
	var isEmpty: Bool {
		writePos.load(ordering: .acquiring) == readPos.load(ordering: .relaxed)
	}

	func writeRecord(tag: UInt8, group: UInt8, payload: UnsafeBufferPointer<UInt8>) -> Bool {
		let len = payload.count
		guard len <= 0xFFFF else { return false }
		let needed = UInt32(4 + len)
		let w = writePos.load(ordering: .relaxed)
		let r = readPos.load(ordering: .acquiring)
		guard capacity - (w &- r) >= needed else { return false }

		storage[Int(w & mask)] = tag
		storage[Int((w &+ 1) & mask)] = group
		storage[Int((w &+ 2) & mask)] = UInt8(len & 0xFF)
		storage[Int((w &+ 3) & mask)] = UInt8((len >> 8) & 0xFF)
		var cur = w &+ 4
		for i in 0..<len {
			storage[Int(cur & mask)] = payload[i]
			cur &+= 1
		}
		writePos.store(cur, ordering: .releasing)
		return true
	}

	func readNextRecord(into scratch: UnsafeMutablePointer<UInt8>, maxScratch: Int) -> (tag: UInt8, group: UInt8, length: Int)? {
		let r = readPos.load(ordering: .relaxed)
		let w = writePos.load(ordering: .acquiring)
		let avail = w &- r
		guard avail >= 4 else { return nil }

		let tag = storage[Int(r & mask)]
		let group = storage[Int((r &+ 1) & mask)]
		let lo = Int(storage[Int((r &+ 2) & mask)])
		let hi = Int(storage[Int((r &+ 3) & mask)])
		let len = lo | (hi << 8)
		guard avail >= UInt32(4 + len) else { return nil }

		var cur = r &+ 4
		let copyLen = min(len, maxScratch)
		for i in 0..<copyLen {
			scratch[i] = storage[Int(cur & mask)]
			cur &+= 1
		}
		if len > copyLen {
			cur &+= UInt32(len - copyLen)
		}
		readPos.store(cur, ordering: .releasing)
		return len <= maxScratch ? (tag, group, copyLen) : nil
	}
}

/// Reusable real-time AUv3 <-> `MIDICIPropertyResponder` bridge.
/// - Audio render thread pushes incoming UMP Type `0x3` or MIDI 1.0 `.midiSysEx` packets with zero allocations and zero locks,
///   and flushes completed MIDI-CI reply payloads out via pre-allocated RT scratch buffers.
/// - Background serial worker queue runs JSON encoding/decoding and `MIDICIPropertyResponder` state transitions.
public final class MIDICIRenderBridge: @unchecked Sendable {
	private static let tagUMP64: UInt8 = 1
	private static let tagMIDI1: UInt8 = 2
	private static let tagPayload: UInt8 = 3
	private static let maxRTMessageBytes = 4_096

	public let responder: MIDICIPropertyResponder

	private let inboundRing = MIDICISPSCRing(capacityPowerOfTwo: 16_384)
	private let outboundRing = MIDICISPSCRing(capacityPowerOfTwo: 65_536)
	// Producer lock ONLY on background side (serializes worker queue + spontaneous `updateControllers` notifications).
	private let outboundWriteLock = Mutex<Void>(())

	private let workerQueue = DispatchQueue(label: "ars.mute.wsp.midici.worker", qos: .userInitiated)
	private let wakeupSource: DispatchSourceUserDataAdd
	private var workerReassembler = MIDICISysExReassembler()
	private let workerScratch: UnsafeMutablePointer<UInt8>

	// Render-thread owned scratch storage (never touched outside render thread).
	private let rtPayloadScratch: UnsafeMutablePointer<UInt8>
	private let rtMIDI1Scratch: UnsafeMutablePointer<UInt8>
	private let rtWordsScratch: UnsafeMutablePointer<UInt32>
	private let rtEventListRaw: UnsafeMutableRawPointer
	private let rtEventListByteSize: Int

	public init(responder: MIDICIPropertyResponder) {
		self.responder = responder
		self.workerScratch = .allocate(capacity: Self.maxRTMessageBytes)
		self.workerScratch.initialize(repeating: 0, count: Self.maxRTMessageBytes)

		self.rtPayloadScratch = .allocate(capacity: Self.maxRTMessageBytes)
		self.rtPayloadScratch.initialize(repeating: 0, count: Self.maxRTMessageBytes)
		self.rtMIDI1Scratch = .allocate(capacity: Self.maxRTMessageBytes + 2)
		self.rtMIDI1Scratch.initialize(repeating: 0, count: Self.maxRTMessageBytes + 2)

		let maxWords = ((Self.maxRTMessageBytes + 5) / 6) * 2
		self.rtWordsScratch = .allocate(capacity: maxWords)
		self.rtWordsScratch.initialize(repeating: 0, count: maxWords)

		let maxPackets = (maxWords / 60) + 2
		let listBytes = MemoryLayout<MIDIEventList>.size + maxPackets * MemoryLayout<MIDIEventPacket>.stride
		self.rtEventListByteSize = listBytes
		self.rtEventListRaw = .allocate(byteCount: listBytes, alignment: MemoryLayout<MIDIEventList>.alignment)
		self.rtEventListRaw.initializeMemory(as: UInt8.self, repeating: 0, count: listBytes)

		let source = DispatchSource.makeUserDataAddSource(queue: workerQueue)
		self.wakeupSource = source

		source.setEventHandler { [weak self] in
			self?.drainInboundOnWorker()
		}
		source.resume()

		responder.setNotificationSink { [weak self] group, payload in
			self?.enqueueOutboundPayloadFromNonRT(group: group, payload: payload)
		}
	}

	deinit {
		responder.setNotificationSink(nil)
		wakeupSource.cancel()
		rtEventListRaw.deallocate()
		rtWordsScratch.deallocate()
		rtMIDI1Scratch.deallocate()
		rtPayloadScratch.deallocate()
		workerScratch.deallocate()
	}

	private func enqueueOutboundPayloadFromNonRT(group: UInt8, payload: [UInt8]) {
		outboundWriteLock.withLock { _ in
			payload.withUnsafeBufferPointer { buf in
				_ = outboundRing.writeRecord(tag: Self.tagPayload, group: group & 0x0F, payload: buf)
			}
		}
	}

	private func drainInboundOnWorker() {
		while let rec = inboundRing.readNextRecord(into: workerScratch, maxScratch: Self.maxRTMessageBytes) {
			if rec.tag == Self.tagUMP64 && rec.length == 8 {
				let w0 = (UInt32(workerScratch[0]) << 24)
					| (UInt32(workerScratch[1]) << 16)
					| (UInt32(workerScratch[2]) << 8)
					| UInt32(workerScratch[3])
				let w1 = (UInt32(workerScratch[4]) << 24)
					| (UInt32(workerScratch[5]) << 16)
					| (UInt32(workerScratch[6]) << 8)
					| UInt32(workerScratch[7])
				workerReassembler.feedUMP64(word0: w0, word1: w1) { [self] group, payload in
					let replies = responder.handleSysEx(payload, group: group)
					for reply in replies {
						enqueueOutboundPayloadFromNonRT(group: group, payload: reply)
					}
				}
			} else if rec.tag == Self.tagMIDI1 && rec.length > 0 {
				let buf = UnsafeBufferPointer(start: UnsafePointer(workerScratch), count: rec.length)
				workerReassembler.feedMIDI1Bytes(buf, group: rec.group) { [self] group, payload in
					let replies = responder.handleSysEx(payload, group: group)
					for reply in replies {
						enqueueOutboundPayloadFromNonRT(group: group, payload: reply)
					}
				}
			}
		}
	}

	/// Synchronously drains all queued inbound MIDI-CI packets on `workerQueue` (useful for deterministic unit testing).
	public func flushPendingSynchronously() {
		workerQueue.sync {
			drainInboundOnWorker()
		}
	}

	// MARK: - Real-Time Render Thread Entry Points (Zero Allocation, Zero Locks)

	/// Enqueues a single 2-word UMP Type `0x3` (`SysEx7`) packet from the real-time render thread.
	@inline(__always)
	public func enqueueUMP64FromRenderThread(word0: UInt32, word1: UInt32) {
		guard (word0 >> 28) == 0x3 else { return }
		let raw: (UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8) = (
			UInt8((word0 >> 24) & 0xFF),
			UInt8((word0 >> 16) & 0xFF),
			UInt8((word0 >> 8) & 0xFF),
			UInt8(word0 & 0xFF),
			UInt8((word1 >> 24) & 0xFF),
			UInt8((word1 >> 16) & 0xFF),
			UInt8((word1 >> 8) & 0xFF),
			UInt8(word1 & 0xFF)
		)
		let wrote = withUnsafeBytes(of: raw) { bytes in
			inboundRing.writeRecord(
				tag: Self.tagUMP64,
				group: UInt8((word0 >> 24) & 0x0F),
				payload: bytes.bindMemory(to: UInt8.self)
			)
		}
		if wrote {
			wakeupSource.add(data: 1)
		}
	}

	/// Enqueues raw MIDI 1.0 `.midiSysEx` bytes from the real-time render thread.
	@inline(__always)
	public func enqueueMIDI1SysExFromRenderThread(bytes: UnsafePointer<UInt8>, length: Int, cable: UInt8 = 0) {
		guard length > 0 else { return }
		let buf = UnsafeBufferPointer(start: bytes, count: min(length, Self.maxRTMessageBytes))
		if inboundRing.writeRecord(tag: Self.tagMIDI1, group: cable & 0x0F, payload: buf) {
			wakeupSource.add(data: 1)
		}
	}

	/// True when completed MIDI-CI replies or subscription notifications are waiting to be emitted on the render thread.
	@inline(__always)
	public var hasOutboundMessagesOnRenderThread: Bool {
		!outboundRing.isEmpty
	}

	/// Drains outbound MIDI-CI replies on the real-time render thread using pre-allocated scratch buffers,
	/// preferring `sendEventList` (`MIDIOutputEventListBlock`) when present and falling back to `sendMIDI1` (`MIDIOutputEventBlock`).
	public func flushOutboundOnRenderThread(
		protocolID: MIDIProtocolID = ._1_0,
		sendEventList: ((_ cable: UInt8, _ list: UnsafePointer<MIDIEventList>) -> Void)?,
		sendMIDI1: ((_ cable: UInt8, _ bytes: UnsafePointer<UInt8>, _ length: Int) -> Void)?
	) {
		guard !outboundRing.isEmpty else { return }
		while let rec = outboundRing.readNextRecord(into: rtPayloadScratch, maxScratch: Self.maxRTMessageBytes) {
			guard rec.tag == Self.tagPayload, rec.length > 0 else { continue }
			if let sendEventList {
				let wordCount = Self.packSysEx7IntoPreallocatedWords(
					group: rec.group & 0x0F,
					payload: UnsafePointer(rtPayloadScratch),
					length: rec.length,
					wordsOut: rtWordsScratch
				)
				if let listPtr = Self.fillPreallocatedEventList(
					rawStorage: rtEventListRaw,
					storageBytes: rtEventListByteSize,
					words: UnsafePointer(rtWordsScratch),
					wordCount: wordCount,
					protocolID: protocolID
				) {
					sendEventList(rec.group & 0x0F, listPtr)
				}
			} else if let sendMIDI1 {
				rtMIDI1Scratch[0] = 0xF0
				for i in 0..<rec.length {
					rtMIDI1Scratch[1 + i] = rtPayloadScratch[i] & 0x7F
				}
				rtMIDI1Scratch[1 + rec.length] = 0xF7
				sendMIDI1(rec.group & 0x0F, UnsafePointer(rtMIDI1Scratch), rec.length + 2)
			}
		}
	}

	private static func packSysEx7IntoPreallocatedWords(
		group: UInt8,
		payload: UnsafePointer<UInt8>,
		length: Int,
		wordsOut: UnsafeMutablePointer<UInt32>
	) -> Int {
		if length <= 6 {
			let msg = MIDI1UPSysExArray(
				group,
				UInt8(MIDISysExStatus.complete.rawValue),
				payload,
				payload.advanced(by: length)
			)
			wordsOut[0] = msg.word0
			wordsOut[1] = msg.word1
			return 2
		}
		var outIdx = 0
		var offset = 0
		var chunkIndex = 0
		while offset < length {
			let take = min(6, length - offset)
			let status: MIDISysExStatus = if chunkIndex == 0 {
				.start
			} else if offset + take >= length {
				.end
			} else {
				.continue
			}
			let msg = MIDI1UPSysExArray(
				group,
				UInt8(status.rawValue),
				payload.advanced(by: offset),
				payload.advanced(by: offset + take)
			)
			wordsOut[outIdx] = msg.word0
			wordsOut[outIdx + 1] = msg.word1
			outIdx += 2
			offset += take
			chunkIndex += 1
		}
		return outIdx
	}

	private static func fillPreallocatedEventList(
		rawStorage: UnsafeMutableRawPointer,
		storageBytes: Int,
		words: UnsafePointer<UInt32>,
		wordCount: Int,
		protocolID: MIDIProtocolID
	) -> UnsafePointer<MIDIEventList>? {
		guard wordCount > 0 else { return nil }
		let list = rawStorage.assumingMemoryBound(to: MIDIEventList.self)
		var pkt = MIDIEventListInit(list, protocolID)
		var index = 0
		while index < wordCount {
			let slice = min(64, wordCount - index)
			pkt = MIDIEventListAdd(list, storageBytes, pkt, 0, slice, words.advanced(by: index))
			if Int(bitPattern: pkt) == 0 { return nil }
			index += slice
		}
		return UnsafePointer(list)
	}
}

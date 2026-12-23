//
//  MIDICI+Framing.swift
//  MUTE.WSP — MIDI-CI Universal SysEx7 / UMP Packetization, Reassembly, ASCII-JSON & Mcoded7
//

@preconcurrency import CoreMIDI
import Foundation

/// Low-level framing utilities for MIDI Capability Inquiry (`M2-104-UM` / `M2-103-UM`) built on CoreMIDI UMP helpers.
public enum MIDICIFraming {
	public static let universalNonRealtimeID: UInt8 = 0x7E
	public static let midiCISubID1: UInt8 = 0x0D
	public static let broadcastMUID: MIDICIMUID = kMIDIUInteger28Max // 0x0FFF_FFFF

	@inlinable
	@inline(__always)
	public static func readUInt14(_ bytes: UnsafeBufferPointer<UInt8>, at offset: Int) -> UInt16 {
		guard offset + 1 < bytes.count else { return 0 }
		return UInt16(bytes[offset] & 0x7F) | (UInt16(bytes[offset + 1] & 0x7F) << 7)
	}

	@inlinable
	@inline(__always)
	public static func writeUInt14(_ value: UInt16, into out: inout [UInt8]) {
		out.append(UInt8(value & 0x7F))
		out.append(UInt8((value >> 7) & 0x7F))
	}

	@inlinable
	@inline(__always)
	public static func readUInt28(_ bytes: UnsafeBufferPointer<UInt8>, at offset: Int) -> MIDICIMUID {
		guard offset + 3 < bytes.count else { return 0 }
		return MIDICIMUID(bytes[offset] & 0x7F)
			| (MIDICIMUID(bytes[offset + 1] & 0x7F) << 7)
			| (MIDICIMUID(bytes[offset + 2] & 0x7F) << 14)
			| (MIDICIMUID(bytes[offset + 3] & 0x7F) << 21)
	}

	@inlinable
	@inline(__always)
	public static func writeUInt28(_ value: MIDICIMUID, into out: inout [UInt8]) {
		out.append(UInt8(value & 0x7F))
		out.append(UInt8((value >> 7) & 0x7F))
		out.append(UInt8((value >> 14) & 0x7F))
		out.append(UInt8((value >> 21) & 0x7F))
	}

	/// Generates a valid random 28-bit MUID (`0x0000_0001 .. 0x0FFF_FFFE`, excluding `0x0FFF_FFFF` broadcast).
	public static func randomMUID() -> MIDICIMUID {
		MIDICIMUID.random(in: 1..<(broadcastMUID))
	}

	/// Packs a SysEx7 payload (without `0xF0` / `0xF7` framing bytes) into 64-bit UMP Type `0x3` words using CoreMIDI's `MIDI1UPSysExArray`.
	public static func packSysEx7UMPWords(group: UInt8 = 0, payload: UnsafeBufferPointer<UInt8>) -> [UInt32] {
		guard let base = payload.baseAddress, !payload.isEmpty else {
			let msg = MIDI1UPSysEx(group & 0x0F, UInt8(MIDISysExStatus.complete.rawValue), 0, 0, 0, 0, 0, 0, 0)
			return [msg.word0, msg.word1]
		}
		let total = payload.count
		if total <= 6 {
			let msg = MIDI1UPSysExArray(
				group & 0x0F,
				UInt8(MIDISysExStatus.complete.rawValue),
				base,
				base.advanced(by: total)
			)
			return [msg.word0, msg.word1]
		}
		let chunkCount = (total + 5) / 6
		var words: [UInt32] = []
		words.reserveCapacity(chunkCount * 2)
		var offset = 0
		var chunkIndex = 0
		while offset < total {
			let take = min(6, total - offset)
			let status: MIDISysExStatus = if chunkIndex == 0 {
				.start
			} else if offset + take >= total {
				.end
			} else {
				.continue
			}
			let msg = MIDI1UPSysExArray(
				group & 0x0F,
				UInt8(status.rawValue),
				base.advanced(by: offset),
				base.advanced(by: offset + take)
			)
			words.append(msg.word0)
			words.append(msg.word1)
			offset += take
			chunkIndex += 1
		}
		return words
	}

	@inlinable
	public static func packSysEx7UMPWords(group: UInt8 = 0, payload: [UInt8]) -> [UInt32] {
		payload.withUnsafeBufferPointer { packSysEx7UMPWords(group: group, payload: $0) }
	}

	/// Wraps a SysEx7 payload (`0x7E ...`) with `0xF0` and `0xF7` for MIDI 1.0 raw byte streams.
	public static func wrapMIDI1SysEx(payload: [UInt8]) -> [UInt8] {
		var framed: [UInt8] = []
		framed.reserveCapacity(payload.count + 2)
		framed.append(0xF0)
		for b in payload {
			framed.append(b & 0x7F)
		}
		framed.append(0xF7)
		return framed
	}

	/// Builds a CoreMIDI `MIDIEventList` from arbitrary-length UMP words, slicing at CoreMIDI's 64-word `MIDIEventPacket` boundary
	/// while respecting `2`-word / `4`-word UMP boundaries so large SysEx7 payloads never fail `MIDIEventListAdd`.
	@inlinable
	public static func withMIDIEventList<R>(
		words: UnsafeBufferPointer<UInt32>,
		protocolID: MIDIProtocolID = ._1_0,
		timestamp: MIDITimeStamp = 0,
		_ body: (UnsafePointer<MIDIEventList>) throws -> R
	) rethrows -> R? {
		guard let base = words.baseAddress, !words.isEmpty else { return nil }
		let maxPacketCount = (words.count / 60) + 2
		let byteCapacity = MemoryLayout<MIDIEventList>.size + maxPacketCount * MemoryLayout<MIDIEventPacket>.stride
		return try withUnsafeTemporaryAllocation(
			byteCount: byteCapacity,
			alignment: MemoryLayout<MIDIEventList>.alignment
		) { scratch in
			let list = scratch.baseAddress.unsafelyUnwrapped.assumingMemoryBound(to: MIDIEventList.self)
			var pkt = MIDIEventListInit(list, protocolID)
			var index = 0
			while index < words.count {
				var sliceEnd = index
				while sliceEnd < words.count {
					let step = UMP.wordCount(messageType: base[sliceEnd] >> 28)
					if sliceEnd + step > words.count { break }
					if (sliceEnd - index) + step > 64 { break }
					sliceEnd += step
				}
				if sliceEnd == index { break }
				pkt = MIDIEventListAdd(
					list,
					scratch.count,
					pkt,
					timestamp,
					sliceEnd - index,
					base.advanced(by: index)
				)
				if Int(bitPattern: pkt) == 0 { return nil }
				index = sliceEnd
			}
			return try body(UnsafePointer(list))
		}
	}

	/// Escapes non-ASCII Unicode scalars (`>= 0x80`) in UTF-8 JSON into standard `\uXXXX` sequences (`M2-104-UM` §5.10.4)
	/// so every transmitted byte in `"ASCII"` Property Exchange mode is strictly `< 0x80`.
	public static func encodeJSONDataToASCII7(_ data: Data) -> [UInt8] {
		let fastCheck = data.withUnsafeBytes { raw -> Bool in
			for b in raw where b >= 0x80 { return false }
			return true
		}
		if fastCheck {
			return Array(data)
		}
		guard let str = String(data: data, encoding: .utf8) else {
			return data.map { $0 & 0x7F }
		}
		var out: [UInt8] = []
		out.reserveCapacity(data.count + 16)
		let hex: [UInt8] = Array("0123456789abcdef".utf8)
		for scalar in str.unicodeScalars {
			if scalar.value < 0x80 {
				out.append(UInt8(scalar.value))
			} else {
				for u16 in String(scalar).utf16 {
					out.append(0x5C) // '\'
					out.append(0x75) // 'u'
					out.append(hex[Int((u16 >> 12) & 0xF)])
					out.append(hex[Int((u16 >> 8) & 0xF)])
					out.append(hex[Int((u16 >> 4) & 0xF)])
					out.append(hex[Int(u16 & 0xF)])
				}
			}
		}
		return out
	}
}

/// MIDI-CI `Mcoded7` 7-of-8 binary codec (`M2-103-UM` Appendix B).
public enum MIDICIMcoded7 {
	public static func encode(_ source: [UInt8]) -> [UInt8] {
		guard !source.isEmpty else { return [] }
		var out: [UInt8] = []
		out.reserveCapacity(((source.count + 6) / 7) * 8)
		var index = 0
		while index < source.count {
			let count = min(7, source.count - index)
			var msbByte: UInt8 = 0
			for i in 0..<count {
				let b = source[index + i]
				msbByte |= ((b >> 7) & 0x01) << UInt8(6 - i)
			}
			out.append(msbByte)
			for i in 0..<count {
				out.append(source[index + i] & 0x7F)
			}
			index += count
		}
		return out
	}

	public static func decode(_ encoded: ArraySlice<UInt8>) -> [UInt8] {
		guard !encoded.isEmpty else { return [] }
		var out: [UInt8] = []
		out.reserveCapacity((encoded.count * 7) / 8 + 1)
		var idx = encoded.startIndex
		while idx < encoded.endIndex {
			let msbs = encoded[idx] & 0x7F
			idx += 1
			var pos = 0
			while pos < 7 && idx < encoded.endIndex {
				let top = ((msbs >> UInt8(6 - pos)) & 0x01) << 7
				out.append((encoded[idx] & 0x7F) | top)
				idx += 1
				pos += 1
			}
		}
		return out
	}
}

/// Stateful SysEx7 stream reassembler for both UMP Type `0x3` (`MIDIMessage_64`) and MIDI 1.0 `0xF0 ... 0xF7` streams.
public struct MIDICISysExReassembler: Sendable {
	public static let maxPayloadBytes = 16_384

	private var groupBuffers: [[UInt8]] = Array(repeating: [], count: 16)
	private var groupActive: [Bool] = Array(repeating: false, count: 16)
	private var midi1Buffer: [UInt8] = []
	private var midi1Active: Bool = false

	public init() {}

	@inline(__always)
	private static func isMIDICIPayload(_ payload: [UInt8]) -> Bool {
		payload.count >= 13
			&& payload[0] == MIDICIFraming.universalNonRealtimeID
			&& payload[2] == MIDICIFraming.midiCISubID1
	}

	/// Feeds a single 2-word UMP Type `0x3` (`kMIDIMessageTypeSysEx`) packet.
	public mutating func feedUMP64(
		word0: UInt32,
		word1: UInt32,
		onMIDICI: (_ group: UInt8, _ payload: [UInt8]) -> Void
	) {
		guard (word0 >> 28) == 0x3 else { return }
		let group = Int((word0 >> 24) & 0x0F)
		let statusRaw = UInt32((word0 >> 20) & 0x0F)
		let count = min(6, Int((word0 >> 16) & 0x0F))

		let bytes: (UInt8, UInt8, UInt8, UInt8, UInt8, UInt8) = (
			UInt8((word0 >> 8) & 0x7F),
			UInt8(word0 & 0x7F),
			UInt8((word1 >> 24) & 0x7F),
			UInt8((word1 >> 16) & 0x7F),
			UInt8((word1 >> 8) & 0x7F),
			UInt8(word1 & 0x7F)
		)

		func appendSlice(to dst: inout [UInt8]) {
			guard dst.count + count <= Self.maxPayloadBytes else {
				dst.removeAll(keepingCapacity: true)
				return
			}
			withUnsafeBytes(of: bytes) { raw in
				for i in 0..<count {
					dst.append(raw[i])
				}
			}
		}

		switch statusRaw {
		case UInt32(MIDISysExStatus.complete.rawValue):
			groupBuffers[group].removeAll(keepingCapacity: true)
			groupActive[group] = false
			var single: [UInt8] = []
			single.reserveCapacity(count)
			appendSlice(to: &single)
			if Self.isMIDICIPayload(single) {
				onMIDICI(UInt8(group), single)
			}
		case UInt32(MIDISysExStatus.start.rawValue):
			groupBuffers[group].removeAll(keepingCapacity: true)
			groupActive[group] = true
			appendSlice(to: &groupBuffers[group])
		case UInt32(MIDISysExStatus.continue.rawValue):
			guard groupActive[group] else { return }
			appendSlice(to: &groupBuffers[group])
			if groupBuffers[group].isEmpty && count > 0 {
				groupActive[group] = false
			}
		case UInt32(MIDISysExStatus.end.rawValue):
			guard groupActive[group] else { return }
			groupActive[group] = false
			appendSlice(to: &groupBuffers[group])
			let completed = groupBuffers[group]
			groupBuffers[group].removeAll(keepingCapacity: true)
			if Self.isMIDICIPayload(completed) {
				onMIDICI(UInt8(group), completed)
			}
		default:
			break
		}
	}

	/// Feeds raw MIDI 1.0 SysEx bytes (containing `0xF0 ... 0xF7`, single or multi-event).
	public mutating func feedMIDI1Bytes(
		_ bytes: UnsafeBufferPointer<UInt8>,
		group: UInt8 = 0,
		onMIDICI: (_ group: UInt8, _ payload: [UInt8]) -> Void
	) {
		for b in bytes {
			if b == 0xF0 {
				midi1Buffer.removeAll(keepingCapacity: true)
				midi1Active = true
			} else if b == 0xF7 {
				if midi1Active {
					midi1Active = false
					let completed = midi1Buffer
					midi1Buffer.removeAll(keepingCapacity: true)
					if Self.isMIDICIPayload(completed) {
						onMIDICI(group & 0x0F, completed)
					}
				}
			} else if b < 0x80 && midi1Active {
				if midi1Buffer.count < Self.maxPayloadBytes {
					midi1Buffer.append(b)
				} else {
					midi1Buffer.removeAll(keepingCapacity: true)
					midi1Active = false
				}
			} else if b >= 0x80 && b < 0xF8 {
				// Non-realtime status byte aborts incomplete SysEx per MIDI 1.0 spec.
				midi1Buffer.removeAll(keepingCapacity: true)
				midi1Active = false
			}
		}
	}

	/// Scans a CoreMIDI `MIDIEventList` for UMP Type `0x3` SysEx7 messages.
	public mutating func feedEventList(
		_ list: UnsafePointer<MIDIEventList>,
		onMIDICI: (_ group: UInt8, _ payload: [UInt8]) -> Void
	) {
		UMP.forEachMessage(in: list) { _, words in
			if words.count == 2 && (words[0] >> 28) == 0x3 {
				feedUMP64(word0: words[0], word1: words[1], onMIDICI: onMIDICI)
			}
		}
	}
}

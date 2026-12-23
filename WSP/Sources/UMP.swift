//
//  UMP.swift
//  MUTE.WSP — Lock-Free, Zero-Allocation Universal MIDI Packet Traversal & Nonisolated CoreMIDI Blocks
//

@preconcurrency import CoreMIDI

/// Real-time callback receiving MIDI 1.0 (`messageType == 0x2`, `word1 == 0`) or MIDI 2.0 (`messageType == 0x4`)
/// channel-voice UMP words directly on the CoreMIDI or AudioUnit render thread without heap allocation.
public typealias ChannelVoiceSink = @Sendable (_ timestamp: MIDITimeStamp, _ word0: UInt32, _ word1: UInt32) -> Void

/// Real-time callback receiving an uncopied `MIDIEventList` pointer directly on the CoreMIDI receive thread.
public typealias EventListSink = @Sendable (_ list: UnsafePointer<MIDIEventList>) -> Void

/// Explicitly `@Sendable` Objective-C block matching CoreMIDI's `MIDIReceiveBlock` (`MIDIProcess::MIDIInPortThread`).
/// Forming these blocks inside `MUTE.WSP`'s `nonisolated` helpers prevents Swift 6 (`SE-0423`) from ever
/// injecting `_swift_task_checkIsolatedSwift(MainActor)` when clients instantiate ports from `@MainActor`.
public typealias CoreMIDIReceiveObjCBlock = @Sendable @convention(block) (
	UnsafePointer<MIDIEventList>,
	UnsafeMutableRawPointer?
) -> Void

/// Explicitly `@Sendable` Objective-C block matching CoreMIDI's `MIDINotifyBlock`.
public typealias CoreMIDINotifyObjCBlock = @Sendable @convention(block) (
	UnsafePointer<MIDINotification>
) -> Void

/// Stateless, zero-allocation Universal MIDI Packet (`MIDIEventList`) utilities safe for real-time audio and MIDI threads.
public enum UMP {
	/// Number of 32-bit words in a Universal MIDI Packet given its upper-nibble `messageType` (`word0 >> 28`).
	@inlinable
	@inline(__always)
	public static func wordCount(messageType: UInt32) -> Int {
		switch messageType {
		case 0x0, 0x1, 0x2, 0x6, 0x7: return 1
		case 0x3, 0x4, 0x8, 0x9, 0xA: return 2
		case 0xB, 0xC:                return 3
		default:                      return 4 // 0x5, 0xD, 0xE, 0xF
		}
	}

	/// Walks every UMP message (`1..4` words) in `list` in-place with zero heap allocations and zero locks.
	@inlinable
	@inline(__always)
	public static func forEachMessage(
		in list: UnsafePointer<MIDIEventList>,
		_ body: (_ timestamp: MIDITimeStamp, _ words: UnsafeBufferPointer<UInt32>) -> Void
	) {
		let packetCount = list.pointee.numPackets
		let storage = UnsafeMutablePointer(mutating: list)
		withUnsafePointer(to: &storage.pointee.packet) { first in
			var packet = first
			for _ in 0..<packetCount {
				let ts = packet.pointee.timeStamp
				let count = Int(packet.pointee.wordCount)
				let next = UnsafePointer(MIDIEventPacketNext(packet))
				let words = UnsafeRawPointer(next)
					.advanced(by: -count * MemoryLayout<UInt32>.stride)
					.assumingMemoryBound(to: UInt32.self)
				var index = 0
				while index < count {
					let word0 = words[index]
					let length = wordCount(messageType: word0 >> 28)
					if index + length > count { break }
					body(ts, UnsafeBufferPointer(start: words.advanced(by: index), count: length))
					index += length
				}
				packet = next
			}
		}
	}

	/// Walks every MIDI 1.0 (`0x2`, `word1 == 0`) and MIDI 2.0 (`0x4`) channel-voice message in `list` in-place.
	@inlinable
	@inline(__always)
	public static func forEachChannelVoiceMessage(
		in list: UnsafePointer<MIDIEventList>,
		_ body: (_ timestamp: MIDITimeStamp, _ word0: UInt32, _ word1: UInt32) -> Void
	) {
		let packetCount = list.pointee.numPackets
		let storage = UnsafeMutablePointer(mutating: list)
		withUnsafePointer(to: &storage.pointee.packet) { first in
			var packet = first
			for _ in 0..<packetCount {
				let ts = packet.pointee.timeStamp
				let count = Int(packet.pointee.wordCount)
				let next = UnsafePointer(MIDIEventPacketNext(packet))
				let words = UnsafeRawPointer(next)
					.advanced(by: -count * MemoryLayout<UInt32>.stride)
					.assumingMemoryBound(to: UInt32.self)
				var index = 0
				while index < count {
					let word0 = words[index]
					let messageType = word0 >> 28
					let length = wordCount(messageType: messageType)
					if index + length > count { break }
					if messageType == 0x2 {
						body(ts, word0, 0)
					} else if messageType == 0x4 {
						body(ts, word0, words[index + 1])
					}
					index += length
				}
				packet = next
			}
		}
	}

	/// Timestamp-free convenience overload matching render-block channel-voice loops.
	@inlinable
	@inline(__always)
	public static func forEachChannelVoiceMessage(
		in list: UnsafePointer<MIDIEventList>,
		_ body: (_ word0: UInt32, _ word1: UInt32) -> Void
	) {
		forEachChannelVoiceMessage(in: list) { _, word0, word1 in
			body(word0, word1)
		}
	}
}

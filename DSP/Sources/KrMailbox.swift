//
//  KrMailbox.swift
//  MUTE.DSP — Lock-Free Control-Rate (`Kr`) Mailboxes & Deterministic RAII Signal Unsubscribe
//

import Darwin
import Signal
import Synchronization

@usableFromInline
@inline(__always)
func packScalarBits<Element: DSPScalar>(_ value: Element) -> UInt64 {
	switch MemoryLayout<Element>.size {
	case 8:
		return Swift.withUnsafeBytes(of: value) { $0.loadUnaligned(as: UInt64.self) }
	case 4:
		return UInt64(Swift.withUnsafeBytes(of: value) { $0.loadUnaligned(as: UInt32.self) })
	default:
		return 0
	}
}

@usableFromInline
@inline(__always)
func unpackScalarBits<Element: DSPScalar>(_ bits: UInt64) -> Element {
	switch MemoryLayout<Element>.size {
	case 8:
		return Swift.withUnsafeBytes(of: bits) { $0.loadUnaligned(as: Element.self) }
	case 4:
		let u32 = UInt32(truncatingIfNeeded: bits)
		return Swift.withUnsafeBytes(of: u32) { $0.loadUnaligned(as: Element.self) }
	default:
		return .zero
	}
}

/// Lock-free 1-channel scalar mailbox backed by a single `Atomic<UInt64>`.
/// Zero locks, zero allocations, and zero ARC traffic on the real-time audio render thread.
public final class ScalarMailbox<Element: DSPScalar>: @unchecked Sendable {
	@usableFromInline let storage: Atomic<UInt64>

	public init(initial: Element) {
		self.storage = Atomic<UInt64>(packScalarBits(initial))
	}

	@inlinable
	@inline(__always)
	public func write(_ value: Element) {
		storage.store(packScalarBits(value), ordering: .releasing)
	}

	@inlinable
	@inline(__always)
	public func read() -> Element {
		unpackScalarBits(storage.load(ordering: .acquiring))
	}
}

/// Lock-free 3-slot POD triple buffer for multichannel control values and filter/matrix coefficients.
/// - Writer (`MUCE.Signal` emission on any control thread): serializes partial channel updates into a staging
///   mirror under a writer-only `Mutex`, copies POD bytes into the current write slot, and atomically swaps with
///   the middle exchange slot (`shared`).
/// - Reader (real-time audio render thread): **100% wait-free, zero locks, zero `Array` copies, zero ARC**.
public final class TripleBufferMailbox<Element>: @unchecked Sendable {
	public let count: Int
	@usableFromInline let slab: UnsafeMutablePointer<Element>
	/// Bits `0..1` = middle slot index (`0`, `1`, or `2`); bit `2` (`0x4`) = new-data-published flag.
	@usableFromInline let shared: Atomic<UInt8>
	/// Current reader slot index (`0`, `1`, or `2`), touched only by the RT reader.
	@usableFromInline let readerSlot: Atomic<UInt8>

	@usableFromInline
	struct WriterState: ~Copyable, @unchecked Sendable {
		@usableFromInline var writeSlot: UInt8
		@usableFromInline let staging: UnsafeMutablePointer<Element>
	}
	@usableFromInline let writerLock: Mutex<WriterState>

	public init(count: Int, repeating initial: Element) {
		precondition(count > 0 && _isPOD(Element.self))
		self.count = count
		let strideBytes = max(1, count * MemoryLayout<Element>.stride)
		let alignedSlotBytes = align64(strideBytes)
		let slotElements = max(count, alignedSlotBytes / max(1, MemoryLayout<Element>.stride))

		var rawSlab: UnsafeMutableRawPointer? = nil
		var rawStaging: UnsafeMutableRawPointer? = nil
		guard Darwin.posix_memalign(&rawSlab, 64, 3 * slotElements * MemoryLayout<Element>.stride) == 0,
			  Darwin.posix_memalign(&rawStaging, 64, slotElements * MemoryLayout<Element>.stride) == 0,
			  let validSlab = rawSlab,
			  let validStaging = rawStaging else {
			preconditionFailure("TripleBufferMailbox failed to allocate POD buffers")
		}
		let typedSlab = validSlab.assumingMemoryBound(to: Element.self)
		let typedStaging = validStaging.assumingMemoryBound(to: Element.self)
		for i in 0..<(3 * slotElements) {
			typedSlab.advanced(by: i).initialize(to: initial)
		}
		for i in 0..<slotElements {
			typedStaging.advanced(by: i).initialize(to: initial)
		}
		self.slab = typedSlab
		self.slotStride = slotElements
		self.shared = Atomic<UInt8>(1)     // slot 1 = middle
		self.readerSlot = Atomic<UInt8>(0) // slot 0 = initial reader
		self.writerLock = Mutex(WriterState(writeSlot: 2, staging: typedStaging))
	}

	@usableFromInline let slotStride: Int

	deinit {
		let stagingPtr = writerLock.withLock { $0.staging }
		Darwin.free(stagingPtr)
		Darwin.free(slab)
	}

	/// Updates a single element at `index` and publishes a full coherent snapshot to the triple buffer.
	@inlinable
	public func writeElement(at index: Int, value: Element) {
		guard index >= 0 && index < count else { return }
		writerLock.withLock { state in
			state.staging[index] = value
			let dst = slab.advanced(by: Int(state.writeSlot) * slotStride)
			Darwin.memcpy(dst, state.staging, count * MemoryLayout<Element>.stride)
			let prev = shared.exchange(state.writeSlot | 0x4, ordering: .acquiringAndReleasing)
			state.writeSlot = prev & 0x3
		}
	}

	/// Mutates the staging buffer in-place via `body` and publishes a full coherent snapshot in one atomic swap.
	@inlinable
	public func writeBatch(_ body: (UnsafeMutableBufferPointer<Element>) -> Void) {
		writerLock.withLock { state in
			body(UnsafeMutableBufferPointer(start: state.staging, count: count))
			let dst = slab.advanced(by: Int(state.writeSlot) * slotStride)
			Darwin.memcpy(dst, state.staging, count * MemoryLayout<Element>.stride)
			let prev = shared.exchange(state.writeSlot | 0x4, ordering: .acquiringAndReleasing)
			state.writeSlot = prev & 0x3
		}
	}

	/// Wait-free RT read returning `(pointer, didUpdate)` to the latest coherent `count`-element POD snapshot.
	@inlinable
	@inline(__always)
	public func acquireReadPointer() -> (pointer: UnsafePointer<Element>, didUpdate: Bool) {
		let s = shared.load(ordering: .acquiring)
		var cur = readerSlot.load(ordering: .relaxed)
		if (s & 0x4) != 0 {
			let prev = shared.exchange(cur, ordering: .acquiringAndReleasing)
			cur = prev & 0x3
			readerSlot.store(cur, ordering: .relaxed)
			return (UnsafePointer(slab.advanced(by: Int(cur) * slotStride)), true)
		}
		return (UnsafePointer(slab.advanced(by: Int(cur) * slotStride)), false)
	}

	@inlinable
	@inline(__always)
	public func readPointer() -> UnsafePointer<Element> {
		acquireReadPointer().pointer
	}
}

// MARK: - Canonical Kr Signal Subscription Helpers (Zero Retain Cycle, Deterministic Unsubscribe)

/// Subscribes an indexed `(Int, Value)` signal to either a 1-ch `ScalarMailbox` or `N`-ch `TripleBufferMailbox`,
/// returning `(mailboxReader, SubscriptionBag)` where the subscription closure captures ONLY the mailbox.
/// When `Kernel` drops `bag`, `bag.deinit` cancels the subscription immediately (`subscriberCount == 0`).
public enum KrChannelBinding<Element: DSPScalar>: @unchecked Sendable {
	case mono(ScalarMailbox<Element>, SubscriptionBag)
	case multi(TripleBufferMailbox<Element>, SubscriptionBag)

	public init<S: Signal>(
		signal: S,
		channelCount: Int,
		initial: Element,
		transform: @escaping @Sendable (S.Element) -> (Int, Element)
	) {
		let bag = SubscriptionBag()
		if channelCount == 1 {
			let box = ScalarMailbox<Element>(initial: initial)
			bag.insert(signal.subscribe { [box] raw in
				let (idx, val) = transform(raw)
				if idx == 0 {
					box.write(val)
				}
			})
			self = .mono(box, bag)
		} else {
			let box = TripleBufferMailbox<Element>(count: channelCount, repeating: initial)
			bag.insert(signal.subscribe { [box] raw in
				let (idx, val) = transform(raw)
				box.writeElement(at: idx, value: val)
			})
			self = .multi(box, bag)
		}
	}

	@inlinable
	@inline(__always)
	public func readMono() -> Element {
		switch self {
		case .mono(let box, let bag):
			return withExtendedLifetime(bag) { box.read() }
		case .multi(let box, let bag):
			return withExtendedLifetime(bag) { box.readPointer()[0] }
		}
	}

	@inlinable
	@inline(__always)
	public func withValues<R>(_ body: (UnsafePointer<Element>, _ stride: Int) -> R) -> R {
		switch self {
		case .mono(let box, let bag):
			return withExtendedLifetime(bag) {
				var v = box.read()
				return withUnsafePointer(to: &v) { body($0, 0) }
			}
		case .multi(let box, let bag):
			return withExtendedLifetime(bag) {
				body(box.readPointer(), 1)
			}
		}
	}
}

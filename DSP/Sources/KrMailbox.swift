//
//  KrMailbox.swift
//  MUTE.DSP — Lock-Free Control-Rate (`Kr`) Mailboxes (`MUCE.Auxiliary`) & Deterministic RAII Signal Unsubscribe
//

@_exported import class Auxiliary.ScalarMailbox
@_exported import class Auxiliary.TripleBufferMailbox
import Signal

extension ScalarMailbox {
	@inlinable
	public convenience init(initial: Element) {
		self.init(initial)
	}
}

extension TripleBufferMailbox {
	@inlinable
	public convenience init(count: Int, repeating initial: Element) {
		self.init(repeating: initial, count: count)
	}

	@inlinable
	@inline(__always)
	public func writeElement(at index: Int, value: Element) {
		writeElement(at: index, value)
	}

	@inlinable
	@inline(__always)
	public func writeBatch(_ body: (UnsafeMutableBufferPointer<Element>) -> Void) {
		write(body)
	}

	@inlinable
	@inline(__always)
	public func acquireReadPointer() -> (pointer: UnsafePointer<Element>, didUpdate: Bool) {
		let (ptr, updated) = acquireLatest()
		return (ptr, updated)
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
			let box = ScalarMailbox<Element>(initial)
			bag.insert(signal.subscribe { [box] raw in
				let (idx, val) = transform(raw)
				if idx == 0 {
					box.write(val)
				}
			})
			self = .mono(box, bag)
		} else {
			let box = TripleBufferMailbox<Element>(repeating: initial, count: channelCount)
			bag.insert(signal.subscribe { [box] raw in
				let (idx, val) = transform(raw)
				box.writeElement(at: idx, val)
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

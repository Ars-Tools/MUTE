//
//  Generator+Click.swift
//  MUTE.DSP — Event-Triggered Impulse Generator (`Click.Kr`)
//

import CoreMedia
import Foundation
import Signal
import Synchronization

public enum Click {
	@usableFromInline
	final class TriggerSlots: @unchecked Sendable {
		@usableFromInline let count: Int
		@usableFromInline let memory: Autorelease.Memory
		@usableFromInline let targets: UnsafeMutablePointer<Atomic<Int64>>

		@usableFromInline
		init(count: Int) {
			let n = max(1, count)
			let mem = Autorelease.Memory(byteCount: n * MemoryLayout<Atomic<Int64>>.stride, alignment: 64, zeroed: false)
			let ptr = mem.start.assumingMemoryBound(to: Atomic<Int64>.self)
			for i in 0..<n {
				ptr.advanced(by: i).initialize(to: Atomic<Int64>(.min))
			}
			self.count = count
			self.memory = mem
			self.targets = ptr
		}
	}

	public struct Kr<Element: DSPScalar, Sig: Signal>: Stream, _GraphRewrite, Sendable {
		public let trigger: Sig
		public let count: Int
		public let extract: @Sendable (Sig.Element, Float64) -> (Int, Int64)

		public init(
			trigger: Sig,
			count: Int,
			extract: @escaping @Sendable (Sig.Element, Float64) -> (Int, Int64)
		) {
			self.trigger = trigger
			self.count = count
			self.extract = extract
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let chCount = count
			let slots = TriggerSlots(count: chCount)
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(trigger.subscribe { [slots] raw in
				let (idx, samplePos) = ext(raw, sampleRate)
				guard idx >= 0 && idx < slots.count else { return }
				slots.targets[idx].store(samplePos, ordering: .releasing)
			})

			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				let n = ctx.frameCount
				out.clear(frames: n)
				withExtendedLifetime(bag) {
					for ch in 0..<chCount {
						let pending = slots.targets[ch].load(ordering: .acquiring)
						if pending == -1 {
							// Immediate next-block trigger:
							if slots.targets[ch].compareExchange(expected: -1, desired: .min, ordering: .acquiringAndReleasing).exchanged {
								out.channelPointer(ch)[0] = 1
							}
						} else if pending >= ctx.sampleTime && pending < ctx.sampleTime + Int64(n) {
							let idx = Int(pending - ctx.sampleTime)
							out.channelPointer(ch)[idx] = 1
							_ = slots.targets[ch].compareExchange(expected: pending, desired: .min, ordering: .acquiringAndReleasing)
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {}
		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self { self }
	}
}

public func click<Sig: Signal>(trigger signal: Sig, count: Int) -> Click.Kr<Float64, Sig>
where Sig.Element == (Int, CMTime) {
	Click.Kr(trigger: signal, count: count) { raw, sr in
		let sample = raw.1.isNumeric ? Int64((CMTimeGetSeconds(raw.1) * sr).rounded()) : -1
		return (raw.0, sample)
	}
}

public func click<Sig: Signal>(trigger signal: Sig) -> Click.Kr<Float64, Sig>
where Sig.Element == CMTime {
	Click.Kr(trigger: signal, count: 1) { raw, sr in
		let sample = raw.isNumeric ? Int64((CMTimeGetSeconds(raw) * sr).rounded()) : -1
		return (0, sample)
	}
}

public func click<Sig: Signal>(trigger signal: Sig) -> Click.Kr<Float64, Sig>
where Sig.Element == Void {
	Click.Kr(trigger: signal, count: 1) { _, _ in (0, -1) }
}

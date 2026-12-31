//
//  Generator+Line.swift
//  MUTE.DSP — Multi-Segment Breakpoint Envelope Generator (`Line.Kr`)
//

@preconcurrency import Dispatch
import Foundation
import Signal
import Synchronization

public enum Line {
	public enum Anchor: @unchecked Sendable {
		case ramp(position: Float64, duration: any Duration, quantise: any Duration)
		case hold(duration: any Duration, quantise: any Duration)
		case note(DispatchSourceUserDataReplace)

		public init(position: Float64, duration: any Duration = Samples(0), quantise: any Duration = Samples(0)) {
			self = .ramp(position: position, duration: duration, quantise: quantise)
		}

		public init(duration: any Duration, quantise: any Duration = Samples(0)) {
			self = .hold(duration: duration, quantise: quantise)
		}

		public init(queue: DispatchQueue? = nil, notify: @escaping @Sendable (Int) -> Void) {
			let source = DispatchSource.makeUserDataReplaceSource(queue: queue)
			source.setEventHandler { [weak source] in
				notify(source.map { Int(exactly: $0.data) ?? 0 } ?? 0)
			}
			source.resume()
			self = .note(source)
		}
	}

	@usableFromInline
	final class ChannelEnvelope: @unchecked Sendable {
		@usableFromInline var value: Float64 = 0.0
		@usableFromInline var step: Float64 = 0.0
		@usableFromInline var remaining: Int = 0
		@usableFromInline var segments: [Anchor] = []
		@usableFromInline var segIndex: Int = 0
		@usableFromInline let pendingSegments: Mutex<[Anchor]?> = .init(nil)
		@usableFromInline let hasPending: Atomic<Bool> = .init(false)

		@usableFromInline init() {}

		@usableFromInline
		func enqueue(_ next: [Anchor]) {
			pendingSegments.withLock { $0 = next }
			hasPending.store(true, ordering: .releasing)
		}

		@usableFromInline
		func reset() {
			value = 0.0
			step = 0.0
			remaining = 0
			segments = []
			segIndex = 0
		}

		@usableFromInline
		func render<Element: DSPScalar>(
			sampleTime: Int64,
			frameCount: Int,
			sampleRate: Float64,
			into dst: UnsafeMutablePointer<Element>
		) {
			if hasPending.load(ordering: .acquiring) {
				if let fresh = pendingSegments.withLock({ val -> [Anchor]? in defer { val = nil }; return val }) {
					segments = fresh
					segIndex = 0
					remaining = 0
				}
				hasPending.store(false, ordering: .releasing)
			}

			var cursor = 0
			while cursor < frameCount {
				if remaining > 0 {
					let n = min(remaining, frameCount - cursor)
					Element.Ramp(initial: Element(value), increment: Element(step), result: dst.advanced(by: cursor), inc: 1, length: n)
					value += Float64(n) * step
					remaining -= n
					cursor += n
				} else if segIndex < segments.count {
					let seg = segments[segIndex]
					segIndex += 1
					switch seg {
					case .ramp(let pos, let dur, let quant):
						let q = max(0, quant.samples(sampleRate: sampleRate))
						let d = max(0, dur.samples(sampleRate: sampleRate))
						let p: Int
						if q == 0 {
							p = d
						} else {
							let (quot, rem) = d.quotientAndRemainder(dividingBy: q)
							p = (quot + (rem > 0 ? 1 : 0)) * q
						}
						if p <= 0 {
							value = pos
							step = 0.0
							remaining = 0
						} else {
							step = (pos - value) / Float64(p)
							remaining = p
						}
					case .hold(let dur, let quant):
						let q = max(0, quant.samples(sampleRate: sampleRate))
						let d = max(0, dur.samples(sampleRate: sampleRate))
						step = 0.0
						if q == 0 {
							remaining = d
						} else {
							let (quot, rem) = d.quotientAndRemainder(dividingBy: q)
							remaining = (quot + (rem > 0 ? 1 : 0)) * q
						}
					case .note(let notify):
						notify.replace(data: UInt(max(0, Int(sampleTime) + cursor)))
					}
				} else {
					Element.Fill(x: Element(value), y: dst.advanced(by: cursor), inc: 1, length: frameCount - cursor)
					cursor = frameCount
				}
			}
		}
	}

	public struct Kr<Element: DSPScalar, Sig: Signal>: Stream, _GraphRewrite, Sendable {
		public let order: Sig
		public let count: Int
		public let extract: @Sendable (Sig.Element) -> (Int, [Anchor])

		public init(
			order: Sig,
			count: Int,
			extract: @escaping @Sendable (Sig.Element) -> (Int, [Anchor])
		) {
			self.order = order
			self.count = count
			self.extract = extract
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let chCount = count
			// Allocate distinct `ChannelEnvelope` per channel (fixing legacy `Array(repeating:)` reference aliasing):
			let channels = (0..<chCount).map { _ in ChannelEnvelope() }
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(order.subscribe { [channels] raw in
				let (idx, anchors) = ext(raw)
				guard idx >= 0 && idx < channels.count else { return }
				channels[idx].enqueue(anchors)
			})

			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				if ctx.flags.contains(.reset) {
					for env in channels { env.reset() }
				}
				let n = ctx.frameCount
				withExtendedLifetime(bag) {
					for ch in 0..<chCount {
						channels[ch].render(
							sampleTime: ctx.sampleTime,
							frameCount: n,
							sampleRate: sampleRate,
							into: out.channelPointer(ch)
						)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {}
		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self { self }
	}
}

public func line<Sig: Signal, Seq: Sequence>(order: Sig, count: Int) -> Line.Kr<Float64, Sig>
where Sig.Element == (Int, Seq), Seq.Element == Line.Anchor, Seq: Sendable {
	Line.Kr(order: order, count: count) { ($0.0, Array($0.1)) }
}

public func line<Sig: Signal, Seq: Sequence>(order: Sig, count: Int = 1) -> Line.Kr<Float64, FlatMapSequenceSignal<Sig, IndexedRepeatSequence<Seq>>>
where Sig.Element == Seq, Seq.Element == Line.Anchor, Seq: Sendable {
	Line.Kr(order: order.repeat(count: count), count: count) { ($0.0, Array($0.1)) }
}

public func line<C: Collection>(order: C) -> Line.Kr<Float64, SequenceSignal<Array<(Int, [Line.Anchor])>>>
where C.Element: Sequence, C.Element.Element == Line.Anchor {
	let indexed = order.map { Array($0) }.indexedSignal()
	return Line.Kr(order: indexed, count: order.count) { $0 }
}

@_disfavoredOverload
public func line<Command: Sequence>(order: Command...) -> Line.Kr<Float64, SequenceSignal<Array<(Int, [Line.Anchor])>>>
where Command.Element == Line.Anchor {
	line(order: order)
}

public func line<Seq: Sequence>(order: Seq, count: Int = 1) -> Line.Kr<Float64, SequenceSignal<IndexedRepeatSequence<[Line.Anchor]>>>
where Seq.Element == Line.Anchor {
	Line.Kr(order: IndexedRepeatSequence(element: Array(order), count: count).signal, count: count) { $0 }
}

@_disfavoredOverload
public func line(order: Line.Anchor...) -> Line.Kr<Float64, SequenceSignal<IndexedRepeatSequence<[Line.Anchor]>>> {
	line(order: order, count: 1)
}

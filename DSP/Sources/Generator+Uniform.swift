//
//  Generator+Uniform.swift
//  MUTE.DSP — Lock-Free SplitMix64 Uniform White Noise Generator (`Uniform.Kr`)
//

import Foundation
import Signal
import simd

public enum Uniform {
	@usableFromInline
	final class PRNGState: @unchecked Sendable {
		@usableFromInline let states: UnsafeMutablePointer<UInt64>
		@usableFromInline let initialSeeds: [UInt64]
		@usableFromInline let count: Int

		@usableFromInline
		init(count: Int, baseSeed: UInt64 = 0x9E37_79B9_7F4A_7C15) {
			self.count = count
			let ptr = UnsafeMutablePointer<UInt64>.allocate(capacity: max(1, count))
			var seeds: [UInt64] = []
			seeds.reserveCapacity(max(1, count))
			var s = baseSeed ^ UInt64(bitPattern: Int64(ObjectIdentifier(ptr.withMemoryRebound(to: UInt8.self, capacity: 1) { _ in 0 } as AnyObject).hashValue))
			for i in 0..<max(1, count) {
				s &+= 0x9E37_79B9_7F4A_7C15 &+ UInt64(i) * 0xBF58_476D_1CE4_E5B9
				let seed = (s == 0) ? 1 : s
				ptr[i] = seed
				seeds.append(seed)
			}
			self.states = ptr
			self.initialSeeds = seeds
		}

		deinit {
			states.deallocate()
		}

		@inlinable
		@inline(__always)
		static func nextUnit01(_ state: inout UInt64) -> Float64 {
			state &+= 0x9E37_79B9_7F4A_7C15
			var z = state
			z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
			z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
			z = z ^ (z >> 31)
			return Float64(z >> 11) * 0x1.0p-53
		}

		@inlinable
		func reset() {
			for i in 0..<count { states[i] = initialSeeds[i] }
		}
	}

	public struct Kr<Element: DSPScalar, Sig: Signal>: Stream, _GraphRewrite, Sendable {
		public let range: Sig
		public let count: Int
		public let seed: UInt64
		public let extract: @Sendable (Sig.Element) -> (Int, SIMD2<Float64>)

		public init(
			range: Sig,
			count: Int,
			seed: UInt64 = 0x9E37_79B9_7F4A_7C15,
			extract: @escaping @Sendable (Sig.Element) -> (Int, SIMD2<Float64>)
		) {
			self.range = range
			self.count = count
			self.seed = seed
			self.extract = extract
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let chCount = count
			let box = TripleBufferMailbox<SIMD2<Float64>>(count: chCount, repeating: SIMD2<Float64>(-1.0, 1.0))
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(range.subscribe { [box] raw in
				let (idx, bounds) = ext(raw)
				box.writeElement(at: idx, value: bounds)
			})
			let rng = PRNGState(count: chCount, baseSeed: seed)

			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				if ctx.flags.contains(.reset) {
					rng.reset()
				}
				let n = ctx.frameCount
				withExtendedLifetime(bag) {
					let boundsPtr = box.readPointer()
					for ch in 0..<chCount {
						let b = boundsPtr[ch]
						let lo = b.x
						let span = b.y - b.x
						var st = rng.states[ch]
						let dst = out.channelPointer(ch)
						for i in 0..<n {
							let u = PRNGState.nextUnit01(&st)
							dst[i] = Element(fma(u, span, lo))
						}
						rng.states[ch] = st
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {}
		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self { self }
	}
}

public func uniform<Element: DSPScalar, Sig: Signal>(
	_ type: Element.Type = Float64.self,
	in range: Sig,
	count: Int
) -> Uniform.Kr<Element, Sig> where Sig.Element == (Int, ClosedRange<Float64>) {
	Uniform.Kr(range: range, count: count) { ($0.0, SIMD2<Float64>($0.1.lowerBound, $0.1.upperBound)) }
}

public func uniform<Element: DSPScalar, Sig: Signal>(
	_ type: Element.Type = Float64.self,
	in range: Sig
) -> Uniform.Kr<Element, Sig> where Sig.Element == ClosedRange<Float64> {
	Uniform.Kr(range: range, count: 1) { (0, SIMD2<Float64>($0.lowerBound, $0.upperBound)) }
}

public func uniform<Element: DSPScalar, C: Collection>(
	_ type: Element.Type = Float64.self,
	in range: C
) -> Uniform.Kr<Element, SequenceSignal<Array<(Int, ClosedRange<Float64>)>>>
where C.Element == ClosedRange<Float64> {
	Uniform.Kr(range: range.indexedSignal(), count: range.count) { ($0.0, SIMD2<Float64>($0.1.lowerBound, $0.1.upperBound)) }
}

@_disfavoredOverload
public func uniform(in range: ClosedRange<Float64>...) -> Uniform.Kr<Float64, SequenceSignal<Array<(Int, ClosedRange<Float64>)>>> {
	uniform(Float64.self, in: range.isEmpty ? [-1.0...1.0] : range)
}

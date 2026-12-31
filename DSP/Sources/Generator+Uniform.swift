//
//  Generator+Uniform.swift
//  MUTE.DSP — Lock-Free SplitMix64 Uniform White Noise Generator (`Uniform.Kr`, Delegated to `MUSE.AltVec` & `MUCE.Auxiliary`)
//

import Auxiliary
import Foundation
import Signal
import Synchronization
import simd

public enum Uniform {
	@usableFromInline
	final class PRNGState: @unchecked Sendable {
		private static let instanceSequence = Atomic<UInt64>(0)

		@usableFromInline let memory: Autorelease.Memory
		@usableFromInline let states: UnsafeMutablePointer<UInt64>
		@usableFromInline let initialSeeds: [UInt64]
		@usableFromInline let count: Int

		@usableFromInline
		init(count: Int, baseSeed: UInt64 = 0x9E37_79B9_7F4A_7C15, mixInstanceSalt: Bool = true) {
			let n = max(1, count)
			let mem = Autorelease.Memory(repeating: UInt64.zero, count: n)
			let ptr = mem.assumingMemoryBound(to: UInt64.self)
			var seeds: [UInt64] = []
			seeds.reserveCapacity(n)
			let salt: UInt64 = mixInstanceSalt
				? (Self.instanceSequence.wrappingAdd(1, ordering: .relaxed).oldValue &* 0x94D0_49BB_1331_11EB)
				: 0
			var s = baseSeed ^ salt
			for i in 0..<n {
				s &+= 0x9E37_79B9_7F4A_7C15 &+ UInt64(i) &* 0xBF58_476D_1CE4_E5B9
				let seed = (s == 0) ? 1 : s
				ptr[i] = seed
				seeds.append(seed)
			}
			self.memory = mem
			self.states = ptr
			self.initialSeeds = seeds
			self.count = count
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
			let box = TripleBufferMailbox<SIMD2<Float64>>(repeating: SIMD2<Float64>(-1.0, 1.0), count: chCount)
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(range.subscribe { [box] raw in
				let (idx, bounds) = ext(raw)
				box.writeElement(at: idx, bounds)
			})
			let rng = PRNGState(count: chCount, baseSeed: seed)

			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				if ctx.flags.contains(.reset) {
					rng.reset()
				}
				let n = ctx.frameCount
				guard n > 0 else { return }
				withExtendedLifetime(bag) {
					let boundsPtr = box.readPointer()
					for ch in 0..<chCount {
						let b = boundsPtr[ch]
						let lo = Element(b.x)
						let span = Element(b.y - b.x)
						var st = rng.states[ch]
						let dst = out.channelPointer(ch)
						Element.FillUniform01(state: &st, result: dst, inc: 1, length: n)
						if span != 1 || lo != .zero {
							Element.FMA(x: UnsafePointer(dst), inc: 1, scalarY: span, scalarZ: lo, w: dst, inc: 1, length: n)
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

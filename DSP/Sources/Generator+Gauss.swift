//
//  Generator+Gauss.swift
//  MUTE.DSP — Lock-Free Gaussian White Noise Generator (`Gauss.Kr`, Delegated to `MUSE.AltVec` & `MUCE.Auxiliary`)
//

import Foundation
import Signal
import simd

public enum Gauss {
	public struct Kr<Element: DSPScalar, Sig: Signal>: Stream, _GraphRewrite, Sendable {
		public let distribution: Sig
		public let count: Int
		public let seed: UInt64
		public let extract: @Sendable (Sig.Element) -> (Int, SIMD2<Float64>) // (mean, stdDev)

		public init(
			distribution: Sig,
			count: Int,
			seed: UInt64 = 0xD1B5_4A32_D192_ED03,
			extract: @escaping @Sendable (Sig.Element) -> (Int, SIMD2<Float64>)
		) {
			self.distribution = distribution
			self.count = count
			self.seed = seed
			self.extract = extract
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let chCount = count
			let box = TripleBufferMailbox<SIMD2<Float64>>(repeating: SIMD2<Float64>(0.0, 1.0), count: chCount)
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(distribution.subscribe { [box] raw in
				let (idx, ms) = ext(raw)
				box.writeElement(at: idx, ms)
			})
			let rng = Uniform.PRNGState(count: chCount, baseSeed: seed)

			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				if ctx.flags.contains(.reset) {
					rng.reset()
				}
				let n = ctx.frameCount
				guard n > 0 else { return }
				withExtendedLifetime(bag) {
					let distPtr = box.readPointer()
					for ch in 0..<chCount {
						let ms = distPtr[ch]
						let mean = Element(ms.x)
						let sigma = Element(ms.y)
						var st = rng.states[ch]
						let dst = out.channelPointer(ch)
						Element.FillStandardNormal(state: &st, result: dst, inc: 1, length: n)
						if sigma != 1 || mean != .zero {
							Element.FMA(x: UnsafePointer(dst), inc: 1, scalarY: sigma, scalarZ: mean, w: dst, inc: 1, length: n)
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

public func gauss<Element: DSPScalar, Sig: Signal>(
	_ type: Element.Type = Float64.self,
	distribution: Sig,
	count: Int
) -> Gauss.Kr<Element, Sig> where Sig.Element == (Int, SIMD2<Float64>) {
	Gauss.Kr(distribution: distribution, count: count) { $0 }
}

public func gauss<Element: DSPScalar>(
	_ type: Element.Type = Float64.self,
	μ: Float64 = 0.0,
	σ: Float64 = 1.0,
	count: Int = 1
) -> Gauss.Kr<Element, SequenceSignal<IndexedRepeatSequence<SIMD2<Float64>>>> {
	Gauss.Kr(distribution: IndexedRepeatSequence(element: SIMD2<Float64>(μ, σ), count: count).signal, count: count) { $0 }
}

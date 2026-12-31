//
//  Waveshape+Polynomial.swift
//  MUTE.DSP — Horner Polynomial & Clenshaw Chebyshev Harmonics Waveshapers (`Polynomial.Kr` & `Harmonics.Kr`)
//

import Foundation
import Signal

public enum PolynomialShaper {
	public struct Kr<Source: Stream, Sig: Signal>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let coefficients: Sig
		public let coeffChannelCount: Int
		public let maxDegree: Int
		public let isChebyshev: Bool
		public let extract: @Sendable (Sig.Element) -> (Int, [Float64])

		public init(
			source: Source,
			coefficients: Sig,
			coeffChannelCount: Int,
			maxDegree: Int,
			isChebyshev: Bool,
			extract: @escaping @Sendable (Sig.Element) -> (Int, [Float64])
		) {
			self.source = source
			self.coefficients = coefficients
			self.coeffChannelCount = coeffChannelCount
			self.maxDegree = max(1, maxDegree)
			self.isChebyshev = isChebyshev
			self.extract = extract
		}

		@inlinable
		public var count: Int { previewBroadcastCount(source.count, coeffChannelCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try source(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let cc = coeffChannelCount
			let outCh = try strictBroadcast(lhs: xc, rhs: cc)
			let deg = maxDegree
			let box = TripleBufferMailbox<Element>(count: cc * deg, repeating: .zero)
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(coefficients.subscribe { [box] raw in
				let (chIdx, vals) = ext(raw)
				guard chIdx >= 0 && chIdx < cc else { return }
				box.writeBatch { staging in
					let start = chIdx * deg
					for k in 0..<deg {
						staging[start + k] = (k < vals.count) ? Element(vals[k]) : .zero
					}
				}
			})
			let cheb = isChebyshev

			return Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: xk.workspaceByteCount) { ctx, out in
				let n = ctx.frameCount
				if xc == outCh {
					xk.render(ctx, out)
				} else {
					xk.render(ctx, out.sliceChannels(0..<1))
					let ch0 = UnsafePointer(out.channelPointer(0))
					for ch in 1..<outCh { Element.Copy(x: ch0, inc: 1, y: out.channelPointer(ch), inc: 1, length: n) }
				}
				withExtendedLifetime(bag) {
					let cBase = box.readPointer()
					for ch in 0..<outCh {
						let coeffs = cBase.advanced(by: (cc == 1 ? 0 : ch) * deg)
						let p = out.channelPointer(ch)
						if cheb {
							// Clenshaw recurrence: sum_{k=0..<deg} c_k T_k(x)
							for i in 0..<n {
								let x = p[i]
								let twoX = x + x
								var b1: Element = .zero
								var b2: Element = .zero
								if deg >= 2 {
									for k in stride(from: deg - 1, through: 1, by: -1) {
										let b0 = twoX * b1 - b2 + coeffs[k]
										b2 = b1
										b1 = b0
									}
								}
								p[i] = x * b1 - b2 + coeffs[0]
							}
						} else {
							// Horner rule: coeffs = [a_M, ..., a_1, a_0] (vDSP.evaluatePolynomial convention)
							for i in 0..<n {
								let x = p[i]
								var acc = coeffs[0]
								for k in 1..<deg {
									acc = acc * x + coeffs[k]
								}
								p[i] = acc
							}
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				source: _weakenStreamBackEdges(source, targeting: ids),
				coefficients: coefficients,
				coeffChannelCount: coeffChannelCount,
				maxDegree: maxDegree,
				isChebyshev: isChebyshev,
				extract: extract
			)
		}
	}
}

public func polynomial<S: Stream, C: Collection>(_ source: S, coefficients: C) -> PolynomialShaper.Kr<S, JustSignal<[Float64]>>
where C.Element == Float64 {
	let arr = Array(coefficients)
	return PolynomialShaper.Kr(source: source, coefficients: JustSignal(arr), coeffChannelCount: 1, maxDegree: max(1, arr.count), isChebyshev: false) { (0, $0) }
}

@_disfavoredOverload
public func polynomial<S: Stream>(_ source: S, coefficients: Float64...) -> PolynomialShaper.Kr<S, JustSignal<[Float64]>> {
	polynomial(source, coefficients: coefficients)
}

public func harmonics<S: Stream, C: Collection>(_ source: S, coefficients: C) -> PolynomialShaper.Kr<S, JustSignal<[Float64]>>
where C.Element == Float64 {
	let arr = Array(coefficients)
	return PolynomialShaper.Kr(source: source, coefficients: JustSignal(arr), coeffChannelCount: 1, maxDegree: max(1, arr.count), isChebyshev: true) { (0, $0) }
}

@_disfavoredOverload
public func harmonics<S: Stream>(_ source: S, coefficients: Float64...) -> PolynomialShaper.Kr<S, JustSignal<[Float64]>> {
	harmonics(source, coefficients: coefficients)
}

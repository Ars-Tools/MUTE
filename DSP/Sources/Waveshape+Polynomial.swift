//
//  Waveshape+Polynomial.swift
//  MUTE.DSP — Horner Polynomial & Clenshaw Chebyshev Waveshapers (`Polynomial.Kr` & `Harmonics.Kr`, `MUSE.AltVec`)
//

import Foundation
import Signal

public enum PolynomialShaper {
	public enum Basis: Sendable {
		/// Descending powers `[a_P, a_{P-1}, ..., a_1, a_0]` (`Element.EvaluatePolynomial`).
		case descending
		/// Ascending powers `[a_0, a_1, ..., a_P]` (`Element.EvaluatePolynomialAscending`).
		case ascending
		/// Chebyshev first-kind basis `\sum_{k=0}^{K-1} c_k T_k(x)` (`Element.EvaluateChebyshev`).
		case chebyshev
	}

	public struct Kr<Source: Stream, Sig: Signal>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let coefficients: Sig
		public let coeffChannelCount: Int
		public let maxDegree: Int
		public let basis: Basis
		public let extract: @Sendable (Sig.Element) -> (Int, [Float64])

		public init(
			source: Source,
			coefficients: Sig,
			coeffChannelCount: Int,
			maxDegree: Int,
			basis: Basis,
			extract: @escaping @Sendable (Sig.Element) -> (Int, [Float64])
		) {
			self.source = source
			self.coefficients = coefficients
			self.coeffChannelCount = coeffChannelCount
			self.maxDegree = max(1, maxDegree)
			self.basis = basis
			self.extract = extract
		}

		public init(
			source: Source,
			coefficients: Sig,
			coeffChannelCount: Int,
			maxDegree: Int,
			isChebyshev: Bool,
			extract: @escaping @Sendable (Sig.Element) -> (Int, [Float64])
		) {
			self.init(
				source: source,
				coefficients: coefficients,
				coeffChannelCount: coeffChannelCount,
				maxDegree: maxDegree,
				basis: isChebyshev ? .chebyshev : .descending,
				extract: extract
			)
		}

		@inlinable
		public var count: Int { previewBroadcastCount(source.count, coeffChannelCount) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try source(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let cc = coeffChannelCount
			let outCh = try strictBroadcast(lhs: xc, rhs: cc)
			let slots = maxDegree
			let mode = basis
			let box = TripleBufferMailbox<Element>(repeating: .zero, count: cc * slots)
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(coefficients.subscribe { [box] raw in
				let (chIdx, vals) = ext(raw)
				guard chIdx >= 0 && chIdx < cc else { return }
				box.write { staging in
					let start = chIdx * slots
					for k in 0..<slots { staging[start + k] = .zero }
					let used = min(slots, vals.count)
					switch mode {
					case .descending:
						// Right-align `[0, ..., 0, a_M, ..., a_0]` so degree `slots - 1` preserves exact lower-degree polynomial:
						let lead = slots - used
						for k in 0..<used {
							staging[start + lead + k] = Element(vals[k])
						}
					case .ascending, .chebyshev:
						for k in 0..<used {
							staging[start + k] = Element(vals[k])
						}
					}
				}
			})

			let scratchBytes = align64(capacity * MemoryLayout<Element>.stride)

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + xk.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				guard n > 0 else { return }
				let subCtx = ctx.advancingWorkspace(by: scratchBytes)
				let xTmp = ws.assumingMemoryBound(to: Element.self)

				if xc == outCh {
					xk.render(subCtx, out)
				} else {
					xk.render(subCtx, out.sliceChannels(0..<1))
					let ch0 = UnsafePointer(out.channelPointer(0))
					for ch in 1..<outCh { Element.Copy(x: ch0, inc: 1, y: out.channelPointer(ch), inc: 1, length: n) }
				}

				withExtendedLifetime(bag) {
					let cBase = box.readPointer()
					for ch in 0..<outCh {
						let coeffs = cBase.advanced(by: (cc == 1 ? 0 : ch) * slots)
						let p = out.channelPointer(ch)
						Element.Copy(x: UnsafePointer(p), inc: 1, y: xTmp, inc: 1, length: n)
						switch mode {
						case .descending:
							if slots == 1 {
								Element.Fill(x: coeffs[0], y: p, inc: 1, length: n)
							} else {
								Element.EvaluatePolynomial(
									descendingCoeffs: coeffs,
									coeffInc: 1,
									degree: slots - 1,
									x: UnsafePointer(xTmp),
									inc: 1,
									y: p,
									inc: 1,
									length: n
								)
							}
						case .ascending:
							if slots == 1 {
								Element.Fill(x: coeffs[0], y: p, inc: 1, length: n)
							} else {
								Element.EvaluatePolynomialAscending(
									coeffs: coeffs,
									coeffInc: 1,
									degree: slots - 1,
									x: UnsafePointer(xTmp),
									inc: 1,
									y: p,
									inc: 1,
									length: n
								)
							}
						case .chebyshev:
							Element.EvaluateChebyshev(
								coeffs: coeffs,
								count: slots,
								x: UnsafePointer(xTmp),
								inc: 1,
								y: p,
								inc: 1,
								length: n
							)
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
				basis: basis,
				extract: extract
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Kr<AnyStream<Element>, Sig>(
					source: _weakenChildErased(source, targeting: ids),
					coefficients: coefficients,
					coeffChannelCount: coeffChannelCount,
					maxDegree: maxDegree,
					basis: basis,
					extract: extract
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func polynomial<S: Stream, C: Collection>(_ source: S, coefficients: C) -> PolynomialShaper.Kr<S, JustSignal<[Float64]>>
where C.Element == Float64 {
	let arr = Array(coefficients)
	return PolynomialShaper.Kr(source: source, coefficients: JustSignal(arr), coeffChannelCount: 1, maxDegree: max(1, arr.count), basis: .descending) { (0, $0) }
}

@_disfavoredOverload
public func polynomial<S: Stream>(_ source: S, coefficients: Float64...) -> PolynomialShaper.Kr<S, JustSignal<[Float64]>> {
	polynomial(source, coefficients: coefficients)
}

public func polynomial<S: Stream, C: Collection>(_ source: S, ascendingCoefficients coefficients: C) -> PolynomialShaper.Kr<S, JustSignal<[Float64]>>
where C.Element == Float64 {
	let arr = Array(coefficients)
	return PolynomialShaper.Kr(source: source, coefficients: JustSignal(arr), coeffChannelCount: 1, maxDegree: max(1, arr.count), basis: .ascending) { (0, $0) }
}

public func harmonics<S: Stream, C: Collection>(_ source: S, coefficients: C) -> PolynomialShaper.Kr<S, JustSignal<[Float64]>>
where C.Element == Float64 {
	let arr = Array(coefficients)
	return PolynomialShaper.Kr(source: source, coefficients: JustSignal(arr), coeffChannelCount: 1, maxDegree: max(1, arr.count), basis: .chebyshev) { (0, $0) }
}

@_disfavoredOverload
public func harmonics<S: Stream>(_ source: S, coefficients: Float64...) -> PolynomialShaper.Kr<S, JustSignal<[Float64]>> {
	harmonics(source, coefficients: coefficients)
}

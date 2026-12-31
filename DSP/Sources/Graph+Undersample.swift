//
//  Graph+Undersample.swift
//  MUTE.DSP — Rational-Factor Sub-Rate Evaluation & Interpolation (`Undersample.Ne`)
//

import Foundation
import Numerics

public enum Undersample {
	public enum Interpolation: Sendable, Hashable {
		case none
		case linear
		case quadratic
	}

	@usableFromInline
	final class SubRateState<Element: DSPScalar>: @unchecked Sendable {
		@usableFromInline let ring: SharedRingStorage<Element>
		@usableFromInline var nextSubSample: Int64 = .min

		@usableFromInline
		init(channels: Int, period: Int) throws {
			self.ring = try SharedRingStorage<Element>(channelCount: channels, period: period, backing: .heap)
		}
	}

	public struct Ne<Source: Stream>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let factor: Rational64
		public let smooth: Interpolation

		public init(source: Source, factor: Rational64, smooth: Interpolation = .linear) {
			self.source = source
			self.factor = factor
			self.smooth = smooth
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let ratio = Float64(factor.numerator) / Float64(max(1, factor.denominator))
			guard ratio.isFinite && ratio > 0 else {
				throw DSPError.invalidConfiguration("Undersample factor must be positive")
			}
			let subRate = sampleRate * ratio
			let subCap = max(4, Int((Float64(capacity) * ratio).rounded(.up)) + 8)
			let upstream = try source(sampleRate: subRate, capacity: subCap)
			let chCount = upstream.count
			let ringPeriod = max(32, subCap * 4)
			let state = try SubRateState<Element>(channels: chCount, period: ringPeriod)
			let scratchBytes = align64(chCount * subCap * MemoryLayout<Element>.stride)
			let mode = smooth

			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) {
					state.ring.clearAll()
					state.nextSubSample = .min
				}
				let n = ctx.frameCount
				let subStartExact = Float64(ctx.sampleTime) * ratio
				let subEndExact = Float64(ctx.sampleTime + Int64(n)) * ratio
				let neededMin = Int64(subStartExact.rounded(.down)) - 1
				let neededMax = Int64(subEndExact.rounded(.up)) + 2

				if state.nextSubSample == .min || neededMin < state.nextSubSample - Int64(ringPeriod) || neededMin > state.nextSubSample {
					state.nextSubSample = neededMin
				}
				while state.nextSubSample <= neededMax {
					let countToGen = min(subCap, Int(neededMax - state.nextSubSample + 1))
					let subBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: chCount, frameCount: countToGen, stride: countToGen)
					let subCtx = RenderContext<Element>(
						sampleTime: state.nextSubSample,
						frameCount: countToGen,
						flags: ctx.flags.subtracting(.reset),
						inputs: .empty,
						workspace: ws.advanced(by: scratchBytes)
					)
					upstream.render(subCtx, subBuf)
					state.ring.writeWindow(startSample: state.nextSubSample, from: PlanarBuffer(subBuf), frameCount: countToGen)
					state.nextSubSample += Int64(countToGen)
				}

				let p = state.ring.period
				for ch in 0..<chCount {
					let table = UnsafePointer(state.ring.base.advanced(by: ch * p))
					let dst = out.channelPointer(ch)
					for i in 0..<n {
						let pos = Float64(ctx.sampleTime + Int64(i)) * ratio
						let fl = pos.rounded(.down)
						let frac = Element(pos - fl)
						let idx0 = state.ring.positiveMod(Int64(fl))
						switch mode {
						case .none:
							dst[i] = table[idx0]
						case .linear:
							let idx1 = (idx0 + 1 == p) ? 0 : (idx0 + 1)
							let s0 = table[idx0]
							let s1 = table[idx1]
							dst[i] = s0 + frac * (s1 - s0)
						case .quadratic:
							let idxM1 = (idx0 == 0) ? (p - 1) : (idx0 - 1)
							let idx1 = (idx0 + 1 == p) ? 0 : (idx0 + 1)
							let ym1 = table[idxM1]
							let y0 = table[idx0]
							let y1 = table[idx1]
							let c0 = y0
							let c1 = Element(0.5) * (y1 - ym1)
							let c2 = Element(0.5) * (y1 + ym1) - y0
							dst[i] = c0 + frac * (c1 + frac * c2)
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), factor: factor, smooth: smooth)
		}
	}
}

public func undersample<S: Stream>(_ source: S, factor: Rational64, smooth: Undersample.Interpolation = .linear) -> Undersample.Ne<S> {
	Undersample.Ne(source: source, factor: factor, smooth: smooth)
}

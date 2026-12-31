//
//  Graph+Undersample.swift
//  MUTE.DSP — Rational-Factor Sub-Rate Evaluation & Vectorized Interpolation (`Undersample.Ne`)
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
			let subCap = max(8, Int((Float64(capacity) * ratio).rounded(.up)) + 8)
			let upstream = try source(sampleRate: subRate, capacity: subCap)
			let chCount = upstream.count
			let ringPeriod = max(32, subCap * 4)
			let state = try SubRateState<Element>(channels: chCount, period: ringPeriod)
			let subScratchBytes = align64(chCount * subCap * MemoryLayout<Element>.stride)
			let idxScratchBytes = align64(capacity * MemoryLayout<Element>.stride)
			let totalScratch = subScratchBytes + idxScratchBytes
			let mode = smooth

			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) {
					state.ring.clearAll()
					state.nextSubSample = .min
				}
				let n = ctx.frameCount
				guard n > 0 else { return }
				let subStartExact = Float64(ctx.sampleTime) * ratio
				let subEndExact = Float64(ctx.sampleTime + Int64(n)) * ratio
				let neededMin = Int64(subStartExact.rounded(.down)) - 1
				let neededMax = Int64(subEndExact.rounded(.up)) + 2

				if state.nextSubSample == .min {
					state.nextSubSample = (ctx.sampleTime >= 0) ? max(0, neededMin) : neededMin
				} else if neededMin < state.nextSubSample - Int64(ringPeriod) || neededMin > state.nextSubSample {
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
						workspace: ws.advanced(by: totalScratch)
					)
					upstream.render(subCtx, subBuf)
					state.ring.writeWindow(startSample: state.nextSubSample, from: PlanarBuffer(subBuf), frameCount: countToGen)
					state.nextSubSample += Int64(countToGen)
				}

				let winCount = Int(neededMax - neededMin + 1)
				let winBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: chCount, frameCount: winCount, stride: winCount)
				state.ring.readWindow(startSample: neededMin, into: winBuf, frameCount: winCount)

				let idxScratch = ws.advanced(by: subScratchBytes).assumingMemoryBound(to: Element.self)
				let initialOffset = Element(subStartExact - Float64(neededMin))
				let step = Element(ratio)
				Element.Ramp(initial: initialOffset, increment: step, result: idxScratch, inc: 1, length: n)

				switch mode {
				case .none:
					Element.floor(UnsafePointer(idxScratch), 1, idxScratch, 1, n)
					for ch in 0..<chCount {
						KSPDispatch.undersampleNearest(
							table: UnsafePointer(winBuf.channelPointer(ch)),
							indices: UnsafePointer(idxScratch),
							y: out.channelPointer(ch),
							length: n
						)
					}
				case .linear:
					for ch in 0..<chCount {
						Element.LinearInterpolate(
							table: UnsafePointer(winBuf.channelPointer(ch)),
							tableLength: winCount,
							indices: UnsafePointer(idxScratch),
							inc: 1,
							result: out.channelPointer(ch),
							inc: 1,
							length: n
						)
					}
				case .quadratic:
					for ch in 0..<chCount {
						Element.QuadraticInterpolate(
							table: UnsafePointer(winBuf.channelPointer(ch)),
							tableLength: winCount,
							indices: UnsafePointer(idxScratch),
							inc: 1,
							result: out.channelPointer(ch),
							inc: 1,
							length: n
						)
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

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Ne<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), factor: factor, smooth: smooth)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func undersample<S: Stream>(_ source: S, factor: Rational64, smooth: Undersample.Interpolation = .linear) -> Undersample.Ne<S> {
	Undersample.Ne(source: source, factor: factor, smooth: smooth)
}

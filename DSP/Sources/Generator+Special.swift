//
//  Generator+Special.swift
//  MUTE.DSP — Built-In Symbolic Time, Sample-Rate, Channel-Index & Silence Generators (`He`)
//

import Foundation

public enum Special {
	public enum Kind: Equatable, Sendable {
		case silence(Int)
		case channelIndex(Int)
		case elapsedSample
		case elapsedSecond
		case frameIndex
		case sampleRate
	}

	public struct He<Element: DSPScalar>: Stream, _GraphRewrite, Sendable {
		public let kind: Kind

		@inlinable
		public init(kind: Kind) {
			self.kind = kind
		}

		@inlinable
		public var count: Int {
			switch kind {
			case .silence(let c), .channelIndex(let c):
				return c
			case .elapsedSample, .elapsedSecond, .frameIndex, .sampleRate:
				return 1
			}
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let chCount = count
			guard chCount > 0 else { throw DSPError.invalidChannelCount(chCount) }
			let k = kind
			let invSR = Element(1.0 / sampleRate)
			let srVal = Element(sampleRate)

			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				let n = ctx.frameCount
				switch k {
				case .silence:
					out.clear(frames: n)
				case .channelIndex(let c):
					for ch in 0..<c {
						Element.Fill(x: Element(Float64(ch)), y: out.channelPointer(ch), inc: 1, length: n)
					}
				case .elapsedSample:
					Element.Ramp(initial: Element(Float64(ctx.sampleTime)), increment: 1, result: out.channelPointer(0), inc: 1, length: n)
				case .elapsedSecond:
					let t0 = Element(Float64(ctx.sampleTime) / sampleRate)
					Element.Ramp(initial: t0, increment: invSR, result: out.channelPointer(0), inc: 1, length: n)
				case .frameIndex:
					Element.Ramp(initial: .zero, increment: 1, result: out.channelPointer(0), inc: 1, length: n)
				case .sampleRate:
					Element.Fill(x: srVal, y: out.channelPointer(0), inc: 1, length: n)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {}
		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self { self }
	}
}

public let t: Special.He<Float64> = Special.He(kind: .elapsedSecond)
public let fs: Special.He<Float64> = Special.He(kind: .sampleRate)

@inlinable
public func elapsedSeconds<Element: DSPScalar>(_ type: Element.Type = Float64.self) -> Special.He<Element> {
	Special.He<Element>(kind: .elapsedSecond)
}

@inlinable
public func N<Element: DSPScalar>(_ type: Element.Type = Float64.self, count: Int) -> Special.He<Element> {
	Special.He<Element>(kind: .channelIndex(count))
}

@inlinable
public func N(count: Int) -> Special.He<Float64> {
	Special.He<Float64>(kind: .channelIndex(count))
}

@inlinable
public func φ<Element: DSPScalar>(_ type: Element.Type = Float64.self, count: Int) -> Special.He<Element> {
	Special.He<Element>(kind: .silence(count))
}

@inlinable
public func φ(count: Int) -> Special.He<Float64> {
	Special.He<Float64>(kind: .silence(count))
}

//
//  Comb.swift
//  MUTE.BSP — Feedback Comb (`cmb`) & Schroeder All-Pass (`apf`) Filters
//

import CoreMedia
import DSP
import Foundation
import KSP
import Signal
import Synchronization

public enum Echo {
	public struct Kr<Source: DSP.Stream, Lag: DSP.Duration, Control: Signal>: DSP.Stream, _GraphRewrite
	where Control.Element == (Lag, Float64) {
		public typealias Element = Source.Element
		public let source: Source
		public let period: any DSP.Duration
		public let control: Control

		public init(source: Source, period: any DSP.Duration, control: Control) {
			self.source = source
			self.period = period
			self.control = control
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let chCount = upstream.count
			let maxLagSamples = max(1, period.samples(sampleRate: sampleRate))
			let ring = Buffer(stream: chCount, period: capacity + maxLagSamples + 4)

			let offsetBox = Atomic<Int>(0)
			let weightBox = ScalarMailbox<Float64>(initial: 0.0)
			let bag = SubscriptionBag()
			bag.insert(control.subscribe { [weightBox] pair in
				let (lagVal, g) = pair
				offsetBox.store(max(0, lagVal.samples(sampleRate: sampleRate)), ordering: .releasing)
				weightBox.write(g)
			})

			let scratchBytes = align64(chCount * capacity * MemoryLayout<Float64>.stride)
			return DSP.Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) {
					Float64.Zero(x: ring.start, inc: 1, length: ring.stream * ring.period)
				}
				let n = ctx.frameCount
				let subCtx = ctx.advancingWorkspace(by: scratchBytes)
				let w = withExtendedLifetime(bag) { weightBox.read() }
				let off = offsetBox.load(ordering: .acquiring)
				let cursor = Int(ctx.sampleTime)

				if Element.self == Float64.self {
					upstream.render(subCtx, out)
					var wVar = w
					for ch in 0..<chCount {
						let ptr = UnsafeMutableRawPointer(out.channelPointer(ch)).assumingMemoryBound(to: Float64.self)
						periodic_lookup_with_update(
							ptr,
							ptr,
							ring.start.advanced(by: ch * ring.period),
							&wVar, 0,
							cursor,
							off,
							ring.period,
							n
						)
					}
				} else {
					upstream.render(subCtx, out)
					let f64Scratch = ws.assumingMemoryBound(to: Float64.self)
					var wVar = w
					for ch in 0..<chCount {
						let elemPtr = out.channelPointer(ch)
						let tmp = f64Scratch.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(elemPtr), inc: 1, y: tmp, inc: 1, length: n) }
						periodic_lookup_with_update(
							tmp,
							tmp,
							ring.start.advanced(by: ch * ring.period),
							&wVar, 0,
							cursor,
							off,
							ring.period,
							n
						)
						if n > 0 { Element.Copy(x: UnsafePointer(tmp), inc: 1, y: elemPtr, inc: 1, length: n) }
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), period: period, control: control)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Kr<AnyStream<Element>, Lag, Control>(source: _weakenChildErased(source, targeting: ids), period: period, control: control)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func filter<S: DSP.Stream, Lag: DSP.Duration, LagSig: Signal<Lag>, GainSig: Signal<Float64>>(
	_ source: S,
	cmb object: (lag: LagSig, gain: GainSig),
	period: any DSP.Duration
) -> Echo.Kr<S, Lag, CombineLatest2Signal<LagSig, GainSig>> {
	Echo.Kr(source: source, period: period, control: object.lag.combineLatest(object.gain))
}

public func filter<S: DSP.Stream, Lag: DSP.Duration, LagSig: Signal<Lag>, GainSig: Signal<Float64>>(
	_ source: S,
	apf object: (lag: LagSig, gain: GainSig),
	period: any DSP.Duration
) -> some DSP.Stream<S.Element> {
	let cached = Buffer.Lazy<S.Element>(source, history: period)
	let combed = filter(cached, cmb: object, period: period)
	let g2m1 = object.gain.map { S.Element(($0 * $0) - 1.0) }
	return DSP.fma(combed, g2m1, cached)
}

public func filter<S: DSP.Stream, Lag: DSP.Duration>(
	_ source: S,
	cmb object: (lag: Lag, gain: Float64)
) -> Echo.Kr<S, Lag, CombineLatest2Signal<JustSignal<Lag>, JustSignal<Float64>>> {
	filter(source, cmb: (JustSignal(object.lag), JustSignal(object.gain)), period: object.lag)
}

public func filter<S: DSP.Stream, Lag: DSP.Duration>(
	_ source: S,
	apf object: (lag: Lag, gain: Float64)
) -> some DSP.Stream<S.Element> {
	filter(source, apf: (JustSignal(object.lag), JustSignal(object.gain)), period: object.lag)
}

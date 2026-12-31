//
//  Adaptive+GSO.swift
//  MUTE.FSP — Adaptive Gram-Schmidt Orthogonalizer (`GSO.Residual`)
//

import Auxiliary
import CoreMedia
import DSP
import KSP
import Signal

public enum GSO {
	public struct Residual<Source: DSP.Stream, Sig: Signal<Float64>>: DSP.Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let signal: Sig

		public init(source: Source, signal: Sig) {
			self.source = source
			self.signal = signal
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let chCount = upstream.count
			let obj = Autorelease.Object(object: gso_create(chCount)) { gso_destroy($0) }

			let lamBox = ScalarMailbox<Float64>(initial: 0.99)
			let bag = SubscriptionBag()
			bag.insert(signal.subscribe { [lamBox] val in lamBox.write(val) })
			gso_lambda(obj.reference, lamBox.read())

			let f64Bytes = align64(chCount * capacity * MemoryLayout<Float64>.stride)
			return DSP.Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: f64Bytes + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) { gso_reset(obj.reference, 1.0) }
				let n = ctx.frameCount
				let lam = withExtendedLifetime(bag) { lamBox.read() }
				gso_lambda(obj.reference, lam)

				upstream.render(ctx.advancingWorkspace(by: f64Bytes), out)
				let f64Mem = ws.assumingMemoryBound(to: Float64.self)
				for ch in 0..<chCount {
					let src = out.channelPointer(ch)
					let dst = f64Mem.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
				}
				gso_residual(obj.reference, f64Mem, n, f64Mem, n, n)
				for ch in 0..<chCount {
					let src = f64Mem.advanced(by: ch * n)
					let dst = out.channelPointer(ch)
					if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), signal: signal)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Residual<AnyStream<Element>, Sig>(source: _weakenChildErased(source, targeting: ids), signal: signal)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func orthogonalize<S: DSP.Stream, Sig: Signal<Float64>>(_ source: S, λ signal: Sig) -> GSO.Residual<S, Sig> {
	GSO.Residual(source: source, signal: signal)
}

public func orthogonalize<S: DSP.Stream>(_ source: S, λ: Float64) -> GSO.Residual<S, JustSignal<Float64>> {
	orthogonalize(source, λ: JustSignal(λ))
}

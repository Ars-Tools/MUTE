//
//  Waveshape+Slerp.swift
//  MUTE.DSP — Quaternion Spherical Linear Interpolation (`Slerp.Kr`) via `KSP.slerp_*`
//

import Foundation
import Numerics
import Signal
import simd

public enum Slerp {
	public struct Kr<Source: Stream, SSig: Signal, TSig: Signal>: Stream, _GraphRewrite
	where SSig.Element == Quaternion256, TSig.Element == Quaternion256 {
		public typealias Element = Source.Element
		public let phasor: Source
		public let s: SSig
		public let t: TSig
		public let shortest: Bool

		public init(phasor: Source, s: SSig, t: TSig, shortest: Bool = true) {
			self.phasor = phasor
			self.s = s
			self.t = t
			self.shortest = shortest
		}

		@inlinable
		public var count: Int { 4 }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let pk = try phasor(sampleRate: sampleRate, capacity: capacity)
			guard pk.count == 1 else {
				throw DSPError.incompatibleChannelBroadcast(lhs: pk.count, rhs: 1)
			}
			let box = TripleBufferMailbox<SIMD4<Float64>>(repeating: SIMD4<Float64>(0, 0, 0, 1), count: 2)
			let bag = SubscriptionBag()
			bag.insert(s.subscribe { [box] q in box.writeElement(at: 0, q.vector) })
			bag.insert(t.subscribe { [box] q in box.writeElement(at: 1, q.vector) })
			let phBytes = align64(capacity * MemoryLayout<Element>.stride)
			let useShortest = shortest

			return Kernel(
				count: 4,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: phBytes + pk.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				guard n > 0 else { return }
				let phBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: n, stride: n)
				pk.render(ctx.advancingWorkspace(by: phBytes), phBuf)
				let ph = UnsafePointer(phBuf.channelPointer(0))

				withExtendedLifetime(bag) {
					let qPtr = box.readPointer()
					KSPDispatch.slerp(
						shortest: useShortest,
						q0: qPtr[0],
						q1: qPtr[1],
						x: ph,
						y0: out.channelPointer(0),
						y1: out.channelPointer(1),
						y2: out.channelPointer(2),
						y3: out.channelPointer(3),
						length: n
					)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(phasor, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(phasor: _weakenStreamBackEdges(phasor, targeting: ids), s: s, t: t, shortest: shortest)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(phasor, targeting: ids) {
				return Kr<AnyStream<Source.Element>, SSig, TSig>(phasor: _weakenChildErased(phasor, targeting: ids), s: s, t: t, shortest: shortest)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func slerp<S: Stream, SSig: Signal, TSig: Signal>(phasor: S, s: SSig, t: TSig, shortest: Bool = true) -> Slerp.Kr<S, SSig, TSig>
where SSig.Element == Quaternion256, TSig.Element == Quaternion256 {
	Slerp.Kr(phasor: phasor, s: s, t: t, shortest: shortest)
}

public func slerp<S: Stream>(phasor: S, s: Quaternion256, t: Quaternion256, shortest: Bool = true) -> Slerp.Kr<S, JustSignal<Quaternion256>, JustSignal<Quaternion256>> {
	Slerp.Kr(phasor: phasor, s: JustSignal(s), t: JustSignal(t), shortest: shortest)
}

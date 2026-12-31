//
//  Waveshape+Slerp.swift
//  MUTE.DSP — Quaternion Spherical Linear Interpolation (`Slerp.Kr`)
//

import Darwin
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

		public init(phasor: Source, s: SSig, t: TSig) {
			self.phasor = phasor
			self.s = s
			self.t = t
		}

		@inlinable
		public var count: Int { 4 }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let pk = try phasor(sampleRate: sampleRate, capacity: capacity)
			guard pk.count == 1 else {
				throw DSPError.incompatibleChannelBroadcast(lhs: pk.count, rhs: 1)
			}
			let box = TripleBufferMailbox<SIMD4<Float64>>(count: 2, repeating: SIMD4<Float64>(0, 0, 0, 1))
			let bag = SubscriptionBag()
			bag.insert(s.subscribe { [box] q in box.writeElement(at: 0, value: q.vector) })
			bag.insert(t.subscribe { [box] q in box.writeElement(at: 1, value: q.vector) })
			let phBytes = align64(capacity * MemoryLayout<Element>.stride)

			return Kernel(
				count: 4,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: phBytes + pk.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let phBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: n, stride: n)
				pk.render(ctx.advancingWorkspace(by: phBytes), phBuf)
				let ph = UnsafePointer(phBuf.channelPointer(0))

				withExtendedLifetime(bag) {
					let qPtr = box.readPointer()
					let q0 = simd_normalize(qPtr[0])
					var q1 = simd_normalize(qPtr[1])
					var d = simd_dot(q0, q1)
					if d < 0 {
						q1 = -q1
						d = -d
					}
					let c0 = out.channelPointer(0)
					let c1 = out.channelPointer(1)
					let c2 = out.channelPointer(2)
					let c3 = out.channelPointer(3)
					let useLinear = d > 0.9995
					let theta0 = useLinear ? 0.0 : Darwin.acos(min(1.0, d))
					let invSin0 = useLinear ? 1.0 : (1.0 / Darwin.sin(theta0))

					for i in 0..<n {
						let u = ph[i].float64Value
						let v: SIMD4<Float64>
						if useLinear {
							v = simd_normalize(q0 + u * (q1 - q0))
						} else {
							let s0 = Darwin.sin((1.0 - u) * theta0) * invSin0
							let s1 = Darwin.sin(u * theta0) * invSin0
							v = s0 * q0 + s1 * q1
						}
						c0[i] = Element(v.x)
						c1[i] = Element(v.y)
						c2[i] = Element(v.z)
						c3[i] = Element(v.w)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(phasor, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(phasor: _weakenStreamBackEdges(phasor, targeting: ids), s: s, t: t)
		}
	}
}

public func slerp<S: Stream, SSig: Signal, TSig: Signal>(phasor: S, s: SSig, t: TSig) -> Slerp.Kr<S, SSig, TSig>
where SSig.Element == Quaternion256, TSig.Element == Quaternion256 {
	Slerp.Kr(phasor: phasor, s: s, t: t)
}

public func slerp<S: Stream>(phasor: S, s: Quaternion256, t: Quaternion256) -> Slerp.Kr<S, JustSignal<Quaternion256>, JustSignal<Quaternion256>> {
	Slerp.Kr(phasor: phasor, s: JustSignal(s), t: JustSignal(t))
}

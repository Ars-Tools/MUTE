//
//  Mix+Poly.swift
//  MUTE.DSP — RT-Safe Polyphonic Voice Bank (`Poly.He`) with Zero GCD Thread Spawning & Workspace Scratch
//

import Foundation
import Signal
import Synchronization

public enum Poly {
	public struct He<Voice: Stream>: Stream, _GraphRewrite {
		public typealias Element = Voice.Element
		public let voices: [Voice]

		public init<C: Sequence>(_ voices: C) where C.Element == Voice {
			self.voices = Array(voices)
		}

		@inlinable
		public var count: Int {
			voices.reduce(1) { previewBroadcastCount($0, $1.count) }
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard !voices.isEmpty else { throw DSPError.invalidChannelCount(0) }
			let kernels = try voices.map { try $0(sampleRate: sampleRate, capacity: capacity) }
			var computedOutCh = kernels[0].count
			for k in kernels.dropFirst() {
				computedOutCh = try strictBroadcast(lhs: computedOutCh, rhs: k.count)
			}
			let outCh = computedOutCh
			let maxVoiceCh = kernels.map(\.count).max() ?? 1
			let maxVoiceWS = kernels.map(\.workspaceByteCount).max() ?? 0
			let voiceScratchBytes = align64(maxVoiceCh * capacity * MemoryLayout<Element>.stride)

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: voiceScratchBytes + maxVoiceWS
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let subCtx = ctx.advancingWorkspace(by: voiceScratchBytes)
				out.clear(frames: n)
				for k in kernels {
					let tmp = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: k.count, frameCount: n, stride: n)
					k.render(subCtx, tmp)
					for ch in 0..<outCh {
						let dst = out.channelPointer(ch)
						let src = UnsafePointer(tmp.channelPointer(k.count == 1 ? 0 : ch))
						Element.Add(x: UnsafePointer(dst), inc: 1, y: src, inc: 1, z: dst, inc: 1, length: n)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			for v in voices { _collectStreamAnchors(v, into: &anchors) }
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(voices.map { _weakenStreamBackEdges($0, targeting: ids) })
		}
	}
}

public func mix<S: Signal, Output: Sendable, Voice: Stream>(
	poly output: Int,
	each signal: S,
	allocate: (CompactMapSignal<S, Output>) -> Voice
) -> Poly.He<Voice> where S.Element == (Int, Output) {
	Poly.He((0..<output).map { idx in
		allocate(signal.compactMap { $0.0 == idx ? $0.1 : nil })
	})
}

public func mix<Q: Signal, P: Signal, O: Sendable, Voice: Stream>(
	poly output: Int,
	each signal: Q,
	allocate: (CompactMapSignal<FlatMapSignal<Q, HandleEventsSignal<MapSignal<P, (Int, O)>>>, O>) -> Voice
) -> Poly.He<Voice> where Q.Element == P, P.Element == O {
	let whole = Set(0..<output)
	let alloc = Mutex<Set<Int>>(.init())
	let routed = signal.flatMap(maxConcurrent: output) { inner -> HandleEventsSignal<MapSignal<P, (Int, O)>> in
		let index = alloc.withLock { used in
			let idx = whole.subtracting(used).min() ?? 0
			used.insert(idx)
			return idx
		}
		return inner.map { (index, $0) }.handleEvents(onCancel: {
			alloc.withLock { _ = $0.remove(index) }
		})
	}
	return mix(poly: output, each: routed, allocate: allocate)
}

public func mix<C: Collection, Voice: Stream>(
	poly output: C,
	allocate: (C.Element) -> Voice
) -> Poly.He<Voice> where C.Element: Signal {
	Poly.He(output.map(allocate))
}

public func mix<S: Sequence, Output: Sendable, Voice: Stream>(
	poly output: Int,
	signal: S,
	allocate: (AnySignal<Output>) -> Voice
) -> Poly.He<Voice> where S.Element == Output {
	mix(poly: output, each: signal.prefix(count: output)) {
		allocate($0.eraseToAnySignal())
	}
}

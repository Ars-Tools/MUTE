//
//  Adaptive+FTF.swift
//  MUTE.FSP — Fast Transversal Filter (`FTF.Residual`)
//

import Auxiliary
import CoreMedia
import DSP
import KSP
import Signal

public enum FTF {
	public struct Residual<Target: DSP.Stream, Source: DSP.Stream, Sig: Signal>: DSP.Stream, _GraphRewrite
	where Target.Element == Source.Element, Sig.Element == (Int, Float64) {
		public typealias Element = Source.Element
		public let target: Target
		public let source: Source
		public let signal: Sig
		public let order: Int

		public init(target: Target, source: Source, signal: Sig, order: Int) {
			self.target = target
			self.source = source
			self.signal = signal
			self.order = order
		}

		@inlinable
		public var count: Int { fspPreviewBroadcast(source.count, target.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try source(sampleRate: sampleRate, capacity: capacity)
			let yk = try target(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let yc = yk.count
			let outCh = try strictBroadcast(lhs: xc, rhs: yc)

			let filters = (0..<outCh).map { _ in
				Autorelease.Object(object: tfo_filter_create(order)) { tfo_filter_destroy($0) }
			}
			let mailbox = TripleBufferMailbox<Float64>(count: outCh, repeating: 0.99)
			let bag = SubscriptionBag()
			bag.insert(signal.subscribe { [mailbox] pair in
				mailbox.writeElement(at: pair.0, value: pair.1)
			})
			let initPtr = mailbox.readPointer()
			for ch in 0..<outCh {
				tfo_filter_lambda(filters[ch].reference, initPtr[ch])
			}

			let elemScratchBytes = align64((xc + yc) * capacity * MemoryLayout<Element>.stride)
			let f64ScratchBytes = align64((xc + yc + outCh) * capacity * MemoryLayout<Float64>.stride)
			let totalScratch = elemScratchBytes + f64ScratchBytes
			let childWS = max(xk.workspaceByteCount, yk.workspaceByteCount)

			return DSP.Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + childWS
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				if ctx.flags.contains(.reset) {
					for ch in 0..<outCh { tfo_filter_reset(filters[ch].reference) }
				}
				let n = ctx.frameCount
				let subCtx = ctx.advancingWorkspace(by: totalScratch)

				let (lamPtr, updated) = withExtendedLifetime(bag) { mailbox.acquireReadPointer() }
				if updated {
					for ch in 0..<outCh {
						tfo_filter_lambda(filters[ch].reference, lamPtr[ch])
					}
				}

				let xBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: xc, frameCount: n, stride: n)
				let yBuf = PlanarMutableBuffer<Element>.fromWorkspace(
					ws,
					byteOffset: xc * capacity * MemoryLayout<Element>.stride,
					channelCount: yc,
					frameCount: n,
					stride: n
				)
				xk.render(subCtx, xBuf)
				yk.render(subCtx, yBuf)

				let f64Base = ws.advanced(by: elemScratchBytes).assumingMemoryBound(to: Float64.self)
				let xF64 = f64Base
				let yF64 = f64Base.advanced(by: xc * n)
				let eF64 = f64Base.advanced(by: (xc + yc) * n)

				for ch in 0..<xc {
					let s = xBuf.channelPointer(ch)
					let d = xF64.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
				}
				for ch in 0..<yc {
					let s = yBuf.channelPointer(ch)
					let d = yF64.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
				}

				let xs = xc == 1 ? 0 : n
				let ys = yc == 1 ? 0 : n
				for ch in 0..<outCh {
					tfo_filter_error(
						filters[ch].reference,
						yF64.advanced(by: ch * ys),
						xF64.advanced(by: ch * xs),
						eF64.advanced(by: ch * n),
						n
					)
					let dst = out.channelPointer(ch)
					let src = eF64.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(target, into: &anchors)
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				target: _weakenStreamBackEdges(target, targeting: ids),
				source: _weakenStreamBackEdges(source, targeting: ids),
				signal: signal,
				order: order
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(target, targeting: ids)
				|| _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Residual<AnyStream<Element>, AnyStream<Element>, Sig>(
					target: _weakenChildErased(target, targeting: ids),
					source: _weakenChildErased(source, targeting: ids),
					signal: signal,
					order: order
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func residual<T: DSP.Stream, S: DSP.Stream, Sig: Signal<(Int, Float64)>>(
	target: T,
	source: S,
	ftf order: Int,
	λ: Sig
) -> FTF.Residual<T, S, Sig> where T.Element == S.Element {
	FTF.Residual(target: target, source: source, signal: λ, order: order)
}

public func residual<T: DSP.Stream, S: DSP.Stream>(
	target: T,
	source: S,
	ftf order: Int,
	λ: Float64
) -> FTF.Residual<T, S, SequenceSignal<IndexedRepeatSequence<Float64>>> where T.Element == S.Element {
	let c = fspPreviewBroadcast(source.count, target.count)
	return FTF.Residual(target: target, source: source, signal: IndexedRepeatSequence(element: λ, count: c).signal, order: order)
}

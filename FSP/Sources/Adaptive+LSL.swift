//
//  Adaptive+LSL.swift
//  MUTE.FSP — Least-Squares Lattice (`LSL.PARCOR`, `LSL.Residual`, `LSL.Error`)
//

import Auxiliary
import CoreMedia
import DSP
import KSP
import Signal

public enum LSL {
	public struct PARCOR<Source: DSP.Stream, Sig: Signal<Float64>>: DSP.Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let y₀: Source
		public let λ: Sig
		public let count: Int

		public init(y₀: Source, λ: Sig, count: Int) {
			self.y₀ = y₀
			self.λ = λ
			self.count = count
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard y₀.count == 1 else { throw DSPError.invalidChannelCount(y₀.count) }
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let yk = try y₀(sampleRate: sampleRate, capacity: capacity)
			let obj = Autorelease.Object(object: lsl_create(count)) { lsl_destroy($0) }

			let lamBox = ScalarMailbox<Float64>(initial: 0.99)
			let bag = SubscriptionBag()
			bag.insert(λ.subscribe { [lamBox] val in lamBox.write(val) })
			lsl_lambda(obj.reference, lamBox.read())

			let order = count
			let elemInBytes = align64(capacity * MemoryLayout<Element>.stride)
			let f64Bytes = align64((1 + order) * capacity * MemoryLayout<Float64>.stride)
			let totalScratch = elemInBytes + f64Bytes

			return DSP.Kernel(
				count: order,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + yk.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let lam = withExtendedLifetime(bag) { lamBox.read() }
				if ctx.flags.contains(.reset) { lsl_reset(obj.reference) }
				lsl_lambda(obj.reference, lam)

				let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: n, stride: n)
				yk.render(ctx.advancingWorkspace(by: totalScratch), inBuf)

				let f64In = ws.advanced(by: elemInBytes).assumingMemoryBound(to: Float64.self)
				let f64Out = f64In.advanced(by: n)
				let s = inBuf.channelPointer(0)
				if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: f64In, inc: 1, length: n) }

				lsl_p(obj.reference, f64In, f64Out, n, n)
				for ch in 0..<order {
					let dst = out.channelPointer(ch)
					let src = f64Out.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(y₀, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(y₀: _weakenStreamBackEdges(y₀, targeting: ids), λ: λ, count: count)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(y₀, targeting: ids) {
				return PARCOR<AnyStream<Element>, Sig>(y₀: _weakenChildErased(y₀, targeting: ids), λ: λ, count: count)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	public struct Residual<Source: DSP.Stream, Sig: Signal<(Int, Float64)>>: DSP.Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let y₀: Source
		public let λ: Sig
		public let order: Int

		public init(y₀: Source, λ: Sig, order: Int) {
			self.y₀ = y₀
			self.λ = λ
			self.order = order
		}

		@inlinable
		public var count: Int { y₀.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let yk = try y₀(sampleRate: sampleRate, capacity: capacity)
			let chCount = yk.count
			let objs = (0..<chCount).map { _ in
				Autorelease.Object(object: lsl_create(order)) { lsl_destroy($0) }
			}
			let mailbox = TripleBufferMailbox<Float64>(count: chCount, repeating: 0.99)
			let bag = SubscriptionBag()
			bag.insert(λ.subscribe { [mailbox] pair in mailbox.writeElement(at: pair.0, value: pair.1) })
			let initPtr = mailbox.readPointer()
			for ch in 0..<chCount { lsl_lambda(objs[ch].reference, initPtr[ch]) }

			let f64Bytes = align64(capacity * MemoryLayout<Float64>.stride)
			return DSP.Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: f64Bytes + yk.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				if ctx.flags.contains(.reset) {
					for ch in 0..<chCount { lsl_reset(objs[ch].reference) }
				}
				let (lamPtr, updated) = withExtendedLifetime(bag) { mailbox.acquireReadPointer() }
				if updated {
					for ch in 0..<chCount { lsl_lambda(objs[ch].reference, lamPtr[ch]) }
				}
				yk.render(ctx.advancingWorkspace(by: f64Bytes), out)
				let tmp = ws.assumingMemoryBound(to: Float64.self)
				for ch in 0..<chCount {
					let p = out.channelPointer(ch)
					if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: tmp, inc: 1, length: n) }
					lsl_r(objs[ch].reference, tmp, tmp, n)
					if n > 0 { Element.Copy(x: UnsafePointer(tmp), inc: 1, y: p, inc: 1, length: n) }
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(y₀, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(y₀: _weakenStreamBackEdges(y₀, targeting: ids), λ: λ, order: order)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(y₀, targeting: ids) {
				return Residual<AnyStream<Element>, Sig>(y₀: _weakenChildErased(y₀, targeting: ids), λ: λ, order: order)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	public struct Error<Target: DSP.Stream, Source: DSP.Stream, Sig: Signal<(Int, Float64)>>: DSP.Stream, _GraphRewrite
	where Target.Element == Source.Element {
		public typealias Element = Source.Element
		public let d₀: Target
		public let y₀: Source
		public let λ: Sig
		public let order: Int

		public init(d₀: Target, y₀: Source, λ: Sig, order: Int) {
			self.d₀ = d₀
			self.y₀ = y₀
			self.λ = λ
			self.order = order
		}

		@inlinable
		public var count: Int { fspPreviewBroadcast(d₀.count, y₀.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let dk = try d₀(sampleRate: sampleRate, capacity: capacity)
			let yk = try y₀(sampleRate: sampleRate, capacity: capacity)
			let dc = dk.count
			let yc = yk.count
			let outCh = try strictBroadcast(lhs: dc, rhs: yc)

			let objs = (0..<outCh).map { _ in
				Autorelease.Object(object: lsl_create(order)) { lsl_destroy($0) }
			}
			let mailbox = TripleBufferMailbox<Float64>(count: outCh, repeating: 0.99)
			let bag = SubscriptionBag()
			bag.insert(λ.subscribe { [mailbox] pair in mailbox.writeElement(at: pair.0, value: pair.1) })
			let initPtr = mailbox.readPointer()
			for ch in 0..<outCh { lsl_lambda(objs[ch].reference, initPtr[ch]) }

			let elemBytes = align64((dc + yc) * capacity * MemoryLayout<Element>.stride)
			let f64Bytes = align64((dc + yc + outCh) * capacity * MemoryLayout<Float64>.stride)
			let totalScratch = elemBytes + f64Bytes
			let childWS = max(dk.workspaceByteCount, yk.workspaceByteCount)

			return DSP.Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + childWS
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let subCtx = ctx.advancingWorkspace(by: totalScratch)
				if ctx.flags.contains(.reset) {
					for ch in 0..<outCh { lsl_reset(objs[ch].reference) }
				}
				let (lamPtr, updated) = withExtendedLifetime(bag) { mailbox.acquireReadPointer() }
				if updated {
					for ch in 0..<outCh { lsl_lambda(objs[ch].reference, lamPtr[ch]) }
				}

				let dBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: dc, frameCount: n, stride: n)
				let yBuf = PlanarMutableBuffer<Element>.fromWorkspace(
					ws,
					byteOffset: dc * capacity * MemoryLayout<Element>.stride,
					channelCount: yc,
					frameCount: n,
					stride: n
				)
				dk.render(subCtx, dBuf)
				yk.render(subCtx, yBuf)

				let f64Base = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
				let dF64 = f64Base
				let yF64 = f64Base.advanced(by: dc * n)
				let eF64 = f64Base.advanced(by: (dc + yc) * n)

				for ch in 0..<dc {
					let s = dBuf.channelPointer(ch)
					let d = dF64.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
				}
				for ch in 0..<yc {
					let s = yBuf.channelPointer(ch)
					let d = yF64.advanced(by: ch * n)
					if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
				}

				let ds = dc == 1 ? 0 : n
				let ys = yc == 1 ? 0 : n
				for ch in 0..<outCh {
					lsl_e(
						objs[ch].reference,
						yF64.advanced(by: ch * ys),
						dF64.advanced(by: ch * ds),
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
			_collectStreamAnchors(d₀, into: &anchors)
			_collectStreamAnchors(y₀, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				d₀: _weakenStreamBackEdges(d₀, targeting: ids),
				y₀: _weakenStreamBackEdges(y₀, targeting: ids),
				λ: λ,
				order: order
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(d₀, targeting: ids)
				|| _streamContainsDirectClassAnchor(y₀, targeting: ids) {
				return Error<AnyStream<Element>, AnyStream<Element>, Sig>(
					d₀: _weakenChildErased(d₀, targeting: ids),
					y₀: _weakenChildErased(y₀, targeting: ids),
					λ: λ,
					order: order
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func kernel<S: DSP.Stream, Sig: Signal<Float64>>(target: S, rls order: Int, λ: Sig) -> LSL.PARCOR<S, Sig> {
	LSL.PARCOR(y₀: target, λ: λ, count: order)
}

public func kernel<S: DSP.Stream>(target: S, rls order: Int, λ: Float64) -> LSL.PARCOR<S, JustSignal<Float64>> {
	LSL.PARCOR(y₀: target, λ: JustSignal(λ), count: order)
}

public func residual<S: DSP.Stream, Sig: Signal<(Int, Float64)>>(target: S, rls order: Int, λ: Sig) -> LSL.Residual<S, Sig> {
	LSL.Residual(y₀: target, λ: λ, order: order)
}

public func residual<S: DSP.Stream, Sig: Signal<Float64>>(
	target: S,
	rls order: Int,
	λ: Sig
) -> LSL.Residual<S, FlatMapSequenceSignal<Sig, IndexedRepeatSequence<Float64>>> {
	LSL.Residual(y₀: target, λ: λ.repeat(count: target.count), order: order)
}

public func residual<S: DSP.Stream, Seq: Sequence<Float64>>(
	target: S,
	rls order: Int,
	λ: Seq
) -> LSL.Residual<S, SequenceSignal<Array<(Int, Float64)>>> {
	LSL.Residual(y₀: target, λ: λ.fspPrefixSignal(count: target.count), order: order)
}

public func residual<S: DSP.Stream>(
	target: S,
	rls order: Int,
	λ: Float64
) -> LSL.Residual<S, SequenceSignal<IndexedRepeatSequence<Float64>>> {
	LSL.Residual(y₀: target, λ: IndexedRepeatSequence(element: λ, count: target.count).signal, order: order)
}

public func residual<T: DSP.Stream, S: DSP.Stream, Sig: Signal<(Int, Float64)>>(
	target: T,
	source: S,
	lsl order: Int,
	λ: Sig
) -> LSL.Error<T, S, Sig> where T.Element == S.Element {
	LSL.Error(d₀: target, y₀: source, λ: λ, order: order)
}

public func residual<T: DSP.Stream, S: DSP.Stream, Sig: Signal<Float64>>(
	target: T,
	source: S,
	lsl order: Int,
	λ: Sig
) -> LSL.Error<T, S, FlatMapSequenceSignal<Sig, IndexedRepeatSequence<Float64>>> where T.Element == S.Element {
	let c = fspPreviewBroadcast(target.count, source.count)
	return LSL.Error(d₀: target, y₀: source, λ: μOrLambda(λ, count: c), order: order)
}

@inlinable
func μOrLambda<Sig: Signal<Float64>>(_ s: Sig, count: Int) -> FlatMapSequenceSignal<Sig, IndexedRepeatSequence<Float64>> {
	s.repeat(count: count)
}

public func residual<T: DSP.Stream, S: DSP.Stream, Seq: Sequence<Float64>>(
	target: T,
	source: S,
	lsl order: Int,
	λ: Seq
) -> LSL.Error<T, S, SequenceSignal<Array<(Int, Float64)>>> where T.Element == S.Element {
	let c = fspPreviewBroadcast(target.count, source.count)
	return LSL.Error(d₀: target, y₀: source, λ: λ.fspPrefixSignal(count: c), order: order)
}

public func residual<T: DSP.Stream, S: DSP.Stream>(
	target: T,
	source: S,
	lsl order: Int,
	λ: Float64
) -> LSL.Error<T, S, SequenceSignal<IndexedRepeatSequence<Float64>>> where T.Element == S.Element {
	let c = fspPreviewBroadcast(target.count, source.count)
	return LSL.Error(d₀: target, y₀: source, λ: IndexedRepeatSequence(element: λ, count: c).signal, order: order)
}

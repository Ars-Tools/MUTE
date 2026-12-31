//
//  Adaptive+GAL.swift
//  MUTE.FSP — Gradient Adaptive Lattice (`GAL.PARCOR`, `GAL.Residual`, `GAL.Error`)
//

import Auxiliary
import CoreMedia
import DSP
import KSP
import Signal

public enum GAL {
	public struct PARCOR<Source: DSP.Stream, Sig: Signal<Float64>>: DSP.Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let y₀: Source
		public let μ: Sig
		public let count: Int

		public init(y₀: Source, μ: Sig, count: Int) {
			self.y₀ = y₀
			self.μ = μ
			self.count = count
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard y₀.count == 1 else { throw DSPError.invalidChannelCount(y₀.count) }
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let yk = try y₀(sampleRate: sampleRate, capacity: capacity)
			let obj = Autorelease.Object(object: gal_create(count)) { gal_destroy($0) }

			let muBox = ScalarMailbox<Float64>(initial: 0.0)
			let bag = SubscriptionBag()
			bag.insert(μ.subscribe { [muBox] val in muBox.write(val) })
			gal_mu(obj.reference, muBox.read())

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
				let muVal = withExtendedLifetime(bag) { muBox.read() }
				if ctx.flags.contains(.reset) { gal_reset(obj.reference) }
				gal_mu(obj.reference, muVal)

				let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: n, stride: n)
				yk.render(ctx.advancingWorkspace(by: totalScratch), inBuf)

				let f64In = ws.advanced(by: elemInBytes).assumingMemoryBound(to: Float64.self)
				let f64Out = f64In.advanced(by: n)
				let s = inBuf.channelPointer(0)
				if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: f64In, inc: 1, length: n) }

				gal_p(obj.reference, f64In, f64Out, n, n)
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
			Self(y₀: _weakenStreamBackEdges(y₀, targeting: ids), μ: μ, count: count)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(y₀, targeting: ids) {
				return PARCOR<AnyStream<Element>, Sig>(y₀: _weakenChildErased(y₀, targeting: ids), μ: μ, count: count)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	public struct Residual<Source: DSP.Stream, Sig: Signal<(Int, Float64)>>: DSP.Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let y₀: Source
		public let μ: Sig
		public let order: Int

		public init(y₀: Source, μ: Sig, order: Int) {
			self.y₀ = y₀
			self.μ = μ
			self.order = order
		}

		@inlinable
		public var count: Int { y₀.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let yk = try y₀(sampleRate: sampleRate, capacity: capacity)
			let chCount = yk.count
			let objs = (0..<chCount).map { _ in
				Autorelease.Object(object: gal_create(order)) { gal_destroy($0) }
			}
			let mailbox = TripleBufferMailbox<Float64>(count: chCount, repeating: 0.0)
			let bag = SubscriptionBag()
			bag.insert(μ.subscribe { [mailbox] pair in mailbox.writeElement(at: pair.0, value: pair.1) })
			let initPtr = mailbox.readPointer()
			for ch in 0..<chCount { gal_mu(objs[ch].reference, initPtr[ch]) }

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
					for ch in 0..<chCount { gal_reset(objs[ch].reference) }
				}
				let (muPtr, updated) = withExtendedLifetime(bag) { mailbox.acquireReadPointer() }
				if updated {
					for ch in 0..<chCount { gal_mu(objs[ch].reference, muPtr[ch]) }
				}
				yk.render(ctx.advancingWorkspace(by: f64Bytes), out)
				let tmp = ws.assumingMemoryBound(to: Float64.self)
				for ch in 0..<chCount {
					let p = out.channelPointer(ch)
					if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: tmp, inc: 1, length: n) }
					gal_r(objs[ch].reference, tmp, tmp, n)
					if n > 0 { Element.Copy(x: UnsafePointer(tmp), inc: 1, y: p, inc: 1, length: n) }
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(y₀, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(y₀: _weakenStreamBackEdges(y₀, targeting: ids), μ: μ, order: order)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(y₀, targeting: ids) {
				return Residual<AnyStream<Element>, Sig>(y₀: _weakenChildErased(y₀, targeting: ids), μ: μ, order: order)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	public struct Error<Target: DSP.Stream, Source: DSP.Stream, Sig: Signal<(Int, Float64)>>: DSP.Stream, _GraphRewrite
	where Target.Element == Source.Element {
		public typealias Element = Source.Element
		public let d₀: Target
		public let y₀: Source
		public let μ: Sig
		public let order: Int

		public init(d₀: Target, y₀: Source, μ: Sig, order: Int) {
			self.d₀ = d₀
			self.y₀ = y₀
			self.μ = μ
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
				Autorelease.Object(object: gal_create(order)) { gal_destroy($0) }
			}
			let mailbox = TripleBufferMailbox<Float64>(count: outCh, repeating: 0.0)
			let bag = SubscriptionBag()
			bag.insert(μ.subscribe { [mailbox] pair in mailbox.writeElement(at: pair.0, value: pair.1) })
			let initPtr = mailbox.readPointer()
			for ch in 0..<outCh { gal_mu(objs[ch].reference, initPtr[ch]) }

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
					for ch in 0..<outCh { gal_reset(objs[ch].reference) }
				}
				let (muPtr, updated) = withExtendedLifetime(bag) { mailbox.acquireReadPointer() }
				if updated {
					for ch in 0..<outCh { gal_mu(objs[ch].reference, muPtr[ch]) }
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
					gal_e(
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
				μ: μ,
				order: order
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(d₀, targeting: ids)
				|| _streamContainsDirectClassAnchor(y₀, targeting: ids) {
				return Error<AnyStream<Element>, AnyStream<Element>, Sig>(
					d₀: _weakenChildErased(d₀, targeting: ids),
					y₀: _weakenChildErased(y₀, targeting: ids),
					μ: μ,
					order: order
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func parcor<S: DSP.Stream, Sig: Signal<Float64>>(target: S, sgd order: Int, μ: Sig) -> GAL.PARCOR<S, Sig> {
	GAL.PARCOR(y₀: target, μ: μ, count: order)
}

public func parcor<S: DSP.Stream>(target: S, sgd order: Int, μ: Float64) -> GAL.PARCOR<S, JustSignal<Float64>> {
	GAL.PARCOR(y₀: target, μ: JustSignal(μ), count: order)
}

public func residual<S: DSP.Stream, Sig: Signal<(Int, Float64)>>(target: S, sgd order: Int, μ: Sig) -> GAL.Residual<S, Sig> {
	GAL.Residual(y₀: target, μ: μ, order: order)
}

public func residual<S: DSP.Stream, Sig: Signal<Float64>>(
	target: S,
	sgd order: Int,
	μ: Sig
) -> GAL.Residual<S, FlatMapSequenceSignal<Sig, IndexedRepeatSequence<Float64>>> {
	GAL.Residual(y₀: target, μ: μ.repeat(count: target.count), order: order)
}

public func residual<S: DSP.Stream, Seq: Sequence<Float64>>(
	target: S,
	sgd order: Int,
	μ: Seq
) -> GAL.Residual<S, SequenceSignal<Array<(Int, Float64)>>> {
	GAL.Residual(y₀: target, μ: μ.fspPrefixSignal(count: target.count), order: order)
}

public func residual<S: DSP.Stream>(
	target: S,
	sgd order: Int,
	μ: Float64
) -> GAL.Residual<S, SequenceSignal<IndexedRepeatSequence<Float64>>> {
	GAL.Residual(y₀: target, μ: IndexedRepeatSequence(element: μ, count: target.count).signal, order: order)
}

public func residual<T: DSP.Stream, S: DSP.Stream, Sig: Signal<(Int, Float64)>>(
	target: T,
	source: S,
	gal order: Int,
	μ: Sig
) -> GAL.Error<T, S, Sig> where T.Element == S.Element {
	GAL.Error(d₀: target, y₀: source, μ: μ, order: order)
}

public func residual<T: DSP.Stream, S: DSP.Stream, Sig: Signal<Float64>>(
	target: T,
	source: S,
	gal order: Int,
	μ: Sig
) -> GAL.Error<T, S, FlatMapSequenceSignal<Sig, IndexedRepeatSequence<Float64>>> where T.Element == S.Element {
	let c = fspPreviewBroadcast(target.count, source.count)
	return GAL.Error(d₀: target, y₀: source, μ: μ.repeat(count: c), order: order)
}

public func residual<T: DSP.Stream, S: DSP.Stream, Seq: Sequence<Float64>>(
	target: T,
	source: S,
	gal order: Int,
	μ: Seq
) -> GAL.Error<T, S, SequenceSignal<Array<(Int, Float64)>>> where T.Element == S.Element {
	let c = fspPreviewBroadcast(target.count, source.count)
	return GAL.Error(d₀: target, y₀: source, μ: μ.fspPrefixSignal(count: c), order: order)
}

public func residual<T: DSP.Stream, S: DSP.Stream>(
	target: T,
	source: S,
	gal order: Int,
	μ: Float64
) -> GAL.Error<T, S, SequenceSignal<IndexedRepeatSequence<Float64>>> where T.Element == S.Element {
	let c = fspPreviewBroadcast(target.count, source.count)
	return GAL.Error(d₀: target, y₀: source, μ: IndexedRepeatSequence(element: μ, count: c).signal, order: order)
}

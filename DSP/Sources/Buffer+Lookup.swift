//
//  Buffer+Lookup.swift
//  MUTE.DSP — Delay (`[delay:]`), Elapsed Time (`[elapse]`), and Normalized Phase (`(phasor:)`) Lookups
//

import Foundation

// MARK: - `Buffer` & `Buffer.Static` Conformance to `BufferReadable`

extension Buffer: BufferReadable {
	public typealias Sample = Float64
	@inlinable public var streamCount: Int { stream }

	public func _compileRingReader(
		sampleRate: Float64,
		capacity: Int
	) throws -> (
		count: Int,
		ring: SharedRingStorage<Float64>,
		prepare: @Sendable (RenderContext<Float64>) -> Void
	) {
		try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
		guard stream > 0 else { throw DSPError.invalidChannelCount(stream) }
		let ring = try SharedRingStorage<Float64>(channelCount: stream, period: Swift.max(1, period), backing: .heap)
		Float64.Copy(x: UnsafePointer(start), inc: 1, y: ring.base, inc: 1, length: stream * period)
		return (stream, ring, { _ in })
	}
}

extension Buffer.Static: BufferReadable {
	public typealias Sample = Element
	@inlinable public var streamCount: Int { count }

	public func _compileRingReader(
		sampleRate: Float64,
		capacity: Int
	) throws -> (
		count: Int,
		ring: SharedRingStorage<Element>,
		prepare: @Sendable (RenderContext<Element>) -> Void
	) {
		try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
		guard count > 0 else { throw DSPError.invalidChannelCount(count) }
		return (count, storage, { _ in })
	}
}

@inlinable
func _collectReadableAnchors<R: BufferReadable>(_ source: R, into anchors: inout [any _GraphAnchorNode]) {
	if let rw = source as? any _GraphRewrite {
		rw._collectAnchors(into: &anchors)
	}
}

@inlinable
func _weakenReadableBackEdges<R: BufferReadable>(_ source: R, targeting ids: Set<ObjectIdentifier>) -> R {
	if ids.isEmpty { return source }
	if let rw = source as? any _GraphRewrite,
	   let same = rw._weakeningBackEdges(targeting: ids) as? R {
		return same
	}
	return source
}

@inlinable
func _readableNeedsTapErasure<R: BufferReadable>(_ source: R, targeting ids: Set<ObjectIdentifier>) -> Buffer.Tap<R.Sample>? {
	if ids.isEmpty { return nil }
	if let lazy = source as? Buffer.Lazy<R.Sample>, ids.contains(lazy._anchorID) {
		return lazy.tap
	}
	return nil
}

// MARK: - Immutable Lookup AST Structs (`Ne` / `Ar` + `_GraphRewrite`)

extension Buffer {
	/// Fixed-duration circular delay read (`buf[delay: 0.1]` or `buf[delay: 64 as Samples]`).
	public struct FixedDelay<Source: BufferReadable, Lag: Duration>: Stream, _GraphRewrite {
		public typealias Element = Source.Sample
		public let source: Source
		public let delay: Lag

		public init(source: Source, delay: Lag) {
			self.source = source
			self.delay = delay
		}

		@inlinable
		public var count: Int { source.streamCount }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let (chCount, ring, prepare) = try source._compileRingReader(sampleRate: sampleRate, capacity: capacity)
			let exactLag = max(0.0, delay.exactSamples(sampleRate: sampleRate))
			let intLag = Int64(exactLag.rounded(.toNearestOrAwayFromZero))
			let isIntegerSample = abs(exactLag - Float64(intLag)) < 1e-9

			if isIntegerSample {
				return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
					prepare(ctx)
					ring.readWindow(startSample: ctx.sampleTime - intLag, into: out, frameCount: ctx.frameCount)
				}
			} else {
				let posBytes = align64(capacity * MemoryLayout<Element>.stride)
				let p = Int64(ring.period)
				let pf = Float64(ring.period)
				let invP = 1.0 / pf
				let incPhase = Element(invP)
				return Kernel(
					count: chCount,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: posBytes
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					prepare(ctx)
					let n = ctx.frameCount
					guard n > 0 else { return }
					let posPtr = ws.assumingMemoryBound(to: Element.self)
					var wrappedStart = (Float64(ctx.sampleTime % p) - exactLag).truncatingRemainder(dividingBy: pf)
					if wrappedStart < 0 { wrappedStart += pf }
					Element.Ramp(initial: Element(wrappedStart * invP), increment: incPhase, result: posPtr, inc: 1, length: n)
					ring.lookupPhase01(
						phase01: UnsafePointer(posPtr),
						phaseChannelStride: 0,
						into: out,
						frameCount: n
					)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectReadableAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenReadableBackEdges(source, targeting: ids), delay: delay)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if let tap = _readableNeedsTapErasure(source, targeting: ids) {
				return FixedDelay<Buffer.Tap<Element>, Lag>(source: tap, delay: delay)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// Audio-rate dynamic delay lookup (`buf[delay: delayStream]` in seconds).
	public struct DynamicDelay<Source: BufferReadable, DelayStream: Stream>: Stream, _GraphRewrite
	where Source.Sample == DelayStream.Element {
		public typealias Element = Source.Sample
		public let source: Source
		public let delay: DelayStream

		public init(source: Source, delay: DelayStream) {
			self.source = source
			self.delay = delay
		}

		@inlinable
		public var count: Int { previewBroadcastCount(source.streamCount, delay.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let (srcCh, ring, prepare) = try source._compileRingReader(sampleRate: sampleRate, capacity: capacity)
			let delayKernel = try delay(sampleRate: sampleRate, capacity: capacity)
			let outCh = try strictBroadcast(lhs: srcCh, rhs: delayKernel.count)
			let delayCh = delayKernel.count
			let scratchBytes = align64((delayCh + 1) * capacity * MemoryLayout<Element>.stride)
			let p = Int64(ring.period)
			let invP = 1.0 / Float64(ring.period)
			let incPhase = Element(invP)
			let negSRDivP = Element(-sampleRate * invP)

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + delayKernel.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				prepare(ctx)
				let n = ctx.frameCount
				guard n > 0 else { return }
				let delayBuf = PlanarMutableBuffer<Element>.fromWorkspace(
					ws,
					byteOffset: 0,
					channelCount: delayCh,
					frameCount: n,
					stride: n
				)
				let rampPtr = ws.assumingMemoryBound(to: Element.self).advanced(by: delayCh * n)
				delayKernel.render(ctx.advancingWorkspace(by: scratchBytes), delayBuf)
				let tMod = ctx.sampleTime % p
				let startPhase = Float64(tMod >= 0 ? tMod : tMod + p) * invP
				Element.Ramp(initial: Element(startPhase), increment: incPhase, result: rampPtr, inc: 1, length: n)

				for ch in 0..<delayCh {
					let dp = delayBuf.channelPointer(ch)
					Element.FMA(x: UnsafePointer(dp), inc: 1, scalarY: negSRDivP, z: UnsafePointer(rampPtr), inc: 1, w: dp, inc: 1, length: n)
				}
				let posStride = (delayCh == 1 && outCh > 1) ? 0 : n
				ring.lookupPhase01(
					phase01: UnsafePointer(delayBuf.channelPointer(0)),
					phaseChannelStride: posStride,
					into: out,
					frameCount: n
				)
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectReadableAnchors(source, into: &anchors)
			_collectStreamAnchors(delay, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				source: _weakenReadableBackEdges(source, targeting: ids),
				delay: _weakenStreamBackEdges(delay, targeting: ids)
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if let tap = _readableNeedsTapErasure(source, targeting: ids) {
				return DynamicDelay<Buffer.Tap<Element>, AnyStream<Element>>(
					source: tap,
					delay: _weakenChildErased(delay, targeting: ids)
				)
			}
			if _streamContainsDirectClassAnchor(delay, targeting: ids) {
				return DynamicDelay<Source, AnyStream<Element>>(
					source: _weakenReadableBackEdges(source, targeting: ids),
					delay: _weakenChildErased(delay, targeting: ids)
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// Audio-rate absolute elapsed-time lookup (`buf[t - 0.25]`).
	public struct Elapse<Source: BufferReadable, ElapseStream: Stream>: Stream, _GraphRewrite
	where Source.Sample == ElapseStream.Element {
		public typealias Element = Source.Sample
		public let source: Source
		public let elapse: ElapseStream

		public init(source: Source, elapse: ElapseStream) {
			self.source = source
			self.elapse = elapse
		}

		@inlinable
		public var count: Int { previewBroadcastCount(source.streamCount, elapse.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let (srcCh, ring, prepare) = try source._compileRingReader(sampleRate: sampleRate, capacity: capacity)
			let elapseKernel = try elapse(sampleRate: sampleRate, capacity: capacity)
			let outCh = try strictBroadcast(lhs: srcCh, rhs: elapseKernel.count)
			let elCh = elapseKernel.count
			let scratchBytes = align64(elCh * capacity * MemoryLayout<Element>.stride)
			let srDivP = Element(sampleRate / Float64(ring.period))

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + elapseKernel.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				prepare(ctx)
				let n = ctx.frameCount
				guard n > 0 else { return }
				let elBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: elCh, frameCount: n, stride: n)
				elapseKernel.render(ctx.advancingWorkspace(by: scratchBytes), elBuf)
				for ch in 0..<elCh {
					let p = elBuf.channelPointer(ch)
					Element.Scale(x: UnsafePointer(p), inc: 1, y: srDivP, z: p, inc: 1, length: n)
				}
				let posStride = (elCh == 1 && outCh > 1) ? 0 : n
				ring.lookupPhase01(
					phase01: UnsafePointer(elBuf.channelPointer(0)),
					phaseChannelStride: posStride,
					into: out,
					frameCount: n
				)
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectReadableAnchors(source, into: &anchors)
			_collectStreamAnchors(elapse, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				source: _weakenReadableBackEdges(source, targeting: ids),
				elapse: _weakenStreamBackEdges(elapse, targeting: ids)
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if let tap = _readableNeedsTapErasure(source, targeting: ids) {
				return Elapse<Buffer.Tap<Element>, AnyStream<Element>>(
					source: tap,
					elapse: _weakenChildErased(elapse, targeting: ids)
				)
			}
			if _streamContainsDirectClassAnchor(elapse, targeting: ids) {
				return Elapse<Source, AnyStream<Element>>(
					source: _weakenReadableBackEdges(source, targeting: ids),
					elapse: _weakenChildErased(elapse, targeting: ids)
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	/// Normalized `[0, 1)` periodic wavetable/ring lookup (`buf(phasor: p)`).
	public struct Cursor<Source: BufferReadable, PhasorStream: Stream>: Stream, _GraphRewrite
	where Source.Sample == PhasorStream.Element {
		public typealias Element = Source.Sample
		public let source: Source
		public let phasor: PhasorStream

		public init(source: Source, phasor: PhasorStream) {
			self.source = source
			self.phasor = phasor
		}

		@inlinable
		public var count: Int { previewBroadcastCount(source.streamCount, phasor.count) }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let (srcCh, ring, prepare) = try source._compileRingReader(sampleRate: sampleRate, capacity: capacity)
			let phasorKernel = try phasor(sampleRate: sampleRate, capacity: capacity)
			let outCh = try strictBroadcast(lhs: srcCh, rhs: phasorKernel.count)
			let phCh = phasorKernel.count
			let scratchBytes = align64(phCh * capacity * MemoryLayout<Element>.stride)

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + phasorKernel.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				prepare(ctx)
				let n = ctx.frameCount
				guard n > 0 else { return }
				let phBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: phCh, frameCount: n, stride: n)
				phasorKernel.render(ctx.advancingWorkspace(by: scratchBytes), phBuf)
				let posStride = (phCh == 1 && outCh > 1) ? 0 : n
				ring.lookupPhase01(
					phase01: UnsafePointer(phBuf.channelPointer(0)),
					phaseChannelStride: posStride,
					into: out,
					frameCount: n
				)
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectReadableAnchors(source, into: &anchors)
			_collectStreamAnchors(phasor, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				source: _weakenReadableBackEdges(source, targeting: ids),
				phasor: _weakenStreamBackEdges(phasor, targeting: ids)
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if let tap = _readableNeedsTapErasure(source, targeting: ids) {
				return Cursor<Buffer.Tap<Element>, AnyStream<Element>>(
					source: tap,
					phasor: _weakenChildErased(phasor, targeting: ids)
				)
			}
			if _streamContainsDirectClassAnchor(phasor, targeting: ids) {
				return Cursor<Source, AnyStream<Element>>(
					source: _weakenReadableBackEdges(source, targeting: ids),
					phasor: _weakenChildErased(phasor, targeting: ids)
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

// MARK: - Subscript & Call Extensions on `BufferReadable` and `Buffer.Lazy`

extension BufferReadable {
	public subscript<Lag: Duration>(delay lag: Lag) -> Buffer.FixedDelay<Self, Lag> {
		Buffer.FixedDelay(source: self, delay: lag)
	}

	public subscript<DelayStream: Stream>(delay lag: DelayStream) -> Buffer.DynamicDelay<Self, DelayStream>
	where DelayStream.Element == Sample {
		Buffer.DynamicDelay(source: self, delay: lag)
	}

	public subscript<ElapseStream: Stream>(_ elapse: ElapseStream) -> Buffer.Elapse<Self, ElapseStream>
	where ElapseStream.Element == Sample {
		Buffer.Elapse(source: self, elapse: elapse)
	}

	public func callAsFunction<PhasorStream: Stream>(phasor: PhasorStream) -> Buffer.Cursor<Self, PhasorStream>
	where PhasorStream.Element == Sample {
		Buffer.Cursor(source: self, phasor: phasor)
	}
}

extension Buffer.Lazy {
	/// Routes `buf[delay: ...]` through `Buffer.Tap` so back-edge cycle rewriting automatically weakens `ref` when assigned to `buf.source`.
	public subscript<Lag: Duration>(delay lag: Lag) -> Buffer.FixedDelay<Buffer.Tap<Element>, Lag> {
		Buffer.FixedDelay(source: Buffer.Tap(self), delay: lag)
	}

	public subscript<DelayStream: Stream>(delay lag: DelayStream) -> Buffer.DynamicDelay<Buffer.Tap<Element>, DelayStream>
	where DelayStream.Element == Element {
		Buffer.DynamicDelay(source: Buffer.Tap(self), delay: lag)
	}

	public subscript<ElapseStream: Stream>(_ elapse: ElapseStream) -> Buffer.Elapse<Buffer.Tap<Element>, ElapseStream>
	where ElapseStream.Element == Element {
		Buffer.Elapse(source: Buffer.Tap(self), elapse: elapse)
	}

	public func callAsFunction<PhasorStream: Stream>(phasor: PhasorStream) -> Buffer.Cursor<Buffer.Tap<Element>, PhasorStream>
	where PhasorStream.Element == Element {
		Buffer.Cursor(source: Buffer.Tap(self), phasor: phasor)
	}
}

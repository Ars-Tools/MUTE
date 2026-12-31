//
//  Buffer+Lazy.swift
//  MUTE.DSP — Shared Pull-Memoized & Closed-Loop Ring Buffer (`Buffer.Lazy`, `Buffer.Loop`, `Buffer.Tap`)
//

import Auxiliary
import Darwin
import Foundation
import Synchronization

/// Protocol unified across `Buffer`, `Buffer.Static`, `Buffer.Lazy`, and `Buffer.Tap` supporting
/// time-offset (`[delay: ...]`), elapsed-time (`[elapse]`), and normalized phase (`(phasor:)`) lookups.
public protocol BufferReadable<Sample>: Sendable {
	associatedtype Sample: DSPScalar = Float64
	var streamCount: Int { get }
	func _compileRingReader(
		sampleRate: Float64,
		capacity: Int
	) throws -> (
		count: Int,
		ring: SharedRingStorage<Sample>,
		prepare: @Sendable (RenderContext<Sample>) -> Void
	)
}

// MARK: - Internal Shared Evaluator (Double-Checked Atomic Watermark + OwnerThread Re-Entrancy + Shared ReentrantGate)

@usableFromInline
final class SharedLazyEvaluator<Element: DSPScalar>: @unchecked Sendable {
	@usableFromInline let count: Int
	@usableFromInline let sampleRate: Float64
	@usableFromInline let capacity: Int
	@usableFromInline let ring: SharedRingStorage<Element>
	@usableFromInline let gate: UpdateGate
	@usableFromInline let committedStart: Atomic<Int64>
	@usableFromInline let committedEnd: Atomic<Int64>
	@usableFromInline let ownerThread: Atomic<UInt>
	@usableFromInline let internalWorkspace: Workspace

	@usableFromInline var isCompiling: Bool = true
	@usableFromInline var upstreamKernel: Kernel<Element>? = nil
	@usableFromInline var stagingBytes: Int = 0

	@usableFromInline
	init(
		count: Int,
		sampleRate: Float64,
		capacity: Int,
		ringPeriod: Int,
		backing: MemoryBacking,
		gate: UpdateGate
	) throws {
		self.count = count
		self.sampleRate = sampleRate
		self.capacity = capacity
		self.ring = try SharedRingStorage<Element>(channelCount: count, period: ringPeriod, backing: backing)
		self.gate = gate
		self.committedStart = Atomic<Int64>(.min)
		self.committedEnd = Atomic<Int64>(.min)
		self.ownerThread = Atomic<UInt>(0)
		self.internalWorkspace = Workspace()
	}

	@usableFromInline
	func bindUpstream(_ kernel: Kernel<Element>) {
		self.upstreamKernel = kernel
		let stage = align64(count * capacity * MemoryLayout<Element>.stride)
		self.stagingBytes = stage
		self.internalWorkspace.ensureCapacity(stage + kernel.workspaceByteCount)
		self.isCompiling = false
	}

	@inlinable
	func ensureEvaluated(_ context: RenderContext<Element>) {
		let startReq = context.sampleTime
		let frames = context.frameCount
		guard frames > 0 else { return }
		let endReq = startReq + Int64(frames)

		// 1. Lock-free atomic watermark fast path:
		if !context.flags.contains(.reset) {
			let cEnd = committedEnd.load(ordering: .acquiring)
			let cStart = committedStart.load(ordering: .acquiring)
			if cStart != .min && cStart <= startReq && endReq <= cEnd {
				return
			}
		}

		// 2. Same-thread closed-loop re-entrancy guard (prevents self-deadlock on feedback taps):
		let selfTid = UInt(bitPattern: Darwin.pthread_self())
		if ownerThread.load(ordering: .acquiring) == selfTid {
			return
		}

		// 3. Shared ReentrantGate slow path (prevents AB-BA deadlock across mutual loops BufA <-> BufB):
		gate.withGate { _ in
			if !context.flags.contains(.reset) {
				let cEnd = committedEnd.load(ordering: .acquiring)
				let cStart = committedStart.load(ordering: .acquiring)
				if cStart != .min && cStart <= startReq && endReq <= cEnd {
					return
				}
			}
			// Re-check ownerThread in case gate was recursively entered from a peer buffer that already started us:
			if ownerThread.load(ordering: .acquiring) == selfTid {
				return
			}

			guard let upstream = upstreamKernel else { return }

			var prevStart = committedStart.load(ordering: .relaxed)
			let prevEnd = committedEnd.load(ordering: .relaxed)
			if context.flags.contains(.reset) {
				ring.clearAll()
				prevStart = startReq
				committedStart.store(startReq, ordering: .relaxed)
				committedEnd.store(startReq, ordering: .relaxed)
			} else if prevStart == .min || prevEnd != startReq {
				// First block or discontinuous transport seek:
				prevStart = startReq
				committedStart.store(startReq, ordering: .relaxed)
				committedEnd.store(startReq, ordering: .relaxed)
			}

			ownerThread.store(selfTid, ordering: .releasing)
			defer { ownerThread.store(0, ordering: .releasing) }

			// Render in `capacity`-sized chunks if `frames > capacity`:
			guard let wsBase = internalWorkspace.baseAddress else { return }
			let upstreamWS = wsBase.advanced(by: stagingBytes)
			var offset = 0
			while offset < frames {
				let chunk = min(capacity, frames - offset)
				let subTime = startReq + Int64(offset)
				// Pre-zero current write region in ring so 0-delay re-entrant taps read deterministic zeros:
				ring.clearWindow(startSample: subTime, frameCount: chunk)

				let stageOut = PlanarMutableBuffer<Element>.fromWorkspace(
					wsBase,
					byteOffset: 0,
					channelCount: count,
					frameCount: chunk,
					stride: chunk
				)
				let subFlags: RenderFlags = (offset == 0) ? context.flags : context.flags.subtracting(.reset)
				let subInputs = (context.inputs.channelCount > 0 && offset + chunk <= context.inputs.frameCount)
					? context.inputs.sliceFrames(offset: offset, count: chunk)
					: context.inputs
				let subCtx = RenderContext<Element>(
					sampleTime: subTime,
					frameCount: chunk,
					flags: subFlags,
					inputs: subInputs,
					workspace: upstreamWS
				)
				upstream.render(subCtx, stageOut)
				ring.writeWindow(startSample: subTime, from: PlanarBuffer(stageOut), frameCount: chunk)
				offset += chunk
			}

			let minValid = max(prevStart, endReq - Int64(ring.period))
			committedStart.store(minValid, ordering: .releasing)
			committedEnd.store(endReq, ordering: .releasing)
		}
	}
}

// MARK: - Reference Wrapper for Automatic Strong/Weak Back-Edge Rewriting (`MUCE.Auxiliary.Weak`)

@usableFromInline
enum _AnchorRef<Anchor: AnyObject & Sendable>: @unchecked Sendable {
	case strong(Anchor)
	case weak(Weak<Anchor>)

	@inlinable
	var object: Anchor? {
		switch self {
		case .strong(let obj): return obj
		case .weak(let box): return box.rawValue
		}
	}

	@inlinable
	var isWeak: Bool {
		switch self {
		case .strong: return false
		case .weak: return true
		}
	}
}

// MARK: - `Buffer.Lazy<Element>`, `Buffer.Loop<Element>`, & `Buffer.Tap<Element>`

extension Buffer {
	/// Shared pull-memoized & closed-feedback-loop ring buffer (`final class` graph anchor).
	/// - Assigning `buf.source = expr` automatically rewrites any direct or transitive back-edges targeting `buf`
	///   into `weak` tap references, guaranteeing **zero ARC reference cycles** when `buf` and its `Kernel`s are dropped.
	/// - Shares its underlying `SharedRingStorage` across multiple downstream branches and multiple `Kernel`s
	///   compiled at the same `(sampleRate, capacity)`.
	public final class Lazy<Element: DSPScalar>: Stream, BufferReadable, _GraphAnchorNode, _GraphRewrite, @unchecked Sendable {
		public typealias Sample = Element
		public let count: Int
		@inlinable public var streamCount: Int { count }
		public let historyDuration: any Duration
		public let backing: MemoryBacking

		private struct SlotKey: Hashable {
			let sampleRateBits: UInt64
			let capacity: Int
		}

		private struct State: @unchecked Sendable {
			var source: (any Stream<Element>)?
			var gate: UpdateGate
			var slots: [SlotKey: Weak<SharedLazyEvaluator<Element>>]
			var lastResolvedBackingKind: MemoryBacking.ResolvedKind?
		}
		private let stateLock: Mutex<State>

		public init(
			count: Int,
			history: some Duration = Samples(0),
			backing: MemoryBacking = .automatic(),
			source: (any Stream<Element>)? = nil
		) {
			self.count = count
			self.historyDuration = history
			self.backing = backing
			self.stateLock = Mutex(State(
				source: nil,
				gate: UpdateGate(),
				slots: [:],
				lastResolvedBackingKind: nil
			))
			if let initial = source {
				self.source = initial
			}
		}

		public convenience init<S: Stream>(
			_ upstream: S,
			history: some Duration = Samples(0),
			backing: MemoryBacking = .automatic()
		) where S.Element == Element {
			self.init(count: upstream.count, history: history, backing: backing, source: upstream)
		}

		/// Upstream stream feeding this lazy/feedback buffer.
		/// Setting `source` automatically weakens any cycle-closing back-edges inside the stored expression copy.
		public var source: (any Stream<Element>)? {
			get { stateLock.withLock { $0.source } }
			set {
				let rewritten = newValue.map { _weakenExistentialStream($0, for: self) }
				stateLock.withLock {
					$0.source = rewritten
					$0.slots.removeAll()
				}
			}
		}

		/// Resolved backing kind (`.heap`, `.virtualMemory`, `.mirroredVirtualRing`, `.mappedFile`) of the most recently instantiated ring.
		public var resolvedBackingKind: MemoryBacking.ResolvedKind? {
			stateLock.withLock { $0.lastResolvedBackingKind }
		}

		/// Explicit weak-reference tap view onto `self` (zero strong ARC ownership).
		public var tap: Tap<Element> {
			Tap(ref: .weak(.some(self)), count: count)
		}

		// MARK: _GraphAnchorNode & _GraphRewrite

		public var _anchorID: ObjectIdentifier { ObjectIdentifier(self) }

		public var _sharedGate: UpdateGate {
			get { stateLock.withLock { $0.gate } }
			set { stateLock.withLock { $0.gate = newValue } }
		}

		public func _canReachAnchor(_ targetID: ObjectIdentifier, visited: inout Set<ObjectIdentifier>) -> Bool {
			let myID = _anchorID
			if myID == targetID { return true }
			if !visited.insert(myID).inserted { return false }
			guard let src = stateLock.withLock({ $0.source }) else { return false }
			var children: [any _GraphAnchorNode] = []
			if let rw = src as? any _GraphRewrite {
				rw._collectAnchors(into: &children)
			}
			for child in children {
				if child._canReachAnchor(targetID, visited: &visited) {
					return true
				}
			}
			return false
		}

		public func _unifyCycleGates(targetID: ObjectIdentifier, gate: UpdateGate, visited: inout Set<ObjectIdentifier>) -> Bool {
			let myID = _anchorID
			if myID == targetID { return true }
			if !visited.insert(myID).inserted { return false }
			guard let src = stateLock.withLock({ $0.source }) else { return false }
			var children: [any _GraphAnchorNode] = []
			if let rw = src as? any _GraphRewrite {
				rw._collectAnchors(into: &children)
			}
			var found = false
			for child in children {
				if child._unifyCycleGates(targetID: targetID, gate: gate, visited: &visited) {
					found = true
				}
			}
			if found {
				self._sharedGate = gate
			}
			return found
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			anchors.append(self)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			self
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if ids.contains(_anchorID) {
				return self.tap
			}
			return self
		}

		// MARK: Compilation & Shared Evaluator Lookup

		private enum EvaluatorAction {
			case existing(SharedLazyEvaluator<Element>, Bool)
			case create(any Stream<Element>, UpdateGate, Int)
		}

		@usableFromInline
		func _obtainEvaluator(sampleRate: Float64, capacity: Int) throws -> (evaluator: SharedLazyEvaluator<Element>, captureWeakly: Bool) {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			let key = SlotKey(sampleRateBits: sampleRate.bitPattern, capacity: capacity)

			let action: EvaluatorAction = try stateLock.withLock { st in
				st.slots = st.slots.filter { $0.value.rawValue != nil }
				if let box = st.slots[key], let existing = box.rawValue {
					return .existing(existing, existing.isCompiling)
				}
				guard let src = st.source else {
					throw DSPError.unboundSource
				}
				let histSamples = max(0, historyDuration.samples(sampleRate: sampleRate))
				var ringPeriod = max(capacity * 2, histSamples + capacity * 2)
				if backing == .mirroredRing && count == 1 {
					let pageSamples = max(1, Int(Darwin.getpagesize()) / MemoryLayout<Element>.stride)
					ringPeriod = ((ringPeriod + pageSamples - 1) / pageSamples) * pageSamples
				}
				return .create(src, st.gate, ringPeriod)
			}

			switch action {
			case .existing(let ev, let isCycleBackEdge):
				return (ev, isCycleBackEdge)

			case .create(let src, let gate, let ringPeriod):
				let tid = UInt(bitPattern: Darwin.pthread_self())
				_advanceBufferCompileEpoch(for: tid)
				let ev = try SharedLazyEvaluator<Element>(
					count: count,
					sampleRate: sampleRate,
					capacity: capacity,
					ringPeriod: ringPeriod,
					backing: backing,
					gate: gate
				)
				stateLock.withLock { st in
					st.slots[key] = .some(ev)
					st.lastResolvedBackingKind = ev.ring.backingKind
				}
				// Compile upstream AFTER registering Weak(ev) so any recursive cycle tap finds `ev` with `isCompiling == true`!
				let rawUpstream = try src(sampleRate: sampleRate, capacity: capacity)
				let outCount = try strictBroadcast(lhs: count, rhs: rawUpstream.count)
				guard outCount == count else {
					throw DSPError.incompatibleChannelBroadcast(lhs: count, rhs: rawUpstream.count)
				}
				let adaptedUpstream: Kernel<Element>
				if rawUpstream.count == count {
					adaptedUpstream = rawUpstream
				} else {
					let monoBytes = align64(capacity * MemoryLayout<Element>.stride)
					let c = count
					adaptedUpstream = Kernel(
						count: c,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: monoBytes + rawUpstream.workspaceByteCount
					) { ctx, out in
						guard let ws = ctx.workspace else { return }
						let monoBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: ctx.frameCount)
						rawUpstream.render(ctx.advancingWorkspace(by: monoBytes), monoBuf)
						out.copy(from: PlanarBuffer(monoBuf), frames: ctx.frameCount)
					}
				}
				ev.bindUpstream(adaptedUpstream)
				return (ev, false)
			}
		}

		public func _compileRingReader(
			sampleRate: Float64,
			capacity: Int
		) throws -> (
			count: Int,
			ring: SharedRingStorage<Element>,
			prepare: @Sendable (RenderContext<Element>) -> Void
		) {
			let (ev, captureWeakly) = try _obtainEvaluator(sampleRate: sampleRate, capacity: capacity)
			let ring = ev.ring
			if captureWeakly {
				return (count, ring, { [weak ev] ctx in ev?.ensureEvaluated(ctx) })
			} else {
				return (count, ring, { [ev] ctx in ev.ensureEvaluated(ctx) })
			}
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			let (chCount, ring, prepare) = try _compileRingReader(sampleRate: sampleRate, capacity: capacity)
			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				prepare(ctx)
				ring.readWindow(startSample: ctx.sampleTime, into: out, frameCount: ctx.frameCount)
			}
		}
	}

	/// Alias for `Buffer.Lazy<Element>` emphasizing closed-loop delay/feedback usage.
	public typealias Loop<Element: DSPScalar> = Lazy<Element>

	/// Value-type tap handle onto a `Buffer.Lazy<Element>` that participates in `_GraphRewrite`
	/// so strong external references automatically weaken into `weak` references when stored inside a cycle.
	public struct Tap<Element: DSPScalar>: Stream, BufferReadable, _GraphRewrite, Sendable {
		public typealias Sample = Element
		@usableFromInline let ref: _AnchorRef<Lazy<Element>>
		public let count: Int
		@inlinable public var streamCount: Int { count }

		@usableFromInline
		init(ref: _AnchorRef<Lazy<Element>>, count: Int) {
			self.ref = ref
			self.count = count
		}

		public init(_ buffer: Lazy<Element>) {
			self.ref = .strong(buffer)
			self.count = buffer.count
		}

		public var isWeakBackEdge: Bool {
			ref.isWeak
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			if let obj = ref.object {
				anchors.append(obj)
			}
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			guard let obj = ref.object else { return self }
			if ids.contains(obj._anchorID) {
				return Self(ref: .weak(.some(obj)), count: count)
			}
			return self
		}

		public func _compileRingReader(
			sampleRate: Float64,
			capacity: Int
		) throws -> (
			count: Int,
			ring: SharedRingStorage<Element>,
			prepare: @Sendable (RenderContext<Element>) -> Void
		) {
			guard let target = ref.object else {
				throw DSPError.unboundSource
			}
			let (ev, isCompilingCycle) = try target._obtainEvaluator(sampleRate: sampleRate, capacity: capacity)
			let ring = ev.ring
			if ref.isWeak || isCompilingCycle {
				return (count, ring, { [weak ev] ctx in ev?.ensureEvaluated(ctx) })
			} else {
				return (count, ring, { [ev] ctx in ev.ensureEvaluated(ctx) })
			}
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			let (chCount, ring, prepare) = try _compileRingReader(sampleRate: sampleRate, capacity: capacity)
			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				prepare(ctx)
				ring.readWindow(startSample: ctx.sampleTime, into: out, frameCount: ctx.frameCount)
			}
		}
	}
}

// MARK: - Free-Function Convenience Constructors

/// Wraps `upstream` in a shared pull-memoized `Buffer.Lazy` with optional history duration and memory backing.
public func buffer<S: Stream>(
	_ upstream: S,
	capacity: some Duration = Samples(0),
	backing: MemoryBacking = .automatic()
) -> Buffer.Lazy<S.Element> {
	Buffer.Lazy(upstream, history: capacity, backing: backing)
}

/// Creates an unbound `Buffer.Lazy<Element>` ready for feedback assignment (`buf.source = ...`).
public func buffer<Element: DSPScalar>(
	_ type: Element.Type = Float64.self,
	count: Int,
	capacity: some Duration,
	backing: MemoryBacking = .automatic()
) -> Buffer.Lazy<Element> {
	Buffer.Lazy<Element>(count: count, history: capacity, backing: backing)
}

/// Legacy tuple convenience returning `(writer, readerTap)` where `writer.source = ...` automatically weakens cycles.
public func buffer(
	_ count: Int,
	capacity: some Duration,
	backing: MemoryBacking = .automatic()
) -> (Buffer.Lazy<Float64>, Buffer.Tap<Float64>) {
	let lazy = Buffer.Lazy<Float64>(count: count, history: capacity, backing: backing)
	return (lazy, Buffer.Tap(lazy))
}

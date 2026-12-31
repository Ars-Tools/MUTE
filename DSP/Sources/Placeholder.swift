//
//  Placeholder.swift
//  MUTE.DSP — Late-Bound Graph Anchor (`Placeholder<Element>`) & Host Input Bus Reader (`Input<Element>`)
//

import Auxiliary
import Darwin
import Foundation
import Synchronization

/// Late-bound mutable graph anchor (`final class` with `var source: (any Stream<Element>)?`),
/// enabling deferred graph wiring and cycle-free recursive graph patching.
/// - Assigning `placeholder.source = expr` automatically weakens any direct or transitive back-edges targeting `self`.
/// - Instantiating an unbound `Placeholder` (`source == nil` and `readsContextInputs == false`) throws `DSPError.unboundSource`.
public final class Placeholder<Element: DSPScalar>: Stream, _GraphAnchorNode, _GraphRewrite, @unchecked Sendable {
	public let count: Int
	public let readsContextInputs: Bool

	private struct State {
		var source: (any Stream<Element>)?
		var gate: UpdateGate
		var compilingEpochByThread: [UInt: Int] = [:]
	}
	private let stateLock: Mutex<State>

	public init(
		count: Int,
		readsContextInputs: Bool = false,
		source: (any Stream<Element>)? = nil
	) {
		self.count = count
		self.readsContextInputs = readsContextInputs
		self.stateLock = Mutex(State(source: nil, gate: UpdateGate()))
		if let initial = source {
			self.source = initial
		}
	}

	public var source: (any Stream<Element>)? {
		get { stateLock.withLock { $0.source } }
		set {
			let rewritten = newValue.map { _weakenExistentialStream($0, for: self) }
			stateLock.withLock { $0.source = rewritten }
		}
	}

	/// Explicit weak-reference tap view onto `self`.
	public var tap: Tap {
		Tap(ref: .weak(.some(self)), count: count)
	}

	public struct Tap: Stream, _GraphRewrite, Sendable {
		@usableFromInline let ref: _AnchorRef<Placeholder<Element>>
		public let count: Int

		@usableFromInline
		init(ref: _AnchorRef<Placeholder<Element>>, count: Int) {
			self.ref = ref
			self.count = count
		}

		public init(_ placeholder: Placeholder<Element>) {
			self.ref = .strong(placeholder)
			self.count = placeholder.count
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

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			guard let target = ref.object else {
				throw DSPError.unboundSource
			}
			return try target(sampleRate: sampleRate, capacity: capacity)
		}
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

	// MARK: Stream Compilation

	public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
		try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
		guard count > 0 else { throw DSPError.invalidChannelCount(count) }
		let tid = UInt(bitPattern: Darwin.pthread_self())
		let curEpoch = _currentBufferCompileEpoch(for: tid)
		let prevEpoch: Int? = try stateLock.withLock { st in
			if let existing = st.compilingEpochByThread[tid], existing == curEpoch {
				throw DSPError.unbufferedFeedbackCycle
			}
			let old = st.compilingEpochByThread[tid]
			st.compilingEpochByThread[tid] = curEpoch
			return old
		}
		defer {
			stateLock.withLock { st in
				if let prevEpoch {
					st.compilingEpochByThread[tid] = prevEpoch
				} else {
					st.compilingEpochByThread.removeValue(forKey: tid)
				}
			}
		}
		if let src = stateLock.withLock({ $0.source }) {
			let k = try src(sampleRate: sampleRate, capacity: capacity)
			let outCount = try strictBroadcast(lhs: count, rhs: k.count)
			guard outCount == count else {
				throw DSPError.incompatibleChannelBroadcast(lhs: count, rhs: k.count)
			}
			if k.count == count {
				return k
			}
			let monoBytes = align64(capacity * MemoryLayout<Element>.stride)
			let c = count
			return Kernel(
				count: c,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: monoBytes + k.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let mono = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: ctx.frameCount)
				k.render(ctx.advancingWorkspace(by: monoBytes), mono)
				out.copy(from: PlanarBuffer(mono), frames: ctx.frameCount)
			}
		}
		guard readsContextInputs else {
			throw DSPError.unboundSource
		}
		let c = count
		return Kernel(count: c, sampleRate: sampleRate, capacity: capacity) { ctx, out in
			if ctx.inputs.channelCount > 0 {
				out.copy(from: ctx.inputs, frames: ctx.frameCount)
			} else {
				out.clear(frames: ctx.frameCount)
			}
		}
	}
}

/// Immutable value-type stream reading `RenderContext.inputs` (e.g., AUv3 / host audio input bus) with zero copy.
public struct InputStream<Element: DSPScalar>: Stream, _GraphRewrite, Sendable {
	public let count: Int
	public let channelRange: Range<Int>

	public init(count: Int, channelOffset: Int = 0) {
		self.count = count
		self.channelRange = channelOffset..<(channelOffset + max(0, count))
	}

	public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
		try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
		guard count > 0 else { throw DSPError.invalidChannelCount(count) }
		let range = channelRange
		let c = count
		return Kernel(count: c, sampleRate: sampleRate, capacity: capacity) { ctx, out in
			let n = ctx.frameCount
			if ctx.inputs.channelCount >= range.upperBound {
				out.copy(from: ctx.inputs.sliceChannels(range), frames: n)
			} else if ctx.inputs.channelCount == 1 && range.lowerBound == 0 {
				out.copy(from: ctx.inputs, frames: n)
			} else {
				out.clear(frames: n)
			}
		}
	}

	public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {}
	public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self { self }
}

public func input<Element: DSPScalar>(
	_ type: Element.Type = Float64.self,
	count: Int,
	channelOffset: Int = 0
) -> InputStream<Element> {
	InputStream<Element>(count: count, channelOffset: channelOffset)
}

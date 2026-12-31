//
//  Protocol+Stream.swift
//  MUTE.DSP — Stream Protocol, Kernel, RenderContext, RenderFlags, Workspace & Back-Edge Rewriting
//

@_exported import Signal
@_exported import typealias CoreMedia.CMTime
import Darwin
import Synchronization

@usableFromInline
typealias SignalProtocol = Signal

// MARK: - RenderFlags & RenderContext

@frozen
public struct RenderFlags: OptionSet, Hashable, Sendable {
	public let rawValue: UInt32

	@inlinable
	@inline(__always)
	public init(rawValue: UInt32) {
		self.rawValue = rawValue
	}

	public static let offline  = RenderFlags(rawValue: 1 << 0)
	public static let reset    = RenderFlags(rawValue: 1 << 1)
	public static let bypassed = RenderFlags(rawValue: 1 << 2)
}

@frozen
public struct RenderContext<Element: DSPScalar>: @unchecked Sendable {
	public var sampleTime: Int64
	public var frameCount: Int
	public var flags: RenderFlags
	public var inputs: PlanarBuffer<Element>
	public var workspace: UnsafeMutableRawPointer?

	@inlinable
	@inline(__always)
	public init(
		sampleTime: Int64,
		frameCount: Int,
		flags: RenderFlags = [],
		inputs: PlanarBuffer<Element> = .empty,
		workspace: UnsafeMutableRawPointer? = nil
	) {
		self.sampleTime = sampleTime
		self.frameCount = frameCount
		self.flags = flags
		self.inputs = inputs
		self.workspace = workspace
	}

	@inlinable
	@inline(__always)
	public func advancingWorkspace(by byteOffset: Int) -> Self {
		Self(
			sampleTime: sampleTime,
			frameCount: frameCount,
			flags: flags,
			inputs: inputs,
			workspace: workspace?.advanced(by: byteOffset)
		)
	}
}

// MARK: - Workspace (RAII 64-Byte Aligned Caller Scratch Arena)

/// RAII 64-byte aligned arena memory holder allocated off-RT for caller reuse across render blocks.
public final class Workspace: @unchecked Sendable {
	public private(set) var byteCapacity: Int
	public private(set) var baseAddress: UnsafeMutableRawPointer?

	public init(byteCapacity: Int = 0) {
		self.byteCapacity = 0
		self.baseAddress = nil
		if byteCapacity > 0 {
			ensureCapacity(byteCapacity)
		}
	}

	@inlinable
	public convenience init(byteCount: Int) {
		self.init(byteCapacity: byteCount)
	}

	/// Ensures at least `requiredBytes` of 64-byte aligned scratch memory is allocated (call off-RT during setup).
	public func ensureCapacity(_ requiredBytes: Int) {
		let aligned = align64(requiredBytes)
		guard aligned > byteCapacity else { return }
		var raw: UnsafeMutableRawPointer? = nil
		guard Darwin.posix_memalign(&raw, 64, max(64, aligned)) == 0, let valid = raw else {
			preconditionFailure("DSP.Workspace failed to allocate \(aligned) bytes")
		}
		Darwin.memset(valid, 0, max(64, aligned))
		if let old = baseAddress {
			Darwin.free(old)
		}
		baseAddress = valid
		byteCapacity = max(64, aligned)
	}

	public func reset() {
		if let ptr = baseAddress, byteCapacity > 0 {
			Darwin.memset(ptr, 0, byteCapacity)
		}
	}

	deinit {
		if let ptr = baseAddress {
			Darwin.free(ptr)
		}
	}
}

// MARK: - Kernel

/// Self-contained compiled DSP evaluation closure with static workspace sizing (`workspaceByteCount`)
/// and RAII ownership of per-instance DSP state and `MUCE.Signal` subscriptions.
public struct Kernel<Element: DSPScalar>: Sendable {
	public let count: Int
	public let sampleRate: Float64
	public let capacity: Int
	public let workspaceByteCount: Int
	public let render: @Sendable (RenderContext<Element>, PlanarMutableBuffer<Element>) -> Void

	@inlinable
	public init(
		count: Int,
		sampleRate: Float64,
		capacity: Int,
		workspaceByteCount: Int = 0,
		render: @escaping @Sendable (RenderContext<Element>, PlanarMutableBuffer<Element>) -> Void
	) {
		self.count = count
		self.sampleRate = sampleRate
		self.capacity = capacity
		self.workspaceByteCount = align64(workspaceByteCount)
		self.render = render
	}

	@inlinable
	@inline(__always)
	public func makeWorkspace() -> Workspace {
		Workspace(byteCapacity: workspaceByteCount)
	}

	@inlinable
	@inline(__always)
	public func callAsFunction(_ context: RenderContext<Element>, into output: PlanarMutableBuffer<Element>) {
		guard context.frameCount > 0, output.frameCount >= context.frameCount else { return }
		if context.flags.contains(.bypassed) {
			if context.inputs.channelCount > 0 {
				output.copy(from: context.inputs, frames: context.frameCount)
			} else {
				output.clear(frames: context.frameCount)
			}
			return
		}
		if workspaceByteCount == 0 || context.workspace != nil {
			render(context, output)
		} else {
			// Safe fallback only when a caller omits Workspace in offline tests/snippets:
			withUnsafeTemporaryAllocation(byteCount: workspaceByteCount + 64, alignment: 64) { raw in
				let base = raw.baseAddress!
				let alignedAddr = (Int(bitPattern: base) + 63) & ~63
				let alignedPtr = UnsafeMutableRawPointer(bitPattern: alignedAddr)!
				var sub = context
				sub.workspace = alignedPtr
				render(sub, output)
			}
		}
	}

	@inlinable
	@inline(__always)
	public func callAsFunction(
		sampleTime: Int64,
		frameCount: Int,
		flags: RenderFlags = [],
		inputs: PlanarBuffer<Element> = .empty,
		workspace: Workspace? = nil,
		into output: PlanarMutableBuffer<Element>
	) {
		let ctx = RenderContext<Element>(
			sampleTime: sampleTime,
			frameCount: frameCount,
			flags: flags,
			inputs: inputs,
			workspace: workspace?.baseAddress
		)
		self(ctx, into: output)
	}
}

// MARK: - Stream Protocol

/// Declarative, immutable symbolic DSP stream graph node.
/// Calling `stream(sampleRate:capacity:)` compiles an independent `Kernel<Element>` closure with isolated DSP state.
public protocol Stream<Element>: Sendable {
	associatedtype Element: DSPScalar = Float64
	var count: Int { get }
	func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element>
}

// MARK: - Internal Graph Cycle-Detection & Automatic Back-Edge Weakening

/// Shared gate object unified across mutually-connected `Buffer.Lazy` / `Placeholder` nodes to prevent AB-BA deadlocks.
public final class UpdateGate: @unchecked Sendable {
	@usableFromInline let mutex = Mutex<Void>(())
	@usableFromInline let ownerThread = Atomic<UInt>(0)

	public init() {}

	@inlinable
	@inline(__always)
	public func withGate<R>(_ body: () throws -> R) rethrows -> R {
		let tid = UInt(bitPattern: Darwin.pthread_self())
		if ownerThread.load(ordering: .acquiring) == tid {
			return try body()
		}
		return try mutex.withLock { _ in
			ownerThread.store(tid, ordering: .releasing)
			defer { ownerThread.store(0, ordering: .releasing) }
			return try body()
		}
	}
}

/// Reference-type mutable graph anchors (`Buffer.Lazy`, `Placeholder`) that participate in cycle detection.
public protocol _GraphAnchorNode: AnyObject, Sendable {
	var _anchorID: ObjectIdentifier { get }
	var _sharedGate: UpdateGate { get set }
	func _canReachAnchor(_ targetID: ObjectIdentifier, visited: inout Set<ObjectIdentifier>) -> Bool
	func _unifyCycleGates(targetID: ObjectIdentifier, gate: UpdateGate, visited: inout Set<ObjectIdentifier>) -> Bool
}

/// Implemented by `Stream` nodes so `buffer.source = expr` / `placeholder.source = expr`
/// automatically rewrites any direct or transitive back-edges into `weak` tap references with zero ARC retain cycles.
public protocol _GraphRewrite {
	func _collectAnchors(into anchors: inout [any _GraphAnchorNode])
	func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self
	func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream
}

extension _GraphRewrite where Self: Stream {
	@inlinable
	public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
		_weakeningBackEdges(targeting: ids)
	}
}

/// Lightweight immutable type-erased `Stream` wrapper (`struct` with `let` storage).
public struct AnyStream<Element: DSPScalar>: Stream, _GraphRewrite, Sendable {
	public let base: any Stream<Element>

	@inlinable
	public init<S: Stream>(_ base: S) where S.Element == Element {
		if let already = base as? AnyStream<Element> {
			self.base = already.base
		} else {
			self.base = base
		}
	}

	@inlinable
	public init(erasing base: any Stream<Element>) {
		if let already = base as? AnyStream<Element> {
			self.base = already.base
		} else {
			self.base = base
		}
	}

	@inlinable
	public var count: Int { base.count }

	@inlinable
	public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
		try base(sampleRate: sampleRate, capacity: capacity)
	}

	public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
		if let rw = base as? any _GraphRewrite {
			rw._collectAnchors(into: &anchors)
		}
	}

	public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
		guard !ids.isEmpty, let rw = base as? any _GraphRewrite else { return self }
		if let typed = rw._weakeningBackEdgesErased(targeting: ids) as? any Stream<Element> {
			return AnyStream(erasing: typed)
		}
		return self
	}
}

@inlinable
public func _collectStreamAnchors<S: Stream>(_ stream: S, into anchors: inout [any _GraphAnchorNode]) {
	if let rw = stream as? any _GraphRewrite {
		rw._collectAnchors(into: &anchors)
	}
}

@inlinable
public func _streamContainsDirectClassAnchor<S: Stream>(_ stream: S, targeting ids: Set<ObjectIdentifier>) -> Bool {
	if let anchor = stream as? any _GraphAnchorNode, ids.contains(anchor._anchorID) {
		return true
	}
	return false
}

@inlinable
public func _weakenStreamBackEdges<S: Stream>(_ stream: S, targeting ids: Set<ObjectIdentifier>) -> S {
	if ids.isEmpty { return stream }
	if let rw = stream as? any _GraphRewrite {
		return (rw._weakeningBackEdges(targeting: ids) as! S)
	}
	return stream
}

@inlinable
public func _weakenChildErased<S: Stream>(_ stream: S, targeting ids: Set<ObjectIdentifier>) -> AnyStream<S.Element> {
	if let rw = stream as? any _GraphRewrite,
	   let erased = rw._weakeningBackEdgesErased(targeting: ids) as? any Stream<S.Element> {
		return AnyStream(erasing: erased)
	}
	return AnyStream(stream)
}

@inlinable
func _weakenExistentialStream<Element: DSPScalar>(
	_ stream: any Stream<Element>,
	for owner: any _GraphAnchorNode
) -> any Stream<Element> {
	var directAnchors: [any _GraphAnchorNode] = []
	if let rw = stream as? any _GraphRewrite {
		rw._collectAnchors(into: &directAnchors)
	}
	var targetIDs: Set<ObjectIdentifier> = [owner._anchorID]
	for candidate in directAnchors {
		if candidate._anchorID == owner._anchorID {
			targetIDs.insert(owner._anchorID)
		} else {
			var visited: Set<ObjectIdentifier> = []
			if candidate._unifyCycleGates(targetID: owner._anchorID, gate: owner._sharedGate, visited: &visited) {
				targetIDs.insert(candidate._anchorID)
			}
		}
	}
	if let rw = stream as? any _GraphRewrite,
	   let erased = rw._weakeningBackEdgesErased(targeting: targetIDs) as? any Stream<Element> {
		return erased
	}
	return stream
}

@usableFromInline
final class WeakBox<Object: AnyObject>: @unchecked Sendable {
	@usableFromInline weak var value: Object?
	@usableFromInline init(_ value: Object) { self.value = value }
}

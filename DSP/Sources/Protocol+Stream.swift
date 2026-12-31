//
//  Protocol+Stream.swift
//  MUTE.DSP — Stream Protocol, Kernel, RenderContext, RenderFlags, Workspace & Back-Edge Rewriting
//

@_exported import protocol AltVec.RealElement
@_exported import enum Auxiliary.Autorelease
import Auxiliary
@_exported import Signal
@_exported import typealias CoreMedia.CMTime
import Darwin
import Synchronization

/// Scalar floating-point element supported by `DSP.Stream` (`Float32` and `Float64`),
/// backed directly by `MUSE.AltVec.RealElement`.
public typealias DSPScalar = AltVec.RealElement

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

// MARK: - Workspace (Delegated to `MUCE.Auxiliary.Workspace.Arena`)

/// RAII 64-byte aligned arena memory holder allocated off-RT for caller reuse across render blocks.
public typealias Workspace = Auxiliary.Workspace.Arena

extension Auxiliary.Workspace.Arena {
	@inlinable
	public convenience init(byteCapacity: Int) {
		self.init(byteCount: byteCapacity)
	}

	@inlinable
	@inline(__always)
	public var byteCapacity: Int { byteCount }

	@inlinable
	@inline(__always)
	public var pointer: UnsafeMutableRawPointer? { baseAddress }

	@inlinable
	public func reset() {
		if let ptr = baseAddress, byteCount > 0 {
			Darwin.memset(ptr, 0, byteCount)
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
		Workspace(byteCount: workspaceByteCount)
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
			let bytes = workspaceByteCount
			Auxiliary.Workspace.alloc(byteCount: bytes, alignment: 64) { raw in
				let slice = raw.consume(prefix: bytes)
				var sub = context
				sub.workspace = slice.baseAddress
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

/// Shared re-entrant gate unified across mutually-connected `Buffer.Lazy` / `Placeholder` nodes to prevent AB-BA deadlocks.
public typealias UpdateGate = Auxiliary.ReentrantGate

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

private let _bufferCompileEpochTable = Mutex<[UInt: Int]>([:])

@usableFromInline
func _currentBufferCompileEpoch(for threadKey: UInt) -> Int {
	_bufferCompileEpochTable.withLock { $0[threadKey] ?? 0 }
}

@usableFromInline
func _advanceBufferCompileEpoch(for threadKey: UInt) {
	_bufferCompileEpochTable.withLock { $0[threadKey, default: 0] &+= 1 }
}

@inlinable
public func _collectStreamAnchors<S: Stream>(_ stream: S, into anchors: inout [any _GraphAnchorNode]) {
	if let rw = stream as? any _GraphRewrite {
		rw._collectAnchors(into: &anchors)
	}
}

@inlinable
public func _streamContainsDirectClassAnchor<S: Stream>(_ stream: S, targeting ids: Set<ObjectIdentifier>) -> Bool {
	if ids.isEmpty { return false }
	if let anchor = stream as? any _GraphAnchorNode, ids.contains(anchor._anchorID) {
		return true
	}
	if let rw = stream as? any _GraphRewrite {
		return !(rw._weakeningBackEdgesErased(targeting: ids) is S)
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

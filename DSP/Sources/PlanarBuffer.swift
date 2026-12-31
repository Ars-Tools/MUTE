//
//  PlanarBuffer.swift
//  MUTE.DSP — Zero-Allocation Non-Interleaved Planar Buffer Views (.strided & .planes)
//

import Foundation

/// Copies `channels × frames` planar samples, handling `srcStride == 0` broadcast and in-place aliasing.
@usableFromInline
@inlinable
@inline(__always)
@_transparent
func copyPlanar<Element: DSPScalar>(
	from src: UnsafePointer<Element>, srcStride: Int,
	to dst: UnsafeMutablePointer<Element>, dstStride: Int,
	channels: Int, frames: Int
) {
	guard channels > 0, frames > 0 else { return }
	if srcStride == 0 {
		let step = channels == 1 ? Swift.max(1, dstStride) : dstStride
		for dstRow in stride(from: 0, to: channels * step, by: step).lazy.map(dst.advanced(by:)) where dstRow != src {
			Element.Copy(x: src, inc: 1, y: dstRow, inc: 1, length: frames)
		}
	} else if dst == src && srcStride == dstStride {
		return
	} else {
		Element.Move2D(columns: frames, rows: channels, source: src, srcStride: srcStride, destination: dst, dstStride: dstStride)
	}
}

/// Immutable non-interleaved planar audio buffer view supporting both contiguous strided memory
/// (including `stride == 0` zero-copy 1-channel broadcast) and pointer-table plane arrays (`.planes`,
/// e.g. CoreAudio non-interleaved `AudioBufferList`).
@frozen
public struct PlanarBuffer<Element: DSPScalar>: @unchecked Sendable {
	@frozen
	public enum Storage: @unchecked Sendable {
		case empty
		case strided(base: UnsafePointer<Element>, stride: Int)
		case planes(pointers: UnsafePointer<UnsafePointer<Element>>, frameOffset: Int)
	}

	public let storage: Storage
	public let channelCount: Int
	public let frameCount: Int

	@inlinable
	@inline(__always)
	public init(storage: Storage, channelCount: Int, frameCount: Int) {
		self.storage = storage
		self.channelCount = channelCount
		self.frameCount = frameCount
	}

	public static var empty: Self {
		Self(storage: .empty, channelCount: 0, frameCount: 0)
	}

	@inlinable
	@inline(__always)
	public static func strided(
		base: UnsafePointer<Element>,
		channelCount: Int,
		frameCount: Int,
		stride: Int? = nil
	) -> Self {
		Self(
			storage: .strided(base: base, stride: stride ?? frameCount),
			channelCount: channelCount,
			frameCount: frameCount
		)
	}

	/// Zero-copy 1-channel -> `channelCount` broadcast view (`stride == 0`).
	@inlinable
	@inline(__always)
	public static func broadcasting(
		base: UnsafePointer<Element>,
		channelCount: Int,
		frameCount: Int
	) -> Self {
		Self(storage: .strided(base: base, stride: 0), channelCount: channelCount, frameCount: frameCount)
	}

	@inlinable
	@inline(__always)
	public static func planes(
		pointers: UnsafePointer<UnsafePointer<Element>>,
		channelCount: Int,
		frameCount: Int,
		frameOffset: Int = 0
	) -> Self {
		Self(
			storage: .planes(pointers: pointers, frameOffset: frameOffset),
			channelCount: channelCount,
			frameCount: frameCount
		)
	}

	@inlinable
	@inline(__always)
	public init(_ mutable: PlanarMutableBuffer<Element>) {
		switch mutable.storage {
		case .empty:
			self.storage = .empty
		case .strided(let base, let stride):
			self.storage = .strided(base: UnsafePointer(base), stride: stride)
		case .planes(let ptrs, let frameOffset):
			let roPtrs = UnsafeRawPointer(ptrs).assumingMemoryBound(to: UnsafePointer<Element>.self)
			self.storage = .planes(pointers: roPtrs, frameOffset: frameOffset)
		}
		self.channelCount = mutable.channelCount
		self.frameCount = mutable.frameCount
	}

	@inlinable
	@inline(__always)
	public func channelPointer(_ channel: Int) -> UnsafePointer<Element> {
		precondition(channel >= 0 && channel < channelCount)
		switch storage {
		case .empty:
			preconditionFailure("Empty PlanarBuffer")
		case .strided(let base, let stride):
			return base.advanced(by: channel * stride)
		case .planes(let pointers, let frameOffset):
			return pointers[channel].advanced(by: frameOffset)
		}
	}

	@inlinable
	@inline(__always)
	public subscript(channel channel: Int) -> UnsafeBufferPointer<Element> {
		UnsafeBufferPointer(start: channelPointer(channel), count: frameCount)
	}

	@inlinable
	@inline(__always)
	public func sliceChannels(_ bounds: Range<Int>) -> Self {
		precondition(bounds.lowerBound >= 0 && bounds.upperBound <= channelCount)
		switch storage {
		case .empty:
			return .empty
		case .strided(let base, let stride):
			return Self(
				storage: .strided(base: base.advanced(by: bounds.lowerBound * stride), stride: stride),
				channelCount: bounds.count,
				frameCount: frameCount
			)
		case .planes(let pointers, let frameOffset):
			return Self(
				storage: .planes(pointers: pointers.advanced(by: bounds.lowerBound), frameOffset: frameOffset),
				channelCount: bounds.count,
				frameCount: frameCount
			)
		}
	}

	@inlinable
	@inline(__always)
	public func sliceFrames(offset: Int, count: Int) -> Self {
		precondition(offset >= 0 && count >= 0 && offset + count <= frameCount)
		switch storage {
		case .empty:
			return .empty
		case .strided(let base, let stride):
			return Self(
				storage: .strided(base: base.advanced(by: offset), stride: stride),
				channelCount: channelCount,
				frameCount: count
			)
		case .planes(let pointers, let frameOffset):
			return Self(
				storage: .planes(pointers: pointers, frameOffset: frameOffset + offset),
				channelCount: channelCount,
				frameCount: count
			)
		}
	}
}

/// Mutable non-interleaved planar audio buffer view supporting both `.strided` and `.planes`.
@frozen
public struct PlanarMutableBuffer<Element: DSPScalar>: @unchecked Sendable {
	@frozen
	public enum Storage: @unchecked Sendable {
		case empty
		case strided(base: UnsafeMutablePointer<Element>, stride: Int)
		case planes(pointers: UnsafePointer<UnsafeMutablePointer<Element>>, frameOffset: Int)
	}

	public let storage: Storage
	public let channelCount: Int
	public let frameCount: Int

	@inlinable
	@inline(__always)
	public init(storage: Storage, channelCount: Int, frameCount: Int) {
		self.storage = storage
		self.channelCount = channelCount
		self.frameCount = frameCount
	}

	public static var empty: Self {
		Self(storage: .empty, channelCount: 0, frameCount: 0)
	}

	@inlinable
	@inline(__always)
	public static func strided(
		base: UnsafeMutablePointer<Element>,
		channelCount: Int,
		frameCount: Int,
		stride: Int? = nil
	) -> Self {
		Self(
			storage: .strided(base: base, stride: stride ?? frameCount),
			channelCount: channelCount,
			frameCount: frameCount
		)
	}

	@inlinable
	@inline(__always)
	public static func planes(
		pointers: UnsafePointer<UnsafeMutablePointer<Element>>,
		channelCount: Int,
		frameCount: Int,
		frameOffset: Int = 0
	) -> Self {
		Self(
			storage: .planes(pointers: pointers, frameOffset: frameOffset),
			channelCount: channelCount,
			frameCount: frameCount
		)
	}

	/// Carves a contiguous strided `PlanarMutableBuffer` out of raw 64-byte aligned workspace memory.
	@inlinable
	@inline(__always)
	public static func fromWorkspace(
		_ raw: UnsafeMutableRawPointer,
		byteOffset: Int = 0,
		channelCount: Int,
		frameCount: Int,
		stride: Int? = nil
	) -> Self {
		let s = stride ?? frameCount
		let ptr = raw.advanced(by: byteOffset).assumingMemoryBound(to: Element.self)
		return .strided(base: ptr, channelCount: channelCount, frameCount: frameCount, stride: s)
	}

	@inlinable
	@inline(__always)
	public func channelPointer(_ channel: Int) -> UnsafeMutablePointer<Element> {
		precondition(channel >= 0 && channel < channelCount)
		switch storage {
		case .empty:
			preconditionFailure("Empty PlanarMutableBuffer")
		case .strided(let base, let stride):
			return base.advanced(by: channel * stride)
		case .planes(let pointers, let frameOffset):
			return pointers[channel].advanced(by: frameOffset)
		}
	}

	@inlinable
	@inline(__always)
	public subscript(channel channel: Int) -> UnsafeMutableBufferPointer<Element> {
		UnsafeMutableBufferPointer(start: channelPointer(channel), count: frameCount)
	}

	@inlinable
	@inline(__always)
	public func clear(frames: Int? = nil) {
		let n = min(frameCount, frames ?? frameCount)
		guard n > 0, channelCount > 0 else { return }
		for ch in 0..<channelCount {
			Element.Zero(x: channelPointer(ch), inc: 1, length: n)
		}
	}

	/// Copies `frames` samples from `source` into `self`, supporting `1 -> N` broadcast when `source.channelCount == 1`.
	@inlinable
	@inline(__always)
	public func copy(from source: PlanarBuffer<Element>, frames: Int? = nil) {
		let n = min(frameCount, min(source.frameCount, frames ?? frameCount))
		guard n > 0, channelCount > 0, source.channelCount > 0 else { return }
		switch (source.storage, self.storage) {
		case (.strided(let srcBase, let srcStride), .strided(let dstBase, let dstStride))
			where source.channelCount == channelCount || source.channelCount == 1:
			let effSrcStride = (source.channelCount == 1 && channelCount > 1) ? 0 : srcStride
			copyPlanar(
				from: srcBase, srcStride: effSrcStride,
				to: dstBase, dstStride: dstStride,
				channels: channelCount, frames: n
			)
		default:
			if source.channelCount == 1 && channelCount > 1 {
				let srcPtr = source.channelPointer(0)
				for ch in 0..<channelCount {
					let dstPtr = channelPointer(ch)
					if dstPtr != srcPtr {
						Element.Copy(x: srcPtr, inc: 1, y: dstPtr, inc: 1, length: n)
					}
				}
			} else {
				let c = min(channelCount, source.channelCount)
				for ch in 0..<c {
					let srcPtr = source.channelPointer(ch)
					let dstPtr = channelPointer(ch)
					if dstPtr != srcPtr {
						Element.Copy(x: srcPtr, inc: 1, y: dstPtr, inc: 1, length: n)
					}
				}
			}
		}
	}

	@inlinable
	@inline(__always)
	public func sliceChannels(_ bounds: Range<Int>) -> Self {
		precondition(bounds.lowerBound >= 0 && bounds.upperBound <= channelCount)
		switch storage {
		case .empty:
			return .empty
		case .strided(let base, let stride):
			return Self(
				storage: .strided(base: base.advanced(by: bounds.lowerBound * stride), stride: stride),
				channelCount: bounds.count,
				frameCount: frameCount
			)
		case .planes(let pointers, let frameOffset):
			return Self(
				storage: .planes(pointers: pointers.advanced(by: bounds.lowerBound), frameOffset: frameOffset),
				channelCount: bounds.count,
				frameCount: frameCount
			)
		}
	}

	@inlinable
	@inline(__always)
	public func sliceFrames(offset: Int, count: Int) -> Self {
		precondition(offset >= 0 && count >= 0 && offset + count <= frameCount)
		switch storage {
		case .empty:
			return .empty
		case .strided(let base, let stride):
			return Self(
				storage: .strided(base: base.advanced(by: offset), stride: stride),
				channelCount: channelCount,
				frameCount: count
			)
		case .planes(let pointers, let frameOffset):
			return Self(
				storage: .planes(pointers: pointers, frameOffset: frameOffset + offset),
				channelCount: channelCount,
				frameCount: count
			)
		}
	}
}

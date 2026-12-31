//
//  Buffer+Memory.swift
//  MUTE.DSP — `MUCE.Auxiliary.Autorelease.Memory` Ring Backing & `MUSE.AltVec` Periodic Interpolation
//

import Auxiliary
import Darwin
import Foundation

/// Memory allocation strategy for `Buffer`, `Buffer.Static`, and `Buffer.Lazy`,
/// delegating 100% of RAII heap, anonymous virtual memory, hardware ring mirroring, and file-mapped I/O to `MUCE.Auxiliary.Autorelease.Memory`.
public enum MemoryBacking: Hashable, Sendable {
	/// Uses 64-byte aligned heap below `mmapThresholdBytes` and anonymous `mmap` virtual memory at or above it.
	case automatic(mmapThresholdBytes: Int = 65_536)
	/// 64-byte aligned heap allocation (`Autorelease.Memory(byteCount:alignment:)`).
	case heap
	/// Anonymous page-aligned virtual memory (`Autorelease.Memory(anonymous:)`).
	case virtualMemory
	/// Hardware-mirrored circular virtual memory (`Autorelease.Memory(mirroredRing:)`),
	/// where `[start ..< start + 2 * count)` maps contiguous physical pages across the ring wrap boundary.
	case mirroredRing
	/// File-backed memory mapping (`Autorelease.Memory(ro:)` / `Autorelease.Memory(rw:minimum:release:)`).
	case mappedFile(URL, readOnly: Bool = false, removeOnDeinit: Bool = false)

	public enum ResolvedKind: Equatable, Sendable {
		case heap
		case virtualMemory
		case mirroredVirtualRing
		case mappedFile
	}

	public func makeMemory(byteCount requestedBytes: Int) throws -> (memory: Autorelease.Memory, kind: ResolvedKind) {
		let safeBytes = max(64, requestedBytes)
		let resolved: MemoryBacking
		switch self {
		case .automatic(let threshold):
			resolved = (safeBytes >= max(4096, threshold)) ? .virtualMemory : .heap
		case .heap, .virtualMemory, .mirroredRing, .mappedFile:
			resolved = self
		}

		switch resolved {
		case .heap:
			return (Autorelease.Memory(byteCount: safeBytes, alignment: 64, zeroed: true), .heap)
		case .virtualMemory:
			do {
				return (try Autorelease.Memory(anonymous: safeBytes), .virtualMemory)
			} catch {
				throw DSPError.allocationFailed("Autorelease.Memory(anonymous: \(safeBytes)): \(error)")
			}
		case .mirroredRing:
			do {
				return (try Autorelease.Memory(mirroredRing: safeBytes), .mirroredVirtualRing)
			} catch {
				throw DSPError.allocationFailed("Autorelease.Memory(mirroredRing: \(safeBytes)): \(error)")
			}
		case .mappedFile(let url, let readOnly, let removeOnDeinit):
			do {
				if readOnly {
					return (try Autorelease.Memory(ro: url.path), .mappedFile)
				} else {
					return (try Autorelease.Memory(rw: url.path, minimum: safeBytes, release: removeOnDeinit), .mappedFile)
				}
			} catch {
				throw DSPError.allocationFailed("Autorelease.Memory(file: \(url.path)): \(error)")
			}
		case .automatic:
			preconditionFailure("Unreachable")
		}
	}
}

/// Planar circular ring storage generic over `Element: DSPScalar`, backed by `MUCE.Auxiliary.Autorelease.Memory`.
public final class SharedRingStorage<Element: DSPScalar>: @unchecked Sendable {
	public let channelCount: Int
	public let period: Int
	public let memory: Autorelease.Memory
	public let backingKind: MemoryBacking.ResolvedKind
	public let isHardwareMirrored: Bool
	public let base: UnsafeMutablePointer<Element>

	public init(channelCount: Int, period: Int, backing: MemoryBacking = .automatic()) throws {
		let ch = max(1, channelCount)
		let p = max(1, period)
		let totalBytes = ch * p * MemoryLayout<Element>.stride
		let (mem, kind) = try backing.makeMemory(byteCount: totalBytes)
		self.channelCount = ch
		self.period = p
		self.memory = mem
		self.backingKind = kind
		self.isHardwareMirrored = (ch == 1 && kind == .mirroredVirtualRing && p * MemoryLayout<Element>.stride == mem.count)
		self.base = mem.assumingMemoryBound(to: Element.self)
	}

	@inlinable
	@inline(__always)
	public func clearAll() {
		Element.Zero(x: base, inc: 1, length: channelCount * period)
	}

	@inlinable
	@inline(__always)
	public func positiveMod(_ cursor: Int64) -> Int {
		let p = Int64(period)
		let r = cursor % p
		return Int(r >= 0 ? r : r + p)
	}

	@inlinable
	public func clearWindow(startSample: Int64, frameCount: Int) {
		guard frameCount > 0 else { return }
		if frameCount >= period {
			clearAll()
			return
		}
		let idx = positiveMod(startSample)
		if isHardwareMirrored {
			Element.Zero(x: base.advanced(by: idx), inc: 1, length: frameCount)
			return
		}
		let head = min(frameCount, period - idx)
		let tail = frameCount - head
		for ch in 0..<channelCount {
			let chBase = base.advanced(by: ch * period)
			Element.Zero(x: chBase.advanced(by: idx), inc: 1, length: head)
			if tail > 0 {
				Element.Zero(x: chBase, inc: 1, length: tail)
			}
		}
	}

	@inlinable
	public func writeWindow(startSample: Int64, from src: PlanarBuffer<Element>, frameCount: Int) {
		guard frameCount > 0 else { return }
		let n = min(frameCount, period)
		let srcOffset = frameCount - n
		let idx = positiveMod(startSample + Int64(srcOffset))
		if isHardwareMirrored {
			let srcPtr = src.channelPointer(0).advanced(by: srcOffset)
			Element.Copy(x: srcPtr, inc: 1, y: base.advanced(by: idx), inc: 1, length: n)
			return
		}
		let head = min(n, period - idx)
		let tail = n - head
		for ch in 0..<channelCount {
			let srcPtr = src.channelPointer(min(ch, max(0, src.channelCount - 1))).advanced(by: srcOffset)
			let dstBase = base.advanced(by: ch * period)
			Element.Copy(x: srcPtr, inc: 1, y: dstBase.advanced(by: idx), inc: 1, length: head)
			if tail > 0 {
				Element.Copy(x: srcPtr.advanced(by: head), inc: 1, y: dstBase, inc: 1, length: tail)
			}
		}
	}

	@inlinable
	public func readWindow(startSample: Int64, into dst: PlanarMutableBuffer<Element>, frameCount: Int) {
		guard frameCount > 0 else { return }
		let idx = positiveMod(startSample)
		let outCh = dst.channelCount
		if isHardwareMirrored && frameCount <= period {
			let srcContig = UnsafePointer(base.advanced(by: idx))
			for ch in 0..<outCh {
				Element.Copy(x: srcContig, inc: 1, y: dst.channelPointer(ch), inc: 1, length: frameCount)
			}
			return
		}
		let head = min(frameCount, period - idx)
		let tail = frameCount - head
		for ch in 0..<outCh {
			let srcCh = (channelCount == 1) ? 0 : min(ch, channelCount - 1)
			let srcBase = UnsafePointer(base.advanced(by: srcCh * period))
			let dstPtr = dst.channelPointer(ch)
			if frameCount <= period {
				Element.Copy(x: srcBase.advanced(by: idx), inc: 1, y: dstPtr, inc: 1, length: head)
				if tail > 0 {
					Element.Copy(x: srcBase, inc: 1, y: dstPtr.advanced(by: head), inc: 1, length: tail)
				}
			} else {
				var written = 0
				while written < frameCount {
					let curIdx = positiveMod(startSample + Int64(written))
					let chunk = min(frameCount - written, period - curIdx)
					Element.Copy(x: srcBase.advanced(by: curIdx), inc: 1, y: dstPtr.advanced(by: written), inc: 1, length: chunk)
					written += chunk
				}
			}
		}
	}

	/// Normalized `[0, 1)` periodic linear lookup across `[0 ..< period)` via `MUSE.AltVec.RealElement.LookupPeriodicLinear`.
	@inlinable
	public func lookupPhase01(
		phase01: UnsafePointer<Element>,
		phaseChannelStride: Int,
		into dst: PlanarMutableBuffer<Element>,
		frameCount: Int
	) {
		guard frameCount > 0 else { return }
		let p = period
		let outCh = dst.channelCount
		for ch in (0..<outCh).reversed() {
			let srcCh = (channelCount == 1) ? 0 : min(ch, channelCount - 1)
			let table = UnsafePointer(base.advanced(by: srcCh * p))
			let phPtr = phase01.advanced(by: ch * phaseChannelStride)
			let outPtr = dst.channelPointer(ch)
			Element.LookupPeriodicLinear(
				table: table,
				tableLength: p,
				phase01: phPtr,
				inc: 1,
				result: outPtr,
				inc: 1,
				length: frameCount
			)
		}
	}

	/// Fractional sample-position lookup with linear wrap-around interpolation across `[0 ..< period)`.
	@inlinable
	public func lookupLinear(
		samplePositions: UnsafePointer<Element>,
		positionChannelStride: Int,
		into dst: PlanarMutableBuffer<Element>,
		frameCount: Int
	) {
		guard frameCount > 0 else { return }
		let p = period
		let invPeriod = Element(1.0 / Float64(p))
		let outCh = dst.channelCount
		for ch in (0..<outCh).reversed() {
			let srcCh = (channelCount == 1) ? 0 : min(ch, channelCount - 1)
			let table = UnsafePointer(base.advanced(by: srcCh * p))
			let posPtr = samplePositions.advanced(by: ch * positionChannelStride)
			let outPtr = dst.channelPointer(ch)
			Element.Scale(x: posPtr, inc: 1, y: invPeriod, z: outPtr, inc: 1, length: frameCount)
			Element.LookupPeriodicLinear(
				table: table,
				tableLength: p,
				phase01: UnsafePointer(outPtr),
				inc: 1,
				result: outPtr,
				inc: 1,
				length: frameCount
			)
		}
	}
}

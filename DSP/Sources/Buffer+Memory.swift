//
//  Buffer+Memory.swift
//  MUTE.DSP — Heap, Anonymous Virtual Memory (`mmap`), Mirrored Ring (`mach_vm_remap`) & File-Mapped Backing
//

import Darwin
import Foundation

/// Memory allocation strategy for `Buffer`, `Buffer.Static`, and `Buffer.Lazy`.
public enum MemoryBacking: Hashable, Sendable {
	/// Uses 64-byte aligned heap below `mmapThresholdBytes` and anonymous `mmap` virtual memory at or above it.
	case automatic(mmapThresholdBytes: Int = 65_536)
	/// 64-byte aligned heap allocation (`posix_memalign`).
	case heap
	/// Anonymous page-aligned virtual memory (`mmap(..., MAP_PRIVATE | MAP_ANON)`), deterministically unmapped via `munmap` on `deinit`.
	case virtualMemory
	/// File-backed `mmap` (`MAP_SHARED` when writable, `MAP_PRIVATE` when read-only).
	case mappedFile(URL, readOnly: Bool = false, removeOnDeinit: Bool = false)
}

/// RAII memory slab supporting `.heap`, `.virtualMemory` (`mmap`), and `.mappedFile(URL)` (`mmap`),
/// plus optional hardware virtual-memory ring mirroring (`mach_vm_remap`).
public final class MemorySlab: @unchecked Sendable {
	public enum ResolvedKind: Equatable, Sendable {
		case heap
		case virtualMemory
		case mirroredVirtualRing
		case mappedFile
	}

	public let pointer: UnsafeMutableRawPointer
	public let byteCount: Int
	public let mappedByteCount: Int
	public let kind: ResolvedKind
	private let unlinkPath: String?

	public init(byteCount requestedBytes: Int, backing: MemoryBacking = .automatic()) throws {
		let safeBytes = max(64, requestedBytes)
		let resolved: MemoryBacking
		switch backing {
		case .automatic(let threshold):
			resolved = (safeBytes >= max(4096, threshold)) ? .virtualMemory : .heap
		case .heap, .virtualMemory, .mappedFile:
			resolved = backing
		}

		switch resolved {
		case .heap:
			let aligned = align64(safeBytes)
			var raw: UnsafeMutableRawPointer? = nil
			guard Darwin.posix_memalign(&raw, 64, aligned) == 0, let valid = raw else {
				throw DSPError.allocationFailed("posix_memalign(\(aligned))")
			}
			Darwin.memset(valid, 0, aligned)
			self.pointer = valid
			self.byteCount = safeBytes
			self.mappedByteCount = aligned
			self.kind = .heap
			self.unlinkPath = nil

		case .virtualMemory:
			let pageSize = max(4096, Int(Darwin.getpagesize()))
			let mapped = ((safeBytes + pageSize - 1) / pageSize) * pageSize
			let raw = Darwin.mmap(nil, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
			guard let valid = raw, valid != MAP_FAILED else {
				throw DSPError.allocationFailed("mmap(MAP_ANON, \(mapped))")
			}
			self.pointer = valid
			self.byteCount = safeBytes
			self.mappedByteCount = mapped
			self.kind = .virtualMemory
			self.unlinkPath = nil

		case .mappedFile(let url, let readOnly, let removeOnDeinit):
			let path = url.path
			let fd: Int32
			if readOnly {
				fd = Darwin.open(path, O_RDONLY)
				guard fd >= 0 else {
					throw DSPError.allocationFailed("open(O_RDONLY, \(path))")
				}
			} else {
				fd = Darwin.open(path, O_RDWR | O_CREAT, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH)
				guard fd >= 0 else {
					throw DSPError.allocationFailed("open(O_RDWR, \(path))")
				}
			}
			defer { Darwin.close(fd) }

			var st = Darwin.stat()
			guard Darwin.fstat(fd, &st) == 0 else {
				throw DSPError.allocationFailed("fstat(\(path))")
			}
			let actualBytes: Int
			if readOnly {
				actualBytes = max(1, Int(st.st_size))
			} else {
				actualBytes = max(safeBytes, Int(st.st_size))
				if Int(st.st_size) < actualBytes {
					guard Darwin.ftruncate(fd, off_t(actualBytes)) == 0 else {
						throw DSPError.allocationFailed("ftruncate(\(path), \(actualBytes))")
					}
				}
			}
			let prot = readOnly ? PROT_READ : (PROT_READ | PROT_WRITE)
			let flags = readOnly ? MAP_PRIVATE : MAP_SHARED
			let raw = Darwin.mmap(nil, actualBytes, prot, flags, fd, 0)
			guard let valid = raw, valid != MAP_FAILED else {
				throw DSPError.allocationFailed("mmap(file: \(path), \(actualBytes))")
			}
			self.pointer = valid
			self.byteCount = actualBytes
			self.mappedByteCount = actualBytes
			self.kind = .mappedFile
			self.unlinkPath = removeOnDeinit ? path : nil

		case .automatic:
			preconditionFailure("Unreachable")
		}
	}

	/// Allocates a hardware-mirrored circular virtual memory buffer of `[0 ..< 2 * pageAlignedBytes)` where
	/// the second half maps to the identical physical pages as the first half via `vm_remap`.
	public init(mirroredRingMinimumBytes: Int) throws {
		let pageSize = max(4096, Int(Darwin.getpagesize()))
		let halfBytes = max(pageSize, ((mirroredRingMinimumBytes + pageSize - 1) / pageSize) * pageSize)
		let totalBytes = halfBytes * 2

		var totalAddr: vm_address_t = 0
		guard vm_allocate(mach_task_self_, &totalAddr, vm_size_t(totalBytes), VM_FLAGS_ANYWHERE) == KERN_SUCCESS else {
			throw DSPError.allocationFailed("vm_allocate(\(totalBytes))")
		}
		var mirrorAddr: vm_address_t = totalAddr + vm_address_t(halfBytes)
		var curProt: vm_prot_t = 0
		var maxProt: vm_prot_t = 0
		let kr = vm_remap(
			mach_task_self_,
			&mirrorAddr,
			vm_size_t(halfBytes),
			0,
			VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
			mach_task_self_,
			totalAddr,
			0,
			&curProt,
			&maxProt,
			VM_INHERIT_DEFAULT
		)
		guard kr == KERN_SUCCESS, mirrorAddr == totalAddr + vm_address_t(halfBytes), let valid = UnsafeMutableRawPointer(bitPattern: UInt(totalAddr)) else {
			vm_deallocate(mach_task_self_, totalAddr, vm_size_t(totalBytes))
			throw DSPError.allocationFailed("vm_remap(\(halfBytes))")
		}
		Darwin.memset(valid, 0, halfBytes)
		self.pointer = valid
		self.byteCount = halfBytes
		self.mappedByteCount = totalBytes
		self.kind = .mirroredVirtualRing
		self.unlinkPath = nil
	}

	deinit {
		switch kind {
		case .heap:
			Darwin.free(pointer)
		case .virtualMemory, .mappedFile:
			Darwin.munmap(pointer, mappedByteCount)
		case .mirroredVirtualRing:
			vm_deallocate(mach_task_self_, vm_address_t(UInt(bitPattern: pointer)), vm_size_t(mappedByteCount))
		}
		if let path = unlinkPath {
			Darwin.unlink(path)
		}
	}
}

/// Planar circular ring storage generic over `Element: DSPScalar`, backed by `MemorySlab`.
public final class SharedRingStorage<Element: DSPScalar>: @unchecked Sendable {
	public let channelCount: Int
	public let period: Int
	public let slab: MemorySlab
	public let base: UnsafeMutablePointer<Element>

	public init(channelCount: Int, period: Int, backing: MemoryBacking = .automatic()) throws {
		let ch = max(1, channelCount)
		let p = max(1, period)
		let totalBytes = ch * p * MemoryLayout<Element>.stride
		let slab = try MemorySlab(byteCount: totalBytes, backing: backing)
		self.channelCount = ch
		self.period = p
		self.slab = slab
		self.base = slab.pointer.assumingMemoryBound(to: Element.self)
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
		let head = min(frameCount, period - idx)
		let tail = frameCount - head
		let outCh = dst.channelCount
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

	/// Fractional sample-position lookup with linear wrap-around interpolation across `[0 ..< period)`.
	@inlinable
	public func lookupLinear(
		samplePositions: UnsafePointer<Element>,
		positionChannelStride: Int,
		into dst: PlanarMutableBuffer<Element>,
		frameCount: Int
	) {
		let p = period
		let pf = Float64(p)
		let outCh = dst.channelCount
		for ch in (0..<outCh).reversed() {
			let srcCh = (channelCount == 1) ? 0 : min(ch, channelCount - 1)
			let table = UnsafePointer(base.advanced(by: srcCh * p))
			let posPtr = samplePositions.advanced(by: ch * positionChannelStride)
			let outPtr = dst.channelPointer(ch)
			for i in 0..<frameCount {
				var pos = posPtr[i].float64.truncatingRemainder(dividingBy: pf)
				if pos < 0 { pos += pf }
				let fl = pos.rounded(.down)
				let frac = Element(pos - fl)
				let i0 = Int(fl) % p
				let i1 = (i0 + 1 == p) ? 0 : (i0 + 1)
				let s0 = table[i0]
				let s1 = table[i1]
				outPtr[i] = s0 + frac * (s1 - s0)
			}
		}
	}
}

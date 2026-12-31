//
//  Buffer.swift
//  MUTE.DSP — Planar Ring / Offline Buffer & Generic `Buffer.Static<Element>` (`MUCE.Auxiliary.Autorelease.Memory`)
//

import Auxiliary
import CoreMedia
import Foundation
import func KSP.mix_linear

/// Concrete `Float64` planar circular/offline buffer (`[stream][period]`), backed by `MUCE.Auxiliary.Autorelease.Memory`
/// (supporting `.heap`, `.virtualMemory`, `.mirroredRing`, and `.mappedFile(URL)`).
/// Also serves as the namespace for `Buffer.Static<Element>`, `Buffer.Lazy<Element>`, `Buffer.Loop<Element>`, and `Buffer.Tap<Element>`.
public struct Buffer: @unchecked Sendable {
	public let stream: Int
	public let period: Int
	@usableFromInline let memory: Autorelease.Memory
	public let memoryBackingKind: MemoryBacking.ResolvedKind
	@usableFromInline let offset: Int

	@usableFromInline
	init(
		stream: Int,
		period: Int,
		memory: Autorelease.Memory,
		kind: MemoryBacking.ResolvedKind,
		offset: Int
	) {
		self.stream = stream
		self.period = period
		self.memory = memory
		self.memoryBackingKind = kind
		self.offset = offset
	}

	public typealias Object = BufferReadable

	public init(stream rows: Int, period cols: Int, backing: MemoryBacking = .automatic()) {
		let r = Swift.max(1, rows)
		let c = Swift.max(1, cols)
		let bytes = r * c * MemoryLayout<Float64>.stride
		let allocated = (try? backing.makeMemory(byteCount: bytes))
			?? (Autorelease.Memory(byteCount: bytes, alignment: 64, zeroed: true), .heap)
		self.stream = rows
		self.period = cols
		self.memory = allocated.memory
		self.memoryBackingKind = allocated.kind
		self.offset = 0
	}

	@inlinable
	@_transparent
	public var start: UnsafeMutablePointer<Float64> {
		memory.start.advanced(by: offset).assumingMemoryBound(to: Float64.self)
	}

	@inlinable
	@_transparent
	public var unsafeMutableBufferPointer: some Collection<UnsafeMutableBufferPointer<Float64>> {
		Swift.stride(from: 0, to: stream * period, by: period).lazy.map {
			UnsafeMutableBufferPointer(start: start.advanced(by: $0), count: period)
		}
	}

	@inlinable
	@_transparent
	public func withUnsafePointer<R>(_ body: (UnsafePointer<Float64>) throws -> R) rethrows -> R {
		try body(UnsafePointer(start))
	}

	@inlinable
	@_transparent
	public func withUnsafeMutablePointer<R>(_ body: (UnsafeMutablePointer<Float64>) throws -> R) rethrows -> R {
		try body(start)
	}
}

// MARK: - Buffer as One-Shot `Stream<Float64>`

extension Buffer: Stream {
	public typealias Element = Float64

	@inlinable
	public var count: Int { stream }

	public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Float64> {
		try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
		guard stream > 0 else { throw DSPError.invalidChannelCount(stream) }
		let captured = self
		return Kernel(count: stream, sampleRate: sampleRate, capacity: capacity) { ctx, out in
			let n = ctx.frameCount
			let lower = Int(ctx.sampleTime)
			let upper = lower + n
			let range = lower..<upper
			let valid = range.clamped(to: 0..<captured.period)
			out.clear(frames: n)
			if !valid.isEmpty {
				let dstOffset = valid.lowerBound - lower
				for ch in 0..<captured.stream {
					Float64.Copy(
						x: UnsafePointer(captured.start.advanced(by: ch * captured.period + valid.lowerBound)), inc: 1,
						y: out.channelPointer(ch).advanced(by: dstOffset), inc: 1,
						length: valid.count
					)
				}
			}
		}
	}
}

// MARK: - Circular Ring, Lookup & Overlap-Add Operations on `Buffer`

extension Buffer {
	@inlinable
	@_transparent
	func positiveMod(_ cursor: Int) -> Int {
		guard period > 0 else { return 0 }
		let r = cursor % period
		return r >= 0 ? r : r + period
	}

	@inlinable
	@_transparent
	public func copy(cursor: Int, length: Int, target: UnsafeMutablePointer<Float64>, stride: Int) {
		guard length > 0, period > 0, stream > 0 else { return }
		let source = UnsafePointer(start)
		let base = positiveMod(cursor)
		let head = Swift.min(length, period - base)
		let tail = Swift.max(0, length - head)
		DSP.copy(x: source.advanced(by: base), ldx: period, y: target, ldy: stride, rows: stream, cols: head)
		if tail > 0 {
			DSP.copy(x: source, ldx: period, y: target.advanced(by: head), ldy: stride, rows: stream, cols: tail)
		}
	}

	@inlinable
	@_transparent
	public func copy(cursor: Int, length: Int, source: UnsafePointer<Float64>, stride: Int) {
		guard length > 0, period > 0, stream > 0 else { return }
		let target = start
		let base = positiveMod(cursor)
		let head = Swift.min(length, period - base)
		let tail = Swift.max(0, length - head)
		DSP.copy(x: source, ldx: stride, y: target.advanced(by: base), ldy: period, rows: stream, cols: head)
		if tail > 0 {
			DSP.copy(x: source.advanced(by: head), ldx: stride, y: target, ldy: period, rows: stream, cols: tail)
		}
	}

	@inlinable
	@_transparent
	public func read(cursor: UnsafePointer<Float64>, length: Int, target: UnsafeMutablePointer<Float64>, stride: Int) {
		guard length > 0, period > 0, stream > 0 else { return }
		let source = UnsafePointer(start)
		let invPeriod = 1.0 / Float64(period)
		for ch in (0..<stream).reversed() {
			let dst = target.advanced(by: ch * stride)
			Float64.Scale(x: cursor, inc: 1, y: invPeriod, z: dst, inc: 1, length: length)
			Float64.LookupPeriodicLinear(
				table: source.advanced(by: ch * period),
				tableLength: period,
				phase01: UnsafePointer(dst),
				inc: 1,
				result: dst,
				inc: 1,
				length: length
			)
		}
	}

	@inlinable
	@_transparent
	public func flush(cursor: Int, length: Int) {
		guard length > 0, period > 0, stream > 0 else { return }
		let source = start
		let base = positiveMod(cursor)
		let head = Swift.min(length, period - base)
		let tail = Swift.max(0, length - head)
		for ch in 0..<stream {
			let p = source.advanced(by: ch * period)
			Float64.Zero(x: p.advanced(by: base), inc: 1, length: head)
			if tail > 0 {
				Float64.Zero(x: p, inc: 1, length: tail)
			}
		}
	}

	@inlinable
	@_transparent
	public func fetch(cursor: Int, length: Int, window: UnsafePointer<Float64>, target: UnsafeMutablePointer<Float64>, stride: Int) {
		guard length > 0, period > 0, stream > 0 else { return }
		let source = UnsafePointer(start)
		let base = positiveMod(cursor)
		let head = Swift.min(length, period - base)
		let tail = Swift.max(0, length - head)
		for ch in 0..<stream {
			let s = source.advanced(by: ch * period)
			let t = target.advanced(by: ch * stride)
			Float64.Mul(x: window, inc: 1, y: s.advanced(by: base), inc: 1, z: t, inc: 1, length: head)
			if tail > 0 {
				Float64.Mul(x: window.advanced(by: head), inc: 1, y: s, inc: 1, z: t.advanced(by: head), inc: 1, length: tail)
			}
		}
	}

	@inlinable
	@_transparent
	public func merge(cursor: Int, length: Int, window: UnsafePointer<Float64>, source: UnsafePointer<Float64>, stride: Int) {
		guard length > 0, period > 0, stream > 0 else { return }
		let target = start
		let base = positiveMod(cursor)
		let head = Swift.min(length, period - base)
		let tail = Swift.max(0, length - head)
		for ch in 0..<stream {
			let s = source.advanced(by: ch * stride)
			let t = target.advanced(by: ch * period)
			Float64.FMA(x: window, inc: 1, y: s, inc: 1, z: UnsafePointer(t.advanced(by: base)), inc: 1, w: t.advanced(by: base), inc: 1, length: head)
			if tail > 0 {
				Float64.FMA(x: window.advanced(by: head), inc: 1, y: s.advanced(by: head), inc: 1, z: UnsafePointer(t), inc: 1, w: t, inc: 1, length: tail)
			}
		}
	}

	@inlinable
	@_transparent
	public func blend(cursor: Int, length: Int, weight: UnsafePointer<Float64>, source: UnsafePointer<Float64>, stride: Int) {
		guard length > 0, period > 0, stream > 0 else { return }
		let target = start
		let base = positiveMod(cursor)
		let head = Swift.min(length, period - base)
		let tail = Swift.max(0, length - head)
		for ch in 0..<stream {
			let s = source.advanced(by: ch * stride)
			let t = target.advanced(by: ch * period)
			mix_linear(t.advanced(by: base), s, weight, t.advanced(by: base), head)
			if tail > 0 {
				mix_linear(t, s.advanced(by: head), weight.advanced(by: head), t, tail)
			}
		}
	}
}

// MARK: - Generic `Buffer.Static<Element>` (`Float32` & `Float64`)

extension Buffer {
	/// Reference-counted static audio/wavetable sample buffer generic over `Element: DSPScalar`,
	/// supporting `.heap`, `.virtualMemory`, `.mirroredRing`, and `.mappedFile(URL)` backing.
	public final class Static<Element: DSPScalar>: Stream, @unchecked Sendable {
		public let count: Int
		public let period: Int
		public let loop: Bool
		public let storage: SharedRingStorage<Element>

		public init(
			count: Int,
			period: Int,
			loop: Bool = false,
			backing: MemoryBacking = .automatic()
		) throws {
			guard count > 0 else { throw DSPError.invalidChannelCount(count) }
			guard period > 0 else { throw DSPError.invalidCapacity(period) }
			self.count = count
			self.period = period
			self.loop = loop
			self.storage = try SharedRingStorage<Element>(channelCount: count, period: period, backing: backing)
		}

		public convenience init(
			channels: [[Element]],
			loop: Bool = false,
			backing: MemoryBacking = .automatic()
		) throws {
			let chCount = channels.count
			let p = channels.map(\.count).max() ?? 0
			try self.init(count: chCount, period: p, loop: loop, backing: backing)
			for (ch, row) in channels.enumerated() where !row.isEmpty {
				row.withUnsafeBufferPointer { buf in
					Element.Copy(x: buf.baseAddress!, inc: 1, y: storage.base.advanced(by: ch * p), inc: 1, length: row.count)
				}
			}
		}

		public var backingKind: MemoryBacking.ResolvedKind {
			storage.backingKind
		}

		@inlinable
		public func channelBuffer(_ channel: Int) -> UnsafeMutableBufferPointer<Element> {
			precondition(channel >= 0 && channel < count)
			return UnsafeMutableBufferPointer(start: storage.base.advanced(by: channel * period), count: period)
		}

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let ring = storage
			let chCount = count
			let p = period
			let isLoop = loop
			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity) { ctx, out in
				let n = ctx.frameCount
				if isLoop {
					ring.readWindow(startSample: ctx.sampleTime, into: out, frameCount: n)
				} else {
					let lower = Int(ctx.sampleTime)
					let valid = (lower..<(lower + n)).clamped(to: 0..<p)
					out.clear(frames: n)
					if !valid.isEmpty {
						let dstOff = valid.lowerBound - lower
						for ch in 0..<chCount {
							Element.Copy(
								x: UnsafePointer(ring.base.advanced(by: ch * p + valid.lowerBound)), inc: 1,
								y: out.channelPointer(ch).advanced(by: dstOff), inc: 1,
								length: valid.count
							)
						}
					}
				}
			}
		}
	}
}

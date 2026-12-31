//
//  Buffer+IO.swift
//  MUTE.DSP — File-Mapped `Buffer` Initializers (`MUCE.Auxiliary.Autorelease.Memory`) & Offline `Stream` Rendering
//

import Auxiliary
import CoreMedia
import Foundation

extension Buffer {
	public init(raw path: String, offset: Int = 0, stream: Int) throws {
		let mem: Autorelease.Memory
		do {
			mem = try Autorelease.Memory(ro: path)
		} catch {
			throw DSPError.allocationFailed("Autorelease.Memory(ro: \(path)): \(error)")
		}
		let p = max(1, (mem.count - offset) / max(1, stream) / MemoryLayout<Float64>.stride)
		self.init(stream: stream, period: p, memory: mem, kind: .mappedFile, offset: offset)
	}

	public init(raw path: String, offset: Int = 0, period: Int) throws {
		let mem: Autorelease.Memory
		do {
			mem = try Autorelease.Memory(ro: path)
		} catch {
			throw DSPError.allocationFailed("Autorelease.Memory(ro: \(path)): \(error)")
		}
		let s = max(1, (mem.count - offset) / max(1, period) / MemoryLayout<Float64>.stride)
		self.init(stream: s, period: period, memory: mem, kind: .mappedFile, offset: offset)
	}

	public init(ro path: String, offset: Int = 0, period: Int) throws {
		try self.init(raw: path, offset: offset, period: period)
	}

	public init(stream: Int, period: Int, offset: Int = 0, backing storage: String, release: Bool) throws {
		let minBytes = stream * period * MemoryLayout<Float64>.stride + offset
		let mem: Autorelease.Memory
		do {
			mem = try Autorelease.Memory(rw: storage, minimum: minBytes, release: release)
		} catch {
			throw DSPError.allocationFailed("Autorelease.Memory(rw: \(storage)): \(error)")
		}
		self.init(stream: stream, period: period, memory: mem, kind: .mappedFile, offset: offset)
	}

	public init<S: Stream>(
		stream: S,
		sampleRate: Float64,
		capacity: some Duration,
		blockSize: Int? = nil,
		backing: MemoryBacking = .automatic()
	) throws where S.Element == Float64 {
		let totalSamples = max(1, capacity.samples(sampleRate: sampleRate))
		self.init(stream: stream.count, period: totalSamples, backing: backing)
		try self.import(stream: stream, sampleRate: sampleRate, blockSize: blockSize)
	}

	public init<S: Stream>(
		stream: S,
		interval: CMTime,
		capacity: any Duration,
		progress: Optional<any Duration> = .none
	) throws where S.Element == Float64 {
		let sr = Float64(interval.timescale) / Float64(max(1, interval.value))
		let blk = progress.map { max(1, $0.samples(sampleRate: sr)) }
		let totalSamples = max(1, capacity.samples(sampleRate: sr))
		self.init(stream: stream.count, period: totalSamples)
		try self.import(stream: stream, sampleRate: sr, blockSize: blk)
	}

	public init<S: Stream>(
		stream: S,
		interval: CMTime,
		capacity: any Duration,
		progress: Optional<any Duration> = .none,
		backing storage: String,
		release: Bool
	) throws where S.Element == Float64 {
		let sr = Float64(interval.timescale) / Float64(max(1, interval.value))
		let blk = progress.map { max(1, $0.samples(sampleRate: sr)) }
		let totalSamples = max(1, capacity.samples(sampleRate: sr))
		try self.init(stream: stream.count, period: totalSamples, backing: storage, release: release)
		try self.import(stream: stream, sampleRate: sr, blockSize: blk)
	}

	public func `import`<S: Stream>(
		stream: S,
		sampleRate: Float64,
		blockSize: Int? = nil
	) throws where S.Element == Float64 {
		let step = max(1, min(period, blockSize ?? period))
		let kernel = try stream(sampleRate: sampleRate, capacity: step)
		let ws = kernel.makeWorkspace()
		var cursor = 0
		while cursor < period {
			let len = min(step, period - cursor)
			let out = PlanarMutableBuffer<Float64>.strided(
				base: start.advanced(by: cursor),
				channelCount: self.stream,
				frameCount: len,
				stride: period
			)
			let ctx = RenderContext<Float64>(
				sampleTime: Int64(cursor),
				frameCount: len,
				flags: [.offline],
				workspace: ws.baseAddress
			)
			kernel(ctx, into: out)
			cursor += len
		}
	}

	public func `import`<S: Stream>(
		stream: S,
		interval: CMTime,
		capacity: Optional<any Duration> = .none
	) throws where S.Element == Float64 {
		let sr = (interval.isNumeric && interval.value > 0)
			? (Float64(interval.timescale) / Float64(interval.value))
			: 48_000.0
		let blk = capacity.map { max(1, $0.samples(sampleRate: sr)) }
		try self.import(stream: stream, sampleRate: sr, blockSize: blk)
	}
}

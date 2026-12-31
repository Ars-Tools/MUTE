//
//  Buffer+Slice.swift
//  MUTE.DSP — `RandomAccessCollection` Channel Slicing on `Buffer`
//

import Foundation

extension Buffer {
	@inlinable
	public var startIndex: Int { 0 }

	@inlinable
	public var endIndex: Int { stream }

	@inlinable
	public subscript(position: Int) -> Buffer {
		get { self[position..<(position + 1)] }
		set { self[position..<(position + 1)] = newValue }
	}

	public subscript(bounds: Range<Int>) -> Buffer {
		get {
			Buffer(
				stream: bounds.count,
				period: period,
				memory: memory,
				kind: memoryBackingKind,
				offset: offset + (bounds.lowerBound * period) * MemoryLayout<Float64>.stride
			)
		}
		set {
			DSP.copy(
				x: UnsafePointer(newValue.start),
				ldx: newValue.period,
				y: start.advanced(by: bounds.lowerBound * period),
				ldy: period,
				rows: Swift.min(bounds.count, newValue.stream),
				cols: Swift.min(period, newValue.period)
			)
		}
	}

	public subscript(bounds: some RangeExpression<Int>) -> Buffer {
		get { self[bounds.relative(to: 0..<stream)] }
		set { self[bounds.relative(to: 0..<stream)] = newValue }
	}

	@inlinable
	public subscript(stream: Int, sample: Int) -> Float64 {
		_read { yield start[stream * period + sample] }
		_modify { yield &start[stream * period + sample] }
	}

	@inlinable
	public subscript(bounds: some RangeExpression<Int>, sample: Int) -> [Float64] {
		let b = bounds.relative(to: 0..<stream)
		return b.map { ch in start[ch * period + sample] }
	}
}

//
//  AUv3+ParameterRamp.swift
//  MUTE.ASP — Zero-Allocation Sample-Accurate AUv3 `.parameterRamp` Engine
//

import AudioToolbox

/// Pre-allocated active `.parameterRamp` slot safe for C / Swift real-time audio render threads.
public struct AUParameterRampSlot: Sendable, Equatable {
	public var address: UInt64 = 0
	public var startValue: Double = 0.0
	public var targetValue: Double = 0.0
	public var doneFrames: Int32 = 0
	public var totalFrames: Int32 = 0

	public init() {}
}

/// Fixed-capacity (32-slot) sample-accurate parameter ramp state machine with zero heap allocations.
public struct AUParameterRampTable: Sendable {
	public static let capacity: Int = 32
	public static let defaultStepQuantum: Int32 = 8

	public var slots: InlineArray<32, AUParameterRampSlot>
	public var count: Int32 = 0
	public var stepQuantum: Int32

	public init(stepQuantum: Int32 = Self.defaultStepQuantum) {
		self.slots = .init(repeating: AUParameterRampSlot())
		self.count = 0
		self.stepQuantum = max(1, stepQuantum)
	}

	@inlinable
	@inline(__always)
	public mutating func reset() {
		count = 0
	}

	@inlinable
	@inline(__always)
	public mutating func cancel(address: UInt64) {
		var i = 0
		var n = Int(count)
		while i < n {
			if slots[i].address == address {
				var j = i
				while j + 1 < n {
					slots[j] = slots[j + 1]
					j += 1
				}
				n -= 1
				count = Int32(n)
			} else {
				i += 1
			}
		}
	}

	@inlinable
	@inline(__always)
	public func interpolatedValue(for address: UInt64) -> Double? {
		let n = Int(count)
		for i in 0..<n {
			let r = slots[i]
			if r.address == address && r.totalFrames > 0 {
				return r.startValue + (r.targetValue - r.startValue) * (Double(r.doneFrames) / Double(r.totalFrames))
			}
		}
		return nil
	}

	@inlinable
	@inline(__always)
	public mutating func start(
		address: UInt64,
		fallbackCurrentValue: (UInt64) -> Double,
		targetValue: AUValue,
		durationFrames: AUAudioFrameCount,
		preElapsedFrames: Int64 = 0,
		apply: (UInt64, AUValue) -> Void
	) {
		if durationFrames == 0 || preElapsedFrames >= Int64(durationFrames) {
			cancel(address: address)
			apply(address, targetValue)
			return
		}
		let startVal = interpolatedValue(for: address) ?? fallbackCurrentValue(address)
		let total = max(1, Int32(clamping: durationFrames))
		let initialDone = max(0, min(total - 1, Int32(clamping: preElapsedFrames)))

		var slotIdx = -1
		let n = Int(count)
		for i in 0..<n where slots[i].address == address {
			slotIdx = i
			break
		}
		if slotIdx < 0 {
			if n < Self.capacity {
				slotIdx = n
				count = Int32(n + 1)
			} else {
				slotIdx = 0
			}
		}
		var ramp = AUParameterRampSlot()
		ramp.address = address
		ramp.startValue = startVal
		ramp.targetValue = Double(targetValue)
		ramp.doneFrames = initialDone
		ramp.totalFrames = total
		slots[slotIdx] = ramp

		if initialDone > 0 {
			let cur = startVal + (Double(targetValue) - startVal) * (Double(initialDone) / Double(total))
			apply(address, AUValue(cur))
		}
	}

	@inlinable
	@inline(__always)
	public func nextStep(maxFrames: Int32) -> Int32 {
		let n = Int(count)
		if n <= 0 { return maxFrames }
		var minRem = maxFrames
		for i in 0..<n {
			let rem = max(1, slots[i].totalFrames - slots[i].doneFrames)
			if rem < minRem { minRem = rem }
		}
		return min(maxFrames, min(minRem, stepQuantum))
	}

	@inlinable
	@inline(__always)
	public mutating func advance(by stepFrames: Int32, apply: (UInt64, AUValue) -> Void) {
		guard stepFrames > 0 else { return }
		var i = 0
		while i < Int(count) {
			var r = slots[i]
			let done = min(r.totalFrames, r.doneFrames + stepFrames)
			r.doneFrames = done
			if done >= r.totalFrames {
				let n = Int(count)
				var j = i
				while j + 1 < n {
					slots[j] = slots[j + 1]
					j += 1
				}
				count = Int32(n - 1)
				apply(r.address, AUValue(r.targetValue))
			} else {
				slots[i] = r
				let val = r.startValue + (r.targetValue - r.startValue) * (Double(done) / Double(r.totalFrames))
				apply(r.address, AUValue(val))
				i += 1
			}
		}
	}
}

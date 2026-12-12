//
//  AUv3+ParameterStore.swift
//  MUTE.ASP — @Observable MainActor AUParameterTree Store & Slot for SwiftUI / UI Bindings
//

@preconcurrency import AudioToolbox
import Foundation
import Observation
import Signal
import SwiftUI

@Observable
@MainActor
public final class AUParameterSlot {
	public let address: AUParameterAddress
	public let identifier: String
	public let displayName: String
	public let unitName: String
	public let range: ClosedRange<Double>
	public let defaultValue: Double

	public private(set) var currentValue: Double

	@ObservationIgnored fileprivate weak var auParameter: AUParameter?
	@ObservationIgnored fileprivate weak var parentStore: AUParameterStore?

	internal init(parameter: AUParameter, store: AUParameterStore, defaultValue: Double? = nil) {
		self.auParameter = parameter
		self.parentStore = store
		self.address = parameter.address
		self.identifier = parameter.identifier
		self.displayName = parameter.displayName
		self.unitName = parameter.unitName ?? ""
		let lo = Double(parameter.minValue)
		let hi = max(lo, Double(parameter.maxValue))
		self.range = lo...hi
		let initial = Double(parameter.value)
		self.defaultValue = defaultValue ?? initial
		self.currentValue = initial
	}

	public init(
		address: AUParameterAddress = 0,
		identifier: String = "param",
		displayName: String = "Parameter",
		unitName: String = "",
		range: ClosedRange<Double> = 0.0...1.0,
		defaultValue: Double = 0.0
	) {
		self.auParameter = nil
		self.parentStore = nil
		self.address = address
		self.identifier = identifier
		self.displayName = displayName
		self.unitName = unitName
		self.range = range
		let clamped = max(range.lowerBound, min(range.upperBound, defaultValue))
		self.defaultValue = clamped
		self.currentValue = clamped
	}

	fileprivate func receiveObservedValue(_ val: AUValue) {
		let v = max(range.lowerBound, min(range.upperBound, Double(val)))
		if abs(currentValue - v) > 1.0e-7 {
			currentValue = v
		}
	}

	public func setValue(_ newValue: Double) {
		setValue(newValue, eventType: .value)
	}

	public func setValue(_ newValue: Double, eventType: AUParameterAutomationEventType) {
		let clamped = max(range.lowerBound, min(range.upperBound, newValue))
		currentValue = clamped
		guard let param = auParameter else { return }
		if let tok = parentStore?.observerToken {
			param.setValue(AUValue(clamped), originator: tok, atHostTime: 0, eventType: eventType)
		} else {
			param.value = AUValue(clamped)
		}
	}

	public func beginTouch() {
		guard let param = auParameter, let tok = parentStore?.observerToken else { return }
		param.setValue(param.value, originator: tok, atHostTime: 0, eventType: .touch)
	}

	public func endTouch() {
		guard let param = auParameter, let tok = parentStore?.observerToken else { return }
		param.setValue(param.value, originator: tok, atHostTime: 0, eventType: .release)
	}

	public func binding() -> Binding<Double> {
		Binding(
			get: { self.currentValue },
			set: { self.setValue($0, eventType: .value) }
		)
	}

	public func formattedString() -> String {
		if let param = auParameter {
			var v = AUValue(currentValue)
			return param.string(fromValue: &v)
		}
		return unitName.isEmpty
			? String(format: "%.2f", currentValue)
			: String(format: "%.2f %@", currentValue, unitName)
	}
}

@Observable
@MainActor
public final class AUParameterStore {
	@ObservationIgnored private nonisolated(unsafe) weak var parameterTree: AUParameterTree?
	@ObservationIgnored fileprivate nonisolated(unsafe) var observerToken: AUParameterObserverToken?
	@ObservationIgnored private var slots: [AUParameterAddress: AUParameterSlot] = [:]

	public init(parameterTree: AUParameterTree? = nil) {
		if let tree = parameterTree {
			attach(parameterTree: tree)
		}
	}

	deinit {
		if let tree = parameterTree, let tok = observerToken {
			tree.removeParameterObserver(tok)
		}
	}

	private nonisolated static func installTreeObserver(
		on tree: AUParameterTree,
		handler: @escaping @Sendable (AUParameterAddress, AUValue) -> Void
	) -> AUParameterObserverToken {
		tree.token(byAddingParameterObserver: { address, newValue in
			handler(address, newValue)
		})
	}

	public func attach(parameterTree newTree: AUParameterTree?) {
		if let oldTree = parameterTree, let tok = observerToken {
			oldTree.removeParameterObserver(tok)
			observerToken = nil
		}
		self.parameterTree = newTree
		self.slots.removeAll()

		guard let tree = newTree else { return }
		observerToken = Self.installTreeObserver(on: tree) { [weak self] address, newValue in
			Task { @MainActor [weak self] in
				self?.slots[address]?.receiveObservedValue(newValue)
			}
		}
	}

	public func slot(forAddress address: AUParameterAddress, defaultValue: Double? = nil) -> AUParameterSlot {
		if let existing = slots[address] {
			return existing
		}
		let created: AUParameterSlot
		if let tree = parameterTree, let param = tree.parameter(withAddress: address) {
			created = AUParameterSlot(parameter: param, store: self, defaultValue: defaultValue)
		} else {
			created = AUParameterSlot(address: address, defaultValue: defaultValue ?? 0.0)
		}
		slots[address] = created
		return created
	}

	public func binding(forAddress address: AUParameterAddress, defaultValue: Double? = nil) -> Binding<Double> {
		slot(forAddress: address, defaultValue: defaultValue).binding()
	}

	public func syncAllFromTree() {
		guard let tree = parameterTree else { return }
		for (addr, slot) in slots {
			if let param = tree.parameter(withAddress: addr) {
				slot.receiveObservedValue(param.value)
			}
		}
	}
}

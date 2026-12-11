//
//  AUv3+AUParameterNode+.swift
//  MUTE
//
//  Created by Kota on 7/4/R7.
//
@preconcurrency import typealias Foundation.NSObject
@preconcurrency import typealias Foundation.NSKeyValueObservation
@preconcurrency import typealias Foundation.NSNumber
@preconcurrency import typealias AudioUnit.AudioUnitParameterUnit
@preconcurrency import typealias AudioUnit.AudioUnitParameterOptions
@preconcurrency import typealias AudioUnit.AUValue
@preconcurrency import typealias AudioUnit.AUParameterNode
@preconcurrency import typealias AudioUnit.AUParameterAddress
@preconcurrency import typealias AudioUnit.AUParameter
@preconcurrency import typealias AudioUnit.AUParameterGroup
@preconcurrency import typealias AudioUnit.AUParameterTree
@preconcurrency import typealias AudioUnit.AUParameterObserver
@preconcurrency import typealias AudioUnit.AUParameterObserverToken
@preconcurrency import typealias AUExtension.AUParameter
@preconcurrency import typealias AUExtension.AUParameterGroup
@preconcurrency import Observation
import Synchronization
import Signal
@dynamicMemberLookup
public protocol AUParameterNodeDynamicMemberLookup: AUParameterNode {
	func value(forKey: String) -> Optional<Any>
}
extension AUParameterNodeDynamicMemberLookup {
	@inlinable
	public subscript<T: AUParameterNode>(dynamicMember dynamicMember: String) -> T! {
		@inlinable
		_read {
			yield value(forKey: dynamicMember)as?T
		}
		@inlinable
		set {
			setValue(newValue, forKey: dynamicMember)
		}
	}
}
extension AUParameterNode: @retroactive Observable {}
extension AUParameterNode: AUParameterNodeDynamicMemberLookup {}
extension AUParameter: @retroactive @unchecked Sendable {}

/// Multiplexes a single `AUParameterObserverToken` across arbitrarily many `MUCE.Signal` subscribers
/// (e.g. polyphonic DSP voice closures + UI observers) and unregisters when the last subscriber cancels.
@usableFromInline
final class AUParameterSignalHub: Sendable {
	private struct Entry {
		weak var parameter: AUParameter?
		var tokenBits: Int = 0
		var kvoObservation: NSKeyValueObservation?
		var lastValueBits: UInt32 = 0
		var nextSubID: UInt64 = 1
		var subscribers: [(id: UInt64, yield: @Sendable (AUValue) -> Void)] = []
	}

	@usableFromInline
	static let shared = AUParameterSignalHub()
	private let table = Mutex<[ObjectIdentifier: Entry]>([:])

	@usableFromInline
	func addSubscriber(
		to param: AUParameter,
		emitInitial: Bool = true,
		yield: @escaping @Sendable (AUValue) -> Void
	) -> any CancellableToken {
		let initialValue = param.value
		if emitInitial {
			yield(initialValue)
		}
		let key = ObjectIdentifier(param)
		let subID: UInt64 = table.withLock { map in
			if var existing = map[key], existing.parameter != nil {
				let id = existing.nextSubID
				existing.nextSubID &+= 1
				existing.subscribers.append((id: id, yield: yield))
				map[key] = existing
				return id
			} else {
				let id: UInt64 = 1
				var fresh = Entry(
					parameter: param,
					tokenBits: 0,
					kvoObservation: nil,
					lastValueBits: initialValue.bitPattern,
					nextSubID: 2,
					subscribers: [(id: id, yield: yield)]
				)
				let kvo = param.observe(\.value, options: [.new]) { [weak self] target, change in
					let v = change.newValue ?? target.value
					self?.broadcast(key: key, value: v)
				}
				let tok = param.token(byAddingParameterObserver: { [weak self] _, newValue in
					self?.broadcast(key: key, value: newValue)
				})
				fresh.kvoObservation = kvo
				fresh.tokenBits = Int(bitPattern: tok)
				map[key] = fresh
				return id
			}
		}
		return SubscriptionToken { [weak self] in
			self?.removeSubscriber(key: key, subID: subID)
		}
	}

	private func broadcast(key: ObjectIdentifier, value: AUValue) {
		let bits = value.bitPattern
		let listeners = table.withLock { map -> [@Sendable (AUValue) -> Void] in
			guard var entry = map[key] else { return [] }
			guard entry.lastValueBits != bits else { return [] }
			entry.lastValueBits = bits
			map[key] = entry
			return entry.subscribers.map(\.yield)
		}
		for fn in listeners {
			fn(value)
		}
	}

	private func removeSubscriber(key: ObjectIdentifier, subID: UInt64) {
		let toRemove: (AUParameter?, Int, NSKeyValueObservation?)? = table.withLock { map in
			guard var entry = map[key] else { return nil }
			entry.subscribers.removeAll { $0.id == subID }
			if entry.subscribers.isEmpty {
				map.removeValue(forKey: key)
				return (entry.parameter, entry.tokenBits, entry.kvoObservation)
			} else {
				map[key] = entry
				return nil
			}
		}
		if let cleanup = toRemove {
			cleanup.2?.invalidate()
			if let p = cleanup.0, cleanup.1 != 0, let tok = AUParameterObserverToken(bitPattern: cleanup.1) {
				p.removeParameterObserver(tok)
			}
		}
	}
}

extension AUParameter: @retroactive Signal {
	public typealias Element = AUValue
	@inlinable
	@discardableResult
	public func subscribe(_ yield: @escaping @Sendable (AUValue) -> Void) -> any CancellableToken {
		AUParameterSignalHub.shared.addSubscriber(to: self, emitInitial: true, yield: yield)
	}
}

public struct KVOSignal<Root: NSObject, Value: Sendable>: Signal, @unchecked Sendable {
	public typealias Element = Value
	@usableFromInline nonisolated(unsafe) let object: Root
	@usableFromInline nonisolated(unsafe) let keyPath: KeyPath<Root, Value>
	@usableFromInline let emitInitial: Bool

	@inlinable
	public init(object: Root, keyPath: KeyPath<Root, Value>, emitInitial: Bool = true) {
		self.object = object
		self.keyPath = keyPath
		self.emitInitial = emitInitial
	}

	@discardableResult
	public func subscribe(_ yield: @escaping @Sendable (Value) -> Void) -> any CancellableToken {
		nonisolated(unsafe) let obj = object
		nonisolated(unsafe) let kp = keyPath
		if emitInitial {
			yield(obj[keyPath: kp])
		}
		let obs = obj.observe(kp, options: [.new]) { target, change in
			if let v = change.newValue {
				yield(v)
			} else {
				yield(target[keyPath: kp])
			}
		}
		return SubscriptionToken {
			obs.invalidate()
		}
	}
}

public protocol KVOSignalObservable: NSObject {}
extension NSObject: KVOSignalObservable {}
extension KVOSignalObservable {
	@inlinable
	public func kvoSignal<Value: Sendable>(for keyPath: KeyPath<Self, Value>, emitInitial: Bool = true) -> KVOSignal<Self, Value> {
		KVOSignal(object: self, keyPath: keyPath, emitInitial: emitInitial)
	}
}
extension AUParameter {
	@inlinable
	public func description(of value: AUValue) -> String {
		withUnsafePointer(to: value, string(fromValue:))
	}
	@inlinable
	public var valueDescription: String {
		description(of: value)
	}
	@inlinable
	public var range: ClosedRange<Float> {
		minValue...maxValue
	}
}
@resultBuilder public struct AUParameterNodeBuilder {
	public static func buildBlock(_ components: AUParameterNode...) -> Array<AUParameterNode> { components }
}
extension Array where Element: AUParameterNode {
	public init(@AUParameterNodeBuilder elements: () -> Array<Element>) {
		self = elements()
	}
}
extension AUParameter {
    @inlinable
	public convenience init(identifier: String, name: String, address: AUParameterAddress, range: ClosedRange<AUValue>, unit: AudioUnitParameterUnit = .generic, unitName: String = "", flags: AudioUnitParameterOptions = .init(), valueStrings: some Collection<String> = [], dependencies: some Collection<AUParameter> = []) {
		self.init(retain: AUParameterTree.createParameter(withIdentifier: identifier,
														  name: name,
														  address: address,
														  min: range.lowerBound, max: range.upperBound,
														  unit: unit,
														  unitName: unitName.isEmpty ? .none : .some(unitName),
														  flags: flags,
														  valueStrings: valueStrings.isEmpty ? .none : .some(.init(valueStrings)),
														  dependentParameters: dependencies.isEmpty ? .none : .some(dependencies.map(\.address).map(NSNumber.init(value:)))))
	}
	@_disfavoredOverload
    @inlinable
	public convenience init<T: BinaryInteger>(identifier: String, name: String, address: AUParameterAddress, range: ClosedRange<T>, unit: AudioUnitParameterUnit = .generic, unitName: String = "", flags: AudioUnitParameterOptions = [], valueStrings: some Collection<String> = [], dependencies: some Collection<AUParameter> = []) {
		self.init(identifier: identifier,
				  name: name,
				  address: address,
				  range: AUValue(range.lowerBound)...AUValue(range.upperBound),
				  unit: unit,
				  unitName: unitName,
				  flags: flags,
				  valueStrings: valueStrings,
				  dependencies: dependencies)
	}
	@_disfavoredOverload
    @inlinable
	public convenience init<T: BinaryFloatingPoint>(identifier: String, name: String, address: AUParameterAddress, range: ClosedRange<T>, unit: AudioUnitParameterUnit = .generic, unitName: String = "", flags: AudioUnitParameterOptions = [], valueStrings: some Collection<String> = [], dependencies: some Collection<AUParameter> = []) {
		self.init(identifier: identifier,
				  name: name,
				  address: address,
				  range: AUValue(range.lowerBound)...AUValue(range.upperBound),
				  unit: unit,
				  unitName: unitName,
				  flags: flags,
				  valueStrings: valueStrings,
				  dependencies: dependencies)
	}
}
extension AUParameterGroup {
    @inlinable
	public convenience init(@AUParameterNodeBuilder template: () -> Array<AUParameterNode>) {
		self.init(retain: AUParameterTree.createGroupTemplate(template()))
	}
    @inlinable
	public convenience init(identifier: String, name: String, @AUParameterNodeBuilder children: () -> Array<AUParameterNode>) {
		self.init(retain: AUParameterTree.createGroup(withIdentifier: identifier, name: name, children: children()))
	}
}
extension AUParameterTree {
    @inlinable
	public convenience init(@AUParameterNodeBuilder children: () -> Array<AUParameterNode>) {
		self.init(retain: AUParameterTree.createTree(withChildren: children()))
	}
}
//@dynamicMemberLookup
//protocol AUParameterObservableDynamicMemberLookup {
//	subscript<T: AUParameterNode>(dynamicMember dynamicMember: String) -> AUParameterNode.Observable<T>! { get }
//}
//extension AUParameterObserverToken {
//	@usableFromInline
//	final class Signature { // to share observation token
//		@usableFromInline let root: AUParameterNode
//		@usableFromInline let originator: AUParameterObserverToken
//		@inlinable init(node: AUParameterNode, observer: @escaping AUParameterObserver) {
//			root = node
//			originator = root.token(byAddingParameterObserver: observer)
//		}
//		@inlinable deinit {
//			root.removeParameterObserver(originator)
//		}
//	}
//}
//extension AUParameterNode {
//	public final class Observable<Node: AUParameterNode>: Observation.Observable {
//		@usableFromInline let root: ObservationRegistrar
//		@usableFromInline let node: Node
//		@usableFromInline let sign: AUParameterObserverToken.Signature
//		@inlinable
//		init(root: ObservationRegistrar, node: Node, sign: AUParameterObserverToken.Signature) {
//			self.root = root
//			self.node = node
//			self.sign = sign
//		}
//	}
//}
//extension AUParameterNode.Observable where Node: AUParameter {
//	public convenience init(parameter: Node) {
//		let registrar = ObservationRegistrar()
//		self.init(root: registrar, node: parameter, sign: AUParameterObserverToken.Signature(node: parameter) { (address, value: AUValue) in
//			registrar.willSet(parameter, keyPath: \.value)
//			registrar.didSet(parameter, keyPath: \.value)
//		})
//	}
//}
//extension AUParameterNode.Observable where Node: AUParameterTree {
//	public convenience init(root tree: Node) {
//		let registrar = ObservationRegistrar()
//		self.init(root: registrar, node: tree, sign: AUParameterObserverToken.Signature(node: tree) { (address, value: AUValue) in
//			switch tree.parameter(withAddress: address) {
//			case.some(let parameter):
//				registrar.willSet(parameter, keyPath: \.value)
//				registrar.didSet(parameter, keyPath: \.value)
//			case.none:
//				break
//			}
//		})
//	}
//}
//extension AUParameterNode.Observable where Node: AUParameter {
//	public var value: AUValue {
//		get {
//			root.access(node, keyPath: \.value)
//			return node.value
//		}
//		set {
//			root.withMutation(of: node, keyPath: \.value) {
//				node.setValue(newValue, originator: sign.originator)
//			}
//		}
//	}
//	public var valueDescription: String {
//		withUnsafePointer(to: value, node.string(fromValue:))
//	}
//	public var range: ClosedRange<AUValue> {
//		node.minValue...node.maxValue
//	}
//}
//extension AUParameterNode.Observable: AUParameterObservableDynamicMemberLookup where Node: AUParameterGroup {
//	public subscript<T: AUParameterNode>(dynamicMember dynamicMember: String) -> AUParameterNode.Observable<T>! {
//		switch node[dynamicMember: dynamicMember] {
//		case.some(let node as T):
//			root.access(node, keyPath: \.self)
//			return.init(root: root, node: node, sign: sign)
//		case.some,.none:
//			assertionFailure("parameter \(node.keyPath) does not have \(dynamicMember) as a \(T.self)")
//			return.none
//		}
////		_read {
////			let node = node.value(forKey: dynamicMember)as!T
////			root.access(node, keyPath: \.self)
////			yield.init(root: root, node: node, token: .none)
////		}
////		_modify {
////			let node = node.value(forKey: dynamicMember)as!T
////			root.access(node, keyPath: \.self)
////			root.willSet(node, keyPath: \.self)
////			defer {
////				root.didSet(node, keyPath: \.self)
////			}
////			var mutating = AUParameterNode.Observable<T>(root: root, node: node, token: .none)
////			yield &mutating
////		}
//	}
//}
//public typealias AUParameterObservable = AUParameterNode.Observable<AUParameter>
//public typealias AUParameterTreeObservable = AUParameterNode.Observable<AUParameterTree>

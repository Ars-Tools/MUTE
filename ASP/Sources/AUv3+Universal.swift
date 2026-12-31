//
//  AUv3+Universal.swift
//  MUTE
//
//  Created by Kota on 7/7/R7.
//
import typealias AudioUnit.AUAudioUnit
import typealias AudioUnit.AUAudioUnitBusArray
import typealias AudioUnit.AUInternalRenderBlock
import typealias AudioUnit.AUParameter
import typealias AudioUnit.AUParameterAddress
import typealias AudioUnit.MIDIProtocolID
import let AudioUnit.kAudio_NoError
import let AudioUnit.kAudioUnitErr_NoConnection
import let AudioUnit.kAudioUnitErr_CannotDoInCurrentContext
import let AudioUnit.AUEventSampleTimeImmediate
import typealias Synchronization.Atomic
import typealias AVFoundation.AVAudioFormat
import typealias WSP.Proxy
import typealias CoreMIDI.MIDIEventList
import func CoreMIDI.MIDIEventListInit
import func CoreMIDI.MIDIEventListAdd
import Signal
import os.log
//
// (P      ) -> A : Generator
// (P, M   ) -> A : Instrument
// (P,    A) -> A : Effect / Mixer
// (P, M, A) -> A : Music Effect
// (P,     ) -> M :
// (P, M   ) -> M : MIDI Processor
// (P,    A) -> M :
// (P, M, A) -> M :
//
@dynamicMemberLookup
open class Universal: AUAudioUnit {
	var bus: (i: Array<Input.`Protocol`>, o: Array<Output.`Protocol`>) = (.init(), .init()) {
		didSet {
			_inputBusArray = .init(audioUnit: self, busType: .input, busses: bus.i)
			_outputBusArray = .init(audioUnit: self, busType: .output, busses: bus.o)
		}
	}
	struct RTParameterSlot {
		let address: AUParameterAddress
		let parameter: Unmanaged<AUParameter>
	}
	private var _inputBusArray: AUAudioUnitBusArray?
	private var _outputBusArray: AUAudioUnitBusArray?
	private var _rtParameterTable: [RTParameterSlot] = []
	var midi: Array<(i: WSP.Proxy, o: WSP.Proxy)> = .init()
	let timeSignatureRelay: Relay<SIMD2<Float64>> = .init()
	let beatRelay: Relay<SIMD2<Float64>> = .init()
	private(set) var cancellables: SubscriptionBag = .init()
}
extension Universal {
	public var timeSignature: some Signal<(Float64, Float64)> {
		timeSignatureRelay.removeDuplicates().map { unsafeBitCast($0, to: (Float64, Float64).self) }
	}
	public var beat: some Signal<(Float64, Float64)> {
		beatRelay.removeDuplicates().map { unsafeBitCast($0, to: (Float64, Float64).self) }
	}
}
extension Universal {
	public override var inputBusses: AUAudioUnitBusArray {
		if let existing = _inputBusArray { return existing }
		let created = AUAudioUnitBusArray(audioUnit: self, busType: .input, busses: bus.i)
		_inputBusArray = created
		return created
	}
	public override var outputBusses: AUAudioUnitBusArray {
		if let existing = _outputBusArray { return existing }
		let created = AUAudioUnitBusArray(audioUnit: self, busType: .output, busses: bus.o)
		_outputBusArray = created
		return created
	}
}
extension Universal {
	subscript<R>(dynamicMember dynamicMember: KeyPath<Array<Input.`Protocol`>, R>) -> R {
		_read {
			yield bus.i[keyPath: dynamicMember]
		}
	}
	subscript<R>(dynamicMember dynamicMember: WritableKeyPath<Array<Input.`Protocol`>, R>) -> R {
		_read {
			yield bus.i[keyPath: dynamicMember]
		}
		_modify {
			yield &bus.i[keyPath: dynamicMember]
		}
	}
	subscript<R>(dynamicMember dynamicMember: ReferenceWritableKeyPath<Array<Input.`Protocol`>, R>) -> R {
		_read {
			yield bus.i[keyPath: dynamicMember]
		}
		_modify {
			yield &bus.i[keyPath: dynamicMember]
		}
	}
	subscript<R>(dynamicMember dynamicMember: KeyPath<Array<Output.`Protocol`>, R>) -> R {
		_read {
			yield bus.o[keyPath: dynamicMember]
		}
	}
	subscript<R>(dynamicMember dynamicMember: WritableKeyPath<Array<Output.`Protocol`>, R>) -> R {
		_read {
			yield bus.o[keyPath: dynamicMember]
		}
		_modify {
			yield &bus.o[keyPath: dynamicMember]
		}
	}
	subscript<R>(dynamicMember dynamicMember: ReferenceWritableKeyPath<Array<Output.`Protocol`>, R>) -> R {
		_read {
			yield bus.o[keyPath: dynamicMember]
		}
		_modify {
			yield &bus.o[keyPath: dynamicMember]
		}
	}
}
extension Universal {
	public override func allocateRenderResources() throws {
		try super.allocateRenderResources()
		for i in bus.i where i.isEnabled {
			try i.allocate()
		}
		for o in bus.o where o.isEnabled {
			try o.allocate()
		}
		if let tree = parameterTree {
			_rtParameterTable = tree.allParameters
				.map { RTParameterSlot(address: $0.address, parameter: .passUnretained($0)) }
				.sorted { $0.address < $1.address }
		} else {
			_rtParameterTable = []
		}
		cancellables.cancel()
		cancellables = .init()
		for (index, cable) in midi.enumerated() {
			let midiProtocol = audioUnitMIDIProtocol
			nonisolated(unsafe) let midiOutputBlock = midiOutputEventListBlock
			let tok = cable.o.sink { timestamp, msg in
				withUnsafeTemporaryAllocation(byteCount: MemoryLayout<MIDIEventList>.size, alignment: MemoryLayout<UInt32>.alignment) {
					let length = $0.count
					let target = $0.baseAddress.unsafelyUnwrapped.assumingMemoryBound(to: MIDIEventList.self)
					let cursor = msg.withUnsafeBufferPointer {
						MIDIEventListAdd(target, length, MIDIEventListInit(target, midiProtocol), timestamp, $0.count, $0.baseAddress.unsafelyUnwrapped)
					}
					assert(Int(bitPattern: cursor) != .zero)
					switch midiOutputBlock?(AUEventSampleTimeImmediate, .init(index), target) {
					case.some(.zero):
						break
					case.some:
						break
					case.none:
						break
					}
					
				}
			}
			cancellables.insert(tok)
		}
	}
	public override func deallocateRenderResources() {
		cancellables.cancel()
		cancellables = .init()
		_rtParameterTable = []
		for o in bus.o where o.isEnabled {
			o.deallocate()
		}
		for i in bus.i where i.isEnabled {
			i.deallocate()
		}
		super.deallocateRenderResources()
	}
}
extension Universal {
	public func append(_ newElement: Input.Direct) {
		newElement.isEnabled = true
		bus.i.append(newElement)
	}
	public func append(_ newElement: Input.WithConverter) {
		newElement.isEnabled = true
		bus.i.append(newElement)
	}
	public func append(_ newElement: Output.Direct) {
		newElement.isEnabled = true
		bus.o.append(newElement)
	}
	public func append(_ newElement: Output.WithConverter) {
		newElement.isEnabled = true
		bus.o.append(newElement)
	}
}
extension Universal {
	public override var audioUnitMIDIProtocol: MIDIProtocolID { ._2_0 }
	public override var virtualMIDICableCount: Int { midi.count }
}
extension Universal {
	@inline(__always)
	private func _lookupRTParameter(address: AUParameterAddress) -> AUParameter? {
		var lo = 0
		var hi = _rtParameterTable.count
		while lo < hi {
			let mid = (lo + hi) >> 1
			let entry = _rtParameterTable[mid]
			if entry.address == address {
				return entry.parameter.takeUnretainedValue()
			} else if entry.address < address {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
		return nil
	}

	public override var internalRenderBlock: AUInternalRenderBlock {
		let lastSampleTimeBits = Atomic<UInt64>(Float64.nan.bitPattern)
		return { [unowned self] actionFlags, timestamp, frameCount, outputBusNumber, outputData, realtimeEventListHead, pullInputBlock in
			let flags = actionFlags.pointee
			let nonRenderLifecycle = flags.intersection([
				.offlineUnitRenderAction_Preflight,
				.offlineUnitRenderAction_Complete,
				.unitRenderAction_PreRender,
				.unitRenderAction_PostRenderError
			])
			if !nonRenderLifecycle.isEmpty {
				return kAudio_NoError
			}
			let allowedFlags = flags.subtracting([
				.offlineUnitRenderAction_Render,
				.unitRenderAction_OutputIsSilence,
				.unitRenderAction_DoNotCheckRenderArgs
			])
			guard allowedFlags.isEmpty else {
				return kAudioUnitErr_CannotDoInCurrentContext
			}

			let sampleTime = timestamp.pointee.mSampleTime
			let curBits = sampleTime.bitPattern
			if lastSampleTimeBits.exchange(curBits, ordering: .acquiringAndReleasing) != curBits {
				if let musicalContextBlock {
					var timeSignature = (0.0, 0)
					var beat = (0.0, 0.0)
					switch musicalContextBlock(&beat.0, &timeSignature.0, &timeSignature.1, &beat.1, nil, nil) {
					case true:
						timeSignatureRelay.send(.init(timeSignature.0, .init(timeSignature.1)))
						beatRelay.send(unsafeBitCast(beat, to: SIMD2<Float64>.self))
					case false:
						break
					}
				}
				if let event = realtimeEventListHead {
					for event in sequence(first: event, next: \.next) {
						switch event.type {
						case .midiSysEx where audioUnitMIDIProtocol == ._1_0:
							fallthrough
						case .MIDI:
							let ev = event.midiEvent
							let index = Int(ev.cable)
							if midi.indices ~= index {
								midi[index].i.send(payload: ev.payload)
							}
						case .midiSysEx where audioUnitMIDIProtocol == ._2_0:
							fallthrough
						case .midiEventList:
							let ev = event.midiEventList
							let index = Int(ev.cable)
							if midi.indices ~= index {
								midi[index].i.send(payload: ev.payload)
							}
						case .parameter, .parameterRamp:
							let addr = event.parameter.pointee.parameterAddress
							if let param = _lookupRTParameter(address: addr) {
								param.setValue(
									event.pointee.parameter.value,
									originator: .none,
									atHostTime: timestamp.pointee.mHostTime
								)
							}
						default:
							break
						}
					}
				}
				if let block = pullInputBlock {
					for i in bus.i where i.isEnabled {
						switch i.fetch(flags: actionFlags, stamp: timestamp, count: frameCount, block: block) {
						case kAudio_NoError:
							continue
						case let e:
							return e
						}
					}
				}
			}

			return if bus.o.isEmpty {
				0
			} else if bus.o.indices ~= outputBusNumber, bus.o[outputBusNumber].isEnabled {
				bus.o[outputBusNumber](at: sampleTime, to: frameCount, of: outputData)
			} else {
				kAudioUnitErr_NoConnection
			}
		}
	}
}

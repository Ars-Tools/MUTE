//
//  AUv3+Universal.swift
//  MUTE
//
//  Created by Kota on 7/7/R7.
//
import typealias AudioUnit.AUAudioUnit
import typealias AudioUnit.AUAudioUnitBusArray
import typealias AudioUnit.AUInternalRenderBlock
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
	private var _inputBusArray: AUAudioUnitBusArray?
	private var _outputBusArray: AUAudioUnitBusArray?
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
	public override var internalRenderBlock: AUInternalRenderBlock {
        let ts = Atomic<UInt64>(.min)
		return { [unowned self] in
			switch $0.pointee {
			case let flags where flags.isEmpty:
                if case(true, .init($1.pointee.mSampleTime)) = ts.compareExchange(expected: .init($1.pointee.mSampleTime),
                                                                                  desired: .init($1.pointee.mSampleTime) + .init($2),
                                                                                  ordering: .acquiringAndReleasing) {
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
					if let event = $5 {
						for event in sequence(first: event, next: \.next) {
							switch event.type {
							case.midiSysEx where audioUnitMIDIProtocol == ._1_0:
								fallthrough
							case.MIDI:
								let event = event.midiEvent
								let index = Int(event.cable)
								if midi.indices ~= index {
									midi[index].i.send(payload: event.payload)
								}
							case.midiSysEx where audioUnitMIDIProtocol == ._2_0:
								fallthrough
							case.midiEventList:
								let event = event.midiEventList
								let index = Int(event.cable)
								if midi.indices ~= index {
									midi[index].i.send(payload: event.payload)
								}
							case.parameter,.parameterRamp:
								if let parameterTree, let parameter = parameterTree.parameter(withAddress: event.parameter.pointee.parameterAddress) {
									parameter.setValue(event.pointee.parameter.value,
													   originator: .none,
													   atHostTime: $1.pointee.mHostTime)
								}
							default:
								os_log(.info, "%@ has not been handled", String(reflecting: event.type), String(describing: event.pointee))
							}
						}
					}
					if let block = $6 {
						for i in bus.i where i.isEnabled {
							switch i.fetch(flags: $0, stamp: $1, count: $2, block: block) {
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
				} else if bus.o.indices ~= $3, bus.o[$3].isEnabled {
					bus.o[$3](at: $1.pointee.mSampleTime, to: $2, of: $4)
				} else {
					kAudioUnitErr_NoConnection
				}
			case let flags where !flags.intersection([
				.offlineUnitRenderAction_Preflight,
				.offlineUnitRenderAction_Render,
				.offlineUnitRenderAction_Complete,
				.unitRenderAction_OutputIsSilence,
				.unitRenderAction_PreRender,
				.unitRenderAction_PostRenderError,
				.unitRenderAction_DoNotCheckRenderArgs
			]).isEmpty:
				return kAudio_NoError
			default:
				return kAudioUnitErr_CannotDoInCurrentContext
			}
		}
	}
}

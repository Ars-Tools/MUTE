//
//  StandaloneAudioHost.swift
//  MUTE.ASP — Reusable Standalone Instrument/AudioUnit Host (AVAudioEngine + MUTE.WSP CoreMIDI Session)
//

@preconcurrency import AVFoundation
@preconcurrency import AudioToolbox
import Foundation
import Observation
import Signal
import WSP

/// Reusable `@MainActor` standalone host mounting any in-process `AUAudioUnit` into `AVAudioEngine`
/// and wiring `MUTE.WSP.MIDISession` (hardware auto-connect + Max/MSP virtual MIDI In/Out) with
/// zero `@MainActor` real-time callback traps.
@Observable
@MainActor
public final class StandaloneAudioHost<Unit: AUAudioUnit> {
	public let midiConfiguration: MIDISessionConfiguration
	public let maxSupportedChannels: Int
	public let preferredSampleRate: Double

	public private(set) var audioUnit: Unit?
	public private(set) var avAudioUnit: AVAudioUnit?
	public private(set) var midiSession: MIDISession?

	public private(set) var isAudioRunning: Bool = false
	public private(set) var activeSampleRate: Double = 48_000.0
	public private(set) var activeChannelCount: Int = 2
	public private(set) var audioStatusText: String = "Standalone Ready"
	public private(set) var midiStatusText: String = "QWERTY"

	@ObservationIgnored private let audioEngine = AVAudioEngine()
	@ObservationIgnored private nonisolated(unsafe) var configObserver: NSObjectProtocol?
	@ObservationIgnored private nonisolated(unsafe) var midiStatusToken: (any CancellableToken)?

	public init(
		midiConfiguration: MIDISessionConfiguration,
		maxSupportedChannels: Int = 16,
		preferredSampleRate: Double = 48_000.0
	) {
		self.midiConfiguration = midiConfiguration
		self.maxSupportedChannels = max(1, maxSupportedChannels)
		self.preferredSampleRate = preferredSampleRate
	}

	deinit {
		if let obs = configObserver {
			NotificationCenter.default.removeObserver(obs)
		}
		midiStatusToken?.cancel()
	}

	/// Instantiates the AudioUnit, attaches it to `AVAudioEngine`, starts audio I/O, and starts `MIDISession`.
	public func start(
		instantiate: () async throws -> (AVAudioUnit, Unit),
		makeChannelVoiceSink: (Unit) -> ChannelVoiceSink?,
		makeEventListSink: ((Unit) -> EventListSink?)? = nil,
		onUnitAttached: ((Unit) -> Void)? = nil
	) async {
		do {
			#if os(iOS) || os(tvOS)
			let session = AVAudioSession.sharedInstance()
			try session.setCategory(.playback, mode: .default, options: [.mixWithOthers])
			try session.setPreferredSampleRate(preferredSampleRate)
			try session.setPreferredIOBufferDuration(0.0053)
			try session.setActive(true)
			#endif

			let (avUnit, typedUnit) = try await instantiate()
			self.avAudioUnit = avUnit
			self.audioUnit = typedUnit

			audioEngine.attach(avUnit)
			let hwOutFormat = audioEngine.outputNode.outputFormat(forBus: 0)
			let hwRate = audioEngine.outputNode.inputFormat(forBus: 0).sampleRate
			let targetRate = hwRate > 8_000 ? hwRate : preferredSampleRate
			let hostChannels = max(1, min(maxSupportedChannels, Int(hwOutFormat.channelCount)))
			let busFormat = AVAudioFormat(
				standardFormatWithSampleRate: targetRate,
				channels: AVAudioChannelCount(max(2, hostChannels))
			) ?? AVAudioFormat(standardFormatWithSampleRate: targetRate, channels: 2)
			audioEngine.connect(avUnit, to: audioEngine.mainMixerNode, format: busFormat)

			audioEngine.prepare()
			try audioEngine.start()

			let ch = Int(typedUnit.outputBusses[0].format.channelCount)
			self.isAudioRunning = true
			self.activeSampleRate = targetRate
			self.activeChannelCount = ch
			self.audioStatusText = String(format: "%.1f kHz · %dch AUv3", targetRate / 1000.0, ch)
			onUnitAttached?(typedUnit)

			let voiceSink = makeChannelVoiceSink(typedUnit)
			let listSink = makeEventListSink?(typedUnit)
			midiStatusToken?.cancel()
			if let session = try? MIDISession(
				configuration: midiConfiguration,
				onChannelVoice: voiceSink,
				onEventList: listSink
			) {
				self.midiSession = session
				self.midiStatusText = session.status.value.summaryText
				self.midiStatusToken = session.status.subscribe { [weak self] st in
					Task { @MainActor [weak self] in
						self?.midiStatusText = st.summaryText
					}
				}
			} else {
				self.midiSession = nil
				self.midiStatusText = "QWERTY"
			}

			observeAudioConfigurationChanges()
		} catch {
			self.isAudioRunning = false
			self.audioStatusText = "Audio Offline (\(error.localizedDescription))"
		}
	}

	public func stop() {
		if audioEngine.isRunning {
			audioEngine.stop()
		}
		isAudioRunning = false
	}

	private func observeAudioConfigurationChanges() {
		if let obs = configObserver {
			NotificationCenter.default.removeObserver(obs)
		}
		configObserver = NotificationCenter.default.addObserver(
			forName: .AVAudioEngineConfigurationChange,
			object: audioEngine,
			queue: .main
		) { [weak self] _ in
			Task { @MainActor [weak self] in
				guard let self else { return }
				do {
					if !self.audioEngine.isRunning {
						self.audioEngine.prepare()
						try self.audioEngine.start()
						self.isAudioRunning = true
					}
				} catch {
					self.isAudioRunning = false
				}
			}
		}
	}
}

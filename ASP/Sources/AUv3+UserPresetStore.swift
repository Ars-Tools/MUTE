//
//  AUv3+UserPresetStore.swift
//  MUTE.ASP — Generic Thread-Safe AUAudioUnit User Preset Store (`number < 0`) with App Group Migration
//

import Darwin
import Foundation
import Signal

/// Protocol conformed to by any instrument or effect preset stored in `AUUserPresetStore`.
public protocol AUIdentifiablePreset: Codable, Equatable, Sendable {
	var id: String { get set }
	var name: String { get set }
	func isValidForRecall() -> Bool
}

extension AUIdentifiablePreset {
	public func isValidForRecall() -> Bool { true }
}

/// Persisted user preset envelope pairing a negative `AUAudioUnitPreset.number` (`< 0`) with `Preset`.
public struct AUStoredUserPreset<Preset: AUIdentifiablePreset>: Codable, Equatable, Identifiable, Sendable {
	public var id: String { preset.id }
	public var number: Int
	public var updatedAt: TimeInterval
	public var preset: Preset

	public init(number: Int, updatedAt: TimeInterval = Date().timeIntervalSince1970, preset: Preset) {
		let normalized = Self.normalizedUserNumber(number)
		self.number = normalized
		self.updatedAt = updatedAt
		var copy = preset
		copy.id = Self.presetID(forNumber: normalized)
		self.preset = copy
	}

	public static func normalizedUserNumber(_ raw: Int) -> Int {
		if raw < 0 { return raw }
		if raw > 0 { return -raw }
		return -1
	}

	public static func presetID(forNumber number: Int) -> String {
		"user.\(abs(normalizedUserNumber(number)))"
	}

	public static func userNumber(forPresetID id: String) -> Int? {
		guard id.hasPrefix("user."),
		      let mag = Int(id.dropFirst(5)),
		      mag > 0 else {
			return nil
		}
		return -mag
	}
}

/// Generic thread-safe user preset store backing `AUAudioUnit.supportsUserPresets` across standalone & AUv3 targets.
public final class AUUserPresetStore<Preset: AUIdentifiablePreset>: @unchecked Sendable {
	public let directoryURL: URL
	public let didChangeNotification: Notification.Name
	public let changes = Relay<Void>()
	private let lock = NSLock()

	public init(
		directoryURL: URL? = nil,
		legacyDirectoryURL: URL? = nil,
		relativeSubpath: String,
		appGroupInfoPlistKey: String? = nil,
		didChangeNotification: Notification.Name = Notification.Name("ars.mute.userPresetStoreDidChange"),
		testFolderPrefix: String = "MUTEUserPresets",
		bundle: Bundle = .main
	) {
		self.didChangeNotification = didChangeNotification
		let fm = FileManager.default
		if let explicit = directoryURL {
			self.directoryURL = explicit
			if let legacy = legacyDirectoryURL {
				Self.migrateDirectoryIfNeeded(from: legacy, to: explicit, fileManager: fm)
			}
		} else {
			self.directoryURL = Self.resolveDefaultDirectory(
				relativeSubpath: relativeSubpath,
				appGroupInfoPlistKey: appGroupInfoPlistKey,
				testFolderPrefix: testFolderPrefix,
				bundle: bundle,
				fileManager: fm
			)
		}
	}

	public static func resolveDefaultDirectory(
		relativeSubpath: String,
		appGroupInfoPlistKey: String? = nil,
		testFolderPrefix: String = "MUTEUserPresets",
		bundle: Bundle = .main,
		fileManager: FileManager = .default
	) -> URL {
		if Bundle.allBundles.contains(where: { $0.bundleURL.pathExtension == "xctest" }) {
			return fileManager.temporaryDirectory
				.appendingPathComponent("\(testFolderPrefix)-\(ProcessInfo.processInfo.processIdentifier)", isDirectory: true)
		}

		let appSupportRoot = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
			?? fileManager.temporaryDirectory
		let appSupportDir = appSupportRoot.appendingPathComponent(relativeSubpath, isDirectory: true)

		if let key = appGroupInfoPlistKey,
		   let rawGroup = bundle.object(forInfoDictionaryKey: key) as? String {
			let groupID = rawGroup.trimmingCharacters(in: .whitespacesAndNewlines)
			if !groupID.isEmpty, !groupID.contains("$("),
			   let groupRoot = fileManager.containerURL(forSecurityApplicationGroupIdentifier: groupID) {
				let sharedDir = groupRoot
					.appendingPathComponent("Library/Application Support", isDirectory: true)
					.appendingPathComponent(relativeSubpath, isDirectory: true)
				migrateDirectoryIfNeeded(from: appSupportDir, to: sharedDir, fileManager: fileManager)
				return sharedDir
			}
		}

		return appSupportDir
	}

	public static func migrateDirectoryIfNeeded(
		from legacyDirectoryURL: URL,
		to targetDirectoryURL: URL,
		fileManager: FileManager = .default
	) {
		guard legacyDirectoryURL.standardizedFileURL != targetDirectoryURL.standardizedFileURL else { return }
		var isDir: ObjCBool = false
		guard fileManager.fileExists(atPath: legacyDirectoryURL.path, isDirectory: &isDir), isDir.boolValue else {
			return
		}
		guard let items = try? fileManager.contentsOfDirectory(
			at: legacyDirectoryURL,
			includingPropertiesForKeys: nil,
			options: [.skipsHiddenFiles]
		) else {
			return
		}
		let candidates = items.filter {
			$0.lastPathComponent.hasPrefix("preset_") && $0.pathExtension == "json"
		}
		guard !candidates.isEmpty else { return }
		try? fileManager.createDirectory(at: targetDirectoryURL, withIntermediateDirectories: true)
		for src in candidates {
			let dst = targetDirectoryURL.appendingPathComponent(src.lastPathComponent, isDirectory: false)
			if !fileManager.fileExists(atPath: dst.path) {
				try? fileManager.copyItem(at: src, to: dst)
			}
		}
	}

	private func fileURL(forNumber number: Int) -> URL {
		let mag = abs(AUStoredUserPreset<Preset>.normalizedUserNumber(number))
		return directoryURL.appendingPathComponent("preset_\(mag).json", isDirectory: false)
	}

	private func loadAllUnlocked() -> [AUStoredUserPreset<Preset>] {
		let fm = FileManager.default
		guard let urls = try? fm.contentsOfDirectory(
			at: directoryURL,
			includingPropertiesForKeys: nil,
			options: [.skipsHiddenFiles]
		) else {
			return []
		}
		let decoder = JSONDecoder()
		var entries: [AUStoredUserPreset<Preset>] = []
		for url in urls where url.lastPathComponent.hasPrefix("preset_") && url.pathExtension == "json" {
			guard let data = try? Data(contentsOf: url),
			      let decoded = try? decoder.decode(AUStoredUserPreset<Preset>.self, from: data),
			      decoded.preset.isValidForRecall() else {
				continue
			}
			entries.append(AUStoredUserPreset(
				number: decoded.number,
				updatedAt: decoded.updatedAt,
				preset: decoded.preset
			))
		}
		entries.sort { abs($0.number) < abs($1.number) }
		return entries
	}

	public func loadAll() -> [AUStoredUserPreset<Preset>] {
		lock.lock()
		defer { lock.unlock() }
		return loadAllUnlocked()
	}

	public func entry(forNumber number: Int) -> AUStoredUserPreset<Preset>? {
		guard number != 0 else { return nil }
		let normalized = AUStoredUserPreset<Preset>.normalizedUserNumber(number)
		lock.lock()
		defer { lock.unlock() }
		let url = fileURL(forNumber: normalized)
		guard let data = try? Data(contentsOf: url),
		      let decoded = try? JSONDecoder().decode(AUStoredUserPreset<Preset>.self, from: data),
		      decoded.preset.isValidForRecall() else {
			return nil
		}
		return AUStoredUserPreset(number: normalized, updatedAt: decoded.updatedAt, preset: decoded.preset)
	}

	public func nextAvailableNumber() -> Int {
		lock.lock()
		defer { lock.unlock() }
		let maxMag = loadAllUnlocked().map { abs($0.number) }.max() ?? 0
		return -(maxMag + 1)
	}

	@discardableResult
	public func save(preset: Preset, number requestedNumber: Int? = nil) throws -> AUStoredUserPreset<Preset> {
		let saved: AUStoredUserPreset<Preset> = try {
			lock.lock()
			defer { lock.unlock() }

			let fm = FileManager.default
			try fm.createDirectory(at: directoryURL, withIntermediateDirectories: true)

			let targetNumber: Int
			if let req = requestedNumber {
				targetNumber = AUStoredUserPreset<Preset>.normalizedUserNumber(req)
			} else {
				let maxMag = loadAllUnlocked().map { abs($0.number) }.max() ?? 0
				targetNumber = -(maxMag + 1)
			}

			let entry = AUStoredUserPreset(
				number: targetNumber,
				updatedAt: Date().timeIntervalSince1970,
				preset: preset
			)
			let encoder = JSONEncoder()
			encoder.outputFormatting = [.sortedKeys]
			let data = try encoder.encode(entry)
			try data.write(to: fileURL(forNumber: targetNumber), options: .atomic)
			return entry
		}()

		changes.send(())
		NotificationCenter.default.post(name: didChangeNotification, object: self)
		return saved
	}

	public func delete(number: Int) throws {
		guard number < 0 else {
			throw NSError(domain: NSPOSIXErrorDomain, code: Int(ENOENT))
		}
		try {
			lock.lock()
			defer { lock.unlock() }
			let fm = FileManager.default
			let url = fileURL(forNumber: number)
			guard fm.fileExists(atPath: url.path) else {
				throw NSError(domain: NSPOSIXErrorDomain, code: Int(ENOENT))
			}
			try fm.removeItem(at: url)
		}()

		changes.send(())
		NotificationCenter.default.post(name: didChangeNotification, object: self)
	}
}

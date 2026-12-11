//
//  Tap.swift
//  MUTE
//
//  Created by Kota on 9/20/26.
//
import CoreAudio
@usableFromInline
final class Tap: RawRepresentable, AudioObjectProtocol, Sendable {
    @usableFromInline
    let rawValue: AudioObjectID
    @inlinable
    init(rawValue objectID: AudioObjectID) {
        rawValue = objectID
    }
    @inlinable
    deinit {
        switch AudioHardwareDestroyProcessTap(rawValue) {
        case noErr:
            break
        case let status:
            Error.log(status: status)
        }
    }
}
extension Tap {
    @inlinable
    convenience init(description: CATapDescription) throws (Error) {
        var handle = kAudioObjectUnknown as AudioObjectID
        switch AudioHardwareCreateProcessTap(description, &handle) {
        case noErr where handle != kAudioObjectUnknown:
            self.init(rawValue: handle)
        case let status:
            throw.init(status: status)
        }
    }
    @inlinable
    var hardware: AudioHardwareTap {
        .init(id: rawValue)
    }
    @inlinable
    var format: AudioStreamBasicDescription {
        get throws {
            try hardware.format
        }
    }
}

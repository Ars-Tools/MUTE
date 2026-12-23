//
//  Error+.swift
//  MUTE.WSP
//

import typealias CoreMIDI.OSStatus

public enum MIDIError: Swift.Error, Sendable, Equatable {
	case noEndpoint
	case native(OSStatus)
}

@usableFromInline
typealias Error = MIDIError

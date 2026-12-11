//
//  Extension+DispatchQueue.swift
//  MUTE
//
//  Created by Kota on 6/10/26.
//
import typealias Dispatch.DispatchQueue
extension DispatchQueue {
    @inlinable@inline(__always)@_transparent
    static func parallel(for count: Int, body: (Int) -> Void) {
        withoutActuallyEscaping(body) {
            concurrentPerform(iterations: count, execute: $0)
        }
    }
}

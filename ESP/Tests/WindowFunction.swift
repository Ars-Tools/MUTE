//
//  WindowFunction.swift
//  MUTE
//
//  Created by Kota on 9/17/26.
//
import Testing
@testable import ESP
@Suite
struct WindowFunction {
    @Test
    func chebyshev() {
        let window = ESP.WindowFunction.Chebyshev(α: 2.5).generate(count: 256)
        #expect(window.count == 256)
        #expect(abs((window.max() ?? 0.0) - 1.0) < 1e-12)
        for i in 0..<128 {
            #expect(abs(window[i] - window[255 - i]) < 1e-14)
            #expect(window[i] > 0.0)
        }
    }
}

//
//  Controller.swift
//  MUTE
//
//  Created by Kota on 9/14/26.
//
import Testing
@testable import ISP
import ESP
import KSP
import typealias CoreMedia.CMTime
import func CoreMedia.CMTimeCompare
import typealias Numerics.Complex128

@Suite
struct SISOControllerTestCases {
    struct AnalysisTimeout: Error {}

    /// Wait for the controller's serial analysis queue before overwriting the
    /// two-frame ring in the next simulated I/O callback.
    func wait(for index: Int,
              estimator: CTF.SISO.RLS<ESP.DFT.DFS>) async throws {
        for _ in 0..<1_000 {
            if estimator.snapshot.τ == index {
                return
            }
            try await Task.sleep(for: .milliseconds(1))
        }
        throw AnalysisTimeout()
    }
}

//@Suite
//struct CTFControllerTestCases {
//    final class Capture: Estimators.`Protocol`, @unchecked Sendable {
//        struct Record {
//            let time: CMTime
//            let frequency: Array<Float64>
//            let x0: Float64
//            let y0: Float64
//        }
//        var records: Array<Record> = []
//        var snapshot: CTF.Snapshot = .init()
//
//        func update(_ frame: borrowing CTF.Frame) {
//            records.append(.init(time: frame.time,
//                                 frequency: frame.frequency,
//                                 x0: frame.X[0].real,
//                                 y0: frame.Y[0].real))
//        }
//    }
//
//    final class Ones: Exciters.`Protocol`, @unchecked Sendable {
//        func generate(at time: CMTime,
//                      count: Int,
//                      output: UnsafeMutablePointer<Float64>,
//                      outputLeadingDimension: Int,
//                      snapshot: borrowing CTF.Snapshot) {
//            output.initialize(repeating: 1, count: count)
//        }
//    }
//
//    @Test
//    func emitsEveryCrossedHopWithAlignedXY() {
//        let estimator = Capture()
//        let controller = CTF.Controller(
//            sampleRate: 8,
//            maximumCallbackFrameCount: 3,
//            hopCount: 2,
//            window: Array(repeating: 1, count: 4),
//            dft: ESP.DFT.DFS(count: 4),
//            estimator: estimator,
//            exciter: Ones()
//        )
//        let y0: Array<Float64> = [1, 2, 3]
//        let y1: Array<Float64> = [4, 5, 6]
//        var x0 = Array<Float64>(repeating: .nan, count: 3)
//        var x1 = Array<Float64>(repeating: .nan, count: 3)
//
//        y0.withUnsafeBufferPointer { y in
//            x0.withUnsafeMutableBufferPointer { x in
//                controller(at: .init(value: 0, timescale: 8),
//                           count: 3,
//                           input: y.baseAddress.unsafelyUnwrapped,
//                           inputLeadingDimension: y.count,
//                           output: x.baseAddress.unsafelyUnwrapped,
//                           outputLeadingDimension: x.count)
//            }
//        }
//        y1.withUnsafeBufferPointer { y in
//            x1.withUnsafeMutableBufferPointer { x in
//                controller(at: .init(value: 3, timescale: 8),
//                           count: 3,
//                           input: y.baseAddress.unsafelyUnwrapped,
//                           inputLeadingDimension: y.count,
//                           output: x.baseAddress.unsafelyUnwrapped,
//                           outputLeadingDimension: x.count)
//            }
//        }
//
//        #expect(x0 == [1, 1, 2])
//        #expect(x1 == [2, 2, 2])
//        #expect(estimator.records.count == 2)
//        let expectedFrequency: Array<Float64> = (0..<4).map {
//            2 * Float64.pi * 8 * Float64($0) / 4
//        }
//        #expect(estimator.records[0].frequency == expectedFrequency)
//        #expect(estimator.records[0].x0 == 6)
//        #expect(estimator.records[0].y0 == 10)
//        #expect(estimator.records[1].x0 == 8)
//        #expect(estimator.records[1].y0 == 18)
//        #expect(CMTimeCompare(estimator.records[0].time,
//                             .init(value: 0, timescale: 8)) == 0)
//        #expect(CMTimeCompare(estimator.records[1].time,
//                             .init(value: 2, timescale: 8)) == 0)
//    }
//
//    @Test
//    func resetsAnalysisAcrossTimestampDiscontinuity() {
//        let estimator = Capture()
//        let controller = CTF.Controller(
//            sampleRate: 8,
//            maximumCallbackFrameCount: 3,
//            hopCount: 2,
//            window: Array(repeating: 1, count: 4),
//            dft: ESP.DFT.DFS(count: 4),
//            estimator: estimator,
//            exciter: Ones()
//        )
//        let y = Array<Float64>(repeating: 1, count: 3)
//        var x = Array<Float64>(repeating: 0, count: 3)
//
//        for time in [CMTime(value: 0, timescale: 8),
//                     CMTime(value: 10, timescale: 8)] {
//            y.withUnsafeBufferPointer { y in
//                x.withUnsafeMutableBufferPointer { x in
//                    controller(at: time,
//                               count: 3,
//                               input: y.baseAddress.unsafelyUnwrapped,
//                               inputLeadingDimension: y.count,
//                               output: x.baseAddress.unsafelyUnwrapped,
//                               outputLeadingDimension: x.count)
//                }
//            }
//        }
//
//        #expect(estimator.records.isEmpty)
//    }
//}

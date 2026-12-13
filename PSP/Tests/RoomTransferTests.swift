import Foundation
import Testing
import PSP

@Suite struct RoomTransferTests {
    private func impulse(_ emitters: [AcousticEmitter], direct: RoomTransfer.DirectPath,
                         room: RoomDesign = .init(), origin: SIMD3<Double> = .zero) throws -> [Double] {
        let count = emitters.count
        let processor = try #require(RoomTransfer(sampleRate: 48000, emitterCount: count))
        let mic = AcousticEmitter(position: origin + SIMD3(1,0,1))
        try #require(processor.prepare(room: room, floorCenter: origin, emitters: emitters,
                                      microphones: [mic], direct: direct, soundSpeed: 320, airDensity: 1.2))
        var input = [Double](repeating: 0, count: 4096 * count)
        input[count-1] = 1
        var output = [Double](repeating: 0, count: 4100)
        input.withUnsafeBufferPointer { source in
            output.withUnsafeMutableBufferPointer { target in
                processor.render(acceleration: source, pressure: target, frames: 4096, channels: 1, stride: 4100)
            }
        }
        return output
    }

    @Test func timeOfFlightAndExternalDirect() throws {
        let s = AcousticEmitter(position: SIMD3(0,0,1))
        let dry = try impulse([s], direct: .freeField)
        #expect(abs(dry[150] - 1.2 / (4 * Double.pi) * pow(10, -0.006/20)) < 1e-8)
        let external = try impulse([s], direct: .external(advanceSeconds: 0))
        #expect(external.allSatisfy { $0 == 0 })
        var hall = RoomDesign.presets[4].design
        hall.air = RoomDesign().air
        let reflected = try impulse([s], direct: .external(advanceSeconds: 0), room: hall)
        #expect(reflected.prefix(300).allSatisfy { $0 == 0 })
        #expect(reflected.contains { abs($0) > 1e-6 })
        let combined = try impulse([s], direct: .freeField, room: hall)
        #expect(zip(combined, reflected).enumerated().allSatisfy { abs($0.element.0 - $0.element.1 - dry[$0.offset]) < 1e-8 })
    }

    @Test func arbitraryEmittersAndOrientation() throws {
        let origin = SIMD3<Double>(5, -4, 1)
        let source = AcousticEmitter(position: origin + SIMD3(0,0,1))
        let output = try impulse(Array(repeating: source, count: 13), direct: .freeField, origin: origin)
        #expect(output[150] > 0.09)
        let back = AcousticEmitter(position: SIMD3(0,0,1), direction: SIMD3(-1,0,0), cardioid: 1)
        let silent = try impulse([back], direct: .freeField)
        #expect(silent.allSatisfy { $0 == 0 })
    }
}

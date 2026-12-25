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

    @Test func fractionalImageDelayStaysFlatToQuarterRate() throws {
        // 150.5-sample free-field path (320 m/s): cubic Lagrange keeps fs/4 within 1.1 dB of DC,
        // where linear interpolation would lose 3.01 dB.
        let s = AcousticEmitter(position: SIMD3(1 - 150.5 * 320 / 48_000, 0, 1))
        let h = try impulse([s], direct: .freeField)
        func magnitude(_ omega: Double) -> Double {
            var re = 0.0, im = 0.0
            for n in 140..<162 { re += h[n] * cos(omega * Double(n)); im -= h[n] * sin(omega * Double(n)) }
            return (re * re + im * im).squareRoot()
        }
        let dB = 20 * log10(magnitude(.pi / 2) / magnitude(0))
        #expect(dB > -1.1 && dB < 0.05)
        #expect(abs(h[150] - h[151]) < 1e-9 * abs(h[150]))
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

    @Test func cathedralDipoleTailPreservesPitchStability() throws {
        let rate = 48_000.0
        let emitters = (0..<8).map { z in
            let theta = Double(z) * (2.0 * .pi / 8.0)
            return AcousticEmitter(position: SIMD3(0.45 * cos(theta), 0.45 * sin(theta), 0.95))
        }
        let processor = try #require(RoomTransfer(sampleRate: rate, emitterCount: 8))
        let mic = AcousticEmitter(position: SIMD3(1.45, 0.35, 1.20))
        let cathedral = RoomDesign.presets[5].design
        try #require(processor.prepare(room: cathedral, floorCenter: .zero, emitters: emitters,
                                       microphones: [mic], direct: .freeField))

        // Excite zero-sum dipole soundboard radiation decaying at tau = 0.35 s at f0 = 130.81 Hz (C3)
        let frames = 48_000
        let f0 = 130.8128
        var accel = [Double](repeating: 0, count: frames * 8)
        for n in 0..<frames {
            let t = Double(n) / rate
            let env = exp(-t / 0.35)
            let s = sin(2.0 * .pi * f0 * t) * env
            for z in 0..<8 {
                accel[n * 8 + z] = (z % 2 == 0 ? 1.0 : -1.0) * s
            }
        }
        var pressure = [Double](repeating: 0, count: frames)
        accel.withUnsafeBufferPointer { src in
            pressure.withUnsafeMutableBufferPointer { dst in
                processor.render(acceleration: src, pressure: dst, frames: frames, channels: 1, stride: frames)
            }
        }

        // Measure peak frequency in late window (0.55..0.90 s): must remain locked within 2.5 cents of f0
        let i0 = Int(0.55 * rate), i1 = Int(0.90 * rate)
        let winN = i1 - i0
        var bestF = f0, bestP = -1.0
        var f = f0 * exp2(-40.0 / 1200.0)
        let fEnd = f0 * exp2(+40.0 / 1200.0)
        let stepHz = (fEnd - f) / 160.0
        while f <= fEnd {
            let om = 2.0 * .pi * f / rate
            var re = 0.0, im = 0.0
            for k in 0..<winN {
                let w = 0.5 * (1.0 - cos(2.0 * .pi * Double(k) / Double(winN - 1)))
                let x = pressure[i0 + k] * w
                re += x * cos(om * Double(k))
                im -= x * sin(om * Double(k))
            }
            let p = re * re + im * im
            if p > bestP { bestP = p; bestF = f }
            f += stepHz
        }
        let driftCents = abs(1200.0 * log2(bestF / f0))
        #expect(driftCents < 2.5, "Cathedral FDN pulled dipole C3 pitch by \(driftCents) cents")
    }

    @Test func hingedLidOccludesClosedReflectionsAndProjectsOpenReflectionsIntoRoom() throws {
        let emitter = AcousticEmitter(position: SIMD3(0.65, 0.85, 0.80))
        let audienceMic = AcousticEmitter(position: SIMD3(2.10, 0.85, 1.18))
        let spineMic = AcousticEmitter(position: SIMD3(-0.60, 0.85, 1.18))
        let hall = RoomDesign.presets[3].design // Recital Hall (13 x 20 x 8 m)
        let origin = SIMD3<Double>(0.75, 0.90, 0.0)

        func renderHall(angleDegrees: Double, mic: AcousticEmitter) throws -> [Double] {
            let processor = try #require(RoomTransfer(sampleRate: 48_000, emitterCount: 1))
            let lid = RoomScreen(
                hingeAxis: .spineY,
                widthX: 1.50,
                lengthY: 2.00,
                hingeX: 0.0,
                hingeZ: 0.98,
                originY: -0.02,
                openAngleDegrees: angleDegrees,
                reflectivity: 0.90,
                caseRimDepth: 0.18
            )
            try #require(processor.prepare(
                room: hall,
                floorCenter: origin,
                emitters: [emitter],
                microphones: [mic],
                screen: lid,
                direct: .external(advanceSeconds: 0.0),
                soundSpeed: 343.0,
                airDensity: 1.204
            ))
            var input = [Double](repeating: 0, count: 8192)
            input[0] = 1.0
            var output = [Double](repeating: 0, count: 8192)
            input.withUnsafeBufferPointer { src in
                output.withUnsafeMutableBufferPointer { dst in
                    processor.render(acceleration: src, pressure: dst, frames: 8192, channels: 1, stride: 8192)
                }
            }
            return output
        }

        let closed = try renderHall(angleDegrees: 0.0, mic: audienceMic)
        let openAudience = try renderHall(angleDegrees: 42.0, mic: audienceMic)
        let openSpine = try renderHall(angleDegrees: 42.0, mic: spineMic)

        // Nearest boundary is the floor (z = 0): no direct or lid-direct leak before it (~340 samples).
        #expect(closed.prefix(240).allSatisfy { $0 == 0.0 })
        #expect(openAudience.prefix(240).allSatisfy { $0 == 0.0 })

        // Beyond the immediate stage-floor bounce (sample >= 450), opening the lid to 42 deg un-occludes
        // ceiling/wall paths, adds specular lid-to-wall reflections, and projects toward +X over -X.
        let hallClosed = closed.dropFirst(450).reduce(0.0) { $0 + $1 * $1 }
        let hallOpenAudience = openAudience.dropFirst(450).reduce(0.0) { $0 + $1 * $1 }
        let hallOpenSpine = openSpine.dropFirst(450).reduce(0.0) { $0 + $1 * $1 }

        #expect(hallClosed > 0.0)
        #expect(hallOpenAudience > 4.0 * hallClosed)
        #expect(hallOpenAudience > 1.35 * hallOpenSpine)
    }
}

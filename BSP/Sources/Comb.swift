//
//  Comb.swift
//  MUTE
//
//  Created by Kota on 10/15/25.
//
import Signal
import typealias CoreMedia.CMTime
import typealias Synchronization.Atomic
import DSP
import KSP
import protocol DSP.Stream
@usableFromInline
enum Echo {
    @usableFromInline
    struct Kr<Control: Signal<(Duration, Float64)>> {
        @usableFromInline let source: Stream
        @usableFromInline let period: Duration
        @usableFromInline let object: Control
    }
}
extension Echo.Kr: Stream {
    @inlinable
    var count: Int {
        source.count
    }
    @inlinable
    func callAsFunction(interval: CMTime, capacity: Int, instance: inout Instance) throws -> @Sendable (CMTime, Int, UnsafeMutablePointer<Float64>, Int) -> Void {
        let kernel = try source(interval: interval, capacity: capacity, instance: &instance)
        let buffer = Buffer(stream: count, period: capacity + period.samples(for: interval))
        let offset = Atomic<Int>(0)
        let weight = Atomic<Float64>(0)
        let cancel = object.sink {
            offset.store($0.samples(for: interval), ordering: .releasing)
            weight.store($1, ordering: .releasing)
        }
        instance.store(cancel, interval: interval, capacity: capacity)
        return {
            kernel($0, $1, $2, $3)
            let cursor = $0.samples(for: interval)
            var (weight, offset) = (
                weight.load(ordering: .acquiring),
                offset.load(ordering: .acquiring)
            )
            for stream in 0..<buffer.stream {
                periodic_lookup_with_update($2.advanced(by: stream * $3),
                                            $2.advanced(by: stream * $3),
                                            buffer.start.advanced(by: stream * buffer.period),
                                            &weight, 0,
                                            cursor,
                                            offset,
                                            buffer.period,
                                            $1)
            }
        }
    }
}
public func filter(_ source: Stream, cmb object: (lag: some Signal<Duration>, gain: some Signal<Float64>), period: Duration) -> some Stream {
    Echo.Kr(source: source, period: period, object: object.0.combineLatest(object.1))
}
public func filter(_ source: Stream, apf object: (lag: some Signal<Duration>, gain: some Signal<Float64>), period: Duration) -> some Stream {
    switch buffer(source) {
    case let cached:
        fma(filter(cached, cmb: object, period: period), object.1.map { fma($0, $0, -1) }, cached)
    }
}
public func filter(_ source: Stream, cmb object: (lag: Duration, gain: Float64)) -> some Stream {
    filter(source, cmb: (JustSignal(object.0), JustSignal(object.1)), period: object.0)
}
public func filter(_ source: Stream, apf object: (lag: Duration, gain: Float64)) -> some Stream {
    filter(source, apf: (JustSignal(object.0), JustSignal(object.1)), period: object.0)
}

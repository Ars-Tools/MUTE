//
//  Filter+ZPK.swift
//  MUTE
//
//  Created by Kota on 10/7/26.
//
import protocol Accelerate.AccelerateBuffer
import Signal
import typealias Numerics.Complex128
import protocol DSP.Stream
import typealias DSP.Instance
import typealias DSP.Filter
import typealias CLK.CMTime
import func DSP.filter
extension Filter {
    @usableFromInline
    enum ZPK {
        @usableFromInline
        struct Rn<Signal: SignalProtocol<Model.ZPK>> {
            @usableFromInline let signal: Signal
            @usableFromInline let count: Int
        }
    }
}
extension Filter.ZPK.Rn: DSP.Filter.BiquadSeries {
    @usableFromInline
    typealias BiquadSeriesCollection = Array<(b: SIMD3<Float64>, a: SIMD3<Float64>)>
    @usableFromInline
    typealias BiquadSeriesCoefficients = MapSignal<Signal, (Range<Int>, BiquadSeriesCollection)>
    @usableFromInline
    typealias Scalar = Float64
    @usableFromInline
    typealias B = Array<Float64>
    @usableFromInline
    typealias A = Array<Float64>
    @inlinable
    func coefficients(for Tₛ: CMTime) -> MapSignal<Signal, (Range<Int>, BiquadSeriesCollection)> {
        signal.map {
            let cascade = Model.Cascade(zpk: $0)
            return (0..<cascade.count, cascade.map { (b: $0.b, a: $0.a) })
        }
    }
}
public func filter(_ source: Stream, zpk: some Signal<Model.ZPK>, count: Int) -> some Stream {
    filter(source, sos: Filter.ZPK.Rn.init(signal: zpk, count: count))
}

//
//  Adaptive+GSO.swift
//  MUTE
//
//  Created by Kota on 8/16/R7.
//
import typealias CoreMedia.CMTime
import protocol DSP.Stream
import typealias DSP.Instance
import func KSP.gso_create
import func KSP.gso_destroy
import func KSP.gso_lambda
import func KSP.gso_residual
import typealias Auxiliary.Autorelease
import Signal
@usableFromInline
enum GSO {
    @usableFromInline
	struct Residual<Signal: SignalProtocol<Float64>> {
        @usableFromInline let source: Stream
        @usableFromInline let signal: Signal
	}
}
extension GSO.Residual: Stream {
    @inlinable
	var count: Int {
		source.count
	}
    @inlinable
	func callAsFunction(interval: CMTime, capacity: Int, instance: inout Instance) throws -> @Sendable (CMTime, Int, UnsafeMutablePointer<Float64>, Int) -> Void {
		let kernel = try source(interval: interval, capacity: capacity, instance: &instance)
		let object = Autorelease.Object(object: gso_create(source.count)) {
			gso_destroy($0)
		}
		let cancel = signal.sink {
			gso_lambda(object.reference, $0)
		}
		return { [cancel] in
			kernel($0, $1, $2, $3)
			gso_residual(object.reference,
						 $2, $3,
						 $2, $3,
						 $1)
		}
	}
}
public func orthogonalize(_ source: Stream, λ signal: some Signal<Float64>) -> some Stream {
	GSO.Residual(source: source, signal: signal)
}
public func orthogonalize(_ source: Stream, λ: Float64) -> some Stream {
	orthogonalize(source, λ: JustSignal(λ))
}

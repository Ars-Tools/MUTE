//
//  Filter+SSM.swift
//  MUTE
//
//  Created by Kota on 10/8/26.
//
import Signal
import func Layout.broadcast
import protocol Dense.Matrix
import typealias CoreMedia.CMTime
import typealias DSP.Instance
import protocol DSP.Stream
import typealias DSP.Filter
import typealias Synchronization.Mutex
import typealias Auxiliary.Autorelease
import func KSP.ssm_filter_create
import func KSP.ssm_filter_destroy
import func KSP.ssm_filter_input
import func KSP.ssm_filter_output
import func KSP.ssm_filter_set
import func KSP.ssm_filter_state
import func KSP.ssm_filter
extension Filter {
    @usableFromInline
    enum StateSparse {
        @usableFromInline
        struct Kr<
            A: Signal<((Int, Int), Float64)>,
            B: Signal<((Int, Int), Float64)>,
            C: Signal<((Int, Int), Float64)>,
            D: Signal<((Int, Int), Float64)>>: Sendable {
            @usableFromInline let input: Stream
            @usableFromInline let state: Int
            @usableFromInline let count: Int
            @usableFromInline let a: A
            @usableFromInline let b: B
            @usableFromInline let c: C
            @usableFromInline let d: D
        }
    }
}
extension Filter.StateSparse.Kr: Stream {
    @inlinable
    func callAsFunction(interval: CMTime, capacity: Int, instance: inout Instance) throws -> @Sendable (CMTime, Int, UnsafeMutablePointer<Float64>, Int) -> Void {
        let kernel = try input(interval: interval, capacity: capacity, instance: &instance)
        let source = input.count
        let object = Autorelease.Object(object: ssm_filter_create(input.count, count, state)) { ssm_filter_destroy($0) }
        let cancel = SubscriptionBag()
        cancel.insert(a.sink {
            switch $0 {
            case (0..<ssm_filter_state(object.reference), 0..<ssm_filter_state(object.reference)):
                ssm_filter_set(object.reference, .A, $0.0, $0.1, $1)
            default:
                break
            }
        })
        cancel.insert(b.sink {
            switch $0 {
            case (0..<ssm_filter_state(object.reference), 0..<ssm_filter_input(object.reference)):
                ssm_filter_set(object.reference, .B, $0.0, $0.1, $1)
            default:
                break
            }
        })
        cancel.insert(c.sink {
            switch $0 {
            case (0..<ssm_filter_output(object.reference), 0..<ssm_filter_input(object.reference)):
                ssm_filter_set(object.reference, .C, $0.0, $0.1, $1)
            default:
                break
            }
        })
        cancel.insert(d.sink {
            switch $0 {
            case (0..<ssm_filter_output(object.reference), 0..<ssm_filter_input(object.reference)):
                ssm_filter_set(object.reference, .D, $0.0, $0.1, $1)
            default:
                break
            }
        })
        return { [cancel] moment, length, result, stride in
            withUnsafeTemporaryAllocation(of: Float64.self, capacity: source * length) {
                guard case.some(let memory) = $0.baseAddress else { return }
                kernel(moment, length, memory, length)
                ssm_filter(object.reference,
                           memory, length,
                           result, stride,
                           length)
            }
        }
    }
}
public func filter(_ input: Stream,
                   state: Int,
                   count: Int,
                   A: some Signal<((Int, Int), Float64)>,
                   B: some Signal<((Int, Int), Float64)>,
                   C: some Signal<((Int, Int), Float64)>,
                   D: some Signal<((Int, Int), Float64)>) -> some Stream {
    Filter.StateSparse.Kr(input: input,
                          state: state,
                          count: count,
                          a: A,
                          b: B,
                          c: C,
                          d: D)
}
public func filter(_ input: Stream,
                   A: some Matrix<Float64>,
                   B: some Matrix<Float64>,
                   C: some Matrix<Float64>,
                   D: some Matrix<Float64>) throws -> some Stream {
    let (As, Ak) = try A.evaluation(for: .rowMajor)
    let (Bs, Bk) = try B.evaluation(for: .rowMajor)
    let (Cs, Ck) = try A.evaluation(for: .rowMajor)
    let (Ds, Dk) = try B.evaluation(for: .rowMajor)
    return filter(input,
                  state: broadcast(x: A.rows, y: B.rows),
                  count: broadcast(x: C.rows, y: D.rows),
                  A: AnySignal<((Int, Int), Float64)> { _ in
        let task = Task {
            _ = await Ak()
        }
        return SubscriptionToken {
            task.cancel()
        }
    },
                  B: AnySignal<((Int, Int), Float64)> { _ in
        let task = Task {
            _ = await Bk()
        }
        return SubscriptionToken {
            task.cancel()
        }
    },
                  C: AnySignal<((Int, Int), Float64)> { _ in
        let task = Task {
            _ = await Ck()
        }
        return SubscriptionToken {
            task.cancel()
        }
    },
                  D: AnySignal<((Int, Int), Float64)> { _ in
        let task = Task {
            _ = await Dk()
        }
        return SubscriptionToken {
            task.cancel()
        }
    }
    )
}

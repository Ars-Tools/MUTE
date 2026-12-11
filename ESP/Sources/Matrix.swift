//
//  Matrix.swift
//  MUTE
//
//  Created by Kota on 5/12/26.
//
import Signal
import Dense
import func Layout.product

public protocol MatrixStream<Scalar>: Signal where Element == (SIMD2<Int>, Scalar) {
    associatedtype Scalar: BitwiseCopyable & Sendable
}

public struct MatBufSignal<Scalar: MutableScalar<Scalar> & BitwiseCopyable & Sendable>: MatrixStream {
    public typealias Element = (SIMD2<Int>, Scalar)
    @usableFromInline let matrix: MatBuf<Scalar>

    @inlinable
    public init(_ matrix: MatBuf<Scalar>) {
        self.matrix = matrix
    }

    @discardableResult
    public func subscribe(_ yield: @escaping @Sendable ((SIMD2<Int>, Scalar)) -> Void) -> any CancellableToken {
        for (row, col) in product(0..<matrix.rows, 0..<matrix.cols) {
            yield((SIMD2<Int>(row * matrix.ldr, col * matrix.ldc), matrix[row, col]))
        }
        return EmptySubscriptionToken.shared
    }
}

extension Buffer.Matrix {
    @inlinable
    public func matrixSignal<Scalar>() -> MatBufSignal<Scalar>
    where Storage == Array<Scalar>, Scalar: MutableScalar<Scalar> & BitwiseCopyable & Sendable {
        MatBufSignal(self)
    }
}

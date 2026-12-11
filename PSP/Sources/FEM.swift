//
//  FEM.swift
//  MUTE
//
//  Created by Kota on 6/29/26.
//
import Accelerate
import Numerics
import Dense
import BLAS
public enum FEM {}
extension FEM {
    @usableFromInline
    struct Structure {
        @usableFromInline
        enum Attribute: Sendable {
            case real(SparseAttributes_t)
            case complex(SparseAttributesComplex_t)
        }
        @usableFromInline let colStart: Array<Int>
        @usableFromInline let rowIndex: Array<Int32>
        @usableFromInline let attribute: Attribute
    }
}
extension FEM.Structure {
    @inlinable
    var ranges: some Sequence<Range<Array.Index>> {
        zip(colStart.dropLast(), colStart.dropFirst()).lazy.map(Range.init(uncheckedBounds:))
    }
}
extension FEM {
    @inlinable
    func eigs(structure: SparseMatrixStructure,
              K: Array<Float64>,
              M: Array<Float64>,
              test σ: Float64,
              tolerance: Float64 = 1.0e-10,
              maxIterations: Int = 64) -> (value: Float64, vector: Array<Float64>, residual: Float64, iterations: Int, inertia: (positive: Int32, zero: Int32, negative: Int32)) {
        precondition(structure.rowCount == structure.columnCount)
        let count = Int(structure.columnCount)
        let nonzeros = structure.columnStarts[count]
        precondition(K.count == nonzeros)
        precondition(M.count == nonzeros)

        let symbolic = SparseFactor(SparseFactorizationLDLTTPP, structure)
        defer {
            SparseCleanup(symbolic)
        }
        let S = Array<Float64>.init(unsafeUninitializedCapacity: nonzeros) {
            $1 = $0.count
            vDSP.multiply(σ, M, result: &$0[0..<$1])
            vDSP.subtract(K, $0, result: &$0[0..<$1])
        }
        let factor = SparseFactor(symbolic, .init(structure: structure, data: S), .init())
        defer {
            SparseCleanup(factor)
        }
        let (np, nz, nn) = withUnsafeTemporaryAllocation(of: (Int32, Int32, Int32).self, capacity: 1) {
            SparseGetInertia(factor,
                             $0.baseAddress.flatMap { $0.pointer(to: \.0) }.unsafelyUnwrapped,
                             $0.baseAddress.flatMap { $0.pointer(to: \.1) }.unsafelyUnwrapped,
                             $0.baseAddress.flatMap { $0.pointer(to: \.2) }.unsafelyUnwrapped)
            return $0.baseAddress.unsafelyUnwrapped.pointee
        }

        func multiply(_ values: Array<Float64>, _ x: Array<Float64>) -> Array<Float64> {
            Array<Float64>(unsafeUninitializedCapacity: count) {
                SparseMultiply(SparseMatrix_Double(structure: structure, data: values),
                               DenseVector_Double(count: count, data: x),
                               DenseVector_Double(count: $0.count, data: $0.baseAddress.unsafelyUnwrapped))
                $1 = $0.count
            }
        }
        func solve(_ b: Array<Float64>) -> Array<Float64> {
            Array<Float64>(unsafeUninitializedCapacity: count) {
                SparseSolve(factor,
                            DenseVector_Double(count: count, data: b),
                            DenseVector_Double(count: $0.count, data: $0.baseAddress.unsafelyUnwrapped))
                $1 = $0.count
            }
        }
        func norm(_ x: Array<Float64>) -> Float64 {
            sqrt(dot(count, x, 1, x, 1))
        }
        func normalizedM(_ x: Array<Float64>) -> (x: Array<Float64>, Mx: Array<Float64>) {
            let Mx = multiply(M, x)
            let scale = rsqrt(dot(count, x, 1, Mx, 1))
            return (vDSP.multiply(scale, x), vDSP.multiply(scale, Mx))
        }
        func residual(Kx: Array<Float64>, λ: Float64, Mx: Array<Float64>) -> Float64 {
            let λMx = vDSP.multiply(λ, Mx)
            let r = vDSP.subtract(Kx, λMx)
            return norm(r) / max(norm(Kx) + abs(λ) * norm(Mx), .leastNonzeroMagnitude)
        }

        var q = repeatElement(-1.0 ... 1.0, count: count).map(Float64.random(in:))
        var Mq: Array<Float64>
        (q, Mq) = normalizedM(q)

        var λ = σ
        var error = Float64.infinity
        var iteration = 0
        for current in 1...maxIterations {
            iteration = current
            (q, Mq) = normalizedM(solve(Mq))

            let Kq = multiply(K, q)
            λ = dot(count, q, 1, Kq, 1) / dot(count, q, 1, Mq, 1)
            error = residual(Kx: Kq, λ: λ, Mx: Mq)
            if error <= tolerance {
                break
            }
        }
        return (λ, q, error, iteration, (np, nz, nn))
    }
}

//
//  BEM+CMigration.swift
//  MUTE
//
//  Created by Kota on 6/23/26.
//
import ESP
import func simd.fma
import func simd.dot
import func simd.j0
import func simd.j1
import func simd.length
import func simd.normalize
import func simd.y0
import func simd.y1
import typealias Dispatch.DispatchQueue
import typealias Numerics.Complex128
import BLAS

typealias BEM2Sampler = (Int,
                         UnsafePointer<Float64>,
                         UnsafeMutablePointer<Geometry2D.Vector>,
                         UnsafeMutablePointer<Geometry2D.Vector>) -> Void

@inlinable
func bem2Kernel0(wavenumber k: Float64, receiver: Geometry2D.Vector, source: Geometry2D.Vector) -> Complex128 {
    let difference = receiver - source
    let z = k * length(difference)
    return .init(real: -y0(z), imag: j0(z)) / 4
}

@inlinable
func bem2Kernel1(wavenumber k: Float64, receiver: Geometry2D.Vector, source: Geometry2D.Vector, normal: Geometry2D.Vector) -> Complex128 {
    let difference = receiver - source
    let radius = length(difference)
    let z = k * radius
    return .init(real: -y1(z), imag: j1(z)) / 4 * k * dot(difference, normal) / radius
}

@inline(__always)
func bem2WithSamples<Result>(sampling: Int,
                             points: UnsafePointer<Float64>,
                             evaluator: BEM2Sampler,
                             _ body: (UnsafeBufferPointer<Geometry2D.Vector>, UnsafeBufferPointer<Geometry2D.Vector>) -> Result) -> Result {
    withUnsafeTemporaryAllocation(of: Geometry2D.Vector.self, capacity: sampling) { positions in
        withUnsafeTemporaryAllocation(of: Geometry2D.Vector.self, capacity: sampling) { gradients in
            let positionBase = positions.baseAddress.unsafelyUnwrapped
            let gradientBase = gradients.baseAddress.unsafelyUnwrapped
            evaluator(sampling, points, positionBase, gradientBase)
            return body(.init(start: positionBase, count: sampling),
                        .init(start: gradientBase, count: sampling))
        }
    }
}

@inline(__always)
func bem2Length(quadrature: Array<SIMD2<Float64>>,
                gradients: UnsafeBufferPointer<Geometry2D.Vector>,
                sampling: Int) -> Float64 {
    var result = 0.0
    for sampleIndex in 0..<sampling {
        result += quadrature[sampleIndex].y * length(gradients[sampleIndex])
    }
    return result
}

@inline(__always)
func bem2Layer2(wavenumber: Float64,
                receiver: Geometry2D.Vector,
                quadrature: Array<SIMD2<Float64>>,
                positions: UnsafeBufferPointer<Geometry2D.Vector>,
                gradients: UnsafeBufferPointer<Geometry2D.Vector>,
                sampling: Int) -> Complex128 {
    var result = Complex128.zero
    for sampleIndex in 0..<sampling {
        let sourcePosition = positions[sampleIndex]
        let sourceGradient = gradients[sampleIndex]
        let sourceJacobian = length(sourceGradient)
        let sourceNormal = normalize(.init(sourceGradient.y, -sourceGradient.x))
        result = fma(quadrature[sampleIndex].y * sourceJacobian,
                     bem2Kernel1(wavenumber: wavenumber,
                                 receiver: receiver,
                                 source: sourcePosition,
                                 normal: sourceNormal),
                     result)
    }
    return result
}

@inline(__always)
func bem2Layer2(wavenumber: Float64,
                receiver: Geometry2D.Vector,
                quadrature: Array<SIMD2<Float64>>,
                points: UnsafePointer<Float64>,
                evaluator: BEM2Sampler,
                sampling: Int) -> Complex128 {
    bem2WithSamples(sampling: sampling, points: points, evaluator: evaluator) { positions, gradients in
        bem2Layer2(wavenumber: wavenumber,
                   receiver: receiver,
                   quadrature: quadrature,
                   positions: positions,
                   gradients: gradients,
                   sampling: sampling)
    }
}

public func bem2(_ wavenumber: Float64,
                 receivers: Array<Geometry2D.Vector>,
                 sources: Array<Geometry2D.Vector>,
                 sampling: Int,
                 sampler: Array<any Geometry2D.Edge>) throws -> Array<Complex128> {
    precondition(sampling > 0)
    guard !receivers.isEmpty, !sources.isEmpty else {
        return []
    }
    precondition(!sampler.isEmpty)
    
    let nr = receivers.count
    let ns = sources.count
    let elements = sampler.count
    let quadrature = GaussLegendre(order: sampling).map { SIMD2<Float64>(fma(0.5, $0.x, 0.5), 0.5 * $0.y) }
    let quadraturePoints = quadrature.map(\.x)
    let evaluators: Array<BEM2Sampler> = sampler.map { edge in
        { count, τ, positions, gradients in
            fatalError()
        }
    }
    let lengths = quadraturePoints.withUnsafeBufferPointer { points in
        let points = points.baseAddress.unsafelyUnwrapped
        return Array<Float64>(unsafeUninitializedCapacity: elements) { buffer, initialized in
            DispatchQueue.parallel(for: elements) { element in
                buffer[element] = bem2WithSamples(sampling: sampling,
                                                  points: points,
                                                  evaluator: evaluators[element]) { _, gradients in
                    bem2Length(quadrature: quadrature,
                               gradients: gradients,
                               sampling: sampling)
                }
            }
            initialized = buffer.count
        }
    }
    let solver = try quadraturePoints.withUnsafeBufferPointer { points in
        let points = points.baseAddress.unsafelyUnwrapped
        return try Solver.LU(count: elements) { matrix, leading in
            DispatchQueue.parallel(for: elements) { row in
                let rowLength = lengths[row]
                bem2WithSamples(sampling: sampling,
                                points: points,
                                evaluator: evaluators[row]) { rowPositions, rowGradients in
                    for column in 0..<elements {
                        guard row != column else {
                            matrix[row + column * leading] = -0.5
                            continue
                        }
                        let value = bem2WithSamples(sampling: sampling,
                                                    points: points,
                                                    evaluator: evaluators[column]) { columnPositions, columnGradients in
                            var value = Complex128.zero
                            for sampleIndex in 0..<sampling {
                                let samplePosition = rowPositions[sampleIndex]
                                let sampleJacobian = length(rowGradients[sampleIndex])
                                value = fma(quadrature[sampleIndex].y * sampleJacobian,
                                            bem2Layer2(wavenumber: wavenumber,
                                                       receiver: samplePosition,
                                                       quadrature: quadrature,
                                                       positions: columnPositions,
                                                       gradients: columnGradients,
                                                       sampling: sampling),
                                            value)
                            }
                            return value
                        }
                        matrix[row + column * leading] = value / rowLength
                    }
                }
            }
        }
    }
    
    let ldB = elements
    let ldC = nr
    var result = Array<Complex128>(repeating: .zero, count: nr * ns)
    var workspace = Array<Complex128>(repeating: .zero, count: ns * ldB + elements * ldC)
    try result.withUnsafeMutableBufferPointer { output in
        try workspace.withUnsafeMutableBufferPointer { memory in
            let F = output.baseAddress.unsafelyUnwrapped
            let B = memory.baseAddress.unsafelyUnwrapped
            let C = B.advanced(by: ns * ldB)
            
            quadraturePoints.withUnsafeBufferPointer { points in
                let points = points.baseAddress.unsafelyUnwrapped
                DispatchQueue.parallel(for: elements) { element in
                    let rowLength = lengths[element]
                    bem2WithSamples(sampling: sampling,
                                    points: points,
                                    evaluator: evaluators[element]) { positions, gradients in
                        for sourceIndex in 0..<ns {
                            let source = sources[sourceIndex]
                            var value = Complex128.zero
                            for sampleIndex in 0..<sampling {
                                let samplePosition = positions[sampleIndex]
                                let sampleJacobian = length(gradients[sampleIndex])
                                value = fma(quadrature[sampleIndex].y * sampleJacobian,
                                            bem2Kernel0(wavenumber: wavenumber,
                                                        receiver: samplePosition,
                                                        source: source),
                                            value)
                            }
                            B[element + sourceIndex * ldB] = value / rowLength
                        }
                        for receiverIndex in 0..<nr {
                            C[receiverIndex + element * ldC] = bem2Layer2(wavenumber: wavenumber,
                                                                          receiver: receivers[receiverIndex],
                                                                          quadrature: quadrature,
                                                                          positions: positions,
                                                                          gradients: gradients,
                                                                          sampling: sampling)
                        }
                    }
                }
            }
            
            DispatchQueue.parallel(for: nr * ns) {
                let receiverIndex = $0 % nr
                let sourceIndex = $0 / nr
                F[receiverIndex + sourceIndex * nr] = bem2Kernel0(wavenumber: wavenumber,
                                                                  receiver: receivers[receiverIndex],
                                                                  source: sources[sourceIndex])
            }
            try solver.solve(nrhs: ns,
                             B: B, ld: .some(ldB),
                             X: B, ld: .some(ldB))
            gemm(nr, ns, elements,
                 Complex128.RawValue(.init(r: -1, i: 0)),
                 .init(.init(C)), ldC, .N,
                 .init(.init(B)), ldB, .N,
                 Complex128.RawValue(.init(r:  1, i: 0)),
                 .init(.init(F)), nr)
        }
    }
    return result
}

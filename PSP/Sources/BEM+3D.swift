//
//  BEM+3D.swift
//  MUTE
//
//  Created by Kota on 7/23/26.
//
import ESP
import func simd.cos
import func simd.dot
import func simd.length
import func simd.length_squared
import func simd.sin
import typealias Dispatch.DispatchQueue
import typealias BLAS.op_t
import Numerics

extension BEM {
    public struct Solver3D<Elements: RandomAccessCollection<any Geometry3D.Face>, Solver: PSP.Solver.`Protocol`> where Elements.Index: Strideable, Elements.Index.Stride == Int {
        @usableFromInline let quadrature: Integrators.GaussLegendre
        @usableFromInline let number: Float64
        @usableFromInline let elements: Elements
        @usableFromInline let solver: Solver
    }
}

extension BEM {
    @inlinable
    public static func Evaluate(number: Float64,
                                quadrature order: Int = 3,
                                receivers: Array<SIMD3<Float32>>,
                                sources: Array<SIMD3<Float32>>,
                                boundaries: Array<any Geometry3D.Face>) throws -> Array<Complex128> {
        try Solver3D(number: number, quadrature: order, boundaries: boundaries).evaluate(receivers: receivers, with: sources)
    }
}

extension BEM.Solver3D {
    @inlinable@inline(__always)@_transparent
    static func Kernel₀(k: Float64, x: SIMD3<Float64>, y: SIMD3<Float64>) -> Complex128 {
        let Δ = x - y
        let r = length(Δ)
        let z = k * r
        return .init(real: cos(z), imag: sin(z)) / (4 * .pi * r)
    }

    @inlinable@inline(__always)@_transparent
    static func Kernel₁(k: Float64, x: SIMD3<Float64>, y: SIMD3<Float64>, n: SIMD3<Float64>) -> Complex128 {
        let Δ = x - y
        let r² = length_squared(Δ)
        guard r² > .leastNonzeroMagnitude else { return .zero }
        let r = r².squareRoot()
        let z = k * r
        let wave = Complex128(real: cos(z), imag: sin(z))
        return wave * .init(real: 1, imag: -z) * dot(Δ, n) / (4 * .pi * r² * r)
    }
}

extension BEM.Solver3D {
    @inlinable
    static func integrate(over face: any Geometry3D.Face,
                          quadrature q: Integrators.GaussLegendre,
                          body: (Geometry3D.Sample) -> Complex128) -> Complex128 {
        q.integrate(over: 0...1) { ξ in
            let span = 1 - ξ
            return q.integrate(over: 0...1) { η in
                let sample = face.sample(at: .init(ξ, span * η))
                return body(sample) * sample.jacobian * span
            }
        }
    }

    @inlinable@inline(__always)@_transparent
    static func Layer₂(number: Float64,
                       target: any Geometry3D.Face, quadrature qₜ: Integrators.GaussLegendre,
                       tolerance: Float64 = .ulpOfOne) -> Complex128 {
        integrate(over: target, quadrature: qₜ) { sampleₜ in
            integrate(over: target, quadrature: qₜ) { sampleₛ in
                length_squared(sampleₜ.position - sampleₛ.position) <= tolerance ? .zero :
                Self.Kernel₁(k: number, x: sampleₜ.position, y: sampleₛ.position, n: sampleₛ.normal)
            }
        } / target.area
    }

    @inlinable@inline(__always)@_transparent
    static func Layer₂(number: Float64,
                       target: any Geometry3D.Face, quadrature qₜ: Integrators.GaussLegendre,
                       source: any Geometry3D.Face, quadrature qₛ: Integrators.GaussLegendre) -> Complex128 {
        integrate(over: target, quadrature: qₜ) { sampleₜ in
            integrate(over: source, quadrature: qₛ) { sampleₛ in
                Self.Kernel₁(k: number, x: sampleₜ.position, y: sampleₛ.position, n: sampleₛ.normal)
            }
        } / target.area
    }
}

extension BEM.Solver3D where Solver == PSP.Solver.LU {
    @inlinable
    init(number wavelength: Float64, quadrature order: Int = 4, boundaries: Elements) throws {
        quadrature = .init(count: order)
        number = wavelength
        elements = boundaries
        solver = try Solver(count: elements.count) { [number, quadrature, elements] matrix, leading in
            DispatchQueue.parallel(for: elements.count * elements.count) {
                let row = $0 / elements.count
                let col = $0 % elements.count
                let target = elements[elements.startIndex.advanced(by: row)]
                let source = elements[elements.startIndex.advanced(by: col)]
                matrix[col * leading + row] = row == col ?
                Self.Layer₂(number: number,
                            target: target, quadrature: quadrature,
                            tolerance: .ulpOfOne) + 0.5:
                Self.Layer₂(number: number,
                            target: target, quadrature: quadrature,
                            source: source, quadrature: quadrature)
            }
        }
    }
}

extension BEM.Solver3D {
    @inlinable
    public func evaluate(receivers: Array<SIMD3<Float32>>,
                         with sources: Array<SIMD3<Float32>>, ld: Optional<Int> = .none) throws -> Array<Complex128> {
        let boundaries = try solver.solve(nrhs: sources.count) { result, ld in
            DispatchQueue.parallel(for: sources.count * elements.count) {
                let row = $0 / sources.count
                let col = $0 % sources.count
                let target = elements[elements.startIndex.advanced(by: row)]
                let source = sources[sources.startIndex.advanced(by: col)]
                result[col * ld + row] = Self.integrate(over: target, quadrature: quadrature) { sampleₜ in
                    Self.Kernel₀(k: number, x: sampleₜ.position, y: .init(source))
                } / target.area
            }
        }
        return .init(unsafeUninitializedCapacity: sources.count * (ld ?? receivers.count)) { result, finish in
            DispatchQueue.parallel(for: sources.count * receivers.count) {
                let row = $0 / sources.count
                let col = $0 % sources.count
                let target = receivers[receivers.startIndex.advanced(by: row)]
                let source = sources[sources.startIndex.advanced(by: col)]
                result[col * (ld ?? receivers.count) + row] = Self.Kernel₀(k: number, x: .init(target), y: .init(source))
            }

            withUnsafeTemporaryAllocation(of: Complex128.self, capacity: elements.count * receivers.count) { weight in
                DispatchQueue.parallel(for: elements.count * receivers.count) {
                    let row = $0 / elements.count
                    let col = $0 % elements.count
                    let target = receivers[receivers.startIndex.advanced(by: row)]
                    let source = elements[elements.startIndex.advanced(by: col)]
                    weight[col * receivers.count + row] = Self.integrate(over: source, quadrature: quadrature) { sampleₛ in
                        Self.Kernel₁(k: number, x: .init(target), y: sampleₛ.position, n: sampleₛ.normal)
                    }
                }
                mm(m: receivers.count, n: sources.count, k: elements.count,
                   α: -1,
                   A: weight.baseAddress.unsafelyUnwrapped, ld: receivers.count, op: .N,
                   B: boundaries, ld: elements.count, op: .N,
                   β: 1,
                   C: result.baseAddress.unsafelyUnwrapped, ld: ld ?? receivers.count)
            }
            finish = result.count
        }
    }
}

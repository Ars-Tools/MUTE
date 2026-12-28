//
//  BEM+2D.swift
//  MUTE
//
//  Created by Kota on 6/8/26.
//
import Integrate
import func simd.length
import func simd.length_squared
import func simd.dot
import func simd.mix
import func simd.fma
import func simd.normalize
import func simd.j0
import func simd.j1
import func simd.y0
import func simd.y1
import func simd.log
import func simd.exp
import typealias Dispatch.DispatchQueue
import typealias BLAS.op_t
import Numerics

extension BEM {
    public struct Solver2D<Elements: RandomAccessCollection<any Geometry2D.Edge>, Solver: PSP.Solver.`Protocol`> where Elements.Index: Strideable, Elements.Index.Stride == Int {
        @usableFromInline let quadrature: GaussLegendre
        @usableFromInline let number: Float64
        @usableFromInline let elements: Elements
        @usableFromInline let solver: Solver
    }
}

extension BEM {
    @inlinable
    public static func Evaluate(number: Float64,
                                quadrature order: Int = 3,
                                receivers: Array<SIMD2<Float32>>,
                                sources: Array<SIMD2<Float32>>,
                                boundaries: Array<any Geometry2D.Edge>) throws -> Array<Complex128> {
        try Solver2D(number: number, quadrature: order, boundaries: boundaries).evaluate(receivers: receivers, with: sources)
    }
}

extension BEM.Solver2D {
    @inlinable@inline(__always)@_transparent
    static func Kernel₀(k: Float64, x: SIMD2<Float64>, y: SIMD2<Float64>) -> Complex128 {
        let Δ = x - y
        let z = k * length(Δ)
        return .init(real: -y0(z), imag: j0(z)) / 4
    }

    @inlinable@inline(__always)@_transparent
    static func Kernel₁(k: Float64, x: SIMD2<Float64>, y: SIMD2<Float64>, n: SIMD2<Float64>) -> Complex128 {
        let Δ = x - y
        let z = k * length(Δ)
        let cosθ = dot(normalize(Δ), n)
        return .init(real: -y1(z), imag: j1(z)) / 4 * k * cosθ
    }
}

extension BEM.Solver2D {
    @inlinable@inline(__always)@_transparent
    static func Layer₂(number: Float64,
                       target: any Geometry2D.Edge, quadrature qₜ: GaussLegendre,
                       tolerance: Float64 = .ulpOfOne) -> Complex128 {
        let num: Complex128 = qₜ.integrate(over: 0...1) { τₜ in
            let sampleₜ = target.sample(at: τₜ)
            return qₜ.integrate(over: 0...1) { τₛ -> Complex128 in
                if (τₜ - τₛ).magnitude < tolerance {
                    return Complex128(floatLiteral: sampleₜ.curvature / 4 / .pi)
                        * sampleₜ.jacobian * sampleₜ.jacobian
                } else {
                    let sampleₛ = target.sample(at: τₛ)
                    return Self.Kernel₁(k: number, x: sampleₜ.position, y: sampleₛ.position, n: sampleₛ.normal)
                        * sampleₜ.jacobian * sampleₛ.jacobian
                }
            }
        }
        let den: Float64 = qₜ.integrate(over: 0...1) { τ in
            target.sample(at: τ).jacobian
        }
        return num / den
    }

    @inlinable@inline(__always)@_transparent
    static func Layer₂(number: Float64,
                       target: any Geometry2D.Edge, quadrature qₜ: GaussLegendre,
                       source: any Geometry2D.Edge, quadrature qₛ: GaussLegendre) -> Complex128 {
        let num: Complex128 = qₜ.integrate(over: 0...1) { τₜ in
            let sampleₜ = target.sample(at: τₜ)
            return qₛ.integrate(over: 0...1) { τₛ -> Complex128 in
                let sampleₛ = source.sample(at: τₛ)
                return Self.Kernel₁(k: number, x: sampleₜ.position, y: sampleₛ.position, n: sampleₛ.normal)
                    * sampleₜ.jacobian * sampleₛ.jacobian
            }
        }
        let den: Float64 = qₜ.integrate(over: 0...1) { τ in
            target.sample(at: τ).jacobian
        }
        return num / den
    }
}

extension BEM.Solver2D where Solver == PSP.Solver.LU {
    @inlinable
    init(number wavelength: Float64, quadrature order: Int = 4, boundaries: Elements) throws {
        quadrature = .init(order: order)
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
                            tolerance: .ulpOfOne) + 0.5 :
                Self.Layer₂(number: number,
                            target: target, quadrature: quadrature,
                            source: source, quadrature: quadrature)
            }
        }
    }
}

extension BEM.Solver2D {
    @inlinable
    public func evaluate(receivers: Array<SIMD2<Float32>>,
                         with sources: Array<SIMD2<Float32>>, ld: Optional<Int> = .none) throws -> Array<Complex128> {
        let boundaries = try solver.solve(nrhs: sources.count) { result, ld in
            DispatchQueue.parallel(for: sources.count * elements.count) {
                let row = $0 / sources.count
                let col = $0 % sources.count
                let target = elements[elements.startIndex.advanced(by: row)]
                let source = SIMD2<Float64>(sources[sources.startIndex.advanced(by: col)])
                let num: Complex128 = quadrature.integrate(over: 0...1) { τ in
                    let sampleₜ = target.sample(at: τ)
                    return Self.Kernel₀(k: number, x: sampleₜ.position, y: source) * sampleₜ.jacobian
                }
                let den: Float64 = quadrature.integrate(over: 0...1) { τ in
                    target.sample(at: τ).jacobian
                }
                result[col * ld + row] = num / den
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
                    let target = SIMD2<Float64>(receivers[receivers.startIndex.advanced(by: row)])
                    let source = elements[elements.startIndex.advanced(by: col)]
                    weight[col * receivers.count + row] = quadrature.integrate(over: 0...1) { τ -> Complex128 in
                        let sampleₛ = source.sample(at: τ)
                        return Self.Kernel₁(k: number, x: target, y: sampleₛ.position, n: sampleₛ.normal) * sampleₛ.jacobian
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

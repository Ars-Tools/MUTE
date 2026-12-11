//
//  BEM+2D.swift
//  MUTE
//
//  Created by Kota on 6/8/26.
//
import ESP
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
        @usableFromInline let quadrature: Integrators.GaussLegendre
        @usableFromInline let number: Float64
        @usableFromInline let elements: Elements
        @usableFromInline let solver: Solver
    }
    public struct Indirect2D<Elements: RandomAccessCollection & Sendable>: Sendable where Elements.Element == any Geometry2D.Edge, Elements.Index: Strideable, Elements.Index == Int {
        @usableFromInline let quadrature​​Orders: Dictionary<Int, Array<SIMD2<Float64>>>
        @usableFromInline let elements: Elements
        @usableFromInline let number: Float64
        @usableFromInline let solver: Solver.Choice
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
        return.init(real: -y0(z), imag: j0(z)) / 4
    }
    @inlinable@inline(__always)@_transparent
    static func Kernel₁(k: Float64, x: SIMD2<Float64>, y: SIMD2<Float64>, n: SIMD2<Float64>) -> Complex128 {
        let Δ = x - y
        let z = k * length(Δ)
        let cosθ = dot(normalize(Δ), n)
        return.init(real: -y1(z), imag: j1(z)) / 4 * k * cosθ
    }
}
extension BEM.Solver2D {
    @inlinable@inline(__always)@_transparent
    static func Layer₂(number: Float64,
                       target: any Geometry2D.Edge, quadrature qₜ: Integrators.GaussLegendre,
                       tolerance: Float64 = .ulpOfOne) -> Complex128 {
        qₜ.integrate(over: 0...1) {
            let eofₜ = $1.initialize(fromContentsOf: $0.map { τₜ in
                qₜ.integrate(over: 0...1) {
                    let eofₛ = $1.initialize(fromContentsOf: $0.map { τₛ in
                        if ( τₜ - τₛ ).magnitude < tolerance {
                            let sampleₜ = target.sample(at: τₜ)
                            return Complex128(floatLiteral: sampleₜ.curvature / 4 / .pi)
                            * sampleₜ.jacobian * sampleₜ.jacobian
                        } else {
                            let sampleₜ = target.sample(at: τₜ)
                            let sampleₛ = target.sample(at: τₛ)
                            return Self.Kernel₁(k: number, x: sampleₜ.position, y: sampleₛ.position, n: sampleₛ.normal)
                            * sampleₜ.jacobian * sampleₜ.jacobian
                        }
                    })
                    assert(eofₛ == $1.startIndex.advanced(by: $0.count))
                }
            })
            assert(eofₜ == $1.startIndex.advanced(by: $0.count))
        } / qₜ.integrate(over: 0...1) {
            let eof = $1.initialize(fromContentsOf: $0.map(target.sample(at:)).map(\.jacobian))
            assert(eof == $1.startIndex.advanced(by: $0.count))
        }
    }
    @inlinable@inline(__always)@_transparent
    static func Layer₂(number: Float64,
                       target: any Geometry2D.Edge, quadrature qₜ: Integrators.GaussLegendre,
                       source: any Geometry2D.Edge, quadrature qₛ: Integrators.GaussLegendre) -> Complex128 {
        qₜ.integrate(over: 0...1) {
            let eofₜ = $1.initialize(fromContentsOf: $0.map(target.sample(at:)).map { sampleₜ in
                qₛ.integrate(over: 0...1) {
                    let eofₛ = $1.initialize(fromContentsOf: $0.map(source.sample(at:)).map { sampleₛ in
                        Self.Kernel₁(k: number, x: sampleₜ.position, y: sampleₛ.position, n: sampleₛ.normal)
                        * sampleₜ.jacobian * sampleₛ.jacobian
                    })
                    assert(eofₛ == $1.startIndex.advanced(by: $0.count))
                }
            })
            assert(eofₜ == $1.startIndex.advanced(by: $0.count))
        } / qₜ.integrate(over: 0...1) {
            let eof = $1.initialize(fromContentsOf: $0.map(target.sample(at:)).map(\.jacobian))
            assert(eof == $1.startIndex.advanced(by: $0.count))
        }
    }
}
extension BEM.Solver2D where Solver == PSP.Solver.LU {
    @inlinable
    init(number wavelength: Float64, quadrature order: Int = 4, boundaries: Elements) throws {
        quadrature = .init(count: order)
        number = wavelength
        elements = boundaries
        solver = try Solver(count: elements.count) { [number, quadrature, elements] matrix, leading in
            // parallel evaluation for rows (target element)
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
extension BEM.Solver2D {
    @inlinable
    public func evaluate(receivers: Array<SIMD2<Float32>>,
                         with sources: Array<SIMD2<Float32>>, ld: Optional<Int> = .none) throws -> Array<Complex128> {
        // boundaries
        let boundaries = try solver.solve(nrhs: sources.count) { result, ld in
            DispatchQueue.parallel(for: sources.count * elements.count) {
                let row = $0 / sources.count
                let col = $0 % sources.count
                let target = elements[elements.startIndex.advanced(by: row)]
                let source = sources[sources.startIndex.advanced(by: col)]
                result[col * ld + row] = quadrature.integrate(over: 0...1) {
                    let eof = $1.initialize(fromContentsOf: $0.map(target.sample(at:)).map { sampleₜ in
                        Self.Kernel₀(k: number, x: sampleₜ.position, y: .init(source)) * sampleₜ.jacobian
                    })
                    assert(eof == $1.startIndex.advanced(by: $0.count))
                } / quadrature.integrate(over: 0...1) {
                    let eof = $1.initialize(fromContentsOf: $0.map(target.sample(at:)).map(\.jacobian))
                    assert(eof == $1.startIndex.advanced(by: $0.count))
                }
            }
        }
        return.init(unsafeUninitializedCapacity: sources.count * (ld ?? receivers.count)) { result, finish in
            // primary
            DispatchQueue.parallel(for: sources.count * receivers.count) {
                let row = $0 / sources.count
                let col = $0 % sources.count
                let target = receivers[receivers.startIndex.advanced(by: row)]
                let source = sources[sources.startIndex.advanced(by: col)]
                result[col * (ld ?? receivers.count) + row] = Self.Kernel₀(k: number, x: .init(target), y: .init(source))
            }
            // secondary
            withUnsafeTemporaryAllocation(of: Complex128.self, capacity: elements.count * receivers.count) { weight in
                DispatchQueue.parallel(for: elements.count * receivers.count) {
                    let row = $0 / elements.count
                    let col = $0 % elements.count
                    let target = receivers[receivers.startIndex.advanced(by: row)]
                    let source = elements[elements.startIndex.advanced(by: col)]
                    weight[col * receivers.count + row] = quadrature.integrate(over: 0...1) {
                        let eof = $1.initialize(fromContentsOf: $0.map(source.sample(at:)).map { sampleₛ in
                            Self.Kernel₁(k: number, x: .init(target), y: sampleₛ.position, n: sampleₛ.normal) * sampleₛ.jacobian
                        })
                        assert(eof == $1.startIndex.advanced(by: $0.count))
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
//extension BEM.Indirect2D {
//    @usableFromInline
//    typealias Vector = SIMD2<Float64>
//    @inlinable
//    static func Kernel₀(x: Vector, y: Vector, k: Float64) -> Complex128 {
//        let Δ = x - y
//        let z = k * length(Δ)
//        return.init(real: -y0(z), imag: j0(z)) / 4
//    }
//    @inlinable
//    static func Kernel₁(x: Vector, y: Vector, k: Float64, n: Vector) -> Complex128 {
//        let Δ = x - y
//        let z = k * length(Δ)
//        let cosθ = dot(normalize(Δ), n)
//        return.init(real: -y1(z), imag: j1(z)) / 4 * k * cosθ
//    }
//    @inlinable // single-layer self term (curved-element safe; log singularity subtracted), singular
//    static func L₁(number: Float64, quadratureOrders: Dictionary<Int, Array<SIMD2<Float64>>>,
//                   eₜ: any Geometry2D.Edge) -> Complex128 {
//        let g = quadratureOrders[eₜ.quadrature​​Order].unsafelyUnwrapped
//        let Γ = g.reduce(0 as Float64) { fma(eₜ.jacobian(at: $1.x), $1.y, $0) }
//        let γ = BEM.γ // Euler–Mascheroni constant
//        // arc-length distance ℓ(a,b) = ∫_a^b |x'(τ)| dτ, integrated on the element's own GL rule
//        func ℓ(_ a: Float64, _ b: Float64) -> Float64 {
//            let lo = min(a, b), hi = max(a, b), span = hi - lo
//            return g.reduce(0 as Float64) { fma(eₜ.jacobian(at: fma(span, $1.x, lo)) * span, $1.y, $0) }
//        }
//        // smooth remainder: ∬ [ K₀(x,y) + (1/2π) ln ℓ ] J(t) J(s) w w
//        let smooth = product(g, g).reduce(0 as Complex128) {
//            let t = $1.0.x, s = $1.1.x
//            let Jt = eₜ.jacobian(at: t), Js = eₜ.jacobian(at: s)
//            let regular: Complex128 = t != s
//            ? Kernel₀(x: eₜ.position(at: t), y: eₜ.position(at: s), k: number)
//            + Complex128(real: log(ℓ(s, t)) / (2 * .pi), imag: 0)
//            : Complex128(real: -(log(number / 2) + γ) / (2 * .pi), imag: 0.25) // r, ℓ → 0 limit
//            return fma($1.0.y * $1.1.y * Jt * Js,
//                       regular,
//                       $0)
//        }
//        // analytic singular part: −(1/2π) ∬ ln ℓ ds ds = −(1/2π) Γ² ( ln Γ − 3/2 )  (exact in arc-length coords)
//        let analytic = Complex128(real: -(log(Γ) - 1.5) * Γ * Γ / (2 * .pi), imag: 0)
//        return (smooth + analytic) / Γ // row scaling 1/Γ, consistent with the off-diagonal L₁
//    }
//    @inlinable // single-layer amplitude (off-diagonal)
//    static func L₁(number: Float64, quadratureOrders: Dictionary<Int, Array<SIMD2<Float64>>>,
//                   eₜ: any Geometry2D.Edge, eₛ: any Geometry2D.Edge) -> Complex128 {
//        let gₜ = quadratureOrders[eₜ.quadrature​​Order].unsafelyUnwrapped
//        let gₛ = quadratureOrders[eₛ.quadrature​​Order].unsafelyUnwrapped
//        let Γₜ = gₜ.reduce(0 as Float64) { fma(eₜ.jacobian(at: $1.x), $1.y, $0) }
//        return product(gₜ, gₛ).reduce(0 as Complex128) {
//            fma($1.0.y * $1.1.y * eₜ.jacobian(at: $1.0.x) * eₛ.jacobian(at: $1.1.x),
//                Kernel₀(x: eₜ.position(at: $1.0.x),
//                        y: eₛ.position(at: $1.1.x),
//                        k: number),
//                $0)
//        } / Γₜ
//    }
//    @inlinable // compute double-layer amplitude with own element, singular
//    static func L₂(number: Float64, quadrature​​Orders: Dictionary<Int, Array<SIMD2<Float64>>>, eₜ: any Geometry2D.Edge) -> Complex128 {
//        let g = quadrature​​Orders[eₜ.quadrature​​Order].unsafelyUnwrapped
//        let Γ = g.reduce(0 as Float64) {
//            fma(eₜ.jacobian(at: $1.x), $1.y, $0)
//        }
//        return product(g, g).reduce(0 as Complex128) {
//            let t = $1.0.x
//            let s = $1.1.x
//            let u = t * s
//            let v = fma(1 - t, s, t)//t + s * ( 1 - t )
//            let kᵤ = Kernel₁(x: eₜ.position(at: t), y: eₜ.position(at: u), k: number, n: eₜ.normal(at: u))
//            let kᵥ = Kernel₁(x: eₜ.position(at: t), y: eₜ.position(at: v), k: number, n: eₜ.normal(at: v))
//            return fma($1.0.y * $1.1.y * eₜ.jacobian(at: t),
//                       mix(kᵥ * eₜ.jacobian(at: v),
//                           kᵤ * eₜ.jacobian(at: u),
//                           τ: t),
//                       $0)
//        } / Γ
//    }
//    @inlinable // compute double-layer amplitude
//    static func L₂(number: Float64, quadrature​​Orders: Dictionary<Int, Array<SIMD2<Float64>>>, eₜ: any Geometry2D.Edge, eₛ: any Geometry2D.Edge) -> Complex128 {
//        let gₜ = quadrature​​Orders[eₜ.quadrature​​Order].unsafelyUnwrapped
//        let gₛ = quadrature​​Orders[eₛ.quadrature​​Order].unsafelyUnwrapped
//        let Γₜ = gₜ.reduce(0 as Float64) {
//            fma(eₜ.jacobian(at: $1.x), $1.y, $0)
//        }
//        return product(gₜ, gₛ).reduce(0 as Complex128) {
//            fma($1.0.y * $1.1.y * eₜ.jacobian(at: $1.0.x) * eₛ.jacobian(at: $1.1.x),
//                Kernel₁(x: eₜ.position(at: $1.0.x),
//                        y: eₛ.position(at: $1.1.x),
//                        k: number,
//                        n: eₛ.normal(at: $1.1.x)),
//                $0)
//        } / Γₜ
//    }
//}
//extension BEM.Indirect2D {
//    public init(elements body: Elements, number k: Float64) throws {
//        elements = body
//        quadrature​​Orders = .init(uniqueKeysWithValues: Set(elements.lazy.map(\.quadrature​​Order)).lazy.map {
//            ($0, GaussLegendre(order: $0).map {
//                fma($0, .init(0.5, 0.5), .init(0.5, 0.0))
//            })
//        })
//        number = k
//        solver = try.lu(.init(count: elements.count) { [elements, number, quadrature​​Orders] address, leading in
//            DispatchQueue.parallel(for: elements.count) { col in
//                let eₛ = elements[elements.startIndex.advanced(by: col)]
//                let target = address.dropFirst(col * leading).prefix(leading)
//                let index = target.initialize(fromContentsOf: elements.enumerated().lazy.map { row, eₜ in
////                    let layer₁ = row == col ?
////                    Self.L₁(number: number, quadratureOrders: quadrature​​Orders, eₜ: eₜ) :
////                    Self.L₁(number: number, quadratureOrders: quadrature​​Orders, eₜ: eₜ, eₛ: eₛ)
//                     let layer₂ = row == col ?
//                     Self.L₂(number: number, quadrature​​Orders: quadrature​​Orders, eₜ: eₜ) - 0.5 :
//                     Self.L₂(number: number, quadrature​​Orders: quadrature​​Orders, eₜ: eₜ, eₛ: eₛ)
//                    return layer₂// * Complex128(real: 0, imag: number)
//                })
//                assert(index == target.startIndex.advanced(by: elements.count))
//            }
//        })
//    }
//}
//extension BEM.Indirect2D {
//    public func evaluate<R, S>(positions receivers: R, with sources: S) throws -> Array<Complex128>
//    where
//    R: RandomAccessCollection, R.Element == Geometry2D.Vector, R.Index: Strideable, R.Index.Stride == Int,
//    S: RandomAccessCollection, S.Element == Geometry2D.Vector, S.Index: Strideable, S.Index.Stride == Int {
//        let density = try Array<Complex128>(unsafeUninitializedCapacity: 2 * elements.count * sources.count) {
//            let X = $0.prefix(elements.count * sources.count)
//            let B = $0.dropFirst(elements.count * sources.count)
//            assert(B.count == elements.count * sources.count)
//            DispatchQueue.parallel(for: sources.count) {
//                let eₛ = sources[sources.startIndex.advanced(by: $0)]
//                let vector = B.dropFirst(elements.count * $0)
//                let cursor = vector.initialize(fromContentsOf: elements.lazy.map { eₜ in
//                    let g = quadrature​​Orders[eₜ.quadrature​​Order].unsafelyUnwrapped
//                    let Γ = g.reduce(0 as Float64) {
//                        fma(eₜ.jacobian(at: $1.x), $1.y, $0)
//                    }
//                    return g.reduce(0 as Complex128) {
//                        fma(eₜ.jacobian(at: $1.x) * $1.y,
//                            Self.Kernel₀(x: eₜ.position(at: $1.x),
//                                         y: eₛ,
//                                         k: number),
//                            $0)
//                    } / -Γ // minus for negative sign in the right-hand side of the equation system
//                })
//                assert(cursor == vector.startIndex.advanced(by: elements.count))
//            }
////            try solver.solve(nrhs: sources.count,
////                             B: B.withUnsafeBufferPointer(\.baseAddress.unsafelyUnwrapped), leading: .some(elements.count),
////                             X: X, leading: .some(elements.count))
//            $1 = elements.count * sources.count
//        }
//        return.init(unsafeUninitializedCapacity: receivers.count * (sources.count + elements.count)) {
//            let primary = $0.prefix(receivers.count * sources.count)
//            let secondary = $0.dropFirst(receivers.count * sources.count)
//            assert(secondary.count == receivers.count * elements.count)
//            // primary
//            DispatchQueue.parallel(for: sources.count) {
//                let source = sources[sources.startIndex.advanced(by: $0)]
//                let target = primary.dropFirst(receivers.count * $0)
//                let cursor = target.initialize(fromContentsOf: receivers.lazy.map {
//                    Self.Kernel₀(x: $0, y: source, k: number)
//                })
//                assert(cursor == target.startIndex.advanced(by: receivers.count))
//            }
//            // Secondary
//            DispatchQueue.parallel(for: receivers.count) {
//                let source = receivers[receivers.startIndex.advanced(by: $0)]
//                let target = secondary.dropFirst($0 * elements.count)
//                let cursor = target.initialize(fromContentsOf: elements.lazy.map { e in
//                    let g = quadrature​​Orders[e.quadrature​​Order].unsafelyUnwrapped
//                    return g.reduce(0 as Complex128) {
//                        fma(e.jacobian(at: $1.x) * $1.y,
//                             Self.Kernel₁(x: source,
//                                          y: e.position(at: $1.x),
//                                          k: number,
//                                          n: e.normal(at: $1.x)),
////                            Self.Kernel₀(x: source,
////                                         y: e.position(at: $1.x),
////                                         k: number),// * Complex128(real: 0, imag: number),
//                            $0)
//                    }
//                })
//                assert(cursor == target.startIndex.advanced(by: elements.count))
//            }
//            // merge
////            gmm(m: receivers.count, n: sources.count, k: elements.count,
////                α: 1.0,
////                A: UnsafeBufferPointer(rebasing: secondary).baseAddress.unsafelyUnwrapped, opA: .some(.T),
////                B: density,
////                β: 1.0,
////                C: UnsafeMutableBufferPointer(rebasing: primary).baseAddress.unsafelyUnwrapped)
//            gemm(receivers.count, sources.count, elements.count,
//                 complex128_t(.init(1, 0)),
//                 .init(.init(UnsafeBufferPointer(rebasing: secondary).baseAddress.unsafelyUnwrapped)), sources.count, .N,
//                 .init(.init(density)), sources.count, .N,
//                 complex128_t(.init(1, 0)),
//                 .init(.init(UnsafeMutableBufferPointer(rebasing: primary).baseAddress.unsafelyUnwrapped)), receivers.count)
//            $1 = receivers.count * sources.count
//        }
//    }
//}

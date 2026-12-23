//
//  Model+Cascade.swift
//  MUTE
//
//  Created by Kota on 10/7/26.
//
import typealias Accelerate.vDSP
import typealias Accelerate.vForce
import func simd.log1p
import func simd.simd_abs
import func simd.log2
import func simd.exp2
import func simd.fma
import func simd.__cospi
import typealias Numerics.Complex128
import typealias Dense.MatBuf
import typealias Optimise.Graph
extension Model {
    public typealias Cascade = Array<Biquad>
}
extension Model.Cascade {
    @inlinable
    public var ⁻¹: Self {
        map(\.⁻¹)
    }
}
extension Model.Cascade {
    @inlinable@inline(__always)@_transparent
    static func Quadratics(z: Array<Complex128>, r: Array<Float64>) -> Array<SIMD3<Float64>> {
        var p = Array<SIMD3<Float64>>()
        p.reserveCapacity(z.count + r.count + r.count & 1)
        for z in z {
            p.append(.init(1, -2 * z.real, z.magnitudeSquared))
        }
        let r = r + repeatElement(0, count: r.count & 1)
        assert(r.count.isMultiple(of: 2))
        if !r.isEmpty {
            // maximize bottleneck
            /*
            var table = MatBuf(shape: (r.count, r.count), with: 0.0)
            for (row, r₀) in r.enumerated() {
                for (col, r₁) in r.enumerated().dropFirst(row + 1) {
                    switch simd_abs(SIMD2<Float64>(1 - r₀, 1 + r₀) * SIMD2<Float64>(1 - r₁, 1 + r₁)).min() as Float64 {
                    case let weight:
                        table[row, col] = weight
                        table[col, row] = weight
                    }
                }
            }
            for pair in Graph.maximumBottleneckPairing(table: table) {
                let r₀ = r[pair.x]
                let r₁ = r[pair.y]
                p.append(.init(1, -r₀-r₁, r₀*r₁))
            }
            */
            // sorted pair
            var sorted = ArraySlice(r.sorted())
            assert(sorted.count.isMultiple(of: 2))
            while let min = sorted.popFirst(), let max = sorted.popLast() {
                p.append(.init(1, -min-max, min*max))
            }
            assert(sorted.isEmpty)
        }
        return p
    }
    @inlinable
    public init(zpk: Model.ZPK) {
        var b = Self.Quadratics(z: zpk.z.0, r: zpk.z.1)
        var a = Self.Quadratics(z: zpk.p.0, r: zpk.p.1)
        let c = Swift.max(b.count, a.count)
        b.append(contentsOf: repeatElement(.init(1, 0, 0), count: c - b.count))
        a.append(contentsOf: repeatElement(.init(1, 0, 0), count: c - a.count))
        assert(b.count == c)
        assert(a.count == c)
        var table = MatBuf(shape: (c, c), with: 0.0)
        for (row, zero) in b.enumerated() {
            for (col, pole) in a.enumerated() {
                let δ₋₁ = switch Model.Biquad(raw: (zero, pole)).𝒢 {
                case let 𝒢:
                    ( 𝒢.y - 𝒢.x ) / 𝒢.x // = 𝒢.y / 𝒢.x  - 1
                }
                table[row, col] = δ₋₁ - log1p(δ₋₁)
            }
        }
        self.init()
        reserveCapacity(c + 1)
        for idx in Graph.Match(table: table) {
            append(.init(raw: (b[idx.x], a[idx.y])))
        }
        switch zpk.k {
        case.some(let g):
            let forward = vForce.log2(map(\.𝒢ₘ))
            let inverse = vForce.log2(map(\.⁻¹.𝒢ₘ))
            let balance = vDSP.multiply(subtraction: (inverse, forward), 0.125)
            let total = fma(0.5, log2(g.magnitude), -vDSP.sum(balance)) / .init(count)
            let derivative = vDSP.add(total, balance)
            replaceSubrange(indices, with: zip(self, derivative).map {
                .init(raw: (
                    $0.b * exp2( $1),
                    $0.a * exp2(-$1)
                ))
            })
            if case.minus = g.sign, let first {
                replaceSubrange(0..<1, with: CollectionOfOne(
                    .init(raw: (-first.b, first.a))
                ))
            }
        case.none:
            break
        }
    }
}
extension Model.Cascade {
    @inlinable
    public init(decompose direct: Model.Direct) {
        self.init(zpk: direct.zpk)
    }
}
extension Model.Cascade {
    @inlinable
    public var zpk: Model.ZPK {
        reduce(into: .init()) {
            switch $1.zero {
            case.complex(let real, let imag):
                $0.z.0.append(.init(real: real, imag: imag))
            case.real(let r₀, let r₁):
                $0.z.1.append(r₀)
                $0.z.1.append(r₁)
            }
            switch $1.pole {
            case.complex(let real, let imag):
                $0.p.0.append(.init(real: real, imag: imag))
            case.real(let r₀, let r₁):
                $0.p.1.append(r₀)
                $0.p.1.append(r₁)
            }
        }
    }
}
extension Model.Cascade {
    @inlinable
    public var serialized: Array<Float64> {
        flatMap(\.serialized)
    }
    @inlinable
    public var normalized: Array<Float64> {
        flatMap(\.normalized)
    }
}
extension Model.Cascade {
    /// Even-order Butterworth low-pass cascade (`ω₀ = f / fs` in `(0, 0.5)`).
    @inlinable
    public static func butterworthLPF(ω₀: Float64, order: Int) -> Self {
        let pairs = Swift.max(1, order / 2)
        let evenOrder = 2 * pairs
        let clamped = Swift.min(0.495, Swift.max(1e-6, ω₀))
        return (0..<pairs).map { k in
            Model.Biquad.LPF(ω₀: clamped, Q⁻¹: 2.0 * __cospi(Float64(2 * k + 1) / Float64(2 * evenOrder)))
        }
    }

    /// Even-order Butterworth high-pass cascade (`ω₀ = f / fs` in `(0, 0.5)`).
    @inlinable
    public static func butterworthHPF(ω₀: Float64, order: Int) -> Self {
        let pairs = Swift.max(1, order / 2)
        let evenOrder = 2 * pairs
        let clamped = Swift.min(0.495, Swift.max(1e-6, ω₀))
        return (0..<pairs).map { k in
            Model.Biquad.HPF(ω₀: clamped, Q⁻¹: 2.0 * __cospi(Float64(2 * k + 1) / Float64(2 * evenOrder)))
        }
    }

    /// Linkwitz–Riley (`LR_{4k}`, e.g. 4th-order `-24 dB/oct`, `-6.02 dB` at `ω₀`) low-pass cascade.
    @inlinable
    public static func linkwitzRileyLPF(ω₀: Float64, order: Int = 4) -> Self {
        let half = butterworthLPF(ω₀: ω₀, order: Swift.max(2, order / 2))
        return half + half
    }

    /// Linkwitz–Riley (`LR_{4k}`, e.g. 4th-order `-24 dB/oct`, `-6.02 dB` at `ω₀`) high-pass cascade.
    @inlinable
    public static func linkwitzRileyHPF(ω₀: Float64, order: Int = 4) -> Self {
        let half = butterworthHPF(ω₀: ω₀, order: Swift.max(2, order / 2))
        return half + half
    }
}

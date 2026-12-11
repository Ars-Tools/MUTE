//
//  Prototype+Papoulis.swift (Optimal-L Filter)
//  MUTE
//
//  Created by Kota on 8/14/R7.
//
import protocol DSP.Stream
import protocol DSP.Frequency
import Numerics
import func ESP.GaussLegendre
@preconcurrency import protocol Combine.Publisher
import simd
// Evaluate the Optimal-L characteristic without expanding powers of x or s.
// For x = Ω², poles satisfy 1 + L_n(x) = 0 and s² = -x.
@usableFromInline
struct PapoulisPrototype {
    @usableFromInline let order: Int
    @usableFromInline let degree: Int
    @usableFromInline let quadrature: Array<SIMD2<Float64>>

    @inlinable
    init(order n: Int) {
        precondition(n > 0)
        order = n
        degree = n.isMultiple(of: 2) ? (n - 2) / 2 : (n - 1) / 2
        // The integrand has degree n - 1 in u. An m-point Gauss rule
        // integrates through degree 2m - 1, including complex coefficients.
        quadrature = GaussLegendre(order: (n + 1) / 2).map { .init(fma(0.5, $0.x, 0.5), 0.5 * $0.y) }
    }

    @inlinable
    func phi(at t: Complex128) -> Complex128 {
        let even = order.isMultiple(of: 2)
        let normalization = even
            ? sqrt(Float64(degree + 1) * Float64(degree + 2))
            : sqrt(2 * Float64(degree + 1))
        var previous: Complex128 = 0
        var current: Complex128 = 1
        var sum: Complex128 = 0
        var error: Complex128 = 0
        for i in 0...degree {
            if !even || i.isMultiple(of: 2) == degree.isMultiple(of: 2) {
                let weight = Complex128(real: Float64(2 * i + 1) / normalization, imag: 0)
                let term = weight * current - error
                let next = sum + term
                error = (next - sum) - term
                sum = next
            }
            if i < degree {
                let a = Complex128(real: Float64(2 * i + 1) / Float64(i + 1), imag: 0)
                let b = Complex128(real: Float64(i) / Float64(i + 1), imag: 0)
                (previous, current) = (current, a * t * current - b * previous)
            }
        }
        return sum
    }

    @inlinable
    func evaluate(at x: Complex128) -> (value: Complex128, derivative: Complex128) {
        let even = order.isMultiple(of: 2)
        var sum: Complex128 = 0
        var error: Complex128 = 0
        for node in quadrature {
            let h = phi(at: Complex128(real: 2 * node.x, imag: 0) * x - 1)
            let weight = Complex128(real: node.y * (even ? node.x : 1), imag: 0)
            let term = weight * h * h - error
            let next = sum + term
            error = (next - sum) - term
            sum = next
        }
        let h = phi(at: 2 * x - 1)
        if even {
            // L_n(x) = 4x² ∫₀¹ u phi(2xu - 1)² du.
            return (1 + 4 * x * x * sum, 4 * x * h * h)
        }
        // L_n(x) = 4x/(n + 1) ∫₀¹ phi(2xu - 1)² du.
        let scale = Complex128(real: 4 / Float64(order + 1), imag: 0)
        return (1 + scale * x * sum, scale * h * h)
    }

    @inlinable
    func roots(radius: Float64) -> Array<Complex128>? {
        var roots = (0..<order).map { i in
            let angle = 2 * Float64.pi * (Float64(i) + 0.5) / Float64(order)
            return Complex128(real: 0.5 + radius * cos(angle), imag: radius * sin(angle))
        }
        let tolerance = 64 * Float64.ulpOfOne
        for _ in 0..<max(128, 4 * order) {
            var next = roots
            var converged = true
            for i in roots.indices {
                let (value, derivative) = evaluate(at: roots[i])
                var repulsion: Complex128 = 0
                for j in roots.indices where i != j {
                    let inverse: Complex128 = (1 as Complex128) / (roots[i] - roots[j])
                    repulsion = repulsion + inverse
                }
                // Ehrlich–Aberth iteration; no deflation or coefficient array.
                let denominator: Complex128 = derivative - value * repulsion
                let step: Complex128 = value / denominator
                guard step.real.isFinite, step.imag.isFinite else { return nil }
                next[i] = next[i] - step
                if step.magnitude > tolerance * (1 + next[i].magnitude) {
                    converged = false
                }
            }
            roots = next
            if converged {
                guard roots.allSatisfy({ evaluate(at: $0).value.magnitude <= tolerance * Float64(order) }) else {
                    return nil
                }
                for i in roots.indices {
                    for j in roots.indices where j < i {
                        guard (roots[i] - roots[j]).magnitude > tolerance * (1 + roots[i].magnitude) else {
                            return nil
                        }
                    }
                }
                return roots
            }
        }
        return nil
    }
}

@inlinable
func papoulisPoles(order n: Int) -> Array<Complex128> {
    let prototype = PapoulisPrototype(order: n)
    // Circle seeds are deterministic. Retry a different radius on failure;
    // never return an incomplete or unconverged set of poles.
    for radius in [0.75, 1.0, 0.6] {
        guard let roots = prototype.roots(radius: radius) else { continue }
        var poles: Array<Complex128> = []
        var valid = true
        for i in 0..<(n + 1) / 2 {
            let j = n - 1 - i
            let mismatch = (roots[i] - roots[j].conj).magnitude
            guard mismatch <= 256 * Float64.ulpOfOne * Float64(n) * (1 + roots[i].magnitude) else {
                valid = false
                break
            }
            let x: Complex128 = (roots[i] + roots[j].conj) / (2 as Complex128)
            // Stable square root of -x, choosing the negative real part.
            let a: Float64 = x.real > 0
                ? x.imag.magnitude / sqrt(2 * (x.magnitude + x.real))
                : sqrt((x.magnitude - x.real) / 2)
            guard a > 0, a.isFinite else { valid = false; break }
            let pole = Complex128(real: -a, imag: i == j ? 0 : x.imag / (2 * a))
            poles.append(pole)
            if i != j { poles.append(pole.conj) }
        }
        if valid {
            return poles.sorted { $0.imag.magnitude < $1.imag.magnitude }
        }
    }
    preconditionFailure("Optimal-L pole iteration did not converge for order \(n)")
}

@inlinable // SOS
func papoulis(lpf order: Int) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
    let tolerance = sqrt(Float64.ulpOfOne)
    let poles = papoulisPoles(order: order)
    let H1 = poles
        .filter { $0.imag.magnitude < tolerance }
        .map { pole in
            let alpha = -pole.real
            return (SIMD2<Float64>(0, alpha), SIMD2<Float64>(1, alpha))
        }
    let H2 = poles
        .filter { $0.imag > tolerance }
        .map { pole in
            let alpha = -2 * pole.real
            let beta = pole.magnitudeSquared
            return (SIMD3<Float64>(0, 0, beta), SIMD3<Float64>(1, alpha, beta))
        }
    return (H1, H2)
}

@inlinable // SOS
func papoulis(hpf order: Int) -> (Array<(SIMD2<Float64>, SIMD2<Float64>)>, Array<(SIMD3<Float64>, SIMD3<Float64>)>) {
    let tolerance = Float64.ulpOfOne.squareRoot()
    let poles = papoulisPoles(order: order)
    let H1 = poles
        .filter { $0.imag.magnitude < tolerance }
        .map { pole in
            let alpha = -pole.real
            return (SIMD2<Float64>(alpha, 0), SIMD2<Float64>(alpha, 1))
        }
    let H2 = poles
        .filter { $0.imag > tolerance }
        .map { pole in
            let alpha = -2 * pole.real
            let beta = pole.magnitudeSquared
            return (SIMD3<Float64>(beta, 0, 0), SIMD3<Float64>(beta, alpha, 1))
        }
    return (H1, H2)
}
public func filter(_ source: Stream, lpf ω₀: some Publisher<(Int, Frequency), Never> & Sendable, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(lpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter(_ source: Stream, lpf ω₀: some Publisher<Frequency, Never> & Sendable, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(lpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter(_ source: Stream, lpf ω₀: some Sequence<Frequency>, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(lpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter(_ source: Stream, lpf ω₀: Frequency, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(lpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter(_ source: Stream, lpf ω₀: Stream, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(lpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter(_ source: Stream, hpf ω₀: some Publisher<(Int, Frequency), Never> & Sendable, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(hpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter(_ source: Stream, hpf ω₀: some Publisher<Frequency, Never> & Sendable, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(hpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter(_ source: Stream, hpf ω₀: some Sequence<Frequency>, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(hpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter(_ source: Stream, hpf ω₀: Frequency, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(hpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}
public func filter(_ source: Stream, hpf ω₀: Stream, papoulis order: Int) -> some Stream {
    let (H₁, H₂) = papoulis(hpf: order)
    assert(H₁.count + 2 * H₂.count == order)
    return filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}

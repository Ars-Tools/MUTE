//
//  Integrators.swift
//  MUTE — Verification of `MUSE.Integrate` & `MUSE.Geometry` Re-exports and KSP C Quadrature Hooks
//
import Accelerate
import Acoustica
import Numerics
import simd
import Testing
@testable import PSP

@Suite
struct IntegratorsTestCases {
    @Test
    func euler() {
        #expect((0.577215664901532860606512090082 - BEM.γ).magnitude < .ulpOfOne.squareRoot())
    }

    @Test(arguments: [5, 4, 12])
    func kspQuadratureHookMatchesMUSEIntegrate(count: Int) {
        BEM.installKSPHooks()
        let rule = GaussLegendre(order: count)
        var cNodes = [Double](repeating: 0.0, count: count)
        var cWeights = [Double](repeating: 0.0, count: count)
        let ok = psp_ksp_gauss_legendre_rule(Int32(count), &cNodes, &cWeights)
        #expect(ok)
        #expect(cNodes == rule.nodes)
        #expect(cWeights == rule.weights)
    }

    @Test
    func johnstonSinhHookAndReExportedGeometry() {
        // Verify `Geometry2D` / `Geometry3D` & `JohnstonSinh` are transparently re-exported by `import PSP`
        let arc = Geometry2D.Arc(x: 0, y: 0, r: 1, θ: 0...0.25)
        let gl = GaussLegendre(order: 8)
        let arcLen = gl.integrate(over: 0...1) { arc.sample(at: $0).jacobian }
        #expect(abs(arcLen - 0.5 * .pi) < 1e-12)

        let gl5 = GaussLegendre(order: 5)
        let lo = -0.25, hi = 0.25, u0 = 0.05, b = 0.04
        var outU = [Double](repeating: 0.0, count: 5)
        var outW = [Double](repeating: 0.0, count: 5)
        gl5.withUnsafePointers { nPtr, wPtr, cnt in
            _pspMuteIntegrateJohnstonSinh1D(
                nPtr, wPtr, Int32(cnt),
                lo, hi, u0, b, 1.0e-3,
                &outU, &outW
            )
        }
        // Johnston-Elliott `sinh` map analytically regularizes `1 / sqrt((u - u0)^2 + b^2)` to a constant in `eta`,
        // so even 5-point GL achieves `< 1e-14` machine precision!
        var nearSing = 0.0
        for q in 0..<5 {
            nearSing += outW[q] / hypot(outU[q] - u0, b)
        }
        let exactNearSing = asinh((hi - u0) / b) - asinh((lo - u0) / b)
        #expect(abs(nearSing - exactNearSing) < 1e-14)
    }

    @Test
    func complexIntegration() {
        let integrator = GaussLegendre(order: 4)
        let y: Complex128 = integrator.integrate(over: 1...6) {
            Complex128(real: exp($0), imag: 1.0 / $0)
        }
        let exactReal = exp(6.0) - exp(1.0)
        #expect(abs(y.real - exactReal) / exactReal < 1e-3)
        #expect(y.imag > 0.0)
    }
}

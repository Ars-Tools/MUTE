//
//  BEM.swift
//  MUTE
//
//  Created by Kota on 6/8/26.
//
@_exported public import Geometry
@_exported public import Integrate
import Acoustica
import typealias Accelerate.Quadrature
import typealias Accelerate.vDSP
import typealias Accelerate.vForce

/// C-callable 1D Gauss-Legendre rule provider (`[-1, 1]` nodes & weights) backed by `MUSE.Integrate`.
@_cdecl("psp_mute_integrate_gauss_legendre")
public func _pspMuteIntegrateGaussLegendre(
    _ order: Int32,
    _ outNodes: UnsafeMutablePointer<Double>,
    _ outWeights: UnsafeMutablePointer<Double>
) -> Bool {
    guard order >= 1 else { return false }
    let rule = GaussLegendre(order: Int(order))
    rule.withUnsafePointers { nodesPtr, weightsPtr, count in
        outNodes.update(from: nodesPtr, count: count)
        outWeights.update(from: weightsPtr, count: count)
    }
    return true
}

/// C-callable 1D Johnston-Elliott `sinh`-transformed quadrature mapper backed by `MUSE.Integrate`.
@_cdecl("psp_mute_integrate_johnston_sinh_1d")
public func _pspMuteIntegrateJohnstonSinh1D(
    _ glNodes: UnsafePointer<Double>,
    _ glWeights: UnsafePointer<Double>,
    _ count: Int32,
    _ lower: Double,
    _ upper: Double,
    _ projection: Double,
    _ standoff: Double,
    _ minStandoff: Double,
    _ outNodes: UnsafeMutablePointer<Double>,
    _ outWeights: UnsafeMutablePointer<Double>
) {
    JohnstonSinh.map1DInto(
        glNodes: glNodes,
        glWeights: glWeights,
        count: Int(count),
        lower: lower,
        upper: upper,
        projection: projection,
        standoff: standoff,
        minStandoff: minStandoff,
        outNodes: outNodes,
        outWeights: outWeights
    )
}

public enum BEM {
    @usableFromInline
    static func registerQuadratureHooks() {
        psp_open_screen_cq_register_quadrature_hooks(
            _pspMuteIntegrateGaussLegendre,
            _pspMuteIntegrateJohnstonSinh1D
        )
    }

    /// Register `MUSE.Integrate` Gauss-Legendre & Johnston `sinh` quadrature hooks (and `MUSE.LinAlg.eigs`) into `MUTE.KSP`.
    public static func installKSPHooks() {
        registerQuadratureHooks()
        FEM.registerEigsHook()
    }
}

extension BEM {
    @usableFromInline // Euler’s constant
    static let γ = try!Quadrature(integrator: .adaptiveWithSingularities(maxIntervals: 42)).integrate(over: -.infinity ... .infinity) { x, y in
        withUnsafeTemporaryAllocation(of: Float64.self, capacity: y.count) { z in
            vForce.exp(x, result: &z[0..<z.count])
            vDSP.add(1, z, result: &y[0..<y.count])
            
            vDSP.add(x, z, result: &z[0..<z.count])
            vDSP.multiply(z, y, result: &y[0..<y.count])
            
            vDSP.negative(z, result: &z[0..<z.count])
            vForce.exp(z, result: &z[0..<z.count])
            vDSP.multiply(z, y, result: &y[0..<y.count])
            
            vDSP.negative(z, result: &z[0..<z.count])
            vForce.exp(z, result: &z[0..<z.count])
            vDSP.multiply(z, y, result: &y[0..<y.count])
        }
    }.get().integralResult
}

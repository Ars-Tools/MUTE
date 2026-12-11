//
//  BEM.swift
//  MUTE
//
//  Created by Kota on 6/8/26.
//
import typealias Accelerate.Quadrature
import typealias Accelerate.vDSP
import typealias Accelerate.vForce
public enum BEM {}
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

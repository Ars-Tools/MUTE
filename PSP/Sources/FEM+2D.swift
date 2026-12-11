//
//  FEM2D.swift
//  MUTE
//
//  Created by Kota on 6/4/26.
//
import Accelerate
import simd
public enum FEM2D: Sendable {
    public typealias Vertex = SIMD2<Float64>
    public typealias Vertices = Array<Vertex>
    public protocol Element: Sendable {
        var area: Float64 { get }
        var density: Float64 { get }
        var soundSpeed: Float64 { get }
        var damping: Optional<Float64> { get }
    }
    public protocol TriangleElement: Element {
        var vertices: (Vertex, Vertex, Vertex) { get }
        
    }
    public protocol QuadElement: Element {
        var vertices: (Vertex, Vertex, Vertex, Vertex) { get }
    }
}
extension FEM2D.TriangleElement {
    @inlinable
    public var area: Float64 {
        let (p₀, p₁, p₂) = vertices
        return 0.5 * abs(cross(.init(p₁ - p₀, 0), .init(p₂ - p₀, 0)).z)
    }
}

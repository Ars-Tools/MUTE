//
//  BEM+Indirect3D.swift
//  MUTE — 3D Indirect Helmholtz BEM (`BEM.IndirectOperator3D`, `Geometry3D` Indirect Conformance,
//         Open Zero-Thickness Thin Screens & Closed Brakhage-Werner Scatterers)
//
import Accelerate
import Acoustica
import Foundation
import Metal
import Numerics
import func simd.cos
import func simd.dot
import func simd.length
import func simd.length_squared
import func simd.sin

extension BEM {
    /// Flat O(N) Indirect BEM operator for 3D flat triangles (CPU fp64 / Hybrid / Metal fp32).
    public struct IndirectOperator3D: BEM.LinearOperator {
        @usableFromInline let elements: Array<PSPDirectBEMElement3D>
        public let diagonal: Array<Complex128>
        @usableFromInline let params: PSPDirectBEMParams
        @usableFromInline let ansatz: PSPIndirectBEMAnsatz
        @usableFromInline let gpuStandalone: Bool
        @usableFromInline let nearRowStarts: Array<Int>
        @usableFromInline let nearColIndices: Array<Int32>
        let metalEngine: MetalBEM3DEngine?

        public var count: Int { elements.count }

        public func multiply(accumulate: Bool,
                             transpose: CBLAS_TRANSPOSE,
                             columns: Int,
                             x: UnsafePointer<Complex128>, ldX: Int,
                             y: UnsafeMutablePointer<Complex128>, ldY: Int) {
            let n = elements.count
            guard n > 0, columns > 0 else { return }

            if transpose == CblasNoTrans, let engine = metalEngine {
                if gpuStandalone {
                    if engine.matvec(includeDiag: true,
                                     accumulate: accumulate,
                                     columns: columns,
                                     x: x, ldX: ldX,
                                     y: y, ldY: ldY) {
                        return
                    }
                } else {
                    let ok = engine.matvec(includeDiag: false,
                                           accumulate: accumulate,
                                           columns: columns,
                                           x: x, ldX: ldX,
                                           y: y, ldY: ldY) {
                        elements.withUnsafeBufferPointer { elBuf in
                            diagonal.withUnsafeBufferPointer { dBuf in
                                nearRowStarts.withUnsafeBufferPointer { rBuf in
                                    nearColIndices.withUnsafeBufferPointer { cBuf in
                                        dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                                            x.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldX * columns) { xPtr in
                                                y.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldY * columns) { yPtr in
                                                    var p = params
                                                    var a = ansatz
                                                    psp_indirect_bem_3d_matvec_near_csr(
                                                        elBuf.baseAddress.unsafelyUnwrapped,
                                                        dPtr, n, &p, &a,
                                                        rBuf.baseAddress.unsafelyUnwrapped,
                                                        cBuf.baseAddress,
                                                        accumulate, columns,
                                                        xPtr, ldX, yPtr, ldY
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if ok { return }
                }
            }

            elements.withUnsafeBufferPointer { elBuf in
                diagonal.withUnsafeBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        x.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldX * columns) { xPtr in
                            y.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldY * columns) { yPtr in
                                var p = params
                                var a = ansatz
                                psp_indirect_bem_3d_matvec(elBuf.baseAddress.unsafelyUnwrapped,
                                                           dPtr, n, &p, &a,
                                                           accumulate, transpose, columns,
                                                           xPtr, ldX, yPtr, ldY)
                            }
                        }
                    }
                }
            }
        }

        public func assembleDense(into buffer: UnsafeMutablePointer<Complex128>, ld: Int) {
            let n = elements.count
            guard n > 0 else { return }
            elements.withUnsafeBufferPointer { elBuf in
                diagonal.withUnsafeBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        buffer.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ld * n) { aPtr in
                            var p = params
                            var a = ansatz
                            psp_indirect_bem_3d_assemble_dense(elBuf.baseAddress.unsafelyUnwrapped,
                                                               dPtr, n, &p, &a, aPtr, ld)
                        }
                    }
                }
            }
        }
    }
}

@usableFromInline
@inline(__always)
internal func indirectRHSEntry3D(_ el: PSPDirectBEMElement3D,
                                 pInc: Complex128,
                                 dpdn: Complex128) -> Complex128 {
    let val = Complex128(real: el.bc_value.re, imag: el.bc_value.im)
    switch el.bc_kind {
    case UInt8(PSP_DIRECT_BEM_BC_DIRICHLET.rawValue):
        return val - pInc
    case UInt8(PSP_DIRECT_BEM_BC_NEUMANN.rawValue):
        return val - dpdn
    default:
        let alpha = Complex128(real: el.bc_alpha.re, imag: el.bc_alpha.im)
        return val - (dpdn - alpha * pInc)
    }
}

// MARK: - Geometry3D: BEM.Space (Indirect BEM)

extension Geometry3D {
    public static func makeIndirectOperator(wavenumber: Complex128,
                                            boundaries: some Sequence<(Geometry3D.Triangle, BEM.BoundaryCondition)>,
                                            options: BEM.IndirectOptions,
                                            gpuTolerance: Float64,
                                            on queue: (any MTL4CommandQueue)?,
                                            serializer: Metal4QueueSerializer?,
                                            with compiler: (any MTL4Compiler)?) throws -> BEM.IndirectOperator3D {
        let (cV, cK) = options.formulation.coefficients(for: wavenumber)
        let ansatz = PSPIndirectBEMAnsatz(c_V: PSPDirectBEMComplex(re: cV.real, im: cV.imag),
                                          c_K: PSPDirectBEMComplex(re: cK.real, im: cK.imag))
        let betaHint: Complex128 = (cK.real != 0 || cK.imag != 0) ? 1 : .zero
        let (elements, params) = buildElements3D(wavenumber: wavenumber,
                                                 boundaries: boundaries,
                                                 normalOrientation: options.normalOrientation,
                                                 quadrature: options.quadrature,
                                                 beta: betaHint,
                                                 gpuTolerance: gpuTolerance)
        let n = elements.count
        var diag = Array<Complex128>(repeating: .zero, count: n)
        if n > 0 {
            var p = params
            var a = ansatz
            elements.withUnsafeBufferPointer { elBuf in
                diag.withUnsafeMutableBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        psp_indirect_bem_3d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &p, &a, dPtr)
                    }
                }
            }
        }
        let gpu = buildGPUAccelerator3D(mode: .indirect(cV: cV, cK: cK),
                                        elements: elements,
                                        diagonal: diag,
                                        params: params,
                                        gpuTolerance: gpuTolerance,
                                        on: queue,
                                        serializer: serializer,
                                        with: compiler)
        return BEM.IndirectOperator3D(elements: elements,
                                      diagonal: diag,
                                      params: params,
                                      ansatz: ansatz,
                                      gpuStandalone: gpu.standalone,
                                      nearRowStarts: gpu.nearRows,
                                      nearColIndices: gpu.nearCols,
                                      metalEngine: gpu.engine)
    }

    public static func rebindIndirectOperator(_ op: BEM.IndirectOperator3D,
                                              wavenumber: Complex128,
                                              options: BEM.IndirectOptions) -> BEM.IndirectOperator3D {
        let (cV, cK) = options.formulation.coefficients(for: wavenumber)
        var ansatz = PSPIndirectBEMAnsatz(c_V: PSPDirectBEMComplex(re: cV.real, im: cV.imag),
                                          c_K: PSPDirectBEMComplex(re: cK.real, im: cK.imag))
        let betaHint: Complex128 = (cK.real != 0 || cK.imag != 0) ? 1 : .zero
        var elements = op.elements
        var params = op.params
        params.wavenumber = PSPDirectBEMComplex(re: wavenumber.real, im: wavenumber.imag)
        params.beta = PSPDirectBEMComplex(re: betaHint.real, im: betaHint.imag)
        let n = elements.count
        var diag = Array<Complex128>(repeating: .zero, count: n)
        var nearRows = op.nearRowStarts
        var nearCols = op.nearColIndices
        if n > 0 {
            let oldRadii = elements.map(\.r_hybrid_sq_f32)
            elements.withUnsafeMutableBufferPointer { elBuf in
                _ = psp_direct_bem_3d_prepare(elBuf.baseAddress.unsafelyUnwrapped, n, &params)
                diag.withUnsafeMutableBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        psp_indirect_bem_3d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &params, &ansatz, dPtr)
                    }
                }
            }
            if let engine = op.metalEngine {
                engine.rebind(mode: .indirect(cV: cV, cK: cK),
                              elements: elements,
                              diagonal: diag,
                              wavenumber: wavenumber,
                              standaloneAllPairs: op.gpuStandalone)
                if !op.gpuStandalone {
                    var radiiChanged = false
                    for i in 0..<n {
                        if elements[i].r_hybrid_sq_f32 != oldRadii[i] { radiiChanged = true; break }
                    }
                    if radiiChanged {
                        let csr = buildNearCSR3D(elements: elements, params: params)
                        nearRows = csr.rows
                        nearCols = csr.cols
                    }
                }
            }
        }
        return BEM.IndirectOperator3D(elements: elements,
                                      diagonal: diag,
                                      params: params,
                                      ansatz: ansatz,
                                      gpuStandalone: op.gpuStandalone,
                                      nearRowStarts: nearRows,
                                      nearColIndices: nearCols,
                                      metalEngine: op.metalEngine)
    }

    public static func assembleIndirectPointSourceRHS(operator op: BEM.IndirectOperator3D,
                                                      sources: Array<SIMD3<Float64>>,
                                                      rhs: UnsafeMutablePointer<Complex128>, ld: Int) {
        let k = Complex128(real: op.params.wavenumber.re, imag: op.params.wavenumber.im)
        for (s, xs) in sources.enumerated() {
            let col = rhs.advanced(by: s * ld)
            for i in 0..<op.elements.count {
                let el = op.elements[i]
                let d = el.centroid - xs
                let r2 = length_squared(d)
                let pInc: Complex128
                let dpdn: Complex128
                if r2 > 1e-30 {
                    let r = r2.squareRoot()
                    let zRe = k.real * r
                    let zIm = k.imag * r
                    let damp = (k.imag == 0.0) ? 1.0 : exp(-zIm)
                    let inv = damp / (4.0 * .pi * r)
                    pInc = Complex128(real: cos(zRe) * inv, imag: sin(zRe) * inv)
                    let scale = -dot(d, el.normal) / r2
                    dpdn = pInc * Complex128(real: 1.0 + zIm, imag: -zRe) * Complex128(real: scale, imag: 0)
                } else {
                    pInc = .zero; dpdn = .zero
                }
                col[i] = indirectRHSEntry3D(el, pInc: pInc, dpdn: dpdn)
            }
        }
    }

    public static func assembleIndirectPlaneWaveRHS(operator op: BEM.IndirectOperator3D,
                                                    direction: SIMD3<Float64>,
                                                    amplitude: Complex128,
                                                    rhs: UnsafeMutablePointer<Complex128>) throws {
        let dLen = length(direction)
        guard dLen > 1e-15 else { throw BEM.Error.invalidDirection }
        let d = direction / dLen
        let k = Complex128(real: op.params.wavenumber.re, imag: op.params.wavenumber.im)
        let ik = Complex128(real: -k.imag, imag: k.real)
        for i in 0..<op.elements.count {
            let el = op.elements[i]
            let proj = dot(d, el.centroid)
            let damp = (k.imag == 0.0) ? 1.0 : exp(-k.imag * proj)
            let phase = k.real * proj
            let pInc = amplitude * Complex128(real: damp * cos(phase), imag: damp * sin(phase))
            let dpdn = ik * Complex128(real: dot(d, el.normal), imag: 0) * pInc
            rhs[i] = indirectRHSEntry3D(el, pInc: pInc, dpdn: dpdn)
        }
    }

    public static func assembleIndirectIncidentRHS(operator op: BEM.IndirectOperator3D,
                                                   rhs: UnsafeMutablePointer<Complex128>,
                                                   incident: (SIMD3<Float64>, SIMD3<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)) {
        for i in 0..<op.elements.count {
            let el = op.elements[i]
            let (pInc, dpdn) = incident(el.centroid, el.normal)
            rhs[i] = indirectRHSEntry3D(el, pInc: pInc, dpdn: dpdn)
        }
    }

    public static func assembleIndirectIncidentRHS(operator op: BEM.IndirectOperator3D,
                                                   rhsCount: Int,
                                                   rhs: UnsafeMutablePointer<Complex128>, ld: Int,
                                                   incident: (Int, SIMD3<Float64>, SIMD3<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)) {
        for col in 0..<rhsCount {
            let dst = rhs.advanced(by: col * ld)
            for i in 0..<op.elements.count {
                let el = op.elements[i]
                let (pInc, dpdn) = incident(col, el.centroid, el.normal)
                dst[i] = indirectRHSEntry3D(el, pInc: pInc, dpdn: dpdn)
            }
        }
    }

    public static func assembleIndirectBoundaryOnlyRHS(operator op: BEM.IndirectOperator3D,
                                                       rhs: UnsafeMutablePointer<Complex128>) {
        for i in 0..<op.elements.count {
            rhs[i] = indirectRHSEntry3D(op.elements[i], pInc: .zero, dpdn: .zero)
        }
    }

    public static func evaluateIndirectScatteredField(operator op: BEM.IndirectOperator3D,
                                                      columns: Int,
                                                      density: UnsafePointer<Complex128>, ldD: Int,
                                                      receivers: Array<SIMD3<Float64>>,
                                                      accumulate: Bool,
                                                      output: UnsafeMutablePointer<Complex128>, ldOut: Int) {
        let n = op.elements.count
        let nr = receivers.count
        guard n > 0, nr > 0, columns > 0 else { return }
        op.elements.withUnsafeBufferPointer { elBuf in
            receivers.withUnsafeBufferPointer { rBuf in
                density.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldD * columns) { dPtr in
                    output.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldOut * columns) { oPtr in
                        var p = op.params
                        var a = op.ansatz
                        psp_indirect_bem_3d_evaluate_field(elBuf.baseAddress.unsafelyUnwrapped, n, &p, &a,
                                                           dPtr, ldD, columns,
                                                           rBuf.baseAddress.unsafelyUnwrapped, nr,
                                                           accumulate, oPtr, ldOut)
                    }
                }
            }
        }
    }
}

// MARK: - 3D Indirect Convenience Initializers & Metal 4 Encoding

extension BEM.Indirect where Space == Geometry3D {
    public init(wavenumber: Complex128,
                mesh: Geometry3D.Mesh,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.IndirectOptions = .init(),
                solver: Solver) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: mesh.triangles,
                      condition: condition,
                      options: options,
                      solver: solver)
    }

    public init(wavenumber: Float64,
                mesh: Geometry3D.Mesh,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.IndirectOptions = .init(),
                solver: Solver) throws {
        try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                      mesh: mesh,
                      condition: condition,
                      options: options,
                      solver: solver)
    }

    public init(wavenumber: Float64,
                mesh: Geometry3D.Mesh,
                options: BEM.IndirectOptions = .init(),
                solver: Solver,
                condition: (Int) -> BEM.BoundaryCondition) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: mesh.taggedTriangles.map { ($0.triangle, condition($0.tag)) },
                      options: options,
                      solver: solver)
    }

    public init(wavenumber: Float64,
                meshes: some Sequence<(Geometry3D.Mesh, BEM.BoundaryCondition)>,
                options: BEM.IndirectOptions = .init(),
                solver: Solver) throws {
        let pairs = meshes.flatMap { mesh, bc in mesh.triangles.map { ($0, bc) } }
        try self.init(wavenumber: wavenumber, boundaries: pairs, options: options, solver: solver)
    }

    public var residencySet: (any MTLResidencySet)? {
        linearOperator.metalEngine?.sceneResidencySet
    }

    public func encodeMultiply(with commandBuffer: any MTL4CommandBuffer,
                               x: Array<Complex128>) -> BEM.EncodedMatvec3D? {
        guard let engine = linearOperator.metalEngine, x.count == elementCount else { return nil }
        let n = elementCount
        var nearCPU: Array<Complex128>? = nil
        if !linearOperator.gpuStandalone {
            var near = Array<Complex128>(repeating: .zero, count: n)
            linearOperator.elements.withUnsafeBufferPointer { elBuf in
                linearOperator.diagonal.withUnsafeBufferPointer { dBuf in
                    linearOperator.nearRowStarts.withUnsafeBufferPointer { rBuf in
                        linearOperator.nearColIndices.withUnsafeBufferPointer { cBuf in
                            x.withUnsafeBufferPointer { xBuf in
                                near.withUnsafeMutableBufferPointer { yBuf in
                                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                                        xBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { xPtr in
                                            yBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { yPtr in
                                                var p = linearOperator.params
                                                var a = linearOperator.ansatz
                                                psp_indirect_bem_3d_matvec_near_csr(
                                                    elBuf.baseAddress.unsafelyUnwrapped,
                                                    dPtr, n, &p, &a,
                                                    rBuf.baseAddress.unsafelyUnwrapped,
                                                    cBuf.baseAddress,
                                                    false, 1, xPtr, n, yPtr, n
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            nearCPU = near
        }
        return engine.encodeMatvec(with: commandBuffer,
                                   includeDiag: linearOperator.gpuStandalone,
                                   x: x,
                                   cpuNearContribution: nearCPU)
    }
}

extension BEM.Indirect where Space == Geometry3D, Solver == BEM.GMRES {
    public init(wavenumber: Float64,
                mesh: Geometry3D.Mesh,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.IndirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, mesh: mesh, condition: condition, options: options, solver: .gmres)
    }

    public init(wavenumber: Float64,
                mesh: Geometry3D.Mesh,
                options: BEM.IndirectOptions = .init(),
                condition: (Int) -> BEM.BoundaryCondition) throws {
        try self.init(wavenumber: wavenumber, mesh: mesh, options: options, solver: .gmres, condition: condition)
    }

    public init(wavenumber: Float64,
                meshes: some Sequence<(Geometry3D.Mesh, BEM.BoundaryCondition)>,
                options: BEM.IndirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, meshes: meshes, options: options, solver: .gmres)
    }
}

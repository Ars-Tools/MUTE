//
//  BEM+Direct2D.swift
//  MUTE — 2D Direct & Indirect Helmholtz BEM (`Geometry2D: BEM.Space`)
//
import Accelerate
import Acoustica
import Foundation
import Metal
import Numerics
import func simd.cos
import func simd.dot
import func simd.length
import func simd.sin

extension BEM {
    public typealias Segment2D = Geometry2D.Segment

    /// Flat O(N) Direct BEM operator for 2D flat segments (CPU fp64).
    public struct DirectOperator2D: BEM.LinearOperator {
        @usableFromInline let elements: Array<PSPDirectBEMElement2D>
        public let diagonal: Array<Complex128>
        @usableFromInline let params: PSPDirectBEMParams

        public var count: Int { elements.count }

        public func multiply(accumulate: Bool,
                             transpose: CBLAS_TRANSPOSE,
                             columns: Int,
                             x: UnsafePointer<Complex128>, ldX: Int,
                             y: UnsafeMutablePointer<Complex128>, ldY: Int) {
            let n = elements.count
            guard n > 0, columns > 0 else { return }
            elements.withUnsafeBufferPointer { elBuf in
                diagonal.withUnsafeBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        x.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldX * columns) { xPtr in
                            y.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldY * columns) { yPtr in
                                var p = params
                                psp_direct_bem_2d_matvec(elBuf.baseAddress.unsafelyUnwrapped,
                                                         dPtr, n, &p,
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
                            psp_direct_bem_2d_assemble_dense(elBuf.baseAddress.unsafelyUnwrapped,
                                                             dPtr, n, &p, aPtr, ld)
                        }
                    }
                }
            }
        }
    }

    /// Flat O(N) Indirect BEM operator for 2D flat segments (CPU fp64).
    public struct IndirectOperator2D: BEM.LinearOperator {
        @usableFromInline let elements: Array<PSPDirectBEMElement2D>
        public let diagonal: Array<Complex128>
        @usableFromInline let params: PSPDirectBEMParams
        @usableFromInline let ansatz: PSPIndirectBEMAnsatz

        public var count: Int { elements.count }

        public func multiply(accumulate: Bool,
                             transpose: CBLAS_TRANSPOSE,
                             columns: Int,
                             x: UnsafePointer<Complex128>, ldX: Int,
                             y: UnsafeMutablePointer<Complex128>, ldY: Int) {
            let n = elements.count
            guard n > 0, columns > 0 else { return }
            elements.withUnsafeBufferPointer { elBuf in
                diagonal.withUnsafeBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        x.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldX * columns) { xPtr in
                            y.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldY * columns) { yPtr in
                                var p = params
                                var a = ansatz
                                psp_indirect_bem_2d_matvec(elBuf.baseAddress.unsafelyUnwrapped,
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
                            psp_indirect_bem_2d_assemble_dense(elBuf.baseAddress.unsafelyUnwrapped,
                                                               dPtr, n, &p, &a, aPtr, ld)
                        }
                    }
                }
            }
        }
    }
}

extension PSPDirectBEMElement2D: @retroactive @unchecked Sendable {}
extension PSPDirectBEMParams: @retroactive @unchecked Sendable {}
extension PSPIndirectBEMAnsatz: @retroactive @unchecked Sendable {}

// MARK: - Helper Element Builder

private func buildElements2D(wavenumber: Complex128,
                             boundaries: some Sequence<(Geometry2D.Segment, BEM.BoundaryCondition)>,
                             normalOrientation: BEM.NormalOrientation,
                             quadrature: BEM.QuadratureRule,
                             beta: Complex128) -> (Array<PSPDirectBEMElement2D>, PSPDirectBEMParams) {
    let sign: Float64 = (normalOrientation == .outwardFromDomain) ? 1.0 : -1.0
    var elements = Array<PSPDirectBEMElement2D>()
    for (seg, bc) in boundaries {
        let tangent = seg.p1 - seg.p0
        let len = length(tangent)
        guard len > 1e-15 else { continue }
        let normal = (SIMD2<Float64>(tangent.y, -tangent.x) / len) * sign
        let centroid = 0.5 * (seg.p0 + seg.p1)

        let kind: UInt8
        let val: Complex128
        let alpha: Complex128
        switch bc {
        case .neumann(let q):
            kind = UInt8(PSP_DIRECT_BEM_BC_NEUMANN.rawValue); val = q; alpha = .zero
        case .dirichlet(let p):
            kind = UInt8(PSP_DIRECT_BEM_BC_DIRICHLET.rawValue); val = p; alpha = .zero
        case .robin(let a, let g):
            kind = UInt8(PSP_DIRECT_BEM_BC_ROBIN.rawValue); val = g; alpha = a
        }

        elements.append(PSPDirectBEMElement2D(
            p0: seg.p0, p1: seg.p1, centroid: centroid, normal: normal, length: len,
            r_safe_far: 0, r_safe_mid: 0,
            bc_value: PSPDirectBEMComplex(re: val.real, im: val.imag),
            bc_alpha: PSPDirectBEMComplex(re: alpha.real, im: alpha.imag),
            bc_kind: kind, _pad: (0, 0, 0, 0, 0, 0, 0)
        ))
    }

    let nearRatio: Float64
    let farRatio: Float64
    let quadTol: Float64
    let maxDepth: Int32
    let quadMode: Int32
    switch quadrature {
    case .adaptive(let tol, let depth):
        nearRatio = 1.5; farRatio = 3.5; quadTol = tol
        maxDepth = Int32(max(0, depth)); quadMode = Int32(PSP_DIRECT_BEM_QUAD_ADAPTIVE.rawValue)
    case .fixed(let nr, let fr):
        nearRatio = nr; farRatio = fr; quadTol = 1e-4
        maxDepth = 0; quadMode = Int32(PSP_DIRECT_BEM_QUAD_FIXED.rawValue)
    }

    var params = PSPDirectBEMParams(
        wavenumber: PSPDirectBEMComplex(re: wavenumber.real, im: wavenumber.imag),
        beta: PSPDirectBEMComplex(re: beta.real, im: beta.imag),
        near_ratio: nearRatio, far_ratio: farRatio,
        quad_tol: quadTol, quad_max_depth: maxDepth, quad_mode: quadMode,
        mesh_scale: 1.0, mesh_center: .zero
    )
    if !elements.isEmpty {
        let n = elements.count
        elements.withUnsafeMutableBufferPointer { elBuf in
            psp_direct_bem_2d_prepare(elBuf.baseAddress.unsafelyUnwrapped, n, &params)
        }
    }
    return (elements, params)
}

@inline(__always)
private func indirectRHSEntry2D(_ el: PSPDirectBEMElement2D,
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

// MARK: - Geometry2D: BEM.Space

extension Geometry2D: BEM.Space {
    public typealias Element = Geometry2D.Segment
    public typealias DirectOperator = BEM.DirectOperator2D
    public typealias IndirectOperator = BEM.IndirectOperator2D

    public static func makeDirectOperator(wavenumber: Complex128,
                                          boundaries: some Sequence<(Geometry2D.Segment, BEM.BoundaryCondition)>,
                                          options: BEM.DirectOptions,
                                          gpuTolerance: Float64,
                                          on queue: (any MTL4CommandQueue)?,
                                          serializer: Metal4QueueSerializer?,
                                          with compiler: (any MTL4Compiler)?) throws -> BEM.DirectOperator2D {
        let beta = options.formulation.coupling(for: wavenumber)
        let (elements, params) = buildElements2D(wavenumber: wavenumber,
                                                 boundaries: boundaries,
                                                 normalOrientation: options.normalOrientation,
                                                 quadrature: options.quadrature,
                                                 beta: beta)
        let n = elements.count
        var diag = Array<Complex128>(repeating: .zero, count: n)
        if n > 0 {
            var p = params
            elements.withUnsafeBufferPointer { elBuf in
                diag.withUnsafeMutableBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        psp_direct_bem_2d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &p, dPtr)
                    }
                }
            }
        }
        return BEM.DirectOperator2D(elements: elements, diagonal: diag, params: params)
    }

    public static func rebindDirectOperator(_ op: BEM.DirectOperator2D,
                                            wavenumber: Complex128,
                                            options: BEM.DirectOptions) -> BEM.DirectOperator2D {
        let beta = options.formulation.coupling(for: wavenumber)
        var elements = op.elements
        var params = op.params
        params.wavenumber = PSPDirectBEMComplex(re: wavenumber.real, im: wavenumber.imag)
        params.beta = PSPDirectBEMComplex(re: beta.real, im: beta.imag)
        let n = elements.count
        var diag = Array<Complex128>(repeating: .zero, count: n)
        if n > 0 {
            elements.withUnsafeMutableBufferPointer { elBuf in
                psp_direct_bem_2d_prepare(elBuf.baseAddress.unsafelyUnwrapped, n, &params)
                diag.withUnsafeMutableBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        psp_direct_bem_2d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &params, dPtr)
                    }
                }
            }
        }
        return BEM.DirectOperator2D(elements: elements, diagonal: diag, params: params)
    }

    public static func addDirectBoundaryRHS(operator op: BEM.DirectOperator2D,
                                            columns: Int,
                                            rhs: UnsafeMutablePointer<Complex128>, ld: Int) {
        let n = op.elements.count
        guard n > 0, columns > 0 else { return }
        op.elements.withUnsafeBufferPointer { elBuf in
            rhs.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ld * columns) { bPtr in
                var p = op.params
                psp_direct_bem_2d_add_bc_rhs(elBuf.baseAddress.unsafelyUnwrapped, n, &p, columns, bPtr, ld)
            }
        }
    }

    public static func assembleDirectPointSourceRHS(operator op: BEM.DirectOperator2D,
                                                    sources: Array<SIMD2<Float64>>,
                                                    rhs: UnsafeMutablePointer<Complex128>, ld: Int) {
        let n = op.elements.count
        let ns = sources.count
        guard n > 0, ns > 0 else { return }
        op.elements.withUnsafeBufferPointer { elBuf in
            sources.withUnsafeBufferPointer { sBuf in
                rhs.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ld * ns) { bPtr in
                    var p = op.params
                    psp_direct_bem_2d_incident_monopoles(elBuf.baseAddress.unsafelyUnwrapped, n, &p,
                                                         sBuf.baseAddress.unsafelyUnwrapped, ns, bPtr, ld)
                }
            }
        }
    }

    public static func assembleDirectPlaneWaveRHS(operator op: BEM.DirectOperator2D,
                                                  direction: SIMD2<Float64>,
                                                  amplitude: Complex128,
                                                  rhs: UnsafeMutablePointer<Complex128>) throws {
        let dLen = length(direction)
        guard dLen > 1e-15 else { throw BEM.Error.invalidDirection }
        let d = direction / dLen
        let k = Complex128(real: op.params.wavenumber.re, imag: op.params.wavenumber.im)
        let ik = Complex128(real: -k.imag, imag: k.real)
        let beta = Complex128(real: op.params.beta.re, imag: op.params.beta.im)
        for i in 0..<op.elements.count {
            let el = op.elements[i]
            let proj = dot(d, el.centroid)
            let damp = (k.imag == 0.0) ? 1.0 : exp(-k.imag * proj)
            let phase = k.real * proj
            let pInc = amplitude * Complex128(real: damp * cos(phase), imag: damp * sin(phase))
            let dpdn = ik * Complex128(real: dot(d, el.normal), imag: 0) * pInc
            rhs[i] = pInc + beta * dpdn
        }
    }

    public static func assembleDirectIncidentRHS(operator op: BEM.DirectOperator2D,
                                                 rhs: UnsafeMutablePointer<Complex128>,
                                                 incident: (SIMD2<Float64>, SIMD2<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)) {
        let beta = Complex128(real: op.params.beta.re, imag: op.params.beta.im)
        for i in 0..<op.elements.count {
            let el = op.elements[i]
            let (pInc, dpdn) = incident(el.centroid, el.normal)
            rhs[i] = pInc + beta * dpdn
        }
    }

    public static func assembleDirectIncidentRHS(operator op: BEM.DirectOperator2D,
                                                 rhsCount: Int,
                                                 rhs: UnsafeMutablePointer<Complex128>, ld: Int,
                                                 incident: (Int, SIMD2<Float64>, SIMD2<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)) {
        let beta = Complex128(real: op.params.beta.re, imag: op.params.beta.im)
        for col in 0..<rhsCount {
            let dst = rhs.advanced(by: col * ld)
            for i in 0..<op.elements.count {
                let el = op.elements[i]
                let (pInc, dpdn) = incident(col, el.centroid, el.normal)
                dst[i] = pInc + beta * dpdn
            }
        }
    }

    public static func unpackDirectBoundarySolution(operator op: BEM.DirectOperator2D,
                                                    columns: Int,
                                                    unknowns: UnsafePointer<Complex128>, ldU: Int,
                                                    pressure: UnsafeMutablePointer<Complex128>, ldP: Int,
                                                    normalDerivative: UnsafeMutablePointer<Complex128>, ldQ: Int) {
        let n = op.elements.count
        for c in 0..<columns {
            let uCol = unknowns.advanced(by: c * ldU)
            let pCol = pressure.advanced(by: c * ldP)
            let qCol = normalDerivative.advanced(by: c * ldQ)
            for i in 0..<n {
                let el = op.elements[i]
                let val = Complex128(real: el.bc_value.re, imag: el.bc_value.im)
                switch el.bc_kind {
                case UInt8(PSP_DIRECT_BEM_BC_NEUMANN.rawValue):
                    pCol[i] = uCol[i]; qCol[i] = val
                case UInt8(PSP_DIRECT_BEM_BC_DIRICHLET.rawValue):
                    pCol[i] = val; qCol[i] = uCol[i]
                default:
                    let alpha = Complex128(real: el.bc_alpha.re, imag: el.bc_alpha.im)
                    pCol[i] = uCol[i]; qCol[i] = alpha * uCol[i] + val
                }
            }
        }
    }

    public static func evaluateDirectScatteredField(operator op: BEM.DirectOperator2D,
                                                    columns: Int,
                                                    pressure: UnsafePointer<Complex128>, ldP: Int,
                                                    normalDerivative: UnsafePointer<Complex128>, ldQ: Int,
                                                    receivers: Array<SIMD2<Float64>>,
                                                    accumulate: Bool,
                                                    output: UnsafeMutablePointer<Complex128>, ldOut: Int) {
        let n = op.elements.count
        let nr = receivers.count
        guard n > 0, nr > 0, columns > 0 else { return }
        op.elements.withUnsafeBufferPointer { elBuf in
            receivers.withUnsafeBufferPointer { rBuf in
                pressure.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldP * columns) { pPtr in
                    normalDerivative.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldQ * columns) { qPtr in
                        output.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldOut * columns) { oPtr in
                            var p = op.params
                            psp_direct_bem_2d_evaluate_field(elBuf.baseAddress.unsafelyUnwrapped, n, &p,
                                                             pPtr, ldP, qPtr, ldQ, columns,
                                                             rBuf.baseAddress.unsafelyUnwrapped, nr,
                                                             accumulate, oPtr, ldOut)
                        }
                    }
                }
            }
        }
    }

    // MARK: Indirect 2D

    public static func makeIndirectOperator(wavenumber: Complex128,
                                            boundaries: some Sequence<(Geometry2D.Segment, BEM.BoundaryCondition)>,
                                            options: BEM.IndirectOptions,
                                            gpuTolerance: Float64,
                                            on queue: (any MTL4CommandQueue)?,
                                            serializer: Metal4QueueSerializer?,
                                            with compiler: (any MTL4Compiler)?) throws -> BEM.IndirectOperator2D {
        let (cV, cK) = options.formulation.coefficients(for: wavenumber)
        let ansatz = PSPIndirectBEMAnsatz(c_V: PSPDirectBEMComplex(re: cV.real, im: cV.imag),
                                          c_K: PSPDirectBEMComplex(re: cK.real, im: cK.imag))
        // Hint singularity order to prepare(): nonzero beta triggers order-3 safe radii when cK != 0
        let betaHint: Complex128 = (cK.real != 0 || cK.imag != 0) ? 1 : .zero
        let (elements, params) = buildElements2D(wavenumber: wavenumber,
                                                 boundaries: boundaries,
                                                 normalOrientation: options.normalOrientation,
                                                 quadrature: options.quadrature,
                                                 beta: betaHint)
        let n = elements.count
        var diag = Array<Complex128>(repeating: .zero, count: n)
        if n > 0 {
            var p = params
            var a = ansatz
            elements.withUnsafeBufferPointer { elBuf in
                diag.withUnsafeMutableBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        psp_indirect_bem_2d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &p, &a, dPtr)
                    }
                }
            }
        }
        return BEM.IndirectOperator2D(elements: elements, diagonal: diag, params: params, ansatz: ansatz)
    }

    public static func rebindIndirectOperator(_ op: BEM.IndirectOperator2D,
                                              wavenumber: Complex128,
                                              options: BEM.IndirectOptions) -> BEM.IndirectOperator2D {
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
        if n > 0 {
            elements.withUnsafeMutableBufferPointer { elBuf in
                psp_direct_bem_2d_prepare(elBuf.baseAddress.unsafelyUnwrapped, n, &params)
                diag.withUnsafeMutableBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        psp_indirect_bem_2d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &params, &ansatz, dPtr)
                    }
                }
            }
        }
        return BEM.IndirectOperator2D(elements: elements, diagonal: diag, params: params, ansatz: ansatz)
    }

    public static func assembleIndirectPointSourceRHS(operator op: BEM.IndirectOperator2D,
                                                      sources: Array<SIMD2<Float64>>,
                                                      rhs: UnsafeMutablePointer<Complex128>, ld: Int) {
        let n = op.elements.count
        let ns = sources.count
        guard n > 0, ns > 0 else { return }
        var pIncArr = Array<Complex128>(repeating: .zero, count: n * ns)
        var sumArr = Array<Complex128>(repeating: .zero, count: n * ns)
        op.elements.withUnsafeBufferPointer { elBuf in
            sources.withUnsafeBufferPointer { sBuf in
                pIncArr.withUnsafeMutableBufferPointer { pBuf in
                    sumArr.withUnsafeMutableBufferPointer { sumBuf in
                        pBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n * ns) { pPtr in
                            var p0 = op.params
                            p0.beta = PSPDirectBEMComplex(re: 0, im: 0)
                            psp_direct_bem_2d_incident_monopoles(elBuf.baseAddress.unsafelyUnwrapped, n, &p0,
                                                                 sBuf.baseAddress.unsafelyUnwrapped, ns, pPtr, n)
                        }
                        sumBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n * ns) { sumPtr in
                            var p1 = op.params
                            p1.beta = PSPDirectBEMComplex(re: 1, im: 0)
                            psp_direct_bem_2d_incident_monopoles(elBuf.baseAddress.unsafelyUnwrapped, n, &p1,
                                                                 sBuf.baseAddress.unsafelyUnwrapped, ns, sumPtr, n)
                        }
                    }
                }
            }
        }
        for s in 0..<ns {
            let col = rhs.advanced(by: s * ld)
            let base = s * n
            for i in 0..<n {
                let pInc = pIncArr[base + i]
                let dpdn = sumArr[base + i] - pInc
                col[i] = indirectRHSEntry2D(op.elements[i], pInc: pInc, dpdn: dpdn)
            }
        }
    }

    public static func assembleIndirectPlaneWaveRHS(operator op: BEM.IndirectOperator2D,
                                                    direction: SIMD2<Float64>,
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
            rhs[i] = indirectRHSEntry2D(el, pInc: pInc, dpdn: dpdn)
        }
    }

    public static func assembleIndirectIncidentRHS(operator op: BEM.IndirectOperator2D,
                                                   rhs: UnsafeMutablePointer<Complex128>,
                                                   incident: (SIMD2<Float64>, SIMD2<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)) {
        for i in 0..<op.elements.count {
            let el = op.elements[i]
            let (pInc, dpdn) = incident(el.centroid, el.normal)
            rhs[i] = indirectRHSEntry2D(el, pInc: pInc, dpdn: dpdn)
        }
    }

    public static func assembleIndirectIncidentRHS(operator op: BEM.IndirectOperator2D,
                                                   rhsCount: Int,
                                                   rhs: UnsafeMutablePointer<Complex128>, ld: Int,
                                                   incident: (Int, SIMD2<Float64>, SIMD2<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)) {
        for col in 0..<rhsCount {
            let dst = rhs.advanced(by: col * ld)
            for i in 0..<op.elements.count {
                let el = op.elements[i]
                let (pInc, dpdn) = incident(col, el.centroid, el.normal)
                dst[i] = indirectRHSEntry2D(el, pInc: pInc, dpdn: dpdn)
            }
        }
    }

    public static func assembleIndirectBoundaryOnlyRHS(operator op: BEM.IndirectOperator2D,
                                                       rhs: UnsafeMutablePointer<Complex128>) {
        for i in 0..<op.elements.count {
            rhs[i] = indirectRHSEntry2D(op.elements[i], pInc: .zero, dpdn: .zero)
        }
    }

    public static func evaluateIndirectScatteredField(operator op: BEM.IndirectOperator2D,
                                                      columns: Int,
                                                      density: UnsafePointer<Complex128>, ldD: Int,
                                                      receivers: Array<SIMD2<Float64>>,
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
                        psp_indirect_bem_2d_evaluate_field(elBuf.baseAddress.unsafelyUnwrapped, n, &p, &a,
                                                           dPtr, ldD, columns,
                                                           rBuf.baseAddress.unsafelyUnwrapped, nr,
                                                           accumulate, oPtr, ldOut)
                    }
                }
            }
        }
    }

    // MARK: Shared 2D Free-Field Evaluations

    public static func evaluatePointSourceField(wavenumber: Complex128,
                                                sources: Array<SIMD2<Float64>>,
                                                receivers: Array<SIMD2<Float64>>,
                                                output: UnsafeMutablePointer<Complex128>, ldOut: Int) {
        let ns = sources.count
        let nr = receivers.count
        guard ns > 0, nr > 0 else { return }
        let kC = PSPDirectBEMComplex(re: wavenumber.real, im: wavenumber.imag)
        sources.withUnsafeBufferPointer { sBuf in
            receivers.withUnsafeBufferPointer { rBuf in
                output.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldOut * ns) { oPtr in
                    psp_direct_bem_2d_monopole_field(kC,
                                                     sBuf.baseAddress.unsafelyUnwrapped, ns,
                                                     rBuf.baseAddress.unsafelyUnwrapped, nr,
                                                     oPtr, ldOut)
                }
            }
        }
    }

    public static func evaluatePlaneWaveField(wavenumber: Complex128,
                                              direction: SIMD2<Float64>,
                                              amplitude: Complex128,
                                              receivers: Array<SIMD2<Float64>>,
                                              output: UnsafeMutablePointer<Complex128>) throws {
        let dLen = length(direction)
        guard dLen > 1e-15 else { throw BEM.Error.invalidDirection }
        let d = direction / dLen
        for r in 0..<receivers.count {
            let proj = dot(d, receivers[r])
            let damp = (wavenumber.imag == 0.0) ? 1.0 : exp(-wavenumber.imag * proj)
            let phase = wavenumber.real * proj
            output[r] = amplitude * Complex128(real: damp * cos(phase), imag: damp * sin(phase))
        }
    }
}

// MARK: - 2D Convenience Initializers

extension BEM.Direct where Space == Geometry2D {
    public init(wavenumber: Float64,
                edges: some Sequence<(any Geometry2D.Edge, BEM.BoundaryCondition)>,
                options: BEM.DirectOptions = .init(),
                solver: Solver) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: edges.lazy.map { (Geometry2D.Segment($0.0), $0.1) },
                      options: options,
                      solver: solver)
    }

    public init(wavenumber: Float64,
                edges: some Sequence<any Geometry2D.Edge>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.DirectOptions = .init(),
                solver: Solver) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: edges.lazy.map { (Geometry2D.Segment($0), condition) },
                      options: options,
                      solver: solver)
    }

    /// Build a 2D Direct BEM directly from a `Geometry2D.Triangulation` using its tagged boundary edges.
    public init(wavenumber: Float64,
                triangulation: Geometry2D.Triangulation,
                options: BEM.DirectOptions = .init(formulation: .standard, normalOrientation: .outwardFromDomain),
                solver: Solver,
                condition: (Int) -> BEM.BoundaryCondition = { _ in .rigid }) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: triangulation.taggedBoundarySegments.map { ($0.segment, condition($0.tag)) },
                      options: options,
                      solver: solver)
    }
}

extension BEM.Direct where Space == Geometry2D, Solver == BEM.GMRES {
    public init(wavenumber: Float64,
                edges: some Sequence<(any Geometry2D.Edge, BEM.BoundaryCondition)>,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, edges: edges, options: options, solver: .gmres)
    }

    public init(wavenumber: Float64,
                edges: some Sequence<any Geometry2D.Edge>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, edges: edges, condition: condition, options: options, solver: .gmres)
    }

    public init(wavenumber: Float64,
                triangulation: Geometry2D.Triangulation,
                options: BEM.DirectOptions = .init(formulation: .standard, normalOrientation: .outwardFromDomain),
                condition: (Int) -> BEM.BoundaryCondition = { _ in .rigid }) throws {
        try self.init(wavenumber: wavenumber,
                      triangulation: triangulation,
                      options: options,
                      solver: .gmres,
                      condition: condition)
    }
}

extension BEM.Indirect where Space == Geometry2D {
    public init(wavenumber: Float64,
                edges: some Sequence<(any Geometry2D.Edge, BEM.BoundaryCondition)>,
                options: BEM.IndirectOptions = .init(),
                solver: Solver) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: edges.lazy.map { (Geometry2D.Segment($0.0), $0.1) },
                      options: options,
                      solver: solver)
    }

    public init(wavenumber: Float64,
                edges: some Sequence<any Geometry2D.Edge>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.IndirectOptions = .init(),
                solver: Solver) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: edges.lazy.map { (Geometry2D.Segment($0), condition) },
                      options: options,
                      solver: solver)
    }

    /// Build a 2D Indirect BEM directly from a `Geometry2D.Triangulation` using its tagged boundary edges.
    public init(wavenumber: Float64,
                triangulation: Geometry2D.Triangulation,
                options: BEM.IndirectOptions = .init(),
                solver: Solver,
                condition: (Int) -> BEM.BoundaryCondition = { _ in .rigid }) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: triangulation.taggedBoundarySegments.map { ($0.segment, condition($0.tag)) },
                      options: options,
                      solver: solver)
    }
}

extension BEM.Indirect where Space == Geometry2D, Solver == BEM.GMRES {
    public init(wavenumber: Float64,
                edges: some Sequence<(any Geometry2D.Edge, BEM.BoundaryCondition)>,
                options: BEM.IndirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, edges: edges, options: options, solver: .gmres)
    }

    public init(wavenumber: Float64,
                edges: some Sequence<any Geometry2D.Edge>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.IndirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, edges: edges, condition: condition, options: options, solver: .gmres)
    }

    public init(wavenumber: Float64,
                triangulation: Geometry2D.Triangulation,
                options: BEM.IndirectOptions = .init(),
                condition: (Int) -> BEM.BoundaryCondition = { _ in .rigid }) throws {
        try self.init(wavenumber: wavenumber,
                      triangulation: triangulation,
                      options: options,
                      solver: .gmres,
                      condition: condition)
    }
}

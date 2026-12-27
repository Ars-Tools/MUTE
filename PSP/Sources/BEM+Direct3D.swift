//
//  BEM+Direct3D.swift
//  MUTE — 3D Direct Helmholtz BEM (`Geometry3D: BEM.Space`, CPU fp64 / Hybrid / Metal fp32)
//
import Accelerate
import Acoustica
import Foundation
import Metal
import Numerics
import func simd.cos
import func simd.cross
import func simd.distance
import func simd.dot
import func simd.length
import func simd.sin

extension BEM {
    public typealias Triangle3D = Geometry3D.Triangle

    /// Flat O(N) Direct BEM operator for 3D flat triangles (CPU fp64 / Hybrid / Metal fp32).
    public struct DirectOperator3D: BEM.LinearOperator {
        @usableFromInline let elements: Array<PSPDirectBEMElement3D>
        public let diagonal: Array<Complex128>
        @usableFromInline let params: PSPDirectBEMParams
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
                                                    psp_direct_bem_3d_matvec_near_csr(
                                                        elBuf.baseAddress.unsafelyUnwrapped,
                                                        dPtr, n, &p,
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
                                psp_direct_bem_3d_matvec(elBuf.baseAddress.unsafelyUnwrapped,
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
                            psp_direct_bem_3d_assemble_dense(elBuf.baseAddress.unsafelyUnwrapped,
                                                             dPtr, n, &p, aPtr, ld)
                        }
                    }
                }
            }
        }
    }
}

extension PSPDirectBEMElement3D: @retroactive @unchecked Sendable {}

// MARK: - Shared 3D Element & GPU/Hybrid Builders

@usableFromInline
internal func buildElements3D(wavenumber: Complex128,
                              boundaries: some Sequence<(Geometry3D.Triangle, BEM.BoundaryCondition)>,
                              normalOrientation: BEM.NormalOrientation,
                              quadrature: BEM.QuadratureRule,
                              beta: Complex128,
                              gpuTolerance: Float64) -> (Array<PSPDirectBEMElement3D>, PSPDirectBEMParams) {
    let sign: Float64 = (normalOrientation == .outwardFromDomain) ? 1.0 : -1.0
    var elements = Array<PSPDirectBEMElement3D>()
    for (tri, bc) in boundaries {
        let e1 = tri.v1 - tri.v0
        let e2 = tri.v2 - tri.v0
        let crossVec = cross(e1, e2)
        let crossLen = length(crossVec)
        guard crossLen > 1e-15 else { continue }
        let area = 0.5 * crossLen
        let normal = (crossVec / crossLen) * sign
        let centroid = (tri.v0 + tri.v1 + tri.v2) / 3.0
        let rMax = max(distance(tri.v0, centroid),
                       max(distance(tri.v1, centroid), distance(tri.v2, centroid)))
        let diameter = 2.0 * rMax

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

        elements.append(PSPDirectBEMElement3D(
            v0: tri.v0, v1: tri.v1, v2: tri.v2,
            centroid: centroid, normal: normal, area: area, diameter: diameter,
            r_safe_far: 0, r_safe_mid: 0, r_hybrid_sq_f32: 0,
            bc_kind: kind, _pad: (0, 0, 0),
            bc_value: PSPDirectBEMComplex(re: val.real, im: val.imag),
            bc_alpha: PSPDirectBEMComplex(re: alpha.real, im: alpha.imag)
        ))
    }

    let n = elements.count
    var meshCenter = SIMD3<Float64>.zero
    var meshScale: Float64 = 1.0
    if n > 0 {
        var lo = elements[0].centroid
        var hi = elements[0].centroid
        for el in elements {
            meshCenter += el.centroid
            lo = simd.min(lo, el.centroid)
            hi = simd.max(hi, el.centroid)
        }
        meshCenter /= Float64(n)
        meshScale = max(length(hi - lo), 1e-6)
    }

    let nearRatio: Float64
    let farRatio: Float64
    let quadTol: Float64
    let maxDepth: Int32
    let quadMode: Int32
    switch quadrature {
    case .adaptive(let tol, let depth):
        nearRatio = 1.5; farRatio = 3.5
        quadTol = (gpuTolerance > 0 && gpuTolerance.isFinite) ? min(tol, gpuTolerance) : tol
        maxDepth = Int32(max(0, depth))
        quadMode = Int32(PSP_DIRECT_BEM_QUAD_ADAPTIVE.rawValue)
    case .fixed(let nr, let fr):
        nearRatio = nr; farRatio = fr; quadTol = 1e-4
        maxDepth = 0; quadMode = Int32(PSP_DIRECT_BEM_QUAD_FIXED.rawValue)
    }

    var params = PSPDirectBEMParams(
        wavenumber: PSPDirectBEMComplex(re: wavenumber.real, im: wavenumber.imag),
        beta: PSPDirectBEMComplex(re: beta.real, im: beta.imag),
        near_ratio: nearRatio, far_ratio: farRatio,
        quad_tol: quadTol, quad_max_depth: maxDepth, quad_mode: quadMode,
        mesh_scale: meshScale, mesh_center: meshCenter
    )
    if n > 0 {
        elements.withUnsafeMutableBufferPointer { elBuf in
            _ = psp_direct_bem_3d_prepare(elBuf.baseAddress.unsafelyUnwrapped, n, &params)
        }
    }
    return (elements, params)
}

internal func buildGPUAccelerator3D(mode: MetalBEM3DEngine.Mode,
                                    elements: Array<PSPDirectBEMElement3D>,
                                    diagonal: Array<Complex128>,
                                    params: PSPDirectBEMParams,
                                    gpuTolerance: Float64,
                                    minHybridElements: Int = 128,
                                    on queue: (any MTL4CommandQueue)?,
                                    serializer: Metal4QueueSerializer?,
                                    with compiler: (any MTL4Compiler)?) -> (
    standalone: Bool,
    nearRows: Array<Int>,
    nearCols: Array<Int32>,
    engine: MetalBEM3DEngine?
) {
    let n = elements.count
    guard n > 0, gpuTolerance > 0 else {
        return (false, [], [], nil)
    }
    let standalone = gpuTolerance.isInfinite
    if !standalone && n < minHybridElements {
        return (false, [], [], nil)
    }

    guard let engine = MetalBEM3DEngine(mode: mode,
                                        elements: elements,
                                        diagonal: diagonal,
                                        params: params,
                                        standaloneAllPairs: standalone,
                                        on: queue,
                                        serializer: serializer,
                                        with: compiler) else {
        return (false, [], [], nil)
    }

    if standalone {
        return (true, [], [], engine)
    }

    let (rows, cols) = buildNearCSR3D(elements: elements, params: params)
    return (false, rows, cols, engine)
}

@usableFromInline
internal func buildNearCSR3D(elements: Array<PSPDirectBEMElement3D>,
                             params: PSPDirectBEMParams) -> (rows: Array<Int>, cols: Array<Int32>) {
    let n = elements.count
    guard n > 0 else { return ([0], []) }
    var rows = Array<Int>(repeating: 0, count: n + 1)
    var rawCols: UnsafeMutablePointer<Int32>? = nil
    var p = params
    let nnz = elements.withUnsafeBufferPointer { elBuf in
        rows.withUnsafeMutableBufferPointer { rBuf in
            psp_direct_bem_3d_build_near_csr(elBuf.baseAddress.unsafelyUnwrapped,
                                             n, &p,
                                             rBuf.baseAddress.unsafelyUnwrapped,
                                             &rawCols)
        }
    }
    var cols: Array<Int32> = []
    if let rawCols {
        cols = Array(UnsafeBufferPointer(start: rawCols, count: nnz))
        free(rawCols)
    }
    return (rows, cols)
}

// MARK: - Geometry3D: BEM.Space (Direct BEM & Shared Free-Field)

extension Geometry3D: BEM.Space {
    public typealias Element = Geometry3D.Triangle
    public typealias DirectOperator = BEM.DirectOperator3D
    public typealias IndirectOperator = BEM.IndirectOperator3D

    public static func makeDirectOperator(wavenumber: Complex128,
                                          boundaries: some Sequence<(Geometry3D.Triangle, BEM.BoundaryCondition)>,
                                          options: BEM.DirectOptions,
                                          gpuTolerance: Float64,
                                          on queue: (any MTL4CommandQueue)?,
                                          serializer: Metal4QueueSerializer?,
                                          with compiler: (any MTL4Compiler)?) throws -> BEM.DirectOperator3D {
        let beta = options.formulation.coupling(for: wavenumber)
        let (elements, params) = buildElements3D(wavenumber: wavenumber,
                                                 boundaries: boundaries,
                                                 normalOrientation: options.normalOrientation,
                                                 quadrature: options.quadrature,
                                                 beta: beta,
                                                 gpuTolerance: gpuTolerance)
        let n = elements.count
        var diag = Array<Complex128>(repeating: .zero, count: n)
        if n > 0 {
            var p = params
            elements.withUnsafeBufferPointer { elBuf in
                diag.withUnsafeMutableBufferPointer { dBuf in
                    dBuf.baseAddress.unsafelyUnwrapped.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                        psp_direct_bem_3d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &p, dPtr)
                    }
                }
            }
        }
        let gpu = buildGPUAccelerator3D(mode: .direct(beta: beta),
                                        elements: elements,
                                        diagonal: diag,
                                        params: params,
                                        gpuTolerance: gpuTolerance,
                                        on: queue,
                                        serializer: serializer,
                                        with: compiler)
        return BEM.DirectOperator3D(elements: elements,
                                    diagonal: diag,
                                    params: params,
                                    gpuStandalone: gpu.standalone,
                                    nearRowStarts: gpu.nearRows,
                                    nearColIndices: gpu.nearCols,
                                    metalEngine: gpu.engine)
    }

    public static func rebindDirectOperator(_ op: BEM.DirectOperator3D,
                                            wavenumber: Complex128,
                                            options: BEM.DirectOptions) -> BEM.DirectOperator3D {
        let beta = options.formulation.coupling(for: wavenumber)
        var elements = op.elements
        var params = op.params
        params.wavenumber = PSPDirectBEMComplex(re: wavenumber.real, im: wavenumber.imag)
        params.beta = PSPDirectBEMComplex(re: beta.real, im: beta.imag)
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
                        psp_direct_bem_3d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &params, dPtr)
                    }
                }
            }
            if let engine = op.metalEngine {
                engine.rebind(mode: .direct(beta: beta),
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
        return BEM.DirectOperator3D(elements: elements,
                                    diagonal: diag,
                                    params: params,
                                    gpuStandalone: op.gpuStandalone,
                                    nearRowStarts: nearRows,
                                    nearColIndices: nearCols,
                                    metalEngine: op.metalEngine)
    }

    public static func addDirectBoundaryRHS(operator op: BEM.DirectOperator3D,
                                            columns: Int,
                                            rhs: UnsafeMutablePointer<Complex128>, ld: Int) {
        let n = op.elements.count
        guard n > 0, columns > 0 else { return }
        op.elements.withUnsafeBufferPointer { elBuf in
            rhs.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ld * columns) { bPtr in
                var p = op.params
                psp_direct_bem_3d_add_bc_rhs(elBuf.baseAddress.unsafelyUnwrapped, n, &p, columns, bPtr, ld)
            }
        }
    }

    public static func assembleDirectPointSourceRHS(operator op: BEM.DirectOperator3D,
                                                    sources: Array<SIMD3<Float64>>,
                                                    rhs: UnsafeMutablePointer<Complex128>, ld: Int) {
        let n = op.elements.count
        let ns = sources.count
        guard n > 0, ns > 0 else { return }
        op.elements.withUnsafeBufferPointer { elBuf in
            sources.withUnsafeBufferPointer { sBuf in
                rhs.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ld * ns) { bPtr in
                    var p = op.params
                    psp_direct_bem_3d_incident_monopoles(elBuf.baseAddress.unsafelyUnwrapped, n, &p,
                                                         sBuf.baseAddress.unsafelyUnwrapped, ns, bPtr, ld)
                }
            }
        }
    }

    public static func assembleDirectPlaneWaveRHS(operator op: BEM.DirectOperator3D,
                                                  direction: SIMD3<Float64>,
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

    public static func assembleDirectIncidentRHS(operator op: BEM.DirectOperator3D,
                                                 rhs: UnsafeMutablePointer<Complex128>,
                                                 incident: (SIMD3<Float64>, SIMD3<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)) {
        let beta = Complex128(real: op.params.beta.re, imag: op.params.beta.im)
        for i in 0..<op.elements.count {
            let el = op.elements[i]
            let (pInc, dpdn) = incident(el.centroid, el.normal)
            rhs[i] = pInc + beta * dpdn
        }
    }

    public static func assembleDirectIncidentRHS(operator op: BEM.DirectOperator3D,
                                                 rhsCount: Int,
                                                 rhs: UnsafeMutablePointer<Complex128>, ld: Int,
                                                 incident: (Int, SIMD3<Float64>, SIMD3<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)) {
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

    public static func unpackDirectBoundarySolution(operator op: BEM.DirectOperator3D,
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

    public static func evaluateDirectScatteredField(operator op: BEM.DirectOperator3D,
                                                    columns: Int,
                                                    pressure: UnsafePointer<Complex128>, ldP: Int,
                                                    normalDerivative: UnsafePointer<Complex128>, ldQ: Int,
                                                    receivers: Array<SIMD3<Float64>>,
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
                            psp_direct_bem_3d_evaluate_field(elBuf.baseAddress.unsafelyUnwrapped, n, &p,
                                                             pPtr, ldP, qPtr, ldQ, columns,
                                                             rBuf.baseAddress.unsafelyUnwrapped, nr,
                                                             accumulate, oPtr, ldOut)
                        }
                    }
                }
            }
        }
    }

    public static func evaluatePointSourceField(wavenumber: Complex128,
                                                sources: Array<SIMD3<Float64>>,
                                                receivers: Array<SIMD3<Float64>>,
                                                output: UnsafeMutablePointer<Complex128>, ldOut: Int) {
        let ns = sources.count
        let nr = receivers.count
        guard ns > 0, nr > 0 else { return }
        let kC = PSPDirectBEMComplex(re: wavenumber.real, im: wavenumber.imag)
        sources.withUnsafeBufferPointer { sBuf in
            receivers.withUnsafeBufferPointer { rBuf in
                output.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldOut * ns) { oPtr in
                    psp_direct_bem_3d_monopole_field(kC,
                                                     sBuf.baseAddress.unsafelyUnwrapped, ns,
                                                     rBuf.baseAddress.unsafelyUnwrapped, nr,
                                                     oPtr, ldOut)
                }
            }
        }
    }

    public static func evaluatePlaneWaveField(wavenumber: Complex128,
                                              direction: SIMD3<Float64>,
                                              amplitude: Complex128,
                                              receivers: Array<SIMD3<Float64>>,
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

// MARK: - 3D Direct Convenience Initializers & Metal 4 Encoding

extension BEM.Direct where Space == Geometry3D {
    public init(wavenumber: Complex128,
                mesh: Geometry3D.Mesh,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.DirectOptions = .init(),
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
                options: BEM.DirectOptions = .init(),
                solver: Solver) throws {
        try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                      mesh: mesh,
                      condition: condition,
                      options: options,
                      solver: solver)
    }

    public init(wavenumber: Float64,
                meshes: some Sequence<(Geometry3D.Mesh, BEM.BoundaryCondition)>,
                options: BEM.DirectOptions = .init(),
                solver: Solver) throws {
        let pairs = meshes.flatMap { mesh, bc in mesh.triangles.map { ($0, bc) } }
        try self.init(wavenumber: wavenumber, boundaries: pairs, options: options, solver: solver)
    }

    public init(wavenumber: Float64,
                faces: some Sequence<(any Geometry3D.Face, BEM.BoundaryCondition)>,
                options: BEM.DirectOptions = .init(),
                solver: Solver) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: faces.lazy.map { (Geometry3D.Triangle($0.0), $0.1) },
                      options: options,
                      solver: solver)
    }

    public init(wavenumber: Float64,
                faces: some Sequence<any Geometry3D.Face>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.DirectOptions = .init(),
                solver: Solver) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: faces.lazy.map { (Geometry3D.Triangle($0), condition) },
                      options: options,
                      solver: solver)
    }

    public init(wavenumber: Float64,
                mesh: Geometry3D.Mesh,
                options: BEM.DirectOptions = .init(),
                solver: Solver,
                condition: (Int) -> BEM.BoundaryCondition) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: mesh.taggedTriangles.map { ($0.triangle, condition($0.tag)) },
                      options: options,
                      solver: solver)
    }

    public init(wavenumber: Float64,
                mesh: Geometry3D.TetrahedralMesh,
                options: BEM.DirectOptions = .init(formulation: .standard, normalOrientation: .outwardFromDomain),
                solver: Solver,
                condition: (Int) -> BEM.BoundaryCondition = { _ in .rigid }) throws {
        try self.init(wavenumber: wavenumber,
                      mesh: mesh.boundaryMesh,
                      options: options,
                      solver: solver,
                      condition: condition)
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
                                                psp_direct_bem_3d_matvec_near_csr(
                                                    elBuf.baseAddress.unsafelyUnwrapped,
                                                    dPtr, n, &p,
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

extension BEM.Direct where Space == Geometry3D, Solver == BEM.GMRES {
    public init(wavenumber: Float64,
                mesh: Geometry3D.Mesh,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, mesh: mesh, condition: condition, options: options, solver: .gmres)
    }

    public init(wavenumber: Float64,
                mesh: Geometry3D.Mesh,
                options: BEM.DirectOptions = .init(),
                condition: (Int) -> BEM.BoundaryCondition) throws {
        try self.init(wavenumber: wavenumber, mesh: mesh, options: options, solver: .gmres, condition: condition)
    }

    public init(wavenumber: Float64,
                mesh: Geometry3D.TetrahedralMesh,
                options: BEM.DirectOptions = .init(formulation: .standard, normalOrientation: .outwardFromDomain),
                condition: (Int) -> BEM.BoundaryCondition = { _ in .rigid }) throws {
        try self.init(wavenumber: wavenumber, mesh: mesh, options: options, solver: .gmres, condition: condition)
    }

    public init(wavenumber: Float64,
                meshes: some Sequence<(Geometry3D.Mesh, BEM.BoundaryCondition)>,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, meshes: meshes, options: options, solver: .gmres)
    }

    public init(wavenumber: Float64,
                faces: some Sequence<(any Geometry3D.Face, BEM.BoundaryCondition)>,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, faces: faces, options: options, solver: .gmres)
    }

    public init(wavenumber: Float64,
                faces: some Sequence<any Geometry3D.Face>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber, faces: faces, condition: condition, options: options, solver: .gmres)
    }
}

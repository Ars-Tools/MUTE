//
//  BEM+Solver.swift
//  MUTE — Unified Generic Solver Protocols & Implementations for BEM (`BEM.GMRES(ε)` & `BEM.LU`)
//
import Accelerate
import Foundation
import Metal
import Numerics

extension BEM {
    /// Explicit boundary condition prescribed on each boundary element.
    /// Convention: `q = ∂p/∂n` with `n` pointing outward from the acoustic domain `Ω`.
    public enum BoundaryCondition: Sendable, Hashable {
        /// Prescribed normal derivative q = ∂p/∂n (rigid wall: `.neumann(.zero)`).
        case neumann(Complex128)
        /// Prescribed surface pressure p (pressure-release / soft wall: `.dirichlet(.zero)`).
        case dirichlet(Complex128)
        /// Prescribed impedance / Robin relation: q = alpha * p + value.
        case robin(alpha: Complex128, value: Complex128)

        @inlinable
        public static var rigid: Self { .neumann(.zero) }

        @inlinable
        public static var soft: Self { .dirichlet(.zero) }

        /// Locally reacting absorbing / impedance wall with normalized admittance `β = ρc / Z`: `∂p/∂n = i k β p`.
        @inlinable
        public static func impedance(wavenumber k: Float64, admittance beta: Complex128 = 1) -> Self {
            .robin(alpha: Complex128(real: 0, imag: k) * beta, value: .zero)
        }

        /// Locally reacting absorbing / impedance wall for complex wavenumber `k = k_r + i k_i`: `∂p/∂n = i k β p`.
        @inlinable
        public static func impedance(wavenumber k: Complex128, admittance beta: Complex128 = 1) -> Self {
            .robin(alpha: Complex128(real: -k.imag, imag: k.real) * beta, value: .zero)
        }
    }

    /// Convention of input mesh element normals relative to the acoustic domain Ω.
    public enum NormalOrientation: Sendable, Hashable {
        /// Input normals point outward from the acoustic domain Ω
        /// (e.g. into room walls, or into an exterior scatterer).
        case outwardFromDomain
        /// Input normals point into the acoustic domain Ω
        /// (e.g. standard outward-facing CAD mesh of an obstacle in open space).
        /// Internally flips n -> -n.
        case intoDomain
    }

    /// Adaptive or fixed quadrature strategy for boundary layer integrals.
    public enum QuadratureRule: Sendable, Hashable {
        /// Tolerance-driven adaptive quadrature: derives per-element safe radii from singularity order,
        /// wave oscillation k*D, and fp32 cancellation bounds, and runs localized subdivision on near pairs.
        case adaptive(tolerance: Float64 = 1e-4, maxDepth: Int = 4)
        /// Fixed distance-ratio thresholds (for debugging or direct benchmarking).
        case fixed(nearRatio: Float64 = 1.5, farRatio: Float64 = 3.5)
    }

    /// Accelerate SparseGMRES algorithm variant.
    public enum GMRESVariant: Sendable, Hashable {
        case gmres
        case fgmres
        case dqgmres

        @usableFromInline
        var sparseVariant: SparseGMRESVariant_t {
            switch self {
            case .gmres:   return SparseVariantGMRES
            case .fgmres:  return SparseVariantFGMRES
            case .dqgmres: return SparseVariantDQGMRES
            }
        }
    }

    /// Unified error type for `BEM.Direct` and `BEM.Indirect`.
    public enum Error: Swift.Error, Sendable {
        case emptyBoundary
        case invalidWavenumber
        case invalidDirection
        case maxIterations
        case internalError
        case illConditioned
        case parameterError
        case singularMatrix
    }

    public typealias DirectError = Error

    /// Linear operator interface exposed by BEM formulations (`Direct`, `Indirect`) to any `BEM.SolverStrategy`.
    public protocol LinearOperator: Sendable {
        var count: Int { get }
        var diagonal: Array<Complex128> { get }

        /// Matrix-free Y = (accumulate ? Y : 0) + op(A) * X (column-major).
        func multiply(accumulate: Bool,
                      transpose: CBLAS_TRANSPOSE,
                      columns: Int,
                      x: UnsafePointer<Complex128>, ldX: Int,
                      y: UnsafeMutablePointer<Complex128>, ldY: Int)

        /// Assemble full column-major N x N dense matrix into `buffer` (only invoked by `BEM.LU`).
        func assembleDense(into buffer: UnsafeMutablePointer<Complex128>, ld: Int)
    }

    /// Prepared (factorized or operator-bound) solver ready to solve `A u = b` for arbitrary right-hand sides.
    public protocol PreparedSolver: Sendable {
        func solve(rhsCount: Int, rhs: Array<Complex128>) throws -> Array<Complex128>
        /// Solve `A u = b` with an optional warm-start initial guess `initialGuess` (column-major `n × rhsCount`).
        func solve(rhsCount: Int, rhs: Array<Complex128>, initialGuess: Array<Complex128>?) throws -> Array<Complex128>
    }

    /// Strategy protocol selecting how a BEM linear system `A u = b` is solved (`BEM.GMRES`, `BEM.LU`, etc.).
    public protocol SolverStrategy: Sendable {
        associatedtype Prepared: BEM.PreparedSolver

        /// GPU fp32 offload tolerance `ε`:
        /// - `0`: full CPU fp64 (no Metal allocation)
        /// - `0 < ε < .infinity`: adaptive Hybrid (CPU fp64 near-field + Metal fp32 far-field)
        /// - `.infinity`: full Metal fp32 off-diagonal (with CPU fp64 self diagonal)
        var gpuTolerance: Float64 { get }

        /// Optional caller-owned `MTL4CommandQueue` (defaults to `nil` -> `PSP`'s dedicated shared Compute queue).
        var metalCommandQueue: (any MTL4CommandQueue)? { get }

        /// Optional exclusive submission wrapper when injecting an external `MTL4CommandQueue`
        /// (e.g. `{ body in MUGE.Viewport.Metal4Context.withCommandQueue(for: device, body) }`).
        var metalQueueSerializer: Metal4QueueSerializer? { get }

        /// Optional transient `MTL4Compiler` used only during PSO setup (never retained at steady state).
        var metalCompiler: (any MTL4Compiler)? { get }

        /// Prepare solver from a BEM linear operator.
        func prepare<Op: BEM.LinearOperator>(operator op: Op) throws -> Prepared
    }

    // MARK: - Matrix-Free GMRES(ε) Solver

    /// Matrix-free Accelerate `SparseGMRES` solver parameterized by GPU offload tolerance `ε`:
    /// - `tolerance == 0` (`.cpu()`): full CPU fp64
    /// - `0 < tolerance < .infinity` (`.hybrid(tolerance:)`): adaptive CPU fp64 near + Metal 4 fp32 far
    /// - `tolerance == .infinity` (`.metal()`): full Metal 4 fp32 off-diagonal + fp64 self diagonal
    public struct GMRES: SolverStrategy, @unchecked Sendable, Hashable {
        public var tolerance: Float64
        public var variant: GMRESVariant
        public var restart: Int
        public var maxIterations: Int
        public var rtol: Float64
        public var atol: Float64
        public var useDiagonalPreconditioner: Bool
        public var metalCommandQueue: (any MTL4CommandQueue)?
        public var metalQueueSerializer: Metal4QueueSerializer?
        public var metalCompiler: (any MTL4Compiler)?

        @inlinable
        public var gpuTolerance: Float64 { tolerance }

        public init(tolerance: Float64 = 1e-4,
                    variant: GMRESVariant = .gmres,
                    restart: Int = 64,
                    maxIterations: Int = 500,
                    rtol: Float64 = 1e-6,
                    atol: Float64 = 1e-12,
                    useDiagonalPreconditioner: Bool = true,
                    on queue: (any MTL4CommandQueue)? = nil,
                    serializer: Metal4QueueSerializer? = nil,
                    with compiler: (any MTL4Compiler)? = nil) {
            self.tolerance = tolerance
            self.variant = variant
            self.restart = restart
            self.maxIterations = maxIterations
            self.rtol = rtol
            self.atol = atol
            self.useDiagonalPreconditioner = useDiagonalPreconditioner
            self.metalCommandQueue = queue
            self.metalQueueSerializer = serializer
            self.metalCompiler = compiler
        }

        public static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.tolerance == rhs.tolerance
                && lhs.variant == rhs.variant
                && lhs.restart == rhs.restart
                && lhs.maxIterations == rhs.maxIterations
                && lhs.rtol == rhs.rtol
                && lhs.atol == rhs.atol
                && lhs.useDiagonalPreconditioner == rhs.useDiagonalPreconditioner
                && lhs.metalCommandQueue.map(ObjectIdentifier.init) == rhs.metalCommandQueue.map(ObjectIdentifier.init)
                && lhs.metalCompiler.map(ObjectIdentifier.init) == rhs.metalCompiler.map(ObjectIdentifier.init)
        }

        public func hash(into hasher: inout Hasher) {
            hasher.combine(tolerance)
            hasher.combine(variant)
            hasher.combine(restart)
            hasher.combine(maxIterations)
            hasher.combine(rtol)
            hasher.combine(atol)
            hasher.combine(useDiagonalPreconditioner)
            hasher.combine(metalCommandQueue.map(ObjectIdentifier.init))
            hasher.combine(metalCompiler.map(ObjectIdentifier.init))
        }

        /// Full CPU fp64 (`tolerance = 0`).
        @inlinable
        public static func cpu(variant: GMRESVariant = .gmres,
                               restart: Int = 64,
                               maxIterations: Int = 500,
                               rtol: Float64 = 1e-6,
                               atol: Float64 = 1e-12,
                               useDiagonalPreconditioner: Bool = true) -> Self {
            .init(tolerance: 0,
                  variant: variant,
                  restart: restart,
                  maxIterations: maxIterations,
                  rtol: rtol,
                  atol: atol,
                  useDiagonalPreconditioner: useDiagonalPreconditioner)
        }

        /// Full Metal 4 fp32 off-diagonal (`tolerance = .infinity`).
        public static func metal(variant: GMRESVariant = .gmres,
                                 restart: Int = 64,
                                 maxIterations: Int = 500,
                                 rtol: Float64 = 1e-6,
                                 atol: Float64 = 1e-12,
                                 useDiagonalPreconditioner: Bool = true,
                                 on queue: (any MTL4CommandQueue)? = nil,
                                 serializer: Metal4QueueSerializer? = nil,
                                 with compiler: (any MTL4Compiler)? = nil) -> Self {
            .init(tolerance: .infinity,
                  variant: variant,
                  restart: restart,
                  maxIterations: maxIterations,
                  rtol: rtol,
                  atol: atol,
                  useDiagonalPreconditioner: useDiagonalPreconditioner,
                  on: queue,
                  serializer: serializer,
                  with: compiler)
        }

        /// Adaptive Hybrid CPU fp64 near-field + Metal 4 fp32 far-field (`0 < tolerance < .infinity`).
        public static func hybrid(tolerance: Float64 = 1e-4,
                                  variant: GMRESVariant = .gmres,
                                  restart: Int = 64,
                                  maxIterations: Int = 500,
                                  rtol: Float64 = 1e-6,
                                  atol: Float64 = 1e-12,
                                  useDiagonalPreconditioner: Bool = true,
                                  on queue: (any MTL4CommandQueue)? = nil,
                                  serializer: Metal4QueueSerializer? = nil,
                                  with compiler: (any MTL4Compiler)? = nil) -> Self {
            .init(tolerance: tolerance,
                  variant: variant,
                  restart: restart,
                  maxIterations: maxIterations,
                  rtol: rtol,
                  atol: atol,
                  useDiagonalPreconditioner: useDiagonalPreconditioner,
                  on: queue,
                  serializer: serializer,
                  with: compiler)
        }

        public struct Prepared: BEM.PreparedSolver {
            @usableFromInline let config: BEM.GMRES
            @usableFromInline let count: Int
            @usableFromInline let inverseDiagonal: Array<Complex128>
            @usableFromInline let applyMultiply: @Sendable (Bool, CBLAS_TRANSPOSE, Int, UnsafePointer<Complex128>, Int, UnsafeMutablePointer<Complex128>, Int) -> Void

            public func solve(rhsCount: Int, rhs: Array<Complex128>) throws -> Array<Complex128> {
                try solveInternal(rhsCount: rhsCount, rhs: rhs, rtolOverride: config.rtol, atolOverride: config.atol)
            }

            public func solve(rhsCount: Int,
                              rhs: Array<Complex128>,
                              initialGuess: Array<Complex128>?) throws -> Array<Complex128> {
                guard let x0 = initialGuess, x0.count == count * rhsCount, rhsCount > 0, count > 0 else {
                    return try solve(rhsCount: rhsCount, rhs: rhs)
                }
                let n = count
                var ax0 = Array<Complex128>(repeating: .zero, count: n * rhsCount)
                x0.withUnsafeBufferPointer { xBuf in
                    ax0.withUnsafeMutableBufferPointer { yBuf in
                        applyMultiply(false, CblasNoTrans, rhsCount,
                                      xBuf.baseAddress.unsafelyUnwrapped, n,
                                      yBuf.baseAddress.unsafelyUnwrapped, n)
                    }
                }
                var r0 = Array<Complex128>(repeating: .zero, count: n * rhsCount)
                var maxB2: Float64 = 0
                var maxR2: Float64 = 0
                for c in 0..<rhsCount {
                    var b2: Float64 = 0
                    var r2: Float64 = 0
                    let base = c * n
                    for i in 0..<n {
                        let bi = rhs[base + i]
                        let ri = bi - ax0[base + i]
                        r0[base + i] = ri
                        b2 += bi.magnitudeSquared
                        r2 += ri.magnitudeSquared
                    }
                    if b2 > maxB2 { maxB2 = b2 }
                    if r2 > maxR2 { maxR2 = r2 }
                }
                let normB = maxB2.squareRoot()
                let normR0 = maxR2.squareRoot()
                let targetTol = max(config.atol, config.rtol * normB)
                if normR0 <= targetTol {
                    return x0
                }
                let effRtol = min(0.5, max(config.rtol, targetTol / max(normR0, 1e-30)))
                let dx = try solveInternal(rhsCount: rhsCount, rhs: r0, rtolOverride: effRtol, atolOverride: targetTol)
                var out = x0
                for i in 0..<out.count {
                    out[i] = out[i] + dx[i]
                }
                return out
            }

            private func solveInternal(rhsCount: Int,
                                       rhs: Array<Complex128>,
                                       rtolOverride: Float64,
                                       atolOverride: Float64) throws -> Array<Complex128> {
                let n = count
                precondition(rhs.count == n * rhsCount)
                var unknowns = Array<Complex128>(repeating: .zero, count: n * rhsCount)

                let gmresOptions = SparseGMRESOptions(
                    reportError: nil,
                    variant: config.variant.sparseVariant,
                    nvec: Int32(max(1, min(config.restart, n))),
                    maxIterations: Int32(max(1, config.maxIterations)),
                    atol: atolOverride,
                    rtol: rtolOverride,
                    reportStatus: nil
                )
                let method = SparseGMRES(gmresOptions)
                let mul = self.applyMultiply

                let applyOperator: (Bool, CBLAS_TRANSPOSE, DenseMatrix_Complex_Double, DenseMatrix_Complex_Double) -> Void = {
                    accumulate, trans, X, Y in
                    mul(accumulate,
                        trans,
                        Int(X.columnCount),
                        UnsafePointer<Complex128>(X.data), Int(X.columnStride),
                        UnsafeMutablePointer<Complex128>(Y.data), Int(Y.columnStride))
                }

                let status: SparseIterativeStatus_t = rhs.withUnsafeBufferPointer { bBuf in
                    unknowns.withUnsafeMutableBufferPointer { xBuf in
                        let B = DenseMatrix_Complex_Double(rows: n,
                                                           cols: rhsCount,
                                                           attributes: .init(),
                                                           data: bBuf.baseAddress.unsafelyUnwrapped,
                                                           leading: n)
                        let X = DenseMatrix_Complex_Double(rows: n,
                                                           cols: rhsCount,
                                                           attributes: .init(),
                                                           data: xBuf.baseAddress.unsafelyUnwrapped,
                                                           leading: n)
                        if config.useDiagonalPreconditioner {
                            return inverseDiagonal.withUnsafeBufferPointer { invBuf in
                                var ctx = BEMJacobiContext(count: n,
                                                           invDiag: invBuf.baseAddress.unsafelyUnwrapped)
                                return withUnsafeMutablePointer(to: &ctx) { ctxPtr in
                                    let precond = SparseOpaquePreconditioner_Complex_Double(
                                        type: SparsePreconditionerUser,
                                        mem: UnsafeMutableRawPointer(ctxPtr),
                                        apply: applyBEMJacobiPreconditioner
                                    )
                                    return SparseSolve(method, applyOperator, B, X, precond)
                                }
                            }
                        } else {
                            return SparseSolve(method, applyOperator, B, X)
                        }
                    }
                }

                switch status {
                case SparseIterativeConverged:
                    return unknowns
                case SparseIterativeMaxIterations:
                    throw BEM.Error.maxIterations
                case SparseIterativeInternalError:
                    throw BEM.Error.internalError
                case SparseIterativeIllConditioned:
                    throw BEM.Error.illConditioned
                case SparseIterativeParameterError:
                    throw BEM.Error.parameterError
                default:
                    throw BEM.Error.internalError
                }
            }
        }

        public func prepare<Op: BEM.LinearOperator>(operator op: Op) throws -> Prepared {
            let invDiag = op.diagonal.map { d -> Complex128 in
                let m2 = d.magnitudeSquared
                return m2 > 1e-30 ? d.conj / m2 : 1
            }
            // Never retain transient MTL4Compiler (or redundant queue/serializer refs) at steady state.
            var sanitized = self
            sanitized.metalCompiler = nil
            sanitized.metalCommandQueue = nil
            sanitized.metalQueueSerializer = nil
            return Prepared(config: sanitized,
                            count: op.count,
                            inverseDiagonal: invDiag,
                            applyMultiply: { accumulate, trans, cols, x, ldX, y, ldY in
                                op.multiply(accumulate: accumulate,
                                            transpose: trans,
                                            columns: cols,
                                            x: x, ldX: ldX,
                                            y: y, ldY: ldY)
                            })
        }
    }

    // MARK: - Dense CPU LAPACK LU Solver (Accelerate AMX fp64)

    /// Dense CPU fp64 LU direct solver backed by Accelerate LAPACK (`zgetrf_` / `zgetrs_` via AMX).
    /// Best suited for small-to-medium meshes (N ≲ 2,000–4,000) or multi-RHS sweeps where O(N³)
    /// factorization is amortized over many excitations.
    public struct LU: SolverStrategy, Hashable {
        public var workingFile: URL?

        @inlinable
        public var gpuTolerance: Float64 { 0 }

        @inlinable
        public var metalCommandQueue: (any MTL4CommandQueue)? { nil }

        @inlinable
        public var metalQueueSerializer: Metal4QueueSerializer? { nil }

        @inlinable
        public var metalCompiler: (any MTL4Compiler)? { nil }

        @inlinable
        public init(workingOn url: URL? = nil) {
            self.workingFile = url
        }

        public struct Prepared: BEM.PreparedSolver {
            @usableFromInline let solver: PSP.Solver.LU

            public func solve(rhsCount: Int, rhs: Array<Complex128>) throws -> Array<Complex128> {
                let n = solver.count
                precondition(rhs.count == n * rhsCount)
                return try rhs.withUnsafeBufferPointer { bBuf in
                    try solver.solve(nrhs: rhsCount, ld: n, B: bBuf.baseAddress.unsafelyUnwrapped, ld: n)
                }
            }
        }

        public func prepare<Op: BEM.LinearOperator>(operator op: Op) throws -> Prepared {
            do {
                let lu = try PSP.Solver.LU(count: op.count, working: workingFile) { buffer, ld in
                    op.assembleDense(into: buffer.baseAddress.unsafelyUnwrapped, ld: ld)
                }
                return Prepared(solver: lu)
            } catch {
                throw BEM.Error.singularMatrix
            }
        }
    }
}

// MARK: - Default PreparedSolver Warm-Start & Static Member Syntax Sugar (SE-0299)

extension BEM.PreparedSolver {
    @inlinable
    public func solve(rhsCount: Int,
                      rhs: Array<Complex128>,
                      initialGuess: Array<Complex128>?) throws -> Array<Complex128> {
        try solve(rhsCount: rhsCount, rhs: rhs)
    }
}

extension BEM.SolverStrategy where Self == BEM.GMRES {
    /// Default matrix-free GMRES with adaptive Hybrid CPU/Metal evaluation (`tolerance = 1e-4`).
    @inlinable
    public static var gmres: BEM.GMRES { .hybrid() }

    /// Matrix-free GMRES parameterized by GPU offload tolerance `ε`
    /// (`0` = full CPU fp64, `(0, .infinity)` = hybrid, `.infinity` = full Metal 4 fp32).
    /// Pass `on queue:` + optional `serializer:` and transient `with compiler:`.
    public static func gmres(tolerance: Float64 = 1e-4,
                             variant: BEM.GMRESVariant = .gmres,
                             restart: Int = 64,
                             maxIterations: Int = 500,
                             rtol: Float64 = 1e-6,
                             atol: Float64 = 1e-12,
                             useDiagonalPreconditioner: Bool = true,
                             on queue: (any MTL4CommandQueue)? = nil,
                             serializer: Metal4QueueSerializer? = nil,
                             with compiler: (any MTL4Compiler)? = nil) -> BEM.GMRES {
        .init(tolerance: tolerance,
              variant: variant,
              restart: restart,
              maxIterations: maxIterations,
              rtol: rtol,
              atol: atol,
              useDiagonalPreconditioner: useDiagonalPreconditioner,
              on: queue,
              serializer: serializer,
              with: compiler)
    }

    /// Matrix-free GMRES on CPU fp64 only (`tolerance = 0`).
    @inlinable
    public static var gmresCPU: BEM.GMRES { .cpu() }

    /// Matrix-free GMRES on CPU fp64 only (`tolerance = 0`) with custom parameters.
    @inlinable
    public static func cpu(variant: BEM.GMRESVariant = .gmres,
                           restart: Int = 64,
                           maxIterations: Int = 500,
                           rtol: Float64 = 1e-6,
                           atol: Float64 = 1e-12,
                           useDiagonalPreconditioner: Bool = true) -> BEM.GMRES {
        BEM.GMRES.cpu(variant: variant,
                      restart: restart,
                      maxIterations: maxIterations,
                      rtol: rtol,
                      atol: atol,
                      useDiagonalPreconditioner: useDiagonalPreconditioner)
    }

    /// Adaptive Hybrid CPU fp64 near + Metal 4 fp32 far (`0 < tolerance < .infinity`).
    @inlinable
    public static func hybrid(tolerance: Float64 = 1e-4,
                              variant: BEM.GMRESVariant = .gmres,
                              restart: Int = 64,
                              maxIterations: Int = 500,
                              rtol: Float64 = 1e-6,
                              atol: Float64 = 1e-12,
                              useDiagonalPreconditioner: Bool = true,
                              on queue: (any MTL4CommandQueue)? = nil,
                              serializer: Metal4QueueSerializer? = nil,
                              with compiler: (any MTL4Compiler)? = nil) -> BEM.GMRES {
        BEM.GMRES.hybrid(tolerance: tolerance,
                         variant: variant,
                         restart: restart,
                         maxIterations: maxIterations,
                         rtol: rtol,
                         atol: atol,
                         useDiagonalPreconditioner: useDiagonalPreconditioner,
                         on: queue,
                         serializer: serializer,
                         with: compiler)
    }

    /// Matrix-free GMRES on Metal 4 fp32 off-diagonal (`tolerance = .infinity`).
    @inlinable
    public static var gmresMetal: BEM.GMRES { .metal() }

    /// Matrix-free GMRES on Metal 4 fp32 off-diagonal (`tolerance = .infinity`) with custom parameters.
    @inlinable
    public static func metal(variant: BEM.GMRESVariant = .gmres,
                             restart: Int = 64,
                             maxIterations: Int = 500,
                             rtol: Float64 = 1e-6,
                             atol: Float64 = 1e-12,
                             useDiagonalPreconditioner: Bool = true,
                             on queue: (any MTL4CommandQueue)? = nil,
                             serializer: Metal4QueueSerializer? = nil,
                             with compiler: (any MTL4Compiler)? = nil) -> BEM.GMRES {
        BEM.GMRES.metal(variant: variant,
                        restart: restart,
                        maxIterations: maxIterations,
                        rtol: rtol,
                        atol: atol,
                        useDiagonalPreconditioner: useDiagonalPreconditioner,
                        on: queue,
                        serializer: serializer,
                        with: compiler)
    }
}

extension BEM.SolverStrategy where Self == BEM.LU {
    /// Dense CPU fp64 LAPACK LU direct solver (Accelerate AMX).
    @inlinable
    public static var lu: BEM.LU { .init() }

    /// Dense CPU fp64 LAPACK LU direct solver with optional mmap backing file.
    @inlinable
    public static func lu(workingOn url: URL?) -> BEM.LU { .init(workingOn: url) }
}

// MARK: - C-Convention Jacobi Preconditioner Callback

private struct BEMJacobiContext {
    let count: Int
    let invDiag: UnsafePointer<Complex128>
}

private func applyBEMJacobiPreconditioner(_ mem: UnsafeMutableRawPointer,
                                          _ trans: CBLAS_TRANSPOSE,
                                          _ X: DenseMatrix_Complex_Double,
                                          _ Y: DenseMatrix_Complex_Double) {
    let ctx = mem.assumingMemoryBound(to: BEMJacobiContext.self).pointee
    let rows = Int(X.rowCount)
    let cols = Int(X.columnCount)
    let ldX = Int(X.columnStride)
    let ldY = Int(Y.columnStride)
    let xPtr = UnsafePointer<Complex128>(X.data)
    let yPtr = UnsafeMutablePointer<Complex128>(Y.data)
    let conj = (trans == CblasConjTrans)

    for c in 0..<cols {
        let xCol = xPtr.advanced(by: c * ldX)
        let yCol = yPtr.advanced(by: c * ldY)
        if conj {
            for r in 0..<rows {
                yCol[r] = ctx.invDiag[r].conj * xCol[r]
            }
        } else {
            for r in 0..<rows {
                yCol[r] = ctx.invDiag[r] * xCol[r]
            }
        }
    }
}

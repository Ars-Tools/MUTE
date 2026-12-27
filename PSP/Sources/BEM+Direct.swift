//
//  BEM+Direct.swift
//  MUTE — Generic Direct Helmholtz BEM (`BEM.Direct<Space, Solver>`)
//
import Accelerate
import Foundation
import Metal
import Numerics

extension BEM {
    /// Boundary integral equation formulation for Direct BEM.
    public enum Formulation: Sendable, Hashable {
        /// Standard Kirchhoff-Helmholtz Direct BIE (β = 0).
        case standard
        /// Burton-Miller Combined Field BIE (β = -i / k).
        /// Eliminates exterior irregular frequencies and yields a second-kind
        /// Fredholm system for both Neumann and Dirichlet boundary conditions.
        case burtonMiller
        /// Combined BIE with explicit coupling constant β.
        case combined(beta: Complex128)

        @inlinable
        public func coupling(for wavenumber: Float64) -> Complex128 {
            coupling(for: Complex128(real: wavenumber, imag: 0))
        }

        @inlinable
        public func coupling(for wavenumber: Complex128) -> Complex128 {
            switch self {
            case .standard:
                return .zero
            case .burtonMiller:
                return Complex128(real: 0, imag: -1.0) / wavenumber
            case .combined(let beta):
                return beta
            }
        }
    }

    /// Physical & quadrature options for `BEM.Direct<Space, Solver>` (solver strategy is passed separately as a generic).
    public struct DirectOptions: Sendable, Hashable {
        public var formulation: Formulation
        public var normalOrientation: NormalOrientation
        public var quadrature: QuadratureRule

        @inlinable
        public init(formulation: Formulation = .burtonMiller,
                    normalOrientation: NormalOrientation = .outwardFromDomain,
                    quadrature: QuadratureRule = .adaptive(tolerance: 1e-4, maxDepth: 4)) {
            self.formulation = formulation
            self.normalOrientation = normalOrientation
            self.quadrature = quadrature
        }
    }

    /// Physical & quadrature options for `BEM.Indirect<Space, Solver>`.
    public enum IndirectFormulation: Sendable, Hashable {
        /// Single-layer potential `p_scat = V σ`.
        /// Second-kind for closed rigid scatterers; supports zero-thickness open soft screens.
        case singleLayer
        /// Double-layer potential `p_scat = K μ`.
        /// Supports zero-thickness open rigid screens (`H μ = -∂p_inc/∂n`); second-kind for closed soft scatterers.
        case doubleLayer
        /// Brakhage-Werner / Combined layer potential `p_scat = (K + i k V) φ`.
        /// Uniquely solvable at all frequencies `k > 0` for closed scatterers (Dirichlet, Neumann, Robin).
        case combined
        /// Combined layer potential with explicit single-layer weight `η`: `p_scat = (K + η V) φ`.
        case combinedWith(eta: Complex128)

        @inlinable
        public func coefficients(for wavenumber: Float64) -> (cV: Complex128, cK: Complex128) {
            coefficients(for: Complex128(real: wavenumber, imag: 0))
        }

        @inlinable
        public func coefficients(for wavenumber: Complex128) -> (cV: Complex128, cK: Complex128) {
            switch self {
            case .singleLayer:
                return (1, .zero)
            case .doubleLayer:
                return (.zero, 1)
            case .combined:
                // i * k = (-k.imag, k.real)
                return (Complex128(real: -wavenumber.imag, imag: wavenumber.real), 1)
            case .combinedWith(let eta):
                return (eta, 1)
            }
        }
    }

    public struct IndirectOptions: Sendable, Hashable {
        public var formulation: IndirectFormulation
        public var normalOrientation: NormalOrientation
        public var quadrature: QuadratureRule

        @inlinable
        public init(formulation: IndirectFormulation = .combined,
                    normalOrientation: NormalOrientation = .outwardFromDomain,
                    quadrature: QuadratureRule = .adaptive(tolerance: 1e-4, maxDepth: 4)) {
            self.formulation = formulation
            self.normalOrientation = normalOrientation
            self.quadrature = quadrature
        }
    }

    /// Method-local spatial protocol for BEM. `Geometry2D` / `Geometry3D` conform without polluting `Geometry`.
    public protocol Space: Geometry {
        associatedtype Element: Sendable
        associatedtype DirectOperator: BEM.LinearOperator
        associatedtype IndirectOperator: BEM.LinearOperator

        // MARK: Direct Operator & Assembly
        static func makeDirectOperator(wavenumber: Complex128,
                                       boundaries: some Sequence<(Element, BoundaryCondition)>,
                                       options: DirectOptions,
                                       gpuTolerance: Float64,
                                       on queue: (any MTL4CommandQueue)?,
                                       serializer: Metal4QueueSerializer?,
                                       with compiler: (any MTL4Compiler)?) throws -> DirectOperator

        /// Rebind an existing Direct operator to a new complex wavenumber `k`, reusing mesh geometry and GPU buffers.
        static func rebindDirectOperator(_ op: DirectOperator,
                                         wavenumber: Complex128,
                                         options: DirectOptions) -> DirectOperator

        static func addDirectBoundaryRHS(operator op: DirectOperator,
                                         columns: Int,
                                         rhs: UnsafeMutablePointer<Complex128>, ld: Int)

        static func assembleDirectPointSourceRHS(operator op: DirectOperator,
                                                 sources: Array<Vector>,
                                                 rhs: UnsafeMutablePointer<Complex128>, ld: Int)

        static func assembleDirectPlaneWaveRHS(operator op: DirectOperator,
                                               direction: Vector,
                                               amplitude: Complex128,
                                               rhs: UnsafeMutablePointer<Complex128>) throws

        static func assembleDirectIncidentRHS(operator op: DirectOperator,
                                              rhs: UnsafeMutablePointer<Complex128>,
                                              incident: (Vector, Vector) -> (pressure: Complex128, normalDerivative: Complex128))

        static func assembleDirectIncidentRHS(operator op: DirectOperator,
                                              rhsCount: Int,
                                              rhs: UnsafeMutablePointer<Complex128>, ld: Int,
                                              incident: (Int, Vector, Vector) -> (pressure: Complex128, normalDerivative: Complex128))

        static func unpackDirectBoundarySolution(operator op: DirectOperator,
                                                 columns: Int,
                                                 unknowns: UnsafePointer<Complex128>, ldU: Int,
                                                 pressure: UnsafeMutablePointer<Complex128>, ldP: Int,
                                                 normalDerivative: UnsafeMutablePointer<Complex128>, ldQ: Int)

        static func evaluateDirectScatteredField(operator op: DirectOperator,
                                                 columns: Int,
                                                 pressure: UnsafePointer<Complex128>, ldP: Int,
                                                 normalDerivative: UnsafePointer<Complex128>, ldQ: Int,
                                                 receivers: Array<Vector>,
                                                 accumulate: Bool,
                                                 output: UnsafeMutablePointer<Complex128>, ldOut: Int)

        // MARK: Indirect Operator & Assembly
        static func makeIndirectOperator(wavenumber: Complex128,
                                         boundaries: some Sequence<(Element, BoundaryCondition)>,
                                         options: IndirectOptions,
                                         gpuTolerance: Float64,
                                         on queue: (any MTL4CommandQueue)?,
                                         serializer: Metal4QueueSerializer?,
                                         with compiler: (any MTL4Compiler)?) throws -> IndirectOperator

        /// Rebind an existing Indirect operator to a new complex wavenumber `k`, reusing mesh geometry and GPU buffers.
        static func rebindIndirectOperator(_ op: IndirectOperator,
                                           wavenumber: Complex128,
                                           options: IndirectOptions) -> IndirectOperator

        static func assembleIndirectPointSourceRHS(operator op: IndirectOperator,
                                                   sources: Array<Vector>,
                                                   rhs: UnsafeMutablePointer<Complex128>, ld: Int)

        static func assembleIndirectPlaneWaveRHS(operator op: IndirectOperator,
                                                 direction: Vector,
                                                 amplitude: Complex128,
                                                 rhs: UnsafeMutablePointer<Complex128>) throws

        static func assembleIndirectIncidentRHS(operator op: IndirectOperator,
                                                rhs: UnsafeMutablePointer<Complex128>,
                                                incident: (Vector, Vector) -> (pressure: Complex128, normalDerivative: Complex128))

        static func assembleIndirectIncidentRHS(operator op: IndirectOperator,
                                                rhsCount: Int,
                                                rhs: UnsafeMutablePointer<Complex128>, ld: Int,
                                                incident: (Int, Vector, Vector) -> (pressure: Complex128, normalDerivative: Complex128))

        static func assembleIndirectBoundaryOnlyRHS(operator op: IndirectOperator,
                                                    rhs: UnsafeMutablePointer<Complex128>)

        static func evaluateIndirectScatteredField(operator op: IndirectOperator,
                                                   columns: Int,
                                                   density: UnsafePointer<Complex128>, ldD: Int,
                                                   receivers: Array<Vector>,
                                                   accumulate: Bool,
                                                   output: UnsafeMutablePointer<Complex128>, ldOut: Int)

        // MARK: Shared Free-Field Evaluations
        static func evaluatePointSourceField(wavenumber: Complex128,
                                             sources: Array<Vector>,
                                             receivers: Array<Vector>,
                                             output: UnsafeMutablePointer<Complex128>, ldOut: Int)

        static func evaluatePlaneWaveField(wavenumber: Complex128,
                                           direction: Vector,
                                           amplitude: Complex128,
                                           receivers: Array<Vector>,
                                           output: UnsafeMutablePointer<Complex128>) throws
    }

    /// Direct Helmholtz BEM solver generic over both spatial geometry (`Geometry2D` / `Geometry3D`)
    /// and linear solver strategy (`BEM.GMRES`, `BEM.LU`, or custom `BEM.SolverStrategy`).
    public struct Direct<Space: BEM.Space, Solver: BEM.SolverStrategy>: Sendable {
        public struct Solution: Sendable {
            public let elementCount: Int
            public let rhsCount: Int
            /// Column-major boundary surface pressure p (elementCount x rhsCount).
            public let pressure: Array<Complex128>
            /// Column-major boundary normal derivative q = ∂p/∂n (elementCount x rhsCount).
            public let normalDerivative: Array<Complex128>
        }

        public let wavenumber: Complex128
        public let options: DirectOptions
        @usableFromInline let linearOperator: Space.DirectOperator
        @usableFromInline let preparedSolver: Solver.Prepared

        public var elementCount: Int {
            linearOperator.count
        }

        @usableFromInline
        static func validateWavenumber(_ k: Complex128) throws {
            guard k.real.isFinite, k.imag.isFinite,
                  k.real >= 0, k.imag >= 0,
                  k.magnitudeSquared > 0 else {
                throw BEM.Error.invalidWavenumber
            }
        }

        /// Primary complex-wavenumber initializer supporting Laplace-shifted CQ-BEM (`k = k_r + i k_i`, `k_r >= 0`, `k_i >= 0`, `|k| > 0`).
        public init(wavenumber: Complex128,
                    boundaries: some Sequence<(Space.Element, BoundaryCondition)>,
                    options: DirectOptions = .init(),
                    solver: Solver) throws {
            try Self.validateWavenumber(wavenumber)
            let op = try Space.makeDirectOperator(wavenumber: wavenumber,
                                                  boundaries: boundaries,
                                                  options: options,
                                                  gpuTolerance: solver.gpuTolerance,
                                                  on: solver.metalCommandQueue,
                                                  serializer: solver.metalQueueSerializer,
                                                  with: solver.metalCompiler)
            guard op.count > 0 else {
                throw BEM.Error.emptyBoundary
            }
            self.wavenumber = wavenumber
            self.options = options
            self.linearOperator = op
            self.preparedSolver = try solver.prepare(operator: op)
        }

        public init(wavenumber: Complex128,
                    boundaries: some Sequence<Space.Element>,
                    condition: BoundaryCondition = .rigid,
                    options: DirectOptions = .init(),
                    solver: Solver) throws {
            try self.init(wavenumber: wavenumber,
                          boundaries: boundaries.lazy.map { ($0, condition) },
                          options: options,
                          solver: solver)
        }

        public init(wavenumber: Float64,
                    boundaries: some Sequence<(Space.Element, BoundaryCondition)>,
                    options: DirectOptions = .init(),
                    solver: Solver) throws {
            try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                          boundaries: boundaries,
                          options: options,
                          solver: solver)
        }

        public init(wavenumber: Float64,
                    boundaries: some Sequence<Space.Element>,
                    condition: BoundaryCondition = .rigid,
                    options: DirectOptions = .init(),
                    solver: Solver) throws {
            try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                          boundaries: boundaries,
                          condition: condition,
                          options: options,
                          solver: solver)
        }

        /// Rebind this Direct BEM solver to a new complex wavenumber `k` while reusing element geometry and GPU buffers.
        public func rebind(wavenumber newK: Complex128, solver: Solver) throws -> Self {
            try Self.validateWavenumber(newK)
            let newOp = Space.rebindDirectOperator(linearOperator, wavenumber: newK, options: options)
            let newPrepared = try solver.prepare(operator: newOp)
            return Self(wavenumber: newK, options: options, linearOperator: newOp, preparedSolver: newPrepared)
        }

        public func rebind(wavenumber newK: Float64, solver: Solver) throws -> Self {
            try rebind(wavenumber: Complex128(real: newK, imag: 0), solver: solver)
        }

        @usableFromInline
        init(wavenumber: Complex128,
             options: DirectOptions,
             linearOperator: Space.DirectOperator,
             preparedSolver: Solver.Prepared) {
            self.wavenumber = wavenumber
            self.options = options
            self.linearOperator = linearOperator
            self.preparedSolver = preparedSolver
        }
    }

    public typealias Direct2D<Solver: BEM.SolverStrategy> = Direct<Geometry2D, Solver>
    public typealias Direct3D<Solver: BEM.SolverStrategy> = Direct<Geometry3D, Solver>
}

// MARK: - Default GMRES Convenience Initializers

extension BEM.Direct where Solver == BEM.GMRES {
    public init(wavenumber: Complex128,
                boundaries: some Sequence<(Space.Element, BEM.BoundaryCondition)>,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: boundaries,
                      options: options,
                      solver: .gmres)
    }

    public init(wavenumber: Complex128,
                boundaries: some Sequence<Space.Element>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: boundaries,
                      condition: condition,
                      options: options,
                      solver: .gmres)
    }

    public init(wavenumber: Float64,
                boundaries: some Sequence<(Space.Element, BEM.BoundaryCondition)>,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                      boundaries: boundaries,
                      options: options,
                      solver: .gmres)
    }

    public init(wavenumber: Float64,
                boundaries: some Sequence<Space.Element>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.DirectOptions = .init()) throws {
        try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                      boundaries: boundaries,
                      condition: condition,
                      options: options,
                      solver: .gmres)
    }
}

// MARK: - Direct BEM Solve & Evaluate

extension BEM.Direct {
    /// Apply the matrix-free BEM operator y = A x (useful for residual verification).
    public func multiply(_ x: Array<Complex128>) -> Array<Complex128> {
        let n = elementCount
        precondition(x.count == n)
        return Array<Complex128>(unsafeUninitializedCapacity: n) { out, initialized in
            x.withUnsafeBufferPointer { xBuf in
                linearOperator.multiply(accumulate: false,
                                        transpose: CblasNoTrans,
                                        columns: 1,
                                        x: xBuf.baseAddress.unsafelyUnwrapped, ldX: n,
                                        y: out.baseAddress.unsafelyUnwrapped, ldY: n)
            }
            initialized = n
        }
    }

    @usableFromInline
    func solveAndUnpack(rhsCount: Int,
                        rhs: Array<Complex128>,
                        initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        let unknowns = try preparedSolver.solve(rhsCount: rhsCount, rhs: rhs, initialGuess: initialGuess)
        var pressure = Array<Complex128>(repeating: .zero, count: n * rhsCount)
        var normalDerivative = Array<Complex128>(repeating: .zero, count: n * rhsCount)
        unknowns.withUnsafeBufferPointer { uBuf in
            pressure.withUnsafeMutableBufferPointer { pBuf in
                normalDerivative.withUnsafeMutableBufferPointer { qBuf in
                    Space.unpackDirectBoundarySolution(operator: linearOperator,
                                                       columns: rhsCount,
                                                       unknowns: uBuf.baseAddress.unsafelyUnwrapped, ldU: n,
                                                       pressure: pBuf.baseAddress.unsafelyUnwrapped, ldP: n,
                                                       normalDerivative: qBuf.baseAddress.unsafelyUnwrapped, ldQ: n)
                }
            }
        }
        return Solution(elementCount: n,
                        rhsCount: rhsCount,
                        pressure: pressure,
                        normalDerivative: normalDerivative)
    }

    /// Solve boundary unknowns for monopole point sources in Ω.
    public func solve(sources: Array<Space.Vector>,
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        guard !sources.isEmpty else {
            return Solution(elementCount: n, rhsCount: 0, pressure: [], normalDerivative: [])
        }
        let ns = sources.count
        var rhs = Array<Complex128>(repeating: .zero, count: n * ns)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            let ptr = bBuf.baseAddress.unsafelyUnwrapped
            Space.assembleDirectPointSourceRHS(operator: linearOperator, sources: sources, rhs: ptr, ld: n)
            Space.addDirectBoundaryRHS(operator: linearOperator, columns: ns, rhs: ptr, ld: n)
        }
        return try solveAndUnpack(rhsCount: ns, rhs: rhs, initialGuess: initialGuess)
    }

    /// Solve boundary unknowns for an incident plane wave `p_inc(x) = amplitude * exp(i k (direction · x))`.
    public func solve(planeWaveDirection direction: Space.Vector,
                      amplitude: Complex128 = 1,
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        var rhs = Array<Complex128>(repeating: .zero, count: n)
        try rhs.withUnsafeMutableBufferPointer { bBuf in
            let ptr = bBuf.baseAddress.unsafelyUnwrapped
            try Space.assembleDirectPlaneWaveRHS(operator: linearOperator,
                                                 direction: direction,
                                                 amplitude: amplitude,
                                                 rhs: ptr)
            Space.addDirectBoundaryRHS(operator: linearOperator, columns: 1, rhs: ptr, ld: n)
        }
        return try solveAndUnpack(rhsCount: 1, rhs: rhs, initialGuess: initialGuess)
    }

    /// Solve boundary unknowns for an arbitrary incident field `(pressure, ∂p/∂n)`.
    public func solve(incident: (Space.Vector, Space.Vector) -> (pressure: Complex128, normalDerivative: Complex128),
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        var rhs = Array<Complex128>(repeating: .zero, count: n)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            let ptr = bBuf.baseAddress.unsafelyUnwrapped
            Space.assembleDirectIncidentRHS(operator: linearOperator, rhs: ptr, incident: incident)
            Space.addDirectBoundaryRHS(operator: linearOperator, columns: 1, rhs: ptr, ld: n)
        }
        return try solveAndUnpack(rhsCount: 1, rhs: rhs, initialGuess: initialGuess)
    }

    /// Batch solve boundary unknowns for `rhsCount` arbitrary incident fields `(col, position, normal) -> (pressure, ∂p/∂n)`.
    public func solve(rhsCount: Int,
                      incident: (Int, Space.Vector, Space.Vector) -> (pressure: Complex128, normalDerivative: Complex128),
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        guard rhsCount > 0 else {
            return Solution(elementCount: n, rhsCount: 0, pressure: [], normalDerivative: [])
        }
        var rhs = Array<Complex128>(repeating: .zero, count: n * rhsCount)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            let ptr = bBuf.baseAddress.unsafelyUnwrapped
            Space.assembleDirectIncidentRHS(operator: linearOperator, rhsCount: rhsCount, rhs: ptr, ld: n, incident: incident)
            Space.addDirectBoundaryRHS(operator: linearOperator, columns: rhsCount, rhs: ptr, ld: n)
        }
        return try solveAndUnpack(rhsCount: rhsCount, rhs: rhs, initialGuess: initialGuess)
    }

    /// Solve a pure radiation / boundary-driven problem (`p_inc = 0`).
    public func solveRadiation(initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        var rhs = Array<Complex128>(repeating: .zero, count: n)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            Space.addDirectBoundaryRHS(operator: linearOperator, columns: 1, rhs: bBuf.baseAddress.unsafelyUnwrapped, ld: n)
        }
        return try solveAndUnpack(rhsCount: 1, rhs: rhs, initialGuess: initialGuess)
    }

    /// Evaluate scattered field at `receivers` from a solved boundary `Solution` (column-major nr x rhsCount).
    public func evaluateScattered(receivers: Array<Space.Vector>, solution: Solution) -> Array<Complex128> {
        guard !receivers.isEmpty, solution.rhsCount > 0 else { return [] }
        let nr = receivers.count
        let n = solution.elementCount
        return Array<Complex128>(unsafeUninitializedCapacity: nr * solution.rhsCount) { out, initialized in
            solution.pressure.withUnsafeBufferPointer { pBuf in
                solution.normalDerivative.withUnsafeBufferPointer { qBuf in
                    Space.evaluateDirectScatteredField(operator: linearOperator,
                                                       columns: solution.rhsCount,
                                                       pressure: pBuf.baseAddress.unsafelyUnwrapped, ldP: n,
                                                       normalDerivative: qBuf.baseAddress.unsafelyUnwrapped, ldQ: n,
                                                       receivers: receivers,
                                                       accumulate: false,
                                                       output: out.baseAddress.unsafelyUnwrapped, ldOut: nr)
                }
            }
            initialized = nr * solution.rhsCount
        }
    }

    /// Solve and evaluate total pressure field (`p_inc + p_scat`) at `receivers` for monopole point sources.
    public func evaluate(receivers: Array<Space.Vector>,
                         sources: Array<Space.Vector>) throws -> Array<Complex128> {
        guard !receivers.isEmpty, !sources.isEmpty else { return [] }
        let solution = try solve(sources: sources)
        let nr = receivers.count
        let ns = sources.count
        let n = solution.elementCount
        return Array<Complex128>(unsafeUninitializedCapacity: nr * ns) { out, initialized in
            let outPtr = out.baseAddress.unsafelyUnwrapped
            Space.evaluatePointSourceField(wavenumber: wavenumber,
                                           sources: sources,
                                           receivers: receivers,
                                           output: outPtr, ldOut: nr)
            solution.pressure.withUnsafeBufferPointer { pBuf in
                solution.normalDerivative.withUnsafeBufferPointer { qBuf in
                    Space.evaluateDirectScatteredField(operator: linearOperator,
                                                       columns: ns,
                                                       pressure: pBuf.baseAddress.unsafelyUnwrapped, ldP: n,
                                                       normalDerivative: qBuf.baseAddress.unsafelyUnwrapped, ldQ: n,
                                                       receivers: receivers,
                                                       accumulate: true,
                                                       output: outPtr, ldOut: nr)
                }
            }
            initialized = nr * ns
        }
    }

    /// Solve and evaluate total pressure field (`p_inc + p_scat`) at `receivers` for an incident plane wave.
    public func evaluate(receivers: Array<Space.Vector>,
                         planeWaveDirection direction: Space.Vector,
                         amplitude: Complex128 = 1) throws -> Array<Complex128> {
        guard !receivers.isEmpty else { return [] }
        let solution = try solve(planeWaveDirection: direction, amplitude: amplitude)
        let nr = receivers.count
        let n = solution.elementCount
        return try Array<Complex128>(unsafeUninitializedCapacity: nr) { out, initialized in
            let outPtr = out.baseAddress.unsafelyUnwrapped
            try Space.evaluatePlaneWaveField(wavenumber: wavenumber,
                                             direction: direction,
                                             amplitude: amplitude,
                                             receivers: receivers,
                                             output: outPtr)
            solution.pressure.withUnsafeBufferPointer { pBuf in
                solution.normalDerivative.withUnsafeBufferPointer { qBuf in
                    Space.evaluateDirectScatteredField(operator: linearOperator,
                                                       columns: 1,
                                                       pressure: pBuf.baseAddress.unsafelyUnwrapped, ldP: n,
                                                       normalDerivative: qBuf.baseAddress.unsafelyUnwrapped, ldQ: n,
                                                       receivers: receivers,
                                                       accumulate: true,
                                                       output: outPtr, ldOut: nr)
                }
            }
            initialized = nr
        }
    }
}

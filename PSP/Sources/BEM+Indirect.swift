//
//  BEM+Indirect.swift
//  MUTE — Generic Indirect Helmholtz BEM (`BEM.Indirect<Space, Solver>`)
//         Supports open zero-thickness thin screens (Double/Single layer) and closed scatterers (Combined layer).
//
import Accelerate
import Foundation
import Numerics

extension BEM {
    /// Indirect Helmholtz BEM solver generic over spatial geometry (`Geometry2D` / `Geometry3D`)
    /// and linear solver strategy (`BEM.GMRES`, `BEM.LU`, or custom `BEM.SolverStrategy`).
    ///
    /// Represents scattered pressure via single-layer (`V σ`), double-layer (`K μ`, ideal for zero-thickness
    /// rigid open screens), or combined Brakhage-Werner (`(K + i k V) φ`, resonance-free for closed scatterers).
    public struct Indirect<Space: BEM.Space, Solver: BEM.SolverStrategy>: Sendable {
        public struct Solution: Sendable {
            public let elementCount: Int
            public let rhsCount: Int
            /// Column-major layer density vector (σ, μ, or φ; elementCount x rhsCount).
            public let density: Array<Complex128>
        }

        public let wavenumber: Complex128
        public let options: IndirectOptions
        @usableFromInline let linearOperator: Space.IndirectOperator
        @usableFromInline let preparedSolver: Solver.Prepared

        public var elementCount: Int {
            linearOperator.count
        }

        /// Primary complex-wavenumber initializer supporting Laplace-shifted CQ-BEM (`k = k_r + i k_i`, `k_r >= 0`, `k_i >= 0`, `|k| > 0`).
        public init(wavenumber: Complex128,
                    boundaries: some Sequence<(Space.Element, BoundaryCondition)>,
                    options: IndirectOptions = .init(),
                    solver: Solver) throws {
            try BEM.Direct<Space, Solver>.validateWavenumber(wavenumber)
            let op = try Space.makeIndirectOperator(wavenumber: wavenumber,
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
                    options: IndirectOptions = .init(),
                    solver: Solver) throws {
            try self.init(wavenumber: wavenumber,
                          boundaries: boundaries.lazy.map { ($0, condition) },
                          options: options,
                          solver: solver)
        }

        public init(wavenumber: Float64,
                    boundaries: some Sequence<(Space.Element, BoundaryCondition)>,
                    options: IndirectOptions = .init(),
                    solver: Solver) throws {
            try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                          boundaries: boundaries,
                          options: options,
                          solver: solver)
        }

        public init(wavenumber: Float64,
                    boundaries: some Sequence<Space.Element>,
                    condition: BoundaryCondition = .rigid,
                    options: IndirectOptions = .init(),
                    solver: Solver) throws {
            try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                          boundaries: boundaries,
                          condition: condition,
                          options: options,
                          solver: solver)
        }

        /// Rebind this Indirect BEM solver to a new complex wavenumber `k` while reusing element geometry and GPU buffers.
        public func rebind(wavenumber newK: Complex128, solver: Solver) throws -> Self {
            try BEM.Direct<Space, Solver>.validateWavenumber(newK)
            let newOp = Space.rebindIndirectOperator(linearOperator, wavenumber: newK, options: options)
            let newPrepared = try solver.prepare(operator: newOp)
            return Self(wavenumber: newK, options: options, linearOperator: newOp, preparedSolver: newPrepared)
        }

        public func rebind(wavenumber newK: Float64, solver: Solver) throws -> Self {
            try rebind(wavenumber: Complex128(real: newK, imag: 0), solver: solver)
        }

        @usableFromInline
        init(wavenumber: Complex128,
             options: IndirectOptions,
             linearOperator: Space.IndirectOperator,
             preparedSolver: Solver.Prepared) {
            self.wavenumber = wavenumber
            self.options = options
            self.linearOperator = linearOperator
            self.preparedSolver = preparedSolver
        }
    }

    public typealias Indirect2D<Solver: BEM.SolverStrategy> = Indirect<Geometry2D, Solver>
    public typealias Indirect3D<Solver: BEM.SolverStrategy> = Indirect<Geometry3D, Solver>
}

// MARK: - Default GMRES Convenience Initializers

extension BEM.Indirect where Solver == BEM.GMRES {
    public init(wavenumber: Complex128,
                boundaries: some Sequence<(Space.Element, BEM.BoundaryCondition)>,
                options: BEM.IndirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: boundaries,
                      options: options,
                      solver: .gmres)
    }

    public init(wavenumber: Complex128,
                boundaries: some Sequence<Space.Element>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.IndirectOptions = .init()) throws {
        try self.init(wavenumber: wavenumber,
                      boundaries: boundaries,
                      condition: condition,
                      options: options,
                      solver: .gmres)
    }

    public init(wavenumber: Float64,
                boundaries: some Sequence<(Space.Element, BEM.BoundaryCondition)>,
                options: BEM.IndirectOptions = .init()) throws {
        try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                      boundaries: boundaries,
                      options: options,
                      solver: .gmres)
    }

    public init(wavenumber: Float64,
                boundaries: some Sequence<Space.Element>,
                condition: BEM.BoundaryCondition = .rigid,
                options: BEM.IndirectOptions = .init()) throws {
        try self.init(wavenumber: Complex128(real: wavenumber, imag: 0),
                      boundaries: boundaries,
                      condition: condition,
                      options: options,
                      solver: .gmres)
    }
}

// MARK: - Indirect BEM Solve & Evaluate

extension BEM.Indirect {
    /// Apply the matrix-free Indirect BEM operator y = A x.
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

    /// Solve layer density for monopole point sources in Ω.
    public func solve(sources: Array<Space.Vector>,
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        guard !sources.isEmpty else {
            return Solution(elementCount: n, rhsCount: 0, density: [])
        }
        let ns = sources.count
        var rhs = Array<Complex128>(repeating: .zero, count: n * ns)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            Space.assembleIndirectPointSourceRHS(operator: linearOperator,
                                                 sources: sources,
                                                 rhs: bBuf.baseAddress.unsafelyUnwrapped,
                                                 ld: n)
        }
        let density = try preparedSolver.solve(rhsCount: ns, rhs: rhs, initialGuess: initialGuess)
        return Solution(elementCount: n, rhsCount: ns, density: density)
    }

    /// Solve layer density for an incident plane wave `p_inc(x) = amplitude * exp(i k (direction · x))`.
    public func solve(planeWaveDirection direction: Space.Vector,
                      amplitude: Complex128 = 1,
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        var rhs = Array<Complex128>(repeating: .zero, count: n)
        try rhs.withUnsafeMutableBufferPointer { bBuf in
            try Space.assembleIndirectPlaneWaveRHS(operator: linearOperator,
                                                   direction: direction,
                                                   amplitude: amplitude,
                                                   rhs: bBuf.baseAddress.unsafelyUnwrapped)
        }
        let density = try preparedSolver.solve(rhsCount: 1, rhs: rhs, initialGuess: initialGuess)
        return Solution(elementCount: n, rhsCount: 1, density: density)
    }

    /// Solve layer density for an arbitrary incident field `(pressure, ∂p/∂n)`.
    public func solve(incident: (Space.Vector, Space.Vector) -> (pressure: Complex128, normalDerivative: Complex128),
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        var rhs = Array<Complex128>(repeating: .zero, count: n)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            Space.assembleIndirectIncidentRHS(operator: linearOperator,
                                              rhs: bBuf.baseAddress.unsafelyUnwrapped,
                                              incident: incident)
        }
        let density = try preparedSolver.solve(rhsCount: 1, rhs: rhs, initialGuess: initialGuess)
        return Solution(elementCount: n, rhsCount: 1, density: density)
    }

    /// Batch solve layer densities for `rhsCount` arbitrary incident fields `(col, position, normal) -> (pressure, ∂p/∂n)`.
    public func solve(rhsCount: Int,
                      incident: (Int, Space.Vector, Space.Vector) -> (pressure: Complex128, normalDerivative: Complex128),
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        guard rhsCount > 0 else {
            return Solution(elementCount: n, rhsCount: 0, density: [])
        }
        var rhs = Array<Complex128>(repeating: .zero, count: n * rhsCount)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            Space.assembleIndirectIncidentRHS(operator: linearOperator,
                                              rhsCount: rhsCount,
                                              rhs: bBuf.baseAddress.unsafelyUnwrapped, ld: n,
                                              incident: incident)
        }
        let density = try preparedSolver.solve(rhsCount: rhsCount, rhs: rhs, initialGuess: initialGuess)
        return Solution(elementCount: n, rhsCount: rhsCount, density: density)
    }

    /// Solve a pure radiation problem (`p_inc = 0`, driven by inhomogeneous boundary conditions).
    public func solveRadiation(initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        var rhs = Array<Complex128>(repeating: .zero, count: n)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            Space.assembleIndirectBoundaryOnlyRHS(operator: linearOperator,
                                                  rhs: bBuf.baseAddress.unsafelyUnwrapped)
        }
        let density = try preparedSolver.solve(rhsCount: 1, rhs: rhs, initialGuess: initialGuess)
        return Solution(elementCount: n, rhsCount: 1, density: density)
    }

    /// Evaluate scattered field `p_scat = c_V V φ + c_K K φ` at `receivers` (column-major nr x rhsCount).
    public func evaluateScattered(receivers: Array<Space.Vector>, solution: Solution) -> Array<Complex128> {
        guard !receivers.isEmpty, solution.rhsCount > 0 else { return [] }
        let nr = receivers.count
        let n = solution.elementCount
        return Array<Complex128>(unsafeUninitializedCapacity: nr * solution.rhsCount) { out, initialized in
            solution.density.withUnsafeBufferPointer { dBuf in
                Space.evaluateIndirectScatteredField(operator: linearOperator,
                                                     columns: solution.rhsCount,
                                                     density: dBuf.baseAddress.unsafelyUnwrapped, ldD: n,
                                                     receivers: receivers,
                                                     accumulate: false,
                                                     output: out.baseAddress.unsafelyUnwrapped, ldOut: nr)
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
            solution.density.withUnsafeBufferPointer { dBuf in
                Space.evaluateIndirectScatteredField(operator: linearOperator,
                                                     columns: ns,
                                                     density: dBuf.baseAddress.unsafelyUnwrapped, ldD: n,
                                                     receivers: receivers,
                                                     accumulate: true,
                                                     output: outPtr, ldOut: nr)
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
            solution.density.withUnsafeBufferPointer { dBuf in
                Space.evaluateIndirectScatteredField(operator: linearOperator,
                                                     columns: 1,
                                                     density: dBuf.baseAddress.unsafelyUnwrapped, ldD: n,
                                                     receivers: receivers,
                                                     accumulate: true,
                                                     output: outPtr, ldOut: nr)
            }
            initialized = nr
        }
    }
}

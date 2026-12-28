//
//  FEM+Helmholtz.swift
//  MUTE — Generic Closed-Domain Helmholtz FEM (`FEM.Helmholtz<Geometry>`) via Accelerate Sparse Direct Solver
//
import Accelerate
import Foundation
import Numerics
import Synchronization

extension FEM {
    /// Explicit boundary condition prescribed on each boundary facet (edge in 2D, face in 3D).
    /// Matches `BEM.BoundaryCondition` sign convention: `q = ∂p/∂n` with outward normal `n`.
    public enum BoundaryCondition: Sendable, Hashable {
        /// Prescribed normal derivative ∂p/∂n = value (rigid wall: `.neumann(.zero)` — natural BC).
        case neumann(Complex128)
        /// Prescribed nodal pressure p = value (pressure-release / soft wall: `.dirichlet(.zero)` — essential BC).
        case dirichlet(Complex128)
        /// Prescribed Robin / impedance relation: ∂p/∂n = alpha * p + value.
        /// Example: outgoing plane-wave absorbing wall (`e^{-iωt}`): `alpha = Complex128(real: 0, imag: k), value = 0`.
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
    }

    public enum HelmholtzError: Swift.Error, Sendable {
        case emptyMesh
        case invalidWavenumber
        case factorizationFailed
        case pointOutsideDomain
    }

    /// Method-local spatial protocol for FEM. `Geometry2D` / `Geometry3D` conform in
    /// `FEM+Helmholtz2D.swift` / `FEM+Helmholtz3D.swift` without polluting `Geometry`.
    public protocol Space: Geometry {
        associatedtype DomainMesh: Sendable
        associatedtype BoundaryFacet: Sendable

        static func vertexCount(in mesh: DomainMesh) -> Int
        static func vertex(at index: Int, in mesh: DomainMesh) -> Vector

        /// Assemble P1 volume stiffness K (∫ ∇Ni·∇Nj dΩ) and mass M (∫ Ni Nj dΩ) coordinate triplets.
        static func assembleVolumeMatrices(mesh: DomainMesh) -> (
            rows: Array<Int32>,
            cols: Array<Int32>,
            stiffness: Array<Float64>,
            mass: Array<Float64>
        )

        /// Assemble boundary contributions:
        /// - Robin LHS term `-∫ alpha Ni Nj dΓ` (triplets)
        /// - Neumann / Robin RHS term `+∫ g Ni dΓ` (nodal vector)
        /// - Essential Dirichlet nodal values `p_d = p̄_d`
        static func assembleBoundaryContributions(
            mesh: DomainMesh,
            boundaryCondition: (BoundaryFacet) -> BoundaryCondition
        ) -> (
            robinRows: Array<Int32>,
            robinCols: Array<Int32>,
            robinValues: Array<Complex128>,
            boundaryRHS: Array<Complex128>,
            dirichletNodes: Dictionary<Int, Complex128>
        )

        /// Evaluate P1 linear interpolation at receiver points inside Ω (column-major nr x columns).
        static func interpolate(mesh: DomainMesh,
                                nodalValues: UnsafePointer<Complex128>, ld: Int,
                                columns: Int,
                                at receivers: Array<Vector>) -> Array<Complex128>

        /// Add point-source nodal load `amplitude * N_i(source)` into `rhs`. Returns false if outside Ω.
        @discardableResult
        static func addPointSourceLoad(mesh: DomainMesh,
                                       source: Vector,
                                       amplitude: Complex128,
                                       into rhs: UnsafeMutablePointer<Complex128>) -> Bool

        /// Assemble distributed volume load `∫ f(x) N_i(x) dΩ` via element quadrature.
        static func assembleVolumeLoad(mesh: DomainMesh,
                                       source: (Vector) -> Complex128,
                                       into rhs: UnsafeMutablePointer<Complex128>)
    }

    /// Process-wide lock around Accelerate's `libSparse` factorization routines
    /// (which parallelize internally via GCD `dispatch_apply` and are not reentrant across threads).
    private static let sparseFactorLock = Mutex<Void>(())

    /// RAII wrapper for Accelerate's `SparseOpaqueFactorization_Complex_Double`.
    @usableFromInline
    final class SparseComplexLUFactor: @unchecked Sendable {
        @usableFromInline let factor: SparseOpaqueFactorization_Complex_Double
        @usableFromInline let count: Int

        init(count: Int,
             rows: Array<Int32>,
             cols: Array<Int32>,
             values: Array<Complex128>) throws {
            self.count = count
            self.factor = try FEM.sparseFactorLock.withLock { _ in
                let matrix: SparseMatrix_Complex_Double = rows.withUnsafeBufferPointer { rBuf in
                    cols.withUnsafeBufferPointer { cBuf in
                        values.withUnsafeBufferPointer { vBuf in
                            SparseConvertFromCoordinate(
                                Int32(count),
                                Int32(count),
                                values.count,
                                1,
                                SparseAttributesComplex_t(
                                    transpose: false,
                                    triangle: SparseLowerTriangle,
                                    kind: SparseOrdinary,
                                    conjugate_transpose: false,
                                    _reserved: 0,
                                    _allocatedBySparse: false
                                ),
                                rBuf.baseAddress.unsafelyUnwrapped,
                                cBuf.baseAddress.unsafelyUnwrapped,
                                OpaquePointer(vBuf.baseAddress.unsafelyUnwrapped)
                            )
                        }
                    }
                }
                defer { SparseCleanup(matrix) }

                let fac = SparseFactor(SparseFactorizationLU, matrix)
                guard fac.status == SparseStatusOK else {
                    SparseCleanup(fac)
                    throw HelmholtzError.factorizationFailed
                }
                return fac
            }
        }

        deinit {
            let fac = factor
            FEM.sparseFactorLock.withLock { _ in
                SparseCleanup(fac)
            }
        }

        func solve(nrhs: Int,
                   rhs: UnsafePointer<Complex128>, ldB: Int,
                   solution: UnsafeMutablePointer<Complex128>, ldX: Int) {
            withExtendedLifetime(self) {
                let fac = self.factor
                let n = self.count
                FEM.sparseFactorLock.withLock { _ in
                    let wsBytes = max(16, fac.solveWorkspaceRequiredStatic + nrhs * fac.solveWorkspaceRequiredPerRHS)
                    withUnsafeTemporaryAllocation(byteCount: wsBytes, alignment: MemoryLayout<Complex128>.alignment) { ws in
                        let B = DenseMatrix_Complex_Double(rows: n, cols: nrhs, attributes: .init(), data: rhs, leading: ldB)
                        let X = DenseMatrix_Complex_Double(rows: n, cols: nrhs, attributes: .init(), data: solution, leading: ldX)
                        SparseSolve(fac, B, X, ws.baseAddress.unsafelyUnwrapped)
                    }
                }
            }
        }
    }

    /// Closed-domain frequency-domain Helmholtz FEM solver parameterized by spatial geometry (`Geometry2D` / `Geometry3D`).
    /// Solves `-∇²p - k²p = f` in `Ω` with explicit Dirichlet / Neumann / Robin boundary conditions
    /// using Accelerate's multithreaded supernodal Sparse LU solver.
    public struct Helmholtz<Space: FEM.Space>: Sendable {
        public struct Solution: Sendable {
            public let nodeCount: Int
            public let rhsCount: Int
            /// Column-major nodal pressure values (nodeCount x rhsCount).
            public let nodalPressure: Array<Complex128>
        }

        public let wavenumber: Complex128
        public let mesh: Space.DomainMesh
        public let nodeCount: Int
        @usableFromInline let factor: SparseComplexLUFactor
        @usableFromInline let baseBoundaryRHS: Array<Complex128>
        @usableFromInline let dirichletNodes: Dictionary<Int, Complex128>

        /// Build and factorize the complex sparse Helmholtz FEM system for complex wavenumber `k`
        /// (supports real `k > 0` as well as complex attenuated wavenumbers `k = k_r + i k_i`).
        public init(wavenumber k: Complex128,
                    mesh: Space.DomainMesh,
                    boundaryCondition: (Space.BoundaryFacet) -> BoundaryCondition = { _ in .rigid }) throws {
            let n = Space.vertexCount(in: mesh)
            guard n > 0 else { throw HelmholtzError.emptyMesh }
            guard k.real.isFinite, k.imag.isFinite else { throw HelmholtzError.invalidWavenumber }

            let vol = Space.assembleVolumeMatrices(mesh: mesh)
            let bnd = Space.assembleBoundaryContributions(mesh: mesh, boundaryCondition: boundaryCondition)

            let k2 = k * k
            let totalRaw = vol.rows.count + bnd.robinRows.count + bnd.dirichletNodes.count
            var rows: Array<Int32> = []
            var cols: Array<Int32> = []
            var vals: Array<Complex128> = []
            rows.reserveCapacity(totalRaw)
            cols.reserveCapacity(totalRaw)
            vals.reserveCapacity(totalRaw)

            var rhsBase = bnd.boundaryRHS
            if rhsBase.count != n {
                rhsBase = Array<Complex128>(repeating: .zero, count: n)
            }

            // Assemble K - k^2 M with symmetric Dirichlet elimination (lifting)
            for idx in 0..<vol.rows.count {
                let r = Int(vol.rows[idx])
                let c = Int(vol.cols[idx])
                let aVal = Complex128(real: vol.stiffness[idx], imag: 0) - k2 * Complex128(real: vol.mass[idx], imag: 0)
                if bnd.dirichletNodes[r] != nil {
                    continue
                }
                if let pBar = bnd.dirichletNodes[c] {
                    rhsBase[r] = rhsBase[r] - aVal * pBar
                } else {
                    rows.append(Int32(r))
                    cols.append(Int32(c))
                    vals.append(aVal)
                }
            }

            // Add Robin boundary matrix -∫ alpha Ni Nj dΓ with Dirichlet lifting
            for idx in 0..<bnd.robinRows.count {
                let r = Int(bnd.robinRows[idx])
                let c = Int(bnd.robinCols[idx])
                let aVal = bnd.robinValues[idx]
                if bnd.dirichletNodes[r] != nil {
                    continue
                }
                if let pBar = bnd.dirichletNodes[c] {
                    rhsBase[r] = rhsBase[r] - aVal * pBar
                } else {
                    rows.append(Int32(r))
                    cols.append(Int32(c))
                    vals.append(aVal)
                }
            }

            // Identity rows for Dirichlet DOFs
            for (d, pBar) in bnd.dirichletNodes {
                rows.append(Int32(d))
                cols.append(Int32(d))
                vals.append(1)
                rhsBase[d] = pBar
            }

            self.wavenumber = k
            self.mesh = mesh
            self.nodeCount = n
            self.factor = try SparseComplexLUFactor(count: n, rows: rows, cols: cols, values: vals)
            self.baseBoundaryRHS = rhsBase
            self.dirichletNodes = bnd.dirichletNodes
        }

        /// Build and factorize the Helmholtz FEM system for a real wavenumber `k >= 0`.
        public init(wavenumber k: Float64,
                    mesh: Space.DomainMesh,
                    boundaryCondition: (Space.BoundaryFacet) -> BoundaryCondition = { _ in .rigid }) throws {
            try self.init(wavenumber: Complex128(real: k, imag: 0),
                          mesh: mesh,
                          boundaryCondition: boundaryCondition)
        }
    }

    public typealias Helmholtz2D = Helmholtz<Geometry2D>
    public typealias Helmholtz3D = Helmholtz<Geometry3D>
}

// MARK: - Solving & Field Evaluation

extension FEM.Helmholtz {
    @usableFromInline
    func solvePreparedRHS(nrhs: Int, rhs: Array<Complex128>) -> Solution {
        let n = nodeCount
        precondition(rhs.count == n * nrhs)
        let nodal = Array<Complex128>(unsafeUninitializedCapacity: n * nrhs) { out, initialized in
            rhs.withUnsafeBufferPointer { bBuf in
                factor.solve(nrhs: nrhs,
                             rhs: bBuf.baseAddress.unsafelyUnwrapped, ldB: n,
                             solution: out.baseAddress.unsafelyUnwrapped, ldX: n)
            }
            initialized = n * nrhs
        }
        return Solution(nodeCount: n, rhsCount: nrhs, nodalPressure: nodal)
    }

    /// Solve driven solely by inhomogeneous boundary conditions (Dirichlet / Neumann / Robin; f = 0).
    public func solveBoundaryDriven() -> Solution {
        solvePreparedRHS(nrhs: 1, rhs: baseBoundaryRHS)
    }

    /// Solve for one or more monopole point sources `f_s(x) = amplitude * δ(x - x_s)` inside Ω.
    public func solve(sources: Array<Space.Vector>,
                      amplitudes: Array<Complex128>? = nil) throws -> Solution {
        guard !sources.isEmpty else {
            return Solution(nodeCount: nodeCount, rhsCount: 0, nodalPressure: [])
        }
        let ns = sources.count
        let n = nodeCount
        var rhs = Array<Complex128>(repeating: .zero, count: n * ns)
        try rhs.withUnsafeMutableBufferPointer { bBuf in
            let basePtr = bBuf.baseAddress.unsafelyUnwrapped
            for s in 0..<ns {
                let colPtr = basePtr.advanced(by: s * n)
                for i in 0..<n { colPtr[i] = baseBoundaryRHS[i] }
                let amp = amplitudes?[s] ?? 1
                let found = Space.addPointSourceLoad(mesh: mesh, source: sources[s], amplitude: amp, into: colPtr)
                guard found else { throw FEM.HelmholtzError.pointOutsideDomain }
                // Re-enforce Dirichlet rows in case a source lies on a Dirichlet boundary element
                for (d, pBar) in dirichletNodes { colPtr[d] = pBar }
            }
        }
        return solvePreparedRHS(nrhs: ns, rhs: rhs)
    }

    /// Solve for a distributed volume source `f(x)` inside Ω (`-∇²p - k²p = f`).
    public func solve(volumeSource: (Space.Vector) -> Complex128) -> Solution {
        var rhs = baseBoundaryRHS
        rhs.withUnsafeMutableBufferPointer { bBuf in
            let ptr = bBuf.baseAddress.unsafelyUnwrapped
            Space.assembleVolumeLoad(mesh: mesh, source: volumeSource, into: ptr)
            for (d, pBar) in dirichletNodes { ptr[d] = pBar }
        }
        return solvePreparedRHS(nrhs: 1, rhs: rhs)
    }

    /// Interpolate a solved nodal pressure field at arbitrary receiver points inside Ω (column-major nr x rhsCount).
    public func evaluate(receivers: Array<Space.Vector>, solution: Solution) -> Array<Complex128> {
        guard !receivers.isEmpty, solution.rhsCount > 0 else { return [] }
        return solution.nodalPressure.withUnsafeBufferPointer { pBuf in
            Space.interpolate(mesh: mesh,
                              nodalValues: pBuf.baseAddress.unsafelyUnwrapped, ld: solution.nodeCount,
                              columns: solution.rhsCount,
                              at: receivers)
        }
    }

    /// Solve for point sources and interpolate directly at `receivers` (column-major nr x ns).
    public func evaluate(receivers: Array<Space.Vector>,
                         sources: Array<Space.Vector>,
                         amplitudes: Array<Complex128>? = nil) throws -> Array<Complex128> {
        let solution = try solve(sources: sources, amplitudes: amplitudes)
        return evaluate(receivers: receivers, solution: solution)
    }
}

// MARK: - Closed-Cavity Real Eigenmode Analysis (Shift-and-Invert LDLT)

extension FEM.Helmholtz {
    /// Compute the closest acoustic eigenmode `(wavenumber: √λ, eigenvector, residual)` near target wavenumber `targetK`
    /// for a real symmetric closed cavity (`K φ = λ M φ`, with rigid Neumann and/or zero Dirichlet boundaries).
    public static func eigenmode(mesh: Space.DomainMesh,
                                 boundaryCondition: (Space.BoundaryFacet) -> FEM.BoundaryCondition = { _ in .rigid },
                                 around targetK: Float64,
                                 tolerance: Float64 = 1e-10,
                                 maxIterations: Int = 64) throws -> (wavenumber: Float64, mode: Array<Float64>, residual: Float64) {
        let n = Space.vertexCount(in: mesh)
        guard n > 0 else { throw FEM.HelmholtzError.emptyMesh }

        let vol = Space.assembleVolumeMatrices(mesh: mesh)
        let bnd = Space.assembleBoundaryContributions(mesh: mesh, boundaryCondition: boundaryCondition)

        // Map free DOFs (excluding Dirichlet nodes) to compact indices 0..<nFree
        var freeMap = Array<Int32>(repeating: -1, count: n)
        var freeNodes: Array<Int> = []
        freeNodes.reserveCapacity(n - bnd.dirichletNodes.count)
        for i in 0..<n where bnd.dirichletNodes[i] == nil {
            freeMap[i] = Int32(freeNodes.count)
            freeNodes.append(i)
        }
        let nFree = freeNodes.count
        guard nFree > 0 else { throw FEM.HelmholtzError.emptyMesh }

        let sigma = targetK * targetK

        // Collect lower-triangle real symmetric triplets for K, M, and S = K - sigma * M
        var rows: Array<Int32> = []
        var cols: Array<Int32> = []
        var kVals: Array<Float64> = []
        var mVals: Array<Float64> = []
        var sVals: Array<Float64> = []
        rows.reserveCapacity(vol.rows.count)
        cols.reserveCapacity(vol.rows.count)
        kVals.reserveCapacity(vol.rows.count)
        mVals.reserveCapacity(vol.rows.count)
        sVals.reserveCapacity(vol.rows.count)

        for idx in 0..<vol.rows.count {
            let fr = freeMap[Int(vol.rows[idx])]
            let fc = freeMap[Int(vol.cols[idx])]
            guard fr >= 0, fc >= 0, fr >= fc else { continue }
            rows.append(fr)
            cols.append(fc)
            let kv = vol.stiffness[idx]
            let mv = vol.mass[idx]
            kVals.append(kv)
            mVals.append(mv)
            sVals.append(kv - sigma * mv)
        }

        let symAttr = SparseAttributes_t(transpose: false,
                                         triangle: SparseLowerTriangle,
                                         kind: SparseSymmetric,
                                         _reserved: 0,
                                         _allocatedBySparse: false)

        func buildRealSym(_ values: Array<Float64>) -> SparseMatrix_Double {
            rows.withUnsafeBufferPointer { rBuf in
                cols.withUnsafeBufferPointer { cBuf in
                    values.withUnsafeBufferPointer { vBuf in
                        SparseConvertFromCoordinate(
                            Int32(nFree), Int32(nFree), values.count, 1, symAttr,
                            rBuf.baseAddress.unsafelyUnwrapped,
                            cBuf.baseAddress.unsafelyUnwrapped,
                            vBuf.baseAddress.unsafelyUnwrapped
                        )
                    }
                }
            }
        }

        return try FEM.sparseFactorLock.withLock { _ in
            let Kmat = buildRealSym(kVals)
            let Mmat = buildRealSym(mVals)
            let Smat = buildRealSym(sVals)
            defer {
                SparseCleanup(Kmat)
                SparseCleanup(Mmat)
                SparseCleanup(Smat)
            }

            let factor = SparseFactor(SparseFactorizationLDLTTPP, Smat)
            defer { SparseCleanup(factor) }
            guard factor.status == SparseStatusOK else {
                throw FEM.HelmholtzError.factorizationFailed
            }

            func spmv(_ A: SparseMatrix_Double, _ x: Array<Float64>) -> Array<Float64> {
                Array<Float64>(unsafeUninitializedCapacity: nFree) { out, initialized in
                    x.withUnsafeBufferPointer { xBuf in
                        SparseMultiply(A,
                                       DenseVector_Double(count: nFree, data: xBuf.baseAddress.unsafelyUnwrapped),
                                       DenseVector_Double(count: nFree, data: out.baseAddress.unsafelyUnwrapped))
                    }
                    initialized = nFree
                }
            }

            func spSolve(_ b: Array<Float64>) -> Array<Float64> {
                Array<Float64>(unsafeUninitializedCapacity: nFree) { out, initialized in
                    b.withUnsafeBufferPointer { bBuf in
                        SparseSolve(factor,
                                    DenseVector_Double(count: nFree, data: bBuf.baseAddress.unsafelyUnwrapped),
                                    DenseVector_Double(count: nFree, data: out.baseAddress.unsafelyUnwrapped))
                    }
                    initialized = nFree
                }
            }

            func vecDot(_ a: Array<Float64>, _ b: Array<Float64>) -> Float64 {
                var s = 0.0
                vDSP_dotprD(a, 1, b, 1, &s, vDSP_Length(nFree))
                return s
            }

            // Deterministic initial vector (avoids accidental orthogonality to symmetric modes)
            var q = (0..<nFree).map { sin(Float64($0 + 1) * 1.61803398875) + 0.5 * cos(Float64($0 + 1) * 0.7320508) }
            var Mq = spmv(Mmat, q)
            var nrm = sqrt(max(vecDot(q, Mq), 1e-30))
            q = vDSP.multiply(1.0 / nrm, q)
            Mq = vDSP.multiply(1.0 / nrm, Mq)

            var lambda = sigma
            var relErr = Float64.infinity
            for _ in 0..<maxIterations {
                let z = spSolve(Mq)
                let Mz = spmv(Mmat, z)
                nrm = sqrt(max(vecDot(z, Mz), 1e-30))
                q = vDSP.multiply(1.0 / nrm, z)
                Mq = vDSP.multiply(1.0 / nrm, Mz)

                let Kq = spmv(Kmat, q)
                lambda = vecDot(q, Kq) / max(vecDot(q, Mq), 1e-30)
                let diff = vDSP.subtract(Kq, vDSP.multiply(lambda, Mq))
                let rNorm = sqrt(vecDot(diff, diff))
                let denom = max(sqrt(vecDot(Kq, Kq)) + abs(lambda) * sqrt(vecDot(Mq, Mq)), 1e-30)
                relErr = rNorm / denom
                if relErr <= tolerance { break }
            }

            var fullMode = Array<Float64>(repeating: 0.0, count: n)
            for (fi, nodeIdx) in freeNodes.enumerated() {
                fullMode[nodeIdx] = q[fi]
            }
            return (wavenumber: sqrt(max(lambda, 0.0)), mode: fullMode, residual: relErr)
        }
    }
}

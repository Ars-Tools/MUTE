//
//  BEM+DipoleAndImpedance.swift
//  MUTE — Oriented 3D Aeroacoustic Dipole Sources (`BEM.DipoleSource3D`) &
//         Multi-Port Vibro-Acoustic Panel / Aperture Radiation Impedance Extractor (`BEM.computeRadiationImpedance`)
//
import Accelerate
import Acoustica
import Foundation
import Metal
import Numerics
import simd

// MARK: - `SIMD3<Complex128>` Retroactive Scalar Support (Swift 6.4 InlineArray Storage)

extension Complex128: @retroactive Codable {
    @inlinable
    public init(from decoder: any Decoder) throws {
        var container = try decoder.unkeyedContainer()
        let re = try container.decode(Float64.self)
        let im = try container.decode(Float64.self)
        self.init(real: re, imag: im)
    }

    @inlinable
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.unkeyedContainer()
        try container.encode(real)
        try container.encode(imag)
    }
}

extension Complex128: @retroactive SIMDScalar {
    public typealias SIMDMaskScalar = Int64

    public struct SIMDInlineStorage<let N: Int>: SIMDStorage, Sendable {
        public typealias Scalar = Complex128
        @usableFromInline var elements: InlineArray<N, Complex128>

        @inlinable
        public var scalarCount: Int { N }

        @inlinable
        public init() {
            self.elements = .init(repeating: .zero)
        }

        @inlinable
        public subscript(index: Int) -> Complex128 {
            get { elements[index] }
            set { elements[index] = newValue }
        }
    }

    public typealias SIMD2Storage  = SIMDInlineStorage<2>
    public typealias SIMD3Storage  = SIMDInlineStorage<4>
    public typealias SIMD4Storage  = SIMDInlineStorage<4>
    public typealias SIMD8Storage  = SIMDInlineStorage<8>
    public typealias SIMD16Storage = SIMDInlineStorage<16>
    public typealias SIMD32Storage = SIMDInlineStorage<32>
    public typealias SIMD64Storage = SIMDInlineStorage<64>
}

// MARK: - Oriented 3D Acoustic Dipole Source (Curle Aeroacoustic Point Force)

extension BEM {
    /// Oriented 3D acoustic dipole source representing Curle aeroacoustic fluctuating lift/drag forces
    /// (e.g. vortex-shedding forces around Wind Harp strings or Organ flue-pipe labium jets).
    ///
    /// Incident free-field pressure under time-harmonic convention `exp(-i ω t)`:
    /// `p_inc(x) = -m · ∇_x G_k(x, x_s) = (m · (x - x_s)) * (1 - i k r) / r^2 * exp(i k r) / (4 π r)`.
    /// In SI units, a concentrated point force `F` [N] acting on the fluid corresponds directly to `moment = F` [N = Pa·m²].
    public struct DipoleSource3D: Sendable, Hashable {
        public var position: SIMD3<Float64>
        public var moment: SIMD3<Complex128>

        @inlinable
        public init(position: SIMD3<Float64>, moment: SIMD3<Complex128>) {
            self.position = position
            self.moment = moment
        }

        /// Convenience SI initializer from a fluctuating aeroacoustic point force `force` [N]:
        /// `p_inc(x) = -force · ∇_x G_k(x, position) = (force · (x - position)) (1 - i k r) / r^2 * G_k(r)`.
        @inlinable
        public init(position: SIMD3<Float64>, force: SIMD3<Complex128>) {
            self.position = position
            self.moment = force
        }

        /// Convenience initializer from a real 3D axis/direction vector scaled by complex dipole strength `strength` [N].
        @inlinable
        public init(position: SIMD3<Float64>, direction: SIMD3<Float64>, strength: Complex128 = 1) {
            self.position = position
            self.moment = SIMD3<Complex128>(
                Complex128(real: direction.x, imag: 0) * strength,
                Complex128(real: direction.y, imag: 0) * strength,
                Complex128(real: direction.z, imag: 0) * strength
            )
        }

        /// Evaluate incident dipole pressure `p_inc(x)` and directional derivative `∂p_inc/∂n_x` at `x`.
        public func evaluate(at x: SIMD3<Float64>,
                             normal nx: SIMD3<Float64> = .zero,
                             wavenumber k: Complex128) -> (pressure: Complex128, normalDerivative: Complex128) {
            let d = x - position
            let r2 = simd.length_squared(d)
            guard r2 > 1e-30 else { return (.zero, .zero) }
            let invR2 = 1.0 / r2
            let r = r2.squareRoot()

            let zRe = k.real * r
            let zIm = k.imag * r
            let damp = (k.imag == 0.0) ? 1.0 : exp(-zIm)
            let gScale = damp / (4.0 * .pi * r)
            let G = Complex128(real: cos(zRe) * gScale, imag: sin(zRe) * gScale)
            let gInvR2 = G * invR2

            let oneMinusIZ = Complex128(real: 1.0 + zIm, imag: -zRe)
            let mDotD = moment.x * d.x + moment.y * d.y + moment.z * d.z
            let pInc = mDotD * oneMinusIZ * gInvR2

            let mDotNx = moment.x * nx.x + moment.y * nx.y + moment.z * nx.z
            let dDotNx = simd.dot(d, nx)
            let z = Complex128(real: zRe, imag: zIm)
            let z2 = z * z
            let poly = Complex128(real: 3.0 + 3.0 * zIm - z2.real, imag: -3.0 * zRe - z2.imag)
            let term1 = oneMinusIZ * mDotNx
            let term2 = poly * (mDotD * (dDotNx * invR2))
            let dpdn = gInvR2 * (term1 - term2)
            return (pInc, dpdn)
        }

        /// Evaluate incident dipole pressure `p_inc(x)` at `x`.
        @inlinable
        public func pressure(at x: SIMD3<Float64>, wavenumber k: Complex128) -> Complex128 {
            evaluate(at: x, normal: .zero, wavenumber: k).pressure
        }
    }

    /// Evaluate free-space 3D oriented acoustic dipole pressure field at `receivers` (column-major `receivers.count × dipoles.count`).
    public static func evaluateDipoleField(wavenumber: Complex128,
                                           dipoles: Array<DipoleSource3D>,
                                           receivers: Array<SIMD3<Float64>>) -> Array<Complex128> {
        let nd = dipoles.count
        let nr = receivers.count
        guard nd > 0, nr > 0 else { return [] }
        return Array<Complex128>(unsafeUninitializedCapacity: nr * nd) { out, initialized in
            evaluateDipoleField3D(wavenumber: wavenumber,
                                  dipoles: dipoles,
                                  receivers: receivers,
                                  output: out.baseAddress.unsafelyUnwrapped,
                                  ldOut: nr)
            initialized = nr * nd
        }
    }
}

// MARK: - Internal C Kernel Bridges for 3D Dipoles

@usableFromInline
internal func unpackDipoles3D(_ dipoles: Array<BEM.DipoleSource3D>) -> (positions: Array<SIMD3<Float64>>, moments: Array<PSPDirectBEMComplex3>) {
    let nd = dipoles.count
    var positions = Array<SIMD3<Float64>>()
    var moments = Array<PSPDirectBEMComplex3>()
    positions.reserveCapacity(nd)
    moments.reserveCapacity(nd)
    for d in dipoles {
        positions.append(d.position)
        let m = d.moment
        moments.append(PSPDirectBEMComplex3(
            x: PSPDirectBEMComplex(re: m.x.real, im: m.x.imag),
            y: PSPDirectBEMComplex(re: m.y.real, im: m.y.imag),
            z: PSPDirectBEMComplex(re: m.z.real, im: m.z.imag)
        ))
    }
    return (positions, moments)
}

@usableFromInline
internal func assembleDirectDipoleRHS3D(elements: Array<PSPDirectBEMElement3D>,
                                        params: PSPDirectBEMParams,
                                        positions: Array<SIMD3<Float64>>,
                                        moments: Array<PSPDirectBEMComplex3>,
                                        rhs: UnsafeMutablePointer<Complex128>,
                                        ld: Int) {
    let n = elements.count
    let nd = positions.count
    guard n > 0, nd > 0 else { return }
    elements.withUnsafeBufferPointer { elBuf in
        positions.withUnsafeBufferPointer { posBuf in
            moments.withUnsafeBufferPointer { momBuf in
                rhs.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ld * nd) { bPtr in
                    var p = params
                    psp_direct_bem_3d_incident_dipoles(
                        elBuf.baseAddress.unsafelyUnwrapped, n, &p,
                        posBuf.baseAddress.unsafelyUnwrapped,
                        momBuf.baseAddress.unsafelyUnwrapped,
                        nd, bPtr, ld
                    )
                    psp_direct_bem_3d_add_bc_rhs(elBuf.baseAddress.unsafelyUnwrapped, n, &p, nd, bPtr, ld)
                }
            }
        }
    }
}

@usableFromInline
internal func assembleIndirectDipoleRHS3D(elements: Array<PSPDirectBEMElement3D>,
                                          params: PSPDirectBEMParams,
                                          positions: Array<SIMD3<Float64>>,
                                          moments: Array<PSPDirectBEMComplex3>,
                                          rhs: UnsafeMutablePointer<Complex128>,
                                          ld: Int) {
    let n = elements.count
    let nd = positions.count
    guard n > 0, nd > 0 else { return }
    elements.withUnsafeBufferPointer { elBuf in
        positions.withUnsafeBufferPointer { posBuf in
            moments.withUnsafeBufferPointer { momBuf in
                rhs.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ld * nd) { bPtr in
                    var p = params
                    psp_indirect_bem_3d_incident_dipoles(
                        elBuf.baseAddress.unsafelyUnwrapped, n, &p,
                        posBuf.baseAddress.unsafelyUnwrapped,
                        momBuf.baseAddress.unsafelyUnwrapped,
                        nd, bPtr, ld
                    )
                }
            }
        }
    }
}

@usableFromInline
internal func evaluateDipoleField3D(wavenumber: Complex128,
                                    dipoles: Array<BEM.DipoleSource3D>,
                                    receivers: Array<SIMD3<Float64>>,
                                    output: UnsafeMutablePointer<Complex128>,
                                    ldOut: Int) {
    let nd = dipoles.count
    let nr = receivers.count
    guard nd > 0, nr > 0 else { return }
    let (positions, moments) = unpackDipoles3D(dipoles)
    let kC = PSPDirectBEMComplex(re: wavenumber.real, im: wavenumber.imag)
    positions.withUnsafeBufferPointer { posBuf in
        moments.withUnsafeBufferPointer { momBuf in
            receivers.withUnsafeBufferPointer { recBuf in
                output.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: ldOut * nd) { outPtr in
                    psp_direct_bem_3d_dipole_field(
                        kC,
                        posBuf.baseAddress.unsafelyUnwrapped,
                        momBuf.baseAddress.unsafelyUnwrapped,
                        nd,
                        recBuf.baseAddress.unsafelyUnwrapped,
                        nr,
                        outPtr,
                        ldOut
                    )
                }
            }
        }
    }
}

// MARK: - `BEM.Direct3D` & `BEM.Indirect3D` Dipole Solve & Evaluate

extension BEM.Direct where Space == Geometry3D {
    /// Solve boundary unknowns `(pressure, normalDerivative)` for 3D oriented acoustic dipole sources in `Ω`.
    public func solve(dipoles: Array<BEM.DipoleSource3D>,
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        guard !dipoles.isEmpty else {
            return Solution(elementCount: n, rhsCount: 0, pressure: [], normalDerivative: [])
        }
        let nd = dipoles.count
        let (positions, moments) = unpackDipoles3D(dipoles)
        var rhs = Array<Complex128>(repeating: .zero, count: n * nd)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            assembleDirectDipoleRHS3D(elements: linearOperator.elements,
                                      params: linearOperator.params,
                                      positions: positions,
                                      moments: moments,
                                      rhs: bBuf.baseAddress.unsafelyUnwrapped,
                                      ld: n)
        }
        return try solveAndUnpack(rhsCount: nd, rhs: rhs, initialGuess: initialGuess)
    }

    /// Solve and evaluate total pressure field (`p_inc + p_scat`) at `receivers` for 3D oriented acoustic dipoles
    /// (column-major `receivers.count × dipoles.count`).
    public func evaluate(receivers: Array<SIMD3<Float64>>,
                         dipoles: Array<BEM.DipoleSource3D>,
                         initialGuess: Array<Complex128>? = nil) throws -> Array<Complex128> {
        guard !receivers.isEmpty, !dipoles.isEmpty else { return [] }
        let solution = try solve(dipoles: dipoles, initialGuess: initialGuess)
        let nr = receivers.count
        let nd = dipoles.count
        let n = solution.elementCount
        return Array<Complex128>(unsafeUninitializedCapacity: nr * nd) { out, initialized in
            let outPtr = out.baseAddress.unsafelyUnwrapped
            evaluateDipoleField3D(wavenumber: wavenumber,
                                  dipoles: dipoles,
                                  receivers: receivers,
                                  output: outPtr,
                                  ldOut: nr)
            solution.pressure.withUnsafeBufferPointer { pBuf in
                solution.normalDerivative.withUnsafeBufferPointer { qBuf in
                    Geometry3D.evaluateDirectScatteredField(operator: linearOperator,
                                                            columns: nd,
                                                            pressure: pBuf.baseAddress.unsafelyUnwrapped, ldP: n,
                                                            normalDerivative: qBuf.baseAddress.unsafelyUnwrapped, ldQ: n,
                                                            receivers: receivers,
                                                            accumulate: true,
                                                            output: outPtr, ldOut: nr)
                }
            }
            initialized = nr * nd
        }
    }
}

extension BEM.Indirect where Space == Geometry3D {
    /// Solve boundary layer density for 3D oriented acoustic dipole sources in `Ω`.
    public func solve(dipoles: Array<BEM.DipoleSource3D>,
                      initialGuess: Array<Complex128>? = nil) throws -> Solution {
        let n = elementCount
        guard !dipoles.isEmpty else {
            return Solution(elementCount: n, rhsCount: 0, density: [])
        }
        let nd = dipoles.count
        let (positions, moments) = unpackDipoles3D(dipoles)
        var rhs = Array<Complex128>(repeating: .zero, count: n * nd)
        rhs.withUnsafeMutableBufferPointer { bBuf in
            assembleIndirectDipoleRHS3D(elements: linearOperator.elements,
                                        params: linearOperator.params,
                                        positions: positions,
                                        moments: moments,
                                        rhs: bBuf.baseAddress.unsafelyUnwrapped,
                                        ld: n)
        }
        let density = try preparedSolver.solve(rhsCount: nd, rhs: rhs, initialGuess: initialGuess)
        return Solution(elementCount: n, rhsCount: nd, density: density)
    }

    /// Solve and evaluate total pressure field (`p_inc + p_scat`) at `receivers` for 3D oriented acoustic dipoles
    /// (column-major `receivers.count × dipoles.count`).
    public func evaluate(receivers: Array<SIMD3<Float64>>,
                         dipoles: Array<BEM.DipoleSource3D>,
                         initialGuess: Array<Complex128>? = nil) throws -> Array<Complex128> {
        guard !receivers.isEmpty, !dipoles.isEmpty else { return [] }
        let solution = try solve(dipoles: dipoles, initialGuess: initialGuess)
        let nr = receivers.count
        let nd = dipoles.count
        let n = solution.elementCount
        return Array<Complex128>(unsafeUninitializedCapacity: nr * nd) { out, initialized in
            let outPtr = out.baseAddress.unsafelyUnwrapped
            evaluateDipoleField3D(wavenumber: wavenumber,
                                  dipoles: dipoles,
                                  receivers: receivers,
                                  output: outPtr,
                                  ldOut: nr)
            solution.density.withUnsafeBufferPointer { dBuf in
                Geometry3D.evaluateIndirectScatteredField(operator: linearOperator,
                                                          columns: nd,
                                                          density: dBuf.baseAddress.unsafelyUnwrapped, ldD: n,
                                                          receivers: receivers,
                                                          accumulate: true,
                                                          output: outPtr, ldOut: nr)
            }
            initialized = nr * nd
        }
    }
}

// MARK: - Vibro-Acoustic Panel & Aperture Radiation Impedance Matrix Extractor

extension BEM {
    /// Multi-port vibro-acoustic / soundhole-aperture radiation impedance matrix `Z(ω)` (`P × P`),
    /// extracted by solving the exterior 3D Helmholtz Direct BIE for `P` prescribed normal-velocity modes.
    ///
    /// - When `velocityModes[p]` is dimensionless (`v_n = φ_p * U_p`, `[m/s]`), `Z_{pq}` is mechanical
    ///   radiation impedance in `[N·s/m]` and `addedMass` is exterior fluid added mass in `[kg]`.
    /// - When `velocityModes[p]` is normalized by aperture area (`φ_p = 1 / S_p`, `[1/m^2]` for volume velocity `Q_p`),
    ///   `Z_{pq}` is acoustic radiation impedance in `[Pa·s/m^3]` and `addedMass` is acoustic inertance `ρ_0 Δℓ / S_p` in `[kg/m^4]`.
    public struct RadiationImpedanceMatrix: Sendable {
        public let portCount: Int
        public let elementCount: Int
        public let wavenumber: Complex128
        public let airDensity: Float64
        public let speedOfSound: Float64
        /// Row-major `P × P` symmetric complex impedance matrix `Z_{pq}(ω) = ∑_e A_e φ_p(e) p_q(e)` (`impedance[p * portCount + q]`).
        public let impedance: Array<Complex128>
        /// Column-major `elementCount × P` solved boundary surface pressure `p_q(e)` (`surfacePressure[q * elementCount + e]`).
        public let surfacePressure: Array<Complex128>

        @inlinable
        public subscript(row: Int, col: Int) -> Complex128 {
            precondition(row >= 0 && row < portCount && col >= 0 && col < portCount)
            return impedance[row * portCount + col]
        }

        /// Diagonal radiation resistance `Re(Z_{pp}) >= 0` for port `port`.
        @inlinable
        public func radiationResistance(port: Int) -> Float64 {
            precondition(port >= 0 && port < portCount)
            return impedance[port * portCount + port].real
        }

        /// Diagonal radiation reactance `Im(Z_{pp})` for port `port`.
        @inlinable
        public func radiationReactance(port: Int) -> Float64 {
            precondition(port >= 0 && port < portCount)
            return impedance[port * portCount + port].imag
        }

        /// Exterior air added mass (or acoustic inertance) `M_add(ω) = -Im(Z_{pp}) / ω` for port `port`.
        @inlinable
        public func addedMass(port: Int, omega: Float64) -> Float64 {
            precondition(port >= 0 && port < portCount)
            guard abs(omega) > 1e-30 else { return 0.0 }
            return -impedance[port * portCount + port].imag / omega
        }
    }

    /// Compute the `P × P` vibro-acoustic / aperture radiation impedance matrix `Z(k)` on a 3D boundary mesh
    /// (closed instrument body + optional soundhole aperture patches) for `P` prescribed normal-velocity profiles
    /// `velocityModes` (each of length `mesh.triangleCount`, positive into the acoustic domain `Ω`).
    ///
    /// Under the `exp(-i ω t)` Euler momentum relation `∇p = i ω ρ_0 v` (`ω = c_0 k`), unit port velocity `v_q = φ_q`
    /// into `Ω` imposes Neumann boundary flux `∂p/∂n_Ω = -i ω ρ_0 φ_q` (since `n_Ω` points outward from `Ω` into the body).
    /// Assembles all `P` boundary flux right-hand sides simultaneously, solves `BEM.Direct3D` (`rhsCount = P`),
    /// and integrates `Z_{pq}(ω) = ∑_e A_e φ_p(e) p_q(e)`.
    public static func computeRadiationImpedance<Solver: BEM.SolverStrategy>(
        mesh: Geometry3D.Mesh,
        velocityModes: Array<Array<Float64>>,
        wavenumber: Complex128,
        airDensity: Float64 = 1.204,
        speedOfSound: Float64 = 343.0,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
        solver: Solver
    ) throws -> RadiationImpedanceMatrix {
        try BEM.Direct<Geometry3D, Solver>.validateWavenumber(wavenumber)
        let tris = mesh.triangles
        guard !tris.isEmpty else {
            throw BEM.Error.emptyBoundary
        }
        let portCount = velocityModes.count
        for mode in velocityModes {
            guard mode.count == tris.count else {
                throw BEM.Error.parameterError
            }
        }

        // Low-frequency regularized Burton-Miller coupling:
        // Exterior irregular frequencies only exist above |k| * R_char >= pi. For |k| * R_char < 2,
        // standard beta = -i / k diverges as 1 / |k| -> inf and amplifies P0 polyhedral facet-kink error
        // in the hypersingular H operator into Re(Z). Tapering |beta| ~ |k| * R_char^2 / 4 for |k| * R_char < 2
        // preserves Im(k * beta) < 0 (strict uniqueness at all k > 0) while keeping Rayleigh O((ka)^2) resistance exact!
        var resolvedOptions = options
        if options.formulation == .burtonMiller {
            var lo = tris[0].v0
            var hi = tris[0].v0
            for tri in tris {
                lo = simd.min(lo, simd.min(tri.v0, simd.min(tri.v1, tri.v2)))
                hi = simd.max(hi, simd.max(tri.v0, simd.max(tri.v1, tri.v2)))
            }
            let span = hi - lo
            let rChar = max(1e-6, 0.5 * max(span.x, max(span.y, span.z)))
            let kr = wavenumber.magnitude * rChar
            if kr < 2.0 {
                let taper = 0.25 * kr * kr
                let regBeta = (Complex128(real: 0, imag: -1.0) / wavenumber) * taper
                resolvedOptions.formulation = .combined(beta: regBeta)
            }
        }

        let bem = try BEM.Direct3D<Solver>(
            wavenumber: wavenumber,
            boundaries: tris,
            condition: .rigid,
            options: resolvedOptions,
            solver: solver
        )
        let n = bem.elementCount
        guard portCount > 0 else {
            return RadiationImpedanceMatrix(
                portCount: 0,
                elementCount: n,
                wavenumber: wavenumber,
                airDensity: airDensity,
                speedOfSound: speedOfSound,
                impedance: [],
                surfacePressure: []
            )
        }

        // Map non-degenerate triangles cleanly to element indices
        var validTriIndices = Array<Int>()
        validTriIndices.reserveCapacity(n)
        for (idx, tri) in tris.enumerated() {
            if simd.length(simd.cross(tri.v1 - tri.v0, tri.v2 - tri.v0)) > 1e-15 {
                validTriIndices.append(idx)
            }
        }
        precondition(validTriIndices.count == n)

        // Assemble multi-RHS Neumann flux B[:, q] = (V + beta * (-0.5 I + K')) q_BEM[:, q],
        // using the exact operator identity A_dirichlet = -(V + beta * (-0.5 I + K')) => B = A_dirichlet * (-q_BEM),
        // where -q_BEM[:, q] = +i * omega * rho_0 * phi_q = +i * k * (rho_0 * c_0) * phi_q!
        let rhoC = max(1e-12, airDensity) * max(1e-6, speedOfSound)
        let iOmegaRho0 = Complex128(real: -wavenumber.imag * rhoC, imag: wavenumber.real * rhoC)

        var negQBEM = Array<Complex128>(repeating: .zero, count: n * portCount)
        for q in 0..<portCount {
            let mode = velocityModes[q]
            let colBase = q * n
            for e in 0..<n {
                let phi = mode[validTriIndices[e]]
                negQBEM[colBase + e] = iOmegaRho0 * phi
            }
        }

        let rhsOp = try Geometry3D.makeDirectOperator(
            wavenumber: wavenumber,
            boundaries: tris.lazy.map { ($0, BEM.BoundaryCondition.soft) },
            options: resolvedOptions,
            gpuTolerance: solver.gpuTolerance,
            on: solver.metalCommandQueue,
            serializer: solver.metalQueueSerializer,
            with: solver.metalCompiler
        )
        var rhs = Array<Complex128>(repeating: .zero, count: n * portCount)
        negQBEM.withUnsafeBufferPointer { xBuf in
            rhs.withUnsafeMutableBufferPointer { yBuf in
                rhsOp.multiply(accumulate: false,
                               transpose: CblasNoTrans,
                               columns: portCount,
                               x: xBuf.baseAddress.unsafelyUnwrapped, ldX: n,
                               y: yBuf.baseAddress.unsafelyUnwrapped, ldY: n)
            }
        }

        let pressure = try bem.preparedSolver.solve(rhsCount: portCount, rhs: rhs)
        let elems = bem.linearOperator.elements

        var zMat = Array<Complex128>(repeating: .zero, count: portCount * portCount)
        for p in 0..<portCount {
            let modeP = velocityModes[p]
            for q in 0..<portCount {
                let pColBase = q * n
                var sumRe = 0.0
                var sumIm = 0.0
                for e in 0..<n {
                    let w = elems[e].area * modeP[validTriIndices[e]]
                    let pq = pressure[pColBase + e]
                    sumRe = sumRe.addingProduct(w, pq.real)
                    sumIm = sumIm.addingProduct(w, pq.imag)
                }
                zMat[p * portCount + q] = Complex128(real: sumRe, imag: sumIm)
            }
        }

        return RadiationImpedanceMatrix(
            portCount: portCount,
            elementCount: n,
            wavenumber: wavenumber,
            airDensity: airDensity,
            speedOfSound: speedOfSound,
            impedance: zMat,
            surfacePressure: pressure
        )
    }

    /// Convenience real-wavenumber `k` [rad/m] overload of `computeRadiationImpedance`.
    public static func computeRadiationImpedance<Solver: BEM.SolverStrategy>(
        mesh: Geometry3D.Mesh,
        velocityModes: Array<Array<Float64>>,
        wavenumber: Float64,
        airDensity: Float64 = 1.204,
        speedOfSound: Float64 = 343.0,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
        solver: Solver
    ) throws -> RadiationImpedanceMatrix {
        try computeRadiationImpedance(
            mesh: mesh,
            velocityModes: velocityModes,
            wavenumber: Complex128(real: wavenumber, imag: 0),
            airDensity: airDensity,
            speedOfSound: speedOfSound,
            options: options,
            solver: solver
        )
    }

    /// Convenience angular-frequency `omega` [rad/s] overload (`k = omega / speedOfSound`) of `computeRadiationImpedance`.
    public static func computeRadiationImpedance<Solver: BEM.SolverStrategy>(
        mesh: Geometry3D.Mesh,
        velocityModes: Array<Array<Float64>>,
        omega: Float64,
        airDensity: Float64 = 1.204,
        speedOfSound: Float64 = 343.0,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller, normalOrientation: .intoDomain),
        solver: Solver
    ) throws -> RadiationImpedanceMatrix {
        let c0 = max(1e-6, speedOfSound)
        return try computeRadiationImpedance(
            mesh: mesh,
            velocityModes: velocityModes,
            wavenumber: Complex128(real: omega / c0, imag: 0),
            airDensity: airDensity,
            speedOfSound: c0,
            options: options,
            solver: solver
        )
    }

    /// Default Hybrid GMRES overload of `computeRadiationImpedance(wavenumber: Complex128)`.
    public static func computeRadiationImpedance(
        mesh: Geometry3D.Mesh,
        velocityModes: Array<Array<Float64>>,
        wavenumber: Complex128,
        airDensity: Float64 = 1.204,
        speedOfSound: Float64 = 343.0,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller, normalOrientation: .intoDomain)
    ) throws -> RadiationImpedanceMatrix {
        try computeRadiationImpedance(
            mesh: mesh,
            velocityModes: velocityModes,
            wavenumber: wavenumber,
            airDensity: airDensity,
            speedOfSound: speedOfSound,
            options: options,
            solver: .gmres
        )
    }

    /// Default Hybrid GMRES overload of `computeRadiationImpedance(wavenumber: Float64)`.
    public static func computeRadiationImpedance(
        mesh: Geometry3D.Mesh,
        velocityModes: Array<Array<Float64>>,
        wavenumber: Float64,
        airDensity: Float64 = 1.204,
        speedOfSound: Float64 = 343.0,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller, normalOrientation: .intoDomain)
    ) throws -> RadiationImpedanceMatrix {
        try computeRadiationImpedance(
            mesh: mesh,
            velocityModes: velocityModes,
            wavenumber: Complex128(real: wavenumber, imag: 0),
            airDensity: airDensity,
            speedOfSound: speedOfSound,
            options: options,
            solver: .gmres
        )
    }
}

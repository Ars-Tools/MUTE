//
//  BEM+Sweep3D.swift
//  MUTE — Multi-Wavenumber Batched 3D BEM Solver (`BEM.PreparedBoundary3D.solveIndirectSweep` & `solveDirectSweep`)
//         Dispatches 3D-Grid Metal 4 Multi-Wavenumber Batched Compute Kernels Overlapped with Multi-Core
//         CPU fp64 Near-Field CSR Evaluation, or Multi-Core Parallel CPU Frequency Chunking.
//
import Accelerate
import Acoustica
import Dispatch
import Foundation
import Metal
import Numerics
import simd

extension BEM.PreparedBoundary3D {
    private enum SweepRHSKind {
        case custom(rhsCount: Int, allRHS: Array<Complex128>)
        case monopoles(sources: Array<SIMD3<Float64>>)
        case dipoles(positions: Array<SIMD3<Float64>>, moments: Array<PSPDirectBEMComplex3>)

        var rhsCount: Int {
            switch self {
            case .custom(let c, _):     return c
            case .monopoles(let s):     return s.count
            case .dipoles(let p, _):    return p.count
            }
        }
    }

    // MARK: - Public Indirect 3D Sweeps

    /// Solve a multi-wavenumber 3D Indirect BEM sweep across `wavenumbers` in batched GPU/CPU chunks,
    /// reusing element geometry and Metal 4 buffers across all wavenumbers.
    public func solveIndirectSweep(
        wavenumbers: Array<Complex128>,
        rhsCount: Int = 1,
        condition: BEM.BoundaryCondition = .rigid,
        options: BEM.IndirectOptions = .init(formulation: .doubleLayer),
        batchSize: Int = 16,
        incident: (Complex128, Int, SIMD3<Float64>, SIMD3<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)
    ) throws -> Array<BEM.Indirect3D<Solver>.Solution> {
        guard !wavenumbers.isEmpty else { return [] }
        for k in wavenumbers { try BEM.Direct<Geometry3D, Solver>.validateWavenumber(k) }
        let (baseElems, baseParams) = prepareBaseGeometry(isDirect: false, firstK: wavenumbers[0], condition: condition,
                                                          directOptions: .init(), indirectOptions: options)
        let n = baseElems.count
        guard n > 0 else { throw BEM.Error.emptyBoundary }
        guard rhsCount > 0 else {
            return wavenumbers.map { _ in .init(elementCount: n, rhsCount: 0, density: []) }
        }

        let numK = wavenumbers.count
        let strideK = rhsCount * n
        var allRHS = Array<Complex128>(repeating: .zero, count: numK * strideK)
        for (kIdx, k) in wavenumbers.enumerated() {
            let kBase = kIdx * strideK
            for col in 0..<rhsCount {
                let colBase = kBase + col * n
                for i in 0..<n {
                    let el = baseElems[i]
                    let (pInc, dpdn) = incident(k, col, el.centroid, el.normal)
                    allRHS[colBase + i] = indirectRHSEntry3D(el, pInc: pInc, dpdn: dpdn)
                }
            }
        }
        let raw = try executeUnifiedSweep(isDirect: false, wavenumbers: wavenumbers,
                                          baseElements: baseElems, baseParams: baseParams,
                                          condition: condition, directOptions: .init(), indirectOptions: options,
                                          batchSize: max(1, batchSize),
                                          rhsSource: .custom(rhsCount: rhsCount, allRHS: allRHS))
        return raw.map { .init(elementCount: n, rhsCount: rhsCount, density: $0.unknowns) }
    }

    /// Solve a multi-wavenumber 3D Indirect BEM sweep for monopole point `sources`.
    public func solveIndirectSweep(
        wavenumbers: Array<Complex128>,
        sources: Array<SIMD3<Float64>>,
        condition: BEM.BoundaryCondition = .rigid,
        options: BEM.IndirectOptions = .init(formulation: .combined),
        batchSize: Int = 16
    ) throws -> Array<BEM.Indirect3D<Solver>.Solution> {
        guard !wavenumbers.isEmpty else { return [] }
        for k in wavenumbers { try BEM.Direct<Geometry3D, Solver>.validateWavenumber(k) }
        let (baseElems, baseParams) = prepareBaseGeometry(isDirect: false, firstK: wavenumbers[0], condition: condition,
                                                          directOptions: .init(), indirectOptions: options)
        let n = baseElems.count
        guard n > 0 else { throw BEM.Error.emptyBoundary }
        guard !sources.isEmpty else {
            return wavenumbers.map { _ in .init(elementCount: n, rhsCount: 0, density: []) }
        }
        let raw = try executeUnifiedSweep(isDirect: false, wavenumbers: wavenumbers,
                                          baseElements: baseElems, baseParams: baseParams,
                                          condition: condition, directOptions: .init(), indirectOptions: options,
                                          batchSize: max(1, batchSize),
                                          rhsSource: .monopoles(sources: sources))
        return raw.map { .init(elementCount: n, rhsCount: sources.count, density: $0.unknowns) }
    }

    /// Solve a multi-wavenumber 3D Indirect BEM sweep for 3D oriented acoustic `dipoles`.
    public func solveIndirectSweep(
        wavenumbers: Array<Complex128>,
        dipoles: Array<BEM.DipoleSource3D>,
        condition: BEM.BoundaryCondition = .rigid,
        options: BEM.IndirectOptions = .init(formulation: .combined),
        batchSize: Int = 16
    ) throws -> Array<BEM.Indirect3D<Solver>.Solution> {
        guard !wavenumbers.isEmpty else { return [] }
        for k in wavenumbers { try BEM.Direct<Geometry3D, Solver>.validateWavenumber(k) }
        let (baseElems, baseParams) = prepareBaseGeometry(isDirect: false, firstK: wavenumbers[0], condition: condition,
                                                          directOptions: .init(), indirectOptions: options)
        let n = baseElems.count
        guard n > 0 else { throw BEM.Error.emptyBoundary }
        guard !dipoles.isEmpty else {
            return wavenumbers.map { _ in .init(elementCount: n, rhsCount: 0, density: []) }
        }
        let (pos, mom) = unpackDipoles3D(dipoles)
        let raw = try executeUnifiedSweep(isDirect: false, wavenumbers: wavenumbers,
                                          baseElements: baseElems, baseParams: baseParams,
                                          condition: condition, directOptions: .init(), indirectOptions: options,
                                          batchSize: max(1, batchSize),
                                          rhsSource: .dipoles(positions: pos, moments: mom))
        return raw.map { .init(elementCount: n, rhsCount: dipoles.count, density: $0.unknowns) }
    }

    // MARK: - Public Direct 3D Sweeps

    /// Solve a multi-wavenumber 3D Direct BEM sweep across `wavenumbers` in batched GPU/CPU chunks,
    /// reusing element geometry and Metal 4 buffers across all wavenumbers.
    public func solveDirectSweep(
        wavenumbers: Array<Complex128>,
        rhsCount: Int = 1,
        condition: BEM.BoundaryCondition = .rigid,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller),
        batchSize: Int = 16,
        incident: (Complex128, Int, SIMD3<Float64>, SIMD3<Float64>) -> (pressure: Complex128, normalDerivative: Complex128)
    ) throws -> Array<BEM.Direct3D<Solver>.Solution> {
        guard !wavenumbers.isEmpty else { return [] }
        for k in wavenumbers { try BEM.Direct<Geometry3D, Solver>.validateWavenumber(k) }
        let (baseElems, baseParams) = prepareBaseGeometry(isDirect: true, firstK: wavenumbers[0], condition: condition,
                                                          directOptions: options, indirectOptions: .init())
        let n = baseElems.count
        guard n > 0 else { throw BEM.Error.emptyBoundary }
        guard rhsCount > 0 else {
            return wavenumbers.map { _ in .init(elementCount: n, rhsCount: 0, pressure: [], normalDerivative: []) }
        }

        let numK = wavenumbers.count
        let strideK = rhsCount * n
        var allRHS = Array<Complex128>(repeating: .zero, count: numK * strideK)
        for (kIdx, k) in wavenumbers.enumerated() {
            let beta = options.formulation.coupling(for: k)
            let kBase = kIdx * strideK
            var p = baseParams
            p.wavenumber = PSPDirectBEMComplex(re: k.real, im: k.imag)
            p.beta = PSPDirectBEMComplex(re: beta.real, im: beta.imag)
            for col in 0..<rhsCount {
                let colBase = kBase + col * n
                for i in 0..<n {
                    let el = baseElems[i]
                    let (pInc, dpdn) = incident(k, col, el.centroid, el.normal)
                    allRHS[colBase + i] = pInc + beta * dpdn
                }
            }
            baseElems.withUnsafeBufferPointer { elBuf in
                allRHS.withUnsafeMutableBufferPointer { bBuf in
                    bBuf.baseAddress.unsafelyUnwrapped.advanced(by: kBase).withMemoryRebound(
                        to: PSPDirectBEMComplex.self, capacity: strideK
                    ) { bPtr in
                        psp_direct_bem_3d_add_bc_rhs(elBuf.baseAddress.unsafelyUnwrapped, n, &p, rhsCount, bPtr, n)
                    }
                }
            }
        }
        let raw = try executeUnifiedSweep(isDirect: true, wavenumbers: wavenumbers,
                                          baseElements: baseElems, baseParams: baseParams,
                                          condition: condition, directOptions: options, indirectOptions: .init(),
                                          batchSize: max(1, batchSize),
                                          rhsSource: .custom(rhsCount: rhsCount, allRHS: allRHS))
        return raw.map { Self.unpackDirect(elements: baseElems, params: $0.params, rhsCount: rhsCount, unknowns: $0.unknowns) }
    }

    /// Solve a multi-wavenumber 3D Direct BEM sweep for monopole point `sources`.
    public func solveDirectSweep(
        wavenumbers: Array<Complex128>,
        sources: Array<SIMD3<Float64>>,
        condition: BEM.BoundaryCondition = .rigid,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller),
        batchSize: Int = 16
    ) throws -> Array<BEM.Direct3D<Solver>.Solution> {
        guard !wavenumbers.isEmpty else { return [] }
        for k in wavenumbers { try BEM.Direct<Geometry3D, Solver>.validateWavenumber(k) }
        let (baseElems, baseParams) = prepareBaseGeometry(isDirect: true, firstK: wavenumbers[0], condition: condition,
                                                          directOptions: options, indirectOptions: .init())
        let n = baseElems.count
        guard n > 0 else { throw BEM.Error.emptyBoundary }
        guard !sources.isEmpty else {
            return wavenumbers.map { _ in .init(elementCount: n, rhsCount: 0, pressure: [], normalDerivative: []) }
        }
        let raw = try executeUnifiedSweep(isDirect: true, wavenumbers: wavenumbers,
                                          baseElements: baseElems, baseParams: baseParams,
                                          condition: condition, directOptions: options, indirectOptions: .init(),
                                          batchSize: max(1, batchSize),
                                          rhsSource: .monopoles(sources: sources))
        return raw.map { Self.unpackDirect(elements: baseElems, params: $0.params, rhsCount: sources.count, unknowns: $0.unknowns) }
    }

    /// Solve a multi-wavenumber 3D Direct BEM sweep for 3D oriented acoustic `dipoles`.
    public func solveDirectSweep(
        wavenumbers: Array<Complex128>,
        dipoles: Array<BEM.DipoleSource3D>,
        condition: BEM.BoundaryCondition = .rigid,
        options: BEM.DirectOptions = .init(formulation: .burtonMiller),
        batchSize: Int = 16
    ) throws -> Array<BEM.Direct3D<Solver>.Solution> {
        guard !wavenumbers.isEmpty else { return [] }
        for k in wavenumbers { try BEM.Direct<Geometry3D, Solver>.validateWavenumber(k) }
        let (baseElems, baseParams) = prepareBaseGeometry(isDirect: true, firstK: wavenumbers[0], condition: condition,
                                                          directOptions: options, indirectOptions: .init())
        let n = baseElems.count
        guard n > 0 else { throw BEM.Error.emptyBoundary }
        guard !dipoles.isEmpty else {
            return wavenumbers.map { _ in .init(elementCount: n, rhsCount: 0, pressure: [], normalDerivative: []) }
        }
        let (pos, mom) = unpackDipoles3D(dipoles)
        let raw = try executeUnifiedSweep(isDirect: true, wavenumbers: wavenumbers,
                                          baseElements: baseElems, baseParams: baseParams,
                                          condition: condition, directOptions: options, indirectOptions: .init(),
                                          batchSize: max(1, batchSize),
                                          rhsSource: .dipoles(positions: pos, moments: mom))
        return raw.map { Self.unpackDirect(elements: baseElems, params: $0.params, rhsCount: dipoles.count, unknowns: $0.unknowns) }
    }

    // MARK: - Unified Batched GPU/CPU Execution Engine

    private struct RawSweepResult: @unchecked Sendable {
        let unknowns: Array<Complex128>
        let params: PSPDirectBEMParams
    }

    private func prepareBaseGeometry(isDirect: Bool,
                                     firstK: Complex128,
                                     condition: BEM.BoundaryCondition,
                                     directOptions: BEM.DirectOptions,
                                     indirectOptions: BEM.IndirectOptions) -> (Array<PSPDirectBEMElement3D>, PSPDirectBEMParams) {
        if isDirect {
            let beta = directOptions.formulation.coupling(for: firstK)
            return buildElements3D(wavenumber: firstK,
                                   boundaries: mesh.triangles.lazy.map { ($0, condition) },
                                   normalOrientation: directOptions.normalOrientation,
                                   quadrature: directOptions.quadrature,
                                   beta: beta,
                                   gpuTolerance: solverTemplate.gpuTolerance)
        } else {
            let (_, cK) = indirectOptions.formulation.coefficients(for: firstK)
            let betaHint: Complex128 = (cK.real != 0 || cK.imag != 0) ? 1 : .zero
            return buildElements3D(wavenumber: firstK,
                                   boundaries: mesh.triangles.lazy.map { ($0, condition) },
                                   normalOrientation: indirectOptions.normalOrientation,
                                   quadrature: indirectOptions.quadrature,
                                   beta: betaHint,
                                   gpuTolerance: solverTemplate.gpuTolerance)
        }
    }

    private func resolveSweepMetalEngine(mode: MetalBEM3DEngine.Mode,
                                         baseElements: Array<PSPDirectBEMElement3D>,
                                         baseParams: PSPDirectBEMParams,
                                         wavenumberCount: Int) -> MetalBEM3DEngine? {
        let gpuTol = solverTemplate.gpuTolerance
        let n = baseElements.count
        guard n > 0, gpuTol > 0 else { return nil }
        let standalone = gpuTol.isInfinite
        if !standalone && (n < 32 || n * wavenumberCount < 256) {
            return nil
        }

        sweepLock.lock()
        defer { sweepLock.unlock() }
        if let existing = sweepMetalEngine, existing.count == n {
            return existing
        }
        let dummyDiag = Array<Complex128>(repeating: .zero, count: n)
        let created = MetalBEM3DEngine(mode: mode,
                                       elements: baseElements,
                                       diagonal: dummyDiag,
                                       params: baseParams,
                                       standaloneAllPairs: standalone,
                                       on: solverTemplate.metalCommandQueue,
                                       serializer: solverTemplate.metalQueueSerializer,
                                       with: solverTemplate.metalCompiler)
        sweepMetalEngine = created
        return created
    }

    private static func populateWavenumberState(
        isDirect: Bool,
        k: Complex128,
        kIdx: Int,
        directOptions: BEM.DirectOptions,
        indirectOptions: BEM.IndirectOptions,
        rhsSource: SweepRHSKind,
        elements: inout Array<PSPDirectBEMElement3D>,
        params: inout PSPDirectBEMParams,
        ansatz: inout PSPIndirectBEMAnsatz,
        diagOut: UnsafeMutablePointer<Complex128>,
        invDiagOut: UnsafeMutablePointer<Complex128>,
        rhsOut: UnsafeMutablePointer<Complex128>
    ) -> MetalBEM3DEngine.BatchSpec {
        let n = elements.count
        let rhsCount = rhsSource.rhsCount
        let strideK = rhsCount * n
        params.wavenumber = PSPDirectBEMComplex(re: k.real, im: k.imag)

        let spec: MetalBEM3DEngine.BatchSpec
        if isDirect {
            let beta = directOptions.formulation.coupling(for: k)
            params.beta = PSPDirectBEMComplex(re: beta.real, im: beta.imag)
            let flags: UInt32 = (beta.real == 0 && beta.imag == 0) ? 0 : 1
            spec = .init(wavenumber: k, paramA: beta, paramB: .zero, flags: flags)
            elements.withUnsafeMutableBufferPointer { elBuf in
                _ = psp_direct_bem_3d_prepare(elBuf.baseAddress.unsafelyUnwrapped, n, &params)
                diagOut.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                    psp_direct_bem_3d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &params, dPtr)
                }
            }
            switch rhsSource {
            case .custom(_, let allRHS):
                for idx in 0..<strideK { rhsOut[idx] = allRHS[kIdx * strideK + idx] }
            case .monopoles(let srcs):
                let tmpOp = BEM.DirectOperator3D(elements: elements, diagonal: [], params: params,
                                                 gpuStandalone: true, nearRowStarts: [], nearColIndices: [], metalEngine: nil)
                Geometry3D.assembleDirectPointSourceRHS(operator: tmpOp, sources: srcs, rhs: rhsOut, ld: n)
                Geometry3D.addDirectBoundaryRHS(operator: tmpOp, columns: rhsCount, rhs: rhsOut, ld: n)
            case .dipoles(let pos, let mom):
                assembleDirectDipoleRHS3D(elements: elements, params: params, positions: pos, moments: mom, rhs: rhsOut, ld: n)
            }
        } else {
            let (cV, cK) = indirectOptions.formulation.coefficients(for: k)
            ansatz = PSPIndirectBEMAnsatz(c_V: PSPDirectBEMComplex(re: cV.real, im: cV.imag),
                                          c_K: PSPDirectBEMComplex(re: cK.real, im: cK.imag))
            let betaHint: Complex128 = (cK.real != 0 && cK.imag != 0) || cK.real != 0 || cK.imag != 0 ? 1 : .zero
            params.beta = PSPDirectBEMComplex(re: betaHint.real, im: betaHint.imag)
            let bitV: UInt32 = (cV.real == 0 && cV.imag == 0) ? 0 : 1
            let bitK: UInt32 = (cK.real == 0 && cK.imag == 0) ? 0 : 2
            spec = .init(wavenumber: k, paramA: cV, paramB: cK, flags: bitV | bitK)
            elements.withUnsafeMutableBufferPointer { elBuf in
                _ = psp_direct_bem_3d_prepare(elBuf.baseAddress.unsafelyUnwrapped, n, &params)
                diagOut.withMemoryRebound(to: PSPDirectBEMComplex.self, capacity: n) { dPtr in
                    psp_indirect_bem_3d_diagonal(elBuf.baseAddress.unsafelyUnwrapped, n, &params, &ansatz, dPtr)
                }
            }
            switch rhsSource {
            case .custom(_, let allRHS):
                for idx in 0..<strideK { rhsOut[idx] = allRHS[kIdx * strideK + idx] }
            case .monopoles(let srcs):
                let tmpOp = BEM.IndirectOperator3D(elements: elements, diagonal: [], params: params, ansatz: ansatz,
                                                   gpuStandalone: true, nearRowStarts: [], nearColIndices: [], metalEngine: nil)
                Geometry3D.assembleIndirectPointSourceRHS(operator: tmpOp, sources: srcs, rhs: rhsOut, ld: n)
            case .dipoles(let pos, let mom):
                assembleIndirectDipoleRHS3D(elements: elements, params: params, positions: pos, moments: mom, rhs: rhsOut, ld: n)
            }
        }

        for i in 0..<n {
            let d = diagOut[i]
            let m2 = d.magnitudeSquared
            invDiagOut[i] = m2 > 1e-30 ? d.conj / m2 : 1
        }
        return spec
    }

    private func executeUnifiedSweep(
        isDirect: Bool,
        wavenumbers: Array<Complex128>,
        baseElements: Array<PSPDirectBEMElement3D>,
        baseParams: PSPDirectBEMParams,
        condition: BEM.BoundaryCondition,
        directOptions: BEM.DirectOptions,
        indirectOptions: BEM.IndirectOptions,
        batchSize: Int,
        rhsSource: SweepRHSKind
    ) throws -> Array<RawSweepResult> {
        let numK = wavenumbers.count
        let n = baseElements.count
        let rhsCount = rhsSource.rhsCount
        let strideK = rhsCount * n

        // Non-GMRES strategies (e.g. BEM.LU): parallel multi-core solve across wavenumbers
        guard let gmresConfig = solverTemplate as? BEM.GMRES else {
            let resultsBox = UnsafeMutableBufferPointer<RawSweepResult?>.allocate(capacity: numK)
            resultsBox.initialize(repeating: nil)
            defer { resultsBox.deinitialize(); resultsBox.deallocate() }
            let errLock = NSLock()
            nonisolated(unsafe) var firstErr: (any Swift.Error)? = nil
            nonisolated(unsafe) let boxPtr = resultsBox.baseAddress!

            DispatchQueue.concurrentPerform(iterations: numK) { kIdx in
                errLock.lock()
                let failed = (firstErr != nil)
                errLock.unlock()
                if failed { return }
                do {
                    let k = wavenumbers[kIdx]
                    var elems = baseElements
                    var params = baseParams
                    var ansatz = PSPIndirectBEMAnsatz(c_V: PSPDirectBEMComplex(re: 0, im: 0),
                                                      c_K: PSPDirectBEMComplex(re: 0, im: 0))
                    var diag = Array<Complex128>(repeating: .zero, count: n)
                    var invD = Array<Complex128>(repeating: .zero, count: n)
                    var rhs = Array<Complex128>(repeating: .zero, count: strideK)
                    _ = diag.withUnsafeMutableBufferPointer { dBuf in
                        invD.withUnsafeMutableBufferPointer { iBuf in
                            rhs.withUnsafeMutableBufferPointer { rBuf in
                                Self.populateWavenumberState(
                                    isDirect: isDirect, k: k, kIdx: kIdx,
                                    directOptions: directOptions, indirectOptions: indirectOptions, rhsSource: rhsSource,
                                    elements: &elems, params: &params, ansatz: &ansatz,
                                    diagOut: dBuf.baseAddress.unsafelyUnwrapped,
                                    invDiagOut: iBuf.baseAddress.unsafelyUnwrapped,
                                    rhsOut: rBuf.baseAddress.unsafelyUnwrapped
                                )
                            }
                        }
                    }
                    let u: Array<Complex128>
                    if isDirect {
                        let op = BEM.DirectOperator3D(elements: elems, diagonal: diag, params: params,
                                                      gpuStandalone: false, nearRowStarts: [], nearColIndices: [], metalEngine: nil)
                        let prep = try solverTemplate.prepare(operator: op)
                        u = try prep.solve(rhsCount: rhsCount, rhs: rhs)
                    } else {
                        let op = BEM.IndirectOperator3D(elements: elems, diagonal: diag, params: params, ansatz: ansatz,
                                                        gpuStandalone: false, nearRowStarts: [], nearColIndices: [], metalEngine: nil)
                        let prep = try solverTemplate.prepare(operator: op)
                        u = try prep.solve(rhsCount: rhsCount, rhs: rhs)
                    }
                    boxPtr[kIdx] = RawSweepResult(unknowns: u, params: params)
                } catch {
                    errLock.lock()
                    if firstErr == nil { firstErr = error }
                    errLock.unlock()
                }
            }
            if let err = firstErr { throw err }
            return (0..<numK).map { resultsBox[$0]! }
        }

        let standalone = gmresConfig.gpuTolerance.isInfinite
        let initMode: MetalBEM3DEngine.Mode
        if isDirect {
            initMode = .direct(beta: directOptions.formulation.coupling(for: wavenumbers[0]))
        } else {
            let (cV0, cK0) = indirectOptions.formulation.coefficients(for: wavenumbers[0])
            initMode = .indirect(cV: cV0, cK: cK0)
        }
        let metalEngine = resolveSweepMetalEngine(mode: initMode,
                                                  baseElements: baseElements,
                                                  baseParams: baseParams,
                                                  wavenumberCount: numK)

        // CPU fp64 parallel multi-wavenumber sweep across Apple Silicon P-cores
        guard let engine = metalEngine else {
            let outBox = UnsafeMutableBufferPointer<RawSweepResult?>.allocate(capacity: numK)
            outBox.initialize(repeating: nil)
            defer { outBox.deinitialize(); outBox.deallocate() }
            let errLock = NSLock()
            nonisolated(unsafe) var firstErr: (any Swift.Error)? = nil
            nonisolated(unsafe) let outPtr = outBox.baseAddress!

            DispatchQueue.concurrentPerform(iterations: numK) { kIdx in
                errLock.lock()
                let failed = (firstErr != nil)
                errLock.unlock()
                if failed { return }
                do {
                    let k = wavenumbers[kIdx]
                    var elems = baseElements
                    var params = baseParams
                    var ansatz = PSPIndirectBEMAnsatz(c_V: PSPDirectBEMComplex(re: 0, im: 0),
                                                      c_K: PSPDirectBEMComplex(re: 0, im: 0))
                    var diag = Array<Complex128>(repeating: .zero, count: n)
                    var invD = Array<Complex128>(repeating: .zero, count: n)
                    var rhs = Array<Complex128>(repeating: .zero, count: strideK)
                    _ = diag.withUnsafeMutableBufferPointer { dBuf in
                        invD.withUnsafeMutableBufferPointer { iBuf in
                            rhs.withUnsafeMutableBufferPointer { rBuf in
                                Self.populateWavenumberState(
                                    isDirect: isDirect, k: k, kIdx: kIdx,
                                    directOptions: directOptions, indirectOptions: indirectOptions, rhsSource: rhsSource,
                                    elements: &elems, params: &params, ansatz: &ansatz,
                                    diagOut: dBuf.baseAddress.unsafelyUnwrapped,
                                    invDiagOut: iBuf.baseAddress.unsafelyUnwrapped,
                                    rhsOut: rBuf.baseAddress.unsafelyUnwrapped
                                )
                            }
                        }
                    }
                    let u: Array<Complex128>
                    if isDirect {
                        let op = BEM.DirectOperator3D(elements: elems, diagonal: diag, params: params,
                                                      gpuStandalone: false, nearRowStarts: [], nearColIndices: [], metalEngine: nil)
                        u = try invD.withUnsafeBufferPointer { iBuf in
                            try rhs.withUnsafeBufferPointer { rBuf in
                                try BatchedGMRES3D.solveBatch(count: n, batchCount: 1, rhsCount: rhsCount, config: gmresConfig,
                                                              inverseDiagonals: iBuf, rhs: rBuf) { _, xPtr, yPtr in
                                    op.multiply(accumulate: false, transpose: CblasNoTrans, columns: rhsCount,
                                                x: xPtr, ldX: n, y: yPtr, ldY: n)
                                }
                            }
                        }
                    } else {
                        let op = BEM.IndirectOperator3D(elements: elems, diagonal: diag, params: params, ansatz: ansatz,
                                                        gpuStandalone: false, nearRowStarts: [], nearColIndices: [], metalEngine: nil)
                        u = try invD.withUnsafeBufferPointer { iBuf in
                            try rhs.withUnsafeBufferPointer { rBuf in
                                try BatchedGMRES3D.solveBatch(count: n, batchCount: 1, rhsCount: rhsCount, config: gmresConfig,
                                                              inverseDiagonals: iBuf, rhs: rBuf) { _, xPtr, yPtr in
                                    op.multiply(accumulate: false, transpose: CblasNoTrans, columns: rhsCount,
                                                x: xPtr, ldX: n, y: yPtr, ldY: n)
                                }
                            }
                        }
                    }
                    outPtr[kIdx] = RawSweepResult(unknowns: u, params: params)
                } catch {
                    errLock.lock()
                    if firstErr == nil { firstErr = error }
                    errLock.unlock()
                }
            }
            if let err = firstErr { throw err }
            return (0..<numK).map { outBox[$0]! }
        }

        // Metal 4 3D-Grid Batched GPU + Concurrent Multi-Core CPU CSR Near-Field Path
        var results = Array<RawSweepResult>()
        results.reserveCapacity(numK)
        var cachedRadiiSq: Array<Float32> = []
        var cachedNearRows: Array<Int> = []
        var cachedNearCols: Array<Int32> = []

        var start = 0
        while start < numK {
            let bCount = min(batchSize, numK - start)
            var batchElems = Array<Array<PSPDirectBEMElement3D>>(repeating: baseElements, count: bCount)
            var batchParams = Array<PSPDirectBEMParams>(repeating: baseParams, count: bCount)
            var batchAnsatz = Array<PSPIndirectBEMAnsatz>(repeating: PSPIndirectBEMAnsatz(
                c_V: PSPDirectBEMComplex(re: 0, im: 0),
                c_K: PSPDirectBEMComplex(re: 0, im: 0)
            ), count: bCount)
            var batchDiags = Array<Complex128>(repeating: .zero, count: bCount * n)
            var batchInvDiags = Array<Complex128>(repeating: .zero, count: bCount * n)
            var batchRHS = Array<Complex128>(repeating: .zero, count: bCount * strideK)
            var specs = Array<MetalBEM3DEngine.BatchSpec>(repeating: .init(wavenumber: .zero, paramA: .zero, paramB: .zero, flags: 0),
                                                          count: bCount)

            nonisolated(unsafe) let elemsPtr = batchElems.withUnsafeMutableBufferPointer { $0.baseAddress! }
            nonisolated(unsafe) let paramsPtr = batchParams.withUnsafeMutableBufferPointer { $0.baseAddress! }
            nonisolated(unsafe) let ansatzPtr = batchAnsatz.withUnsafeMutableBufferPointer { $0.baseAddress! }
            nonisolated(unsafe) let diagsPtr = batchDiags.withUnsafeMutableBufferPointer { $0.baseAddress! }
            nonisolated(unsafe) let invDiagsPtr = batchInvDiags.withUnsafeMutableBufferPointer { $0.baseAddress! }
            nonisolated(unsafe) let rhsPtr = batchRHS.withUnsafeMutableBufferPointer { $0.baseAddress! }
            nonisolated(unsafe) let specsPtr = specs.withUnsafeMutableBufferPointer { $0.baseAddress! }

            let startSnap = start
            DispatchQueue.concurrentPerform(iterations: bCount) { b in
                let kIdx = startSnap + b
                specsPtr[b] = Self.populateWavenumberState(
                    isDirect: isDirect, k: wavenumbers[kIdx], kIdx: kIdx,
                    directOptions: directOptions, indirectOptions: indirectOptions, rhsSource: rhsSource,
                    elements: &elemsPtr[b], params: &paramsPtr[b], ansatz: &ansatzPtr[b],
                    diagOut: diagsPtr.advanced(by: b * n),
                    invDiagOut: invDiagsPtr.advanced(by: b * n),
                    rhsOut: rhsPtr.advanced(by: b * strideK)
                )
            }

            var maxKIdx = 0
            var maxKMagSq = -1.0
            for b in 0..<bCount {
                let m2 = wavenumbers[start + b].magnitudeSquared
                if m2 > maxKMagSq { maxKMagSq = m2; maxKIdx = b }
            }

            var sharedRadiiSq = Array<Float32>(repeating: -1.0, count: n)
            if !standalone {
                for j in 0..<n { sharedRadiiSq[j] = batchElems[maxKIdx][j].r_hybrid_sq_f32 }
                for b in 0..<bCount {
                    for j in 0..<n { batchElems[b][j].r_hybrid_sq_f32 = sharedRadiiSq[j] }
                }
                if sharedRadiiSq != cachedRadiiSq {
                    let csr = buildNearCSR3D(elements: batchElems[maxKIdx], params: batchParams[maxKIdx])
                    cachedRadiiSq = sharedRadiiSq
                    cachedNearRows = csr.rows
                    cachedNearCols = csr.cols
                }
            }

            let prepOK = sharedRadiiSq.withUnsafeBufferPointer { rSqBuf in
                batchDiags.withUnsafeBufferPointer { dBuf in
                    engine.prepareBatch(sharedHybridRadiiSq: standalone ? nil : rSqBuf,
                                        standaloneAllPairs: standalone,
                                        diagonals: dBuf, specs: specs, columns: rhsCount)
                }
            }
            guard prepOK else { throw BEM.Error.internalError }

            let nearRows = cachedNearRows
            let nearCols = cachedNearCols
            let elemsSnap = batchElems
            let paramsSnap = batchParams
            let ansatzSnap = batchAnsatz
            let diagsSnap = batchDiags

            let batchUnknowns = try batchInvDiags.withUnsafeBufferPointer { invBuf in
                try batchRHS.withUnsafeBufferPointer { rBuf in
                    try BatchedGMRES3D.solveBatch(
                        count: n, batchCount: bCount, rhsCount: rhsCount, config: gmresConfig,
                        inverseDiagonals: invBuf, rhs: rBuf
                    ) { activeMask, xPtr, yPtr in
                        if standalone {
                            _ = engine.matvecBatch(isDirect: isDirect, includeDiag: true, accumulate: false,
                                                   batchCount: bCount, columns: rhsCount, activeMask: activeMask,
                                                   x: xPtr, y: yPtr)
                        } else {
                            let activeIndices = (0..<bCount).filter { activeMask[$0] }
                            _ = engine.matvecBatch(isDirect: isDirect, includeDiag: false, accumulate: false,
                                                   batchCount: bCount, columns: rhsCount, activeMask: activeMask,
                                                   x: xPtr, y: yPtr) {
                                // Each `psp_*_matvec_near_csr` already parallelizes internally across CPU cores via `dispatch_apply_f`,
                                // avoiding nested GCD thread-pool contention while overlapping GPU far-field execution.
                                for b in activeIndices {
                                    let base = b * strideK
                                    elemsSnap[b].withUnsafeBufferPointer { elBuf in
                                        diagsSnap.withUnsafeBufferPointer { allDBuf in
                                            nearRows.withUnsafeBufferPointer { rStarts in
                                                nearCols.withUnsafeBufferPointer { cInds in
                                                    allDBuf.baseAddress.unsafelyUnwrapped.advanced(by: b * n).withMemoryRebound(
                                                        to: PSPDirectBEMComplex.self, capacity: n
                                                    ) { dPtr in
                                                        xPtr.advanced(by: base).withMemoryRebound(
                                                            to: PSPDirectBEMComplex.self, capacity: strideK
                                                        ) { xSub in
                                                            yPtr.advanced(by: base).withMemoryRebound(
                                                                to: PSPDirectBEMComplex.self, capacity: strideK
                                                            ) { ySub in
                                                                var p = paramsSnap[b]
                                                                if isDirect {
                                                                    psp_direct_bem_3d_matvec_near_csr(
                                                                        elBuf.baseAddress.unsafelyUnwrapped, dPtr, n, &p,
                                                                        rStarts.baseAddress.unsafelyUnwrapped, cInds.baseAddress,
                                                                        false, rhsCount, xSub, n, ySub, n
                                                                    )
                                                                } else {
                                                                    var a = ansatzSnap[b]
                                                                    psp_indirect_bem_3d_matvec_near_csr(
                                                                        elBuf.baseAddress.unsafelyUnwrapped, dPtr, n, &p, &a,
                                                                        rStarts.baseAddress.unsafelyUnwrapped, cInds.baseAddress,
                                                                        false, rhsCount, xSub, n, ySub, n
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
                            }
                        }
                    }
                }
            }

            for b in 0..<bCount {
                let slice = Array(batchUnknowns[(b * strideK)..<((b + 1) * strideK)])
                results.append(RawSweepResult(unknowns: slice, params: batchParams[b]))
            }
            start += bCount
        }
        return results
    }

    private static func unpackDirect(elements: Array<PSPDirectBEMElement3D>,
                                     params: PSPDirectBEMParams,
                                     rhsCount: Int,
                                     unknowns: Array<Complex128>) -> BEM.Direct3D<Solver>.Solution {
        let n = elements.count
        let tmpOp = BEM.DirectOperator3D(elements: elements, diagonal: [], params: params,
                                         gpuStandalone: true, nearRowStarts: [], nearColIndices: [], metalEngine: nil)
        var pressure = Array<Complex128>(repeating: .zero, count: n * rhsCount)
        var normalDerivative = Array<Complex128>(repeating: .zero, count: n * rhsCount)
        unknowns.withUnsafeBufferPointer { uBuf in
            pressure.withUnsafeMutableBufferPointer { pBuf in
                normalDerivative.withUnsafeMutableBufferPointer { qBuf in
                    Geometry3D.unpackDirectBoundarySolution(operator: tmpOp,
                                                            columns: rhsCount,
                                                            unknowns: uBuf.baseAddress.unsafelyUnwrapped, ldU: n,
                                                            pressure: pBuf.baseAddress.unsafelyUnwrapped, ldP: n,
                                                            normalDerivative: qBuf.baseAddress.unsafelyUnwrapped, ldQ: n)
                }
            }
        }
        return .init(elementCount: n, rhsCount: rhsCount, pressure: pressure, normalDerivative: normalDerivative)
    }
}

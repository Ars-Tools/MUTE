//
//  BEM+OpenScreenCQ+Cache.swift
//  MUTE — Receiver-Independent Open-Screen CQ-BEM Panel Jump-Density (`μ̃`) Two-Stage API
//         & Thread-Safe Exact-Key `Synchronization.Mutex` LRU Cache (`BEM.OpenScreenCQCache`).
//
import Accelerate
import Acoustica
import DSP
import Foundation
import Numerics
import Synchronization
import simd

extension BEM {
    /// Immutable solved `fp64` panel jump-density tensor `μ̃(s_q, zone, panel)` across all active CQ frequency bins,
    /// paired with the exact receiver-independent physical problem key.
    ///
    /// Moving microphones (or changing `rimDetours`, `advanceSeconds`, `baffleCutoffRadPerSec`, or `enclosure`)
    /// leaves `μ̃` 100% invariant, allowing `BEM.synthesizeOpenScreenCQ(solved:receivers:...)` to evaluate the
    /// Johnston `5×5` `sinh` radiation quadrature + CQ-IFFT directly with zero GMRES iterations and zero GPU dispatches.
    public struct OpenScreenSolvedDensities: Sendable, Equatable {
        /// Exact problem key uniquely determining `μ̃` (compared via exact `Equatable`, never lossy hash-only matching).
        public struct Key: Sendable, Equatable {
            public let panels: Array<OpenScreenPanel3D>
            public let sources: Array<BaffledVolumeSource3D>
            public let sampleRate: Float64
            public let firLength: Int
            public let laplaceDamping: Float64
            public let maxFrequencyHz: Float64
            public let speedOfSound: Float64
            public let airDensity: Float64

            public init(panels: Array<OpenScreenPanel3D>,
                        sources: Array<BaffledVolumeSource3D>,
                        sampleRate: Float64,
                        firLength: Int,
                        laplaceDamping: Float64,
                        maxFrequencyHz: Float64,
                        speedOfSound: Float64,
                        airDensity: Float64) {
                self.panels = panels
                self.sources = sources
                self.sampleRate = sampleRate
                self.firLength = firLength
                self.laplaceDamping = laplaceDamping
                self.maxFrequencyHz = maxFrequencyHz
                self.speedOfSound = speedOfSound
                self.airDensity = airDensity
            }
        }

        public let key: Key
        public let numActiveWavenumbers: Int
        public let numSources: Int
        public let numPanels: Int
        /// Flattened row-major complex `fp64` panel jump densities `μ̃[activeBin, source, panel]`
        /// of length `numActiveWavenumbers * numSources * numPanels` (`16` bytes per entry).
        public let densities: Array<Complex128>

        public init(key: Key,
                    numActiveWavenumbers: Int,
                    numSources: Int,
                    numPanels: Int,
                    densities: Array<Complex128>) {
            self.key = key
            self.numActiveWavenumbers = numActiveWavenumbers
            self.numSources = numSources
            self.numPanels = numPanels
            self.densities = densities
        }

        @inlinable public var panels: Array<OpenScreenPanel3D> { key.panels }
        @inlinable public var sources: Array<BaffledVolumeSource3D> { key.sources }
        @inlinable public var sampleRate: Float64 { key.sampleRate }
        @inlinable public var firLength: Int { key.firLength }
        @inlinable public var laplaceDamping: Float64 { key.laplaceDamping }
        @inlinable public var maxFrequencyHz: Float64 { key.maxFrequencyHz }
        @inlinable public var speedOfSound: Float64 { key.speedOfSound }
        @inlinable public var airDensity: Float64 { key.airDensity }

        /// Exact byte footprint of the cached `fp64` `densities` buffer (`numActiveWavenumbers * numSources * numPanels * 16`).
        @inlinable
        public var byteCount: Int {
            densities.count * MemoryLayout<Complex128>.stride
        }

        @usableFromInline
        internal static func makeKey(
            panels: Array<OpenScreenPanel3D>,
            sources: Array<BaffledVolumeSource3D>,
            sampleRate: Float64,
            firLength: Int?,
            laplaceDamping: Float64?,
            maxFrequencyHz: Float64?,
            speedOfSound: Float64,
            airDensity: Float64?
        ) -> Key {
            precondition(!sources.isEmpty)
            let fs = (sampleRate.isFinite && sampleRate > 0.0) ? sampleRate : 48_000.0
            let resolvedFIR = firLength ?? recommendedOpenScreenFIRLength(sampleRate: fs)
            precondition(resolvedFIR >= MIMOConvolver.minFIRLength
                         && resolvedFIR <= MIMOConvolver.maxSupportedFIRLength
                         && (resolvedFIR & (resolvedFIR - 1)) == 0)
            let c0 = (speedOfSound.isFinite && speedOfSound > 0.0) ? max(1.0, speedOfSound) : 343.0
            let rawRho = airDensity ?? sources.first?.airDensity ?? 1.204
            let rho0 = (rawRho.isFinite && rawRho > 0.0) ? max(1e-6, rawRho) : 1.204
            let tFFT = Float64(resolvedFIR) / fs
            let sigma: Float64
            if let laplaceDamping, laplaceDamping.isFinite, laplaceDamping > 0.0 {
                sigma = laplaceDamping
            } else {
                sigma = 1.5 / tFFT
            }
            let fNyq = 0.5 * fs
            let fMax: Float64
            if let maxFrequencyHz, maxFrequencyHz.isFinite, maxFrequencyHz > 0.0 {
                fMax = min(maxFrequencyHz, fNyq)
            } else {
                fMax = fNyq
            }
            return Key(
                panels: panels,
                sources: sources,
                sampleRate: fs,
                firLength: resolvedFIR,
                laplaceDamping: sigma,
                maxFrequencyHz: fMax,
                speedOfSound: c0,
                airDensity: rho0
            )
        }
    }

    /// Thread-safe, exact-key LRU cache for `OpenScreenSolvedDensities` backed by `Synchronization.Mutex`.
    /// Defaults to `capacity = 2` entries so A/B preset or lid-angle comparisons never thrash.
    public final class OpenScreenCQCache: Sendable {
        private struct State: Sendable {
            var entries: Array<OpenScreenSolvedDensities> = []
            var hits: Int = 0
            var misses: Int = 0
        }

        public let capacity: Int
        private let state: Mutex<State> = .init(.init())

        public init(capacity: Int = 2) {
            self.capacity = max(1, capacity)
        }

        /// Current number of cached `OpenScreenSolvedDensities` entries (`0 ... capacity`).
        public var count: Int {
            state.withLock(\.entries.count)
        }

        /// Total number of exact-key cache hits since initialization or last `clear(resetStats: true)`.
        public var hits: Int {
            state.withLock(\.hits)
        }

        /// Total number of cache misses since initialization or last `clear(resetStats: true)`.
        public var misses: Int {
            state.withLock(\.misses)
        }

        /// Total byte footprint of all currently cached `densities` buffers.
        public var totalBytes: Int {
            state.withLock { $0.entries.reduce(0) { $0 + $1.byteCount } }
        }

        /// Remove all cached entries (and reset hit/miss counters when `resetStats` is `true`).
        public func clear(resetStats: Bool = true) {
            state.withLock { s in
                s.entries.removeAll(keepingCapacity: true)
                if resetStats {
                    s.hits = 0
                    s.misses = 0
                }
            }
        }

        /// Look up `key` using exact `Equatable` matching (`entry.key == key`), promoting a hit to MRU.
        public func lookup(_ key: OpenScreenSolvedDensities.Key) -> OpenScreenSolvedDensities? {
            state.withLock { s in
                if let idx = s.entries.firstIndex(where: { $0.key == key }) {
                    s.hits += 1
                    let found = s.entries[idx]
                    if idx > 0 {
                        s.entries.remove(at: idx)
                        s.entries.insert(found, at: 0)
                    }
                    return found
                }
                s.misses += 1
                return nil
            }
        }

        /// Insert or refresh `solved` as the most-recently-used entry, evicting the least-recently-used entry if full.
        public func store(_ solved: OpenScreenSolvedDensities) {
            state.withLock { s in
                if let idx = s.entries.firstIndex(where: { $0.key == solved.key }) {
                    s.entries.remove(at: idx)
                }
                s.entries.insert(solved, at: 0)
                if s.entries.count > capacity {
                    s.entries.removeLast(s.entries.count - capacity)
                }
            }
        }
    }

    // MARK: - Two-Stage Open-Screen CQ-BEM API

    /// Stage 1 (Receiver-Independent): Solve the boundary jump densities `μ̃(s_q, zone, panel)` across all active
    /// Laplace-shifted CQ wavenumbers (`0 .. maxFrequencyHz`) via Metal 4 2-slot pipelined Batched GMRES or CPU LAPACK `zgesv_`.
    public static func solveOpenScreenCQDensities<Solver: BEM.SolverStrategy>(
        panels: Array<OpenScreenPanel3D>,
        sources: Array<BaffledVolumeSource3D>,
        sampleRate: Float64 = 48_000.0,
        firLength: Int? = nil,
        laplaceDamping: Float64? = nil,
        maxFrequencyHz: Float64? = nil,
        speedOfSound: Float64 = 343.0,
        airDensity: Float64? = nil,
        solver: Solver
    ) throws -> OpenScreenSolvedDensities {
        let key = OpenScreenSolvedDensities.makeKey(
            panels: panels,
            sources: sources,
            sampleRate: sampleRate,
            firLength: firLength,
            laplaceDamping: laplaceDamping,
            maxFrequencyHz: maxFrequencyHz,
            speedOfSound: speedOfSound,
            airDensity: airDensity
        )
        return try solveOpenScreenCQDensities(key: key, solver: solver)
    }

    internal static func solveOpenScreenCQDensities<Solver: BEM.SolverStrategy>(
        key: OpenScreenSolvedDensities.Key,
        solver: Solver
    ) throws -> OpenScreenSolvedDensities {
        BEM.installKSPHooks()
        assert(MemoryLayout<Complex128>.stride == MemoryLayout<DSPDoubleComplex>.stride)
        let cPanels = key.panels.map(\.cPanel)
        let cSources = key.sources.map(\.position)
        let zCount = cSources.count
        let nPan = cPanels.count

        var cfg = PSPOpenScreenCQConfig(
            sample_rate_hz: key.sampleRate,
            fir_length: Int32(key.firLength),
            speed_of_sound_m_s: key.speedOfSound,
            air_density_kg_m3: key.airDensity,
            advance_seconds: 0.0,
            laplace_damping_s_inv: key.laplaceDamping,
            max_frequency_hz: key.maxFrequencyHz,
            baffle_cutoff_rad_s: 0.0,
            enclosure_closed_weight: 0.0,
            enclosure_cutoff_rad_s: 0.0,
            enclosure_lp_scale: 0.52
        )

        let planOpt: OpaquePointer? = cSources.withUnsafeBufferPointer { srcBuf in
            let srcPtr = srcBuf.baseAddress.unsafelyUnwrapped
            if cPanels.isEmpty {
                return psp_open_screen_cq_operator_plan_create(&cfg, nil, 0, srcPtr, Int32(zCount))
            } else {
                return cPanels.withUnsafeBufferPointer { panBuf in
                    psp_open_screen_cq_operator_plan_create(&cfg, panBuf.baseAddress, Int32(nPan), srcPtr, Int32(zCount))
                }
            }
        }
        guard let plan = planOpt else {
            throw BEM.Error.internalError
        }
        defer { psp_open_screen_cq_plan_destroy(plan) }

        let nAct = Int(psp_open_screen_cq_plan_active_bin_count(plan))
        let totalElems = nAct * zCount * nPan
        guard nPan > 0 && totalElems > 0 else {
            return OpenScreenSolvedDensities(
                key: key,
                numActiveWavenumbers: nAct,
                numSources: zCount,
                numPanels: nPan,
                densities: []
            )
        }

        if solver.gpuTolerance > 0.0 {
            let gmresCfg = (solver as? BEM.GMRES) ?? BEM.GMRES(
                tolerance: solver.gpuTolerance,
                on: solver.metalCommandQueue,
                serializer: solver.metalQueueSerializer,
                with: solver.metalCompiler
            )
            if let engine = MetalOpenScreenCQEngine(
                plan: plan,
                on: solver.metalCommandQueue,
                serializer: solver.metalQueueSerializer,
                with: solver.metalCompiler
            ), let gpuMu = engine.solveAllActiveBins(plan: plan, gmresConfig: gmresCfg), gpuMu.count == totalElems {
                let densities = Array<Complex128>(unsafeUninitializedCapacity: totalElems) { dst, initialized in
                    gpuMu.withUnsafeBufferPointer { src in
                        dst.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: totalElems) { dstC in
                            dstC.update(from: src.baseAddress!, count: totalElems)
                        }
                    }
                    initialized = totalElems
                }
                return OpenScreenSolvedDensities(
                    key: key,
                    numActiveWavenumbers: nAct,
                    numSources: zCount,
                    numPanels: nPan,
                    densities: densities
                )
            }
        }

        var cpuDensities = Array<Complex128>(repeating: .zero, count: totalElems)
        let cpuOK = cpuDensities.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: totalElems) { dstC in
                psp_open_screen_cq_plan_solve_all_cpu(plan, dstC)
            }
        }
        guard cpuOK else {
            throw BEM.Error.internalError
        }
        return OpenScreenSolvedDensities(
            key: key,
            numActiveWavenumbers: nAct,
            numSources: zCount,
            numPanels: nPan,
            densities: cpuDensities
        )
    }

    /// Stage 2 (Zero-GMRES / Zero-Metal Field Radiation): Synthesize causal separated `(H_dir, H_refl)` FIRs
    /// at arbitrary `receivers` directly from pre-solved `OpenScreenSolvedDensities`.
    public static func synthesizeOpenScreenCQ(
        solved: OpenScreenSolvedDensities,
        receivers: Array<SIMD3<Float64>>,
        advanceSeconds: Float64? = nil,
        baffleCutoffRadPerSec: Float64? = nil,
        rimDetours: Array<Float64>? = nil,
        enclosure: OpenScreenEnclosureTransfer? = nil
    ) throws -> OpenScreenCQResult {
        BEM.installKSPHooks()
        precondition(!receivers.isEmpty && !solved.sources.isEmpty)
        let key = solved.key
        let zCount = solved.numSources
        let mCount = receivers.count
        let nPan = solved.numPanels
        let resolvedFIR = key.firLength
        let c0 = key.speedOfSound

        let resolvedBaffleCutoff: Float64
        if let baffleCutoffRadPerSec {
            resolvedBaffleCutoff = max(0.0, baffleCutoffRadPerSec)
        } else if let rBaf = solved.sources.first?.baffleRadius, rBaf > 1e-5 {
            resolvedBaffleCutoff = c0 / (0.40 * rBaf)
        } else {
            resolvedBaffleCutoff = 0.0
        }

        var cfg = PSPOpenScreenCQConfig(
            sample_rate_hz: key.sampleRate,
            fir_length: Int32(resolvedFIR),
            speed_of_sound_m_s: c0,
            air_density_kg_m3: key.airDensity,
            advance_seconds: advanceSeconds.map { max(0.0, $0) } ?? -1.0,
            laplace_damping_s_inv: key.laplaceDamping,
            max_frequency_hz: key.maxFrequencyHz,
            baffle_cutoff_rad_s: resolvedBaffleCutoff,
            enclosure_closed_weight: enclosure?.closedWeight ?? 0.0,
            enclosure_cutoff_rad_s: enclosure.map { 2.0 * .pi * $0.cutoffHz } ?? 0.0,
            enclosure_lp_scale: enclosure?.lowPassScale ?? 0.52
        )

        let cPanels = key.panels.map(\.cPanel)
        let cSources = key.sources.map(\.position)
        let validDetours: Array<Float64>? = (rimDetours?.count == zCount * mCount) ? rimDetours : nil

        let radPlanOpt: OpaquePointer? = cSources.withUnsafeBufferPointer { srcBuf in
            let srcPtr = srcBuf.baseAddress.unsafelyUnwrapped
            return receivers.withUnsafeBufferPointer { recBuf in
                let recPtr = recBuf.baseAddress.unsafelyUnwrapped
                func createWithPanels(_ panPtr: UnsafePointer<PSPOpenScreenPanel3D>?, _ panCnt: Int32) -> OpaquePointer? {
                    if let validDetours {
                        return validDetours.withUnsafeBufferPointer { detBuf in
                            psp_open_screen_cq_radiation_plan_create(
                                &cfg, panPtr, panCnt,
                                srcPtr, Int32(zCount),
                                recPtr, Int32(mCount),
                                detBuf.baseAddress
                            )
                        }
                    } else {
                        return psp_open_screen_cq_radiation_plan_create(
                            &cfg, panPtr, panCnt,
                            srcPtr, Int32(zCount),
                            recPtr, Int32(mCount),
                            nil
                        )
                    }
                }
                if cPanels.isEmpty {
                    return createWithPanels(nil, 0)
                } else {
                    return cPanels.withUnsafeBufferPointer { panBuf in
                        createWithPanels(panBuf.baseAddress, Int32(nPan))
                    }
                }
            }
        }

        guard let radPlan = radPlanOpt else {
            throw BEM.Error.internalError
        }
        defer { psp_open_screen_cq_plan_destroy(radPlan) }

        let nAct = Int(psp_open_screen_cq_plan_active_bin_count(radPlan))
        let expectedElems = nAct * zCount * nPan
        guard nAct == solved.numActiveWavenumbers,
              (nPan == 0 || solved.densities.count == expectedElems) else {
            throw BEM.Error.internalError
        }

        let totalSamples = zCount * mCount * resolvedFIR
        var hDirOut = Array<Float64>(repeating: 0.0, count: totalSamples)
        var hReflOut = Array<Float64>(repeating: 0.0, count: totalSamples)

        let synthOK: Bool = hDirOut.withUnsafeMutableBufferPointer { dirBuf in
            let dirPtr = dirBuf.baseAddress.unsafelyUnwrapped
            return hReflOut.withUnsafeMutableBufferPointer { reflBuf in
                let reflPtr = reflBuf.baseAddress.unsafelyUnwrapped
                if nPan == 0 {
                    return psp_open_screen_cq_synthesize_from_densities(radPlan, nil, dirPtr, reflPtr)
                } else {
                    return solved.densities.withUnsafeBufferPointer { muBuf in
                        muBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: expectedElems) { muC in
                            psp_open_screen_cq_synthesize_from_densities(radPlan, muC, dirPtr, reflPtr)
                        }
                    }
                }
            }
        }
        guard synthOK else {
            throw BEM.Error.internalError
        }

        return OpenScreenCQResult(
            zoneCount: zCount,
            micCount: mCount,
            firLength: resolvedFIR,
            sampleRate: key.sampleRate,
            advanceSeconds: psp_open_screen_cq_plan_advance_seconds(radPlan),
            laplaceDamping: psp_open_screen_cq_plan_laplace_damping(radPlan),
            hDirect: hDirOut,
            hReflect: hReflOut
        )
    }
}

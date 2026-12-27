//
//  MIMOConvolver.swift
//  MUTE
//
//  Generic RT-Safe Zero-Latency Uniformly Partitioned MIMO Convolver &
//  Dual-Path Modulated MIMO Convolver (100% Lock-Free, Zero RT Allocations,
//  Zero Swift Array Dynamic Exclusivity Checks).
//
import Darwin
import KSP
import Synchronization

@inline(__always)
private func allocateAlignedFloat64(count: Int) -> UnsafeMutablePointer<Float64>? {
    let safeCount = max(1, count)
    let byteCount = safeCount * MemoryLayout<Float64>.stride
    let alignedBytes = (byteCount + 31) & ~31
    var raw: UnsafeMutableRawPointer? = nil
    guard Darwin.posix_memalign(&raw, 32, alignedBytes) == 0, let valid = raw else {
        return nil
    }
    Darwin.memset(valid, 0, alignedBytes)
    return valid.assumingMemoryBound(to: Float64.self)
}

@inline(__always)
private func isPowerOfTwo(_ value: Int) -> Bool {
    value > 0 && (value & (value - 1)) == 0
}

/// Generic RT-safe zero-latency uniformly partitioned MIMO convolution processor (`U` inputs -> `Y` outputs).
///
/// Wraps `KSPMIMOConvolver` (64-tap direct head + 128-point real FFT overlap-save frequency-domain delay line,
/// shared per-input forward FFTs, sparse zero-partition skipping, lock-free 3-slot staging, and C1 raised-cosine
/// crossfade) with zero domain-specific assumptions.
public final class MIMOConvolver: @unchecked Sendable {
    public static let maxInputs: Int = Int(KSP_MIMO_MAX_INPUTS)
    public static let maxOutputs: Int = Int(KSP_MIMO_MAX_OUTPUTS)
    public static let partitionLength: Int = Int(KSP_MIMO_PART_LEN)
    public static let minFIRLength: Int = Int(KSP_MIMO_MIN_FIR_LEN)
    public static let maxSupportedFIRLength: Int = Int(KSP_MIMO_MAX_FIR_LEN)

    public let inputCount: Int
    public let outputCount: Int
    public let maxFIRLength: Int
    public let crossfadeSamples: Int

    private let handle: OpaquePointer
    private let planarScratch: UnsafeMutablePointer<Float64>

    /// Currently active FIR length in samples (`0` until at least one IR bank has been staged).
    public var activeFIRLength: Int {
        Int(ksp_mimo_convolver_active_fir_len(handle))
    }

    /// Number of non-zero 64-sample tail partitions in the currently active IR bank.
    public var activeTailPartitions: Int {
        Int(ksp_mimo_convolver_active_tail_partitions(handle))
    }

    /// Create an uninitialized MIMO convolver supporting power-of-two FIR lengths in `[64, maxFIRLength]`.
    ///
    /// - Parameters:
    ///   - inputCount: Number of input channels `U` in `1...64`.
    ///   - outputCount: Number of output channels `Y` in `1...32`.
    ///   - maxFIRLength: Maximum power-of-two FIR length in `64...65536`.
    ///   - crossfadeSamples: Duration in samples (`>= 0`) of the C1 raised-cosine crossfade on live IR updates.
    public init?(inputCount: Int,
                 outputCount: Int,
                 maxFIRLength: Int,
                 crossfadeSamples: Int = 256) {
        guard (1...Self.maxInputs).contains(inputCount),
              (1...Self.maxOutputs).contains(outputCount),
              (Self.minFIRLength...Self.maxSupportedFIRLength).contains(maxFIRLength),
              isPowerOfTwo(maxFIRLength) else {
            return nil
        }
        let xfade = max(0, crossfadeSamples)
        guard let conv = ksp_mimo_convolver_create(Int32(inputCount),
                                                   Int32(outputCount),
                                                   Int32(maxFIRLength),
                                                   Int32(xfade)) else {
            return nil
        }
        guard let scratch = allocateAlignedFloat64(count: Self.partitionLength * inputCount) else {
            ksp_mimo_convolver_destroy(conv)
            return nil
        }
        self.inputCount = inputCount
        self.outputCount = outputCount
        self.maxFIRLength = maxFIRLength
        self.crossfadeSamples = xfade
        self.handle = conv
        self.planarScratch = scratch
    }

    /// Create a MIMO convolver and immediately stage an initial row-major `[inputCount * outputCount * firLength]`
    /// impulse response matrix (`irs[(u * outputCount + y) * firLength + n]`).
    public convenience init?(inputCount: Int,
                             outputCount: Int,
                             irs: UnsafeBufferPointer<Float64>,
                             firLength: Int,
                             maxFIRLength: Int? = nil,
                             crossfadeSamples: Int = 256) {
        let resolvedMax = maxFIRLength ?? firLength
        self.init(inputCount: inputCount,
                  outputCount: outputCount,
                  maxFIRLength: resolvedMax,
                  crossfadeSamples: crossfadeSamples)
        guard stage(irs: irs, firLength: firLength) else {
            return nil
        }
    }

    /// Create a MIMO convolver and immediately stage an initial row-major `[inputCount * outputCount * firLength]`
    /// impulse response array (`irs[(u * outputCount + y) * firLength + n]`).
    public convenience init?(inputCount: Int,
                             outputCount: Int,
                             irs: [Float64],
                             firLength: Int,
                             maxFIRLength: Int? = nil,
                             crossfadeSamples: Int = 256) {
        let resolvedMax = maxFIRLength ?? firLength
        self.init(inputCount: inputCount,
                  outputCount: outputCount,
                  maxFIRLength: resolvedMax,
                  crossfadeSamples: crossfadeSamples)
        guard stage(irs: irs, firLength: firLength) else {
            return nil
        }
    }

    deinit {
        ksp_mimo_convolver_destroy(handle)
        Darwin.free(planarScratch)
    }

    /// Non-RT thread: stage row-major `[inputCount * outputCount * firLength]` impulse responses
    /// (`irs[(u * outputCount + y) * firLength + n]`) into an unreferenced slot and publish lock-freely.
    /// `firLength` must be a power of two in `[64, maxFIRLength]`.
    @discardableResult
    public func stage(irs: UnsafeBufferPointer<Float64>, firLength: Int) -> Bool {
        guard firLength >= Self.minFIRLength,
              firLength <= maxFIRLength,
              isPowerOfTwo(firLength),
              let base = irs.baseAddress else {
            return false
        }
        let requiredCount = inputCount * outputCount * firLength
        guard irs.count >= requiredCount else {
            return false
        }
        return ksp_mimo_convolver_stage(handle, base, Int32(firLength))
    }

    /// Non-RT thread: stage row-major `[inputCount * outputCount * firLength]` impulse responses lock-freely.
    @discardableResult
    public func stage(irs: [Float64], firLength: Int) -> Bool {
        irs.withUnsafeBufferPointer { stage(irs: $0, firLength: firLength) }
    }

    /// 100% RT-safe (zero allocations, zero locks, sample-boundary invariant across arbitrary `frames`):
    /// Convolve interleaved inputs `inputInterleaved` (`[frames * inputCount]`) into planar outputs
    /// `outputPlanar` (`[outputChannels * outputStride]`).
    public func process(inputInterleaved: UnsafePointer<Float64>,
                        outputPlanar: UnsafeMutablePointer<Float64>,
                        outputChannels: Int,
                        outputStride: Int,
                        frames: Int,
                        accumulate: Bool = false) {
        guard frames > 0, outputChannels > 0, outputStride >= frames else { return }
        ksp_mimo_convolver_process(handle,
                                   inputInterleaved,
                                   Int32(inputCount),
                                   outputPlanar,
                                   Int32(outputChannels),
                                   Int32(outputStride),
                                   Int32(frames),
                                   accumulate)
    }

    /// 100% RT-safe planar-input convenience (zero allocations, zero locks, in-place alias-safe):
    /// Convolve planar inputs `inputPlanar` (`[inputCount * inputStride]`) into planar outputs
    /// `outputPlanar` (`[outputChannels * outputStride]`) using preallocated 64-frame chunk buffer.
    public func process(inputPlanar: UnsafePointer<Float64>,
                        inputStride: Int,
                        outputPlanar: UnsafeMutablePointer<Float64>,
                        outputChannels: Int,
                        outputStride: Int,
                        frames: Int,
                        accumulate: Bool = false) {
        guard frames > 0, inputStride >= frames, outputChannels > 0, outputStride >= frames else { return }
        let U = inputCount
        let B = Self.partitionLength
        var offset = 0
        while offset < frames {
            let chunk = min(B, frames - offset)
            for u in 0..<U {
                let srcRow = inputPlanar.advanced(by: u * inputStride + offset)
                var dstPtr = planarScratch.advanced(by: u)
                for f in 0..<chunk {
                    dstPtr.pointee = srcRow[f]
                    dstPtr = dstPtr.advanced(by: U)
                }
            }
            ksp_mimo_convolver_process(handle,
                                       planarScratch,
                                       Int32(U),
                                       outputPlanar.advanced(by: offset),
                                       Int32(outputChannels),
                                       Int32(outputStride),
                                       Int32(chunk),
                                       accumulate)
            offset += chunk
        }
    }

    /// Clear internal head/FDL delay lines and crossfade state (call when audio transport is stopped).
    public func reset() {
        ksp_mimo_convolver_reset(handle)
    }
}

/// RT-safe dual-path modulated MIMO convolver combining a primary (`direct`) `MIMOConvolver` bank
/// and a secondary (`auxiliary`) `MIMOConvolver` bank driven through a per-input 1-pole lowpass/high-shelf
/// pre-filter and per-sample linearly slewed gain.
///
/// Signal topology per input channel `u` (`0..<inputCount`):
/// - `direct` bank receives `x[n, u]` directly.
/// - `auxiliary` bank receives `g[n] * (s_u[n] + hf[n] * (x[n, u] - s_u[n]))`, where
///   `s_u[n] = p[n] * s_u[n - 1] + (1 - p[n]) * x[n, u]` has exact unity DC gain for all `p in [0, 1)`.
///   - `auxShelfPole == 0.0`: flat full-bandwidth pass-through (`s_u[n] == x[n, u]`).
///   - `auxShelfPole in (0, 1)` with `auxHighShelfGain == 0.0` (default): 1-pole lowpass rolloff.
///   - `auxShelfPole in (0, 1)` with `auxHighShelfGain > 0.0`: 1-pole high-shelf filter with asymptotic HF gain `auxHighShelfGain`.
///
/// All mutable audio-thread filter states, slewing states, and chunk buffers live in raw C allocations
/// (`UnsafeMutablePointer`) created in `init` and freed in `deinit`, guaranteeing zero heap allocations,
/// zero locks, and zero Swift `var` dynamic exclusivity checks on the real-time audio thread.
public final class DualPathMIMOConvolver: @unchecked Sendable {
    private struct RTModulationState {
        var currentGain: Float64
        var lastTargetGain: Float64
        var gainStep: Float64
        var gainSlewRemaining: Int

        var currentPole: Float64
        var lastTargetPole: Float64
        var poleStep: Float64
        var poleSlewRemaining: Int

        var currentHFGain: Float64
        var lastTargetHFGain: Float64
        var hfGainStep: Float64
        var hfSlewRemaining: Int

        var seenSnapGen: UInt64
    }

    public static let maxPole: Float64 = 0.99995

    public let inputCount: Int
    public let outputCount: Int
    public let maxFIRLength: Int
    public let slewSamples: Int

    public let direct: MIMOConvolver
    public let auxiliary: MIMOConvolver

    private let targetGainBits: Atomic<UInt64>
    private let targetPoleBits: Atomic<UInt64>
    private let targetHFGainBits: Atomic<UInt64>
    private let snapGeneration: Atomic<UInt64>

    private let rtState: UnsafeMutablePointer<RTModulationState>
    /// Raw C `Float64` buffer layout:
    /// - `[0 ..< U]`: per-input 1-pole filter state `s_u`
    /// - `[U ..< U + 64 * U]`: modulated auxiliary interleaved chunk `[chunk * U]`
    /// - `[U + 64 * U ..< U + 128 * U]`: transposed direct interleaved chunk `[chunk * U]` (planar convenience)
    /// - `[U + 128 * U ..< U + 128 * U + 64]`: per-sample slewed gain vector `gVec[64]`
    /// - `[U + 128 * U + 64 ..< U + 128 * U + 128]`: per-sample slewed pole vector `pVec[64]`
    /// - `[U + 128 * U + 128 ..< U + 128 * U + 192]`: per-sample slewed HF shelf vector `hfVec[64]`
    private let rtBuffer: UnsafeMutablePointer<Float64>

    @inlinable
    public static func clampPole(_ pole: Float64) -> Float64 {
        guard pole.isFinite else { return 0.0 }
        return min(max(pole, 0.0), maxPole)
    }

    /// Convert a -3 dB crossover / cutoff frequency `cutoffHz` at `sampleRate` into `auxShelfPole` (`exp(-2π fc / fs)`).
    @inlinable
    public static func shelfPole(cutoffHz: Float64, sampleRate: Float64) -> Float64 {
        guard cutoffHz.isFinite, sampleRate.isFinite, sampleRate > 0 else { return 0.0 }
        if cutoffHz <= 0.0 { return maxPole }
        if cutoffHz >= 0.5 * sampleRate { return 0.0 }
        return clampPole(Darwin.exp(-2.0 * .pi * cutoffHz / sampleRate))
    }

    /// Lock-free target linear gain applied to the `auxiliary` path (slewed linearly over `slewSamples` samples).
    public var auxGain: Float64 {
        get { Float64(bitPattern: targetGainBits.load(ordering: .acquiring)) }
        set {
            let clean = newValue.isFinite ? newValue : 0.0
            targetGainBits.store(clean.bitPattern, ordering: .releasing)
        }
    }

    /// Lock-free target 1-pole coefficient `p` in `[0.0, 0.99995]` (`0.0` = full-band bypass, closer to `1.0` = darker).
    public var auxShelfPole: Float64 {
        get { Float64(bitPattern: targetPoleBits.load(ordering: .acquiring)) }
        set {
            let clamped = Self.clampPole(newValue)
            targetPoleBits.store(clamped.bitPattern, ordering: .releasing)
        }
    }

    /// Lock-free target asymptotic high-frequency gain ratio (`0.0` = pure 1-pole lowpass, `1.0` = flat bypass).
    public var auxHighShelfGain: Float64 {
        get { Float64(bitPattern: targetHFGainBits.load(ordering: .acquiring)) }
        set {
            let clean = newValue.isFinite ? max(0.0, newValue) : 0.0
            targetHFGainBits.store(clean.bitPattern, ordering: .releasing)
        }
    }

    public init?(inputCount: Int,
                 outputCount: Int,
                 maxFIRLength: Int,
                 crossfadeSamples: Int = 256,
                 slewSamples: Int = 64,
                 auxGain: Float64 = 1.0,
                 auxShelfPole: Float64 = 0.0,
                 auxHighShelfGain: Float64 = 0.0) {
        guard let dir = MIMOConvolver(inputCount: inputCount,
                                      outputCount: outputCount,
                                      maxFIRLength: maxFIRLength,
                                      crossfadeSamples: crossfadeSamples),
              let aux = MIMOConvolver(inputCount: inputCount,
                                      outputCount: outputCount,
                                      maxFIRLength: maxFIRLength,
                                      crossfadeSamples: crossfadeSamples) else {
            return nil
        }

        let B = MIMOConvolver.partitionLength
        let totalDoubles = inputCount + 2 * B * inputCount + 3 * B
        guard let stateRaw = Darwin.calloc(1, MemoryLayout<RTModulationState>.stride) else {
            return nil
        }
        guard let buf = allocateAlignedFloat64(count: totalDoubles) else {
            Darwin.free(stateRaw)
            return nil
        }

        let initGain = auxGain.isFinite ? auxGain : 0.0
        let initPole = Self.clampPole(auxShelfPole)
        let initHF = auxHighShelfGain.isFinite ? max(0.0, auxHighShelfGain) : 0.0

        let statePtr = stateRaw.assumingMemoryBound(to: RTModulationState.self)
        statePtr.pointee = RTModulationState(
            currentGain: initGain,
            lastTargetGain: initGain,
            gainStep: 0.0,
            gainSlewRemaining: 0,
            currentPole: initPole,
            lastTargetPole: initPole,
            poleStep: 0.0,
            poleSlewRemaining: 0,
            currentHFGain: initHF,
            lastTargetHFGain: initHF,
            hfGainStep: 0.0,
            hfSlewRemaining: 0,
            seenSnapGen: 0
        )

        self.inputCount = inputCount
        self.outputCount = outputCount
        self.maxFIRLength = maxFIRLength
        self.slewSamples = max(0, slewSamples)
        self.direct = dir
        self.auxiliary = aux
        self.targetGainBits = Atomic<UInt64>(initGain.bitPattern)
        self.targetPoleBits = Atomic<UInt64>(initPole.bitPattern)
        self.targetHFGainBits = Atomic<UInt64>(initHF.bitPattern)
        self.snapGeneration = Atomic<UInt64>(0)
        self.rtState = statePtr
        self.rtBuffer = buf
    }

    /// Convenience initializer staging initial `directIRs` and `auxiliaryIRs` (`[inputCount * outputCount * firLength]`).
    public convenience init?(inputCount: Int,
                             outputCount: Int,
                             directIRs: UnsafeBufferPointer<Float64>,
                             auxiliaryIRs: UnsafeBufferPointer<Float64>,
                             firLength: Int,
                             maxFIRLength: Int? = nil,
                             crossfadeSamples: Int = 256,
                             slewSamples: Int = 64,
                             auxGain: Float64 = 1.0,
                             auxShelfPole: Float64 = 0.0,
                             auxHighShelfGain: Float64 = 0.0) {
        let resolvedMax = maxFIRLength ?? firLength
        self.init(inputCount: inputCount,
                  outputCount: outputCount,
                  maxFIRLength: resolvedMax,
                  crossfadeSamples: crossfadeSamples,
                  slewSamples: slewSamples,
                  auxGain: auxGain,
                  auxShelfPole: auxShelfPole,
                  auxHighShelfGain: auxHighShelfGain)
        guard stage(directIRs: directIRs, auxiliaryIRs: auxiliaryIRs, firLength: firLength) else {
            return nil
        }
    }

    /// Convenience initializer staging initial `directIRs` and `auxiliaryIRs` arrays (`[inputCount * outputCount * firLength]`).
    public convenience init?(inputCount: Int,
                             outputCount: Int,
                             directIRs: [Float64],
                             auxiliaryIRs: [Float64],
                             firLength: Int,
                             maxFIRLength: Int? = nil,
                             crossfadeSamples: Int = 256,
                             slewSamples: Int = 64,
                             auxGain: Float64 = 1.0,
                             auxShelfPole: Float64 = 0.0,
                             auxHighShelfGain: Float64 = 0.0) {
        let resolvedMax = maxFIRLength ?? firLength
        self.init(inputCount: inputCount,
                  outputCount: outputCount,
                  maxFIRLength: resolvedMax,
                  crossfadeSamples: crossfadeSamples,
                  slewSamples: slewSamples,
                  auxGain: auxGain,
                  auxShelfPole: auxShelfPole,
                  auxHighShelfGain: auxHighShelfGain)
        guard stage(directIRs: directIRs, auxiliaryIRs: auxiliaryIRs, firLength: firLength) else {
            return nil
        }
    }

    deinit {
        Darwin.free(rtState)
        Darwin.free(rtBuffer)
    }

    /// Lock-free update of auxiliary modulation parameters.
    /// Set `immediate: true` to snap immediately on the next RT block without slewing.
    public func setAuxiliaryParameters(gain: Float64,
                                       shelfPole: Float64,
                                       highShelfGain: Float64 = 0.0,
                                       immediate: Bool = false) {
        self.auxGain = gain
        self.auxShelfPole = shelfPole
        self.auxHighShelfGain = highShelfGain
        if immediate {
            _ = snapGeneration.wrappingAdd(1, ordering: .acquiringAndReleasing)
        }
    }

    /// Non-RT thread: atomically stage both `direct` and `auxiliary` impulse response matrices (`[U * Y * firLength]`).
    @discardableResult
    public func stage(directIRs: UnsafeBufferPointer<Float64>,
                      auxiliaryIRs: UnsafeBufferPointer<Float64>,
                      firLength: Int) -> Bool {
        let okDir = direct.stage(irs: directIRs, firLength: firLength)
        let okAux = auxiliary.stage(irs: auxiliaryIRs, firLength: firLength)
        return okDir && okAux
    }

    /// Non-RT thread: atomically stage both `direct` and `auxiliary` impulse response arrays (`[U * Y * firLength]`).
    @discardableResult
    public func stage(directIRs: [Float64],
                      auxiliaryIRs: [Float64],
                      firLength: Int) -> Bool {
        directIRs.withUnsafeBufferPointer { dBuf in
            auxiliaryIRs.withUnsafeBufferPointer { aBuf in
                stage(directIRs: dBuf, auxiliaryIRs: aBuf, firLength: firLength)
            }
        }
    }

    @inline(__always)
    private func refreshTargetStateRT() {
        let tgtGain = Float64(bitPattern: targetGainBits.load(ordering: .acquiring))
        let tgtPole = Float64(bitPattern: targetPoleBits.load(ordering: .acquiring))
        let tgtHF = Float64(bitPattern: targetHFGainBits.load(ordering: .acquiring))
        let gen = snapGeneration.load(ordering: .acquiring)

        if gen != rtState.pointee.seenSnapGen {
            rtState.pointee.seenSnapGen = gen
            rtState.pointee.currentGain = tgtGain
            rtState.pointee.lastTargetGain = tgtGain
            rtState.pointee.gainStep = 0.0
            rtState.pointee.gainSlewRemaining = 0

            rtState.pointee.currentPole = tgtPole
            rtState.pointee.lastTargetPole = tgtPole
            rtState.pointee.poleStep = 0.0
            rtState.pointee.poleSlewRemaining = 0

            rtState.pointee.currentHFGain = tgtHF
            rtState.pointee.lastTargetHFGain = tgtHF
            rtState.pointee.hfGainStep = 0.0
            rtState.pointee.hfSlewRemaining = 0
            return
        }

        let nSlew = slewSamples
        if tgtGain != rtState.pointee.lastTargetGain {
            rtState.pointee.lastTargetGain = tgtGain
            if nSlew <= 0 {
                rtState.pointee.currentGain = tgtGain
                rtState.pointee.gainStep = 0.0
                rtState.pointee.gainSlewRemaining = 0
            } else {
                rtState.pointee.gainSlewRemaining = nSlew
                rtState.pointee.gainStep = (tgtGain - rtState.pointee.currentGain) / Float64(nSlew)
            }
        }

        if tgtPole != rtState.pointee.lastTargetPole {
            rtState.pointee.lastTargetPole = tgtPole
            if nSlew <= 0 {
                rtState.pointee.currentPole = tgtPole
                rtState.pointee.poleStep = 0.0
                rtState.pointee.poleSlewRemaining = 0
            } else {
                rtState.pointee.poleSlewRemaining = nSlew
                rtState.pointee.poleStep = (tgtPole - rtState.pointee.currentPole) / Float64(nSlew)
            }
        }

        if tgtHF != rtState.pointee.lastTargetHFGain {
            rtState.pointee.lastTargetHFGain = tgtHF
            if nSlew <= 0 {
                rtState.pointee.currentHFGain = tgtHF
                rtState.pointee.hfGainStep = 0.0
                rtState.pointee.hfSlewRemaining = 0
            } else {
                rtState.pointee.hfSlewRemaining = nSlew
                rtState.pointee.hfGainStep = (tgtHF - rtState.pointee.currentHFGain) / Float64(nSlew)
            }
        }
    }

    @inline(__always)
    private func modulateAuxChunkRT(srcInterleaved: UnsafePointer<Float64>,
                                    auxInterleaved: UnsafeMutablePointer<Float64>,
                                    filterStates: UnsafeMutablePointer<Float64>,
                                    gVec: UnsafeMutablePointer<Float64>,
                                    pVec: UnsafeMutablePointer<Float64>,
                                    hfVec: UnsafeMutablePointer<Float64>,
                                    chunk: Int) {
        let U = inputCount
        let slewing = (rtState.pointee.gainSlewRemaining > 0)
            || (rtState.pointee.poleSlewRemaining > 0)
            || (rtState.pointee.hfSlewRemaining > 0)

        if !slewing {
            let g = rtState.pointee.currentGain
            let p = rtState.pointee.currentPole
            let oneMinusP = 1.0 - p
            let hf = rtState.pointee.currentHFGain

            for u in 0..<U {
                var s = filterStates[u]
                var srcPtr = srcInterleaved.advanced(by: u)
                var dstPtr = auxInterleaved.advanced(by: u)
                if p == 0.0 {
                    for _ in 0..<chunk {
                        let x = srcPtr.pointee
                        s = x
                        dstPtr.pointee = g * x
                        srcPtr = srcPtr.advanced(by: U)
                        dstPtr = dstPtr.advanced(by: U)
                    }
                } else if hf == 0.0 {
                    for _ in 0..<chunk {
                        let x = srcPtr.pointee
                        s = (p * s).addingProduct(oneMinusP, x)
                        dstPtr.pointee = g * s
                        srcPtr = srcPtr.advanced(by: U)
                        dstPtr = dstPtr.advanced(by: U)
                    }
                } else {
                    for _ in 0..<chunk {
                        let x = srcPtr.pointee
                        s = (p * s).addingProduct(oneMinusP, x)
                        dstPtr.pointee = g * s.addingProduct(hf, x - s)
                        srcPtr = srcPtr.advanced(by: U)
                        dstPtr = dstPtr.advanced(by: U)
                    }
                }
                filterStates[u] = s
            }
        } else {
            var curG = rtState.pointee.currentGain
            let stepG = rtState.pointee.gainStep
            let tgtG = rtState.pointee.lastTargetGain
            var remG = rtState.pointee.gainSlewRemaining

            var curP = rtState.pointee.currentPole
            let stepP = rtState.pointee.poleStep
            let tgtP = rtState.pointee.lastTargetPole
            var remP = rtState.pointee.poleSlewRemaining

            var curHF = rtState.pointee.currentHFGain
            let stepHF = rtState.pointee.hfGainStep
            let tgtHF = rtState.pointee.lastTargetHFGain
            var remHF = rtState.pointee.hfSlewRemaining

            for f in 0..<chunk {
                if remG > 0 {
                    remG -= 1
                    curG = (remG == 0) ? tgtG : (curG + stepG)
                }
                if remP > 0 {
                    remP -= 1
                    curP = (remP == 0) ? tgtP : (curP + stepP)
                }
                if remHF > 0 {
                    remHF -= 1
                    curHF = (remHF == 0) ? tgtHF : (curHF + stepHF)
                }
                gVec[f] = curG
                pVec[f] = curP
                hfVec[f] = curHF
            }

            rtState.pointee.currentGain = curG
            rtState.pointee.gainSlewRemaining = remG
            rtState.pointee.currentPole = curP
            rtState.pointee.poleSlewRemaining = remP
            rtState.pointee.currentHFGain = curHF
            rtState.pointee.hfSlewRemaining = remHF

            for u in 0..<U {
                var s = filterStates[u]
                var srcPtr = srcInterleaved.advanced(by: u)
                var dstPtr = auxInterleaved.advanced(by: u)
                for f in 0..<chunk {
                    let x = srcPtr.pointee
                    let p = pVec[f]
                    s = (p * s).addingProduct(1.0 - p, x)
                    let hf = hfVec[f]
                    let shaped = (hf == 0.0) ? s : s.addingProduct(hf, x - s)
                    dstPtr.pointee = gVec[f] * shaped
                    srcPtr = srcPtr.advanced(by: U)
                    dstPtr = dstPtr.advanced(by: U)
                }
                filterStates[u] = s
            }
        }
    }

    /// 100% RT-safe (zero allocations, zero locks, zero Swift Array exclusivity checks):
    /// Convolve interleaved inputs `inputInterleaved` (`[frames * inputCount]`) through both `direct`
    /// and modulated `auxiliary` MIMO banks into `outputPlanar` (`[outputChannels * outputStride]`).
    public func process(inputInterleaved: UnsafePointer<Float64>,
                        outputPlanar: UnsafeMutablePointer<Float64>,
                        outputChannels: Int,
                        outputStride: Int,
                        frames: Int,
                        accumulate: Bool = false) {
        guard frames > 0, outputChannels > 0, outputStride >= frames else { return }
        refreshTargetStateRT()

        let U = inputCount
        let B = MIMOConvolver.partitionLength
        let filterStates = rtBuffer
        let auxInterleaved = rtBuffer.advanced(by: U)
        let gVec = rtBuffer.advanced(by: U + 2 * B * U)
        let pVec = gVec.advanced(by: B)
        let hfVec = pVec.advanced(by: B)

        var offset = 0
        while offset < frames {
            let chunk = min(B, frames - offset)
            let srcChunk = inputInterleaved.advanced(by: offset * U)
            let outSlice = outputPlanar.advanced(by: offset)

            modulateAuxChunkRT(srcInterleaved: srcChunk,
                               auxInterleaved: auxInterleaved,
                               filterStates: filterStates,
                               gVec: gVec,
                               pVec: pVec,
                               hfVec: hfVec,
                               chunk: chunk)

            direct.process(inputInterleaved: srcChunk,
                           outputPlanar: outSlice,
                           outputChannels: outputChannels,
                           outputStride: outputStride,
                           frames: chunk,
                           accumulate: accumulate)
            auxiliary.process(inputInterleaved: auxInterleaved,
                              outputPlanar: outSlice,
                              outputChannels: outputChannels,
                              outputStride: outputStride,
                              frames: chunk,
                              accumulate: true)

            offset += chunk
        }
    }

    /// 100% RT-safe planar-input convenience (zero allocations, zero locks, in-place alias-safe):
    /// Convolve planar inputs `inputPlanar` (`[inputCount * inputStride]`) through both `direct`
    /// and modulated `auxiliary` MIMO banks into `outputPlanar` (`[outputChannels * outputStride]`).
    public func process(inputPlanar: UnsafePointer<Float64>,
                        inputStride: Int,
                        outputPlanar: UnsafeMutablePointer<Float64>,
                        outputChannels: Int,
                        outputStride: Int,
                        frames: Int,
                        accumulate: Bool = false) {
        guard frames > 0, inputStride >= frames, outputChannels > 0, outputStride >= frames else { return }
        refreshTargetStateRT()

        let U = inputCount
        let B = MIMOConvolver.partitionLength
        let filterStates = rtBuffer
        let auxInterleaved = rtBuffer.advanced(by: U)
        let dirInterleaved = auxInterleaved.advanced(by: B * U)
        let gVec = dirInterleaved.advanced(by: B * U)
        let pVec = gVec.advanced(by: B)
        let hfVec = pVec.advanced(by: B)

        var offset = 0
        while offset < frames {
            let chunk = min(B, frames - offset)
            for u in 0..<U {
                let srcRow = inputPlanar.advanced(by: u * inputStride + offset)
                var dstPtr = dirInterleaved.advanced(by: u)
                for f in 0..<chunk {
                    dstPtr.pointee = srcRow[f]
                    dstPtr = dstPtr.advanced(by: U)
                }
            }

            modulateAuxChunkRT(srcInterleaved: dirInterleaved,
                               auxInterleaved: auxInterleaved,
                               filterStates: filterStates,
                               gVec: gVec,
                               pVec: pVec,
                               hfVec: hfVec,
                               chunk: chunk)

            let outSlice = outputPlanar.advanced(by: offset)
            direct.process(inputInterleaved: dirInterleaved,
                           outputPlanar: outSlice,
                           outputChannels: outputChannels,
                           outputStride: outputStride,
                           frames: chunk,
                           accumulate: accumulate)
            auxiliary.process(inputInterleaved: auxInterleaved,
                              outputPlanar: outSlice,
                              outputChannels: outputChannels,
                              outputStride: outputStride,
                              frames: chunk,
                              accumulate: true)

            offset += chunk
        }
    }

    /// Clear delay lines, 1-pole pre-filter states, and snap modulation state to current targets.
    public func reset() {
        direct.reset()
        auxiliary.reset()
        Darwin.memset(rtBuffer, 0, inputCount * MemoryLayout<Float64>.stride)

        let tgtG = auxGain
        let tgtP = auxShelfPole
        let tgtHF = auxHighShelfGain
        let gen = snapGeneration.load(ordering: .acquiring)
        rtState.pointee = RTModulationState(
            currentGain: tgtG,
            lastTargetGain: tgtG,
            gainStep: 0.0,
            gainSlewRemaining: 0,
            currentPole: tgtP,
            lastTargetPole: tgtP,
            poleStep: 0.0,
            poleSlewRemaining: 0,
            currentHFGain: tgtHF,
            lastTargetHFGain: tgtHF,
            hfGainStep: 0.0,
            hfSlewRemaining: 0,
            seenSnapGen: gen
        )
    }
}

//
//  Filter+MIMO.swift
//  MUTE
//
//  DSP.Stream Integration for RT-Safe Partitioned MIMO Convolution.
//
import func CoreMedia.CMTimeAdd
import func CoreMedia.CMTimeMultiply
import Darwin
import Signal

@usableFromInline
final class MIMOPlanarScratch: @unchecked Sendable {
    @usableFromInline let pointer: UnsafeMutablePointer<Float64>
    @usableFromInline let channelStride: Int

    @usableFromInline
    init?(channels: Int, capacity: Int) {
        let stride = max(1, capacity)
        let total = max(1, channels * stride)
        let bytes = (total * MemoryLayout<Float64>.stride + 31) & ~31
        var raw: UnsafeMutableRawPointer? = nil
        guard Darwin.posix_memalign(&raw, 32, bytes) == 0, let valid = raw else {
            return nil
        }
        Darwin.memset(valid, 0, bytes)
        self.pointer = valid.assumingMemoryBound(to: Float64.self)
        self.channelStride = stride
    }

    deinit {
        Darwin.free(pointer)
    }
}

extension Filter {
    public enum MIMO {
        @usableFromInline
        struct SignalNode<Updates: SignalProtocol<([Float64], Int)>>: Stream {
            @usableFromInline let source: Stream
            @usableFromInline let updates: Updates
            @usableFromInline let outputCount: Int
            @usableFromInline let maxFIRLength: Int
            @usableFromInline let crossfadeSamples: Int

            @inlinable
            var count: Int { outputCount }

            @usableFromInline
            func callAsFunction(interval: CMTime,
                                capacity: Int,
                                instance: inout Instance) throws -> @Sendable (CMTime, Int, UnsafeMutablePointer<Float64>, Int) -> Void {
                let inCount = source.count
                guard (1...MIMOConvolver.maxInputs).contains(inCount),
                      (1...MIMOConvolver.maxOutputs).contains(outputCount) else {
                    throw Error.invalidChannel
                }
                guard let convolver = MIMOConvolver(inputCount: inCount,
                                                    outputCount: outputCount,
                                                    maxFIRLength: maxFIRLength,
                                                    crossfadeSamples: crossfadeSamples),
                      let scratch = MIMOPlanarScratch(channels: inCount, capacity: capacity) else {
                    throw Error.failedToAllocate(MIMOConvolver.self)
                }
                let upstream = try source(interval: interval, capacity: capacity, instance: &instance)
                let cancel = updates.sink { [convolver] irs, firLen in
                    _ = convolver.stage(irs: irs, firLength: firLen)
                }
                instance.store(cancel, interval: interval, capacity: capacity)

                let outCount = outputCount
                return { [convolver, scratch] moment, length, memory, stride in
                    guard length > 0, stride >= length else { return }
                    let cap = scratch.channelStride
                    var offset = 0
                    while offset < length {
                        let chunk = min(cap, length - offset)
                        let subMoment = (offset == 0)
                            ? moment
                            : CMTimeAdd(moment, CMTimeMultiply(interval, multiplier: Int32(offset)))
                        upstream(subMoment, chunk, scratch.pointer, cap)
                        convolver.process(inputPlanar: scratch.pointer,
                                          inputStride: cap,
                                          outputPlanar: memory.advanced(by: offset),
                                          outputChannels: outCount,
                                          outputStride: stride,
                                          frames: chunk,
                                          accumulate: false)
                        offset += chunk
                    }
                }
            }
        }

        @usableFromInline
        struct BoundSingleNode: Stream {
            @usableFromInline let source: Stream
            @usableFromInline let convolver: MIMOConvolver

            @inlinable
            var count: Int { convolver.outputCount }

            @usableFromInline
            func callAsFunction(interval: CMTime,
                                capacity: Int,
                                instance: inout Instance) throws -> @Sendable (CMTime, Int, UnsafeMutablePointer<Float64>, Int) -> Void {
                guard source.count == convolver.inputCount else {
                    throw Error.unmatchChannel
                }
                guard let scratch = MIMOPlanarScratch(channels: convolver.inputCount, capacity: capacity) else {
                    throw Error.failedToAllocate(MIMOPlanarScratch.self)
                }
                let upstream = try source(interval: interval, capacity: capacity, instance: &instance)
                let outCount = convolver.outputCount
                return { [convolver, scratch] moment, length, memory, stride in
                    guard length > 0, stride >= length else { return }
                    let cap = scratch.channelStride
                    var offset = 0
                    while offset < length {
                        let chunk = min(cap, length - offset)
                        let subMoment = (offset == 0)
                            ? moment
                            : CMTimeAdd(moment, CMTimeMultiply(interval, multiplier: Int32(offset)))
                        upstream(subMoment, chunk, scratch.pointer, cap)
                        convolver.process(inputPlanar: scratch.pointer,
                                          inputStride: cap,
                                          outputPlanar: memory.advanced(by: offset),
                                          outputChannels: outCount,
                                          outputStride: stride,
                                          frames: chunk,
                                          accumulate: false)
                        offset += chunk
                    }
                }
            }
        }

        @usableFromInline
        struct BoundDualNode: Stream {
            @usableFromInline let source: Stream
            @usableFromInline let convolver: DualPathMIMOConvolver

            @inlinable
            var count: Int { convolver.outputCount }

            @usableFromInline
            func callAsFunction(interval: CMTime,
                                capacity: Int,
                                instance: inout Instance) throws -> @Sendable (CMTime, Int, UnsafeMutablePointer<Float64>, Int) -> Void {
                guard source.count == convolver.inputCount else {
                    throw Error.unmatchChannel
                }
                guard let scratch = MIMOPlanarScratch(channels: convolver.inputCount, capacity: capacity) else {
                    throw Error.failedToAllocate(MIMOPlanarScratch.self)
                }
                let upstream = try source(interval: interval, capacity: capacity, instance: &instance)
                let outCount = convolver.outputCount
                return { [convolver, scratch] moment, length, memory, stride in
                    guard length > 0, stride >= length else { return }
                    let cap = scratch.channelStride
                    var offset = 0
                    while offset < length {
                        let chunk = min(cap, length - offset)
                        let subMoment = (offset == 0)
                            ? moment
                            : CMTimeAdd(moment, CMTimeMultiply(interval, multiplier: Int32(offset)))
                        upstream(subMoment, chunk, scratch.pointer, cap)
                        convolver.process(inputPlanar: scratch.pointer,
                                          inputStride: cap,
                                          outputPlanar: memory.advanced(by: offset),
                                          outputChannels: outCount,
                                          outputStride: stride,
                                          frames: chunk,
                                          accumulate: false)
                        offset += chunk
                    }
                }
            }
        }
    }
}

/// Symbolic `DSP.Stream` MIMO partitioned convolution driven by lock-free `Signal<([Float64], Int)>` IR updates.
public func mimoConvolve(_ source: Stream,
                         outputCount: Int,
                         irs: some Signal<([Float64], Int)>,
                         maxFIRLength: Int,
                         crossfadeSamples: Int = 256) -> some Stream {
    Filter.MIMO.SignalNode(source: source,
                           updates: irs,
                           outputCount: outputCount,
                           maxFIRLength: maxFIRLength,
                           crossfadeSamples: crossfadeSamples)
}

/// Symbolic `DSP.Stream` MIMO partitioned convolution driven by lock-free `Signal<[Float64]>` IR updates of fixed `firLength`.
public func mimoConvolve(_ source: Stream,
                         outputCount: Int,
                         irs: some Signal<[Float64]>,
                         firLength: Int,
                         maxFIRLength: Int? = nil,
                         crossfadeSamples: Int = 256) -> some Stream {
    Filter.MIMO.SignalNode(source: source,
                           updates: irs.map { ($0, firLength) },
                           outputCount: outputCount,
                           maxFIRLength: maxFIRLength ?? firLength,
                           crossfadeSamples: crossfadeSamples)
}

/// Symbolic `DSP.Stream` MIMO partitioned convolution with a static `[source.count * outputCount * firLength]` IR matrix.
public func mimoConvolve(_ source: Stream,
                         outputCount: Int,
                         irs: [Float64],
                         firLength: Int,
                         maxFIRLength: Int? = nil,
                         crossfadeSamples: Int = 256) -> some Stream {
    Filter.MIMO.SignalNode(source: source,
                           updates: JustSignal((irs, firLength)),
                           outputCount: outputCount,
                           maxFIRLength: maxFIRLength ?? firLength,
                           crossfadeSamples: crossfadeSamples)
}

/// Bind an existing RT-safe `MIMOConvolver` into a `DSP.Stream` graph.
public func mimoConvolve(_ source: Stream, using convolver: MIMOConvolver) -> some Stream {
    Filter.MIMO.BoundSingleNode(source: source, convolver: convolver)
}

/// Bind an existing RT-safe `DualPathMIMOConvolver` into a `DSP.Stream` graph.
public func mimoConvolve(_ source: Stream, using convolver: DualPathMIMOConvolver) -> some Stream {
    Filter.MIMO.BoundDualNode(source: source, convolver: convolver)
}

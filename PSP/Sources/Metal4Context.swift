//
//  Metal4Context.swift
//  MUTE — Internal Metal 4 Runtime aligned with MUGE (experimental) conventions:
//         - Shares a single per-device `MTL4CommandQueue` serialized via `Mutex` (no colliding `Metal4Context` symbol).
//         - Accepts caller-owned `on queue: any MTL4CommandQueue` and transient `with compiler: (any MTL4Compiler)?`.
//         - Never retains `MTL4Compiler` at steady state; caches compiled PSOs per device registryID.
//
import Foundation
import Metal
import Synchronization

/// Exclusive submission wrapper for a caller-owned `MTL4CommandQueue`
/// (e.g. `Metal4QueueSerializer { body in MUGE.Viewport.Metal4Context.withCommandQueue(for: device, body) }`).
/// Guarantees that background `PSP` GPU submissions never race with 60/120fps presentation
/// (`waitForDrawable` / `commit` / `signalDrawable`) on the same `MTL4CommandQueue`.
public struct Metal4QueueSerializer: Sendable {
    public let submit: @Sendable ((any MTL4CommandQueue) -> Void) -> Void

    @inlinable
    public init(_ submit: @escaping @Sendable ((any MTL4CommandQueue) -> Void) -> Void) {
        self.submit = submit
    }

    @inlinable
    public func callAsFunction(_ body: (any MTL4CommandQueue) -> Void) {
        withoutActuallyEscaping(body) { escapingBody in
            submit(escapingBody)
        }
    }

    /// Convenience serializer backed by a `Synchronization.Mutex` for a caller-owned `MTL4CommandQueue`.
    public static func mutex(for queue: any MTL4CommandQueue) -> Metal4QueueSerializer {
        final class Box: @unchecked Sendable {
            let queue: any MTL4CommandQueue
            let lock = Mutex<Void>(())
            init(_ q: any MTL4CommandQueue) { self.queue = q }
        }
        let box = Box(queue)
        return Metal4QueueSerializer { body in
            box.lock.withLock { _ in body(box.queue) }
        }
    }
}

/// Internal Metal 4 queue/residency/submission helper used by GPU-accelerated PSP solvers (`BEM`, `GA.RayTrace`, etc.).
/// Defaults to `PSP`'s own shared per-device Compute `MTL4CommandQueue` (never contending with an external display queue).
/// When an external queue is injected, an optional `Metal4QueueSerializer` serializes all `commit` / `signalEvent` calls.
internal struct Metal4Runtime: @unchecked Sendable {
    let device: any MTLDevice
    let commandQueue: any MTL4CommandQueue
    private let shared: SharedQueue?
    private let externalSerializer: Metal4QueueSerializer?

    private final class SharedQueue: @unchecked Sendable {
        let queue: any MTL4CommandQueue
        let submitLock = Mutex<Void>(())

        init?(device: any MTLDevice) {
            let desc = MTL4CommandQueueDescriptor()
            desc.label = "MUTE.PSP.SharedMTL4Queue"
            guard let q = try? device.makeMTL4CommandQueue(descriptor: desc) else { return nil }
            self.queue = q
        }
    }

    private static let sharedQueues = Mutex<[UInt64: SharedQueue]>([:])
    private static let cachedModuleLibraries = Mutex<[UInt64: (any MTLLibrary)?]>([:])

    private static func sharedQueue(for device: any MTLDevice) -> SharedQueue? {
        let id = device.registryID
        if let existing = sharedQueues.withLock({ $0[id] }) {
            return existing
        }
        guard let created = SharedQueue(device: device) else { return nil }
        return sharedQueues.withLock { table in
            if let raced = table[id] { return raced }
            table[id] = created
            return created
        }
    }

    /// Resolve a `Metal4Runtime` from an optional caller-owned `MTL4CommandQueue` and optional
    /// exclusive queue serializer, falling back to `PSP`'s dedicated shared per-device Compute queue.
    static func resolve(on queue: (any MTL4CommandQueue)? = nil,
                        serializer: Metal4QueueSerializer? = nil,
                        device preferredDevice: (any MTLDevice)? = nil) -> Metal4Runtime? {
        if let queue {
            return Metal4Runtime(device: queue.device,
                                 commandQueue: queue,
                                 shared: nil,
                                 externalSerializer: serializer)
        }
        guard let dev = preferredDevice ?? MTLCreateSystemDefaultDevice(),
              let shared = sharedQueue(for: dev) else {
            return nil
        }
        return Metal4Runtime(device: dev,
                             commandQueue: shared.queue,
                             shared: shared,
                             externalSerializer: nil)
    }

    /// Obtain a transient `MTL4Compiler` for shader/PSO setup without retaining it at steady state.
    func withTransientCompiler<R>(using provided: (any MTL4Compiler)? = nil,
                                  label: String = "MUTE.PSP.TransientCompiler",
                                  _ body: (any MTL4Compiler) throws -> R) throws -> R {
        if let provided {
            return try body(provided)
        }
        let desc = MTL4CompilerDescriptor()
        desc.label = label
        let compiler = try device.makeCompiler(descriptor: desc)
        return try body(compiler)
    }

    /// Look up the precompiled `default.metallib` for `Bundle.module` on `device` (cached per `device.registryID`
    /// so Xcode builds load precompiled AIR once per device with zero runtime MSL parsing).
    func precompiledModuleLibrary() -> (any MTLLibrary)? {
        let id = device.registryID
        if let cachedEntry = Self.cachedModuleLibraries.withLock({ $0[id] }) {
            return cachedEntry
        }
        let loaded = try? device.makeDefaultLibrary(bundle: .module)
        return Self.cachedModuleLibraries.withLock { table in
            if let raced = table[id] { return raced }
            table[id] = loaded
            return loaded
        }
    }

    /// Resolve a shader `MTLLibrary` containing `requiredFunction`:
    /// 1. First tries precompiled `device.makeDefaultLibrary(bundle: .module)` (cached per `device.registryID`).
    /// 2. Falls back (for CLI `swift test` resource bundles) to loading `<resourceName>.metal` from `Bundle.module`
    ///    and compiling via the transient `MTL4Compiler`.
    func loadShaderLibrary(resourceName: String,
                           requiredFunction: String,
                           options: MTLCompileOptions?,
                           using compiler: any MTL4Compiler) throws -> any MTLLibrary {
        if let precompiled = precompiledModuleLibrary(),
           precompiled.functionNames.contains(requiredFunction) {
            return precompiled
        }
        guard let url = Bundle.module.url(forResource: resourceName, withExtension: "metal") else {
            throw NSError(domain: "MUTE.PSP.Metal4",
                          code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Missing Metal resource \(resourceName).metal in Bundle.module"])
        }
        let mslSource = try String(contentsOf: url, encoding: .utf8)
        let libDesc = MTL4LibraryDescriptor()
        libDesc.source = mslSource
        libDesc.options = options
        libDesc.name = "MUTE.PSP.\(resourceName)"
        return try compiler.makeLibrary(descriptor: libDesc)
    }

    /// Create and commit an `MTLResidencySet` holding the provided Metal allocations.
    func makeResidencySet(allocations: Array<any MTLAllocation>,
                          label: String? = nil,
                          attachToQueue: Bool = false) throws -> any MTLResidencySet {
        let desc = MTLResidencySetDescriptor()
        desc.initialCapacity = max(1, allocations.count)
        desc.label = label
        let set = try device.makeResidencySet(descriptor: desc)
        if !allocations.isEmpty {
            set.addAllocations(allocations)
        }
        set.commit()
        if attachToQueue {
            withQueue { q in
                q.addResidencySet(set)
            }
        }
        return set
    }

    /// Serialize submission on the internal shared queue, or via the caller's `Metal4QueueSerializer`
    /// when an external `MTL4CommandQueue` was injected.
    func withQueue(_ body: (any MTL4CommandQueue) -> Void) {
        if let shared {
            shared.submitLock.withLock { _ in
                body(commandQueue)
            }
            return
        }
        if let externalSerializer {
            externalSerializer(body)
            return
        }
        body(commandQueue)
    }

    /// Synchronously encode into a fresh `MTL4CommandBuffer`, commit on `commandQueue`,
    /// optionally run `concurrentCPUWork` while the GPU executes, and wait via `MTLSharedEvent`.
    @discardableResult
    func submitAndWait(timeoutMS: UInt64 = 30_000,
                       encode: (any MTL4CommandBuffer) -> Bool,
                       concurrentCPUWork: (() -> Void)? = nil) -> Bool {
        guard let allocator = device.makeCommandAllocator(),
              let cmdBuf = device.makeCommandBuffer(),
              let event = device.makeSharedEvent() else {
            return false
        }
        cmdBuf.beginCommandBuffer(allocator: allocator)
        let encodedOK = encode(cmdBuf)
        cmdBuf.endCommandBuffer()
        guard encodedOK else { return false }

        withQueue { q in
            q.commit([cmdBuf])
            q.signalEvent(event, value: 1)
        }

        if let concurrentCPUWork {
            concurrentCPUWork()
        }
        return event.wait(untilSignaledValue: 1, timeoutMS: timeoutMS)
    }
}

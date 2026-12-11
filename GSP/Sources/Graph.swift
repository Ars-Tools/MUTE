//
//  Graph.swift
//  MUTE
//
//  Created by Kota on 10/31/25.
//
import Foundation
@preconcurrency import Metal
import protocol Synchronization.AtomicRepresentable
import typealias Synchronization.Atomic
import typealias Synchronization.Mutex
import simd

public enum Graph {}

extension Graph {
    public enum AxisScale: Sendable, Equatable {
        case linear
        case logarithmic(base: Float = 10, minimumPositive: Float = 1.0e-12)
    }

    public struct Axis: Sendable, Equatable {
        public var range: ClosedRange<Float>
        public var scale: AxisScale

        public init(_ range: ClosedRange<Float>, scale: AxisScale = .linear) {
            self.range = range
            self.scale = scale
        }
    }

    public struct RegionOfInterest: Sendable, Equatable {
        public var x: ClosedRange<Float>
        public var y: ClosedRange<Float>

        public init(x: ClosedRange<Float>, y: ClosedRange<Float>) {
            self.x = x
            self.y = y
        }
    }

    public struct Viewport: Sendable, Equatable {
        public var x: Axis
        public var y: Axis
        public var roi: RegionOfInterest?

        public init(
            x: Axis = .init(-1 ... 1),
            y: Axis = .init(-1 ... 1),
            roi: RegionOfInterest? = nil
        ) {
            self.x = x
            self.y = y
            self.roi = roi
        }
    }
}

extension Graph.Axis {
    @inlinable
    public func normalized(_ value: Float) -> Float {
        let mapped = map(value)
        let lower = map(range.lowerBound)
        let upper = map(range.upperBound)
        return (2 * mapped - upper - lower) / (upper - lower)
    }

    @inlinable
    func metalAxis() -> GSPMetalAxis {
        let lower = map(range.lowerBound)
        let upper = map(range.upperBound)
        let factor = Float(2) / (upper - lower)
        let offset = -(upper + lower) / (upper - lower)

        switch scale {
        case .linear:
            return .init(scale: factor, offset: offset, mode: 0, logBase: 10, minimumPositive: 1.0e-12)
        case let .logarithmic(base, minimumPositive):
            return .init(scale: factor, offset: offset, mode: 1, logBase: base, minimumPositive: minimumPositive)
        }
    }

    @inlinable
    func map(_ value: Float) -> Float {
        switch scale {
        case .linear:
            return value
        case let .logarithmic(base, minimumPositive):
            return log(max(value, minimumPositive)) / log(base)
        }
    }
}

@usableFromInline
struct GSPMetalAxis {
    @usableFromInline var scale: Float
    @usableFromInline var offset: Float
    @usableFromInline var mode: UInt32
    @usableFromInline var logBase: Float
    @usableFromInline var minimumPositive: Float

    @usableFromInline
    init(scale: Float, offset: Float, mode: UInt32, logBase: Float, minimumPositive: Float) {
        self.scale = scale
        self.offset = offset
        self.mode = mode
        self.logBase = logBase
        self.minimumPositive = minimumPositive
    }
}

@usableFromInline
struct GSPPlotUniforms {
    @usableFromInline var x: GSPMetalAxis
    @usableFromInline var y: GSPMetalAxis

    @usableFromInline
    init(viewport: Graph.Viewport) {
        x = viewport.x.metalAxis()
        y = viewport.y.metalAxis()
    }
}

public enum GSPError: Error, Sendable, Equatable {
    case noMetalDevice
    case commandQueueUnavailable
    case commandBufferUnavailable
    case commandEncoderUnavailable
    case libraryFunctionUnavailable(String)
    case bufferAllocationFailed(Int)
    case invalidCount(Int)
    case outputBufferTooSmall(required: Int, actual: Int)
}

public struct SpectrumResult: Sendable, Equatable {
    public var vertices: [SIMD2<Float>]
    public var magnitudes: [Float]

    public init(vertices: [SIMD2<Float>], magnitudes: [Float]) {
        self.vertices = vertices
        self.magnitudes = magnitudes
    }
}

public final class GPUProcessor {
    public let device: MTLDevice
    public let queue: MTLCommandQueue

    private let waveformPipeline: MTLComputePipelineState
    private let spectrumPipeline: MTLComputePipelineState
    private let complexPipeline: MTLComputePipelineState
    private let unitCirclePipeline: MTLComputePipelineState
    private let meshProjectionPipeline: MTLComputePipelineState

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let device else {
            throw GSPError.noMetalDevice
        }
        guard let queue = device.makeCommandQueue() else {
            throw GSPError.commandQueueUnavailable
        }

        let library = try device.makeDefaultLibrary(bundle: .module)

        self.device = device
        self.queue = queue
        waveformPipeline = try Self.makeComputePipeline(named: "gsp_waveform_vertices", device: device, library: library)
        spectrumPipeline = try Self.makeComputePipeline(named: "gsp_real_dft_spectrum", device: device, library: library)
        complexPipeline = try Self.makeComputePipeline(named: "gsp_complex_vertices", device: device, library: library)
        unitCirclePipeline = try Self.makeComputePipeline(named: "gsp_unit_circle_vertices", device: device, library: library)
        meshProjectionPipeline = try Self.makeComputePipeline(named: "gsp_project_mesh_vertices", device: device, library: library)
    }

    public func makeCommandBuffer() throws -> MTLCommandBuffer {
        guard let commandBuffer = queue.makeCommandBuffer() else {
            throw GSPError.commandBufferUnavailable
        }
        return commandBuffer
    }

    public func makeBuffer(byteCount: Int, options: MTLResourceOptions = .storageModeShared) throws -> MTLBuffer {
        guard byteCount >= 0 else {
            throw GSPError.invalidCount(byteCount)
        }
        let length = max(byteCount, 1)
        guard let buffer = device.makeBuffer(length: length, options: options) else {
            throw GSPError.bufferAllocationFailed(length)
        }
        return buffer
    }

    public func makeBuffer<Element>(
        capacity: Int,
        as type: Element.Type,
        options: MTLResourceOptions = .storageModeShared
    ) throws -> MTLBuffer {
        try makeBuffer(byteCount: max(capacity, 0) * MemoryLayout<Element>.stride, options: options)
    }

    public func makeBuffer<Element>(
        copying values: [Element],
        options: MTLResourceOptions = .storageModeShared
    ) throws -> MTLBuffer {
        if values.isEmpty {
            return try makeBuffer(byteCount: 1, options: options)
        }

        return try values.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress,
                  let buffer = device.makeBuffer(bytes: baseAddress, length: bytes.count, options: options) else {
                throw GSPError.bufferAllocationFailed(bytes.count)
            }
            return buffer
        }
    }

    public func array<Element>(from buffer: MTLBuffer, count: Int, as type: Element.Type) throws -> [Element] {
        guard count >= 0 else {
            throw GSPError.invalidCount(count)
        }
        let required = count * MemoryLayout<Element>.stride
        try validate(buffer: buffer, byteCount: required)
        let pointer = buffer.contents().bindMemory(to: Element.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}

extension GPUProcessor {
    public func encodeWaveformVertices(
        samples: MTLBuffer,
        sampleCount: Int,
        sampleRate: Float,
        viewport: Graph.Viewport,
        output vertices: MTLBuffer,
        commandBuffer: MTLCommandBuffer
    ) throws {
        guard sampleCount >= 0 else {
            throw GSPError.invalidCount(sampleCount)
        }
        guard sampleCount > 0 else {
            return
        }
        try validate(buffer: samples, byteCount: sampleCount * MemoryLayout<Float>.stride)
        try validate(buffer: vertices, byteCount: sampleCount * MemoryLayout<SIMD2<Float>>.stride)

        var uniforms = GSPWaveformUniforms(
            plot: .init(viewport: viewport),
            sampleCount: UInt32(sampleCount),
            sampleRate: sampleRate
        )
        try encode(pipeline: waveformPipeline, count: sampleCount, commandBuffer: commandBuffer) { encoder in
            encoder.setBuffer(samples, offset: 0, index: 0)
            encoder.setBuffer(vertices, offset: 0, index: 1)
            encoder.setBytes(&uniforms, length: MemoryLayout<GSPWaveformUniforms>.stride, index: 2)
        }
    }

    public func waveformVertices(
        samples: [Float],
        sampleRate: Float,
        viewport: Graph.Viewport
    ) throws -> [SIMD2<Float>] {
        let sampleBuffer = try makeBuffer(copying: samples)
        let vertexBuffer = try makeBuffer(capacity: samples.count, as: SIMD2<Float>.self)
        let commandBuffer = try makeCommandBuffer()
        try encodeWaveformVertices(
            samples: sampleBuffer,
            sampleCount: samples.count,
            sampleRate: sampleRate,
            viewport: viewport,
            output: vertexBuffer,
            commandBuffer: commandBuffer
        )
        try commitAndWait(commandBuffer)
        return try array(from: vertexBuffer, count: samples.count, as: SIMD2<Float>.self)
    }

    public func encodeSpectrum(
        samples: MTLBuffer,
        sampleCount: Int,
        sampleRate: Float,
        binCount: Int,
        viewport: Graph.Viewport,
        output vertices: MTLBuffer,
        magnitudes: MTLBuffer,
        commandBuffer: MTLCommandBuffer
    ) throws {
        guard sampleCount >= 0 else {
            throw GSPError.invalidCount(sampleCount)
        }
        guard binCount >= 0 else {
            throw GSPError.invalidCount(binCount)
        }
        guard sampleCount > 0, binCount > 0 else {
            return
        }
        try validate(buffer: samples, byteCount: sampleCount * MemoryLayout<Float>.stride)
        try validate(buffer: vertices, byteCount: binCount * MemoryLayout<SIMD2<Float>>.stride)
        try validate(buffer: magnitudes, byteCount: binCount * MemoryLayout<Float>.stride)

        var uniforms = GSPSpectrumUniforms(
            plot: .init(viewport: viewport),
            sampleCount: UInt32(sampleCount),
            binCount: UInt32(binCount),
            sampleRate: sampleRate
        )
        try encode(pipeline: spectrumPipeline, count: binCount, commandBuffer: commandBuffer) { encoder in
            encoder.setBuffer(samples, offset: 0, index: 0)
            encoder.setBuffer(vertices, offset: 0, index: 1)
            encoder.setBuffer(magnitudes, offset: 0, index: 2)
            encoder.setBytes(&uniforms, length: MemoryLayout<GSPSpectrumUniforms>.stride, index: 3)
        }
    }

    public func spectrum(
        samples: [Float],
        sampleRate: Float,
        binCount: Int? = nil,
        viewport: Graph.Viewport
    ) throws -> SpectrumResult {
        let resolvedBinCount = binCount ?? (samples.count / 2 + 1)
        let sampleBuffer = try makeBuffer(copying: samples)
        let vertexBuffer = try makeBuffer(capacity: resolvedBinCount, as: SIMD2<Float>.self)
        let magnitudeBuffer = try makeBuffer(capacity: resolvedBinCount, as: Float.self)
        let commandBuffer = try makeCommandBuffer()
        try encodeSpectrum(
            samples: sampleBuffer,
            sampleCount: samples.count,
            sampleRate: sampleRate,
            binCount: resolvedBinCount,
            viewport: viewport,
            output: vertexBuffer,
            magnitudes: magnitudeBuffer,
            commandBuffer: commandBuffer
        )
        try commitAndWait(commandBuffer)
        return SpectrumResult(
            vertices: try array(from: vertexBuffer, count: resolvedBinCount, as: SIMD2<Float>.self),
            magnitudes: try array(from: magnitudeBuffer, count: resolvedBinCount, as: Float.self)
        )
    }

    public func encodeComplexVertices(
        points: MTLBuffer,
        count: Int,
        viewport: Graph.Viewport,
        output vertices: MTLBuffer,
        commandBuffer: MTLCommandBuffer
    ) throws {
        guard count >= 0 else {
            throw GSPError.invalidCount(count)
        }
        guard count > 0 else {
            return
        }
        try validate(buffer: points, byteCount: count * MemoryLayout<SIMD2<Float>>.stride)
        try validate(buffer: vertices, byteCount: count * MemoryLayout<SIMD2<Float>>.stride)

        var uniforms = GSPComplexUniforms(plot: .init(viewport: viewport), count: UInt32(count))
        try encode(pipeline: complexPipeline, count: count, commandBuffer: commandBuffer) { encoder in
            encoder.setBuffer(points, offset: 0, index: 0)
            encoder.setBuffer(vertices, offset: 0, index: 1)
            encoder.setBytes(&uniforms, length: MemoryLayout<GSPComplexUniforms>.stride, index: 2)
        }
    }

    public func complexVertices(points: [SIMD2<Float>], viewport: Graph.Viewport) throws -> [SIMD2<Float>] {
        let pointBuffer = try makeBuffer(copying: points)
        let vertexBuffer = try makeBuffer(capacity: points.count, as: SIMD2<Float>.self)
        let commandBuffer = try makeCommandBuffer()
        try encodeComplexVertices(
            points: pointBuffer,
            count: points.count,
            viewport: viewport,
            output: vertexBuffer,
            commandBuffer: commandBuffer
        )
        try commitAndWait(commandBuffer)
        return try array(from: vertexBuffer, count: points.count, as: SIMD2<Float>.self)
    }

    public func encodeUnitCircleVertices(
        segmentCount: Int,
        viewport: Graph.Viewport,
        output vertices: MTLBuffer,
        commandBuffer: MTLCommandBuffer
    ) throws {
        guard segmentCount >= 3 else {
            throw GSPError.invalidCount(segmentCount)
        }
        let vertexCount = segmentCount + 1
        try validate(buffer: vertices, byteCount: vertexCount * MemoryLayout<SIMD2<Float>>.stride)

        var uniforms = GSPUnitCircleUniforms(plot: .init(viewport: viewport), segmentCount: UInt32(segmentCount))
        try encode(pipeline: unitCirclePipeline, count: vertexCount, commandBuffer: commandBuffer) { encoder in
            encoder.setBuffer(vertices, offset: 0, index: 0)
            encoder.setBytes(&uniforms, length: MemoryLayout<GSPUnitCircleUniforms>.stride, index: 1)
        }
    }

    public func unitCircleVertices(segmentCount: Int, viewport: Graph.Viewport) throws -> [SIMD2<Float>] {
        let vertexCount = segmentCount + 1
        let vertexBuffer = try makeBuffer(capacity: vertexCount, as: SIMD2<Float>.self)
        let commandBuffer = try makeCommandBuffer()
        try encodeUnitCircleVertices(
            segmentCount: segmentCount,
            viewport: viewport,
            output: vertexBuffer,
            commandBuffer: commandBuffer
        )
        try commitAndWait(commandBuffer)
        return try array(from: vertexBuffer, count: vertexCount, as: SIMD2<Float>.self)
    }

    public func encodeMeshProjection(
        vertices source: MTLBuffer,
        vertexCount: Int,
        modelViewProjection: simd_float4x4,
        output projected: MTLBuffer,
        commandBuffer: MTLCommandBuffer
    ) throws {
        guard vertexCount >= 0 else {
            throw GSPError.invalidCount(vertexCount)
        }
        guard vertexCount > 0 else {
            return
        }
        try validate(buffer: source, byteCount: vertexCount * MemoryLayout<SIMD3<Float>>.stride)
        try validate(buffer: projected, byteCount: vertexCount * MemoryLayout<SIMD2<Float>>.stride)

        var uniforms = GSPMeshUniforms(modelViewProjection: modelViewProjection)
        try encode(pipeline: meshProjectionPipeline, count: vertexCount, commandBuffer: commandBuffer) { encoder in
            encoder.setBuffer(source, offset: 0, index: 0)
            encoder.setBuffer(projected, offset: 0, index: 1)
            encoder.setBytes(&uniforms, length: MemoryLayout<GSPMeshUniforms>.stride, index: 2)
        }
    }

    public func projectedMeshVertices(
        vertices: [SIMD3<Float>],
        modelViewProjection: simd_float4x4
    ) throws -> [SIMD2<Float>] {
        let source = try makeBuffer(copying: vertices)
        let projected = try makeBuffer(capacity: vertices.count, as: SIMD2<Float>.self)
        let commandBuffer = try makeCommandBuffer()
        try encodeMeshProjection(
            vertices: source,
            vertexCount: vertices.count,
            modelViewProjection: modelViewProjection,
            output: projected,
            commandBuffer: commandBuffer
        )
        try commitAndWait(commandBuffer)
        return try array(from: projected, count: vertices.count, as: SIMD2<Float>.self)
    }
}

extension GPUProcessor {
    private static func makeComputePipeline(
        named name: String,
        device: MTLDevice,
        library: MTLLibrary
    ) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: name) else {
            throw GSPError.libraryFunctionUnavailable(name)
        }
        return try device.makeComputePipelineState(function: function)
    }

    private func encode(
        pipeline: MTLComputePipelineState,
        count: Int,
        commandBuffer: MTLCommandBuffer,
        bind: (MTLComputeCommandEncoder) -> Void
    ) throws {
        guard count > 0 else {
            return
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw GSPError.commandEncoderUnavailable
        }
        encoder.setComputePipelineState(pipeline)
        bind(encoder)
        let width = min(max(pipeline.threadExecutionWidth, 1), count)
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
        )
        encoder.endEncoding()
    }

    private func validate(buffer: MTLBuffer, byteCount: Int) throws {
        guard buffer.length >= byteCount else {
            throw GSPError.outputBufferTooSmall(required: byteCount, actual: buffer.length)
        }
    }

    public func commitAndWait(_ commandBuffer: MTLCommandBuffer) throws {
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error {
            throw error
        }
    }
}

@usableFromInline
struct GSPWaveformUniforms {
    @usableFromInline var plot: GSPPlotUniforms
    @usableFromInline var sampleCount: UInt32
    @usableFromInline var sampleRate: Float

    @usableFromInline
    init(plot: GSPPlotUniforms, sampleCount: UInt32, sampleRate: Float) {
        self.plot = plot
        self.sampleCount = sampleCount
        self.sampleRate = sampleRate
    }
}

@usableFromInline
struct GSPSpectrumUniforms {
    @usableFromInline var plot: GSPPlotUniforms
    @usableFromInline var sampleCount: UInt32
    @usableFromInline var binCount: UInt32
    @usableFromInline var sampleRate: Float

    @usableFromInline
    init(plot: GSPPlotUniforms, sampleCount: UInt32, binCount: UInt32, sampleRate: Float) {
        self.plot = plot
        self.sampleCount = sampleCount
        self.binCount = binCount
        self.sampleRate = sampleRate
    }
}

@usableFromInline
struct GSPComplexUniforms {
    @usableFromInline var plot: GSPPlotUniforms
    @usableFromInline var count: UInt32

    @usableFromInline
    init(plot: GSPPlotUniforms, count: UInt32) {
        self.plot = plot
        self.count = count
    }
}

@usableFromInline
struct GSPUnitCircleUniforms {
    @usableFromInline var plot: GSPPlotUniforms
    @usableFromInline var segmentCount: UInt32

    @usableFromInline
    init(plot: GSPPlotUniforms, segmentCount: UInt32) {
        self.plot = plot
        self.segmentCount = segmentCount
    }
}

@usableFromInline
struct GSPMeshUniforms {
    @usableFromInline var modelViewProjection: simd_float4x4

    @usableFromInline
    init(modelViewProjection: simd_float4x4) {
        self.modelViewProjection = modelViewProjection
    }
}

extension Graph {
    public final class Plot2D {
        public struct Series {
            public var x: MTLBuffer
            public var y: MTLBuffer
            public var count: Int
            public var color: SIMD4<Float>
            public var primitive: MTLPrimitiveType

            public init(
                x: MTLBuffer,
                y: MTLBuffer,
                count: Int,
                color: SIMD4<Float> = SIMD4<Float>(0.90, 0.92, 1.00, 1.00),
                primitive: MTLPrimitiveType = .lineStrip
            ) {
                self.x = x
                self.y = y
                self.count = count
                self.color = color
                self.primitive = primitive
            }
        }

        public struct ClipSeries {
            public var vertices: MTLBuffer
            public var count: Int
            public var color: SIMD4<Float>
            public var primitive: MTLPrimitiveType

            public init(
                vertices: MTLBuffer,
                count: Int,
                color: SIMD4<Float> = SIMD4<Float>(0.90, 0.92, 1.00, 1.00),
                primitive: MTLPrimitiveType = .lineStrip
            ) {
                self.vertices = vertices
                self.count = count
                self.color = color
                self.primitive = primitive
            }
        }

        public struct IndexedClipSeries {
            public var vertices: MTLBuffer
            public var indices: MTLBuffer
            public var indexCount: Int
            public var indexType: MTLIndexType
            public var color: SIMD4<Float>
            public var primitive: MTLPrimitiveType

            public init(
                vertices: MTLBuffer,
                indices: MTLBuffer,
                indexCount: Int,
                indexType: MTLIndexType = .uint32,
                color: SIMD4<Float> = SIMD4<Float>(0.70, 0.84, 1.00, 1.00),
                primitive: MTLPrimitiveType = .line
            ) {
                self.vertices = vertices
                self.indices = indices
                self.indexCount = indexCount
                self.indexType = indexType
                self.color = color
                self.primitive = primitive
            }
        }

        public var viewport: Viewport
        public var axisColor: SIMD4<Float>
        public var roiColor: SIMD4<Float>

        private let pipeline: MTLRenderPipelineState
        private let clipPipeline: MTLRenderPipelineState
        private let axisX: MTLBuffer
        private let axisY: MTLBuffer
        private let roiX: MTLBuffer
        private let roiY: MTLBuffer
        private var series: [Series]
        private var clipSeries: [ClipSeries]
        private var indexedClipSeries: [IndexedClipSeries]

        public init(
            format: MTLPixelFormat,
            device: MTLDevice,
            viewport: Viewport = .init(),
            axisColor: SIMD4<Float> = SIMD4<Float>(0.45, 0.48, 0.54, 1.00),
            roiColor: SIMD4<Float> = SIMD4<Float>(1.00, 0.78, 0.24, 0.90)
        ) throws {
            self.viewport = viewport
            self.axisColor = axisColor
            self.roiColor = roiColor
            series = []
            clipSeries = []
            indexedClipSeries = []

            let library = try device.makeDefaultLibrary(bundle: .module)
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.colorAttachments[0].pixelFormat = format
            descriptor.colorAttachments[0].isBlendingEnabled = true
            descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
            descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            descriptor.vertexFunction = library.makeFunction(name: "gsp_plot2d_vertex")
            descriptor.fragmentFunction = library.makeFunction(name: "gsp_color_fragment")
            pipeline = try device.makeRenderPipelineState(descriptor: descriptor)

            let clipDescriptor = MTLRenderPipelineDescriptor()
            clipDescriptor.colorAttachments[0].pixelFormat = format
            clipDescriptor.colorAttachments[0].isBlendingEnabled = true
            clipDescriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            clipDescriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            clipDescriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
            clipDescriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            clipDescriptor.vertexFunction = library.makeFunction(name: "gsp_plot2d_clip_vertex")
            clipDescriptor.fragmentFunction = library.makeFunction(name: "gsp_color_fragment")
            clipPipeline = try device.makeRenderPipelineState(descriptor: clipDescriptor)

            axisX = try Self.makeBuffer(device: device, capacity: 2, as: Float.self)
            axisY = try Self.makeBuffer(device: device, capacity: 2, as: Float.self)
            roiX = try Self.makeBuffer(device: device, capacity: 5, as: Float.self)
            roiY = try Self.makeBuffer(device: device, capacity: 5, as: Float.self)
        }

        public func setSeries(_ series: [Series]) {
            self.series = series
        }

        public func setClipSeries(_ series: [ClipSeries]) {
            clipSeries = series
        }

        public func setIndexedClipSeries(_ series: [IndexedClipSeries]) {
            indexedClipSeries = series
        }

        public func append(_ series: Series) {
            self.series.append(series)
        }

        public func append(_ series: ClipSeries) {
            clipSeries.append(series)
        }

        public func append(_ series: IndexedClipSeries) {
            indexedClipSeries.append(series)
        }

        public func removeAll() {
            series.removeAll()
            clipSeries.removeAll()
            indexedClipSeries.removeAll()
        }

        public func render(
            to target: MTLTexture,
            with commandBuffer: MTLCommandBuffer,
            clearColor: MTLClearColor? = MTLClearColor(red: 0.02, green: 0.025, blue: 0.03, alpha: 1.0)
        ) {
            let descriptor = MTLRenderPassDescriptor()
            descriptor.colorAttachments[0].texture = target
            descriptor.colorAttachments[0].storeAction = .store
            if let clearColor {
                descriptor.colorAttachments[0].clearColor = clearColor
                descriptor.colorAttachments[0].loadAction = .clear
            } else {
                descriptor.colorAttachments[0].loadAction = .load
            }

            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
                return
            }

            encoder.setRenderPipelineState(pipeline)
            var uniforms = GSPPlotUniforms(viewport: viewport)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<GSPPlotUniforms>.stride, index: 0)

            drawAxes(with: encoder)
            drawROI(with: encoder)

            for item in series where item.count > 0 {
                var color = item.color
                encoder.setFragmentBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
                encoder.setVertexBuffer(item.x, offset: 0, index: 1)
                encoder.setVertexBuffer(item.y, offset: 0, index: 2)
                encoder.drawPrimitives(type: item.primitive, vertexStart: 0, vertexCount: item.count)
            }

            encoder.setRenderPipelineState(clipPipeline)
            for item in clipSeries where item.count > 0 {
                var color = item.color
                encoder.setFragmentBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
                encoder.setVertexBuffer(item.vertices, offset: 0, index: 0)
                encoder.drawPrimitives(type: item.primitive, vertexStart: 0, vertexCount: item.count)
            }

            for item in indexedClipSeries where item.indexCount > 0 {
                var color = item.color
                encoder.setFragmentBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
                encoder.setVertexBuffer(item.vertices, offset: 0, index: 0)
                encoder.drawIndexedPrimitives(
                    type: item.primitive,
                    indexCount: item.indexCount,
                    indexType: item.indexType,
                    indexBuffer: item.indices,
                    indexBufferOffset: 0
                )
            }

            encoder.endEncoding()
        }
    }
}

extension Graph.Plot2D {
    private func drawAxes(with encoder: MTLRenderCommandEncoder) {
        if case .linear = viewport.y.scale, viewport.y.range.contains(0) {
            write([viewport.x.range.lowerBound, viewport.x.range.upperBound], to: axisX)
            write([Float(0), Float(0)], to: axisY)
            var color = axisColor
            encoder.setFragmentBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
            encoder.setVertexBuffer(axisX, offset: 0, index: 1)
            encoder.setVertexBuffer(axisY, offset: 0, index: 2)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: 2)
        }

        if case .linear = viewport.x.scale, viewport.x.range.contains(0) {
            write([Float(0), Float(0)], to: axisX)
            write([viewport.y.range.lowerBound, viewport.y.range.upperBound], to: axisY)
            var color = axisColor
            encoder.setFragmentBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
            encoder.setVertexBuffer(axisX, offset: 0, index: 1)
            encoder.setVertexBuffer(axisY, offset: 0, index: 2)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: 2)
        }
    }

    private func drawROI(with encoder: MTLRenderCommandEncoder) {
        guard let roi = viewport.roi else {
            return
        }

        write([roi.x.lowerBound, roi.x.upperBound, roi.x.upperBound, roi.x.lowerBound, roi.x.lowerBound], to: roiX)
        write([roi.y.lowerBound, roi.y.lowerBound, roi.y.upperBound, roi.y.upperBound, roi.y.lowerBound], to: roiY)
        var color = roiColor
        encoder.setFragmentBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
        encoder.setVertexBuffer(roiX, offset: 0, index: 1)
        encoder.setVertexBuffer(roiY, offset: 0, index: 2)
        encoder.drawPrimitives(type: .lineStrip, vertexStart: 0, vertexCount: 5)
    }

    private func write<Element>(_ values: [Element], to buffer: MTLBuffer) {
        values.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else {
                return
            }
            buffer.contents().copyMemory(from: baseAddress, byteCount: bytes.count)
        }
    }

    private static func makeBuffer<Element>(device: MTLDevice, capacity: Int, as type: Element.Type) throws -> MTLBuffer {
        let length = max(capacity, 1) * MemoryLayout<Element>.stride
        guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw GSPError.bufferAllocationFailed(length)
        }
        return buffer
    }
}

extension Graph {
    public struct PreparedWaveform {
        public var vertices: MTLBuffer
        public var count: Int
        public var color: SIMD4<Float>

        public init(vertices: MTLBuffer, count: Int, color: SIMD4<Float>) {
            self.vertices = vertices
            self.count = count
            self.color = color
        }

        public func series() -> Plot2D.ClipSeries {
            .init(vertices: vertices, count: count, color: color, primitive: .lineStrip)
        }
    }

    public struct PreparedSpectrum {
        public var vertices: MTLBuffer
        public var magnitudes: MTLBuffer
        public var count: Int
        public var color: SIMD4<Float>

        public init(vertices: MTLBuffer, magnitudes: MTLBuffer, count: Int, color: SIMD4<Float>) {
            self.vertices = vertices
            self.magnitudes = magnitudes
            self.count = count
            self.color = color
        }

        public func series() -> Plot2D.ClipSeries {
            .init(vertices: vertices, count: count, color: color, primitive: .lineStrip)
        }
    }

    public struct PreparedPoleZero {
        public var unitCircle: MTLBuffer
        public var poles: MTLBuffer
        public var zeros: MTLBuffer
        public var unitCircleCount: Int
        public var poleCount: Int
        public var zeroCount: Int

        public init(
            unitCircle: MTLBuffer,
            poles: MTLBuffer,
            zeros: MTLBuffer,
            unitCircleCount: Int,
            poleCount: Int,
            zeroCount: Int
        ) {
            self.unitCircle = unitCircle
            self.poles = poles
            self.zeros = zeros
            self.unitCircleCount = unitCircleCount
            self.poleCount = poleCount
            self.zeroCount = zeroCount
        }

        public func series(
            unitCircleColor: SIMD4<Float> = SIMD4<Float>(0.45, 0.48, 0.54, 1.00),
            poleColor: SIMD4<Float> = SIMD4<Float>(1.00, 0.38, 0.32, 1.00),
            zeroColor: SIMD4<Float> = SIMD4<Float>(0.36, 0.72, 1.00, 1.00)
        ) -> [Plot2D.ClipSeries] {
            [
                .init(vertices: unitCircle, count: unitCircleCount, color: unitCircleColor, primitive: .lineStrip),
                .init(vertices: poles, count: poleCount, color: poleColor, primitive: .point),
                .init(vertices: zeros, count: zeroCount, color: zeroColor, primitive: .point)
            ]
        }
    }

    public struct PreparedMesh {
        public var vertices: MTLBuffer
        public var indices: MTLBuffer
        public var indexCount: Int

        public init(vertices: MTLBuffer, indices: MTLBuffer, indexCount: Int) {
            self.vertices = vertices
            self.indices = indices
            self.indexCount = indexCount
        }

        public func wireframeSeries(
            color: SIMD4<Float> = SIMD4<Float>(0.70, 0.84, 1.00, 1.00)
        ) -> Plot2D.IndexedClipSeries {
            .init(vertices: vertices, indices: indices, indexCount: indexCount, color: color, primitive: .line)
        }
    }
}

extension Graph {
    public struct Waveform: Sendable, Equatable {
        public var sampleRate: Float
        public var viewport: Viewport
        public var color: SIMD4<Float>

        public init(
            sampleRate: Float,
            viewport: Viewport = .init(x: .init(0 ... 1), y: .init(-1 ... 1)),
            color: SIMD4<Float> = SIMD4<Float>(0.90, 0.92, 1.00, 1.00)
        ) {
            self.sampleRate = sampleRate
            self.viewport = viewport
            self.color = color
        }

        public func prepare(samples: [Float], using processor: GPUProcessor) throws -> PreparedWaveform {
            let sampleBuffer = try processor.makeBuffer(copying: samples)
            let vertexBuffer = try processor.makeBuffer(capacity: samples.count, as: SIMD2<Float>.self)
            let commandBuffer = try processor.makeCommandBuffer()
            try processor.encodeWaveformVertices(
                samples: sampleBuffer,
                sampleCount: samples.count,
                sampleRate: sampleRate,
                viewport: viewport,
                output: vertexBuffer,
                commandBuffer: commandBuffer
            )
            try processor.commitAndWait(commandBuffer)
            return .init(vertices: vertexBuffer, count: samples.count, color: color)
        }
    }

    public struct Spectrum: Sendable, Equatable {
        public var sampleRate: Float
        public var binCount: Int?
        public var viewport: Viewport
        public var color: SIMD4<Float>

        public init(
            sampleRate: Float,
            binCount: Int? = nil,
            viewport: Viewport? = nil,
            color: SIMD4<Float> = SIMD4<Float>(0.52, 0.88, 0.64, 1.00)
        ) {
            self.sampleRate = sampleRate
            self.binCount = binCount
            self.viewport = viewport ?? .init(x: .init(0 ... sampleRate * 0.5), y: .init(0 ... 1))
            self.color = color
        }

        public func prepare(samples: [Float], using processor: GPUProcessor) throws -> PreparedSpectrum {
            let resolvedBinCount = binCount ?? (samples.count / 2 + 1)
            let sampleBuffer = try processor.makeBuffer(copying: samples)
            let vertexBuffer = try processor.makeBuffer(capacity: resolvedBinCount, as: SIMD2<Float>.self)
            let magnitudeBuffer = try processor.makeBuffer(capacity: resolvedBinCount, as: Float.self)
            let commandBuffer = try processor.makeCommandBuffer()
            try processor.encodeSpectrum(
                samples: sampleBuffer,
                sampleCount: samples.count,
                sampleRate: sampleRate,
                binCount: resolvedBinCount,
                viewport: viewport,
                output: vertexBuffer,
                magnitudes: magnitudeBuffer,
                commandBuffer: commandBuffer
            )
            try processor.commitAndWait(commandBuffer)
            return .init(vertices: vertexBuffer, magnitudes: magnitudeBuffer, count: resolvedBinCount, color: color)
        }
    }

    public struct PoleZero: Sendable, Equatable {
        public var poles: [SIMD2<Float>]
        public var zeros: [SIMD2<Float>]
        public var viewport: Viewport
        public var unitCircleSegments: Int

        public init(
            poles: [SIMD2<Float>] = [],
            zeros: [SIMD2<Float>] = [],
            viewport: Viewport = .init(x: .init(-1.2 ... 1.2), y: .init(-1.2 ... 1.2)),
            unitCircleSegments: Int = 256
        ) {
            self.poles = poles
            self.zeros = zeros
            self.viewport = viewport
            self.unitCircleSegments = unitCircleSegments
        }

        public func prepare(using processor: GPUProcessor) throws -> PreparedPoleZero {
            let unitCircleCount = unitCircleSegments + 1
            let unitCircleBuffer = try processor.makeBuffer(capacity: unitCircleCount, as: SIMD2<Float>.self)
            let poleInput = try processor.makeBuffer(copying: poles)
            let zeroInput = try processor.makeBuffer(copying: zeros)
            let poleVertices = try processor.makeBuffer(capacity: poles.count, as: SIMD2<Float>.self)
            let zeroVertices = try processor.makeBuffer(capacity: zeros.count, as: SIMD2<Float>.self)
            let commandBuffer = try processor.makeCommandBuffer()

            try processor.encodeUnitCircleVertices(
                segmentCount: unitCircleSegments,
                viewport: viewport,
                output: unitCircleBuffer,
                commandBuffer: commandBuffer
            )
            try processor.encodeComplexVertices(
                points: poleInput,
                count: poles.count,
                viewport: viewport,
                output: poleVertices,
                commandBuffer: commandBuffer
            )
            try processor.encodeComplexVertices(
                points: zeroInput,
                count: zeros.count,
                viewport: viewport,
                output: zeroVertices,
                commandBuffer: commandBuffer
            )
            try processor.commitAndWait(commandBuffer)

            return .init(
                unitCircle: unitCircleBuffer,
                poles: poleVertices,
                zeros: zeroVertices,
                unitCircleCount: unitCircleCount,
                poleCount: poles.count,
                zeroCount: zeros.count
            )
        }
    }

    public struct MeshModel: Sendable, Equatable {
        public var vertices: [SIMD3<Float>]
        public var triangleIndices: [UInt32]

        public init(vertices: [SIMD3<Float>], triangleIndices: [UInt32]) {
            self.vertices = vertices
            self.triangleIndices = triangleIndices
        }

        public var wireframeIndices: [UInt32] {
            guard triangleIndices.count.isMultiple(of: 3) else {
                return triangleIndices
            }

            var indices: [UInt32] = []
            indices.reserveCapacity(triangleIndices.count * 2)
            for triangle in stride(from: 0, to: triangleIndices.count, by: 3) {
                let a = triangleIndices[triangle]
                let b = triangleIndices[triangle + 1]
                let c = triangleIndices[triangle + 2]
                indices.append(contentsOf: [a, b, b, c, c, a])
            }
            return indices
        }

        public func prepareWireframe(
            using processor: GPUProcessor,
            modelViewProjection: simd_float4x4
        ) throws -> PreparedMesh {
            let sourceBuffer = try processor.makeBuffer(copying: vertices)
            let projectedBuffer = try processor.makeBuffer(capacity: vertices.count, as: SIMD2<Float>.self)
            let indices = wireframeIndices
            let indexBuffer = try processor.makeBuffer(copying: indices)
            let commandBuffer = try processor.makeCommandBuffer()
            try processor.encodeMeshProjection(
                vertices: sourceBuffer,
                vertexCount: vertices.count,
                modelViewProjection: modelViewProjection,
                output: projectedBuffer,
                commandBuffer: commandBuffer
            )
            try processor.commitAndWait(commandBuffer)
            return .init(vertices: projectedBuffer, indices: indexBuffer, indexCount: indices.count)
        }

        public static var cube: MeshModel {
            .init(
                vertices: [
                    SIMD3<Float>(-0.5, -0.5, -0.5),
                    SIMD3<Float>(0.5, -0.5, -0.5),
                    SIMD3<Float>(0.5, 0.5, -0.5),
                    SIMD3<Float>(-0.5, 0.5, -0.5),
                    SIMD3<Float>(-0.5, -0.5, 0.5),
                    SIMD3<Float>(0.5, -0.5, 0.5),
                    SIMD3<Float>(0.5, 0.5, 0.5),
                    SIMD3<Float>(-0.5, 0.5, 0.5)
                ],
                triangleIndices: [
                    0, 1, 2, 0, 2, 3,
                    4, 6, 5, 4, 7, 6,
                    0, 4, 5, 0, 5, 1,
                    1, 5, 6, 1, 6, 2,
                    2, 6, 7, 2, 7, 3,
                    3, 7, 4, 3, 4, 0
                ]
            )
        }
    }
}

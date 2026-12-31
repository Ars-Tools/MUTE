//
//  Framewise+MPS.swift
//  MUTE.DSP — MetalPerformanceShaders / MPSGraph Windowed Overlap-Add Frame Processor (`Framewise.MPS.Ne`)
//

@preconcurrency import Dispatch
@preconcurrency import Foundation
@preconcurrency import Metal
@preconcurrency import MetalPerformanceShaders
@preconcurrency import MetalPerformanceShadersGraph
import Accelerate
import CoreMedia
import Numerics
import Synchronization

extension MPSGraphExecutableExecutionDescriptor {
	@inlinable
	@inline(__always)
	convenience init(complete task: @escaping (Optional<Swift.Error>) -> Void) {
		self.init()
		completionHandler = { task($1) }
	}
}

extension Framewise {
	public enum MPS {
		public struct Ne<Source: Stream>: Stream, _GraphRewrite, @unchecked Sendable {
			public typealias Element = Source.Element
			public let source: Source
			public let window: Window
			public let stride: Stride
			public let output: Int
			public let device: MTLDevice
			public let ioproc: @Sendable (CMTime, MPSMatrixDescriptor, MPSMatrixDescriptor) throws -> @Sendable (CMTime, MPSMatrix, MPSMatrix, @escaping (Optional<Swift.Error>) -> Void) -> Void

			public init(
				source: Source,
				window: Window,
				stride: Stride,
				output: Int,
				device: MTLDevice,
				ioproc: @escaping @Sendable (CMTime, MPSMatrixDescriptor, MPSMatrixDescriptor) throws -> @Sendable (CMTime, MPSMatrix, MPSMatrix, @escaping (Optional<Swift.Error>) -> Void) -> Void
			) {
				self.source = source
				self.window = window
				self.stride = stride
				self.output = output
				self.device = device
				self.ioproc = ioproc
			}

			@inlinable
			public var count: Int { output }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard output > 0 else { throw DSPError.invalidChannelCount(output) }
				let interval = sampleIntervalCMTime(sampleRate: sampleRate)
				let upstream = try source(sampleRate: sampleRate, capacity: capacity)
				let inCh = upstream.count
				let outCh = output
				let win = window.coefficients(sampleRate: sampleRate)
				let winF32 = win.map(Float32.init)
				let winLen = max(1, win.count)
				let hop = stride.hopSamples(windowLength: winLen, sampleRate: sampleRate)

				let rowBytes = MPSMatrixDescriptor.rowBytes(forColumns: winLen, dataType: .float32)
				let descI = MPSMatrixDescriptor(rows: inCh, columns: winLen, rowBytes: rowBytes, dataType: .float32)
				let descO = MPSMatrixDescriptor(rows: outCh, columns: winLen, rowBytes: rowBytes, dataType: .float32)
				let period = capacity * 2 + winLen * 2
				let heapDesc = MTLHeapDescriptor()
				heapDesc.storageMode = .shared
				heapDesc.size = max(4096, (descI.matrixBytes + descO.matrixBytes) * ((period - 1) / hop + 4))
				guard let mtlHeap = device.makeHeap(descriptor: heapDesc) else {
					throw DSPError.allocationFailed("MTLDevice.makeHeap")
				}
				let worker = try ioproc(interval, descI, descO)
				let ring = Mutex(Buffer(stream: inCh + outCh, period: period))
				let olaScratch = Buffer(stream: 1, period: winLen)
				let throttle = DispatchSemaphore(value: 1)
				let inElemBytes = align64(inCh * capacity * MemoryLayout<Element>.stride)

				return Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: inElemBytes + upstream.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					guard n > 0 else { return }
					let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: inCh, frameCount: n, stride: n)
					upstream.render(ctx.advancingWorkspace(by: inElemBytes), inBuf)
					let cursor = max(0, Int(ctx.sampleTime))

					ring.withLock { buf in
						if ctx.flags.contains(.reset) {
							Float64.Zero(x: buf.start, inc: 1, length: buf.stream * buf.period)
						}
						let ib = buf.start
						let ob = ib.advanced(by: inCh * period)
						for ch in 0..<inCh {
							Framewise.Ring.writeInput(
								from: UnsafePointer(inBuf.channelPointer(ch)),
								into: ib.advanced(by: ch * period),
								period: period,
								startIndex: cursor + winLen + capacity,
								count: n
							)
						}
						for ch in 0..<outCh {
							Framewise.Ring.drainAndClear(
								from: ob.advanced(by: ch * period),
								period: period,
								startIndex: cursor,
								into: out.channelPointer(ch),
								count: n
							)
						}
					}

					let lower = ((cursor - 1) / hop + 1) * hop
					let upper = ((cursor + n - 1) / hop + 1) * hop
					for off in Swift.stride(from: lower, to: upper, by: hop) {
						guard let bufI = mtlHeap.makeBuffer(length: descI.matrixBytes),
							  let bufO = mtlHeap.makeBuffer(length: descO.matrixBytes) else { continue }
						winF32.withUnsafeBufferPointer { w32Buf in
							let w32Ptr = w32Buf.baseAddress!
							ring.withLock { buf in
								let ib = buf.start
								for ch in 0..<inCh {
									let dst = bufI.contents().advanced(by: ch * descI.rowBytes).assumingMemoryBound(to: Float32.self)
									Framewise.Ring.gatherWindowedF32(
										from: UnsafePointer(ib.advanced(by: ch * period)),
										period: period,
										startIndex: off,
										windowF32: w32Ptr,
										into: dst,
										winLen: winLen
									)
								}
							}
						}
						throttle.wait()
						worker(
							CMTimeMultiply(interval, multiplier: Int32(clamping: off)),
							MPSMatrix(buffer: bufI, descriptor: descI),
							MPSMatrix(buffer: bufO, descriptor: descO)
						) { err in
							defer { throttle.signal() }
							guard err == nil else { return }
							let wIdx = (off + capacity) % period
							win.withUnsafeBufferPointer { winBuf in
								let winPtr = winBuf.baseAddress!
								ring.withLock { buf in
									let ob = buf.start.advanced(by: inCh * period)
									for ch in 0..<outCh {
										let src = bufO.contents().advanced(by: ch * descO.rowBytes).assumingMemoryBound(to: Float32.self)
										Framewise.Ring.overlapAddF32(
											from: UnsafePointer(src),
											synthWindow: winPtr,
											scratchF64: olaScratch.start,
											into: ob.advanced(by: ch * period),
											period: period,
											startIndex: wIdx,
											winLen: winLen
										)
									}
								}
							}
						}
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(source, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(source: _weakenStreamBackEdges(source, targeting: ids), window: window, stride: stride, output: output, device: device, ioproc: ioproc)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
				if _streamContainsDirectClassAnchor(source, targeting: ids) {
					return Ne<AnyStream<Element>>(source: _weakenChildErased(source, targeting: ids), window: window, stride: stride, output: output, device: device, ioproc: ioproc)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

public func framewise<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output: Int,
	device: MTLDevice,
	ioproc: @escaping @Sendable (CMTime, MPSMatrixDescriptor, MPSMatrixDescriptor) throws -> @Sendable (CMTime, MPSMatrix, MPSMatrix, @escaping (Optional<Swift.Error>) -> Void) -> Void
) -> Framewise.MPS.Ne<S> {
	Framewise.MPS.Ne(source: source, window: window, stride: stride, output: output, device: device, ioproc: ioproc)
}

public func framewise<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output: Int,
	device: MTLDevice,
	ioproc: @escaping @Sendable (CMTime, MPSMatrix, MPSMatrix, (Optional<Swift.Error>) -> Void) -> Void
) -> Framewise.MPS.Ne<S> {
	Framewise.MPS.Ne(source: source, window: window, stride: stride, output: output, device: device) { _, _, _ in ioproc }
}

private struct CompiledMPSHandles: @unchecked Sendable {
	let graph: MPSGraph
	let t: MPSGraphTensor
	let x: MPSGraphTensor
	let exec: MPSGraphExecutable
}

public func framewise<S: Stream>(
	_ source: S,
	window: Framewise.Window,
	stride: Framewise.Stride,
	output: Int,
	thread: MTLCommandQueue,
	tensor: @escaping @Sendable (CMTime, MPSGraph, MPSGraphTensor, MPSGraphTensor) -> MPSGraphTensor
) -> Framewise.MPS.Ne<S> {
	Framewise.MPS.Ne(source: source, window: window, stride: stride, output: output, device: thread.device) { t0, dIn, dOut in
		let g = MPSGraph()
		let t = g.placeholder(shape: nil, dataType: .float32, name: nil)
		let x = g.placeholder(shape: [NSNumber(value: dIn.rows), NSNumber(value: dIn.columns)], dataType: dIn.dataType, name: nil)
		let y = tensor(t0, g, t, x)
		guard y.shape == [NSNumber(value: dOut.rows), NSNumber(value: dOut.columns)] else {
			throw DSPError.incompatibleChannelBroadcast(lhs: dIn.rows, rhs: dOut.rows)
		}
		let exec = g.compile(
			with: .init(mtlDevice: thread.device),
			feeds: [
				t: .init(shape: t.shape, dataType: t.dataType),
				x: .init(shape: x.shape, dataType: x.dataType)
			],
			targetTensors: [y],
			targetOperations: nil,
			compilationDescriptor: nil
		)
		let handles = CompiledMPSHandles(graph: g, t: t, x: x, exec: exec)
		return { moment, mIn, mOut, done in
			let q = MPSCommandBuffer(from: thread)
			defer { q.commit() }
			let feeds = [
				handles.t: MPSGraphTensorData(MPSTemporaryNDArray(device: q.device, scalar: moment.seconds)),
				handles.x: MPSGraphTensorData(mIn)
			]
			handles.exec.encode(
				to: q,
				inputs: handles.graph.placeholderTensors.compactMap { feeds[$0] },
				results: [MPSGraphTensorData(mOut)],
				executionDescriptor: .init(complete: done)
			)
		}
	}
}

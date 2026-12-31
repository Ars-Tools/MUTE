//
//  Mix+Matrix.swift
//  MUTE.DSP — Lock-Free Matrix Mixer (`Matrix.Kr`) Backed by `TripleBufferMailbox` & `DSPScalar.gemmMix`
//

import Accelerate
import Foundation
import Signal
import typealias BLAS.op_t

public enum Matrix {
	public enum Format: Sendable {
		case dense
		case sparse
	}

	public struct Kr<Source: Stream, WeightSig: Signal>: Stream, _GraphRewrite
	where WeightSig.Element == (Int, Int, Float64) {
		public typealias Element = Source.Element
		public let source: Source
		public let weight: WeightSig
		public let format: Format
		public let output: Int

		public init(source: Source, weight: WeightSig, format: Format = .dense, output: Int) {
			self.source = source
			self.weight = weight
			self.format = format
			self.output = output
		}

		@inlinable
		public var count: Int { output }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard output > 0 else { throw DSPError.invalidChannelCount(output) }
			let upstream = try source(sampleRate: sampleRate, capacity: capacity)
			let inCh = upstream.count
			let outCh = output

			let mailbox = TripleBufferMailbox<Element>(count: outCh * inCh, repeating: .zero)
			let bag = SubscriptionBag()
			bag.insert(weight.subscribe { [mailbox] row, col, val in
				guard row >= 0 && row < outCh && col >= 0 && col < inCh else { return }
				mailbox.writeElement(at: row + outCh * col, value: Element(val))
			})

			let inBytes = align64(inCh * capacity * MemoryLayout<Element>.stride)
			let needOutScratch = true
			let outBytes = align64(outCh * capacity * MemoryLayout<Element>.stride)
			let totalScratch = inBytes + (needOutScratch ? outBytes : 0)

			return Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: totalScratch + upstream.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				let subCtx = ctx.advancingWorkspace(by: totalScratch)
				let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: inCh, frameCount: n, stride: n)
				upstream.render(subCtx, inBuf)

				withExtendedLifetime(bag) {
					guard n > 0 else { return }
					let wPtr = mailbox.readPointer()
					switch out.storage {
					case .strided(let dstBase, let dstStride):
						Element.GEMM(
							m: n, n: outCh, k: inCh,
							α: 1, a: UnsafePointer(inBuf.channelPointer(0)), ld: n, op: .N,
							b: wPtr, ld: outCh, op: .T,
							β: 0, c: dstBase, ld: dstStride
						)
					default:
						let outTmp = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: inBytes, channelCount: outCh, frameCount: n, stride: n)
						Element.GEMM(
							m: n, n: outCh, k: inCh,
							α: 1, a: UnsafePointer(inBuf.channelPointer(0)), ld: n, op: .N,
							b: wPtr, ld: outCh, op: .T,
							β: 0, c: outTmp.channelPointer(0), ld: n
						)
						out.copy(from: PlanarBuffer(outTmp), frames: n)
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), weight: weight, format: format, output: output)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Kr<AnyStream<Element>, WeightSig>(source: _weakenChildErased(source, targeting: ids), weight: weight, format: format, output: output)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func mix<S: Stream, Sig: Signal>(
	_ source: S,
	weight matrix: Sig,
	output: Int,
	format: Matrix.Format = .dense
) -> Matrix.Kr<S, Sig> where Sig.Element == (Int, Int, Float64) {
	Matrix.Kr(source: source, weight: matrix, format: format, output: output)
}

public func mix<S: Stream, Rows: Collection>(
	_ source: S,
	weight matrix: Rows,
	format: Matrix.Format = .dense
) -> Matrix.Kr<S, SequenceSignal<Array<(Int, Int, Float64)>>>
where Rows.Element: Sequence, Rows.Element.Element == Float64 {
	let entries = matrix.enumerated().flatMap { row, cols in
		cols.enumerated().map { col, val in (row, col, val) }
	}
	return Matrix.Kr(source: source, weight: entries.signal, format: format, output: matrix.count)
}

public func mix<S: Stream>(
	_ source: S,
	weight matrix: [SIMD2<Int>: Float64],
	output: Int,
	format: Matrix.Format = .dense
) -> Matrix.Kr<S, SequenceSignal<Array<(Int, Int, Float64)>>> {
	let entries = matrix.map { ($0.key.x, $0.key.y, $0.value) }
	return Matrix.Kr(source: source, weight: entries.signal, format: format, output: output)
}

public func mix<S: Stream, M: AccelerateMatrixBuffer<Float64>>(
	_ source: S,
	weight matrix: M,
	format: Matrix.Format = .dense
) -> Matrix.Kr<S, SequenceSignal<Array<(Int, Int, Float64)>>> {
	let entries: [(Int, Int, Float64)] = matrix.withUnsafeBufferPointer { buffer in
		switch matrix.accelerateMatrixOrder {
		case .rowMajor:
			return (0..<matrix.rowCount).flatMap { row in
				let start = buffer.startIndex + row * matrix.leadingDimension
				let end = start + matrix.columnCount
				return buffer[start..<end].enumerated().map { (row, $0, $1) }
			}
		case .columnMajor:
			return (0..<matrix.columnCount).flatMap { col in
				let start = buffer.startIndex + col * matrix.leadingDimension
				let end = start + matrix.rowCount
				return buffer[start..<end].enumerated().map { ($0, col, $1) }
			}
		}
	}
	return Matrix.Kr(source: source, weight: entries.signal, format: format, output: matrix.rowCount)
}

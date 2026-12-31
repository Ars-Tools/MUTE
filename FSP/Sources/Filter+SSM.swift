//
//  Filter+SSM.swift
//  MUTE.FSP — State-Space Filter (`Filter.StateSparse.Kr`)
//

import Auxiliary
import CoreMedia
import DSP
import Dense
import KSP
import Layout
import Signal
import Synchronization

extension DSP.Filter {
	public enum StateSparse {
		public struct Kr<
			Input: DSP.Stream,
			ASig: Signal<((Int, Int), Float64)>,
			BSig: Signal<((Int, Int), Float64)>,
			CSig: Signal<((Int, Int), Float64)>,
			DSig: Signal<((Int, Int), Float64)>
		>: DSP.Stream, _GraphRewrite {
			public typealias Element = Input.Element
			public let input: Input
			public let state: Int
			public let count: Int
			public let a: ASig
			public let b: BSig
			public let c: CSig
			public let d: DSig

			public init(input: Input, state: Int, count: Int, a: ASig, b: BSig, c: CSig, d: DSig) {
				self.input = input
				self.state = state
				self.count = count
				self.a = a
				self.b = b
				self.c = c
				self.d = d
			}

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard count > 0 else { throw DSPError.invalidChannelCount(count) }
				let inKernel = try input(sampleRate: sampleRate, capacity: capacity)
				let inCh = inKernel.count
				let outCh = count
				let stDim = max(1, state)

				let obj = Autorelease.Object(object: ssm_filter_create(inCh, outCh, stDim)) { ssm_filter_destroy($0) }
				let aBox = TripleBufferMailbox<Float64>(count: stDim * stDim, repeating: 0.0)
				let bBox = TripleBufferMailbox<Float64>(count: stDim * inCh, repeating: 0.0)
				let cBox = TripleBufferMailbox<Float64>(count: outCh * stDim, repeating: 0.0)
				let dBox = TripleBufferMailbox<Float64>(count: outCh * inCh, repeating: 0.0)
				let bag = SubscriptionBag()

				bag.insert(a.subscribe { [aBox] entry in
					let ((r, col), val) = entry
					if r >= 0 && r < stDim && col >= 0 && col < stDim {
						aBox.writeElement(at: r * stDim + col, value: val)
					}
				})
				bag.insert(b.subscribe { [bBox] entry in
					let ((r, col), val) = entry
					if r >= 0 && r < stDim && col >= 0 && col < inCh {
						bBox.writeElement(at: r * inCh + col, value: val)
					}
				})
				bag.insert(c.subscribe { [cBox] entry in
					let ((r, col), val) = entry
					if r >= 0 && r < outCh && col >= 0 && col < stDim {
						cBox.writeElement(at: r * stDim + col, value: val)
					}
				})
				bag.insert(d.subscribe { [dBox] entry in
					let ((r, col), val) = entry
					if r >= 0 && r < outCh && col >= 0 && col < inCh {
						dBox.writeElement(at: r * inCh + col, value: val)
					}
				})

				// Apply initial Sample-0 synchronous seed values immediately:
				let initA = aBox.readPointer()
				for r in 0..<stDim { for col in 0..<stDim { ssm_filter_set(obj.reference, .A, r, col, initA[r * stDim + col]) } }
				let initB = bBox.readPointer()
				for r in 0..<stDim { for col in 0..<inCh { ssm_filter_set(obj.reference, .B, r, col, initB[r * inCh + col]) } }
				let initC = cBox.readPointer()
				for r in 0..<outCh { for col in 0..<stDim { ssm_filter_set(obj.reference, .C, r, col, initC[r * stDim + col]) } }
				let initD = dBox.readPointer()
				for r in 0..<outCh { for col in 0..<inCh { ssm_filter_set(obj.reference, .D, r, col, initD[r * inCh + col]) } }

				let elemBytes = align64(inCh * capacity * MemoryLayout<Element>.stride)
				let f64Bytes = align64((inCh + outCh) * capacity * MemoryLayout<Float64>.stride)
				let totalScratch = elemBytes + f64Bytes

				return DSP.Kernel(
					count: outCh,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + inKernel.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount

					let (ap, au) = withExtendedLifetime(bag) { aBox.acquireReadPointer() }
					if au {
						for r in 0..<stDim { for col in 0..<stDim { ssm_filter_set(obj.reference, .A, r, col, ap[r * stDim + col]) } }
					}
					let (bp, bu) = bBox.acquireReadPointer()
					if bu {
						for r in 0..<stDim { for col in 0..<inCh { ssm_filter_set(obj.reference, .B, r, col, bp[r * inCh + col]) } }
					}
					let (cp, cu) = cBox.acquireReadPointer()
					if cu {
						for r in 0..<outCh { for col in 0..<stDim { ssm_filter_set(obj.reference, .C, r, col, cp[r * stDim + col]) } }
					}
					let (dp, du) = dBox.acquireReadPointer()
					if du {
						for r in 0..<outCh { for col in 0..<inCh { ssm_filter_set(obj.reference, .D, r, col, dp[r * inCh + col]) } }
					}

					let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: inCh, frameCount: n, stride: n)
					inKernel.render(ctx.advancingWorkspace(by: totalScratch), inBuf)

					let inF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let outF64 = inF64.advanced(by: inCh * n)
					for ch in 0..<inCh {
						let s = inBuf.channelPointer(ch)
						let d = inF64.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
					ssm_filter(obj.reference, inF64, n, outF64, n, n)
					for ch in 0..<outCh {
						let s = outF64.advanced(by: ch * n)
						let d = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: n) }
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(input, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(input: _weakenStreamBackEdges(input, targeting: ids), state: state, count: count, a: a, b: b, c: c, d: d)
			}
		}
	}
}

public func filter<
	In: DSP.Stream,
	ASig: Signal<((Int, Int), Float64)>,
	BSig: Signal<((Int, Int), Float64)>,
	CSig: Signal<((Int, Int), Float64)>,
	DSig: Signal<((Int, Int), Float64)>
>(
	_ input: In,
	state: Int,
	count: Int,
	A: ASig,
	B: BSig,
	C: CSig,
	D: DSig
) -> DSP.Filter.StateSparse.Kr<In, ASig, BSig, CSig, DSig> {
	DSP.Filter.StateSparse.Kr(input: input, state: state, count: count, a: A, b: B, c: C, d: D)
}

public func filter<In: DSP.Stream>(
	_ input: In,
	A: some Dense.Matrix<Float64>,
	B: some Dense.Matrix<Float64>,
	C: some Dense.Matrix<Float64>,
	D: some Dense.Matrix<Float64>
) throws -> some DSP.Stream<In.Element> {
	let (_, Ak) = try A.evaluation(for: .rowMajor)
	let (_, Bk) = try B.evaluation(for: .rowMajor)
	let (_, Ck) = try C.evaluation(for: .rowMajor)
	let (_, Dk) = try D.evaluation(for: .rowMajor)
	return filter(
		input,
		state: broadcast(x: A.rows, y: B.rows),
		count: broadcast(x: C.rows, y: D.rows),
		A: AnySignal<((Int, Int), Float64)> { _ in
			let task = Task { _ = await Ak() }
			return SubscriptionToken { task.cancel() }
		},
		B: AnySignal<((Int, Int), Float64)> { _ in
			let task = Task { _ = await Bk() }
			return SubscriptionToken { task.cancel() }
		},
		C: AnySignal<((Int, Int), Float64)> { _ in
			let task = Task { _ = await Ck() }
			return SubscriptionToken { task.cancel() }
		},
		D: AnySignal<((Int, Int), Float64)> { _ in
			let task = Task { _ = await Dk() }
			return SubscriptionToken { task.cancel() }
		}
	)
}

//
//  Adaptive+VAR.swift
//  MUTE.FSP — Vector Autoregressive Lattice (`VAR.Residual`, `VAR.Kernel`, `VAR.Filter`)
//

import Auxiliary
import CoreMedia
import Darwin
import DSP
import KSP
import Signal

public enum VAR {
	public struct Residual<Source: DSP.Stream, Sig: Signal<Float64>>: DSP.Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let y: Source
		public let λ: Sig
		public let stage: Int

		public init(y: Source, λ: Sig, stage: Int) {
			self.y = y
			self.λ = λ
			self.stage = stage
		}

		@inlinable
		public var count: Int { y.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let yk = try y(sampleRate: sampleRate, capacity: capacity)
			let chCount = yk.count
			guard chCount > 0 else { throw DSPError.invalidChannelCount(chCount) }

			let lamBox = ScalarMailbox<Float64>(initial: 0.99)
			let bag = SubscriptionBag()
			bag.insert(λ.subscribe { [lamBox] val in lamBox.write(val) })
			let f64Bytes = align64(chCount * capacity * MemoryLayout<Float64>.stride)
			let stg = stage

			switch chCount {
			case 1:
				let flt = Autorelease.Object(object: var1_create(stg)) { var1_destroy($0) }
				var1_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: 1, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: f64Bytes + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var1_reset(flt.reference, 1.0) }
					var1_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					yk.render(ctx.advancingWorkspace(by: f64Bytes), out)
					let buf = ws.assumingMemoryBound(to: Float64.self)
					let p = out.channelPointer(0)
					if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: buf, inc: 1, length: n) }
					var1_r(flt.reference, buf, n, buf, n, n)
					if n > 0 { Element.Copy(x: UnsafePointer(buf), inc: 1, y: p, inc: 1, length: n) }
				}
			case 2:
				let flt = Autorelease.Object(object: var2_create(stg)) { var2_destroy($0) }
				var2_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: 2, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: f64Bytes + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var2_reset(flt.reference, 1.0) }
					var2_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					yk.render(ctx.advancingWorkspace(by: f64Bytes), out)
					let buf = ws.assumingMemoryBound(to: Float64.self)
					for ch in 0..<2 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: buf.advanced(by: ch * n), inc: 1, length: n) }
					}
					var2_r(flt.reference, buf, n, buf, n, n)
					for ch in 0..<2 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(buf.advanced(by: ch * n)), inc: 1, y: p, inc: 1, length: n) }
					}
				}
			case 3:
				let flt = Autorelease.Object(object: var3_create(stg)) { var3_destroy($0) }
				var3_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: 3, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: f64Bytes + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var3_reset(flt.reference, 1.0) }
					var3_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					yk.render(ctx.advancingWorkspace(by: f64Bytes), out)
					let buf = ws.assumingMemoryBound(to: Float64.self)
					for ch in 0..<3 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: buf.advanced(by: ch * n), inc: 1, length: n) }
					}
					var3_r(flt.reference, buf, n, buf, n, n)
					for ch in 0..<3 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(buf.advanced(by: ch * n)), inc: 1, y: p, inc: 1, length: n) }
					}
				}
			case 4:
				let flt = Autorelease.Object(object: var4_create(stg)) { var4_destroy($0) }
				var4_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: 4, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: f64Bytes + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var4_reset(flt.reference, 1.0) }
					var4_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					yk.render(ctx.advancingWorkspace(by: f64Bytes), out)
					let buf = ws.assumingMemoryBound(to: Float64.self)
					for ch in 0..<4 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: buf.advanced(by: ch * n), inc: 1, length: n) }
					}
					var4_r(flt.reference, buf, n, buf, n, n)
					for ch in 0..<4 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(buf.advanced(by: ch * n)), inc: 1, y: p, inc: 1, length: n) }
					}
				}
			default:
				let flt = Autorelease.Object(object: var_create(chCount, stg)) { var_destroy($0) }
				var_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: f64Bytes + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var_reset(flt.reference, 1.0) }
					var_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					yk.render(ctx.advancingWorkspace(by: f64Bytes), out)
					let buf = ws.assumingMemoryBound(to: Float64.self)
					for ch in 0..<chCount {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: buf.advanced(by: ch * n), inc: 1, length: n) }
					}
					var_r(flt.reference, buf, n, buf, n, n)
					for ch in 0..<chCount {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(buf.advanced(by: ch * n)), inc: 1, y: p, inc: 1, length: n) }
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(y, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(y: _weakenStreamBackEdges(y, targeting: ids), λ: λ, stage: stage)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(y, targeting: ids) {
				return Residual<AnyStream<Element>, Sig>(y: _weakenChildErased(y, targeting: ids), λ: λ, stage: stage)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	public struct Kernel<Source: DSP.Stream, Sig: Signal<Float64>>: DSP.Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let y: Source
		public let λ: Sig
		public let stage: Int

		public init(y: Source, λ: Sig, stage: Int) {
			self.y = y
			self.λ = λ
			self.stage = stage
		}

		@inlinable
		public var count: Int { 2 * stage * y.count * y.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let yk = try y(sampleRate: sampleRate, capacity: capacity)
			let yc = yk.count
			let stg = stage
			let outCh = 2 * stg * yc * yc
			guard yc > 0, outCh > 0 else { throw DSPError.invalidChannelCount(outCh) }

			let lamBox = ScalarMailbox<Float64>(initial: 0.99)
			let bag = SubscriptionBag()
			bag.insert(λ.subscribe { [lamBox] val in lamBox.write(val) })

			let elemInBytes = align64(yc * capacity * MemoryLayout<Element>.stride)
			let f64Bytes = align64((yc + outCh) * capacity * MemoryLayout<Float64>.stride)
			let totalScratch = elemInBytes + f64Bytes

			switch yc {
			case 1:
				let flt = Autorelease.Object(object: var1_create(stg)) { var1_destroy($0) }
				var1_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var1_reset(flt.reference, 1.0) }
					var1_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(ctx.advancingWorkspace(by: totalScratch), inBuf)
					let f64In = ws.advanced(by: elemInBytes).assumingMemoryBound(to: Float64.self)
					let f64Out = f64In.advanced(by: yc * n)
					for ch in 0..<yc {
						let p = inBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: f64In.advanced(by: ch * n), inc: 1, length: n) }
					}
					var1_p(flt.reference, f64In, n, f64Out, n, f64Out.advanced(by: 1 * stg * n), n, n)
					for ch in 0..<outCh {
						let dst = out.channelPointer(ch)
						let src = f64Out.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
				}
			case 2:
				let flt = Autorelease.Object(object: var2_create(stg)) { var2_destroy($0) }
				var2_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var2_reset(flt.reference, 1.0) }
					var2_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(ctx.advancingWorkspace(by: totalScratch), inBuf)
					let f64In = ws.advanced(by: elemInBytes).assumingMemoryBound(to: Float64.self)
					let f64Out = f64In.advanced(by: yc * n)
					for ch in 0..<yc {
						let p = inBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: f64In.advanced(by: ch * n), inc: 1, length: n) }
					}
					var2_p(flt.reference, f64In, n, f64Out, n, f64Out.advanced(by: 4 * stg * n), n, n)
					for ch in 0..<outCh {
						let dst = out.channelPointer(ch)
						let src = f64Out.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
				}
			case 3:
				let flt = Autorelease.Object(object: var3_create(stg)) { var3_destroy($0) }
				var3_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var3_reset(flt.reference, 1.0) }
					var3_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(ctx.advancingWorkspace(by: totalScratch), inBuf)
					let f64In = ws.advanced(by: elemInBytes).assumingMemoryBound(to: Float64.self)
					let f64Out = f64In.advanced(by: yc * n)
					for ch in 0..<yc {
						let p = inBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: f64In.advanced(by: ch * n), inc: 1, length: n) }
					}
					var3_p(flt.reference, f64In, n, f64Out, n, f64Out.advanced(by: 9 * stg * n), n, n)
					for ch in 0..<outCh {
						let dst = out.channelPointer(ch)
						let src = f64Out.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
				}
			case 4:
				let flt = Autorelease.Object(object: var4_create(stg)) { var4_destroy($0) }
				var4_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var4_reset(flt.reference, 1.0) }
					var4_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(ctx.advancingWorkspace(by: totalScratch), inBuf)
					let f64In = ws.advanced(by: elemInBytes).assumingMemoryBound(to: Float64.self)
					let f64Out = f64In.advanced(by: yc * n)
					for ch in 0..<yc {
						let p = inBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: f64In.advanced(by: ch * n), inc: 1, length: n) }
					}
					var4_p(flt.reference, f64In, n, f64Out, n, f64Out.advanced(by: 16 * stg * n), n, n)
					for ch in 0..<outCh {
						let dst = out.channelPointer(ch)
						let src = f64Out.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
				}
			default:
				let flt = Autorelease.Object(object: var_create(yc, stg)) { var_destroy($0) }
				var_lambda(flt.reference, lamBox.read())
				return DSP.Kernel(count: outCh, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + yk.workspaceByteCount) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let n = ctx.frameCount
					if ctx.flags.contains(.reset) { var_reset(flt.reference, 1.0) }
					var_lambda(flt.reference, withExtendedLifetime(bag) { lamBox.read() })
					let inBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(ctx.advancingWorkspace(by: totalScratch), inBuf)
					let f64In = ws.advanced(by: elemInBytes).assumingMemoryBound(to: Float64.self)
					let f64Out = f64In.advanced(by: yc * n)
					for ch in 0..<yc {
						let p = inBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: f64In.advanced(by: ch * n), inc: 1, length: n) }
					}
					var_p(flt.reference, f64In, n, f64Out, n, f64Out.advanced(by: yc * yc * stg * n), n, n)
					for ch in 0..<outCh {
						let dst = out.channelPointer(ch)
						let src = f64Out.advanced(by: ch * n)
						if n > 0 { Element.Copy(x: UnsafePointer(src), inc: 1, y: dst, inc: 1, length: n) }
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(y, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(y: _weakenStreamBackEdges(y, targeting: ids), λ: λ, stage: stage)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(y, targeting: ids) {
				return Kernel<AnyStream<Element>, Sig>(y: _weakenChildErased(y, targeting: ids), λ: λ, stage: stage)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}

	public struct Filter<Source: DSP.Stream, KernelStream: DSP.Stream>: DSP.Stream, _GraphRewrite
	where Source.Element == KernelStream.Element {
		public typealias Element = Source.Element
		public let x: Source
		public let y: KernelStream

		public init(x: Source, y: KernelStream) {
			self.x = x
			self.y = y
		}

		@inlinable
		public var count: Int { x.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try x(sampleRate: sampleRate, capacity: capacity)
			let yk = try y(sampleRate: sampleRate, capacity: capacity)
			let xc = xk.count
			let yc = yk.count
			guard xc > 0 else { throw DSPError.invalidChannelCount(xc) }
			let denom = 2 * xc * xc
			let qr = yc.quotientAndRemainder(dividingBy: denom)
			guard qr.remainder == 0, qr.quotient > 0 else {
				throw DSPError.incompatibleChannelBroadcast(lhs: xc, rhs: yc)
			}
			let stg = qr.quotient
			let space = stg * xc * xc
			let elemBytes = align64(yc * capacity * MemoryLayout<Element>.stride)
			let f64Bytes = align64((xc + yc + xc * xc) * capacity * MemoryLayout<Float64>.stride)
			let totalScratch = elemBytes + f64Bytes
			let childWS = max(xk.workspaceByteCount, yk.workspaceByteCount)

			switch xc {
			case 1:
				let state = Autorelease.Memory(repeating: Float64.zero, count: stg)
				return DSP.Kernel(count: 1, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + childWS) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { Darwin.memset(state.start, 0, stg * MemoryLayout<Float64>.stride) }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: totalScratch)
					xk.render(subCtx, out)
					let kBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(subCtx, kBuf)
					let xF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let kF64 = xF64.advanced(by: n)
					let p0 = out.channelPointer(0)
					if n > 0 { Element.Copy(x: UnsafePointer(p0), inc: 1, y: xF64, inc: 1, length: n) }
					for ch in 0..<yc {
						let kp = kBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(kp), inc: 1, y: kF64.advanced(by: ch * n), inc: 1, length: n) }
					}
					var1(xF64, n, xF64, n, kF64, n, kF64.advanced(by: stg * n), n, state.start.assumingMemoryBound(to: Float64.self), stg, n)
					if n > 0 { Element.Copy(x: UnsafePointer(xF64), inc: 1, y: p0, inc: 1, length: n) }
				}
			case 2:
				let state = Autorelease.Memory(repeating: SIMD2<Float64>.zero, count: stg)
				return DSP.Kernel(count: 2, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + childWS) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { Darwin.memset(state.start, 0, stg * MemoryLayout<SIMD2<Float64>>.stride) }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: totalScratch)
					xk.render(subCtx, out)
					let kBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(subCtx, kBuf)
					let xF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let kF64 = xF64.advanced(by: 2 * n)
					for ch in 0..<2 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: xF64.advanced(by: ch * n), inc: 1, length: n) }
					}
					for ch in 0..<yc {
						let kp = kBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(kp), inc: 1, y: kF64.advanced(by: ch * n), inc: 1, length: n) }
					}
					var2(xF64, n, xF64, n, kF64, n, kF64.advanced(by: 4 * stg * n), n, state.start.assumingMemoryBound(to: SIMD2<Float64>.self), stg, n)
					for ch in 0..<2 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(xF64.advanced(by: ch * n)), inc: 1, y: p, inc: 1, length: n) }
					}
				}
			case 3:
				let state = Autorelease.Memory(repeating: SIMD3<Float64>.zero, count: stg)
				return DSP.Kernel(count: 3, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + childWS) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { Darwin.memset(state.start, 0, stg * MemoryLayout<SIMD3<Float64>>.stride) }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: totalScratch)
					xk.render(subCtx, out)
					let kBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(subCtx, kBuf)
					let xF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let kF64 = xF64.advanced(by: 3 * n)
					for ch in 0..<3 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: xF64.advanced(by: ch * n), inc: 1, length: n) }
					}
					for ch in 0..<yc {
						let kp = kBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(kp), inc: 1, y: kF64.advanced(by: ch * n), inc: 1, length: n) }
					}
					var3(xF64, n, xF64, n, kF64, n, kF64.advanced(by: 9 * stg * n), n, state.start.assumingMemoryBound(to: SIMD3<Float64>.self), stg, n)
					for ch in 0..<3 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(xF64.advanced(by: ch * n)), inc: 1, y: p, inc: 1, length: n) }
					}
				}
			case 4:
				let state = Autorelease.Memory(repeating: SIMD4<Float64>.zero, count: stg)
				return DSP.Kernel(count: 4, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + childWS) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { Darwin.memset(state.start, 0, stg * MemoryLayout<SIMD4<Float64>>.stride) }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: totalScratch)
					xk.render(subCtx, out)
					let kBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(subCtx, kBuf)
					let xF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let kF64 = xF64.advanced(by: 4 * n)
					for ch in 0..<4 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: xF64.advanced(by: ch * n), inc: 1, length: n) }
					}
					for ch in 0..<yc {
						let kp = kBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(kp), inc: 1, y: kF64.advanced(by: ch * n), inc: 1, length: n) }
					}
					var4(xF64, n, xF64, n, kF64, n, kF64.advanced(by: 16 * stg * n), n, state.start.assumingMemoryBound(to: SIMD4<Float64>.self), stg, n)
					for ch in 0..<4 {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(xF64.advanced(by: ch * n)), inc: 1, y: p, inc: 1, length: n) }
					}
				}
			default:
				let state = Autorelease.Memory(repeating: Float64.zero, count: space)
				return DSP.Kernel(count: xc, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: totalScratch + childWS) { ctx, out in
					guard let ws = ctx.workspace else { return }
					if ctx.flags.contains(.reset) { Darwin.memset(state.start, 0, space * MemoryLayout<Float64>.stride) }
					let n = ctx.frameCount
					let subCtx = ctx.advancingWorkspace(by: totalScratch)
					xk.render(subCtx, out)
					let kBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: yc, frameCount: n, stride: n)
					yk.render(subCtx, kBuf)
					let xF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let kF64 = xF64.advanced(by: xc * n)
					let matWork = kF64.advanced(by: 2 * space * n)
					for ch in 0..<xc {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(p), inc: 1, y: xF64.advanced(by: ch * n), inc: 1, length: n) }
					}
					for ch in 0..<yc {
						let kp = kBuf.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(kp), inc: 1, y: kF64.advanced(by: ch * n), inc: 1, length: n) }
					}
					`var`(xF64, n, xF64, n, kF64, n, kF64.advanced(by: space * n), n, state.start.assumingMemoryBound(to: Float64.self), matWork, xc, stg, n)
					for ch in 0..<xc {
						let p = out.channelPointer(ch)
						if n > 0 { Element.Copy(x: UnsafePointer(xF64.advanced(by: ch * n)), inc: 1, y: p, inc: 1, length: n) }
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(x, into: &anchors)
			_collectStreamAnchors(y, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(
				x: _weakenStreamBackEdges(x, targeting: ids),
				y: _weakenStreamBackEdges(y, targeting: ids)
			)
		}

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
			if _streamContainsDirectClassAnchor(x, targeting: ids)
				|| _streamContainsDirectClassAnchor(y, targeting: ids) {
				return Filter<AnyStream<Element>, AnyStream<Element>>(
					x: _weakenChildErased(x, targeting: ids),
					y: _weakenChildErased(y, targeting: ids)
				)
			}
			return _weakeningBackEdges(targeting: ids)
		}
	}
}

public func residual<S: DSP.Stream, Sig: Signal<Float64>>(target: S, `var` stage: Int, λ: Sig) -> VAR.Residual<S, Sig> {
	VAR.Residual(y: target, λ: λ, stage: stage)
}

public func residual<S: DSP.Stream>(target: S, `var` stage: Int, λ: Float64) -> VAR.Residual<S, JustSignal<Float64>> {
	residual(target: target, var: stage, λ: JustSignal(λ))
}

public func kernel<S: DSP.Stream, Sig: Signal<Float64>>(target: S, `var` stage: Int, λ: Sig) -> VAR.Kernel<S, Sig> {
	VAR.Kernel(y: target, λ: λ, stage: stage)
}

public func kernel<S: DSP.Stream>(target: S, `var` stage: Int, λ: Float64) -> VAR.Kernel<S, JustSignal<Float64>> {
	kernel(target: target, var: stage, λ: JustSignal(λ))
}

public func filter<X: DSP.Stream, Y: DSP.Stream>(_ x: X, `var` y: Y) -> VAR.Filter<X, Y> where X.Element == Y.Element {
	VAR.Filter(x: x, y: y)
}

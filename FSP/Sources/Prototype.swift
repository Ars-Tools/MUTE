//
//  Prototype.swift
//  MUTE.FSP — Krawtchouk / Bilinear Transform (`BLT`) Analog-to-Digital Prototype Engine
//

import Accelerate
import BLAS
import CoreMedia
import DSP
import Signal
import Synchronization
import simd

public enum Prototype {
	public enum TransferFunction: Sendable {
		public struct Rn<Cutoff: Signal>: Sendable where Cutoff.Element: DSP.Frequency {
			public let ω₀: Cutoff
			public let Bₛ: [Float64]
			public let Aₛ: [Float64]

			public init(ω₀: Cutoff, Bₛ: [Float64], Aₛ: [Float64]) {
				self.ω₀ = ω₀
				self.Bₛ = Bₛ
				self.Aₛ = Aₛ
			}
		}

		public struct Ar<Cutoff: DSP.Stream>: DSP.Stream, _GraphRewrite {
			public typealias Element = Cutoff.Element
			public let ω₀: Cutoff
			public let Bₛ: [Float64]
			public let Aₛ: [Float64]

			public init(ω₀: Cutoff, Bₛ: [Float64], Aₛ: [Float64]) {
				self.ω₀ = ω₀
				self.Bₛ = Bₛ
				self.Aₛ = Aₛ
			}

			@inlinable
			public var count: Int { 2 * max(Bₛ.count, Aₛ.count) }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard ω₀.count == 1, !Bₛ.isEmpty, !Aₛ.isEmpty else {
					throw DSPError.invalidChannelCount(ω₀.count)
				}
				let nOrder = max(Bₛ.count, Aₛ.count)
				let bs = Bₛ
				let as_ = Aₛ

				switch nOrder {
				case 1:
					let b0 = Element(bs[0])
					let a0 = Element(as_[0])
					return DSP.Kernel(count: 2, sampleRate: sampleRate, capacity: capacity) { ctx, out in
						let len = ctx.frameCount
						Element.Fill(x: b0, y: out.channelPointer(0), inc: 1, length: len)
						Element.Fill(x: a0, y: out.channelPointer(1), inc: 1, length: len)
					}

				case 2:
					let wk = try ω₀(sampleRate: sampleRate, capacity: capacity)
					let b0 = bs[0]
					let b1 = bs.count > 1 ? bs[1] : 0.0
					let a0 = as_[0]
					let a1 = as_.count > 1 ? as_[1] : 0.0
					let dt = 1.0 / sampleRate
					let elemBytes = align64(capacity * MemoryLayout<Element>.stride)
					let f64Bytes = align64(2 * capacity * MemoryLayout<Float64>.stride)
					let totalScratch = elemBytes + f64Bytes

					return DSP.Kernel(
						count: 4,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: totalScratch + wk.workspaceByteCount
					) { ctx, out in
						guard let ws = ctx.workspace else { return }
						let len = ctx.frameCount
						guard len > 0 else { return }
						let wBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: len, stride: len)
						wk.render(ctx.advancingWorkspace(by: totalScratch), wBuf)
						let wF64 = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
						let outTmp = wF64.advanced(by: len)
						let wSrc = UnsafePointer(wBuf.channelPointer(0))
						Element.Copy(x: wSrc, inc: 1, y: wF64, inc: 1, length: len)
						Float64.Scale(x: UnsafePointer(wF64), inc: 1, y: dt, z: wF64, inc: 1, length: len)
						Float64.tanπ(UnsafePointer(wF64), 1, wF64, 1, len)

						Float64.FMA(x: UnsafePointer(wF64), inc: 1, scalarY: b1, scalarZ: b0, w: outTmp, inc: 1, length: len)
						Element.Copy(x: UnsafePointer(outTmp), inc: 1, y: out.channelPointer(0), inc: 1, length: len)
						Float64.FMA(x: UnsafePointer(wF64), inc: 1, scalarY: b1, scalarZ: -b0, w: outTmp, inc: 1, length: len)
						Element.Copy(x: UnsafePointer(outTmp), inc: 1, y: out.channelPointer(1), inc: 1, length: len)
						Float64.FMA(x: UnsafePointer(wF64), inc: 1, scalarY: a1, scalarZ: a0, w: outTmp, inc: 1, length: len)
						Element.Copy(x: UnsafePointer(outTmp), inc: 1, y: out.channelPointer(2), inc: 1, length: len)
						Float64.FMA(x: UnsafePointer(wF64), inc: 1, scalarY: a1, scalarZ: -a0, w: outTmp, inc: 1, length: len)
						Element.Copy(x: UnsafePointer(outTmp), inc: 1, y: out.channelPointer(3), inc: 1, length: len)
					}

				default:
					let wk = try ω₀(sampleRate: sampleRate, capacity: capacity)
					let m = (nOrder - 1) / 2
					let dt = 1.0 / sampleRate
					let Ks = Prototype.TransferFunction.Krawtchouk(size: nOrder)
					let elemBytes = align64(capacity * MemoryLayout<Element>.stride)
					let f64Bytes = align64((4 * nOrder + 1) * capacity * MemoryLayout<Float64>.stride)
					let totalScratch = elemBytes + f64Bytes

					return DSP.Kernel(
						count: 2 * nOrder,
						sampleRate: sampleRate,
						capacity: capacity,
						workspaceByteCount: totalScratch + wk.workspaceByteCount
					) { ctx, out in
						guard let ws = ctx.workspace else { return }
						let len = ctx.frameCount
						let wBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: len, stride: len)
						wk.render(ctx.advancingWorkspace(by: totalScratch), wBuf)

						let base = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
						let wIn = base // [len]
						let basis = base.advanced(by: len) // [nOrder * len]
						let work = basis.advanced(by: nOrder * len) // [nOrder * len]
						let outF64 = work.advanced(by: nOrder * len) // [2 * nOrder * len]

						let wSrc = wBuf.channelPointer(0)
						if len > 0 { Element.Copy(x: UnsafePointer(wSrc), inc: 1, y: wIn, inc: 1, length: len) }

						let xBuf = UnsafeMutableBufferPointer(start: basis, count: m * len)
						let zBuf = UnsafeMutableBufferPointer(start: basis.advanced(by: m * len), count: len)
						let yBuf = UnsafeMutableBufferPointer(start: basis.advanced(by: (m + 1) * len), count: (nOrder - m - 1) * len)
						let wWork = UnsafeMutableBufferPointer(start: work, count: nOrder * len)
						let fullBasis = UnsafeBufferPointer(start: basis, count: nOrder * len)

						vDSP.multiply(dt, UnsafeBufferPointer(start: wIn, count: len), result: &yBuf[0..<len])
						vDSP.add(multiplication: (yBuf[0..<len], -1), 0.5, result: &xBuf[(m - 1) * len ..< m * len])
						vForce.tanPi(yBuf[0..<len], result: &yBuf[0..<len])
						vForce.tanPi(xBuf[(m - 1) * len ..< m * len], result: &xBuf[(m - 1) * len ..< m * len])
						for k in Swift.stride(from: xBuf.count - len, to: 0, by: -len) {
							vDSP.multiply(xBuf[(xBuf.count - len)..<xBuf.count], xBuf[k..<(k + len)], result: &xBuf[(k - len)..<k])
						}
						for k in Swift.stride(from: len, to: yBuf.count, by: len) {
							vDSP.multiply(yBuf[0..<len], yBuf[(k - len)..<k], result: &yBuf[k..<(k + len)])
						}
						vDSP.fill(&zBuf[0..<len], with: 1.0)

						for (k, b) in bs.enumerated() {
							vDSP.multiply(b, fullBasis[(k * len)..<((k + 1) * len)], result: &wWork[(k * len)..<((k + 1) * len)])
						}
						Ks.withUnsafeBufferPointer { ksPtr in
							gemm(len, nOrder, bs.count, 1.0, wWork.baseAddress!, len, .N, ksPtr.baseAddress!, nOrder, .T, 0.0, outF64, len)
						}
						for (k, a) in as_.enumerated() {
							vDSP.multiply(a, fullBasis[(k * len)..<((k + 1) * len)], result: &wWork[(k * len)..<((k + 1) * len)])
						}
						Ks.withUnsafeBufferPointer { ksPtr in
							gemm(len, nOrder, as_.count, 1.0, wWork.baseAddress!, len, .N, ksPtr.baseAddress!, nOrder, .T, 0.0, outF64.advanced(by: nOrder * len), len)
						}

						for ch in 0..<(2 * nOrder) {
							let s = outF64.advanced(by: ch * len)
							let d = out.channelPointer(ch)
							if len > 0 { Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: len) }
						}
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(ω₀, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(ω₀: _weakenStreamBackEdges(ω₀, targeting: ids), Bₛ: Bₛ, Aₛ: Aₛ)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
				if _streamContainsDirectClassAnchor(ω₀, targeting: ids) {
					return Ar<AnyStream<Element>>(ω₀: _weakenChildErased(ω₀, targeting: ids), Bₛ: Bₛ, Aₛ: Aₛ)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}

	public enum BiquadSeries: Sendable {
		public struct Rn<Cutoff: Signal>: Sendable where Cutoff.Element: DSP.Frequency {
			public let ω₀: Cutoff
			public let H₁: [(bₛ: SIMD2<Float64>, aₛ: SIMD2<Float64>)]
			public let Hₛ: [(bₛ: SIMD3<Float64>, aₛ: SIMD3<Float64>)]

			public init(
				ω₀: Cutoff,
				H₁: [(bₛ: SIMD2<Float64>, aₛ: SIMD2<Float64>)] = [],
				Hₛ: [(bₛ: SIMD3<Float64>, aₛ: SIMD3<Float64>)]
			) {
				self.ω₀ = ω₀
				self.H₁ = H₁
				self.Hₛ = Hₛ
			}
		}

		public struct Ar<Cutoff: DSP.Stream>: DSP.Stream, _GraphRewrite {
			public typealias Element = Cutoff.Element
			public let ω₀: Cutoff
			public let H₁: [(bₛ: SIMD2<Float64>, aₛ: SIMD2<Float64>)]
			public let Hₛ: [(bₛ: SIMD3<Float64>, aₛ: SIMD3<Float64>)]

			public init(
				ω₀: Cutoff,
				H₁: [(bₛ: SIMD2<Float64>, aₛ: SIMD2<Float64>)] = [],
				Hₛ: [(bₛ: SIMD3<Float64>, aₛ: SIMD3<Float64>)]
			) {
				self.ω₀ = ω₀
				self.H₁ = H₁
				self.Hₛ = Hₛ
			}

			@inlinable
			public var count: Int { 6 * (Hₛ.count + H₁.count) }

			public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Element> {
				try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
				guard ω₀.count == 1 else { throw DSPError.invalidChannelCount(ω₀.count) }
				let wk = try ω₀(sampleRate: sampleRate, capacity: capacity)
				let stages2 = Hₛ.count
				let stages1 = H₁.count
				let stages = stages2 + stages1
				guard stages > 0 else { throw DSPError.invalidChannelCount(0) }

				let ldKs = MemoryLayout<SIMD3<Float64>>.stride / MemoryLayout<Float64>.size
				let Ks = withUnsafeBytes(of: Prototype.BiquadSeries.Krawtchouk) {
					$0.withMemoryRebound(to: Float64.self, Array.init)
				}
				let dt = 1.0 / sampleRate
				let sections2 = Hₛ
				let sections1 = H₁

				let elemBytes = align64(capacity * MemoryLayout<Element>.stride)
				let f64Bytes = align64((6 + 6 * stages) * capacity * MemoryLayout<Float64>.stride)
				let totalScratch = elemBytes + f64Bytes

				return DSP.Kernel(
					count: 6 * stages,
					sampleRate: sampleRate,
					capacity: capacity,
					workspaceByteCount: totalScratch + wk.workspaceByteCount
				) { ctx, out in
					guard let ws = ctx.workspace else { return }
					let len = ctx.frameCount
					guard len > 0 else { return }
					let wBuf = PlanarMutableBuffer<Element>.fromWorkspace(ws, byteOffset: 0, channelCount: 1, frameCount: len, stride: len)
					wk.render(ctx.advancingWorkspace(by: totalScratch), wBuf)

					let f64Base = ws.advanced(by: elemBytes).assumingMemoryBound(to: Float64.self)
					let wIn = f64Base
					let work = UnsafeMutableBufferPointer(start: f64Base.advanced(by: len), count: 5 * len)
					let outF64 = f64Base.advanced(by: 6 * len)

					let wSrc = wBuf.channelPointer(0)
					Element.Copy(x: UnsafePointer(wSrc), inc: 1, y: wIn, inc: 1, length: len)

					vDSP.multiply(dt, UnsafeBufferPointer(start: wIn, count: len), result: &work[4 * len ..< 5 * len])
					vDSP.add(multiplication: (work[4 * len ..< 5 * len], -1), 0.5, result: &work[3 * len ..< 4 * len])
					vForce.tanPi(work[3 * len ..< 5 * len], result: &work[3 * len ..< 5 * len])

					Ks.withUnsafeBufferPointer { ksPtr in
						for (k, sec) in sections2.enumerated() {
							vDSP.multiply(sec.bₛ.x, work[3 * len ..< 4 * len], result: &work[0 * len ..< 1 * len])
							vDSP.fill(&work[1 * len ..< 2 * len], with: sec.bₛ.y)
							vDSP.multiply(sec.bₛ.z, work[4 * len ..< 5 * len], result: &work[2 * len ..< 3 * len])
							gemm(len, 3, 3, 1.0, work.baseAddress!, len, .N, ksPtr.baseAddress!, ldKs, .T, 0.0, outF64.advanced(by: (6 * k + 0) * len), len)

							vDSP.multiply(sec.aₛ.x, work[3 * len ..< 4 * len], result: &work[0 * len ..< 1 * len])
							vDSP.fill(&work[1 * len ..< 2 * len], with: sec.aₛ.y)
							vDSP.multiply(sec.aₛ.z, work[4 * len ..< 5 * len], result: &work[2 * len ..< 3 * len])
							gemm(len, 3, 3, 1.0, work.baseAddress!, len, .N, ksPtr.baseAddress!, ldKs, .T, 0.0, outF64.advanced(by: (6 * k + 3) * len), len)
						}
					}

					// 1st-order sections via exact 2x2 BLT1 (`tan(pi * dt * f)` in `work[4*len..<5*len]`):
					// b0 = b_x + b_y * k, b1 = -b_x + b_y * k, b2 = 0
					// a0 = a_x + a_y * k, a1 = -a_x + a_y * k, a2 = 0 (unused pole safely at z = 0)
					let kTan = UnsafePointer(work.baseAddress!.advanced(by: 4 * len))
					for (j, sec1) in sections1.enumerated() {
						let idx = stages2 + j
						let dstSec = outF64.advanced(by: 6 * idx * len)
						Float64.FMA(x: kTan, inc: 1, scalarY: sec1.bₛ.y, scalarZ: sec1.bₛ.x, w: dstSec.advanced(by: 0 * len), inc: 1, length: len)
						Float64.FMA(x: kTan, inc: 1, scalarY: sec1.bₛ.y, scalarZ: -sec1.bₛ.x, w: dstSec.advanced(by: 1 * len), inc: 1, length: len)
						Float64.Zero(x: dstSec.advanced(by: 2 * len), inc: 1, length: len)
						Float64.FMA(x: kTan, inc: 1, scalarY: sec1.aₛ.y, scalarZ: sec1.aₛ.x, w: dstSec.advanced(by: 3 * len), inc: 1, length: len)
						Float64.FMA(x: kTan, inc: 1, scalarY: sec1.aₛ.y, scalarZ: -sec1.aₛ.x, w: dstSec.advanced(by: 4 * len), inc: 1, length: len)
						Float64.Zero(x: dstSec.advanced(by: 5 * len), inc: 1, length: len)
					}

					for ch in 0..<(6 * stages) {
						let s = outF64.advanced(by: ch * len)
						let d = out.channelPointer(ch)
						Element.Copy(x: UnsafePointer(s), inc: 1, y: d, inc: 1, length: len)
					}
				}
			}

			public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
				_collectStreamAnchors(ω₀, into: &anchors)
			}

			public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
				Self(ω₀: _weakenStreamBackEdges(ω₀, targeting: ids), H₁: H₁, Hₛ: Hₛ)
			}

			public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any DSP.Stream {
				if _streamContainsDirectClassAnchor(ω₀, targeting: ids) {
					return Ar<AnyStream<Element>>(ω₀: _weakenChildErased(ω₀, targeting: ids), H₁: H₁, Hₛ: Hₛ)
				}
				return _weakeningBackEdges(targeting: ids)
			}
		}
	}
}

// MARK: - Krawtchouk & BLT Matrices

extension Prototype.TransferFunction {
	@inlinable
	public static func Krawtchouk(size n: Int, target: UnsafeMutableBufferPointer<Float64>) {
		precondition(n > 0)
		let (count, overflow) = n.multipliedReportingOverflow(by: n)
		precondition(!overflow && count <= target.count)
		target[0] = 1
		for r in 1..<n {
			target[r] = -target[r - 1] * Float64(n - r) / Float64(r)
		}
		for offset in Swift.stride(from: n, to: count, by: n) {
			target[offset] = 1
			target[offset + 1] = target[offset + 1 - n] + 2
			vDSP.twoPoleTwoZeroFilter(
				target[offset - n ..< offset],
				coefficients: (1, 1, 0, -1, 0),
				result: &target[offset ..< offset + n]
			)
		}
	}

	@inlinable
	public static func Krawtchouk(size n: Int) -> [Float64] {
		Array(unsafeUninitializedCapacity: n * n) { buf, initCount in
			initCount = buf.count
			Krawtchouk(size: n, target: buf)
		}
	}

	@inlinable
	public static func BLT(prewarping ω: Float64, size n: Int, target: UnsafeMutableBufferPointer<Float64>) {
		let (n2, overflow) = n.multipliedReportingOverflow(by: n)
		precondition(!overflow)
		Krawtchouk(size: n, target: target)
		let θ = ω.remainder(dividingBy: 1)
		let γ = θ.magnitude
		switch γ {
		case 0:
			vDSP.clear(&target[n..<n2])
		case 0.5:
			vDSP.clear(&target[0..<(n2 - n)])
		case 0.25...:
			let k = __tanpi(copysign(0.5 - γ, θ))
			for (c, s) in zip(Swift.stride(from: n2 - n, to: 0, by: -n), sequence(first: k) { $0 * k }) {
				vDSP.multiply(s, target[(c - n)..<c], result: &target[(c - n)..<c])
			}
		default:
			let k = __tanpi(θ)
			for (c, s) in zip(Swift.stride(from: n, to: n2, by: n), sequence(first: k) { $0 * k }) {
				vDSP.multiply(s, target[c..<(c + n)], result: &target[c..<(c + n)])
			}
		}
	}

	@inlinable
	public static func BLT(prewarping ω: Float64, size n: Int) -> [Float64] {
		let (cap, overflow) = n.multipliedReportingOverflow(by: n)
		precondition(!overflow)
		return Array(unsafeUninitializedCapacity: cap) { buf, initCount in
			initCount = buf.count
			BLT(prewarping: ω, size: n, target: buf)
		}
	}
}

extension Prototype.TransferFunction.Rn: DSP.Filter.TransferFunction {
	public typealias Scalar = Float64
	public typealias B = [Float64]
	public typealias A = [Float64]

	@inlinable
	public var counts: SIMD2<Int> {
		SIMD2<Int>(repeating: max(Bₛ.count, Aₛ.count))
	}

	@inlinable
	public func coefficients(for Tₛ: CMTime) -> MapSignal<Cutoff, (b: [Float64], a: [Float64])> {
		let n = max(Bₛ.count, Aₛ.count)
		let (cap, overflow) = n.multipliedReportingOverflow(by: n)
		precondition(!overflow)
		let bs = Bₛ
		let as_ = Aₛ
		return ω₀.map { ω in
			withUnsafeTemporaryAllocation(of: Float64.self, capacity: cap) { m in
				Prototype.TransferFunction.BLT(prewarping: ω.increment(for: Tₛ), size: n, target: m)
				let bOut = Array<Float64>(unsafeUninitializedCapacity: n) { buf, cnt in
					cnt = n
					bs.withUnsafeBufferPointer { bPtr in
						gemv(n, bs.count, 1.0, m.baseAddress!, n, .N, bPtr.baseAddress!, 1, 0.0, buf.baseAddress!, 1)
					}
				}
				let aOut = Array<Float64>(unsafeUninitializedCapacity: n) { buf, cnt in
					cnt = n
					as_.withUnsafeBufferPointer { aPtr in
						gemv(n, as_.count, 1.0, m.baseAddress!, n, .N, aPtr.baseAddress!, 1, 0.0, buf.baseAddress!, 1)
					}
				}
				return (b: bOut, a: aOut)
			}
		}
	}
}

extension Prototype.TransferFunction.Rn: DSP.Stream {
	public typealias Element = Float64

	@inlinable
	public var count: Int { counts.wrappedSum() }

	public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Float64> {
		try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
		let len = max(Bₛ.count, Aₛ.count)
		guard len > 0 else { throw DSPError.invalidChannelCount(0) }
		let interval = CMTime(value: 1, timescale: CMTimeScale(clamping: Int(sampleRate.rounded())))

		let mailbox = TripleBufferMailbox<Float64>(count: 2 * len, repeating: 0.0)
		mailbox.writeBatch { buf in
			buf[0] = 1.0
			buf[len] = 1.0
		}
		let bag = SubscriptionBag()
		bag.insert(coefficients(for: interval).subscribe { [mailbox] ba in
			mailbox.writeBatch { buf in
				for i in 0..<len {
					buf[i] = i < ba.b.count ? ba.b[i] : 0.0
					buf[len + i] = i < ba.a.count ? ba.a[i] : 0.0
				}
			}
		})

		return DSP.Kernel(count: 2 * len, sampleRate: sampleRate, capacity: capacity) { ctx, out in
			let n = ctx.frameCount
			let ptr = withExtendedLifetime(bag) { mailbox.readPointer() }
			for ch in 0..<(2 * len) {
				Float64.Fill(x: ptr[ch], y: out.channelPointer(ch), inc: 1, length: n)
			}
		}
	}
}

extension Prototype.BiquadSeries {
	@usableFromInline
	static let Krawtchouk = matrix_double3x3(columns: (
		SIMD3<Float64>(1, -2, 1),
		SIMD3<Float64>(1, 0, -1),
		SIMD3<Float64>(1, 2, 1)
	))

	@inlinable
	static func BLT(prewarping ω: Float64) -> matrix_double3x3 {
		let θ = ω.remainder(dividingBy: 1)
		let γ = θ.magnitude
		switch γ {
		case 0:
			return matrix_double3x3(columns: (Krawtchouk.columns.0, .zero, .zero))
		case 0.5:
			return matrix_double3x3(columns: (.zero, .zero, Krawtchouk.columns.2))
		case 0.25...:
			let k = __tanpi(copysign(0.5 - γ, θ))
			return matrix_double3x3(columns: (
				Krawtchouk.columns.0 * (k * k),
				Krawtchouk.columns.1 * k,
				Krawtchouk.columns.2
			))
		default:
			let k = __tanpi(θ)
			return matrix_double3x3(columns: (
				Krawtchouk.columns.0,
				Krawtchouk.columns.1 * k,
				Krawtchouk.columns.2 * (k * k)
			))
		}
	}
	@usableFromInline
	static let Krawtchouk1 = matrix_double2x3(columns: (
		SIMD3<Float64>(1, -1, 0),
		SIMD3<Float64>(1, 1, 0)
	))

	@inlinable
	static func BLT1(prewarping ω: Float64) -> matrix_double2x3 {
		let θ = ω.remainder(dividingBy: 1)
		let γ = θ.magnitude
		switch γ {
		case 0:
			return matrix_double2x3(columns: (Krawtchouk1.columns.0, .zero))
		case 0.5:
			return matrix_double2x3(columns: (.zero, Krawtchouk1.columns.1))
		case 0.25...:
			let k = __tanpi(copysign(0.5 - γ, θ))
			return matrix_double2x3(columns: (
				Krawtchouk1.columns.0 * k,
				Krawtchouk1.columns.1
			))
		default:
			let k = __tanpi(θ)
			return matrix_double2x3(columns: (
				Krawtchouk1.columns.0,
				Krawtchouk1.columns.1 * k
			))
		}
	}
}

extension Prototype.BiquadSeries.Rn: DSP.Filter.BiquadSeries {
	public typealias BiquadSeriesCollection = [(b: SIMD3<Float64>, a: SIMD3<Float64>)]
	public typealias BiquadSeriesCoefficients = MapSignal<Cutoff, (Range<Int>, BiquadSeriesCollection)>
	public typealias Scalar = Float64
	public typealias A = [Float64]
	public typealias B = [Float64]

	@inlinable
	public var count: Int { Hₛ.count + H₁.count }

	@inlinable
	public func coefficients(for Tₛ: CMTime) -> BiquadSeriesCoefficients {
		let H2 = Hₛ.map { simd_double2x3(columns: ($0.bₛ, $0.aₛ)) }
		let H1 = H₁.map { simd_double2x2(columns: ($0.bₛ, $0.aₛ)) }
		let total = H2.count + H1.count
		return ω₀.map { freq in
			let inc = freq.increment(for: Tₛ)
			let Ms2 = Prototype.BiquadSeries.BLT(prewarping: inc)
			let Ms1 = Prototype.BiquadSeries.BLT1(prewarping: inc)
			var out: BiquadSeriesCollection = []
			out.reserveCapacity(total)
			for h2 in H2 {
				out.append((Ms2 * h2).columns)
			}
			for h1 in H1 {
				out.append((Ms1 * h1).columns)
			}
			return (0..<total, out)
		}
	}
}

// MARK: - Internal Prototype Filter Builders Used by Butterworth / Bessel / Chebyshev / Cauer / Papoulis

@inlinable
func filter<S: DSP.Stream, Freq: DSP.Frequency, Sig: Signal<(Int, Freq)>>(
	_ source: S,
	ω₀: Sig,
	Bₛ: [Float64],
	Aₛ: [Float64]
) -> some DSP.Stream<S.Element> {
	let n = max(Bₛ.count, Aₛ.count)
	let chDesign = ω₀.map { (idx, f) in
		(idx, Prototype.TransferFunction.Rn(ω₀: JustSignal(f), Bₛ: Bₛ, Aₛ: Aₛ))
	}
	return DSP.filter(source, iir: chDesign, counts: SIMD2<Int>(n, n))
}

@inlinable
func filter<S: DSP.Stream, Freq: DSP.Frequency, Sig: Signal<Freq>>(
	_ source: S,
	ω₀: Sig,
	Bₛ: [Float64],
	Aₛ: [Float64]
) -> some DSP.Stream<S.Element> {
	DSP.filter(source, iir: Prototype.TransferFunction.Rn(ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ))
}

@inlinable
func filter<S: DSP.Stream, Seq: Sequence>(
	_ source: S,
	ω₀: Seq,
	Bₛ: [Float64],
	Aₛ: [Float64]
) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let models = Array(ω₀).map { Prototype.TransferFunction.Rn(ω₀: JustSignal($0), Bₛ: Bₛ, Aₛ: Aₛ) }
	return DSP.filter(source, iir: models)
}

@inlinable
func filter<S: DSP.Stream, Freq: DSP.Frequency>(
	_ source: S,
	ω₀: Freq,
	Bₛ: [Float64],
	Aₛ: [Float64]
) -> some DSP.Stream<S.Element> {
	DSP.filter(source, iir: Prototype.TransferFunction.Rn(ω₀: JustSignal(ω₀), Bₛ: Bₛ, Aₛ: Aₛ))
}

@inlinable
@_disfavoredOverload
func filter<S: DSP.Stream, Freq: DSP.Frequency>(
	_ source: S,
	ω₀: Freq...,
	Bₛ: [Float64],
	Aₛ: [Float64]
) -> some DSP.Stream<S.Element> {
	filter(source, ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ)
}

@inlinable
func filter<S: DSP.Stream, Cutoff: DSP.Stream>(
	_ source: S,
	ω₀: Cutoff,
	Bₛ: [Float64],
	Aₛ: [Float64]
) -> some DSP.Stream<S.Element> where S.Element == Cutoff.Element {
	let n = max(Bₛ.count, Aₛ.count)
	return DSP.filter(source, iir: Prototype.TransferFunction.Ar(ω₀: ω₀, Bₛ: Bₛ, Aₛ: Aₛ), counts: SIMD2<Int>(n, n))
}

@inlinable
func filter<S: DSP.Stream, Freq: DSP.Frequency, Sig: Signal<(Int, Freq)>>(
	_ source: S,
	ω₀: Sig,
	H₁: [(SIMD2<Float64>, SIMD2<Float64>)],
	H₂: [(SIMD3<Float64>, SIMD3<Float64>)]
) -> some DSP.Stream<S.Element> {
	let h1 = H₁.map { (bₛ: $0.0, aₛ: $0.1) }
	let h2 = H₂.map { (bₛ: $0.0, aₛ: $0.1) }
	let stageCount = max(1, h1.count + h2.count)
	let chDesign = ω₀.map { (idx, f) in
		(idx, Prototype.BiquadSeries.Rn(ω₀: JustSignal(f), H₁: h1, Hₛ: h2))
	}
	return DSP.filter(source, sos: chDesign, count: stageCount)
}

@inlinable
func filter<S: DSP.Stream, Freq: DSP.Frequency, Sig: Signal<Freq>>(
	_ source: S,
	ω₀: Sig,
	H₁: [(SIMD2<Float64>, SIMD2<Float64>)],
	H₂: [(SIMD3<Float64>, SIMD3<Float64>)]
) -> some DSP.Stream<S.Element> {
	let h1 = H₁.map { (bₛ: $0.0, aₛ: $0.1) }
	let h2 = H₂.map { (bₛ: $0.0, aₛ: $0.1) }
	return DSP.filter(source, sos: Prototype.BiquadSeries.Rn(ω₀: ω₀, H₁: h1, Hₛ: h2))
}

@inlinable
func filter<S: DSP.Stream, Seq: Sequence>(
	_ source: S,
	ω₀: Seq,
	H₁: [(SIMD2<Float64>, SIMD2<Float64>)],
	H₂: [(SIMD3<Float64>, SIMD3<Float64>)]
) -> some DSP.Stream<S.Element> where Seq.Element: DSP.Frequency {
	let h1 = H₁.map { (bₛ: $0.0, aₛ: $0.1) }
	let h2 = H₂.map { (bₛ: $0.0, aₛ: $0.1) }
	let stageCount = h1.count + h2.count
	let models = Array(ω₀).map { Prototype.BiquadSeries.Rn(ω₀: JustSignal($0), H₁: h1, Hₛ: h2) }
	return DSP.filter(source, sos: models, count: stageCount)
}

@inlinable
@_disfavoredOverload
func filter<S: DSP.Stream, Freq: DSP.Frequency>(
	_ source: S,
	ω₀: Freq,
	H₁: [(SIMD2<Float64>, SIMD2<Float64>)],
	H₂: [(SIMD3<Float64>, SIMD3<Float64>)]
) -> some DSP.Stream<S.Element> {
	let h1 = H₁.map { (bₛ: $0.0, aₛ: $0.1) }
	let h2 = H₂.map { (bₛ: $0.0, aₛ: $0.1) }
	return DSP.filter(source, sos: Prototype.BiquadSeries.Rn(ω₀: JustSignal(ω₀), H₁: h1, Hₛ: h2))
}

@inlinable
@_disfavoredOverload
func filter<S: DSP.Stream, Freq: DSP.Frequency>(
	_ source: S,
	ω₀: Freq...,
	H₁: [(SIMD2<Float64>, SIMD2<Float64>)],
	H₂: [(SIMD3<Float64>, SIMD3<Float64>)]
) -> some DSP.Stream<S.Element> {
	filter(source, ω₀: ω₀, H₁: H₁, H₂: H₂)
}

@inlinable
func filter<S: DSP.Stream, Cutoff: DSP.Stream>(
	_ source: S,
	ω₀: Cutoff,
	H₁: [(SIMD2<Float64>, SIMD2<Float64>)],
	H₂: [(SIMD3<Float64>, SIMD3<Float64>)]
) -> some DSP.Stream<S.Element> where S.Element == Cutoff.Element {
	let h1 = H₁.map { (bₛ: $0.0, aₛ: $0.1) }
	let h2 = H₂.map { (bₛ: $0.0, aₛ: $0.1) }
	return DSP.filter(source, sos: Prototype.BiquadSeries.Ar(ω₀: ω₀, H₁: h1, Hₛ: h2))
}

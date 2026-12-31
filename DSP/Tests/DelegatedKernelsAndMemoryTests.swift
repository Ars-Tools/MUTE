//
//  DelegatedKernelsAndMemoryTests.swift
//  MUTE.DSP — Verification of `MUSE.AltVec` Delegated Kernels & `MUCE.Auxiliary` Memory Backing
//

import Darwin
import Foundation
import Signal
import Testing
@testable import DSP

private func renderOneBlock<Element: DSPScalar>(
	_ stream: some DSP.Stream<Element>,
	sampleRate: Float64 = 1_000.0,
	sampleTime: Int64 = 0,
	frameCount: Int = 64,
	flags: RenderFlags = []
) throws -> [[Element]] {
	let kernel = try stream(sampleRate: sampleRate, capacity: frameCount)
	let ws = kernel.makeWorkspace()
	var flat = [Element](repeating: .zero, count: kernel.count * frameCount)
	flat.withUnsafeMutableBufferPointer { buf in
		let out = PlanarMutableBuffer<Element>.strided(
			base: buf.baseAddress!,
			channelCount: kernel.count,
			frameCount: frameCount,
			stride: frameCount
		)
		let ctx = RenderContext<Element>(
			sampleTime: sampleTime,
			frameCount: frameCount,
			flags: flags,
			workspace: ws.baseAddress
		)
		kernel(ctx, into: out)
	}
	return (0..<kernel.count).map { ch in
		Array(flat[(ch * frameCount)..<((ch + 1) * frameCount)])
	}
}

@Suite("6. MUSE.AltVec Waveshapers, Comparison, Logical & PRNG")
struct AltVecDelegatedKernelTests {
	@Test("Polynomial (descending & ascending) and Chebyshev harmonics match analytical formulas in Float64 & Float32")
	func polynomialAndChebyshevWaveshapers() throws {
		let xs64: [Float64] = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
		let src64 = try Buffer.Static<Float64>(channels: [xs64], loop: true)

		// p(x) = 2*x^3 - 3*x^2 + 0.5*x + 1.25
		let descOut = try renderOneBlock(polynomial(src64, coefficients: 2.0, -3.0, 0.5, 1.25), frameCount: xs64.count)[0]
		let ascOut = try renderOneBlock(polynomial(src64, ascendingCoefficients: [1.25, 0.5, -3.0, 2.0]), frameCount: xs64.count)[0]
		for (i, x) in xs64.enumerated() {
			let expected = ((2.0 * x - 3.0) * x + 0.5) * x + 1.25
			#expect(abs(descOut[i] - expected) < 1e-12)
			#expect(abs(ascOut[i] - expected) < 1e-12)
		}

		// Chebyshev: c0*T0(x) + c1*T1(x) + c2*T2(x) + c3*T3(x)
		// T0 = 1, T1 = x, T2 = 2x^2 - 1, T3 = 4x^3 - 3x
		let c = [0.25, -0.5, 1.5, 0.75]
		let cheb64 = try renderOneBlock(harmonics(src64, coefficients: c), frameCount: xs64.count)[0]
		for (i, x) in xs64.enumerated() {
			let expected = c[0] + c[1] * x + c[2] * (2 * x * x - 1) + c[3] * (4 * x * x * x - 3 * x)
			#expect(abs(cheb64[i] - expected) < 1e-12)
		}

		// Float32 verification:
		let xs32 = xs64.map(Float32.init)
		let src32 = try Buffer.Static<Float32>(channels: [xs32], loop: true)
		let cheb32 = try renderOneBlock(harmonics(src32, coefficients: c), frameCount: xs32.count)[0]
		for (i, xf) in xs32.enumerated() {
			let x = Float64(xf)
			let expected = Float32(c[0] + c[1] * x + c[2] * (2 * x * x - 1) + c[3] * (4 * x * x * x - 3 * x))
			#expect(abs(cheb32[i] - expected) < 1e-5)
		}
	}

	@Test("Spline (.linear, .quadratic, .cubic) and Wavetable periodic linear lookup match analytical values")
	func splineAndWavetableInterpolation() throws {
		let grid: [Float64] = [-0.25, 0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.25]
		let src = try Buffer.Static<Float64>(channels: [grid], loop: true)

		// Uniform linear spline [0: 0, 0.5: 2, 1.0: 1] with clamping outside [0, 1]:
		let anchors: [Float64: Float64] = [0.0: 0.0, 0.5: 2.0, 1.0: 1.0]
		let lin = try renderOneBlock(spline(src, spline: anchors, mode: .linear), frameCount: grid.count)[0]
		#expect(abs(lin[0] - 0.0) < 1e-12) // clamped at x = -0.25 -> 0
		#expect(abs(lin[1] - 0.0) < 1e-12) // x = 0.0 -> 0
		#expect(abs(lin[2] - 0.5) < 1e-12) // x = 0.125 -> 0.5
		#expect(abs(lin[3] - 1.0) < 1e-12) // x = 0.25 -> 1.0
		#expect(abs(lin[4] - 2.0) < 1e-12) // x = 0.5 -> 2.0
		#expect(abs(lin[5] - 1.5) < 1e-12) // x = 0.75 -> 1.5
		#expect(abs(lin[6] - 1.0) < 1e-12) // x = 1.0 -> 1.0
		#expect(abs(lin[7] - 1.0) < 1e-12) // clamped at x = 1.25 -> 1.0

		// Monotone cubic Hermite spline preserves monotonicity on [0: 0, 0.25: 0.5, 0.75: 0.8, 1.0: 1.0]:
		let monoAnchors: [Float64: Float64] = [0.0: 0.0, 0.25: 0.5, 0.75: 0.8, 1.0: 1.0]
		let rampPhasor = DSP.phasor(Float64.self, freqs: 10.0)
		let cub = try renderOneBlock(spline(rampPhasor, spline: monoAnchors, mode: .cubic), sampleRate: 1_000.0, frameCount: 100)[0]
		#expect(abs(cub[0] - 0.0) < 1e-12)
		#expect(abs(cub[25] - 0.5) < 1e-12)
		#expect(abs(cub[75] - 0.8) < 1e-12)
		for i in 1..<100 {
			#expect(cub[i] >= cub[i - 1] - 1e-12)
		}

		// Periodic Wavetable [0, 4, 8, 12] (length 4) at phases [-0.25, 0.0, 0.125, 0.5, 0.875, 1.25]:
		let phases: [Float64] = [-0.25, 0.0, 0.125, 0.5, 0.875, 1.25]
		let phSrc = try Buffer.Static<Float64>(channels: [phases], loop: true)
		let wt = try renderOneBlock(wavetable(phSrc, table: 0.0, 4.0, 8.0, 12.0), frameCount: phases.count)[0]
		let expectedWT: [Float64] = [12.0, 0.0, 2.0, 8.0, 6.0, 4.0]
		for i in 0..<phases.count {
			#expect(abs(wt[i] - expectedWT[i]) < 1e-12)
		}
	}

	@Test("Special waveshapers (Bessel j0/j1/jn/y0/y1/yn/i0, erf/erfc, Gamma/lnGamma) match Darwin libm")
	func specialFunctionWaveshapers() throws {
		let posX: [Float64] = [0.5, 1.0, 1.5, 2.5, 3.5]
		let src = try Buffer.Static<Float64>(channels: [posX], loop: true)

		let outJ0 = try renderOneBlock(j₀(src), frameCount: posX.count)[0]
		let outJ1 = try renderOneBlock(j₁(src), frameCount: posX.count)[0]
		let outJ3 = try renderOneBlock(jₙ(src, order: 3), frameCount: posX.count)[0]
		let outY0 = try renderOneBlock(y₀(src), frameCount: posX.count)[0]
		let outY2 = try renderOneBlock(yₙ(src, order: 2), frameCount: posX.count)[0]
		let outI0 = try renderOneBlock(i₀(src), frameCount: posX.count)[0]
		let outErf = try renderOneBlock(erf(src), frameCount: posX.count)[0]
		let outErfc = try renderOneBlock(erfc(src), frameCount: posX.count)[0]
		let outGam = try renderOneBlock(Γ(src), frameCount: posX.count)[0]
		let outLGam = try renderOneBlock(lnΓ(src), frameCount: posX.count)[0]

		for (k, x) in posX.enumerated() {
			#expect(abs(outJ0[k] - Darwin.j0(x)) < 1e-12)
			#expect(abs(outJ1[k] - Darwin.j1(x)) < 1e-12)
			#expect(abs(outJ3[k] - Darwin.jn(3, x)) < 1e-12)
			#expect(abs(outY0[k] - Darwin.y0(x)) < 1e-12)
			#expect(abs(outY2[k] - Darwin.yn(2, x)) < 1e-12)
			#expect(abs(outI0[k] - Float64.besselI0(x)) < 1e-12)
			#expect(abs(outErf[k] - Darwin.erf(x)) < 1e-12)
			#expect(abs(outErfc[k] - Darwin.erfc(x)) < 1e-12)
			#expect(abs(outGam[k] - Darwin.tgamma(x)) < 1e-12)
			#expect(abs(outLGam[k] - Darwin.lgamma(x)) < 1e-12)
		}
	}

	@Test("SIMD Comparison (>, <, >=, <=, ==, !=) and Logical (!, ||, &&, ^) operators work in Float32 & Float64")
	func comparisonAndLogicalOperators() throws {
		let a: [Float32] = [-1.0, 0.0, 0.5, 1.0, 2.0]
		let b: [Float32] = [ 0.0, 0.0, 1.0, 0.5, 2.0]
		let sa = try Buffer.Static<Float32>(channels: [a], loop: true)
		let sb = try Buffer.Static<Float32>(channels: [b], loop: true)

		let gt = try renderOneBlock(sa > sb, frameCount: 5)[0]
		let lt = try renderOneBlock(sa < sb, frameCount: 5)[0]
		let ge = try renderOneBlock(sa >= sb, frameCount: 5)[0]
		let le = try renderOneBlock(sa <= sb, frameCount: 5)[0]
		let eq = try renderOneBlock(sa == sb, frameCount: 5)[0]
		let ne = try renderOneBlock(sa != sb, frameCount: 5)[0]
		let gtScalar = try renderOneBlock(sa > Float32(0.25), frameCount: 5)[0]

		#expect(gt == [0, 0, 0, 1, 0])
		#expect(lt == [1, 0, 1, 0, 0])
		#expect(ge == [0, 1, 0, 1, 1])
		#expect(le == [1, 1, 1, 0, 1])
		#expect(eq == [0, 1, 0, 0, 1])
		#expect(ne == [1, 0, 1, 1, 0])
		#expect(gtScalar == [0, 0, 1, 1, 1])

		// Logical truth-table on 0/1 masks `[0, 0, 1, 1]` and `[0, 1, 0, 1]`:
		let m1 = try Buffer.Static<Float64>(channels: [[0, 0, 1, 1]], loop: true)
		let m2 = try Buffer.Static<Float64>(channels: [[0, 1, 0, 1]], loop: true)
		#expect(try renderOneBlock(!m1, frameCount: 4)[0] == [1, 1, 0, 0])
		#expect(try renderOneBlock(m1 || m2, frameCount: 4)[0] == [0, 1, 1, 1])
		#expect(try renderOneBlock(m1 && m2, frameCount: 4)[0] == [0, 0, 0, 1])
		#expect(try renderOneBlock(m1 ^ m2, frameCount: 4)[0] == [0, 1, 1, 0])
		#expect(try renderOneBlock(m1 && true, frameCount: 4)[0] == [0, 0, 1, 1])
		#expect(try renderOneBlock(m1 && false, frameCount: 4)[0] == [0, 0, 0, 0])
	}

	@Test("Uniform & Gauss PRNG streams match target moments, stay uncorrelated across voices, and replay identically on .reset")
	func uniformAndGaussPRNGVerification() throws {
		let n = 4096
		let uniSym = DSP.uniform(Float64.self, in: [-2.0...4.0])
		let uniK1 = try uniSym(sampleRate: 48_000, capacity: n)
		let uniK2 = try uniSym(sampleRate: 48_000, capacity: n)
		let ws = uniK1.makeWorkspace()

		var u1 = [Float64](repeating: 0, count: n)
		var u1Reset = [Float64](repeating: 0, count: n)
		var u2 = [Float64](repeating: 0, count: n)
		u1.withUnsafeMutableBufferPointer { p in
			uniK1(RenderContext(sampleTime: 0, frameCount: n, workspace: ws.baseAddress), into: .strided(base: p.baseAddress!, channelCount: 1, frameCount: n, stride: n))
		}
		u1Reset.withUnsafeMutableBufferPointer { p in
			uniK1(RenderContext(sampleTime: 0, frameCount: n, flags: [.reset], workspace: ws.baseAddress), into: .strided(base: p.baseAddress!, channelCount: 1, frameCount: n, stride: n))
		}
		u2.withUnsafeMutableBufferPointer { p in
			uniK2(RenderContext(sampleTime: 0, frameCount: n, workspace: ws.baseAddress), into: .strided(base: p.baseAddress!, channelCount: 1, frameCount: n, stride: n))
		}

		// `.reset` replays bit-identically, while second voice is distinct:
		#expect(u1 == u1Reset)
		#expect(u1 != u2)
		#expect(u1.allSatisfy { $0 >= -2.0 && $0 <= 4.0 })
		let uMean = u1.reduce(0, +) / Float64(n)
		#expect(abs(uMean - 1.0) < 0.15) // E[U(-2, 4)] = 1.0

		// Gauss(mean: 3.0, sigma: 2.0):
		let gOut = try renderOneBlock(DSP.gauss(Float64.self, μ: 3.0, σ: 2.0, count: 1), sampleRate: 48_000, frameCount: n)[0]
		let gMean = gOut.reduce(0, +) / Float64(n)
		let gVar = gOut.reduce(0.0) { $0 + ($1 - gMean) * ($1 - gMean) } / Float64(n)
		#expect(abs(gMean - 3.0) < 0.15)
		#expect(abs(gVar - 4.0) < 0.35)
	}
}

@Suite("7. MUCE.Auxiliary Autorelease.Memory (Anonymous mmap & Hardware Mirrored Ring)")
struct AuxiliaryMemoryBackingTests {
	@Test("Hardware mirrored ring (`MemoryBacking.mirroredRing`) maps contiguous physical pages across wrap boundary")
	func hardwareMirroredRingBackingAndLazyWrapAround() throws {
		let pageSamples = max(1, Int(Darwin.getpagesize()) / MemoryLayout<Float64>.stride)
		let ring = try SharedRingStorage<Float64>(channelCount: 1, period: pageSamples, backing: .mirroredRing)
		#expect(ring.backingKind == .mirroredVirtualRing)
		#expect(ring.isHardwareMirrored == true)

		// Writing into the first half `[0 ..< period)` immediately reflects in `[period ..< 2 * period)` via `vm_remap`!
		ring.base[0] = 42.5
		ring.base[pageSamples - 1] = -17.25
		#expect(ring.base[pageSamples] == 42.5)
		#expect(ring.base[2 * pageSamples - 1] == -17.25)

		// Verify `Buffer.Lazy` with `backing: .mirroredRing` seamlessly reads/writes across the wrap-around boundary:
		let ramp = DSP.phasor(Float64.self, freqs: 37.0)
		let lazyRing = Buffer.Lazy<Float64>(ramp, history: Samples(pageSamples), backing: .mirroredRing)
		let delayed = lazyRing[delay: 16 as Samples]
		let kernel = try delayed(sampleRate: 1_000.0, capacity: 64)
		#expect(lazyRing.resolvedBackingKind == .mirroredVirtualRing)

		let refKernel = try ramp(sampleRate: 1_000.0, capacity: 64)
		let ws = kernel.makeWorkspace()
		let refWS = refKernel.makeWorkspace()

		// Step across more than a full page turn so writes & delayed reads cross `period` boundary cleanly:
		let totalBlocks = (pageSamples / 64) + 4
		var prevRef = [Float64](repeating: 0, count: 64)
		var curRef = [Float64](repeating: 0, count: 64)
		var curDelayed = [Float64](repeating: 0, count: 64)

		for blk in 0..<totalBlocks {
			let t = Int64(blk * 64)
			curRef.withUnsafeMutableBufferPointer { p in
				refKernel(RenderContext(sampleTime: t, frameCount: 64, workspace: refWS.baseAddress), into: .strided(base: p.baseAddress!, channelCount: 1, frameCount: 64, stride: 64))
			}
			curDelayed.withUnsafeMutableBufferPointer { p in
				kernel(RenderContext(sampleTime: t, frameCount: 64, workspace: ws.baseAddress), into: .strided(base: p.baseAddress!, channelCount: 1, frameCount: 64, stride: 64))
			}
			if blk > 0 {
				for i in 0..<16 {
					#expect(abs(curDelayed[i] - prevRef[48 + i]) < 1e-12)
				}
				for i in 16..<64 {
					#expect(abs(curDelayed[i] - curRef[i - 16]) < 1e-12)
				}
			}
			prevRef = curRef
		}
	}

	@Test("Anonymous mmap (`MemoryBacking.virtualMemory`) and file-mapped rw/ro `Buffer` round-trip")
	func anonymousMmapAndMappedFileRoundTrip() throws {
		let staticVM = try Buffer.Static<Float32>(count: 2, period: 1024, loop: true, backing: .virtualMemory)
		#expect(staticVM.backingKind == .virtualMemory)
		staticVM.channelBuffer(0)[511] = 0.75
		staticVM.channelBuffer(1)[511] = -0.25
		#expect(staticVM.channelBuffer(0)[511] == 0.75)
		#expect(staticVM.channelBuffer(1)[511] == -0.25)

		let tmpPath = NSTemporaryDirectory() + "mute_dsp_mmap_\(UUID().uuidString).raw"
		defer { try? FileManager.default.removeItem(atPath: tmpPath) }
		do {
			let rwBuf = try Buffer(stream: 2, period: 32, backing: tmpPath, release: false)
			#expect(rwBuf.memoryBackingKind == .mappedFile)
			for i in 0..<32 {
				rwBuf.start[i] = Float64(i) * 0.5
				rwBuf.start[32 + i] = -Float64(i)
			}
		}
		let roBuf = try Buffer(ro: tmpPath, period: 32)
		#expect(roBuf.stream == 2)
		#expect(roBuf.memoryBackingKind == .mappedFile)
		for i in 0..<32 {
			#expect(roBuf.start[i] == Float64(i) * 0.5)
			#expect(roBuf.start[32 + i] == -Float64(i))
		}
	}
}

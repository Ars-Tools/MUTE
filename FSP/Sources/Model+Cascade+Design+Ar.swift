//
//  Model+Cascade+Design+Ar.swift
//  MUTE.FSP — Audio-Rate (`Ar`) Modulated Biquad Cascade Design
//

import Accelerate
import CLK
import DSP
import simd

extension Model.Cascade {
	public struct Ar: DSP.Stream, _GraphRewrite, Sendable {
		public typealias Element = Float64

		@usableFromInline
		let rawValue: [Section]

		public init(rawValue: [Section]) {
			self.rawValue = rawValue
		}

		public struct Section: Sendable {
			@usableFromInline
			struct CompiledSection: Sendable {
				@usableFromInline let childWorkspaceBytes: Int
				@usableFromInline let render: @Sendable (RenderContext<Float64>, UnsafeMutablePointer<Float64>, Int, UnsafeMutableBufferPointer<Float64>) -> Void

				@usableFromInline
				init(
					childWorkspaceBytes: Int,
					render: @escaping @Sendable (RenderContext<Float64>, UnsafeMutablePointer<Float64>, Int, UnsafeMutableBufferPointer<Float64>) -> Void
				) {
					self.childWorkspaceBytes = childWorkspaceBytes
					self.render = render
				}
			}

			@usableFromInline
			let inputs: [AnyStream<Float64>]

			@usableFromInline
			let compileWithKernels: @Sendable ([DSP.Kernel<Float64>], Float64, Int) throws -> CompiledSection

			@usableFromInline
			init(
				inputs: [AnyStream<Float64>],
				compileWithKernels: @escaping @Sendable ([DSP.Kernel<Float64>], Float64, Int) throws -> CompiledSection
			) {
				self.inputs = inputs
				self.compileWithKernels = compileWithKernels
			}

			@usableFromInline
			func compile(_ sampleRate: Float64, _ capacity: Int) throws -> CompiledSection {
				let kernels = try inputs.map { try $0(sampleRate: sampleRate, capacity: capacity) }
				return try compileWithKernels(kernels, sampleRate, capacity)
			}
		}

		@inlinable
		public var count: Int { 6 * rawValue.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> DSP.Kernel<Float64> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			guard !rawValue.isEmpty else { throw DSPError.invalidChannelCount(0) }
			let sections = try rawValue.map { try $0.compile(sampleRate, capacity) }
			let numSections = sections.count
			let outCh = 6 * numSections
			let maxChildWS = sections.map(\.childWorkspaceBytes).max() ?? 0
			// 6 scratch planes + (6 * numSections) contiguous output planes:
			let localScratch = align64((6 + outCh) * capacity * MemoryLayout<Float64>.stride)

			return DSP.Kernel(
				count: outCh,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: localScratch + maxChildWS
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let len = ctx.frameCount
				let subCtx = ctx.advancingWorkspace(by: localScratch)
				let f64Base = ws.assumingMemoryBound(to: Float64.self)
				let workBuf = UnsafeMutableBufferPointer(start: f64Base, count: 6 * len)
				let outBase = f64Base.advanced(by: 6 * len)

				for (idx, sec) in sections.enumerated() {
					sec.render(subCtx, outBase.advanced(by: 6 * idx * len), len, workBuf)
				}
				for ch in 0..<outCh {
					Float64.Copy(x: UnsafePointer(outBase.advanced(by: ch * len)), inc: 1, y: out.channelPointer(ch), inc: 1, length: len)
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			for sec in rawValue {
				for inp in sec.inputs {
					inp._collectAnchors(into: &anchors)
				}
			}
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(rawValue: rawValue.map { sec in
				Section(
					inputs: sec.inputs.map { $0._weakeningBackEdges(targeting: ids) },
					compileWithKernels: sec.compileWithKernels
				)
			})
		}
	}
}

public func filter<S: DSP.Stream, Seq: Sequence<Model.Cascade.Ar.Section>>(
	_ source: S,
	sos series: Seq
) -> DSP.Filter.SOS.Ar<S> where S.Element == Float64 {
	DSP.filter(source, sos: Model.Cascade.Ar(rawValue: Array(series)))
}

@inlinable
@_disfavoredOverload
public func filter<S: DSP.Stream>(
	_ source: S,
	sos series: Model.Cascade.Ar.Section...
) -> DSP.Filter.SOS.Ar<S> where S.Element == Float64 {
	filter(source, sos: series)
}

// MARK: - Vectorized Audio-Rate Biquad Coefficient Kernels

extension Model.Cascade.Ar.Section {
	@usableFromInline static let bandwidth = 0.5 * M_LN2
	@usableFromInline static let gain = 0.025 * M_LN10
	@usableFromInline static let gainln2 = gain / M_LN2

	@usableFromInline
	struct Workspace: ~Copyable {
		@usableFromInline var x0: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var x1: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var x2: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var x3: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var x4: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var x5: UnsafeMutableBufferPointer<Float64>

		@inlinable
		init(_ workspace: UnsafeMutableBufferPointer<Float64>, length: Int) {
			x0 = UnsafeMutableBufferPointer(rebasing: workspace[(0 * length)..<(1 * length)])
			x1 = UnsafeMutableBufferPointer(rebasing: workspace[(1 * length)..<(2 * length)])
			x2 = UnsafeMutableBufferPointer(rebasing: workspace[(2 * length)..<(3 * length)])
			x3 = UnsafeMutableBufferPointer(rebasing: workspace[(3 * length)..<(4 * length)])
			x4 = UnsafeMutableBufferPointer(rebasing: workspace[(4 * length)..<(5 * length)])
			x5 = UnsafeMutableBufferPointer(rebasing: workspace[(5 * length)..<(6 * length)])
		}
	}

	@usableFromInline
	struct Coefficients: ~Copyable {
		@usableFromInline var b0: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var b1: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var b2: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var a0: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var a1: UnsafeMutableBufferPointer<Float64>
		@usableFromInline var a2: UnsafeMutableBufferPointer<Float64>

		@inlinable
		init(_ target: UnsafeMutablePointer<Float64>, stride: Int, length: Int) {
			b0 = UnsafeMutableBufferPointer(start: target.advanced(by: 0 * stride), count: length)
			b1 = UnsafeMutableBufferPointer(start: target.advanced(by: 1 * stride), count: length)
			b2 = UnsafeMutableBufferPointer(start: target.advanced(by: 2 * stride), count: length)
			a0 = UnsafeMutableBufferPointer(start: target.advanced(by: 3 * stride), count: length)
			a1 = UnsafeMutableBufferPointer(start: target.advanced(by: 4 * stride), count: length)
			a2 = UnsafeMutableBufferPointer(start: target.advanced(by: 5 * stride), count: length)
		}
	}

	@usableFromInline
	typealias PassWidthPlan = @Sendable (DSP.Kernel<Float64>, RenderContext<Float64>, Int, inout Workspace) -> Void
	@usableFromInline
	typealias PassPlan = @Sendable (inout Workspace, inout Coefficients) -> Void
	@usableFromInline
	typealias ShelfWidthPlan = @Sendable (DSP.Kernel<Float64>, RenderContext<Float64>, Int, inout Workspace, inout Coefficients) -> Void
	@usableFromInline
	typealias ShelfPlan = @Sendable (inout Workspace, inout Coefficients) -> Void

	@inlinable
	static func renderMono(_ k: DSP.Kernel<Float64>, _ ctx: RenderContext<Float64>, into dst: UnsafeMutableBufferPointer<Float64>) {
		let mb = PlanarMutableBuffer<Float64>.strided(base: dst.baseAddress!, channelCount: 1, frameCount: dst.count, stride: dst.count)
		k.render(ctx, mb)
	}

	@inlinable
	static func copy(_ source: UnsafeMutableBufferPointer<Float64>, _ target: UnsafeMutableBufferPointer<Float64>) {
		Float64.Copy(x: UnsafePointer(source.baseAddress!), inc: 1, y: target.baseAddress!, inc: 1, length: source.count)
	}

	@inlinable
	static func halfAngle(_ kernel: DSP.Kernel<Float64>, ctx: RenderContext<Float64>, length: Int, factor: Float64, workspace: inout Workspace) {
		renderMono(kernel, ctx, into: workspace.x0)
		vDSP.multiply(factor, workspace.x0, result: &workspace.x0)
		vForce.sincos(workspace.x0, sinResult: &workspace.x1, cosResult: &workspace.x2)
	}

	@inlinable
	static func α(BW kernel: DSP.Kernel<Float64>, ctx: RenderContext<Float64>, length: Int, workspace: inout Workspace) {
		vDSP.multiply(workspace.x1, workspace.x2, result: &workspace.x3)
		renderMono(kernel, ctx, into: workspace.x4)
		vDSP.multiply(bandwidth, workspace.x4, result: &workspace.x4)
		vDSP.multiply(workspace.x0, workspace.x4, result: &workspace.x4)
		vDSP.divide(workspace.x4, workspace.x3, result: &workspace.x4)
		vForce.sinh(workspace.x4, result: &workspace.x4)
		vDSP.multiply(workspace.x3, workspace.x4, result: &workspace.x3)
		vDSP.multiply(2, workspace.x3, result: &workspace.x3)
	}

	@inlinable
	static func α(Q kernel: DSP.Kernel<Float64>, ctx: RenderContext<Float64>, length: Int, workspace: inout Workspace) {
		renderMono(kernel, ctx, into: workspace.x0)
		vDSP.divide(workspace.x2, workspace.x0, result: &workspace.x0)
		vDSP.multiply(workspace.x1, workspace.x0, result: &workspace.x3)
	}

	@inlinable
	static func α(S kernel: DSP.Kernel<Float64>, ctx: RenderContext<Float64>, length: Int, workspace w: inout Workspace) {
		renderMono(kernel, ctx, into: w.x4)
		vDSP.divide(1, w.x4, result: &w.x4)
		vDSP.add(-1, w.x4, result: &w.x4)
		vDSP.divide(1, w.x5, result: &w.x0)
		vDSP.add(w.x5, w.x0, result: &w.x0)
		vDSP.multiply(w.x0, w.x4, result: &w.x0)
		vDSP.add(2, w.x0, result: &w.x0)
		vForce.sqrt(w.x0, result: &w.x0)
		vDSP.multiply(w.x1, w.x2, result: &w.x3)
		vDSP.multiply(w.x3, w.x0, result: &w.x3)
	}

	@inlinable
	static func lowPassNumerator(workspace w: inout Workspace, coefficients z: inout Coefficients) {
		vDSP.multiply(w.x1, w.x1, result: &z.b0)
		vDSP.multiply(2, z.b0, result: &z.b1)
		copy(z.b0, z.b2)
		vDSP.add(multiplication: (z.b0, 4), -2, result: &z.a1)
	}

	@inlinable
	static func highPassNumerator(workspace w: inout Workspace, coefficients z: inout Coefficients) {
		vDSP.multiply(w.x2, w.x2, result: &z.b0)
		vDSP.multiply(-2, z.b0, result: &z.b1)
		copy(z.b0, z.b2)
		vDSP.multiply(w.x1, w.x1, result: &w.x4)
		vDSP.add(multiplication: (w.x4, 4), -2, result: &z.a1)
	}

	@inlinable
	static func bandPassNumerator(workspace w: inout Workspace, coefficients z: inout Coefficients) {
		copy(w.x3, z.b0)
		vDSP.clear(&z.b1)
		vDSP.negative(w.x3, result: &z.b2)
		vDSP.multiply(w.x1, w.x1, result: &w.x4)
		vDSP.add(multiplication: (w.x4, 4), -2, result: &z.a1)
	}

	@inlinable
	static func bandStopNumerator(workspace w: inout Workspace, coefficients z: inout Coefficients) {
		vDSP.fill(&z.b0, with: 1)
		vDSP.fill(&z.b2, with: 1)
		vDSP.multiply(w.x1, w.x1, result: &w.x4)
		vDSP.add(multiplication: (w.x4, 4), -2, result: &z.a1)
		copy(z.a1, z.b1)
	}

	@inlinable
	static func allPassNumerator(workspace w: inout Workspace, coefficients z: inout Coefficients) {
		vDSP.multiply(w.x1, w.x1, result: &w.x4)
		vDSP.add(multiplication: (w.x4, 4), -2, result: &z.a1)
		copy(z.a2, z.b0)
		copy(z.a1, z.b1)
		copy(z.a0, z.b2)
	}

	@inlinable
	static func denominator(workspace w: inout Workspace, coefficients z: inout Coefficients) {
		vDSP.fill(&w.x5, with: 1)
		vDSP.addSubtract(w.x5, w.x3, addResult: &z.a0, subtractResult: &z.a2)
	}

	@inlinable
	static func qualityShelfWidth(_ kernel: DSP.Kernel<Float64>, ctx: RenderContext<Float64>, length: Int, workspace w: inout Workspace, coefficients z: inout Coefficients) {
		renderMono(kernel, ctx, into: z.a0)
		vForce.sqrt(w.x5, result: &z.b2)
		vDSP.divide(z.b2, z.a0, result: &z.b2)
		vDSP.multiply(w.x2, z.b2, result: &z.b2)
		vDSP.multiply(w.x1, z.b2, result: &z.a2)
	}

	@inlinable
	static func bandwidthShelfWidth(_ kernel: DSP.Kernel<Float64>, ctx: RenderContext<Float64>, length: Int, workspace w: inout Workspace, coefficients z: inout Coefficients) {
		vDSP.multiply(w.x1, w.x2, result: &z.a2)
		renderMono(kernel, ctx, into: z.a0)
		vDSP.multiply(bandwidth, z.a0, result: &z.a0)
		vDSP.multiply(w.x0, z.a0, result: &z.a0)
		vDSP.divide(z.a0, z.a2, result: &z.a0)
		vForce.sinh(z.a0, result: &z.a0)
		vDSP.multiply(2, z.a0, result: &z.a0)
		vForce.sqrt(w.x5, result: &z.b2)
		vDSP.multiply(z.b2, z.a0, result: &z.a0)
		vDSP.multiply(z.a2, z.a0, result: &z.a2)
	}

	@inlinable
	static func slopeShelfWidth(_ kernel: DSP.Kernel<Float64>, ctx: RenderContext<Float64>, length: Int, workspace w: inout Workspace, coefficients z: inout Coefficients) {
		renderMono(kernel, ctx, into: z.a0)
		vDSP.divide(1, z.a0, result: &z.a0)
		vDSP.add(-1, z.a0, result: &z.a0)
		vDSP.add(multiplication: (w.x5, w.x5), 1, result: &z.b2)
		vDSP.multiply(z.b2, z.a0, result: &z.b2)
		vDSP.add(multiplication: (w.x5, 2), z.b2, result: &z.b2)
		vForce.sqrt(z.b2, result: &z.b2)
		vDSP.multiply(w.x1, w.x2, result: &z.a2)
		vDSP.multiply(z.a2, z.b2, result: &z.a2)
	}

	@inlinable
	static func lowShelfCoefficients(workspace w: inout Workspace, coefficients z: inout Coefficients) {
		copy(z.a2, w.x0)
		vDSP.multiply(w.x4, w.x3, result: &z.b2)
		vDSP.add(1, z.b2, result: &w.x1)
		vDSP.add(multiplication: (z.b2, -1), w.x5, result: &w.x2)
		vDSP.add(1, w.x5, result: &z.b2)
		vDSP.add(multiplication: (z.b2, w.x3), -1, result: &z.b1)
		vDSP.multiply(z.b2, w.x3, result: &z.a1)
		vDSP.add(multiplication: (z.a1, -1), w.x5, result: &z.a1)
		vDSP.multiply(2, z.b1, result: &z.b1)
		vDSP.multiply(-2, z.a1, result: &z.a1)
		vDSP.addSubtract(w.x1, w.x0, addResult: &z.b0, subtractResult: &z.b2)
		vDSP.addSubtract(w.x2, w.x0, addResult: &z.a0, subtractResult: &z.a2)
		vDSP.multiply(w.x5, z.b0, result: &z.b0)
		vDSP.multiply(w.x5, z.b1, result: &z.b1)
		vDSP.multiply(w.x5, z.b2, result: &z.b2)
	}

	@inlinable
	static func highShelfCoefficients(workspace w: inout Workspace, coefficients z: inout Coefficients) {
		copy(z.a2, w.x0)
		vDSP.multiply(w.x4, w.x3, result: &z.b2)
		vDSP.add(multiplication: (z.b2, -1), w.x5, result: &w.x1)
		vDSP.add(1, z.b2, result: &w.x2)
		vDSP.add(1, w.x5, result: &z.b2)
		vDSP.multiply(z.b2, w.x3, result: &z.b1)
		vDSP.add(multiplication: (z.b1, -1), w.x5, result: &z.b1)
		vDSP.add(multiplication: (z.b2, w.x3), -1, result: &z.a1)
		vDSP.multiply(-2, z.b1, result: &z.b1)
		vDSP.multiply(2, z.a1, result: &z.a1)
		vDSP.addSubtract(w.x1, w.x0, addResult: &z.b0, subtractResult: &z.b2)
		vDSP.addSubtract(w.x2, w.x0, addResult: &z.a0, subtractResult: &z.a2)
		vDSP.multiply(w.x5, z.b0, result: &z.b0)
		vDSP.multiply(w.x5, z.b1, result: &z.b1)
		vDSP.multiply(w.x5, z.b2, result: &z.b2)
	}

	@inlinable
	static func pass(
		_ numerator: @escaping PassPlan,
		_ alpha: @escaping PassWidthPlan,
		ω₀: any DSP.Stream<Float64>,
		width: any DSP.Stream<Float64>
	) -> Self {
		Self(inputs: [AnyStream(erasing: ω₀), AnyStream(erasing: width)]) { kernels, sampleRate, _ in
			let w0k = kernels[0]
			let widthk = kernels[1]
			guard w0k.count == 1, widthk.count == 1 else {
				throw DSPError.incompatibleChannelBroadcast(lhs: w0k.count, rhs: widthk.count)
			}
			let factor = .pi / sampleRate
			let childWS = max(w0k.workspaceByteCount, widthk.workspaceByteCount)
			return CompiledSection(childWorkspaceBytes: childWS) { ctx, target, stride, workspace in
				let n = ctx.frameCount
				var w = Workspace(workspace, length: n)
				var z = Coefficients(target, stride: stride, length: n)
				halfAngle(w0k, ctx: ctx, length: n, factor: factor, workspace: &w)
				alpha(widthk, ctx, n, &w)
				denominator(workspace: &w, coefficients: &z)
				numerator(&w, &z)
			}
		}
	}

	@inlinable
	static func shelf(
		_ coefficients: @escaping ShelfPlan,
		_ resonance: @escaping ShelfWidthPlan,
		ω₀: any DSP.Stream<Float64>,
		width: any DSP.Stream<Float64>,
		dB: any DSP.Stream<Float64>
	) -> Self {
		Self(inputs: [AnyStream(erasing: ω₀), AnyStream(erasing: width), AnyStream(erasing: dB)]) { kernels, sampleRate, _ in
			let w0k = kernels[0]
			let widthk = kernels[1]
			let dBk = kernels[2]
			guard w0k.count == 1, widthk.count == 1, dBk.count == 1 else {
				throw DSPError.invalidChannelCount(max(w0k.count, max(widthk.count, dBk.count)))
			}
			let factor = .pi / sampleRate
			let childWS = max(w0k.workspaceByteCount, max(widthk.workspaceByteCount, dBk.workspaceByteCount))
			return CompiledSection(childWorkspaceBytes: childWS) { ctx, target, stride, workspace in
				let n = ctx.frameCount
				var w = Workspace(workspace, length: n)
				var z = Coefficients(target, stride: stride, length: n)
				halfAngle(w0k, ctx: ctx, length: n, factor: factor, workspace: &w)
				vDSP.multiply(w.x1, w.x1, result: &w.x3)
				renderMono(dBk, ctx, into: w.x4)
				vDSP.multiply(gain, w.x4, result: &w.x4)
				vForce.expm1(w.x4, result: &w.x4)
				vDSP.add(1, w.x4, result: &w.x5)
				resonance(widthk, ctx, n, &w, &z)
				coefficients(&w, &z)
			}
		}
	}

	@inlinable
	static func equalizer(
		_ alpha: @escaping PassWidthPlan,
		ω₀: any DSP.Stream<Float64>,
		width: any DSP.Stream<Float64>,
		dB: any DSP.Stream<Float64>
	) -> Self {
		Self(inputs: [AnyStream(erasing: ω₀), AnyStream(erasing: width), AnyStream(erasing: dB)]) { kernels, sampleRate, _ in
			let w0k = kernels[0]
			let widthk = kernels[1]
			let dBk = kernels[2]
			guard w0k.count == 1, widthk.count == 1, dBk.count == 1 else {
				throw DSPError.invalidChannelCount(max(w0k.count, max(widthk.count, dBk.count)))
			}
			let factor = .pi / sampleRate
			let childWS = max(w0k.workspaceByteCount, max(widthk.workspaceByteCount, dBk.workspaceByteCount))
			return CompiledSection(childWorkspaceBytes: childWS) { ctx, target, stride, workspace in
				let n = ctx.frameCount
				var w = Workspace(workspace, length: n)
				var z = Coefficients(target, stride: stride, length: n)
				halfAngle(w0k, ctx: ctx, length: n, factor: factor, workspace: &w)
				renderMono(dBk, ctx, into: w.x5)
				vDSP.multiply(gainln2, w.x5, result: &w.x5)
				vForce.exp2(w.x5, result: &w.x5)
				alpha(widthk, ctx, n, &w)
				vDSP.fill(&z.b1, with: 1)
				vDSP.multiply(w.x3, w.x5, result: &w.x4)
				vDSP.addSubtract(z.b1, w.x4, addResult: &z.b0, subtractResult: &z.b2)
				vDSP.divide(w.x3, w.x5, result: &w.x4)
				vDSP.addSubtract(z.b1, w.x4, addResult: &z.a0, subtractResult: &z.a2)
				vDSP.multiply(w.x1, w.x1, result: &w.x4)
				vDSP.add(multiplication: (w.x4, 4), -2, result: &z.a1)
				copy(z.a1, z.b1)
			}
		}
	}
}

// MARK: - Public Audio-Rate Section Factories

extension Model.Cascade.Ar.Section {
	@inlinable public static func lpf(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>) -> Self { pass(lowPassNumerator, α(Q:ctx:length:workspace:), ω₀: ω₀, width: Q) }
	@inlinable public static func lpf(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>) -> Self { pass(lowPassNumerator, α(BW:ctx:length:workspace:), ω₀: ω₀, width: BW) }
	@inlinable public static func hpf(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>) -> Self { pass(highPassNumerator, α(Q:ctx:length:workspace:), ω₀: ω₀, width: Q) }
	@inlinable public static func hpf(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>) -> Self { pass(highPassNumerator, α(BW:ctx:length:workspace:), ω₀: ω₀, width: BW) }
	@inlinable public static func bpf(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>) -> Self { pass(bandPassNumerator, α(Q:ctx:length:workspace:), ω₀: ω₀, width: Q) }
	@inlinable public static func bpf(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>) -> Self { pass(bandPassNumerator, α(BW:ctx:length:workspace:), ω₀: ω₀, width: BW) }
	@inlinable public static func bsf(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>) -> Self { pass(bandStopNumerator, α(Q:ctx:length:workspace:), ω₀: ω₀, width: Q) }
	@inlinable public static func bsf(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>) -> Self { pass(bandStopNumerator, α(BW:ctx:length:workspace:), ω₀: ω₀, width: BW) }
	@inlinable public static func apf(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>) -> Self { pass(allPassNumerator, α(Q:ctx:length:workspace:), ω₀: ω₀, width: Q) }
	@inlinable public static func apf(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>) -> Self { pass(allPassNumerator, α(BW:ctx:length:workspace:), ω₀: ω₀, width: BW) }

	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { shelf(lowShelfCoefficients, qualityShelfWidth, ω₀: ω₀, width: Q, dB: dB) }
	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { shelf(lowShelfCoefficients, bandwidthShelfWidth, ω₀: ω₀, width: BW, dB: dB) }
	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, S: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { shelf(lowShelfCoefficients, slopeShelfWidth, ω₀: ω₀, width: S, dB: dB) }

	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { shelf(highShelfCoefficients, qualityShelfWidth, ω₀: ω₀, width: Q, dB: dB) }
	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { shelf(highShelfCoefficients, bandwidthShelfWidth, ω₀: ω₀, width: BW, dB: dB) }
	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, S: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { shelf(highShelfCoefficients, slopeShelfWidth, ω₀: ω₀, width: S, dB: dB) }

	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { equalizer(α(Q:ctx:length:workspace:), ω₀: ω₀, width: Q, dB: dB) }
	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { equalizer(α(BW:ctx:length:workspace:), ω₀: ω₀, width: BW, dB: dB) }
	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, S: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { equalizer(α(S:ctx:length:workspace:), ω₀: ω₀, width: S, dB: dB) }

	// Constant scalar convenience adapters:
	@inlinable public static func lpf(ω₀: any DSP.Stream<Float64>, Q: Float64) -> Self { lpf(ω₀: ω₀, Q: const(Q)) }
	@inlinable public static func lpf(ω₀: Float64, Q: any DSP.Stream<Float64>) -> Self { lpf(ω₀: const(ω₀), Q: Q) }
	@inlinable public static func lpf(ω₀: Float64, Q: Float64) -> Self { lpf(ω₀: const(ω₀), Q: const(Q)) }
	@inlinable public static func lpf(ω₀: any DSP.Stream<Float64>, BW: Float64) -> Self { lpf(ω₀: ω₀, BW: const(BW)) }
	@inlinable public static func lpf(ω₀: Float64, BW: any DSP.Stream<Float64>) -> Self { lpf(ω₀: const(ω₀), BW: BW) }

	@inlinable public static func hpf(ω₀: any DSP.Stream<Float64>, Q: Float64) -> Self { hpf(ω₀: ω₀, Q: const(Q)) }
	@inlinable public static func hpf(ω₀: Float64, Q: any DSP.Stream<Float64>) -> Self { hpf(ω₀: const(ω₀), Q: Q) }
	@inlinable public static func hpf(ω₀: Float64, Q: Float64) -> Self { hpf(ω₀: const(ω₀), Q: const(Q)) }
	@inlinable public static func hpf(ω₀: any DSP.Stream<Float64>, BW: Float64) -> Self { hpf(ω₀: ω₀, BW: const(BW)) }
	@inlinable public static func hpf(ω₀: Float64, BW: any DSP.Stream<Float64>) -> Self { hpf(ω₀: const(ω₀), BW: BW) }

	@inlinable public static func bpf(ω₀: any DSP.Stream<Float64>, Q: Float64) -> Self { bpf(ω₀: ω₀, Q: const(Q)) }
	@inlinable public static func bpf(ω₀: Float64, Q: any DSP.Stream<Float64>) -> Self { bpf(ω₀: const(ω₀), Q: Q) }
	@inlinable public static func bpf(ω₀: Float64, Q: Float64) -> Self { bpf(ω₀: const(ω₀), Q: const(Q)) }
	@inlinable public static func bpf(ω₀: any DSP.Stream<Float64>, BW: Float64) -> Self { bpf(ω₀: ω₀, BW: const(BW)) }
	@inlinable public static func bpf(ω₀: Float64, BW: any DSP.Stream<Float64>) -> Self { bpf(ω₀: const(ω₀), BW: BW) }

	@inlinable public static func bsf(ω₀: any DSP.Stream<Float64>, Q: Float64) -> Self { bsf(ω₀: ω₀, Q: const(Q)) }
	@inlinable public static func bsf(ω₀: Float64, Q: any DSP.Stream<Float64>) -> Self { bsf(ω₀: const(ω₀), Q: Q) }
	@inlinable public static func bsf(ω₀: Float64, Q: Float64) -> Self { bsf(ω₀: const(ω₀), Q: const(Q)) }
	@inlinable public static func bsf(ω₀: any DSP.Stream<Float64>, BW: Float64) -> Self { bsf(ω₀: ω₀, BW: const(BW)) }
	@inlinable public static func bsf(ω₀: Float64, BW: any DSP.Stream<Float64>) -> Self { bsf(ω₀: const(ω₀), BW: BW) }

	@inlinable public static func apf(ω₀: any DSP.Stream<Float64>, Q: Float64) -> Self { apf(ω₀: ω₀, Q: const(Q)) }
	@inlinable public static func apf(ω₀: Float64, Q: any DSP.Stream<Float64>) -> Self { apf(ω₀: const(ω₀), Q: Q) }
	@inlinable public static func apf(ω₀: Float64, Q: Float64) -> Self { apf(ω₀: const(ω₀), Q: const(Q)) }
	@inlinable public static func apf(ω₀: any DSP.Stream<Float64>, BW: Float64) -> Self { apf(ω₀: ω₀, BW: const(BW)) }
	@inlinable public static func apf(ω₀: Float64, BW: any DSP.Stream<Float64>) -> Self { apf(ω₀: const(ω₀), BW: BW) }

	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>, dB: Float64) -> Self { lsf(ω₀: ω₀, Q: Q, dB: const(dB)) }
	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, Q: Float64, dB: any DSP.Stream<Float64>) -> Self { lsf(ω₀: ω₀, Q: const(Q), dB: dB) }
	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, Q: Float64, dB: Float64) -> Self { lsf(ω₀: ω₀, Q: const(Q), dB: const(dB)) }
	@inlinable public static func lsf(ω₀: Float64, Q: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { lsf(ω₀: const(ω₀), Q: Q, dB: dB) }
	@inlinable public static func lsf(ω₀: Float64, Q: any DSP.Stream<Float64>, dB: Float64) -> Self { lsf(ω₀: const(ω₀), Q: Q, dB: const(dB)) }
	@inlinable public static func lsf(ω₀: Float64, Q: Float64, dB: any DSP.Stream<Float64>) -> Self { lsf(ω₀: const(ω₀), Q: const(Q), dB: dB) }

	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>, dB: Float64) -> Self { lsf(ω₀: ω₀, BW: BW, dB: const(dB)) }
	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, BW: Float64, dB: any DSP.Stream<Float64>) -> Self { lsf(ω₀: ω₀, BW: const(BW), dB: dB) }
	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, BW: Float64, dB: Float64) -> Self { lsf(ω₀: ω₀, BW: const(BW), dB: const(dB)) }
	@inlinable public static func lsf(ω₀: Float64, BW: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { lsf(ω₀: const(ω₀), BW: BW, dB: dB) }
	@inlinable public static func lsf(ω₀: Float64, BW: any DSP.Stream<Float64>, dB: Float64) -> Self { lsf(ω₀: const(ω₀), BW: BW, dB: const(dB)) }
	@inlinable public static func lsf(ω₀: Float64, BW: Float64, dB: any DSP.Stream<Float64>) -> Self { lsf(ω₀: const(ω₀), BW: const(BW), dB: dB) }

	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, S: any DSP.Stream<Float64>, dB: Float64) -> Self { lsf(ω₀: ω₀, S: S, dB: const(dB)) }
	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, S: Float64, dB: any DSP.Stream<Float64>) -> Self { lsf(ω₀: ω₀, S: const(S), dB: dB) }
	@inlinable public static func lsf(ω₀: any DSP.Stream<Float64>, S: Float64, dB: Float64) -> Self { lsf(ω₀: ω₀, S: const(S), dB: const(dB)) }
	@inlinable public static func lsf(ω₀: Float64, S: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { lsf(ω₀: const(ω₀), S: S, dB: dB) }
	@inlinable public static func lsf(ω₀: Float64, S: any DSP.Stream<Float64>, dB: Float64) -> Self { lsf(ω₀: const(ω₀), S: S, dB: const(dB)) }
	@inlinable public static func lsf(ω₀: Float64, S: Float64, dB: any DSP.Stream<Float64>) -> Self { lsf(ω₀: const(ω₀), S: const(S), dB: dB) }

	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>, dB: Float64) -> Self { hsf(ω₀: ω₀, Q: Q, dB: const(dB)) }
	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, Q: Float64, dB: any DSP.Stream<Float64>) -> Self { hsf(ω₀: ω₀, Q: const(Q), dB: dB) }
	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, Q: Float64, dB: Float64) -> Self { hsf(ω₀: ω₀, Q: const(Q), dB: const(dB)) }
	@inlinable public static func hsf(ω₀: Float64, Q: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { hsf(ω₀: const(ω₀), Q: Q, dB: dB) }
	@inlinable public static func hsf(ω₀: Float64, Q: any DSP.Stream<Float64>, dB: Float64) -> Self { hsf(ω₀: const(ω₀), Q: Q, dB: const(dB)) }
	@inlinable public static func hsf(ω₀: Float64, Q: Float64, dB: any DSP.Stream<Float64>) -> Self { hsf(ω₀: const(ω₀), Q: const(Q), dB: dB) }

	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>, dB: Float64) -> Self { hsf(ω₀: ω₀, BW: BW, dB: const(dB)) }
	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, BW: Float64, dB: any DSP.Stream<Float64>) -> Self { hsf(ω₀: ω₀, BW: const(BW), dB: dB) }
	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, BW: Float64, dB: Float64) -> Self { hsf(ω₀: ω₀, BW: const(BW), dB: const(dB)) }
	@inlinable public static func hsf(ω₀: Float64, BW: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { hsf(ω₀: const(ω₀), BW: BW, dB: dB) }
	@inlinable public static func hsf(ω₀: Float64, BW: any DSP.Stream<Float64>, dB: Float64) -> Self { hsf(ω₀: const(ω₀), BW: BW, dB: const(dB)) }
	@inlinable public static func hsf(ω₀: Float64, BW: Float64, dB: any DSP.Stream<Float64>) -> Self { hsf(ω₀: const(ω₀), BW: const(BW), dB: dB) }

	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, S: any DSP.Stream<Float64>, dB: Float64) -> Self { hsf(ω₀: ω₀, S: S, dB: const(dB)) }
	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, S: Float64, dB: any DSP.Stream<Float64>) -> Self { hsf(ω₀: ω₀, S: const(S), dB: dB) }
	@inlinable public static func hsf(ω₀: any DSP.Stream<Float64>, S: Float64, dB: Float64) -> Self { hsf(ω₀: ω₀, S: const(S), dB: const(dB)) }
	@inlinable public static func hsf(ω₀: Float64, S: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { hsf(ω₀: const(ω₀), S: S, dB: dB) }
	@inlinable public static func hsf(ω₀: Float64, S: any DSP.Stream<Float64>, dB: Float64) -> Self { hsf(ω₀: const(ω₀), S: S, dB: const(dB)) }
	@inlinable public static func hsf(ω₀: Float64, S: Float64, dB: any DSP.Stream<Float64>) -> Self { hsf(ω₀: const(ω₀), S: const(S), dB: dB) }

	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, Q: any DSP.Stream<Float64>, dB: Float64) -> Self { peq(ω₀: ω₀, Q: Q, dB: const(dB)) }
	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, Q: Float64, dB: any DSP.Stream<Float64>) -> Self { peq(ω₀: ω₀, Q: const(Q), dB: dB) }
	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, Q: Float64, dB: Float64) -> Self { peq(ω₀: ω₀, Q: const(Q), dB: const(dB)) }
	@inlinable public static func peq(ω₀: Float64, Q: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { peq(ω₀: const(ω₀), Q: Q, dB: dB) }
	@inlinable public static func peq(ω₀: Float64, Q: any DSP.Stream<Float64>, dB: Float64) -> Self { peq(ω₀: const(ω₀), Q: Q, dB: const(dB)) }
	@inlinable public static func peq(ω₀: Float64, Q: Float64, dB: any DSP.Stream<Float64>) -> Self { peq(ω₀: const(ω₀), Q: const(Q), dB: dB) }

	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, BW: any DSP.Stream<Float64>, dB: Float64) -> Self { peq(ω₀: ω₀, BW: BW, dB: const(dB)) }
	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, BW: Float64, dB: any DSP.Stream<Float64>) -> Self { peq(ω₀: ω₀, BW: const(BW), dB: dB) }
	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, BW: Float64, dB: Float64) -> Self { peq(ω₀: ω₀, BW: const(BW), dB: const(dB)) }
	@inlinable public static func peq(ω₀: Float64, BW: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { peq(ω₀: const(ω₀), BW: BW, dB: dB) }
	@inlinable public static func peq(ω₀: Float64, BW: any DSP.Stream<Float64>, dB: Float64) -> Self { peq(ω₀: const(ω₀), BW: BW, dB: const(dB)) }
	@inlinable public static func peq(ω₀: Float64, BW: Float64, dB: any DSP.Stream<Float64>) -> Self { peq(ω₀: const(ω₀), BW: const(BW), dB: dB) }

	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, S: any DSP.Stream<Float64>, dB: Float64) -> Self { peq(ω₀: ω₀, S: S, dB: const(dB)) }
	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, S: Float64, dB: any DSP.Stream<Float64>) -> Self { peq(ω₀: ω₀, S: const(S), dB: dB) }
	@inlinable public static func peq(ω₀: any DSP.Stream<Float64>, S: Float64, dB: Float64) -> Self { peq(ω₀: ω₀, S: const(S), dB: const(dB)) }
	@inlinable public static func peq(ω₀: Float64, S: any DSP.Stream<Float64>, dB: any DSP.Stream<Float64>) -> Self { peq(ω₀: const(ω₀), S: S, dB: dB) }
	@inlinable public static func peq(ω₀: Float64, S: any DSP.Stream<Float64>, dB: Float64) -> Self { peq(ω₀: const(ω₀), S: S, dB: const(dB)) }
	@inlinable public static func peq(ω₀: Float64, S: Float64, dB: any DSP.Stream<Float64>) -> Self { peq(ω₀: const(ω₀), S: const(S), dB: dB) }
}

//
//  Waveshape+Table.swift
//  MUTE.DSP — Periodic Wavetable Shaper (`Wavetable.Kr` & `Wavetable.Ar`)
//

import Foundation
import Signal

public enum Wavetable {
	public struct Kr<Source: Stream, Sig: Signal>: Stream, _GraphRewrite {
		public typealias Element = Source.Element
		public let source: Source
		public let table: Sig
		public let tableSize: Int
		public let extract: @Sendable (Sig.Element) -> [Float64]

		public init(
			source: Source,
			table: Sig,
			tableSize: Int,
			extract: @escaping @Sendable (Sig.Element) -> [Float64]
		) {
			self.source = source
			self.table = table
			self.tableSize = max(2, tableSize)
			self.extract = extract
		}

		@inlinable
		public var count: Int { source.count }

		public func callAsFunction(sampleRate: Float64, capacity: Int) throws -> Kernel<Element> {
			try validateStreamSetup(sampleRate: sampleRate, capacity: capacity)
			let xk = try source(sampleRate: sampleRate, capacity: capacity)
			let chCount = xk.count
			let tLen = tableSize
			let box = TripleBufferMailbox<Element>(count: tLen, repeating: .zero)
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(table.subscribe { [box] raw in
				let vals = ext(raw)
				box.writeBatch { staging in
					for i in 0..<tLen {
						staging[i] = (i < vals.count) ? Element(vals[i]) : .zero
					}
				}
			})
			let scale = Float64(tLen)

			return Kernel(count: chCount, sampleRate: sampleRate, capacity: capacity, workspaceByteCount: xk.workspaceByteCount) { ctx, out in
				xk.render(ctx, out)
				let n = ctx.frameCount
				withExtendedLifetime(bag) {
					let tbl = box.readPointer()
					for ch in 0..<chCount {
						let p = out.channelPointer(ch)
						for i in 0..<n {
							var pos = (p[i].float64Value * scale).truncatingRemainder(dividingBy: scale)
							if pos < 0 { pos += scale }
							let fl = pos.rounded(.down)
							let frac = Element(pos - fl)
							let i0 = Int(fl) % tLen
							let i1 = (i0 + 1 == tLen) ? 0 : (i0 + 1)
							p[i] = tbl[i0] + frac * (tbl[i1] - tbl[i0])
						}
					}
				}
			}
		}

		public func _collectAnchors(into anchors: inout [any _GraphAnchorNode]) {
			_collectStreamAnchors(source, into: &anchors)
		}

		public func _weakeningBackEdges(targeting ids: Set<ObjectIdentifier>) -> Self {
			Self(source: _weakenStreamBackEdges(source, targeting: ids), table: table, tableSize: tableSize, extract: extract)
		}
	}
}

public func wavetable<S: Stream, C: Collection>(_ source: S, table: C) -> Wavetable.Kr<S, JustSignal<[Float64]>>
where C.Element == Float64 {
	let arr = Array(table)
	return Wavetable.Kr(source: source, table: JustSignal(arr), tableSize: max(2, arr.count)) { $0 }
}

@_disfavoredOverload
public func wavetable<S: Stream>(_ source: S, table: Float64...) -> Wavetable.Kr<S, JustSignal<[Float64]>> {
	wavetable(source, table: table)
}

public func wavetable<S: Stream>(_ source: S, table: Buffer) -> Buffer.Cursor<Buffer, S> where S.Element == Float64 {
	table(phasor: source)
}

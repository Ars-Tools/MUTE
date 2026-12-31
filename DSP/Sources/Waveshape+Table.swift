//
//  Waveshape+Table.swift
//  MUTE.DSP — Periodic Wavetable Shaper (`Wavetable.Kr` & `Wavetable.Ar`, `MUSE.AltVec.LookupPeriodicLinear`)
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
			let box = TripleBufferMailbox<Element>(repeating: .zero, count: tLen)
			let bag = SubscriptionBag()
			let ext = extract
			bag.insert(table.subscribe { [box] raw in
				let vals = ext(raw)
				box.write { staging in
					for i in 0..<tLen {
						staging[i] = (i < vals.count) ? Element(vals[i]) : .zero
					}
				}
			})

			let scratchBytes = align64(capacity * MemoryLayout<Element>.stride)

			return Kernel(
				count: chCount,
				sampleRate: sampleRate,
				capacity: capacity,
				workspaceByteCount: scratchBytes + xk.workspaceByteCount
			) { ctx, out in
				guard let ws = ctx.workspace else { return }
				let n = ctx.frameCount
				guard n > 0 else { return }
				xk.render(ctx.advancingWorkspace(by: scratchBytes), out)
				let phTmp = ws.assumingMemoryBound(to: Element.self)

				withExtendedLifetime(bag) {
					let tbl = box.readPointer()
					for ch in 0..<chCount {
						let p = out.channelPointer(ch)
						Element.Copy(x: UnsafePointer(p), inc: 1, y: phTmp, inc: 1, length: n)
						Element.LookupPeriodicLinear(
							table: tbl,
							tableLength: tLen,
							phase01: UnsafePointer(phTmp),
							inc: 1,
							result: p,
							inc: 1,
							length: n
						)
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

		public func _weakeningBackEdgesErased(targeting ids: Set<ObjectIdentifier>) -> any Stream {
			if _streamContainsDirectClassAnchor(source, targeting: ids) {
				return Kr<AnyStream<Element>, Sig>(source: _weakenChildErased(source, targeting: ids), table: table, tableSize: tableSize, extract: extract)
			}
			return _weakeningBackEdges(targeting: ids)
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

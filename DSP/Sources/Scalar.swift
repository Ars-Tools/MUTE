//
//  Scalar.swift
//  MUTE.DSP — Re-exported `MUSE.AltVec.RealElement` (`DSPScalar`) & Planar Stride Copy Helper
//

@_exported import protocol AltVec.RealElement

/// Scalar floating-point element supported by `DSP.Stream` (`Float32` and `Float64`),
/// backed directly by `MUSE.AltVec.RealElement`.
public typealias DSPScalar = AltVec.RealElement

extension RealElement {
	/// Copies `channels × frames` planar samples, handling `srcStride == 0` broadcast and in-place aliasing.
	@inlinable
	@inline(__always)
	@_transparent
	public static func copyPlanar(
		from src: UnsafePointer<Self>, srcStride: Int,
		to dst: UnsafeMutablePointer<Self>, dstStride: Int,
		channels: Int, frames: Int
	) {
		guard channels > 0, frames > 0 else { return }
		if srcStride == 0 {
			for ch in 0..<channels {
				let dstRow = dst.advanced(by: ch * dstStride)
				if UnsafePointer(dstRow) != src {
					Self.Copy(x: src, inc: 1, y: dstRow, inc: 1, length: frames)
				}
			}
		} else if UnsafePointer(dst) == src && srcStride == dstStride {
			return
		} else {
			Self.Move2D(columns: frames, rows: channels, source: src, srcStride: srcStride, destination: dst, dstStride: dstStride)
		}
	}
}

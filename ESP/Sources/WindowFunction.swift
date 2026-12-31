//
//  WindowFunction.swift
//  MUTE
//
//  Created by Kota on 9/17/26.
//
import protocol Accelerate.AccelerateMutableBuffer
import typealias Accelerate.vDSP
import typealias Accelerate.vForce
import func Accelerate.vecLib.vDSP_maxvD
import typealias Accelerate.vDSP_Length
import AltVec
import func simd.__exp10
import func simd.__cospi
import func simd.cos
import func simd.cosh
import func simd.acos
import func simd.acosh
import func KSP.vvi0
import func KSP.i0
public enum WindowFunction {
    case Rect
    case Bartlett
    case Jonathan
    case Hanning
    case Hamming
    case Blackman
    case Kaiser(α: Float64)
    case Gauss(σ²: Float64)
    case Sinc(α: Float64)
    case Chebyshev(α: Float64)
}
extension WindowFunction {
    @inlinable
    public func generate(into buffer: inout some AccelerateMutableBuffer<Float64>) {
        switch self {
        case.Rect:
            buffer.withUnsafeMutableBufferPointer {
                $0.update(repeating: 1)
            }
        case.Bartlett:
            buffer.withUnsafeMutableBufferPointer {
                vDSP.formRamp(withInitialValue: 0, increment: 1, result: &$0[..<($0.count/2+1)])
                vDSP.formRamp(withInitialValue: .init(($0.count+1)/2-1), increment: -1, result: &$0[($0.count/2+1)...])
                vDSP.divide($0, .init($0.count/2), result: &$0)
            }
        case.Jonathan:
            vDSP.formWindow(usingSequence: .hanningDenormalized, result: &buffer, isHalfWindow: false)
            vForce.sqrt(buffer, result: &buffer)
        case .Hanning:
            vDSP.formWindow(usingSequence: .hanningDenormalized, result: &buffer, isHalfWindow: false)
        case.Hamming:
            vDSP.formWindow(usingSequence: .hamming, result: &buffer, isHalfWindow: false)
        case.Blackman:
            vDSP.formWindow(usingSequence: .blackman, result: &buffer, isHalfWindow: false)
        case.Kaiser(let α):
            vDSP.formRamp(withInitialValue: -1, increment: 2 / .init(buffer.count), result: &buffer)
            vDSP.square(buffer, result: &buffer)
            vDSP.add(multiplication: (buffer, -1), 1, result: &buffer)
            vForce.sqrt(buffer, result: &buffer)
            vDSP.multiply(α * .pi, buffer, result: &buffer)
            buffer.withUnsafeMutableBufferPointer {
                vvi0($0.baseAddress.unsafelyUnwrapped, $0.baseAddress.unsafelyUnwrapped, $0.count)
            }
            vDSP.divide(buffer, i0(α * .pi), result: &buffer)
        case.Gauss(let σ²):
            vDSP.formRamp(withInitialValue: .init(-buffer.count/2), increment: 1, result: &buffer)
            vDSP.square(buffer, result: &buffer)
            vDSP.multiply(-.pi * σ² / .init(buffer.count), buffer, result: &buffer)
            vForce.exp(buffer, result: &buffer)
            vDSP.multiply((σ² / .init(buffer.count)).squareRoot() / .pi, buffer, result: &buffer)
        case.Sinc(let α):
            buffer.withUnsafeMutableBufferPointer { buf in
                let n = buf.count
                guard n > 0, let base = buf.baseAddress else { return }
                let half = n / 2
                Float64.Ramp(initial: Float64(-half) * α, increment: α, result: base, inc: 1, length: n)
                withUnsafeTemporaryAllocation(of: Float64.self, capacity: n) { sinBuf in
                    let sp = sinBuf.baseAddress!
                    Float64.sinπ(UnsafePointer(base), 1, sp, 1, n)
                    Float64.Scale(x: UnsafePointer(base), inc: 1, y: .pi, z: base, inc: 1, length: n)
                    Float64.Div(x: UnsafePointer(sp), inc: 1, y: UnsafePointer(base), inc: 1, z: base, inc: 1, length: n)
                }
                if α == 0 {
                    Float64.Fill(x: 1.0, y: base, inc: 1, length: n)
                } else if half < n {
                    base[half] = 1.0
                }
            }
        case.Chebyshev(let α):
            buffer.withUnsafeMutableBufferPointer { buf in
                let N = buf.count
                guard N > 1, let base = buf.baseAddress else {
                    if N == 1 { buf[0] = 1.0 }
                    return
                }
                let atten = Swift.abs(α)
                guard atten > 0 else {
                    buf.update(repeating: 1.0)
                    return
                }
                let M = Float64(N - 1)
                let invN = 1.0 / Float64(N)
                let R = __exp10(atten)
                let x0 = cosh(acosh(R) / M)
                let halfK = (N - 1) / 2
                let symEnd = (N + 1) / 2
                let center = 0.5 * M
                withUnsafeTemporaryAllocation(of: Float64.self, capacity: halfK + 2 * symEnd) { scratch in
                    let tk = scratch.baseAddress!
                    let mVec = tk.advanced(by: halfK)
                    let cosVec = mVec.advanced(by: symEnd)
                    for idx in 0..<halfK {
                        let u = x0 * __cospi(Float64(idx + 1) * invN)
                        if Swift.abs(u) <= 1.0 {
                            tk[idx] = 2.0 * cos(M * acos(u))
                        } else if u > 1.0 {
                            tk[idx] = 2.0 * cosh(M * acosh(u))
                        } else {
                            let sign: Float64 = (N - 1).isMultiple(of: 2) ? 2.0 : -2.0
                            tk[idx] = sign * cosh(M * acosh(-u))
                        }
                    }
                    Float64.Ramp(initial: -center, increment: 1.0, result: mVec, inc: 1, length: symEnd)
                    Float64.Fill(x: R, y: base, inc: 1, length: symEnd)
                    for idx in 0..<halfK {
                        let freq = 2.0 * Float64(idx + 1) * invN
                        Float64.Scale(x: UnsafePointer(mVec), inc: 1, y: freq, z: cosVec, inc: 1, length: symEnd)
                        Float64.cosπ(UnsafePointer(cosVec), 1, cosVec, 1, symEnd)
                        Float64.FMA(x: UnsafePointer(cosVec), inc: 1, scalarY: tk[idx], z: UnsafePointer(base), inc: 1, w: base, inc: 1, length: symEnd)
                    }
                    Float64.Copy(x: UnsafePointer(base), inc: 1, y: base.advanced(by: N - (N / 2)), inc: -1, length: N / 2)
                    var maxVal: Float64 = 0.0
                    vDSP_maxvD(base, 1, &maxVal, vDSP_Length(N))
                    if maxVal > 0 {
                        Float64.Scale(x: UnsafePointer(base), inc: 1, y: 1.0 / maxVal, z: base, inc: 1, length: N)
                    }
                }
            }
        }
    }
    @inlinable@_transparent
    public func generate(count: Int) -> Array<Float64> {
        .init(unsafeUninitializedCapacity: count) {
            $1 = $0.count
            generate(into: &$0)
        }
    }
}

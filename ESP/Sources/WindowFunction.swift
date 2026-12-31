//
//  WindowFunction.swift
//  MUTE
//
//  Created by Kota on 9/17/26.
//
import protocol Accelerate.AccelerateMutableBuffer
import typealias Accelerate.vDSP
import typealias Accelerate.vForce
import func simd.__exp10
import func simd.__cospi
import func simd.cos
import func simd.cosh
import func simd.acos
import func simd.acosh
import func simd._simd_sinc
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
            vDSP.formRamp(withInitialValue: .init(-buffer.count/2) * α * .pi, increment: α * .pi, result: &buffer)
            buffer.withUnsafeMutableBufferPointer {
                let eof = $0.update(fromContentsOf: $0.map(_simd_sinc))
                assert(eof == $0.endIndex)
            }
        case.Chebyshev(let α):
            buffer.withUnsafeMutableBufferPointer { buf in
                let N = buf.count
                guard N > 1 else {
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
                let chebTerms = [Float64](unsafeUninitializedCapacity: halfK) { tk, initialized in
                    for idx in 0..<halfK {
                        let u = x0 * __cospi(Float64(idx + 1) * invN)
                        if Swift.abs(u) <= 1.0 {
                            tk[idx] = cos(M * acos(u))
                        } else if u > 1.0 {
                            tk[idx] = cosh(M * acosh(u))
                        } else {
                            let sign: Float64 = (N - 1).isMultiple(of: 2) ? 1.0 : -1.0
                            tk[idx] = sign * cosh(M * acosh(-u))
                        }
                    }
                    initialized = halfK
                }
                let center = 0.5 * M
                let symEnd = (N + 1) / 2
                var maxVal: Float64 = 0.0
                for n in 0..<symEnd {
                    let m = Float64(n) - center
                    var sum = R
                    for idx in 0..<halfK {
                        sum += 2.0 * chebTerms[idx] * __cospi(2.0 * Float64(idx + 1) * m * invN)
                    }
                    buf[n] = sum
                    buf[N - 1 - n] = sum
                    if sum > maxVal { maxVal = sum }
                }
                if maxVal > 0 {
                    vDSP.divide(buf, maxVal, result: &buf)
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

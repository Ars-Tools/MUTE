//
//  Solvers.swift
//  MUTE
//
//  Created by Kota on 6/8/26.
//
import protocol Accelerate.AccelerateBuffer
import protocol Accelerate.AccelerateMutableBuffer
import Numerics
import BLAS
import LAPACK
public enum Solver {
    public protocol `Protocol` {
        @inlinable
        var count: Int { get }
        @inlinable
        func solve(nrhs: Int,
                   B: UnsafePointer<Complex128>, ld: Optional<Int>,
                   X: UnsafeMutablePointer<Complex128>, ld: Optional<Int>) throws
        @inlinable
        func multiply(nrhs: Int,
                      X: UnsafePointer<Complex128>, ld: Optional<Int>,
                      Y: UnsafeMutablePointer<Complex128>, ld: Optional<Int>)
    }
}
extension Solver.`Protocol` {
    @inlinable
    func solve(nrhs: Int = 1, ld: Optional<Int> = .none, by filling: (UnsafeMutableBufferPointer<Complex128>, Int) -> Void) throws -> Array<Complex128> {
        try.init(unsafeUninitializedCapacity: nrhs * (ld ?? count)) {
            filling($0, ld ?? count)
            try solve(nrhs: nrhs,
                      B: $0.baseAddress.unsafelyUnwrapped, ld: ld ?? count,
                      X: $0.baseAddress.unsafelyUnwrapped, ld: ld ?? count)
            $1 = $0.count
        }
    }
    @inlinable
    func multiply(nrhs: Int = 1, ld: Optional<Int> = .none, by filling: (UnsafeMutableBufferPointer<Complex128>, Int) -> Void) -> Array<Complex128> {
        .init(unsafeUninitializedCapacity: nrhs * (ld ?? count)) {
            filling($0, ld ?? count)
            multiply(nrhs: nrhs,
                     X: $0.baseAddress.unsafelyUnwrapped, ld: ld ?? count,
                     Y: $0.baseAddress.unsafelyUnwrapped, ld: ld ?? count)
            $1 = $0.count
        }
    }
    @inlinable
    func solve(nrhs: Int = 1, ld ldX: Optional<Int> = .none,
               B: UnsafePointer<Complex128>, ld ldB: Optional<Int> = .none) throws -> Array<Complex128> {
        try.init(unsafeUninitializedCapacity: nrhs * (ldX ?? count)) {
            try solve(nrhs: nrhs,
                      B: B, ld: ldB,
                      X: $0.baseAddress.unsafelyUnwrapped, ld: ldX)
            $1 = $0.count
        }
    }
    @inlinable
    func multiply(nrhs: Int = 1, leading ldY: Optional<Int> = .none,
                  X: UnsafePointer<Complex128>, leading ldX: Optional<Int> = .none) -> Array<Complex128> {
        .init(unsafeUninitializedCapacity: nrhs * (ldY ?? count)) {
            multiply(nrhs: nrhs,
                     X: X, ld: ldX,
                     Y: $0.baseAddress.unsafelyUnwrapped, ld: ldY)
            $1 = $0.count
        }
    }
}
extension Solver {
    @usableFromInline
    enum Choice: `Protocol` & Sendable {
        case lu(LU)
        case gmres(GMRES)
    }
}
extension Solver.Choice {
    @inlinable
    var count: Int {
        switch self {
        case.lu(let solver):
            solver.count
        case.gmres(let solver):
            solver.count
        }
    }
    @inlinable
    func solve(nrhs: Int = 1, B: UnsafePointer<Complex128>, ld ldB: Optional<Int> = .none, X: UnsafeMutablePointer<Complex128>, ld ldX: Optional<Int> = .none) throws {
        switch self {
        case.lu(let solver):
            try solver.solve(nrhs: nrhs, B: B, ld: ldB, X: X, ld: ldX)
        case.gmres(let solver):
            try solver.solve(nrhs: nrhs, B: B, ld: ldB, X: X, ld: ldX)
        }
    }
    @inlinable
    func multiply(nrhs: Int = 1, X: UnsafePointer<Complex128>, ld ldX: Optional<Int> = .none, Y: UnsafeMutablePointer<Complex128>, ld ldY: Optional<Int> = .none) {
        switch self {
        case.lu(let solver):
            solver.multiply(nrhs: nrhs, X: X, ld: ldX, Y: Y, ld: ldY)
        case.gmres(let solver):
            solver.multiply(nrhs: nrhs, X: X, ld: ldX, Y: Y, ld: ldY)
        }
    }
}
//@inlinable
//func dot(_ x: UnsafePointer<Complex128>, _ y: UnsafePointer<Complex128>, count: Int) -> Complex128 {
//    withUnsafeTemporaryAllocation(of: Complex128.self, capacity: 1) {
//        guard case.some(let z) = $0.baseAddress else { return.init(floatLiteral: .nan) }
//        zdotu_(.init(z), withUnsafePointer(to: count, \.self),
//               .init(x), withUnsafePointer(to: 1, \.self),
//               .init(y), withUnsafePointer(to: 1, \.self))
//        return z.pointee
//    }
//}
//@inlinable
//func dot(m: Int,
//         x: UnsafePointer<Complex128>, incx: Int = 1,
//         y: UnsafePointer<Complex128>, incy: Int = 1) -> Complex128 {
//    withUnsafeTemporaryAllocation(of: Complex128.self, capacity: 1) {
//        guard case.some(let z) = $0.baseAddress else { return.init(floatLiteral: .signalingNaN) }
//        zdotu_(.init(z), withUnsafePointer(to: m, \.self),
//               .init(x), withUnsafePointer(to: incx, \.self),
//               .init(y), withUnsafePointer(to: incy, \.self))
//        return z.pointee
//    }
//}
//@inlinable
//func gmv(m: Int, n: Int,
//         α: Complex128 = 1,
//         A: UnsafePointer<Complex128>, ldA: Optional<Int> = .none, opA: Optional<Solver.Transpose> = .none,
//         x: UnsafePointer<Complex128>, incx: Int = 1,
//         β: Complex128 = 0,
//         y: UnsafeMutablePointer<Complex128>, incy: Int = 1) {
//    switch opA {
//    case.none:
//        zgemv_("N",
//               withUnsafePointer(to: m, \.self), withUnsafePointer(to: n, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? m, \.self),
//               .init(x), withUnsafePointer(to: incx, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(y), withUnsafePointer(to: incy, \.self))
//    case.some(.T):
//        zgemv_("T",
//               withUnsafePointer(to: n, \.self), withUnsafePointer(to: m, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? n, \.self),
//               .init(x), withUnsafePointer(to: incx, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(y), withUnsafePointer(to: incy, \.self))
//    case.some(.H):
//        zgemv_("C",
//               withUnsafePointer(to: n, \.self), withUnsafePointer(to: m, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? n, \.self),
//               .init(x), withUnsafePointer(to: incx, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(y), withUnsafePointer(to: incy, \.self))
//    }
//}
//@usableFromInline
//func gmm(m: Int, n: Int, k: Int,
//         α: Complex128 = 1,
//         A: UnsafePointer<Complex128>, ldA: Optional<Int> = .none, opA: Optional<Solver.Transpose> = .none,
//         B: UnsafePointer<Complex128>, ldB: Optional<Int> = .none, opB: Optional<Solver.Transpose> = .none,
//         β: Complex128 = 0,
//         C: UnsafeMutablePointer<Complex128>, ldC: Optional<Int> = .none, opC: Optional<Solver.Transpose> = .none) {
//    switch (opA, opB, opC) {
//    case(.none, .none, .none):
//        zgemm_("N", "N",
//               withUnsafePointer(to: m, \.self), withUnsafePointer(to: n, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? m, \.self),
//               .init(B), withUnsafePointer(to: ldB ?? k, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? m, \.self))
//    case(.some(.T), .none, .none):
//        gemm(m, n, k,
//             unsafeBitCast(α, to: complex128_t.self),
//             unsafeBitCast(A, to: UnsafePointer<complex128_t>.self), ldA ?? k, .T,
//             unsafeBitCast(B, to: UnsafePointer<complex128_t>.self), ldB ?? k, .N,
//             unsafeBitCast(β, to: complex128_t.self),
//             unsafeBitCast(C, to: UnsafeMutablePointer<complex128_t>.self), ldC ?? m)
//    case(.some(.H), .none, .none):
//        zgemm_("C", "N",
//               withUnsafePointer(to: m, \.self), withUnsafePointer(to: n, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? k, \.self),
//               .init(B), withUnsafePointer(to: ldB ?? k, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? m, \.self))
//    case(.none, .some(.T), .none):
//        zgemm_("N", "T",
//               withUnsafePointer(to: m, \.self), withUnsafePointer(to: n, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? m, \.self),
//               .init(B), withUnsafePointer(to: ldB ?? n, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? m, \.self))
//    case(.none, .some(.H), .none):
//        zgemm_("N", "C",
//               withUnsafePointer(to: m, \.self), withUnsafePointer(to: n, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? m, \.self),
//               .init(B), withUnsafePointer(to: ldB ?? n, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? m, \.self))
//    case(.some(.T), .some(.T), .none):
//        zgemm_("T", "T",
//               withUnsafePointer(to: m, \.self), withUnsafePointer(to: n, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? k, \.self),
//               .init(B), withUnsafePointer(to: ldB ?? n, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? m, \.self))
//    case(.some(.T), .some(.H), .none):
//        zgemm_("T", "C",
//               withUnsafePointer(to: m, \.self), withUnsafePointer(to: n, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? k, \.self),
//               .init(B), withUnsafePointer(to: ldB ?? n, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? m, \.self))
//    case(.some(.H), .some(.T), .none):
//        zgemm_("C", "T",
//               withUnsafePointer(to: m, \.self), withUnsafePointer(to: n, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? k, \.self),
//               .init(B), withUnsafePointer(to: ldB ?? n, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? m, \.self))
//    case(.some(.H), .some(.H), .none):
//        zgemm_("C", "C",
//               withUnsafePointer(to: m, \.self), withUnsafePointer(to: n, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(A), withUnsafePointer(to: ldA ?? k, \.self),
//               .init(B), withUnsafePointer(to: ldB ?? n, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? m, \.self))
//    case(.none, .none, .some(.T)):
//        zgemm_("T", "T",
//               withUnsafePointer(to: n, \.self), withUnsafePointer(to: m, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(B), withUnsafePointer(to: ldB ?? k, \.self),
//               .init(A), withUnsafePointer(to: ldA ?? m, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? n, \.self))
//    case(.some(.T), .none, .some(.T)):
//        zgemm_("T", "N",
//               withUnsafePointer(to: n, \.self), withUnsafePointer(to: m, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(B), withUnsafePointer(to: ldB ?? k, \.self),
//               .init(A), withUnsafePointer(to: ldA ?? k, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? n, \.self))
//    case(.some(.H), .none, .some(.T)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.none, .some(.T), .some(.T)):
//        zgemm_("N", "T",
//               withUnsafePointer(to: n, \.self), withUnsafePointer(to: m, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(B), withUnsafePointer(to: ldB ?? n, \.self),
//               .init(A), withUnsafePointer(to: ldA ?? m, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? n, \.self))
//    case(.none, .some(.H), .some(.T)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.some(.T), .some(.T), .some(.T)):
//        zgemm_("N", "N",
//               withUnsafePointer(to: n, \.self), withUnsafePointer(to: m, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(B), withUnsafePointer(to: ldB ?? n, \.self),
//               .init(A), withUnsafePointer(to: ldA ?? k, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? n, \.self))
//    case(.some(.T), .some(.H), .some(.T)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.some(.H), .some(.T), .some(.T)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.some(.H), .some(.H), .some(.T)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.none, .none, .some(.H)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.some(.T), .none, .some(.H)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.some(.H), .none, .some(.H)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.none, .some(.T), .some(.H)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.none, .some(.H), .some(.H)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.some(.T), .some(.T), .some(.H)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.some(.T), .some(.H), .some(.H)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.some(.H), .some(.T), .some(.H)):
//        assertionFailure("not implemented \((opA, opB, opC))")
//    case(.some(.H), .some(.H), .some(.H)):
//        zgemm_("C", "C",
//               withUnsafePointer(to: n, \.self), withUnsafePointer(to: m, \.self), withUnsafePointer(to: k, \.self),
//               .init(withUnsafePointer(to: α, \.self)),
//               .init(B), withUnsafePointer(to: ldB ?? n, \.self),
//               .init(A), withUnsafePointer(to: ldA ?? m, \.self),
//               .init(withUnsafePointer(to: β, \.self)),
//               .init(C), withUnsafePointer(to: ldC ?? n, \.self))
//    }
//}

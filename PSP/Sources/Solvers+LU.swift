//
//  Solvers+LU.swift
//  MUTE
//
//  Created by Kota on 6/8/26.
//
import typealias Foundation.FileManager
import typealias Foundation.URL
import typealias Auxiliary.Autorelease
import typealias Numerics.Complex128
import func Layout.product
import BLAS
import LAPACK
extension Solver {
    @usableFromInline
    struct LU: Sendable {
        // Column-Major working space LU
        @usableFromInline let memory: Autorelease.Memory
        @usableFromInline let stride: Int
        @usableFromInline let ipivot: Array<Int>
    }
}
extension Solver.LU {
    @usableFromInline
    enum Error: Swift.Error {
        case invalidArgument(at: Int)
        case singularMatrix(at: Int)
    }
}
extension Solver.LU {
    @inlinable
    init(count: Int, working on: Optional<URL> = .none, ld: Optional<Int> = .none, matrix: (UnsafeMutableBufferPointer<Complex128>, Int) -> Void) throws {
        stride = ld ?? count
        memory = switch on.flatMap(\.path) {
        case.some(let path):
            try.init(rw: path, minimum: count * stride * MemoryLayout<Complex128>.stride, release: !FileManager.default.fileExists(atPath: path))
        case.none:
            .init(repeating: 0 as Complex128, count: count * stride)
        }
        memory.withUnsafeMutableBytes { [stride] in
            matrix($0.assumingMemoryBound(to: Complex128.self), stride)
        }
        ipivot = try.init(unsafeUninitializedCapacity: count) { [memory, stride] in
            $1 = switch getrf(count, count, memory.start.assumingMemoryBound(to: Complex128.RawValue.self), stride, $0.baseAddress.unsafelyUnwrapped) {
            case.zero:
                $0.count
            case let info:
                throw (0 < info ? .singularMatrix(at: info) : .invalidArgument(at: -info)) as Error
            }
        }
    }
    @inlinable
    init(count: Int, working on: Optional<URL> = .none, ld ldt: Optional<Int> = .none, matrix: UnsafeMutablePointer<Complex128>, ld lds: Optional<Int> = .none) throws {
        try self.init(count: count, working: on, ld: ldt) {
            vDSP_mmovD(.init(.init(matrix)), .init(.init($0.baseAddress.unsafelyUnwrapped)),
                       2 * .init(count), .init(count),
                       2 * .init(lds ?? count), 2 * .init($1))
        }
    }
    @inlinable
    init(count: Int, working on: Optional<URL> = .none, matrix dense: some AccelerateBuffer<Complex128>, ld: Optional<Int> = .none) throws {
        try self.init(count: count, working: on) {
            assert(MemoryLayout<Complex128>.stride == 2 * MemoryLayout<Float64>.stride)
            vDSP_mmovD(unsafeBitCast(dense.withUnsafeBufferPointer(\.baseAddress), to: UnsafePointer<Float64>.self),
                       unsafeBitCast($0.baseAddress, to: UnsafeMutablePointer<Float64>.self),
                       2 * .init(count), .init(count),
                       2 * .init(ld ?? count), 2 * .init($1))
        }
    }
    @inlinable
    init(count: Int, working on: Optional<URL> = .none, matrix body: (SIMD2<Int>) -> Complex128) throws {
        try self.init(count: count, working: on) {
            for coordinate in product(0..<count, 0..<count) {
                $0[coordinate.x + $1 * coordinate.y] = body(coordinate)
            }
        }
    }
}
extension Solver.LU: Solver.`Protocol` {
    @inlinable
    var count: Int { ipivot.count }
    @inlinable
    func solve(value: (Int) -> Complex128) -> ArraySlice<Complex128> {
        Array<Complex128>(unsafeUninitializedCapacity: count) { [count] in
            for row in 0..<$0.count {
                $0[$0.startIndex.advanced(by: row)] = value(row)
            }
            switch getrs(count, 1,
                         memory.start.assumingMemoryBound(to: Complex128.RawValue.self), stride, .N,
                         ipivot,
                         .init(.init($0.baseAddress.unsafelyUnwrapped)), count) {
            case.zero:
                $1 = $0.count
            case let info:
                assert(info == 0)
            }
        }.prefix(count)
    }
    @inlinable
    func solve(nrhs: Int, value: (Int, Int) -> Complex128) -> Array<Array<Complex128>.SubSequence> {
        let matrix = Array<Complex128>(unsafeUninitializedCapacity: count * nrhs) { [count] in
            for (col, row) in product(0..<nrhs, 0..<count) {
                $0[col*count+row] = value(row, col)
            }
            switch getrs(count, nrhs,
                         memory.start.assumingMemoryBound(to: Complex128.RawValue.self), count, .N,
                         ipivot,
                         .init(.init($0.baseAddress.unsafelyUnwrapped)), count) {
            case.zero:
                $1 = $0.count
            case let info:
                assert(info == 0)
            }
        }
        return Swift.stride(from: matrix.startIndex, to: matrix.startIndex.advanced(by: nrhs * count), by: count).map {
            matrix[$0..<$0+count]
        }
    }
    @inlinable
    func solve(nrhs: Int,
               b: UnsafePointer<Complex128>, ld: Optional<Int> = .none) throws -> Array<Complex128> {
        try.init(unsafeUninitializedCapacity: count * nrhs) {
            vDSP_mmovD(.init(.init(b)),
                       .init(.init($0.baseAddress.unsafelyUnwrapped)),
                       2 * .init(count), .init(nrhs),
                       2 * .init(ld ?? count), 2 * .init(count))
            switch getrs($0.count, nrhs,
                         memory.start.assumingMemoryBound(to: Complex128.RawValue.self), stride, .N,
                         ipivot,
                         .init(.init($0.baseAddress.unsafelyUnwrapped)), count) {
            case.zero:
                $1 = $0.count
            case let info:
                throw (0 < info ? .singularMatrix(at: info) : .invalidArgument(at: -info)) as Error
            }
        }
    }
}
extension Solver.LU {
    @inlinable
    func solve(nrhs: Int = 1,
               B: UnsafePointer<Complex128>, ld ldB: Optional<Int> = .none,
               X: UnsafeMutablePointer<Complex128>, ld ldX: Optional<Int> = .none) throws {
        if B != X {
            B.withMemoryRebound(to: Float64.self, capacity: 2 * (ldB ?? count) * nrhs) { bPtr in
                X.withMemoryRebound(to: Float64.self, capacity: 2 * (ldX ?? count) * nrhs) { xPtr in
                    vDSP_mmovD(bPtr, xPtr,
                               2 * .init(count), .init(nrhs),
                               2 * .init(ldB ?? count), 2 * .init(ldX ?? count))
                }
            }
        } else {
            assert(ldB ?? count == ldX ?? count)
        }
        let info = X.withMemoryRebound(to: Complex128.RawValue.self, capacity: (ldX ?? count) * nrhs) { xPtr in
            getrs(count, nrhs,
                  memory.start.assumingMemoryBound(to: Complex128.RawValue.self), stride, .N,
                  ipivot,
                  xPtr, ldX ?? count)
        }
        switch info {
        case.zero:
            break
        default:
            throw (0 < info ? .singularMatrix(at: info) : .invalidArgument(at: -info)) as Error
        }
    }
}
extension Solver.LU {
    @inlinable
    func multiply(nrhs: Int = 1, // from side: side_t = .L
                  X: UnsafePointer<Complex128>, ld ldX: Optional<Int> = .none,
                  Y: UnsafeMutablePointer<Complex128>, ld ldY: Optional<Int> = .none) {
        switch nrhs {
        case 1:
            if X != Y {
                copy(count,
                     X.pointer(to: \.rawValue).unsafelyUnwrapped, ldX ?? 1,
                     .init(mutating: Y.pointer(to: \.rawValue).unsafelyUnwrapped), ldY ?? 1)
            } else {
                assert(ldX ?? 1 == ldY ?? 1)
            }
            trmv(count,
                 memory.start.assumingMemoryBound(to: Complex128.RawValue.self), stride, .N, .U, .N,
                 .init(mutating: Y.pointer(to: \.rawValue).unsafelyUnwrapped), ldY ?? 1)
            trmv(count,
                 memory.start.assumingMemoryBound(to: Complex128.RawValue.self), stride, .N, .L, .U,
                 .init(mutating: Y.pointer(to: \.rawValue).unsafelyUnwrapped), ldY ?? 1)
            laswp(1,
                  UnsafeMutablePointer<Complex128.RawValue>(.init(Y)), ldY ?? 1,
                  1, count,
                  ipivot, -1)
        default:
            if X != Y {
                vDSP_mmovD(.init(.init(X)), .init(.init(Y)),
                           2 * .init(count), .init(nrhs),
                           2 * .init(ldX ?? count), 2 * .init(ldY ?? count))
            } else {
                assert(ldX ?? count == ldY ?? count)
            }
            trmm(count, nrhs,
                 Complex128.RawValue(.init(r: 1, i: 0)),
                 memory.start.assumingMemoryBound(to: Complex128.RawValue.self), stride, .N, .U, .N, .L,
                 .init(.init(Y)), ldY ?? count)
            trmm(count, nrhs,
                 Complex128.RawValue(.init(r: 1, i: 0)),
                 memory.start.assumingMemoryBound(to: Complex128.RawValue.self), stride, .N, .L, .U, .L,
                 .init(.init(Y)), ldY ?? count)
            laswp(nrhs,
                  UnsafeMutablePointer<Complex128.RawValue>(.init(Y)), ldY ?? 1,
                  1, count,
                  ipivot, -1)
        }
    }
}

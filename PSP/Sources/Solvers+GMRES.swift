//
//  Solvers+GMRES.swift
//  MUTE
//
//  Created by Kota on 6/8/26.
//
import Auxiliary
import Accelerate
import func simd.reduce_min
import typealias Numerics.Complex128
import typealias BLAS.op_t
import func BLAS.gemm
extension Solver {
    @usableFromInline
    struct GMRES: Sendable {
        @usableFromInline let method: SparseIterativeMethod
        @usableFromInline let count: Int
        @usableFromInline let multiply: @Sendable (Bool, CBLAS_TRANSPOSE, DenseMatrix_Complex_Double, DenseMatrix_Complex_Double) -> Void
    }

    @usableFromInline
    final class SparseGMRESPreconditionerHolder: @unchecked Sendable {
        @usableFromInline let colStartMem: Autorelease.Memory
        @usableFromInline let rowIndexMem: Autorelease.Memory
        @usableFromInline let valMem: Autorelease.Memory
        @usableFromInline let preconditioner: SparseOpaquePreconditioner_Complex_Double

        @usableFromInline
        init(rowCount: Int, colStart: [Int], rowIndex: [Int32], valArray: [Complex128]) {
            let csMem = Autorelease.Memory(repeating: 0 as Int, count: max(1, colStart.count))
            let riMem = Autorelease.Memory(repeating: 0 as Int32, count: max(1, rowIndex.count))
            let vlMem = Autorelease.Memory(repeating: Complex128.zero, count: max(1, valArray.count))
            let csPtr = csMem.assumingMemoryBound(to: Int.self)
            let riPtr = riMem.assumingMemoryBound(to: Int32.self)
            for (i, v) in colStart.enumerated() { csPtr[i] = v }
            for (i, v) in rowIndex.enumerated() { riPtr[i] = v }
            if !valArray.isEmpty {
                valArray.withUnsafeBytes { raw in
                    _ = Darwin.memcpy(vlMem.start, raw.baseAddress!, raw.count)
                }
            }
            self.colStartMem = csMem
            self.rowIndexMem = riMem
            self.valMem = vlMem
            let mat = SparseMatrix_Complex_Double(
                structure: SparseMatrixStructureComplex(
                    rowCount: Int32(rowCount),
                    columnCount: Int32(rowCount),
                    columnStarts: csPtr,
                    rowIndices: riPtr,
                    attributes: SparseAttributesComplex_t(),
                    blockSize: 1
                ),
                data: OpaquePointer(vlMem.start)
            )
            self.preconditioner = SparseCreatePreconditioner(SparsePreconditionerDiagScaling, mat)
        }

        deinit {
            SparseCleanup(preconditioner)
        }
    }

    @usableFromInline
    struct SparseGMRES: Sendable {
        @usableFromInline let method: SparseIterativeMethod
        @usableFromInline let holder: SparseGMRESPreconditionerHolder
        @usableFromInline var preconditioner: SparseOpaquePreconditioner_Complex_Double { holder.preconditioner }
        @usableFromInline let colStart: Array<Int>
        @usableFromInline let rowIndex: Array<Int32>
        @usableFromInline let valArray: Array<Complex128>
    }
}

@usableFromInline
@inline(__always)
func _cblasToBLASOp(_ t: CBLAS_TRANSPOSE) -> op_t {
    switch t {
    case CblasTrans: return .T
    case CblasConjTrans: return .H
    default: return .N
    }
}
extension Solver.GMRES {
    @usableFromInline
    enum Error: Swift.Error {
        case maxIterations
        case internalError
        case illConditioned
        case parameterError
    }
}
extension Solver.GMRES {
    @inlinable
    init(count: Int, working on: Optional<URL> = .none, ld: Optional<Int> = .none, matrix: (UnsafeMutableBufferPointer<Complex128>, Int) -> Void) throws {
        let stride = ld ?? count
        let memory = switch on.flatMap(\.path) {
        case.some(let path):
            try.init(rw: path, minimum: count * stride * MemoryLayout<Complex128>.stride, release: !FileManager.default.fileExists(atPath: path))
        case.none:
            .init(repeating: 0 as Complex128, count: count * stride)
        } as Autorelease.Memory
        memory.withUnsafeMutableBytes { [stride] in
            matrix($0.assumingMemoryBound(to: Complex128.self), stride)
        }
        method = SparseGMRES()
        self.count = count
        self.multiply = { accumulate, transA, X, Y in
            let opA = _cblasToBLASOp(transA)
            let opB = _cblasToBLASOp(X.transpose)
            switch Y.transpose {
            case CblasNoTrans:
                mm(m: count, n: Int(Y.columnCount), k: count,
                   α: 1,
                   A: memory.start.assumingMemoryBound(to: Complex128.self), ld: stride, op: opA,
                   B: .init(X.data), ld: Int(X.columnStride), op: opB,
                   β: accumulate ? 1 : 0,
                   C: .init(Y.data), ld: Int(Y.columnStride))
            default:
                let opAT: op_t = (opA == .N) ? .T : .N
                let opBT: op_t = (opB == .N) ? .T : .N
                mm(m: Int(Y.columnCount), n: count, k: count,
                   α: 1,
                   A: .init(X.data), ld: Int(X.columnStride), op: opBT,
                   B: memory.start.assumingMemoryBound(to: Complex128.self), ld: stride, op: opAT,
                   β: accumulate ? 1 : 0,
                   C: .init(Y.data), ld: Int(Y.columnStride))
            }
        }
    }
}
extension Solver.GMRES {
    //(Bool, CBLAS_TRANSPOSE, DenseMatrix_Complex_Double, DenseMatrix_Complex_Double) -> Void
    @inlinable
    init(count size: Int, subspace krylov: @escaping @Sendable (CBLAS_TRANSPOSE, CBLAS_TRANSPOSE,
                                                      Int,
                                                      Complex128,
                                                      UnsafePointer<Complex128>, Int,
                                                      Complex128,
                                                      UnsafeMutablePointer<Complex128>, Int) -> Void) {
        method = SparseGMRES()
        count = size
        self.multiply = { accumulate, transA, X, Y in
            let α: Complex128 = 1.0
            let β: Complex128 = accumulate ? 1.0 : 0.0
            let nrhs = Int(Y.transpose == CblasNoTrans ? Y.columnCount : Y.rowCount)
            krylov(
                transA,
                X.transpose,
                nrhs,
                α,
                .init(X.data), Int(X.columnStride),
                β,
                .init(Y.data), Int(Y.columnStride)
            )
        }
    }
    @inlinable // Col-Major
    init(count size: Int, matrix dense: Array<Complex128>, ld: Optional<Int> = .none) {
        method = SparseGMRES()
        count = size
        self.multiply = { [count, dense, ld] accumulate, transA, X, Y in
            let α: Complex128 = 1.0
            let β: Complex128 = accumulate ? 1.0 : 0.0
            let ldA = ld ?? count
            let opA = _cblasToBLASOp(transA)
            let opB = _cblasToBLASOp(X.transpose)
            switch Y.transpose {
            case CblasNoTrans:
                gemm(count, Int(Y.columnCount), count,
                     α.rawValue,
                     dense.withUnsafeBufferPointer(\.baseAddress).flatMap { $0.pointer(to: \.rawValue) }.unsafelyUnwrapped, ldA, opA,
                     .init(X.data), Int(X.columnStride), opB,
                     β.rawValue,
                     .init(Y.data), Int(Y.columnStride))
            default:
                let opAT: op_t = (opA == .N) ? .T : .N
                let opBT: op_t = (opB == .N) ? .T : .N
                gemm(Int(Y.rowCount), count, count,
                     α.rawValue,
                     .init(X.data), Int(X.columnStride), opBT,
                     dense.withUnsafeBufferPointer(\.baseAddress).flatMap { $0.pointer(to: \.rawValue) }.unsafelyUnwrapped, ldA, opAT,
                     β.rawValue,
                     .init(Y.data), Int(Y.columnStride))
            }
        }
    }
}
extension Solver.GMRES {
    @inlinable
    init(matrix lil: some Collection<some Sequence<(Int, Complex128)>>) {
        let (colStart, rowIndex, valArray) = lil.reduce(into: (Array<Int>(arrayLiteral: 0), Array<Int32>(), Array<Complex128>())) {
            for (row, val) in $1 where val != .zero {
                $0.1.append(.init(row))
                $0.2.append(val)
            }
            $0.0.append($0.1.count)
        }
        method = SparseGMRES()
        count = lil.count
        self.multiply = { [colStart, rowIndex, valArray, count] in
            let attributes = switch $1 {
            case CblasNoTrans:
                    .init(transpose: false, triangle: .init(0), kind: SparseOrdinary, conjugate_transpose: false, _reserved: 0, _allocatedBySparse: false)
            case CblasTrans:
                    .init(transpose: true, triangle: .init(0), kind: SparseOrdinary, conjugate_transpose: false, _reserved: 0, _allocatedBySparse: false)
            case CblasConjTrans:
                    .init(transpose: true, triangle: .init(0), kind: SparseOrdinary, conjugate_transpose: true, _reserved: 0, _allocatedBySparse: false)
            default:
                    .init()
            } as SparseAttributesComplex_t
            switch $0 {
            case true:
                SparseMultiplyAdd(.init(structure: .init(rows: count, cols: count, colStart: colStart, rowIndex: rowIndex, attributes: attributes),
                                        data: valArray),
                                  $2,
                                  $3)
            case false:
                SparseMultiply(.init(structure: .init(rows: count, cols: count, colStart: colStart, rowIndex: rowIndex, attributes: attributes),
                                     data: valArray),
                               $2,
                               $3)
            }
        }
    }
    @inlinable
    init(count: Int, matrix sparse: Dictionary<SIMD2<Int>, Complex128>) {
        self.init(matrix: sparse.reduce(into: Array<Dictionary<Int, Complex128>>(repeating: .init(), count: count)) {
            $0[$1.key.y].updateValue($1.value, forKey: $1.key.x)
        }.lazy.map { $0.map(\.self) })
    }
}
extension Solver.GMRES: Solver.`Protocol` {
    @inlinable
    func solve(nrhs: Int = 1,
               B: UnsafePointer<Complex128>, ld ldB: Optional<Int> = .none,
               X: UnsafeMutablePointer<Complex128>, ld ldX: Optional<Int> = .none) throws {
        switch nrhs {
        case 1:
            let B = switch ldB {
            case.none,.some(1):
                    .init(rows: count, cols: 1, attributes: .init(), data: B, leading: count)
            case.some(let leading):
                    .init(rows: count, cols: 1, attributes: .init(), data: B, leading: leading).transposed
            } as DenseMatrix_Complex_Double
            let X = switch ldX {
            case.none,.some(1):
                    .init(rows: count, cols: 1, attributes: .init(), data: X, leading: count)
            case.some(let leading):
                    .init(rows: count, cols: 1, attributes: .init(), data: X, leading: leading).transposed
            } as DenseMatrix_Complex_Double
            switch SparseSolve(method, multiply, B, X) {
            case SparseIterativeConverged:
                break
            case SparseIterativeMaxIterations:
                throw Error.maxIterations
            case SparseIterativeInternalError:
                throw Error.internalError
            case SparseIterativeIllConditioned:
                throw Error.illConditioned
            case SparseIterativeParameterError:
                throw Error.parameterError
            default:
                assertionFailure()
            }
        default:
            switch SparseSolve(method,
                               multiply,
                               .init(rows: count, cols: nrhs, attributes: .init(), data: B, leading: ldB ?? count),
                               .init(rows: count, cols: nrhs, attributes: .init(), data: X, leading: ldX ?? count)) {
            case SparseIterativeConverged:
                break
            case SparseIterativeMaxIterations:
                throw Error.maxIterations
            case SparseIterativeInternalError:
                throw Error.internalError
            case SparseIterativeIllConditioned:
                throw Error.illConditioned
            case SparseIterativeParameterError:
                throw Error.parameterError
            default:
                assertionFailure()
            }
        }
    }
}
extension Solver.GMRES {
    @inlinable
    func multiply(nrhs: Int = 1,
                  X: UnsafePointer<Complex128>, ld ldX: Optional<Int> = .none,
                  Y: UnsafeMutablePointer<Complex128>, ld ldY: Optional<Int> = .none) {
        switch nrhs {
        case 1:
            let X = switch ldX {
            case.none,.some(1):
                    .init(rows: count, cols: nrhs, attributes: .init(), data: X, leading: count)
            case.some(let ldx):
                    .init(rows: nrhs, cols: count, attributes: .init(), data: X, leading: ldx).transposed
            } as DenseMatrix_Complex_Double
            let Y = switch ldY {
            case.none,.some(1):
                    .init(rows: count, cols: nrhs, attributes: .init(), data: Y, leading: count)
            case.some(let ldy):
                    .init(rows: nrhs, cols: count, attributes: .init(), data: Y, leading: ldy).transposed
            } as DenseMatrix_Complex_Double
            multiply(false, CblasNoTrans, X, Y)
        default:
            multiply(false, CblasNoTrans,
                     .init(rows: count, cols: nrhs, attributes: .init(), data: X, leading: ldX ?? count),
                     .init(rows: count, cols: nrhs, attributes: .init(), data: Y, leading: ldY ?? count))
        }
    }
}
extension Solver.SparseGMRES {
    @inlinable//column-major
    init(count: Int, lil: some Sequence<some Sequence<(some BinaryInteger, Complex128)>>) {
        (colStart, rowIndex, valArray) = lil.enumerated().reduce(into: ([0], [], [])) {
            for (row, val) in $1.element where val != .zero {
                $0.1.append(.init(row))
                $0.2.append(val)
            }
            $0.0.append($0.1.count)
        }
        precondition(count + 1 == colStart.count)
        method = SparseGMRES()
        holder = Solver.SparseGMRESPreconditionerHolder(
            rowCount: count,
            colStart: colStart,
            rowIndex: rowIndex,
            valArray: valArray
        )
    }
    @inlinable
    init(count: Int, system: Dictionary<SIMD2<Int>, Complex128>) {
        self.init(count: count, lil: system.reduce(into: Array<Dictionary<Int, Complex128>>(repeating: .init(), count: count)) {
            $0[$1.key.y].updateValue($1.value, forKey: $1.key.x)
        }.map { $0.lazy.map(\.self) })
    }
    @inlinable
    init(count: Int, system: some Sequence<(SIMD2<Int>, Complex128)>) {
        self.init(count: count, system: .init(uniqueKeysWithValues: system))
    }
}
extension Solver.SparseGMRES {
    @inlinable
    var count: Int {
        colStart.count - 1
    }
}

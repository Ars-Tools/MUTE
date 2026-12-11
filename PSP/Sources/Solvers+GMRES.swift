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
    struct SparseGMRES {
        @usableFromInline let method: SparseIterativeMethod
        @usableFromInline let preconditioner: SparseOpaquePreconditioner_Complex_Double
        @usableFromInline let colStart: Array<Int>
        @usableFromInline let rowIndex: Array<Int32>
        @usableFromInline let valArray: Array<Complex128>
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
        multiply = {
            switch $2.transpose {
            case CblasNoTrans:
                let opA = switch $1 {
                case CblasNoTrans:
                        .N
                case CblasTrans:
                        .T
                case CblasConjTrans:
                        .H
                default:
                    fatalError()
                } as op_t
                let opB = switch $2.transpose {
                case CblasNoTrans:
                        .N
                case CblasTrans:
                        .T
                case CblasConjTrans:
                        .H
                default:
                    fatalError()
                } as op_t
                precondition($2.transpose == CblasNoTrans)
                mm(m: count, n: .init($2.columnCount), k: count,
                   α: 1,
                   A: memory.start.assumingMemoryBound(to: Complex128.self), ld: stride, op: opA,
                   B: .init($2.data), ld: .init($2.columnStride), op: opB,
                   β: $0 ? 1 : 0,
                   C: .init($3.data), ld: .init($3.columnStride))
            case CblasTrans:
                fatalError()
            case CblasConjTrans:
                fatalError()
            default:
                fatalError()
            }
        }
    }
}
extension Solver.GMRES {
    //(Bool, CBLAS_TRANSPOSE, DenseMatrix_Complex_Double, DenseMatrix_Complex_Double) -> Void
    @inlinable
    init(count size: Int, subspace krylov: @escaping (CBLAS_TRANSPOSE, CBLAS_TRANSPOSE,
                                                      Int,
                                                      Complex128,
                                                      UnsafePointer<Complex128>, Int,
                                                      Complex128,
                                                      UnsafeMutablePointer<Complex128>, Int) -> Void) {
        method = SparseGMRES()
        count = size
        multiply = { [count] in
            let α = 1.0 as Complex128
            let β = ( $0 ? 1.0 : 0.0 ) as Complex128
            _ = $3
            fatalError()
        }
    }
    @inlinable // Col-Major
    init(count size: Int, matrix dense: Array<Complex128>, ld: Optional<Int> = .none) {
        method = SparseGMRES()
        count = size
        multiply = { [count, dense, ld] in
            let α = 1.0 as Complex128
            let β = switch $0 {
            case true:
                1.0
            case false:
                0.0
            } as Complex128
            let ldA = ld ?? count
            switch $3.transpose {
            case CblasNoTrans:
                let opA = switch $1 {
                case CblasNoTrans:
                        .N
                case CblasTrans:
                        .T
                default:
                    fatalError()
                } as op_t
                let opB = switch $3.transpose {
                case CblasNoTrans:
                        .N
                case CblasTrans:
                        .T
                default:
                    fatalError()
                } as op_t
                gemm(count, .init($3.columnCount), count,
                     α.rawValue,
                     dense.withUnsafeBufferPointer(\.baseAddress).flatMap { $0.pointer(to: \.rawValue) }.unsafelyUnwrapped, ldA, opA,
                     .init($2.data), .init($2.columnStride), opB,
                     β.rawValue,
                     .init($3.data), .init($3.columnStride))
            case CblasTrans:
                let opA = switch $1 {
                case CblasNoTrans:
                        .T
                case CblasTrans:
                        .N
                default:
                    fatalError()
                } as op_t
                let opB = switch $3.transpose {
                case CblasNoTrans:
                        .T
                case CblasTrans:
                        .N
                default:
                    fatalError()
                } as op_t
                
                gemm(count, .init($3.rowCount), count,
                     α.rawValue,
                     .init($2.data), .init($2.columnStride), opB,
                     dense.withUnsafeBufferPointer(\.baseAddress).flatMap { $0.pointer(to: \.rawValue) }.unsafelyUnwrapped, ldA, opA,
                     β.rawValue,
                     .init($3.data), .init($3.columnStride))
            default:
                assertionFailure()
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
        multiply = { [colStart, rowIndex, valArray, count] in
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
        preconditioner = SparseCreatePreconditioner(SparsePreconditionerDiagScaling,
                                                    .init(structure: .init(rowCount: .init(count),
                                                                           columnCount: .init(count),
                                                                           columnStarts: .init(mutating: colStart),
                                                                           rowIndices: .init(mutating: rowIndex),
                                                                           attributes: .init(),
                                                                           blockSize: 1),
                                                          data: .init(valArray)))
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

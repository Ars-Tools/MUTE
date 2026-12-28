//
//  Solvers+LDLT.swift
//  MUTE
//
//  Created by Kota on 6/12/26.
//
import BLAS
import LAPACK
import Numerics
import AltVec
import Auxiliary
import simd
extension Solver {
    @usableFromInline
    final class LDLT: @unchecked Sendable {
//        @usableFromInline let colStart: Array<Int>
//        @usableFromInline let rowIndex: Array<Int32>
//        @usableFromInline let valArray: Array<Complex128>
        @usableFromInline let factor: SparseOpaqueFactorization_Complex_Double
        @usableFromInline
        init(factor: SparseOpaqueFactorization_Complex_Double) {
            self.factor = factor
        }
        @inlinable
        convenience init(matrix: SparseMatrix_Complex_Double) {
            self.init(factor: SparseFactor(SparseFactorizationLDLTTPP, matrix))
        }
        @inlinable
        deinit {
            SparseCleanup(factor)
        }
    }
}
extension Solver.LDLT {
    @inlinable
    convenience init(matrix lil: some Collection<some Sequence<(some BinaryInteger, Complex128)>>) {
        let (colStart, rowIndex, valArray) = lil.reduce(into: ([0], [], [])) {
            for (row, val) in $1.sorted(using: KeyPathComparator(\.0)) where .init(row) < $0.0.count {
                $0.1.append(.init(row))
                $0.2.append(val)
            }
            $0.0.append($0.1.count)
        } as (Array<Int>, Array<Int32>, Array<Complex128>)
        let fac = colStart.withUnsafeBufferPointer { cs in
            rowIndex.withUnsafeBufferPointer { ri in
                valArray.withUnsafeBufferPointer { va in
                    SparseFactor(
                        SparseFactorizationLDLTTPP,
                        .init(structure: .init(rows: colStart.count &- 1,
                                               cols: colStart.count &- 1,
                                               colStart: cs.baseAddress.unsafelyUnwrapped,
                                               rowIndex: ri.baseAddress.unsafelyUnwrapped,
                                               attributes: .init(transpose: false, triangle: SparseUpperTriangle, kind: SparseHermitian, conjugate_transpose: false, _reserved: 0, _allocatedBySparse: false)),
                              data: va.baseAddress.unsafelyUnwrapped)
                    )
                }
            }
        }
        self.init(factor: fac)
    }
    @inlinable
    convenience init(count: Int, matrix: some Sequence<(SIMD2<some BinaryInteger>, Complex128)>) {
        self.init(matrix: matrix.reduce(into: Array<Array<(Int, Complex128)>>(repeating: .init(), count: count)) {
            $0[.init($1.0.y)].append((.init($1.0.x), $1.1))
        })
    }
    @_disfavoredOverload
    @inlinable
    convenience init(count: Int, coo matrix: some Sequence<(SIMD2<some BinaryInteger>, Complex128)>) {
        let (row, col, val) = matrix.lazy.filter { $0.0.y <= $0.0.x }.reduce(into: ([], [], [])) {
            $0.0.append(.init($1.0.x))
            $0.1.append(.init($1.0.y))
            $0.2.append(.init($1.1))
        } as (Array<Int32>, Array<Int32>, Array<Complex128>)
        let matrix = row.withUnsafeBufferPointer { rBuf in
            col.withUnsafeBufferPointer { cBuf in
                val.withUnsafeBufferPointer { vBuf in
                    SparseConvertFromCoordinate(.init(count),
                                                .init(count),
                                                vBuf.count,
                                                1,
                                                .init(transpose: false, triangle: SparseLowerTriangle, kind: SparseHermitian, conjugate_transpose: false, _reserved: 0, _allocatedBySparse: false),
                                                rBuf.baseAddress.unsafelyUnwrapped,
                                                cBuf.baseAddress.unsafelyUnwrapped,
                                                .init(vBuf.baseAddress.unsafelyUnwrapped))
                }
            }
        } as SparseMatrix_Complex_Double
        defer {
            SparseCleanup(matrix)
        }
        self.init(matrix: matrix)
    }
    @inlinable
    convenience init(count: Int, matrix: Dictionary<SIMD2<some BinaryInteger>, Complex128>) {
        self.init(count: count, matrix: matrix.lazy.map(\.self))
    }
}
extension Solver.LDLT: Solver.`Protocol` {
    @inlinable
    var count: Int {
        .init(min(factor.symbolicFactorization.rowCount, factor.symbolicFactorization.columnCount))
    }
    @inlinable
    func solve(nrhs: Int = 1,
               B: UnsafePointer<Complex128>, ld ldB: Optional<Int> = .none,
               X: UnsafeMutablePointer<Complex128>, ld ldX: Optional<Int> = .none) throws {
        withUnsafeTemporaryAllocation(byteCount: nrhs * factor.solveWorkspaceRequiredPerRHS + factor.solveWorkspaceRequiredStatic, alignment: MemoryLayout<Complex128>.alignment) {
            switch nrhs {
            case 1:
                let B = switch ldB {
                case.none,.some(1):
                        .init(rows: count, cols: 1, attributes: .init(), data: B, leading: count)
                case.some(let ldb):
                        .init(rows: 1, cols: count, attributes: .init(), data: B, leading: ldb).transposed
                } as DenseMatrix_Complex_Double
                let X = switch ldX {
                case.none,.some(1):
                        .init(rows: count, cols: 1, attributes: .init(), data: X, leading: count)
                case.some(let ldx):
                        .init(rows: 1, cols: count, attributes: .init(), data: X, leading: ldx).transposed
                } as DenseMatrix_Complex_Double
                SparseSolve(factor, B, X, $0.baseAddress.unsafelyUnwrapped)
            default:
                SparseSolve(factor,
                            .init(rows: count, cols: nrhs, attributes: .init(), data: B, leading: ldB ?? count),
                            .init(rows: count, cols: nrhs, attributes: .init(), data: X, leading: ldX ?? count),
                            $0.baseAddress.unsafelyUnwrapped)
            }
        }
    }
    @inlinable
    func multiply(nrhs: Int = 1,
                  X: UnsafePointer<Complex128>, ld ldX: Optional<Int> = .none,
                  Y: UnsafeMutablePointer<Complex128>, ld ldY: Optional<Int> = .none) {
        if X != Y {
            vDSP_mmovD(.init(.init(X)), .init(.init(Y)),
                       2 * .init(count), .init(nrhs),
                       2 * .init(ldX ?? count), 2 * .init(ldY ?? count))
        } else {
            assert(ldX ?? count == ldY ?? count)
        }
        let s = SparseCreateSubfactor(SparseSubfactorS, factor)
        let p = SparseCreateSubfactor(SparseSubfactorP, factor)
        let l = SparseCreateSubfactor(SparseSubfactorL, factor)
        let d = SparseCreateSubfactor(SparseSubfactorD, factor)
        let lt = SparseGetTranspose(l)
        let pt = SparseGetTranspose(p)
        defer {
            SparseCleanup(pt)
            SparseCleanup(lt)
            SparseCleanup(d)
            SparseCleanup(l)
            SparseCleanup(p)
            SparseCleanup(s)
        }
        let matrix = DenseMatrix_Complex_Double(rows: count, cols: nrhs, attributes: .init(), data: Y, leading: ldY ?? count)
        func workspaceByteCount(_ subfactor: SparseOpaqueSubfactor_Complex_Double) -> Int {
            subfactor.workspaceRequiredStatic + nrhs * subfactor.workspaceRequiredPerRHS * 2
        }
        let workspaceByteCount = max(
            max(workspaceByteCount(s), workspaceByteCount(p)),
            max(max(workspaceByteCount(l), workspaceByteCount(lt)),
                max(workspaceByteCount(d), workspaceByteCount(pt)))
        )
        withUnsafeTemporaryAllocation(byteCount: max(workspaceByteCount, 16), alignment: 16) {
            let workspace = $0.baseAddress.unsafelyUnwrapped
            SparseSolve(s, matrix, workspace)
            SparseMultiply(pt, matrix, workspace)
            SparseMultiply(lt, matrix, workspace)
            SparseMultiply(d, matrix, workspace)
            SparseMultiply(l, matrix, workspace)
            SparseMultiply(p, matrix, workspace)
            SparseSolve(s, matrix, workspace)
        }
    }
}
extension Solver.LDLT {
    @inlinable
    var inertia: (p: Int32, z: Int32, n: Int32) {
        withUnsafeTemporaryAllocation(of: Int32.self, capacity: 3) {
            let status = SparseGetInertia(factor,
                                          $0.baseAddress.unsafelyUnwrapped.advanced(by: 0),
                                          $0.baseAddress.unsafelyUnwrapped.advanced(by: 1),
                                          $0.baseAddress.unsafelyUnwrapped.advanced(by: 2))
            assert(status == .zero)
            return ($0[0], $0[1], $0[2])
        }
    }
}

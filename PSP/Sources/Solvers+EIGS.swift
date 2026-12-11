//
//  Solvers+EIGS.swift
//  MUTE
//
//  Created by Kota on 6/12/26.
//
import BLAS
import LAPACK
import Accelerate.vecLib.Sparse
import Accelerate.vecLib.Sparse_Solve
extension Solver {
    @usableFromInline
    enum Eigen {
        
    }
}
extension Solver.Eigen {
    @inlinable
    func eigs(A: SparseMatrix_Complex_Double, B: SparseMatrix_Complex_Double, c: Int = 1) {
        
    }
}

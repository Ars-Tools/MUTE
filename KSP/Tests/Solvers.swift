//
//  Solvers.swift
//  MUTE
//
//  Created by Kota on 6/16/26.
//
import Testing
import Numerics
import Accelerate
@testable import Acoustica
//@Suite
//struct SolverTestCases {
//    @Test
//    func lu() {
//        let solver = lu_solver_create(4, 4) {
//            for k in 0..<4 {
//                UnsafeMutablePointer<Complex128>($0)[k*$1+k] = .init(real: .init(k + 1), imag: .zero)
//            }
//        }
//        guard let solver else { fatalError() }
//        var x = Array<Complex128>(repeating: 1, count: 4)
//        lu_solver_solve(solver, 1,
//                 .init(x.withUnsafeBufferPointer(\.baseAddress.unsafelyUnwrapped)), 1,
//                 .init(x.withUnsafeMutableBufferPointer(\.baseAddress.unsafelyUnwrapped)), 1)
//        print(x)
//        lu_solver_multiply(solver, 1,
//                    .init(x.withUnsafeBufferPointer(\.baseAddress.unsafelyUnwrapped)), 1,
//                    .init(x.withUnsafeMutableBufferPointer(\.baseAddress.unsafelyUnwrapped)), 1)
//        print(x)
//    }
//}

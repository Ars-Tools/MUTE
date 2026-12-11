//
//  Extension+Sparse.swift
//  MUTE
//
//  Created by Kota on 6/29/26.
//
import Accelerate
import Numerics
extension SparseAttributesComplex_t {
    @inlinable@inline(__always)@_transparent
    var transposed: Self {
        .init(transpose: !transpose, triangle: triangle, kind: kind, conjugate_transpose: conjugate_transpose, _reserved: _reserved, _allocatedBySparse: _allocatedBySparse)
    }
}
extension SparseMatrixStructureComplex {
    @inlinable@inline(__always)@_transparent
    init(rows: some BinaryInteger, cols: some BinaryInteger, colStart: UnsafePointer<Int>, rowIndex: UnsafePointer<Int32>, attributes: SparseAttributesComplex_t = .init(), blockSize: UInt8 = 1) {
        self.init(rowCount: .init(rows), columnCount: .init(cols),
                  columnStarts: .init(mutating: colStart),
                  rowIndices: .init(mutating: rowIndex),
                  attributes: attributes,
                  blockSize: blockSize)
    }
}
extension SparseMatrix_Double {
    @inlinable@inline(__always)@_transparent
    init(structure: SparseMatrixStructure, data: UnsafePointer<Float64>) {
        self.init(structure: structure, data: .init(mutating: data))
    }
}
extension SparseMatrix_Complex_Double {
    @inlinable@inline(__always)@_transparent
    init(structure: SparseMatrixStructureComplex, data: UnsafePointer<Complex128>) {
        self.init(structure: structure, data: OpaquePointer(data))
    }
}
extension DenseVector_Double {
    @inlinable@inline(__always)@_transparent
    init(count: Int, data: UnsafePointer<Float64>) {
        self.init(count: Int32(count), data: .init(mutating: data))
    }
}
extension DenseVector_Complex_Double {
    @inlinable@inline(__always)@_transparent
    init(count: Int, data: UnsafePointer<Complex128>) {
        self.init(count: Int32(count), data: .init(.init(data)))
    }
}
extension DenseMatrix_Complex_Double {
    @inlinable@inline(__always)@_transparent
    init(rows: some BinaryInteger, cols: some BinaryInteger, attributes: SparseAttributesComplex_t, data: UnsafePointer<Complex128>, leading: some BinaryInteger) {
        self.init(rowCount: .init(rows), columnCount: .init(cols),
                  columnStride: .init(leading),
                  attributes: attributes,
                  data: .init(data))
    }
    @inlinable@inline(__always)@_transparent
    var transpose: CBLAS_TRANSPOSE {
        attributes.conjugate_transpose ? CblasConjTrans : attributes.transpose ? CblasTrans : CblasNoTrans
    }
    @inlinable@inline(__always)@_transparent
    var transposed: Self {
        .init(rowCount: columnCount, columnCount: rowCount, columnStride: columnStride, attributes: attributes.transposed, data: data)
    }
}

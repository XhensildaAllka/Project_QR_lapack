#ifndef MATRIX_HPP
#define MATRIX_HPP

#include <algorithm>
#include <cstdlib>
#include <cstddef>
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <cstdint>

#include "LinAlg.hpp"

// Dense row-major matrix: entry (i,j) is data[i * cols + j].
// The heavy operations (multiply, norms, dot products) are delegated to BLAS.
template <typename RTYPE, typename ITYPE>
class Matrix {
private:
    RTYPE* data;
    ITYPE rows;
    ITYPE cols;

    std::size_t numel() const { return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols); }

public:
    Matrix(ITYPE rows, ITYPE cols) : rows(rows), cols(cols) {
        data = static_cast<RTYPE*>(std::malloc(numel() * sizeof(RTYPE)));
    }

    ~Matrix() {
        if (data != nullptr) {
            std::free(data);
        }
    }

    ITYPE getRows() const { return rows; }
    ITYPE getCols() const { return cols; }

    // get/set a single entry (i,j)
    RTYPE get(ITYPE i, ITYPE j) const { return data[static_cast<std::size_t>(i) * cols + j]; }
    void  set(ITYPE i, ITYPE j, RTYPE value) { data[static_cast<std::size_t>(i) * cols + j] = value; }

    RTYPE* getData() const { return data; }

    // get a column vector as a new matrix (strided BLAS copy)
    Matrix<RTYPE, ITYPE> getColumn(ITYPE j) const {
        Matrix<RTYPE, ITYPE> column(rows, 1);
        //                 how many |        start |      jump |           destination | jump in destination
        linalg::copy(static_cast<int>(rows), data + j, static_cast<int>(cols), column.data, 1);
        return column;
    }

    // get a submatrix defined by row and column ranges (inclusive)
    Matrix<RTYPE, ITYPE> getSubmatrix(ITYPE rowStart, ITYPE rowEnd, ITYPE colStart, ITYPE colEnd) const {
        ITYPE subRows = rowEnd - rowStart + 1;
        ITYPE subCols = colEnd - colStart + 1;
        Matrix<RTYPE, ITYPE> submatrix(subRows, subCols);
        for (ITYPE i = 0; i < subRows; ++i) {
            const RTYPE* src = data + static_cast<std::size_t>(rowStart + i) * cols + colStart;
            std::copy(src, src + subCols, submatrix.data + static_cast<std::size_t>(i) * subCols);
        }
        return submatrix;
    }

    // stack two matrices vertically (row-major => two contiguous block copies)
    static Matrix<RTYPE, ITYPE> stackVertical(const Matrix<RTYPE, ITYPE>& A, const Matrix<RTYPE, ITYPE>& B) {
        if (A.getCols() != B.getCols()) {
            throw std::invalid_argument("Matrices must have the same number of columns to stack vertically.");
        }            

        Matrix<RTYPE, ITYPE> stacked(A.getRows() + B.getRows(), A.getCols());
        std::copy(A.data, A.data + A.numel(), stacked.data);
        std::copy(B.data, B.data + B.numel(), stacked.data + A.numel());
        return stacked;
    }

    // MATH PART
    // C = op(A) * op(B)  with op(X) = X or X^T  (BLAS gemm, no explicit transpose needed)
    static Matrix<RTYPE, ITYPE> multiply(const Matrix<RTYPE, ITYPE>& A, const Matrix<RTYPE, ITYPE>& B,
                                         bool transA, bool transB) {
        // x ? a : b means "if x is true use a, otherwise use b"
        ITYPE m  = transA ? A.getCols() : A.getRows();
        ITYPE kA = transA ? A.getRows() : A.getCols();
        ITYPE kB = transB ? B.getCols() : B.getRows();
        ITYPE n  = transB ? B.getRows() : B.getCols();
        if (kA != kB) {
            throw std::invalid_argument("Inner dimensions of op(A) and op(B) must match for multiplication.");
        }
        Matrix<RTYPE, ITYPE> C(m, n);
        if (m == 0 || n == 0) return C;
        if (kA == 0) { std::fill(C.data, C.data + C.numel(), RTYPE(0)); return C; }

        // alpha = 1 and beta = 0, so C = op(A)·op(B).
        linalg::gemm(transA, transB, static_cast<int>(m), static_cast<int>(n), static_cast<int>(kA),
                     RTYPE(1), A.data, static_cast<int>(A.cols), B.data, static_cast<int>(B.cols),
                     RTYPE(0), C.data, static_cast<int>(n));
        return C;
    }

    // C = A * B
    static Matrix<RTYPE, ITYPE> multiply(const Matrix<RTYPE, ITYPE>& A, const Matrix<RTYPE, ITYPE>& B) {
        if (A.getCols() != B.getRows()) {
            throw std::invalid_argument("Number of columns of A must match number of rows of B for multiplication.");
        }
        return multiply(A, B, false, false);
    }

    // element wise subtraction A - B   (copy A, then axpy with -1)
    static Matrix<RTYPE, ITYPE> subtract(const Matrix<RTYPE, ITYPE>& A, const Matrix<RTYPE, ITYPE>& B) {
        if (A.getRows() != B.getRows() || A.getCols() != B.getCols()) {
            throw std::invalid_argument("Matrices must be the same size for subtraction.");
        }
        Matrix<RTYPE, ITYPE> result(A);
        // result = A + (-1) * B
        // A.numel() because the matrices are stored in row-major order, so we can treat them as flat arrays for axpy.
        linalg::axpy(static_cast<int>(A.numel()), RTYPE(-1), B.data, 1, result.data, 1);
        return result;
    }

    // nxn identity matrix
    static Matrix<RTYPE, ITYPE> identity(ITYPE n) {
        Matrix<RTYPE, ITYPE> I = zeros(n, n);
        for (ITYPE i = 0; i < n; ++i) I.set(i, i, RTYPE(1));
        return I;
    }

    // m x n matrix of zeros
    static Matrix<RTYPE, ITYPE> zeros(ITYPE m, ITYPE n) {
        Matrix<RTYPE, ITYPE> Z(m, n);
        std::fill(Z.data, Z.data + Z.numel(), RTYPE(0));
        return Z;
    }

    // transpose (only needed for printing / tests: BLAS calls take a transpose flag instead)
    Matrix<RTYPE, ITYPE> transpose() const {
        Matrix<RTYPE, ITYPE> transposed(cols, rows);
        for (ITYPE i = 0; i < rows; ++i) {
            for (ITYPE j = 0; j < cols; ++j) {
                transposed.set(j, i, get(i, j));
            }
        }
        return transposed;
    }

    // 2-norm of column j from row startRow downward (strided BLAS nrm2, overflow-safe)
    RTYPE columnNorm(ITYPE j, ITYPE startRow) const {
        if (startRow >= rows) return RTYPE(0);
        return linalg::nrm2(static_cast<int>(rows - startRow),
                            data + static_cast<std::size_t>(startRow) * cols + j, static_cast<int>(cols));
    }

    // dot product of columns j1 and j2 from row startRow downward
    RTYPE dotProduct(ITYPE j1, ITYPE j2, ITYPE startRow) const {
        if (startRow >= rows) return RTYPE(0);
        const RTYPE* base = data + static_cast<std::size_t>(startRow) * cols;
        return linalg::dot(static_cast<int>(rows - startRow), base + j1, static_cast<int>(cols),
                           base + j2, static_cast<int>(cols));
    }

    // Utility functions
    void print() const {
        for (ITYPE i = 0; i < rows; ++i) {
            for (ITYPE j = 0; j < cols; ++j) {
                std::cout << get(i, j) << " ";
            }
            std::cout << std::endl;
        }
    }

    Matrix<RTYPE, ITYPE> copy() const { return Matrix<RTYPE, ITYPE>(*this); }

    // copy constructor: to avoid double free, we need to allocate a new buffer and copy the data
    Matrix(const Matrix<RTYPE, ITYPE>& other) : rows(other.rows), cols(other.cols) {
        data = static_cast<RTYPE*>(std::malloc(numel() * sizeof(RTYPE)));
        if (other.data != nullptr) std::copy(other.data, other.data + numel(), data);
    }

    // copy assignment
    Matrix<RTYPE, ITYPE>& operator=(const Matrix<RTYPE, ITYPE>& other) {
        if (this != &other) {
            if (numel() != other.numel()) {          // reuse the buffer when the size matches
                if (data != nullptr) std::free(data);
                data = static_cast<RTYPE*>(std::malloc(other.numel() * sizeof(RTYPE)));
            }
            rows = other.rows;
            cols = other.cols;
            if (other.data != nullptr) std::copy(other.data, other.data + numel(), data);
        }
        return *this;
    }

    // move constructor: steal other's buffer, leave other empty
    Matrix(Matrix<RTYPE, ITYPE>&& other) noexcept
        : data(other.data), rows(other.rows), cols(other.cols) {
        other.data = nullptr;
        other.rows = 0;
        other.cols = 0;
    }

    // move assignment: free our own buffer, steal other's, leave other empty
    Matrix<RTYPE, ITYPE>& operator=(Matrix<RTYPE, ITYPE>&& other) noexcept {
        if (this != &other) {
            if (data != nullptr) std::free(data);

            // PART 1: the new matrix TAKES other's memory
            data = other.data;
            rows = other.rows;
            cols = other.cols;

            // PART 2: other FORGETS that memory
            other.data = nullptr;
            other.rows = 0;
            other.cols = 0;
        }
        return *this;
    }
};
#endif

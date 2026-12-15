#include "HouseholderQR.hpp"
#include <algorithm>

// Householder QR of A (m x n) using LAPACK's ?geqrt.
//
//   A = Q [R; 0],   Q = I - Y T Y^T   (compact-WY form)
//
// ?geqrt does exactly what the hand-written loop did (reflector per column,
// beta = -sign(alpha) * ||x||, recurrence for T), but blocked and with BLAS-3
// kernels. With nb = b it returns ONE b x b upper-triangular T for all b
// reflectors, which is the T that the rest of the code (TSQR, TSQR-HR) expects.
template <typename RTYPE, typename ITYPE>
QRResult<RTYPE, ITYPE> householder_qr(const Matrix<RTYPE, ITYPE>& A) {
    const ITYPE m = A.getRows();
    const ITYPE n = A.getCols();
    if (m < n) {
        throw std::invalid_argument("householder_qr: the matrix must have at least as many rows as columns");
    }
    const ITYPE b = n; // it is applied in tall skiny matrixes, so number of columns should be less than number of rows

    QRResult<RTYPE, ITYPE> result(m, b);

    // W - working copy of the first b columns (for tall-skinny A, b == n: a plain copy), used in LAPACK
    // We create W as a copy of A because LAPACK's geqrt will overwrite it with the Householder vectors and R, and A is const in this function.
    Matrix<RTYPE, ITYPE> W = A.copy();
    result.T = Matrix<RTYPE, ITYPE>::zeros(b, b);
    if (b == 0) return result;

    // the factorisation: R in upper triangle of W, Householder vectors below it
    linalg::geqrt(static_cast<int>(m), static_cast<int>(b), static_cast<int>(b),
                  W.getData(), static_cast<int>(b), result.T.getData(), static_cast<int>(b));

    // unpack W into Y (unit lower trapezoidal) and R (upper triangular)
    RTYPE* w = W.getData();
    RTYPE* y = result.Y.getData();
    RTYPE* r = result.R.getData();
    for (ITYPE i = 0; i < m; ++i) {
        RTYPE* yrow = y + static_cast<std::size_t>(i) * b;
        const RTYPE* wrow = w + static_cast<std::size_t>(i) * b;
        const ITYPE d = std::min(i, b);                        // # entries strictly below the diagonal
        std::copy(wrow, wrow + d, yrow);                       // Householder vectors
        std::fill(yrow + d, yrow + b, RTYPE(0));
        if (i < b) {
            yrow[i] = RTYPE(1);                                // implicit unit diagonal
            RTYPE* rrow = r + static_cast<std::size_t>(i) * b;
            std::fill(rrow, rrow + i, RTYPE(0));
            std::copy(wrow + i, wrow + b, rrow + i);           // R
        }
    }
    return result;
}

// explicit instantiations
template QRResult<float,  uint32_t> householder_qr(const Matrix<float,  uint32_t>&);
template QRResult<double, uint32_t> householder_qr(const Matrix<double, uint32_t>&);
template QRResult<float,  uint64_t> householder_qr(const Matrix<float,  uint64_t>&);
template QRResult<double, uint64_t> householder_qr(const Matrix<double, uint64_t>&);

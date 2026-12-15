#include "TSQR_Q.hpp"
#include <cstdlib>
#include <utility>

namespace {

// X <- Q X = (I - Y T Y^T) X, applied in place with LAPACK's ?larfb
// (two gemm + one trmm inside, no explicit transpose and no temporaries).
// Y is m x b (unit lower trapezoidal), T is b x b upper triangular, X is m x c.
template <typename RTYPE, typename ITYPE>
void applyQInPlace(const Matrix<RTYPE, ITYPE>& Y,
                   const Matrix<RTYPE, ITYPE>& T,
                   Matrix<RTYPE, ITYPE>& X)
{
    const int m = static_cast<int>(Y.getRows());
    const int b = static_cast<int>(Y.getCols());
    const int c = static_cast<int>(X.getCols());
    linalg::larfb('L', 'N', m, c, b,
                  Y.getData(), b, T.getData(), b, X.getData(), c);
}

}  // end anonymous namespace


template <typename RTYPE, typename ITYPE>
Matrix<RTYPE, ITYPE> constructExplicitQ(
    const TSQRResult<RTYPE, ITYPE>& tsqrResult,
    const MPI_Utils<RTYPE, ITYPE>& mpi,
    ITYPE m_local, ITYPE b)
{
    int levels = mpi.numLevels();

    Matrix<RTYPE, ITYPE> Z = Matrix<RTYPE, ITYPE>::zeros(b, b);
    if (mpi.getRank() == 0) {
        Z = Matrix<RTYPE, ITYPE>::identity(b);
    }

    for (int k = levels; k >= 1; --k) {
        if (mpi.isReceiver(k)) {
            Matrix<RTYPE, ITYPE> result2b = Matrix<RTYPE, ITYPE>::stackVertical(Z, Matrix<RTYPE, ITYPE>::zeros(b, b));
            applyQInPlace(tsqrResult.Y_tree[k-1], tsqrResult.T_tree[k-1], result2b);

            Z = result2b.getSubmatrix(0, b-1, 0, b-1);
            Matrix<RTYPE, ITYPE> bottom = result2b.getSubmatrix(b, 2*b-1, 0, b-1);
            mpi.sendMatrix(bottom, mpi.getPartner(k));
        }
        else if (mpi.isSender(k)) {
            Z = Matrix<RTYPE, ITYPE>(b, b);
            mpi.recvMatrix(Z, mpi.getPartner(k));
        }
    }

    Matrix<RTYPE, ITYPE> Q = Matrix<RTYPE, ITYPE>::stackVertical(Z, Matrix<RTYPE, ITYPE>::zeros(m_local - b, b));
    applyQInPlace(tsqrResult.Y_local, tsqrResult.T_local, Q);
    return Q;
}

// ExplicitQRResult is a struct that contains the explicit Q matrix and the R matrix from the QR factorization.
template <typename RTYPE, typename ITYPE>
ExplicitQRResult<RTYPE, ITYPE> tsqr_q(
    const Matrix<RTYPE, ITYPE>& A_local,
    const MPI_Utils<RTYPE, ITYPE>& mpi)
{
    ITYPE m_local = A_local.getRows();
    ITYPE b = A_local.getCols();

    TSQRResult<RTYPE, ITYPE> tsqrResult = tsqr(A_local, mpi);
    Matrix<RTYPE, ITYPE> Q = constructExplicitQ(tsqrResult, mpi, m_local, b);

    ExplicitQRResult<RTYPE, ITYPE> result{std::move(Q), std::move(tsqrResult.R)};
    return result;
}


// explicit instantiations
template Matrix<float,  uint32_t> constructExplicitQ(const TSQRResult<float,  uint32_t>&, const MPI_Utils<float,  uint32_t>&, uint32_t, uint32_t);
template Matrix<double, uint32_t> constructExplicitQ(const TSQRResult<double, uint32_t>&, const MPI_Utils<double, uint32_t>&, uint32_t, uint32_t);
template Matrix<float,  uint64_t> constructExplicitQ(const TSQRResult<float,  uint64_t>&, const MPI_Utils<float,  uint64_t>&, uint64_t, uint64_t);
template Matrix<double, uint64_t> constructExplicitQ(const TSQRResult<double, uint64_t>&, const MPI_Utils<double, uint64_t>&, uint64_t, uint64_t);

template ExplicitQRResult<float,  uint32_t> tsqr_q(const Matrix<float,  uint32_t>&, const MPI_Utils<float,  uint32_t>&);
template ExplicitQRResult<double, uint32_t> tsqr_q(const Matrix<double, uint32_t>&, const MPI_Utils<double, uint32_t>&);
template ExplicitQRResult<float,  uint64_t> tsqr_q(const Matrix<float,  uint64_t>&, const MPI_Utils<float,  uint64_t>&);
template ExplicitQRResult<double, uint64_t> tsqr_q(const Matrix<double, uint64_t>&, const MPI_Utils<double, uint64_t>&);
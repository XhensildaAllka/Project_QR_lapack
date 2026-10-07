#include "TSQR_HR.hpp"
#include "TSQR_Q.hpp"
#include <algorithm>
#include <utility>
#include <vector>

namespace {

// Algorithm 5 (Modified-LU) on the b x b top block of the global Q, using
// LAPACK's ?laorhr_col_getrfnp:   Q_top - S = Y_top * U,   S = diag(s),
// s_i = -sign(Q_top(i,i)) (sign(0) = +1), exactly as in the hand-written version.
// LAPACK works column-major, so we transpose into / out of a scratch buffer.
template <typename RTYPE, typename ITYPE>
void modifiedLU(
    const Matrix<RTYPE, ITYPE>& Q_top,
    Matrix<RTYPE, ITYPE>& Y_top,
    Matrix<RTYPE, ITYPE>& U,
    std::vector<RTYPE>& s)
{
    const ITYPE b = Q_top.getRows();
    std::vector<RTYPE> W(static_cast<std::size_t>(b) * b);         // column-major copy
    for (ITYPE i = 0; i < b; ++i)
        for (ITYPE j = 0; j < b; ++j)
            W[static_cast<std::size_t>(j) * b + i] = Q_top.get(i, j);

    s.assign(b, RTYPE(0));
    linalg::laorhr_col_getrfnp(static_cast<int>(b), static_cast<int>(b), W.data(), static_cast<int>(b), s.data());

    // split W into unit-lower Y_top and upper U (back to row-major)
    for (ITYPE i = 0; i < b; ++i) {
        for (ITYPE j = 0; j < b; ++j) {
            RTYPE w = W[static_cast<std::size_t>(j) * b + i];
            Y_top.set(i, j, (i > j) ? w : (i == j ? RTYPE(1) : RTYPE(0)));
            U.set(i, j, (i <= j) ? w : RTYPE(0));
        }
    }
}

// In place:  X <- X * U^{-1}   (U upper triangular, b x b; X has `rows` rows, row-major, ld = b)
template <typename RTYPE>
void rightSolveUpper(RTYPE* X, int rows, int b, const RTYPE* U) {
    if (rows <= 0) return;
    linalg::trsm(CblasRight, CblasUpper, false, CblasNonUnit, rows, b, RTYPE(1), U, b, X, b);
}

}  // end anonymous namespace

template <typename RTYPE, typename ITYPE>
QRResult<RTYPE, ITYPE> tsqr_hr(
    const Matrix<RTYPE, ITYPE>& A_local,
    const MPI_Utils<RTYPE, ITYPE>& mpi)
{
    const ITYPE m_local = A_local.getRows();
    const ITYPE b = A_local.getCols();
    const int   bi = static_cast<int>(b);
    const MPI_Datatype dt = mpi_utils::getMPIType<RTYPE>();
    const bool  root = (mpi.getRank() == 0);

    // Step 1: TSQR
    TSQRResult<RTYPE, ITYPE> tsqrResult = tsqr(A_local, mpi);

    // Step 2: explicit Q_local via top-down tree walk
    Matrix<RTYPE, ITYPE> Q_local = constructExplicitQ(tsqrResult, mpi, m_local, b);

    // Step 3: Modified-LU, rank 0 only, on the top b rows of the global Q
    Matrix<RTYPE, ITYPE> Y_top = Matrix<RTYPE, ITYPE>::zeros(b, b);
    Matrix<RTYPE, ITYPE> U     = Matrix<RTYPE, ITYPE>::zeros(b, b);
    std::vector<RTYPE>   s(b, RTYPE(0));                           // S = diag(s)
    if (root) {
        modifiedLU(Q_local.getSubmatrix(0, b - 1, 0, b - 1), Y_top, U, s);
    }

    // Step 4: broadcast U and the diagonal of S
    MPI_Bcast(U.getData(), bi * bi, dt, 0, MPI_COMM_WORLD);
    MPI_Bcast(s.data(), bi, dt, 0, MPI_COMM_WORLD);

    // Step 5: every rank finishes its own local Y:  Y = Q_local * U^{-1}  (BLAS trsm)
    //         (on rank 0 the top b rows are Y_top instead)
    Matrix<RTYPE, ITYPE> Y_final = std::move(Q_local);
    if (root) {
        std::copy(Y_top.getData(), Y_top.getData() + static_cast<std::size_t>(b) * b, Y_final.getData());
        rightSolveUpper(Y_final.getData() + static_cast<std::size_t>(b) * b, static_cast<int>(m_local - b), bi, U.getData());
    } else {
        rightSolveUpper(Y_final.getData(), static_cast<int>(m_local), bi, U.getData());
    }

    // Step 6: T = -U S Y_top^{-T}   (rank 0, then broadcast)
    //         -U S scales column j of U by -s_j; then solve X * Y_top^T = -U S with trsm
    Matrix<RTYPE, ITYPE> T = Matrix<RTYPE, ITYPE>::zeros(b, b);
    // Step 7: R = S * R~  scales row i of R~ by s_i
    Matrix<RTYPE, ITYPE> R = Matrix<RTYPE, ITYPE>::zeros(b, b);
    if (root) {
        T = U;
        for (ITYPE j = 0; j < b; ++j)
            linalg::scal(bi, -s[j], T.getData() + j, bi);           // column j, stride b
        linalg::trsm(CblasRight, CblasLower, true, CblasUnit, bi, bi, RTYPE(1),
                     Y_top.getData(), bi, T.getData(), bi);

        R = tsqrResult.R;
        for (ITYPE i = 0; i < b; ++i)
            linalg::scal(bi, s[i], R.getData() + static_cast<std::size_t>(i) * b, 1);  // row i
    }
    MPI_Bcast(T.getData(), bi * bi, dt, 0, MPI_COMM_WORLD);
    MPI_Bcast(R.getData(), bi * bi, dt, 0, MPI_COMM_WORLD);

    // Step 8: package result
    QRResult<RTYPE, ITYPE> result(0, 0);
    result.Y = std::move(Y_final);
    result.T = std::move(T);
    result.R = std::move(R);
    return result;
}

// explicit instantiations
template QRResult<float,  uint32_t> tsqr_hr(const Matrix<float,  uint32_t>&, const MPI_Utils<float,  uint32_t>&);
template QRResult<double, uint32_t> tsqr_hr(const Matrix<double, uint32_t>&, const MPI_Utils<double, uint32_t>&);
template QRResult<float,  uint64_t> tsqr_hr(const Matrix<float,  uint64_t>&, const MPI_Utils<float,  uint64_t>&);
template QRResult<double, uint64_t> tsqr_hr(const Matrix<double, uint64_t>&, const MPI_Utils<double, uint64_t>&);
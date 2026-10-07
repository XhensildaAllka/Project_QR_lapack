#include "TSQR_HR.hpp"
#include <cstdlib>

namespace {

template <typename RTYPE, typename ITYPE>
Matrix<RTYPE, ITYPE> formT(const Matrix<RTYPE, ITYPE>& Y) {
    ITYPE m = Y.getRows();
    ITYPE b = Y.getCols();
    Matrix<RTYPE, ITYPE> T(b, b);

    for (ITYPE i = 0; i < b; ++i) {
        for (ITYPE j = 0; j < b; ++j) {
            T.set(i, j, RTYPE(0));
        }
    }

    for (ITYPE i = 0; i < b; ++i) {
        RTYPE vTv = 0;
        for (ITYPE k = i; k < m; ++k) {
            vTv += Y.get(k, i) * Y.get(k, i);
        }
        RTYPE tau = RTYPE(2) / vTv;
        T.set(i, i, tau);

        if (i > 0) {
            RTYPE* v = (RTYPE*)calloc(i, sizeof(RTYPE));
            for (ITYPE p = 0; p < i; ++p) {
                RTYPE dot = 0.0;
                for (ITYPE k = i; k < m; ++k) {
                    dot += Y.get(k, p) * Y.get(k, i);
                }
                v[p] = dot;
            }
            for (ITYPE p = 0; p < i; ++p) {
                RTYPE sum = 0.0;
                for (ITYPE q = p; q < i; ++q) {
                    sum += T.get(p, q) * v[q];
                }
                T.set(p, i, -tau * sum);
            }
            free(v);
        }
    }
    return T;
}

template <typename RTYPE, typename ITYPE>
Matrix<RTYPE, ITYPE> applyQ(
    const Matrix<RTYPE, ITYPE>& Y,
    const Matrix<RTYPE, ITYPE>& T,
    const Matrix<RTYPE, ITYPE>& X)
{
    Matrix<RTYPE, ITYPE> YtX = Matrix<RTYPE, ITYPE>::multiply(Y.transpose(), X);
    Matrix<RTYPE, ITYPE> TYtX = Matrix<RTYPE, ITYPE>::multiply(T, YtX);
    Matrix<RTYPE, ITYPE> YTYtX = Matrix<RTYPE, ITYPE>::multiply(Y, TYtX);
    return Matrix<RTYPE, ITYPE>::subtract(X, YTYtX);
}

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
            Matrix<RTYPE, ITYPE> T_level = formT(tsqrResult.Y_tree[k-1]);
            Matrix<RTYPE, ITYPE> seed = Matrix<RTYPE, ITYPE>::stackVertical(Z, Matrix<RTYPE, ITYPE>::zeros(b, b));
            Matrix<RTYPE, ITYPE> result2b = applyQ(tsqrResult.Y_tree[k-1], T_level, seed);

            Z = result2b.getSubmatrix(0, b-1, 0, b-1);
            Matrix<RTYPE, ITYPE> bottom = result2b.getSubmatrix(b, 2*b-1, 0, b-1);
            mpi.sendMatrix(bottom, mpi.getPartner(k));
        }
        else if (mpi.isSender(k)) {
            Z = Matrix<RTYPE, ITYPE>(b, b);
            mpi.recvMatrix(Z, mpi.getPartner(k));
        }
    }

    Matrix<RTYPE, ITYPE> T_local = formT(tsqrResult.Y_local);
    Matrix<RTYPE, ITYPE> seedLeaf = Matrix<RTYPE, ITYPE>::stackVertical(Z, Matrix<RTYPE, ITYPE>::zeros(m_local - b, b));
    return applyQ(tsqrResult.Y_local, T_local, seedLeaf);
}

// Algorithm 5: Modified-LU. Q_top is b x b (the global Q's top b rows).
template <typename RTYPE, typename ITYPE>
void modifiedLU(
    const Matrix<RTYPE, ITYPE>& Q_top,
    Matrix<RTYPE, ITYPE>& Y_top,
    Matrix<RTYPE, ITYPE>& U,
    Matrix<RTYPE, ITYPE>& S)
{
    ITYPE b = Q_top.getRows();
    Matrix<RTYPE, ITYPE> W = Q_top.copy();

    for (ITYPE i = 0; i < b; ++i) {
        for (ITYPE j = 0; j < b; ++j) {
            Y_top.set(i, j, RTYPE(0));
            U.set(i, j, RTYPE(0));
            S.set(i, j, RTYPE(0));
        }
    }

    for (ITYPE i = 0; i < b; ++i) {
        RTYPE diag = W.get(i, i);
        RTYPE s = (diag >= RTYPE(0)) ? RTYPE(-1) : RTYPE(1);  // S(i,i) = -sign(diag), sign(0)=+1
        S.set(i, i, s);

        RTYPE shifted = diag - s;
        W.set(i, i, shifted);

        for (ITYPE k = i + 1; k < b; ++k) {
            W.set(k, i, W.get(k, i) / shifted);
        }
        for (ITYPE j = i + 1; j < b; ++j) {
            for (ITYPE k = i + 1; k < b; ++k) {
                W.set(k, j, W.get(k, j) - W.get(k, i) * W.get(i, j));
            }
        }
    }

    for (ITYPE i = 0; i < b; ++i) {
        Y_top.set(i, i, RTYPE(1));
        for (ITYPE k = i + 1; k < b; ++k) {
            Y_top.set(k, i, W.get(k, i));
        }
        for (ITYPE j = i; j < b; ++j) {
            U.set(i, j, W.get(i, j));
        }
    }
}

// Solves X * U = B for X, where U is square upper-triangular.
template <typename RTYPE, typename ITYPE>
Matrix<RTYPE, ITYPE> solveRightUpperTriangular(
    const Matrix<RTYPE, ITYPE>& B,
    const Matrix<RTYPE, ITYPE>& U)
{
    ITYPE rows = B.getRows();
    ITYPE b = B.getCols();
    Matrix<RTYPE, ITYPE> X(rows, b);

    for (ITYPE j = 0; j < b; ++j) {
        for (ITYPE r = 0; r < rows; ++r) {
            RTYPE sum = RTYPE(0);
            for (ITYPE k = 0; k < j; ++k) {
                sum += X.get(r, k) * U.get(k, j);
            }
            RTYPE val = (B.get(r, j) - sum) / U.get(j, j);
            X.set(r, j, val);
        }
    }
    return X;
}

}  // end anonymous namespace

template <typename RTYPE, typename ITYPE>
QRResult<RTYPE, ITYPE> tsqr_hr(
    const Matrix<RTYPE, ITYPE>& A_local,
    const MPI_Utils<RTYPE, ITYPE>& mpi)
{
    ITYPE m_local = A_local.getRows();
    ITYPE b = A_local.getCols();

    // Step 1: TSQR
    TSQRResult<RTYPE, ITYPE> tsqrResult = tsqr(A_local, mpi);

    // Step 2: explicit Q_local via top-down tree walk
    Matrix<RTYPE, ITYPE> Q_local = constructExplicitQ(tsqrResult, mpi, m_local, b);

    // Step 3: Modified-LU, rank 0 only, on the top b rows of the global Q
    Matrix<RTYPE, ITYPE> Y_top(b, b);
    Matrix<RTYPE, ITYPE> U(b, b);
    Matrix<RTYPE, ITYPE> S(b, b);
    for (ITYPE i = 0; i < b; ++i) {
        for (ITYPE j = 0; j < b; ++j) {
            U.set(i, j, RTYPE(0));
            S.set(i, j, RTYPE(0));
            Y_top.set(i, j, RTYPE(0));
        }
    }

    if (mpi.getRank() == 0) {
        Matrix<RTYPE, ITYPE> Q_top = Q_local.getSubmatrix(0, b - 1, 0, b - 1);
        modifiedLU(Q_top, Y_top, U, S);
    }

    // Step 4: broadcast U, S so every rank can finish its own rows of Y
    MPI_Bcast(U.getData(), b * b, mpi_utils::getMPIType<RTYPE>(), 0, MPI_COMM_WORLD);
    MPI_Bcast(S.getData(), b * b, mpi_utils::getMPIType<RTYPE>(), 0, MPI_COMM_WORLD);

    // Step 5: every rank finishes its own local Y
    Matrix<RTYPE, ITYPE> Y_final(m_local, b);
    if (mpi.getRank() == 0) {
        for (ITYPE i = 0; i < b; ++i) {
            for (ITYPE j = 0; j < b; ++j) {
                Y_final.set(i, j, Y_top.get(i, j));
            }
        }
        if (m_local > b) {
            Matrix<RTYPE, ITYPE> Q_rest = Q_local.getSubmatrix(b, m_local - 1, 0, b - 1);
            Matrix<RTYPE, ITYPE> Y_rest = solveRightUpperTriangular(Q_rest, U);
            for (ITYPE i = 0; i < m_local - b; ++i) {
                for (ITYPE j = 0; j < b; ++j) {
                    Y_final.set(b + i, j, Y_rest.get(i, j));
                }
            }
        }
    } else {
        Y_final = solveRightUpperTriangular(Q_local, U);
    }

    // Step 6: T = -U S Y_top^{-T}   (computed on rank 0, then broadcast)
    Matrix<RTYPE, ITYPE> T(b, b);
    for (ITYPE i = 0; i < b; ++i)
        for (ITYPE j = 0; j < b; ++j)
            T.set(i, j, RTYPE(0));

    if (mpi.getRank() == 0) {
        Matrix<RTYPE, ITYPE> US = Matrix<RTYPE, ITYPE>::multiply(U, S);
        Matrix<RTYPE, ITYPE> negUS = Matrix<RTYPE, ITYPE>::subtract(Matrix<RTYPE, ITYPE>::zeros(b, b), US);
        Matrix<RTYPE, ITYPE> Y_top_T = Y_top.transpose();
        T = solveRightUpperTriangular(negUS, Y_top_T);
    }
    MPI_Bcast(T.getData(), b * b, mpi_utils::getMPIType<RTYPE>(), 0, MPI_COMM_WORLD);

    // Step 7: R = S * R~   (computed on rank 0, then broadcast)
    Matrix<RTYPE, ITYPE> R(b, b);
    for (ITYPE i = 0; i < b; ++i)
        for (ITYPE j = 0; j < b; ++j)
            R.set(i, j, RTYPE(0));

    if (mpi.getRank() == 0) {
        R = Matrix<RTYPE, ITYPE>::multiply(S, tsqrResult.R);
    }
    MPI_Bcast(R.getData(), b * b, mpi_utils::getMPIType<RTYPE>(), 0, MPI_COMM_WORLD);

    // Step 8: package result
    QRResult<RTYPE, ITYPE> result(m_local, b);
    result.Y = Y_final;
    result.T = T;
    result.R = R;
    return result;
}

// explicit instantiations
template QRResult<float,  uint32_t> tsqr_hr(const Matrix<float,  uint32_t>&, const MPI_Utils<float,  uint32_t>&);
template QRResult<double, uint32_t> tsqr_hr(const Matrix<double, uint32_t>&, const MPI_Utils<double, uint32_t>&);
template QRResult<float,  uint64_t> tsqr_hr(const Matrix<float,  uint64_t>&, const MPI_Utils<float,  uint64_t>&);
template QRResult<double, uint64_t> tsqr_hr(const Matrix<double, uint64_t>&, const MPI_Utils<double, uint64_t>&);
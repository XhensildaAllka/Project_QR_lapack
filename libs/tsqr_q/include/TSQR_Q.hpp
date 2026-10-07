#ifndef TSQR_Q_HPP
#define TSQR_Q_HPP

#include "Matrix.hpp"
#include "TSQR.hpp"
#include "MPI_Utils.hpp"

template <typename RTYPE, typename ITYPE>
struct ExplicitQRResult {
    Matrix<RTYPE, ITYPE> Q; // explicit orthonormal m_local x b matrix
    Matrix<RTYPE, ITYPE> R; // b x b upper triangular — meaningful on rank 0 only
};

template <typename RTYPE, typename ITYPE>
Matrix<RTYPE, ITYPE> constructExplicitQ(
    const TSQRResult<RTYPE, ITYPE>& tsqrResult,
    const MPI_Utils<RTYPE, ITYPE>& mpi,
    ITYPE m_local,
    ITYPE b
);

template <typename RTYPE, typename ITYPE>
ExplicitQRResult<RTYPE, ITYPE> tsqr_q(
    const Matrix<RTYPE, ITYPE>& A_local,
    const MPI_Utils<RTYPE, ITYPE>& mpi
);

#endif // TSQR_Q_HPP
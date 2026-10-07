#ifndef TSQR_HPP
#define TSQR_HPP

#include <vector>
#include "Matrix.hpp"
#include "HouseholderQR.hpp"
#include "MPI_Utils.hpp"

template <typename RTYPE, typename ITYPE>
struct TSQRResult {
    Matrix<RTYPE, ITYPE>              Y_local;   // leaf Householder vectors   (m_local x b)
    Matrix<RTYPE, ITYPE>              T_local;   // leaf compact-WY factor     (b x b)
    std::vector<Matrix<RTYPE, ITYPE>> Y_tree;    // one 2b x b matrix per tree level
    std::vector<Matrix<RTYPE, ITYPE>> T_tree;    // one b x b T per tree level
    Matrix<RTYPE, ITYPE>              R;         // final R (on processor 0)

    TSQRResult(ITYPE m_local, ITYPE b, int levels)
        : Y_local(m_local, b)
        , T_local(b, b)
        , R(b, b)
    {
        for (int k = 0; k < levels; ++k) {
            Y_tree.push_back(Matrix<RTYPE, ITYPE>(2*b, b));
            T_tree.push_back(Matrix<RTYPE, ITYPE>(b, b));
        }
    }
};

template <typename RTYPE, typename ITYPE>
TSQRResult<RTYPE, ITYPE> tsqr(
    const Matrix<RTYPE, ITYPE>& A_local,
    const MPI_Utils<RTYPE, ITYPE>& mpi
);

#endif

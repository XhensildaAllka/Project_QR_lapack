#ifndef TSQR_HR_HPP
#define TSQR_HR_HPP

#include "Matrix.hpp"
#include "HouseholderQR.hpp"   // gives us QRResult<RTYPE,ITYPE>
#include "TSQR.hpp"            // gives us TSQRResult<RTYPE,ITYPE>
#include "MPI_Utils.hpp"

template <typename RTYPE, typename ITYPE>
QRResult<RTYPE, ITYPE> tsqr_hr(
    const Matrix<RTYPE, ITYPE>& A_local,
    const MPI_Utils<RTYPE, ITYPE>& mpi
);

#endif
#include "TSQR.hpp"
#include <algorithm>
#include <utility>

template <typename RTYPE, typename ITYPE>
TSQRResult<RTYPE, ITYPE> tsqr(
    const Matrix<RTYPE, ITYPE>& A_local,
    const MPI_Utils<RTYPE, ITYPE>& mpi)
{
    ITYPE m_local = A_local.getRows();
    ITYPE b       = A_local.getCols();
    int   levels  = mpi.numLevels();

    // TSQR needs every process to own at least b rows
    if (m_local < b) {
        std::cerr << "TSQR error: rank " << mpi.getRank() << " has only " << m_local
                  << " rows but the matrix has " << b << " columns. "
                  << "Each process needs at least as many rows as columns." << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // create result
    TSQRResult<RTYPE, ITYPE> result(m_local, b, levels);

    // step 1 — local HouseholderQR
    QRResult<RTYPE, ITYPE> local_qr = householder_qr(A_local);
    result.Y_local = std::move(local_qr.Y);
    result.T_local = std::move(local_qr.T);          // keep T: no need to rebuild it later
    Matrix<RTYPE, ITYPE> R_current = std::move(local_qr.R);    

    // step 2 — tree reduction loop
    for (int k = 1; k <= levels; ++k) {
        if (mpi.isReceiver(k)) {
            // receive R from partner
            int partner = mpi.getPartner(k);
            Matrix<RTYPE, ITYPE> R_received(b, b);
            mpi.recvMatrix(R_received, partner);

            // stack R_current and R_received vertically
            Matrix<RTYPE, ITYPE> R_stacked = Matrix<RTYPE, ITYPE>::stackVertical(R_current, R_received);

            // perform HouseholderQR on stacked matrix
            QRResult<RTYPE, ITYPE> qr_result = householder_qr(R_stacked);
            result.Y_tree[k-1] = std::move(qr_result.Y);
            result.T_tree[k-1] = std::move(qr_result.T);
            R_current = std::move(qr_result.R);
        } else if (mpi.isSender(k)) {
            // send R_current to partner
            int partner = mpi.getPartner(k);
            mpi.sendMatrix(R_current, partner);
            break;
        }
    }
    // step 3 — copy final R to result
    if (mpi.getRank() == 0) {
        result.R = std::move(R_current);
    }

    return result;
}

// explicit instantiations
template TSQRResult<float,  uint32_t> tsqr(const Matrix<float,  uint32_t>&, const MPI_Utils<float,  uint32_t>&);
template TSQRResult<double, uint32_t> tsqr(const Matrix<double, uint32_t>&, const MPI_Utils<double, uint32_t>&);
template TSQRResult<float,  uint64_t> tsqr(const Matrix<float,  uint64_t>&, const MPI_Utils<float,  uint64_t>&);
template TSQRResult<double, uint64_t> tsqr(const Matrix<double, uint64_t>&, const MPI_Utils<double, uint64_t>&);
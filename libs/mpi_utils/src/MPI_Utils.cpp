#include "MPI_Utils.hpp"

// --- num levels ---
template <typename RTYPE, typename ITYPE>
int MPI_Utils<RTYPE, ITYPE>::numLevels() const {
    int levels = 0;
    while ((1 << levels) < size) {
        ++levels;
    }
    return levels;
}

// --- is receiver ---
template <typename RTYPE, typename ITYPE>
bool MPI_Utils<RTYPE, ITYPE>::isReceiver(int k) const {
    // the group of processors that need to communicate is defined by the stride
    int stride = (1 << k);
    // the distance of the processors that need to communicate
    int half = (1 << (k - 1));
    return (rank % stride == 0) && (rank + half < size);
}

// --- is sender ---
template <typename RTYPE, typename ITYPE>
bool MPI_Utils<RTYPE, ITYPE>::isSender(int k) const {
    int stride = (1 << k);
    int half = (1 << (k - 1));
    return (rank % stride == half);
}

// --- get partner ---
template <typename RTYPE, typename ITYPE>
int MPI_Utils<RTYPE, ITYPE>::getPartner(int k) const {
    int half = (1 << (k - 1));
    if (isReceiver(k)) {
        return rank + half;
    } else if (isSender(k)) {
        return rank - half;
    } else {
        return -1; // Not a sender or receiver at this level
    }
}

// --- send matrix: we use mpi here ---
template <typename RTYPE, typename ITYPE>
void MPI_Utils<RTYPE, ITYPE>::sendMatrix(const Matrix<RTYPE, ITYPE>& M, int dest) const {
    int count = M.getRows() * M.getCols(); // the number of entries in the matrix
    MPI_Datatype mpiType = mpi_utils::getMPIType<RTYPE>();
    MPI_Send(M.getData(), count, mpiType, dest, 0, MPI_COMM_WORLD);
}   

// --- recv matrix: we use mpi here ---
template <typename RTYPE, typename ITYPE>
void MPI_Utils<RTYPE, ITYPE>::recvMatrix(Matrix<RTYPE, ITYPE>& M, int source) const {
    int count = M.getRows() * M.getCols(); // the number of entries in the matrix
    MPI_Status status;
    MPI_Datatype mpiType = mpi_utils::getMPIType<RTYPE>();
    MPI_Recv(M.getData(), count, mpiType, source, 0, MPI_COMM_WORLD, &status);
}


// explicit instantiations
template class MPI_Utils<float,  uint32_t>;
template class MPI_Utils<double, uint32_t>;
template class MPI_Utils<float,  uint64_t>;
template class MPI_Utils<double, uint64_t>;
#ifndef TSQR_HR_HPP
#define TSQR_HR_HPP

#include "Matrix.hpp"
#include "HouseholderQR.hpp"
#include "MPI_Utils.hpp"
#include <mpi.h>
#include <vector>

namespace QR {

using MatrixType = Matrix<double, size_t>; 

struct TSQR_HR_Result {
    MatrixType R;                      
    MatrixType V;                      
    MatrixType T;                      

    TSQR_HR_Result(size_t m_local, size_t n) 
        : R(n, n), V(m_local, n), T(n, n) {}
};

class TSQR_HR {
public:
    TSQR_HR(MPI_Comm comm = MPI_COMM_WORLD);
    ~TSQR_HR() = default;

    TSQR_HR_Result factorize(const MatrixType& A_local);

private:
    MPI_Comm comm_;
    int rank_;
    int num_procs_;
};

} // namespace QR

#endif // TSQR_HR_HPP
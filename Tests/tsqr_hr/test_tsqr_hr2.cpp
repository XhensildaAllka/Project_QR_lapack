#include <iostream>
#include <mpi.h>
#include "TSQR_HR.hpp"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    size_t m_local = 8;
    size_t n = 4;

    // 1. Use QR::MatrixType (or Matrix<double, size_t>)
    QR::MatrixType A_local(m_local, n);

    // 2. Populate A_local using .set(row, col, value)
    for (size_t i = 0; i < m_local; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double val = static_cast<double>(rank * m_local + i + 1) / (j + 1);
            A_local.set(i, j, val);
        }
    }

    QR::TSQR_HR tsqr_hr(MPI_COMM_WORLD);
    QR::TSQR_HR_Result result = tsqr_hr.factorize(A_local);

    if (rank == 0) {
        // 3. Use getRows() and getCols() instead of private .rows() / .cols()
        std::cout << "Computed R Matrix Size: " 
                  << result.R.getRows() << "x" << result.R.getCols() 
                  << std::endl;
    }

    MPI_Finalize();
    return 0;
}
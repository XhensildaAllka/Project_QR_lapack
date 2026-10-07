#include "StencilOperator.hpp"
#include "Matrix.hpp"
#include <mpi.h>
#include <iostream>

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    uint32_t n = 6;
    auto A = StencilOperator<double, uint32_t>::build(n, rank, size);

    // fill this rank's local part of the matrix with some values [1, 2, 3, 4, 5, 6]
    Matrix<double, uint32_t> x(A.localRows(), 1);
    for (uint32_t i = 0; i < A.localRows(); ++i) {
        x.set(i, 0, static_cast<double>(A.globalOffset() + i + 1));
    }   
    
    Matrix<double, uint32_t> y = A.apply(x);

    for (uint32_t i = 0; i < A.localRows(); ++i) {
        std::cout << "Rank " << rank << ", y[" << A.globalOffset() + i << "] = " << y.get(i, 0) << std::endl;
    }

    MPI_Finalize();
    return 0;
}
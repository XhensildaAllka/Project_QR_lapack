#include <mpi.h>
#include <iostream>
#include <cstdlib>
#include <string>

#include "MPI_Utils.hpp"
#include "RBK.hpp"
#include "StencilOperator.hpp"


typedef double   RTYPE;
typedef uint32_t ITYPE;

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    {
        MPI_Utils<RTYPE, ITYPE> mpi;
        const int rank = mpi.getRank();
        const int size = mpi.getSize();

        ITYPE n = (argc > 1) ? static_cast<ITYPE>(std::atol(argv[1])) : 20000;

        RBKParams P;
        P.blockSize = (argc > 2) ? static_cast<uint32_t>(std::atoi(argv[2])) : 4;
        P.depth     = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 10;
        P.numPairs  = (argc > 4) ? static_cast<uint32_t>(std::atoi(argv[4])) : 4;
        
        std::string method = (argc > 5) ? argv[5] : "tsqr";
        P.seed      = (argc > 6) ? static_cast<uint64_t>(std::atoll(argv[6])) : 12345;
        P.method    = (method == "cgs2") ? OrthMethod::CGS2 : OrthMethod::TSQR; 

        StencilOperator<RTYPE, ITYPE> A = StencilOperator<RTYPE, ITYPE>::build(n, rank, size);
        // ------ warmup run to avoid first-time overheads (e.g., memory allocation, MPI init) ------
        constexpr int WARMUP_RUNS = 1;
        for (int i = 0; i < WARMUP_RUNS; ++i) {
            RBKResult<RTYPE, ITYPE> warmup = randomizedBlockKrylov(A, mpi, P);
        }

        // ---- timed runs: repeat 100 times, accumulate the (max over ranks) timings and average them ----
        constexpr int TIMED_RUNS = 100;
        double sum[5] = {0, 0, 0, 0, 0};
        double lastRitz = 0;
        double lastResidual = 0;
        double lastOrthErr = 0;

        for (int r = 0; r < TIMED_RUNS; ++r){
            RBKResult<RTYPE, ITYPE> res = randomizedBlockKrylov(A, mpi, P);
            double loc[5] = {res.timings.matvec, res.timings.gramSchmidt, res.timings.orthogonalize, res.timings.rayleighRitz, res.timings.total};
            double mx[5];
            MPI_Reduce(loc, mx, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (rank == 0) {
                for (int i = 0; i < 5; ++i) {
                    sum[i] += mx[i];
                }
            }   
            lastRitz = res.ritzValues[0];
            lastResidual = res.residuals[0];  
            lastOrthErr = res.orthogonalityError;  
        }

        if (rank == 0) {
            double avg[5];
            for (int i = 0; i < 5; ++i) {
                avg[i] = sum[i] / TIMED_RUNS;
            }

            RTYPE lmax = StencilOperator<RTYPE, ITYPE>::exactEigenvalueDescending(0,n);
            RTYPE lmin = StencilOperator<RTYPE, ITYPE>::exactEigenvalueDescending(n-1, n);
            RTYPE relError = (lmax - lastRitz) / (lmax - lmin);
            
            std::cout << "processes        : " << size << "\n";
            std::cout << "matrix size n    : " << n << "\n";
            std::cout << "block size l     : " << P.blockSize << "\n";
            std::cout << "depth q          : " << P.depth << "\n";
            std::cout << "orthogonalization: " << (P.method == OrthMethod::TSQR ? "TSQR" : "CGS2") << "\n\n";

            std::cout << "largest Ritz value (RBK estimate): " << lastRitz << "\n";
            std::cout << "residual for top pair             : " << lastResidual << "\n\n";

            std::cout << "relative eigenvalue error (RBK vs exact): " << relError << "\n\n";
            std::cout << "basis orthogonality max|S'S - I|      :" << lastOrthErr << "\n\n";

            std::cout << "time per stage (seconds)\n";
            std::cout << "  A * block          : " << avg[0] << "\n";
            std::cout << "  Gram-Schmidt       : " << avg[1] << "\n";
            std::cout << "  orthogonalization  : " << avg[2] << "\n";
            std::cout << "  Rayleigh-Ritz      : " << avg[3] << "\n";
            std::cout << "  TOTAL              : " << avg[4] << "\n";
        }
    }


    MPI_Finalize();
    return 0;
}
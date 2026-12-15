// RBK in 2D convention-diffusion problems: 5-point stencil, MPI parallelization.
// usage: mpirun -np P ./stencil2d_main [nx] [ny] [blockSize] [depth] [numPairs] [gx] [gy] [method] [seed] [solver]

#include <mpi.h>    // MPI_Init, MPI_Finalize, MPI_Reduce
#include <iostream>  // std::cout (printing)
#include <iomanip>   // std::setprecision (print more digits)
#include <cstdlib>   // std::atoi, std::atof (text to number)
#include <cmath>     // std::abs (fot the relative error) 
#include <string>    // std::string (for the method name, "tsqr", "cgs2")

#include "MPI_Utils.hpp"     // the mpi helper objects: mpi_utils::getMPIType<RTYPE>(), mpi_utils::getMPIType<ITYPE>()
#include "RBK.hpp"           // randomizedBlockKrylov(A, mpi, P),
#include "Stencil2DOperator.hpp"  // the 2D operator

// the number types for this program
typedef double RTYPE;  // the real number type
typedef uint32_t    ITYPE;  // the integer type for sizes and indices

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);  // MPI switch on
    {
        MPI_Utils<RTYPE, ITYPE> mpi;  // the MPI helper: reads rank and size
        const int rank = mpi.getRank();  // who am I?
        const int size = mpi.getSize();  // how many ranks are there?

        // ---- settings from the command line ----
        // each line: if the word was typed, convert it to a number and use the default
        ITYPE nx = (argc > 1) ? static_cast<ITYPE>(std::atoi(argv[1])) : 200;  // points per grid line
        ITYPE ny = (argc > 2) ? static_cast<ITYPE>(std::atoi(argv[2])) : 200;  // number of grid lines

        RBKParams P;
        P.blockSize = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 4;  // block size for RBK
        P.depth = (argc > 4) ? static_cast<uint32_t>(std::atoi(argv[4])) : 10;      // depth for RBK
        P.numPairs = (argc > 5) ? static_cast<uint32_t>(std::atoi(argv[5])) : 4;    // number of pairs for RBK

        RTYPE gx = (argc > 6) ? static_cast<RTYPE>(std::atof(argv[6])) : 0.0;  // convention in x (gamma_x)
        RTYPE gy = (argc > 7) ? static_cast<RTYPE>(std::atof(argv[7])) : 0.0;  // convention in y (gamma_y)
        
        std::string method = (argc > 8) ? argv[8] : "tsqr";  // method for RBK: "tsqr" or "cgs2"
        P.seed = (argc > 9) ? static_cast<uint64_t>(std::atoll(argv[9])) : 12345;  // random seed for RBK
        // 10th argument: eigensolver for the small matrix H
        //   "sym" (default): symmetrize H + syevd  (only correct if A is symmetric)
        //   "gen"          : geev, no symmetrization (general A)
        std::string solver = (argc > 10) ? argv[10] : "sym";
        P.symmetric = (solver != "gen");
        
        P.method = (method == "cgs2") ? OrthMethod::CGS2 : OrthMethod::TSQR;

        Stencil2DOperator<RTYPE, ITYPE> A = 
            Stencil2DOperator<RTYPE, ITYPE>::build(nx, ny, gx, gy, rank, size);  // the local operator

        // --- 1 warm-up run (not counted: the first run is slower, mpi and blas set themselves up)
        RBKResult<RTYPE, ITYPE> warmup = randomizedBlockKrylov(A, mpi, P);

        // --- TIMED_RUNS timed runs: keep the slowest ranks time for each stage and add it up ---
        const int TIMED_RUNS = 10;
        double sum[5] = {0, 0, 0, 0, 0};  // sum of the slowest ranks' times for each stage
        RTYPE lastRitz = 0, lastRitzImag = 0, lastResiduals = 0, lastOrthError = 0; // results computed from the matrix: RTYPE
        for (int r = 0; r < TIMED_RUNS; ++r) {
            RBKResult<RTYPE, ITYPE> res = randomizedBlockKrylov(A, mpi, P);  // the RBK solver

            double loc[5] = {res.timings.matvec, res.timings.gramSchmidt, res.timings.orthogonalize, res.timings.rayleighRitz, res.timings.total};
            double mx[5];
            MPI_Reduce(loc, mx, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);  // slowest rank to rank 0
            if (rank ==0) {
                for (int i = 0; i < 5; ++i) {
                    sum[i] += mx[i];  // add the slowest rank's time to the sum
                }
                lastRitz = res.ritzValues[0];  // the largest Ritz value
                lastRitzImag = res.ritzValuesImag[0];  // the imaginary part of the largest Ritz value
                lastResiduals = res.residuals[0];  // the residual of the largest Ritz pair
                lastOrthError = res.orthogonalityError;  // the orthogonality error of the Krylov basis
            }
        }
        
            // --- rank 0 prints the results of the last run, and the average times of all runs ---
            if (rank == 0) {
                // compare with the exact larges eigenvalue of the 2D operator
                RTYPE exact = Stencil2DOperator<RTYPE, ITYPE>::exactLargestEigenvalue(nx, ny, gx, gy);
                RTYPE relError = std::abs((lastRitz - exact) / exact);  // relative error of the largest Ritz value

                std::cout << std::setprecision(10); // print 10 sifnificant digits
                std::cout << "processes            :" << size << "\n";
                std::cout << "grid nx x ny         :" << nx << " x " << ny << "   (n = " << nx * ny << ")\n";
                std::cout << "gamma gx, gy         :" << gx << ", " << gy << "\n";
                std::cout << "block size l          :" << P.blockSize << "\n";
                std::cout << "depth q               :" << P.depth << "\n";
                std::cout << "orthogonalizatio      :" << (P.method == OrthMethod::TSQR ? "TSQR" : "CGS2") << "\n\n";
                std::cout << "eigensolver for H     :" << (P.symmetric ? "sym (syevd)" : "gen (geev)") << "\n\n";
                std::cout << "largest eigenvalue, exact       : " << exact << "\n";
                std::cout << "largest Ritz value (RBK)        : " << lastRitz << "\n";
                std::cout << "largest Ritz imaginary part     : " << lastRitzImag << "\n";
                std::cout << "relative eigenvalue error       : " << relError << "\n";
                std::cout << "residual for top pair           : " << lastResiduals << "\n";
                std::cout << "basis orthogonality max|S'S - I|: " << lastOrthError << "\n";

                // average over the timed runs (the slowest rank in each run)
                std::cout << "time per stage (seconds, average of " << TIMED_RUNS << " runs, slowest rank)\n";
                std::cout << "  A * block          : " << sum[0] / TIMED_RUNS << "\n";
                std::cout << "  Gram-Schmidt       : " << sum[1] / TIMED_RUNS << "\n";
                std::cout << "  orthogonalization  : " << sum[2] / TIMED_RUNS << "\n";
                std::cout << "  Rayleigh-Ritz      : " << sum[3] / TIMED_RUNS << "\n";
                std::cout << "  TOTAL              : " << sum[4] / TIMED_RUNS << "\n";
        }
    }
        MPI_Finalize();  // MPI switch off
        return 0;  // rank 0 returns 0 to the OS, other ranks return from MPI_Finalize() and exit

    }
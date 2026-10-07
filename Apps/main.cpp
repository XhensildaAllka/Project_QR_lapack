// RBK driver: Randomized Block Krylov with TSQR orthogonalization.
//
// usage:  mpirun -np P ./qr_main [n] [blockSize] [depth] [numPairs] [gap] [power] [method] [seed]
//   n          global size of the (diagonal) test matrix        default 20000
//   blockSize  l, columns of the random block                   default 4
//   depth      q, Krylov depth                                  default 10
//   numPairs   k, Ritz pairs to report                          default 4
//   gap        spectral gap parameter of the test matrix        default 0.1
//   power      decay rate p of the power-law tail               default 2
//   method     tsqr | cgs2                                      default tsqr
//   seed       seed of the random block                         default 12345
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mpi.h>

#include "RBK.hpp"
#include "DiagonalOperator.hpp"
#include "MPI_Utils.hpp"

typedef double   Real;
typedef uint32_t Index;

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    {
        MPI_Utils<Real, Index> mpi;
        const int rank = mpi.getRank();
        const int size = mpi.getSize();

        Index n     = (argc > 1) ? static_cast<Index>(std::atol(argv[1])) : 20000;
        RBKParams P;
        P.blockSize = (argc > 2) ? static_cast<uint32_t>(std::atoi(argv[2])) : 4;
        P.depth     = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 10;
        P.numPairs  = (argc > 4) ? static_cast<uint32_t>(std::atoi(argv[4])) : 4;
        Real gap    = (argc > 5) ? std::atof(argv[5]) : 0.1;
        Real power  = (argc > 6) ? std::atof(argv[6]) : 2.0;
        std::string method = (argc > 7) ? argv[7] : "tsqr";
        P.seed      = (argc > 8) ? static_cast<uint64_t>(std::atoll(argv[8])) : 12345;
        P.method    = (method == "cgs2") ? OrthMethod::CGS2 : OrthMethod::TSQR;

        DiagonalOperator<Real, Index> A =
            DiagonalOperator<Real, Index>::powerLaw(n, power, gap, rank, size);

        RBKResult<Real, Index> res = randomizedBlockKrylov(A, mpi, P);

        // exact answers are known for this test matrix
        Real lmax = DiagonalOperator<Real, Index>::powerLawEntry(0, power, gap);
        Real lmin = DiagonalOperator<Real, Index>::powerLawEntry(n - 1, power, gap);
        Real relErr = (lmax - res.ritzValues[0]) / (lmax - lmin);   // Tropp eq. (1.12)

        // slowest rank decides the wall time of each stage
        double loc[5] = {res.timings.matvec, res.timings.gramSchmidt, res.timings.orthogonalize,
                         res.timings.rayleighRitz, res.timings.total};
        double mx[5];
        MPI_Reduce(loc, mx, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            std::cout << std::setprecision(10);
            std::cout << "=========== Randomized Block Krylov (RBK) ===========\n";
            std::cout << "processes        : " << size << "\n";
            std::cout << "matrix size n    : " << n << "   (gapped power law, gap=" << gap << ", power=" << power << ")\n";
            std::cout << "block size l     : " << P.blockSize << "\n";
            std::cout << "depth q          : " << P.depth << "   (basis columns: " << (P.depth + 1) * P.blockSize << ")\n";
            std::cout << "orthogonalization: " << (P.method == OrthMethod::TSQR ? "TSQR (tsqr_q)" : "CGS2 (baseline)") << "\n\n";

            std::cout << "largest eigenvalue, exact     : " << lmax << "\n";
            std::cout << "largest eigenvalue, RBK       : " << res.ritzValues[0] << "\n";
            std::cout << "relative error (Tropp 1.12)   : " << std::scientific << relErr << std::defaultfloat << "\n";
            std::cout << "basis orthogonality max|S'S-I|: " << std::scientific << res.orthogonalityError << std::defaultfloat << "\n\n";

            std::cout << "top Ritz pairs   (exact eigenvalue | RBK value | residual)\n";
            for (uint32_t c = 0; c < P.numPairs; ++c) {
                Real exact = DiagonalOperator<Real, Index>::powerLawEntry(c, power, gap);
                std::cout << "  " << c << "   " << exact << "   " << res.ritzValues[c]
                          << "   " << std::scientific << res.residuals[c] << std::defaultfloat << "\n";
            }

            std::cout << "\ntime per stage (max over ranks, seconds)\n";
            std::cout << "  A * block          : " << mx[0] << "\n";
            std::cout << "  Gram-Schmidt       : " << mx[1] << "\n";
            std::cout << "  orthogonalization  : " << mx[2] << "\n";
            std::cout << "  Rayleigh-Ritz      : " << mx[3] << "\n";
            std::cout << "  TOTAL              : " << mx[4] << "\n";
            std::cout << "=====================================================\n";
        }
    }
    MPI_Finalize();
    return 0;
}

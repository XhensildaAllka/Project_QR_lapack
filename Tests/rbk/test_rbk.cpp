// Correctness test for RBK.
//   1. RBK with TSQR finds the largest eigenvalue accurately (exact answer known)
//   2. every Ritz value lies inside [lambda_min, lambda_max]      (Tropp eq. 1.5)
//   3. the Krylov basis is orthonormal
//   4. TSQR and the CGS2 baseline give the same eigenvalues        (Tropp eq. 1.6:
//      the estimate only depends on the RANGE of the block, so any correct
//      orthogonalization must agree up to rounding)
// Run with any number of processes, e.g.  mpirun -np 4 ./test_rbk
#include <cmath>
#include <iostream>
#include <mpi.h>

#include "RBK.hpp"
#include "DiagonalOperator.hpp"
#include "MPI_Utils.hpp"

typedef double   Real;
typedef uint32_t Index;

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int failures = 0;
    {
        MPI_Utils<Real, Index> mpi;
        const int rank = mpi.getRank();
        const int size = mpi.getSize();

        // n is deliberately NOT a multiple of the usual process counts
        const Index n = 5003;
        const Real gap = 0.1, power = 2.0;
        DiagonalOperator<Real, Index> A = DiagonalOperator<Real, Index>::powerLaw(n, power, gap, rank, size);

        RBKParams P;
        P.blockSize = 4;
        P.depth = 12;
        P.numPairs = 3;

        P.method = OrthMethod::TSQR;
        RBKResult<Real, Index> tsqrRes = randomizedBlockKrylov(A, mpi, P);
        P.method = OrthMethod::CGS2;
        RBKResult<Real, Index> cgsRes = randomizedBlockKrylov(A, mpi, P);

        Real lmax = DiagonalOperator<Real, Index>::powerLawEntry(0, power, gap);
        Real lmin = DiagonalOperator<Real, Index>::powerLawEntry(n - 1, power, gap);
        Real relErr = (lmax - tsqrRes.ritzValues[0]) / (lmax - lmin);

        bool okAccuracy = relErr < 1e-8;
        bool okBounds = true;
        for (Real v : tsqrRes.ritzValues) {
            if (v > lmax * (1 + 1e-12) || v < lmin * (1 - 1e-12) - 1e-12) okBounds = false;
        }
        bool okOrtho = tsqrRes.orthogonalityError >= 0 && tsqrRes.orthogonalityError < 1e-12;
        Real diff = 0;
        for (int i = 0; i < 3; ++i) diff = std::max(diff, std::abs(tsqrRes.ritzValues[i] - cgsRes.ritzValues[i]));
        bool okAgree = diff < 1e-10;

        if (rank == 0) {
            std::cout << "RBK test on " << size << " process(es), n = " << n << "\n";
            std::cout << "relative error of largest eigenvalue : " << relErr << (okAccuracy ? "   PASS" : "   FAIL") << "\n";
            std::cout << "all Ritz values inside [lmin, lmax]   :" << (okBounds ? "   PASS" : "   FAIL") << "\n";
            std::cout << "basis orthogonality max|S'S-I|        : " << tsqrRes.orthogonalityError << (okOrtho ? "   PASS" : "   FAIL") << "\n";
            std::cout << "TSQR vs CGS2 top-3 eigenvalue diff    : " << diff << (okAgree ? "   PASS" : "   FAIL") << "\n";
            std::cout << ((okAccuracy && okBounds && okOrtho && okAgree) ? "RESULT: PASS" : "RESULT: FAIL") << std::endl;
        }
        if (!(okAccuracy && okBounds && okOrtho && okAgree)) failures = 1;
    }
    MPI_Finalize();
    return failures;
}

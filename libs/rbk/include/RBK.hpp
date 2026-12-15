#ifndef RBK_HPP
#define RBK_HPP

#include <cstdint>
#include <vector>

#include "Matrix.hpp"
#include "MPI_Utils.hpp"
#include "LinearOperator.hpp"

// How each new Krylov block is orthonormalized.
//   TSQR : your tsqr_q  (one reduction tree per block)      <- the method of the paper
//   CGS2 : classical Gram-Schmidt done twice, column by column, with an
//          MPI_Allreduce per column. This is the "conventional" baseline to
//          compare TSQR against (many synchronizations per block).
enum class OrthMethod { TSQR, CGS2 };

struct RBKParams {
    uint32_t   blockSize          = 4;      // l : columns of the random test matrix
    uint32_t   depth              = 10;     // q : Krylov depth (basis has (q+1)*l columns)
    uint32_t   numPairs           = 4;      // k : how many Ritz pairs (eigenpairs) to return
    uint64_t   seed               = 12345;  // seed of the random test matrix
    OrthMethod method             = OrthMethod::TSQR;
    bool       checkOrthogonality = true;   // also compute max|S^T S - I| (one extra allreduce)
    bool       symmetric          = true;   // true: symmetrize H + syevd;  false: general A (geev, no symmetrization)
};

// Time spent in each stage, in seconds, on THIS rank.
struct RBKTimings {
    double matvec        = 0;  // products A * block
    double gramSchmidt   = 0;  // projecting the new block against the old basis
    double orthogonalize = 0;  // TSQR (or CGS2) of the new block  <-- what the paper is about
    double rayleighRitz  = 0;  // building H, small eigenproblem, Ritz vectors, residuals
    double total         = 0;
};

template <typename RTYPE, typename ITYPE>
struct RBKResult {
    std::vector<RTYPE>  ritzValues;         // ALL (q+1)*l Ritz values, largest first
    std::vector<RTYPE>  ritzValuesImag;     // imaginary parts of the Ritz values (all 0 if symmetric)
    Matrix<RTYPE, ITYPE> ritzVectors;       // n_local x k : this rank's rows of the k top Ritz vectors
    std::vector<RTYPE>  residuals;          // k values ||A v - xi v||  (small = accurate eigenpair)
    RTYPE               orthogonalityError; // max|S^T S - I| of the Krylov basis (-1 if not computed)
    RBKTimings          timings;

    RBKResult(ITYPE nLocal, ITYPE k)
        : ritzValues(), ritzValuesImag(), ritzVectors(nLocal, k), residuals(k, RTYPE(0)), orthogonalityError(RTYPE(-1)), timings() {}
};

// Randomized Block Krylov method for the largest eigenvalues of a symmetric matrix
// (Tropp 2021, Algorithm 1), with TSQR (or the CGS2 baseline) as the orthogonalization.
//
// Every MPI rank must call this with its own slice of A (block-row distribution).
// Requirement: every rank owns at least `blockSize` rows.
template <typename RTYPE, typename ITYPE>
RBKResult<RTYPE, ITYPE> randomizedBlockKrylov(
    const LinearOperator<RTYPE, ITYPE>& A,
    const MPI_Utils<RTYPE, ITYPE>& mpi,
    const RBKParams& params
);

#endif

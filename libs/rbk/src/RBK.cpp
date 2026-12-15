#include "RBK.hpp"
#include "TSQR_Q.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <mpi.h>

namespace {

// ============================================================================
// 1. Random test matrix Omega
//    Every entry is a deterministic function of (seed, global row, column), so
//    the SAME Omega is produced no matter how many MPI ranks are used. That
//    makes results comparable between runs with different process counts.
// ============================================================================
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// standard normal number (Box-Muller) attached to a given index
// returns a random number from a standard normal distribution,
inline double gaussianAt(uint64_t seed, uint64_t index) {
    const double pi = 3.14159265358979323846;
    uint64_t h1 = splitmix64(seed ^ splitmix64(index));
    uint64_t h2 = splitmix64(h1);
    double u1 = (static_cast<double>(h1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);  // in (0,1)
    double u2 = (static_cast<double>(h2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * pi * u2);
}

// ============================================================================
// 2. Small local helpers (no communication)
// ============================================================================

template <typename RTYPE>
void allreduceSum(RTYPE* data, int count) {
    MPI_Allreduce(MPI_IN_PLACE, data, count, mpi_utils::getMPIType<RTYPE>(), MPI_SUM, MPI_COMM_WORLD);
}

// out (A.cols x B.cols, row-major, leading dim ldo) = beta*out + A^T * B   using this rank's rows only
template <typename RTYPE, typename ITYPE>
void localAtB(const Matrix<RTYPE, ITYPE>& A, const Matrix<RTYPE, ITYPE>& B, RTYPE* out,
              RTYPE beta = RTYPE(1), int ldo = -1) {
    const int n = static_cast<int>(A.getRows()), ca = static_cast<int>(A.getCols()), cb = static_cast<int>(B.getCols());
    if (ldo < 0) ldo = cb;
    linalg::gemm(true, false, ca, cb, n, RTYPE(1), A.getData(), ca, B.getData(), cb, beta, out, ldo);
}

// X += alpha * A * C     where C is (A.cols x cCols), row-major
template <typename RTYPE, typename ITYPE>
void addScaledProduct(Matrix<RTYPE, ITYPE>& X, const Matrix<RTYPE, ITYPE>& A,
                      const RTYPE* C, ITYPE cCols, RTYPE alpha) {
    const int n = static_cast<int>(A.getRows()), ca = static_cast<int>(A.getCols()), cc = static_cast<int>(cCols);
    linalg::gemm(false, false, n, cc, ca, alpha, A.getData(), ca, C, cc, RTYPE(1), X.getData(), static_cast<int>(X.getCols()));
}

// ============================================================================
// 3. Orthogonalization
// ============================================================================

// Remove from B its components along the first numBlocks blocks of S:
//     B <- B - S_j (S_j^T B)      for every old block S_j
// Done TWICE ("double Gram-Schmidt", lines 6-7 of Tropp's Algorithm 1) because
// one pass is not enough for numerical safety. Each pass needs ONE allreduce.
template <typename RTYPE, typename ITYPE>
void blockGramSchmidt(Matrix<RTYPE, ITYPE>& B,
                      const std::vector<Matrix<RTYPE, ITYPE>>& S, ITYPE numBlocks) {
    const ITYPE l = B.getCols();
    const size_t blockLen = static_cast<size_t>(l) * l;
    std::vector<RTYPE> C(static_cast<size_t>(numBlocks) * blockLen);

    for (int pass = 0; pass < 2; ++pass) {
        for (ITYPE j = 0; j < numBlocks; ++j) {
            localAtB(S[j], B, &C[j * blockLen], RTYPE(0));
        }
        
        allreduceSum(C.data(), static_cast<int>(C.size()));
        for (ITYPE j = 0; j < numBlocks; ++j) {
            addScaledProduct(B, S[j], &C[j * blockLen], l, RTYPE(-1));
        }
    }
}

// Baseline: classical Gram-Schmidt twice, one column at a time.
// Needs about 3*l allreduces per block, versus one reduction tree for TSQR.
template <typename RTYPE, typename ITYPE>
Matrix<RTYPE, ITYPE> orthonormalizeCGS2(const Matrix<RTYPE, ITYPE>& B) {
    const int n = static_cast<int>(B.getRows()), l = static_cast<int>(B.getCols());
    Matrix<RTYPE, ITYPE> Q = Matrix<RTYPE, ITYPE>::zeros(B.getRows(), B.getCols());
    std::vector<RTYPE> col(n), c(l);
    RTYPE* q = Q.getData();                                   // Q(:, 0:j) = first j columns, ld = l

    for (int j = 0; j < l; ++j) {
        linalg::copy(n, B.getData() + j, l, col.data(), 1);   // col = B(:, j)

        if (j > 0) {
            for (int pass = 0; pass < 2; ++pass) {
                linalg::gemv(true,  n, j, RTYPE(1),  q, l, col.data(), 1, RTYPE(0), c.data(), 1);   // c = Q^T col
                allreduceSum(c.data(), j); // c = sum(Q^T col) over all ranks
                linalg::gemv(false, n, j, RTYPE(-1), q, l, c.data(),   1, RTYPE(1), col.data(), 1); // col -= Q c
            }
        }
        RTYPE nrm2 = linalg::dot(n, col.data(), 1, col.data(), 1);
        allreduceSum(&nrm2, 1);
        RTYPE nrm = std::sqrt(nrm2);
        if (!(nrm > RTYPE(0))) {
            throw std::runtime_error("CGS2: a column became numerically zero (Krylov space exhausted?)");
        }
        linalg::axpy(n, RTYPE(1) / nrm, col.data(), 1, q + j, l);  // Q(:, j) = col / nrm
    }
    return Q;
}

// Orthonormal basis of the columns of B (n_local x l, distributed by rows)
template <typename RTYPE, typename ITYPE>
Matrix<RTYPE, ITYPE> orthonormalize(const Matrix<RTYPE, ITYPE>& B,
                                    const MPI_Utils<RTYPE, ITYPE>& mpi, OrthMethod method) {
    if (method == OrthMethod::TSQR) {
        // ExplicitQRResult is a struct that holds the Q and R matrices from the TSQR factorization, in the tsqr_q.hpp
        ExplicitQRResult<RTYPE, ITYPE> qr = tsqr_q(B, mpi);   // <-- YOUR code
        Matrix<RTYPE, ITYPE> Q = std::move(qr.Q);              // R is not needed by RBK
        return Q;
    }
    return orthonormalizeCGS2(B);
}

// max | S^T S - I | over the whole Krylov basis
template <typename RTYPE, typename ITYPE>
RTYPE basisOrthogonalityError(const std::vector<Matrix<RTYPE, ITYPE>>& S) {
    const ITYPE nb = static_cast<ITYPE>(S.size()); // number of blocks in the basis
    const ITYPE l = S[0].getCols(); // columns of each block
    const size_t N = static_cast<size_t>(nb) * l; // total columns of the basis
    std::vector<RTYPE> G(N * N, RTYPE(0));
    
    // block (i,j) of G = S_i^T S_j, written straight into G (leading dim N)
    for (ITYPE i = 0; i < nb; ++i)
        for (ITYPE j = 0; j < nb; ++j)
            localAtB(S[i], S[j], &G[static_cast<size_t>(i) * l * N + static_cast<size_t>(j) * l],
                     RTYPE(0), static_cast<int>(N));
    allreduceSum(G.data(), static_cast<int>(G.size()));

    RTYPE err = 0;
    for (size_t i = 0; i < N; ++i)
        for (size_t j = 0; j < N; ++j)
            err = std::max(err, std::abs(G[i * N + j] - (i == j ? RTYPE(1) : RTYPE(0))));
    return err;
}

// ============================================================================
// 4. Small dense symmetric eigenproblem: LAPACK ?syevd (divide & conquer).
//    On exit w = eigenvalues in ASCENDING order, V = eigenvectors as COLUMNS
//    (row-major N x N).
// Input:
//   A: symmetric matrix (lower triangle stored)
//   N: dimension of A
// Output:
//   w: eigenvalues in ASCENDING order
//   V: eigenvectors as COLUMNS (row-major N x N)
// ============================================================================
template <typename RTYPE>
void symmetricEigen(std::vector<RTYPE> A, int N, std::vector<RTYPE>& w, std::vector<RTYPE>& V) {
    w.resize(N);
    linalg::syevd(N, A.data(), N, w.data());
    V = std::move(A);
}

// small dense NON-symmetric eigenproblem (LAPACK ?geev)
// Eigenvalues are sorted by the REAL part, larges forst: evals = real parts, evalsImag = imaginary part
// VK (row-major) Nxk gets the eigenvectors of the first k as columns
template <typename RTYPE>
void generalEigen(std::vector<RTYPE> A, int N, int k,
                  std::vector<RTYPE>& evals, std::vector<RTYPE>& evalsImag, std::vector<RTYPE>& VK) {
    std::vector<RTYPE> wr(N), wi(N), VR(static_cast<size_t>(N) * N);
    linalg::geev(N, A.data(), N, wr.data(), wi.data(), VR.data(), N);
    
    // order[i] = index of the eigenvalue for the i-th largest real part
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), 
                [&](int a, int b) { return wr[a] > wr[b]; }); // sort by real part descending

    for(int i = 0; i < N; ++i) {
        evals[i] = wr[order[i]];
        evalsImag[i] = wi[order[i]];
    }

    for(int c = 0; c < k; ++c) {
        int j = order[c];
        int col = (wi[j] < 0) ? j -1 : j; // complex pair: the real part is in the FIRST column of the pair
        for(int r = 0; r < N; ++r) {
            VK[static_cast<size_t>(r) * k + c] = VR[static_cast<size_t>(r) * N + col];
        }
    }

    }
    
}  // end anonymous namespace


// ============================================================================
// The RBK algorithm
// ============================================================================
template <typename RTYPE, typename ITYPE>
RBKResult<RTYPE, ITYPE> randomizedBlockKrylov(
    const LinearOperator<RTYPE, ITYPE>& A,
    const MPI_Utils<RTYPE, ITYPE>& mpi,
    const RBKParams& params)
{
    const ITYPE nLocal = A.localRows();
    const ITYPE l  = static_cast<ITYPE>(params.blockSize);
    const ITYPE q  = static_cast<ITYPE>(params.depth);
    const ITYPE nb = q + 1;                 // number of blocks in the basis
    const ITYPE N  = nb * l;                // columns of the basis
    const ITYPE k  = static_cast<ITYPE>(params.numPairs);   // number of eigenpairs to return

    // ---- input checks (all ranks decide the same way, so nobody hangs) ----
    if (l == 0 || k == 0 || k > N) {
        throw std::invalid_argument("RBK: need blockSize >= 1 and 1 <= numPairs <= (depth+1)*blockSize");
    }
    int tooFew = (nLocal < l) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &tooFew, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (tooFew) {
        throw std::invalid_argument("RBK: every MPI rank must own at least blockSize rows of A");
    }

    RBKResult<RTYPE, ITYPE> result(nLocal, k);
    RBKTimings& T = result.timings;
    const double tStart = MPI_Wtime();
    double t0;

    // ---- Step 1: random block Omega -> orthonormal S_0 -------------------------
    Matrix<RTYPE, ITYPE> Omega(nLocal, l);
    for (ITYPE i = 0; i < nLocal; ++i) {
        for (ITYPE j = 0; j < l; ++j) {
            uint64_t index = static_cast<uint64_t>(A.globalOffset() + i) * l + j;
            Omega.set(i, j, static_cast<RTYPE>(gaussianAt(params.seed, index)));
        }
    }
    std::vector<Matrix<RTYPE, ITYPE>> S;    // S[t] = t-th orthonormal block (n_local x l)
    S.reserve(nb);
    t0 = MPI_Wtime();
    S.push_back(orthonormalize(Omega, mpi, params.method));
    T.orthogonalize += MPI_Wtime() - t0;

    // ---- Step 2: Krylov iterations ------------------------------------------------
    for (ITYPE t = 1; t <= q; ++t) {
        t0 = MPI_Wtime();
        Matrix<RTYPE, ITYPE> B = A.apply(S[t - 1]);             // B = A * S_{t-1}
        T.matvec += MPI_Wtime() - t0;

        t0 = MPI_Wtime();
        blockGramSchmidt(B, S, t);                              // remove old directions (twice)
        T.gramSchmidt += MPI_Wtime() - t0;

        t0 = MPI_Wtime();
        S.push_back(orthonormalize(B, mpi, params.method));     // TSQR of the new block
        T.orthogonalize += MPI_Wtime() - t0;
    }

    // ---- Step 3: Rayleigh-Ritz:  H = S^T A S  (N x N, symmetric) ----------------
    std::vector<RTYPE> H(static_cast<size_t>(N) * N, RTYPE(0));
    for (ITYPE j = 0; j < nb; ++j) {
        t0 = MPI_Wtime();
        Matrix<RTYPE, ITYPE> AS = A.apply(S[j]);
        T.matvec += MPI_Wtime() - t0;

        t0 = MPI_Wtime();
        for (ITYPE i = 0; i < nb; ++i)                          // block (i,j) of H = S_i^T A S_j
            localAtB(S[i], AS, &H[static_cast<size_t>(i) * l * N + static_cast<size_t>(j) * l],
                     RTYPE(0), static_cast<int>(N));
        T.rayleighRitz += MPI_Wtime() - t0;
    }

    t0 = MPI_Wtime();
    allreduceSum(H.data(), static_cast<int>(H.size()));
    if (params.symmetric) {
        for (ITYPE i = 0; i < N; ++i)                               // remove rounding asymmetry
            for (ITYPE j = i + 1; j < N; ++j) {
                RTYPE m = (H[static_cast<size_t>(i) * N + j] + H[static_cast<size_t>(j) * N + i]) / RTYPE(2);
                H[static_cast<size_t>(i) * N + j] = m;
                H[static_cast<size_t>(j) * N + i] = m;
        }
    }

    // small eigenproblem: rank 0 solves it, everybody receives the answer
    std::vector<RTYPE> evals(N), evalsImag(N, RTYPE(0)), Vk(static_cast<size_t>(N) * k);
    if (mpi.getRank() == 0) {
        if (params.symmetric) {
            std::vector<RTYPE> w, V;
            symmetricEigen(H, static_cast<int>(N), w, V);         // ascending order
            for (ITYPE i = 0; i < N; ++i) evals[i] = w[N - 1 - i];  // largest first
            for (ITYPE r = 0; r < N; ++r)
                for (ITYPE c = 0; c < k; ++c)
                    Vk[static_cast<size_t>(r) * k + c] = V[static_cast<size_t>(r) * N + (N - 1 - c)];
        } else {
            generalEigen(H, static_cast<int>(N), static_cast<int>(k), evals, evalsImag, Vk);
        }
    }
    MPI_Bcast(evals.data(), static_cast<int>(N), mpi_utils::getMPIType<RTYPE>(), 0, MPI_COMM_WORLD);
    MPI_Bcast(evalsImag.data(), static_cast<int>(N), mpi_utils::getMPIType<RTYPE>(), 0, MPI_COMM_WORLD);
    MPI_Bcast(Vk.data(), static_cast<int>(N * k), mpi_utils::getMPIType<RTYPE>(), 0, MPI_COMM_WORLD);
    result.ritzValues = evals;
    result.ritzValuesImag = evalsImag;  
       

    // Ritz vectors:  X = S * Vk   (this rank's rows)
    Matrix<RTYPE, ITYPE> X = Matrix<RTYPE, ITYPE>::zeros(nLocal, k);
    for (ITYPE j = 0; j < nb; ++j)
        addScaledProduct(X, S[j], &Vk[static_cast<size_t>(j) * l * k], k, RTYPE(1));
    T.rayleighRitz += MPI_Wtime() - t0;

    // residuals  ||A x_c - xi_c x_c||  (a cheap, matrix-independent accuracy measure)
    t0 = MPI_Wtime();
    Matrix<RTYPE, ITYPE> AX = A.apply(X);
    T.matvec += MPI_Wtime() - t0;

    t0 = MPI_Wtime();
    std::vector<RTYPE> res2(k, RTYPE(0));
    for (ITYPE c = 0; c < k; ++c) {                             // column c of AX <- AX - xi_c X
        const int ni = static_cast<int>(nLocal), ki = static_cast<int>(k);
        linalg::axpy(ni, -evals[c], X.getData() + c, ki, AX.getData() + c, ki);
        res2[c] = linalg::dot(ni, AX.getData() + c, ki, AX.getData() + c, ki);
    }
    allreduceSum(res2.data(), static_cast<int>(k));
    for (ITYPE c = 0; c < k; ++c) result.residuals[c] = std::sqrt(res2[c]);
    result.ritzVectors = std::move(X);

    if (params.checkOrthogonality) result.orthogonalityError = basisOrthogonalityError(S);
    T.rayleighRitz += MPI_Wtime() - t0;

    T.total = MPI_Wtime() - tStart;
    return result;
}

// explicit instantiations
template RBKResult<float,  uint32_t> randomizedBlockKrylov(const LinearOperator<float,  uint32_t>&, const MPI_Utils<float,  uint32_t>&, const RBKParams&);
template RBKResult<double, uint32_t> randomizedBlockKrylov(const LinearOperator<double, uint32_t>&, const MPI_Utils<double, uint32_t>&, const RBKParams&);
template RBKResult<float,  uint64_t> randomizedBlockKrylov(const LinearOperator<float,  uint64_t>&, const MPI_Utils<float,  uint64_t>&, const RBKParams&);
template RBKResult<double, uint64_t> randomizedBlockKrylov(const LinearOperator<double, uint64_t>&, const MPI_Utils<double, uint64_t>&, const RBKParams&);

#include "TSQR_HR.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <vector>

namespace QR {

TSQR_HR::TSQR_HR(MPI_Comm comm) : comm_(comm) {
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &num_procs_);
}

TSQR_HR_Result TSQR_HR::factorize(const MatrixType& A_local) {
    size_t m_local = A_local.getRows(); 
    size_t n = A_local.getCols();

    // -------------------------------------------------------------------------
    // 1. Local QR Factorization (Returns local Y, T, R)
    // -------------------------------------------------------------------------
    auto local_qr_res = householder_qr(A_local); 
    MatrixType R_current = local_qr_res.R;

    int step = 1;
    int active_procs = num_procs_;

    // -------------------------------------------------------------------------
    // 2. TSQR Binary Tree Reduction
    // -------------------------------------------------------------------------
    while (active_procs > 1) {
        int neighbor_distance = step;
        
        if (rank_ % (2 * neighbor_distance) == 0) {
            int partner_rank = rank_ + neighbor_distance;
            if (partner_rank < num_procs_) {
                MatrixType R_neighbor(n, n);
                MPI_Recv(R_neighbor.getData(), n * n, MPI_DOUBLE, partner_rank, 0, comm_, MPI_STATUS_IGNORE);

                MatrixType R_stacked(2 * n, n);
                for (size_t i = 0; i < n; ++i) {
                    for (size_t j = 0; j < n; ++j) {
                        R_stacked.set(i, j, R_current.get(i, j));
                        R_stacked.set(i + n, j, R_neighbor.get(i, j));
                    }
                }

                auto step_qr_res = householder_qr(R_stacked);
                R_current = step_qr_res.R;
            }
        } else if (rank_ % neighbor_distance == 0) {
            int partner_rank = rank_ - neighbor_distance;
            MPI_Send(R_current.getData(), n * n, MPI_DOUBLE, partner_rank, 0, comm_);
            break;
        }

        step *= 2;
        active_procs = (active_procs + 1) / 2;
    }

    // Broadcast final R to all processes
    MPI_Bcast(R_current.getData(), n * n, MPI_DOUBLE, 0, comm_);

    // -------------------------------------------------------------------------
    // 3. Parallel Modified-LU: Compute U factor on Rank 0
    // -------------------------------------------------------------------------
    MatrixType U(n, n);
    std::vector<double> S(n, 1.0);

    if (rank_ == 0) {
        // S_ii = sign(R_ii)
        for (size_t i = 0; i < n; ++i) {
            double val = R_current.get(i, i);
            S[i] = (val >= 0.0) ? 1.0 : -1.0;
        }

        // Shift top diagonal block: R_top - S
        MatrixType R_shifted = R_current;
        for (size_t i = 0; i < n; ++i) {
            R_shifted.set(i, i, R_current.get(i, i) - S[i]);
        }

        // Unpivoted LU factorization on Rank 0: (R_11 - S) = L_11 * U
        MatrixType L_top(n, n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i; j < n; ++j) {
                double sum = 0.0;
                for (size_t k = 0; k < i; ++k) {
                    sum += L_top.get(i, k) * U.get(k, j);
                }
                U.set(i, j, R_shifted.get(i, j) - sum);
            }

            L_top.set(i, i, 1.0);
            for (size_t j = i + 1; j < n; ++j) {
                double sum = 0.0;
                for (size_t k = 0; k < i; ++k) {
                    sum += L_top.get(j, k) * U.get(k, i);
                }
                L_top.set(j, i, (R_shifted.get(j, i) - sum) / U.get(i, i));
            }
        }
    }

    // Broadcast U and sign vector S to all ranks
    MPI_Bcast(U.getData(), n * n, MPI_DOUBLE, 0, comm_);
    MPI_Bcast(S.data(), n, MPI_DOUBLE, 0, comm_);

    // -------------------------------------------------------------------------
    // 4. Parallel Solve for Householder Vectors V local
    // -------------------------------------------------------------------------
    TSQR_HR_Result result(m_local, n);
    result.R = R_current;

    // Apply U^{-1} to local Householder factors
    for (size_t i = 0; i < m_local; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < j; ++k) {
                sum += result.V.get(i, k) * U.get(k, j);
            }
            double rhs = local_qr_res.Y.get(i, j);
            if (i == j) rhs -= S[i]; // Incorporate shift for diagonal block
            
            result.V.set(i, j, (rhs - sum) / U.get(j, j));
        }
    }

    // -------------------------------------------------------------------------
    // 5. Compute Compact Reflector T = -U^{-T} * S
    // -------------------------------------------------------------------------
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = j; i < n; ++i) {
            if (i == j) {
                result.T.set(i, j, -S[i] / U.get(i, i));
            } else {
                double sum = 0.0;
                for (size_t k = j; k < i; ++k) {
                    sum += U.get(k, i) * result.T.get(k, j);
                }
                result.T.set(i, j, -sum / U.get(i, i));
            }
        }
    }

    return result;
}

} // namespace QR
#ifndef DIAGONAL_OPERATOR_HPP
#define DIAGONAL_OPERATOR_HPP

#include <cmath>
#include <vector>
#include "LinearOperator.hpp"

// Diagonal matrix A = diag(a_0, ..., a_{n-1}), distributed by block rows.
// Multiplying by it needs NO communication, which makes it a clean first test
// problem: its eigenvalues are exactly the diagonal entries.
//
// "Gapped power law" test matrix from Tropp (2021), Section 2.1:
//     a_0 = 1 + gap / (1 - gap)          (the largest eigenvalue)
//     a_i = i^(-1/power)   for i >= 1
template <typename RTYPE, typename ITYPE>
class DiagonalOperator : public LinearOperator<RTYPE, ITYPE> {
private:
    std::vector<RTYPE> diag_;   // the entries owned by this rank
    ITYPE offset_;              // global index of diag_[0]

public:
    DiagonalOperator(std::vector<RTYPE> localDiag, ITYPE globalOffset)
        : diag_(std::move(localDiag)), offset_(globalOffset) {}

    ITYPE localRows() const override { return static_cast<ITYPE>(diag_.size()); }
    ITYPE globalOffset() const override { return offset_; }

    Matrix<RTYPE, ITYPE> apply(const Matrix<RTYPE, ITYPE>& X) const override {
        Matrix<RTYPE, ITYPE> Y(X.getRows(), X.getCols());
        for (ITYPE i = 0; i < X.getRows(); ++i) {
            for (ITYPE j = 0; j < X.getCols(); ++j) {
                Y.set(i, j, diag_[i] * X.get(i, j));
            }
        }
        return Y;
    }

    // exact i-th eigenvalue of the gapped power-law matrix (global index i)
    static RTYPE powerLawEntry(ITYPE i, RTYPE power, RTYPE gap) {
        if (i == 0) return RTYPE(1) + gap / (RTYPE(1) - gap);
        return static_cast<RTYPE>(std::pow(static_cast<double>(i), -1.0 / static_cast<double>(power)));
    }

    // Build this rank's slice of the n x n gapped power-law matrix.
    // Rows are split as evenly as possible (the first n % size ranks get one extra row).
    static DiagonalOperator powerLaw(ITYPE n, RTYPE power, RTYPE gap, int rank, int size) {
        ITYPE base  = n / static_cast<ITYPE>(size);
        ITYPE extra = n % static_cast<ITYPE>(size);
        ITYPE r     = static_cast<ITYPE>(rank);
        ITYPE nLocal = base + (r < extra ? 1 : 0);
        ITYPE offset = r * base + (r < extra ? r : extra);

        std::vector<RTYPE> d(nLocal);
        for (ITYPE i = 0; i < nLocal; ++i) d[i] = powerLawEntry(offset + i, power, gap);
        return DiagonalOperator(std::move(d), offset);
    }
};

#endif

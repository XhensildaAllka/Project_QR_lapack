#ifndef LINEAR_OPERATOR_HPP
#define LINEAR_OPERATOR_HPP

#include <cstdint>
#include "Matrix.hpp"

// The matrix A of the eigenvalue problem, as RBK sees it.
// RBK never looks inside A: it only asks for "Y = A * X", where X and Y are
// tall-skinny blocks (n_local x l) distributed by block rows over the MPI ranks.
// Any operator (diagonal, sparse CFD matrix, ...) can be plugged in by
// implementing these four functions.
template <typename RTYPE, typename ITYPE>
class LinearOperator {
public:
    virtual ~LinearOperator() {}

    // number of rows of A owned by this MPI rank
    virtual ITYPE localRows() const = 0;

    // index (in the global matrix) of the first row owned by this rank
    virtual ITYPE globalOffset() const = 0;

    // Y = A * X   (X and Y have localRows() rows)
    virtual Matrix<RTYPE, ITYPE> apply(const Matrix<RTYPE, ITYPE>& X) const = 0;
};

#endif

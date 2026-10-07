#ifndef HOUSEHOLDER_QR_HPP
#define HOUSEHOLDER_QR_HPP

#include <cstdlib>
#include <iostream>
#include <cmath>
#include <stdexcept>

#include "Matrix.hpp"
template <typename RTYPE, typename ITYPE>
struct QRResult {
    Matrix<RTYPE, ITYPE> Y;
    Matrix<RTYPE, ITYPE> T;
    Matrix<RTYPE, ITYPE> R;

    // the constructor
    QRResult(ITYPE m, ITYPE b) : Y(m, b), T(b, b), R(b, b) {}
};

template <typename RTYPE, typename ITYPE>
QRResult<RTYPE, ITYPE> householder_qr(const Matrix<RTYPE, ITYPE>& A);
    
#endif
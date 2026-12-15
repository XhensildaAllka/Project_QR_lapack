#ifndef LINALG_HPP
#define LINALG_HPP

// ---------------------------------------------------------------------------
// Thin, type-generic wrappers around CBLAS and LAPACKE.
//
// All matrices in this project are stored ROW-MAJOR (entry (i,j) at
// data[i*cols + j]), so every call below uses CblasRowMajor /
// LAPACK_ROW_MAJOR. The "leading dimension" (ld) of a row-major matrix is its
// number of columns (or the column count of the parent matrix when we work on
// a sub-block).
//
// Overloads exist for float and double, so the templated code in the project
// (RTYPE = float or double) can simply call linalg::gemm(...) etc.
// ---------------------------------------------------------------------------

#include <cblas.h>
#include <lapacke.h>
#include <stdexcept>
#include <string>

// LAPACK (>= 3.9) routine that performs the "modified LU" factorisation used
// in Householder reconstruction (TSQR-HR). It has no LAPACKE wrapper, so we
// call the Fortran symbol directly. It works on a COLUMN-MAJOR matrix.
extern "C" {
void dlaorhr_col_getrfnp_(const int* m, const int* n, double* a, const int* lda, double* d, int* info);
void slaorhr_col_getrfnp_(const int* m, const int* n, float*  a, const int* lda, float*  d, int* info);
}

namespace linalg {

inline void check(lapack_int info, const char* routine) {
    if (info != 0) {
        throw std::runtime_error(std::string(routine) + " failed, info = " + std::to_string(info));
    }
}

inline CBLAS_TRANSPOSE tr(bool t) { return t ? CblasTrans : CblasNoTrans; }

// ----------------------------- BLAS level 1 --------------------------------
inline double dot (int n, const double* x, int incx, const double* y, int incy) { return cblas_ddot(n, x, incx, y, incy); }
inline float  dot (int n, const float*  x, int incx, const float*  y, int incy) { return cblas_sdot(n, x, incx, y, incy); }
inline double nrm2(int n, const double* x, int incx) { return cblas_dnrm2(n, x, incx); }
inline float  nrm2(int n, const float*  x, int incx) { return cblas_snrm2(n, x, incx); }
inline void   scal(int n, double a, double* x, int incx) { cblas_dscal(n, a, x, incx); }
inline void   scal(int n, float  a, float*  x, int incx) { cblas_sscal(n, a, x, incx); }
inline void   axpy(int n, double a, const double* x, int incx, double* y, int incy) { cblas_daxpy(n, a, x, incx, y, incy); }
inline void   axpy(int n, float  a, const float*  x, int incx, float*  y, int incy) { cblas_saxpy(n, a, x, incx, y, incy); }
inline void   copy(int n, const double* x, int incx, double* y, int incy) { cblas_dcopy(n, x, incx, y, incy); }
inline void   copy(int n, const float*  x, int incx, float*  y, int incy) { cblas_scopy(n, x, incx, y, incy); }

// ----------------------------- BLAS level 2 --------------------------------
// y = alpha * op(A) * x + beta * y      (A is m x n, row-major, leading dim lda)
inline void gemv(bool transA, int m, int n, double alpha, const double* A, int lda,
                 const double* x, int incx, double beta, double* y, int incy) {
    cblas_dgemv(CblasRowMajor, tr(transA), m, n, alpha, A, lda, x, incx, beta, y, incy);
}
inline void gemv(bool transA, int m, int n, float alpha, const float* A, int lda,
                 const float* x, int incx, float beta, float* y, int incy) {
    cblas_sgemv(CblasRowMajor, tr(transA), m, n, alpha, A, lda, x, incx, beta, y, incy);
}

// ----------------------------- BLAS level 3 --------------------------------
// C (m x n) = alpha * op(A) * op(B) + beta * C,   op(A) is m x k, op(B) is k x n
inline void gemm(bool transA, bool transB, int m, int n, int k,
                 double alpha, const double* A, int lda, const double* B, int ldb,
                 double beta, double* C, int ldc) {
    cblas_dgemm(CblasRowMajor, tr(transA), tr(transB), m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
inline void gemm(bool transA, bool transB, int m, int n, int k,
                 float alpha, const float* A, int lda, const float* B, int ldb,
                 float beta, float* C, int ldc) {
    cblas_sgemm(CblasRowMajor, tr(transA), tr(transB), m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// Triangular solve with multiple right-hand sides, B (m x n) is overwritten by X:
//   side = Left : op(A) X = alpha B        side = Right : X op(A) = alpha B
inline void trsm(CBLAS_SIDE side, CBLAS_UPLO uplo, bool transA, CBLAS_DIAG diag,
                 int m, int n, double alpha, const double* A, int lda, double* B, int ldb) {
    cblas_dtrsm(CblasRowMajor, side, uplo, tr(transA), diag, m, n, alpha, A, lda, B, ldb);
}
inline void trsm(CBLAS_SIDE side, CBLAS_UPLO uplo, bool transA, CBLAS_DIAG diag,
                 int m, int n, float alpha, const float* A, int lda, float* B, int ldb) {
    cblas_strsm(CblasRowMajor, side, uplo, tr(transA), diag, m, n, alpha, A, lda, B, ldb);
}

// ------------------------------- LAPACK ------------------------------------
// Householder QR in compact-WY form:  A = (I - V T V^T) [R; 0]
// On exit the upper triangle of A holds R, the strictly lower part holds V
// (unit diagonal implied) and T (nb x n) holds the block reflector factors.
inline void geqrt(int m, int n, int nb, double* A, int lda, double* T, int ldt) {
    check(LAPACKE_dgeqrt(LAPACK_ROW_MAJOR, m, n, nb, A, lda, T, ldt), "dgeqrt");
}
inline void geqrt(int m, int n, int nb, float* A, int lda, float* T, int ldt) {
    check(LAPACKE_sgeqrt(LAPACK_ROW_MAJOR, m, n, nb, A, lda, T, ldt), "sgeqrt");
}

// Apply the block reflector H = I - V T V^T (or H^T) to C from the left/right.
// V is stored column-wise ('C'), forward ('F'); its upper triangle is ignored.
inline void larfb(char side, char trans, int m, int n, int k,
                  const double* V, int ldv, const double* T, int ldt, double* C, int ldc) {
    check(LAPACKE_dlarfb(LAPACK_ROW_MAJOR, side, trans, 'F', 'C', m, n, k, V, ldv, T, ldt, C, ldc), "dlarfb");
}
inline void larfb(char side, char trans, int m, int n, int k,
                  const float* V, int ldv, const float* T, int ldt, float* C, int ldc) {
    check(LAPACKE_slarfb(LAPACK_ROW_MAJOR, side, trans, 'F', 'C', m, n, k, V, ldv, T, ldt, C, ldc), "slarfb");
}

// Symmetric eigenproblem (divide & conquer). On exit w = eigenvalues in
// ASCENDING order and A holds the orthonormal eigenvectors as COLUMNS.
inline void syevd(int n, double* A, int lda, double* w) {
    check(LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'U', n, A, lda, w), "dsyevd");
}
inline void syevd(int n, float* A, int lda, float* w) {
    check(LAPACKE_ssyevd(LAPACK_ROW_MAJOR, 'V', 'U', n, A, lda, w), "ssyevd");
}

// General (NON-symmetric) eigenproblem: A v = lambda v, with LAPACK ?geev.
// A is overwritten. On exit:
//   eigenvalue j = wr[j] + i * wi[j]   (NOT sorted; complex ones come in conjugate pairs j, j+1)
//   VR holds the right eigenvectors as COLUMNS (row-major n x n, leading dimension ldvr):
//     real eigenvalue  -> column j is its eigenvector
//     complex pair     -> columns j and j+1 are the real and imaginary parts of the eigenvector
inline void geev(int n, double* A, int lda, double* wr, double* wi, double* VR, int ldvr){
    check(LAPACKE_dgeev(LAPACK_ROW_MAJOR, 'N', 'V', n, A, lda, wr, wi, nullptr, n, VR, ldvr), "dgeev");
}

inline void geev(int n, float* A, int lda, float* wr, float* wi, float* VR, int ldvr){
    check(LAPACKE_sgeev(LAPACK_ROW_MAJOR, 'N', 'V', n, A, lda, wr, wi, nullptr, n, VR, ldvr), "sgeev");
}


// "Modified LU" without pivoting:  A - S = L U,  S = diag(d), d_i = -sign(a_ii).
// A is COLUMN-MAJOR (m x n, leading dim lda). On exit L (unit lower) and U overwrite A.
// NOT USED ATM
inline void laorhr_col_getrfnp(int m, int n, double* A, int lda, double* d) {
    int info = 0;
    dlaorhr_col_getrfnp_(&m, &n, A, &lda, d, &info);
    check(info, "dlaorhr_col_getrfnp");
}
inline void laorhr_col_getrfnp(int m, int n, float* A, int lda, float* d) {
    int info = 0;
    slaorhr_col_getrfnp_(&m, &n, A, &lda, d, &info);
    check(info, "slaorhr_col_getrfnp");
}

}  // namespace linalg

#endif  // LINALG_HPP

#ifndef MATRIX_HPP
#define MATRIX_HPP

#include <cstdlib>
#include <iostream>
#include <cmath>
#include <stdexcept>

template <typename RTYPE, typename ITYPE>
class Matrix {
private:
    RTYPE* data;
    ITYPE rows;
    ITYPE cols;

public:
    Matrix(ITYPE rows, ITYPE cols) : rows(rows), cols(cols) {
        data = (RTYPE*)malloc(rows * cols * sizeof(RTYPE));
    }

    ~Matrix(){
        if(data != nullptr){
            free(data);
        }
    }

    ITYPE getRows() const {
        return rows;
    }


    ITYPE getCols() const {
        return cols;
    }

    // get/set a single entry (i,j)
    RTYPE get(ITYPE i, ITYPE j) const {
        return data[i * cols + j];
    }

    RTYPE* getData() const {
        return data;
    }

    void set(ITYPE i, ITYPE j, RTYPE value) {
        data[i * cols + j] = value;
    }

    // get a column vector as a new matrix
    Matrix<RTYPE, ITYPE> getColumn(ITYPE j) const {
        Matrix<RTYPE, ITYPE> column(rows, 1);
        for (ITYPE i = 0; i < rows; ++i) {
            column.set(i, 0, data[i * cols + j]);
        }
        return column;
    }

    // get a submatrix defined by row and column ranges
    Matrix<RTYPE, ITYPE> getSubmatrix(ITYPE rowStart, ITYPE rowEnd, ITYPE colStart, ITYPE colEnd) const {
        ITYPE subRows = rowEnd - rowStart + 1;
        ITYPE subCols = colEnd - colStart + 1;
        Matrix<RTYPE, ITYPE> submatrix(subRows, subCols);
        for (ITYPE i = 0; i < subRows; ++i) {
            for (ITYPE j = 0; j < subCols; ++j) {
                submatrix.set(i, j, get(rowStart + i, colStart + j));
            }
        }
        return submatrix;
    }   

    // stack two matrices vertically
    static Matrix<RTYPE, ITYPE> stackVertical(const Matrix<RTYPE, ITYPE>& A, const Matrix<RTYPE, ITYPE>& B) {
        if (A.getCols() != B.getCols()) {
            throw std::invalid_argument("Matrices must have the same number of columns to stack vertically.");
        }
        ITYPE newRows = A.getRows() + B.getRows();
        ITYPE newCols = A.getCols();
        Matrix<RTYPE, ITYPE> stacked(newRows, newCols);
        for (ITYPE i = 0; i < A.getRows(); ++i) {
            for (ITYPE j = 0; j < newCols; ++j) {       
                stacked.set(i, j, A.get(i, j));
            }
        }
        for (ITYPE i = 0; i < B.getRows(); ++i) {
            for (ITYPE j = 0; j < newCols; ++j) {
                stacked.set(A.getRows() + i, j, B.get(i, j));
            }           
        }   
        return stacked;
    }
    
    // MATH PART 
    // matrix multiply
    static Matrix<RTYPE, ITYPE> multiply(const Matrix<RTYPE, ITYPE>& A, const Matrix<RTYPE, ITYPE>& B) {
        if (A.getCols() != B.getRows()) {
            throw std::invalid_argument("Number of columns of A must match number of rows of B for multiplication.");
        }
        ITYPE newRows = A.getRows();
        ITYPE newCols = B.getCols();
        Matrix<RTYPE, ITYPE> product(newRows, newCols);
        for (ITYPE i = 0; i < newRows; ++i) {
            for (ITYPE j = 0; j < newCols; ++j) {
                RTYPE sum = 0;
                for (ITYPE k = 0; k < A.getCols(); ++k) {
                    sum += A.get(i, k) * B.get(k, j);
                }
                product.set(i, j, sum);
            }
        }
        return product;
    }

    // element wise substraction A - B
    static Matrix<RTYPE, ITYPE> subtract(const Matrix<RTYPE, ITYPE>& A, const Matrix<RTYPE, ITYPE>& B) {
        if (A.getRows() != B.getRows() || A.getCols() != B.getCols()) {
            throw std::invalid_argument("Matrices must be the same size for subtraction.");
        }
        Matrix<RTYPE, ITYPE> result(A.getRows(), A.getCols());
        for (ITYPE i = 0; i < A.getRows(); ++i) {
            for (ITYPE j = 0; j < A.getCols(); ++j) {
                result.set(i, j, A.get(i, j) - B.get(i, j));
            }
        }
        return result;
    }

    // nxn identity matrix
    static Matrix<RTYPE, ITYPE> identity(ITYPE n) {
        Matrix<RTYPE, ITYPE> I(n, n);
        for (ITYPE i = 0; i < n; ++i) {
            for (ITYPE j = 0; j < n; ++j) {
                I.set(i, j, (i == j) ? RTYPE(1) : RTYPE(0));
            }
        }
        return I;
    }

    // m x n matrix of zeros
    static Matrix<RTYPE, ITYPE> zeros(ITYPE m, ITYPE n) {
        Matrix<RTYPE, ITYPE> Z(m, n);
        for (ITYPE i = 0; i < m; ++i) {
            for (ITYPE j = 0; j < n; ++j) {
                Z.set(i, j, RTYPE(0));
            }
        }
        return Z;
    }

    // transpose
    Matrix<RTYPE, ITYPE> transpose() const {
        Matrix<RTYPE, ITYPE> transposed(cols, rows);
        for (ITYPE i = 0; i < rows; ++i) {
            for (ITYPE j = 0; j < cols; ++j) {
                transposed.set(j, i, get(i, j));
            }
        }
        return transposed;
    }   

    // norm of a column vector
    RTYPE columnNorm(ITYPE j, ITYPE startRow) const {
        RTYPE sum = 0;
        for (ITYPE i = startRow; i < rows; ++i) {
            sum += get(i, j) * get(i, j);
        }
        return std::sqrt(sum);
    }   

    // dot product of two column vectors
    RTYPE dotProduct(ITYPE j1, ITYPE j2, ITYPE startRow) const {
        RTYPE sum = 0;
        for (ITYPE i = startRow; i < rows; ++i) {
            sum += get(i, j1) * get(i, j2);
        }
        return sum;
    }


    // Utility functions
    // print function
    void print() const {
        for (ITYPE i = 0; i < rows; ++i) {
            for (ITYPE j = 0; j < cols; ++j) {
                std::cout << get(i, j) << " ";
            }
            std::cout << std::endl;
        }
    }   

    // copy funtion
    Matrix<RTYPE, ITYPE> copy() const {
        Matrix<RTYPE, ITYPE> copied(rows, cols);
        for (ITYPE i = 0; i < rows; ++i) {
            for (ITYPE j = 0; j < cols; ++j) {
                copied.set(i, j, get(i, j));
            }
        }
        return copied;
    }


    //copy constructor
    Matrix(const Matrix<RTYPE, ITYPE>& other) : rows(other.rows), cols(other.cols) {
        data = (RTYPE*)malloc(rows * cols * sizeof(RTYPE));
        for (ITYPE i = 0; i < rows*cols; ++i) {
            data[i] = other.data[i];     
        }
    }

    // assignment operator
    Matrix<RTYPE, ITYPE>& operator=(const Matrix<RTYPE, ITYPE>& other) {
        if (this != &other) {   
            if (data != nullptr) {
                free(data);
            }
            rows = other.rows;
            cols = other.cols;
            data = (RTYPE*)malloc(rows * cols * sizeof(RTYPE));

            for (ITYPE i = 0; i < rows*cols; ++i) {
                data[i] = other.data[i];     
            }
        }
        return *this;
    }   
};
#endif
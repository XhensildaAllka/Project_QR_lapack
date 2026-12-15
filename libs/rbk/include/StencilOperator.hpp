#ifndef STENCIL_OPERATOR_HPP
#define STENCIL_OPERATOR_HPP

#include <mpi.h>
#include <cstdlib>
#include <cmath>
#include "LinearOperator.hpp"
#include "MPI_Utils.hpp"

template <typename RTYPE, typename ITYPE>
// inherits from LinearOperator, so it must implement the pure virtual functions
class StencilOperator : public LinearOperator<RTYPE, ITYPE> {   
    private:
        ITYPE nLocal_; // the number of rows of A that owns a rank
        ITYPE offset_; // the global row index of the first row of the rank
        ITYPE nGlobal_; // the number of rows of A
    
    public:
        StencilOperator(ITYPE nLocal, ITYPE offset, ITYPE nGlobal)
            : nLocal_(nLocal), offset_(offset), nGlobal_(nGlobal) {}


        // override -> this is MY version of the parent's virtual function (LinearOperator);
        //the compiler checks that the parent really has it (catches typos)
        ITYPE localRows() const override { return nLocal_; }
        ITYPE globalOffset() const override { return offset_; }
        

        Matrix<RTYPE, ITYPE> apply(const Matrix<RTYPE, ITYPE>& x) const override {
            const ITYPE rows = x.getRows(); // nLocal_
            const ITYPE cols = x.getCols(); // block size      
            
            int rank, size;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm_size(MPI_COMM_WORLD, &size);

            int left = (rank > 0) ? rank - 1:MPI_PROC_NULL;
            int right = (rank < size - 1) ? rank + 1:MPI_PROC_NULL;

            RTYPE* firstRow = (RTYPE*)malloc(cols * sizeof(RTYPE));
            RTYPE* lastRow = (RTYPE*)malloc(cols * sizeof(RTYPE));
            for (ITYPE j = 0; j < cols; ++j) {
                firstRow[j] = x.get(0, j);
                lastRow[j] = x.get(rows - 1, j);
            }

            RTYPE* leftGhost = (RTYPE*)malloc(cols * sizeof(RTYPE));
            RTYPE* rightGhost = (RTYPE*)malloc(cols * sizeof(RTYPE));
            for (ITYPE j = 0; j < cols; ++j) {
                leftGhost[j] = RTYPE(0);
                rightGhost[j] = RTYPE(0);
            }
            MPI_Datatype dt = mpi_utils::getMPIType<RTYPE>();

            // Step 1: everyone sends their last row to rank+1 and recieves the left ghost form rank -1
            MPI_Sendrecv(lastRow, static_cast<int>(cols), dt, right, 0,
                         leftGhost, static_cast<int>(cols), dt, left, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            // Step 2: everyone sends their first row to rank-1 and recieves the right ghost form rank +1
            MPI_Sendrecv(firstRow, static_cast<int>(cols), dt, left, 1,
                         rightGhost, static_cast<int>(cols), dt, right, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);      
            
            Matrix<RTYPE, ITYPE> y(rows, cols);
            // interior rows (an example of a 3-point stencil)
            for (ITYPE i = 1; i < rows - 1; ++i) {
                for (ITYPE j = 0; j < cols; ++j) {
                    RTYPE xm1 = x.get(i - 1, j);
                    RTYPE xp1 = x.get(i + 1, j);
                    RTYPE xi = x.get(i, j);
                    y.set(i, j, RTYPE(2)*xi-xm1-xp1);
                }
            }
            // boundary rows
            for (ITYPE j = 0; j < cols; ++j) {
                // first row
                RTYPE x0 = x.get(0, j);
                RTYPE xp1 = (rows > 1) ? x.get(1, j) : rightGhost[j];
                y.set(0, j, RTYPE(2)*x0-xp1-leftGhost[j]);

                // last row
                RTYPE xn = x.get(rows - 1, j);
                RTYPE xm1 = (rows > 1) ? x.get(rows - 2, j) : leftGhost[j];
                y.set(rows - 1, j, RTYPE(2)*xn-xm1-rightGhost[j]);
            }

            free(firstRow);
            free(lastRow);
            free(leftGhost);
            free(rightGhost);
            return y;
        }

        // how rows get split across the ranks
        static StencilOperator build(ITYPE n, int rank, int size) {
            ITYPE base = n/ static_cast<ITYPE>(size);
            ITYPE extra = n % static_cast<ITYPE>(size);
            ITYPE r = static_cast<ITYPE>(rank);

            ITYPE nLocal = base + (r < extra ? 1 : 0);
            ITYPE offset = r * base + (r < extra ? r : extra);
            return StencilOperator(nLocal, offset, n);
        }

        static RTYPE exactEigenvalueDescending(ITYPE k, ITYPE n) {
            const double pi = 3.14159265358979323846;
            ITYPE j = n - k;
            return static_cast<RTYPE>(2.0 - 2.0*std::cos(static_cast<double>(j)*pi/static_cast<double>(n+1)));
        }
    };

#endif // STENCIL_OPERATOR_HPP
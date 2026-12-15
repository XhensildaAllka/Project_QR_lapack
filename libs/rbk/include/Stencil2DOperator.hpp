#ifndef STENCIL2DOPERATOR_HPP
#define STENCIL2DOPERATOR_HPP

#include <mpi.h>        // MPI Sendrecv, MPI_Comm_rank, MPI_Comm_size
#include <cstdlib>      // malloc, free
#include <cmath>        // std::sqrt, std::cos (for the exact eigenvalue)
#include "LinearOperator.hpp"   // the contract: localRows, globalOffset, apply
#include "MPI_Utils.hpp"        // mpi_utils::getMPIType<RTYPE>()


// 2D convection-diffusion operator on an nx x ny grid (5-point stencil):
//   (A u)(ix,iy) = 4 u - (1+gx) u_West - (1-gx) u_East - (1+gy) u_South - (1-gy) u_North
// gx = gy = 0 gives the symmetric 2D Laplacian; gx, gy != 0 make A non-symmetric.
// Grid point (ix, iy) is stored at position  iy*nx + ix  (line by line).
// Each MPI rank owns whole grid lines.

template <typename RTYPE, typename ITYPE>
class Stencil2DOperator : public LinearOperator<RTYPE, ITYPE> {
    private:
    // the 4 neighbour weights (the same at every point in this test problem)
        ITYPE nx_, ny_;         // grid dimensions
        ITYPE nyLocal_;         // number of lines owned by this rank
        ITYPE yOffset_;         // index of the first line owned by this rank
        RTYPE cW_;              // west  = -(1 + gx)
        RTYPE cE_;              // east  = -(1 - gx)  
        RTYPE cS_;              // south = -(1 + gy)
        RTYPE cN_;              // north = -(1 - gy)
    
    public:
        Stencil2DOperator(ITYPE nx, ITYPE ny, ITYPE nyLocal, ITYPE yOffset, RTYPE gx, RTYPE gy)
            : nx_(nx), ny_(ny), nyLocal_(nyLocal), yOffset_(yOffset),
              cW_(-(RTYPE(1) + gx)), cE_(-(RTYPE(1) - gx)), cS_(-(RTYPE(1) + gy)), cN_(-(RTYPE(1) - gy)) {}

        // how many rows of A does the rank own?
        ITYPE localRows() const override { return nyLocal_ * nx_; }

        // Contract function 2: the global position of my first row.
        // My first point is (ix = 0, iy = yOffset), so position = yOffset * nx.
        ITYPE globalOffset() const override { return yOffset_ * nx_; }
        
        // Contract function 3: Y = A * X, for this rank's lines.
        // X has (nyLocal * nx) rows and c columns: c vectors at once (the block).
        Matrix<RTYPE, ITYPE> apply(const Matrix<RTYPE, ITYPE>& x) const override {
            const ITYPE c = x.getCols();          // how many vectors are in the block
            const ITYPE lineLen = nx_ * c;        // how many numbers one grid line holds 
        // ---- who is below and above me ----
            int rank, size;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm_size(MPI_COMM_WORLD, &size);
            int below = (rank > 0)        ? rank - 1 : MPI_PROC_NULL;   // the rank owning the lines under mine
            int above = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;   // the rank owning the lines over mine

            // ---- ghost lines: the line just below my first line, and just above my last line ----
            // They start at 0: that's the value outside the domain (zero boundary condition).
            RTYPE* ghostS = (RTYPE*)malloc(lineLen *sizeof(RTYPE));  // south ghost line (below my first line)
            RTYPE* ghostN = (RTYPE*)malloc(lineLen *sizeof(RTYPE));  // north ghost line (above my last line)
            for (ITYPE k = 0; k < lineLen; ++k) {
                ghostS[k] = RTYPE(0);
                ghostN[k] = RTYPE(0);
            }

            // ---- exchange whole lines with neighbors ----
            MPI_Datatype dt = mpi_utils::getMPIType<RTYPE>();

            // My lines sit one after another in x, so eaxh line one block of lineLen numbers
            const RTYPE* firstLine = x.getData();                       // my first line
            const RTYPE* lastLine  = x.getData() + (nyLocal_ - 1) * lineLen;  // my last line
            
            // send my top line UP and recieve the line BELOW me intho the ghostS
            MPI_Sendrecv(lastLine, static_cast<int>(lineLen), dt, above, 0,
                         ghostS, static_cast<int>(lineLen), dt, below, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            // send my bottom line DOWN and recieve the line ABOVE me into the ghostN
            MPI_Sendrecv(firstLine, static_cast<int>(lineLen), dt, below, 1,
                         ghostN, static_cast<int>(lineLen), dt, above, 1,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        
            // ---- apply the 5-point stencil formula, for every point and every vector of the block
            Matrix<RTYPE, ITYPE> y(x.getRows(), c);  // the result block
            for (ITYPE ly = 0; ly < nyLocal_; ++ly) {
                for (ITYPE ix =0; ix < nx_; ++ix) {
                    const ITYPE row = ly * nx_ + ix;  // position of point (ix, (ly) in the local block
                    for (ITYPE j = 0; j <c; ++j) {
                        RTYPE u = x.get(row, j);
                        RTYPE W = (ix > 0)        ? x.get(row - 1, j) : RTYPE(0);  // west neighbor
                        RTYPE E = (ix < nx_ - 1) ? x.get(row + 1, j) : RTYPE(0);  // east neighbor
                        RTYPE S = (ly > 0)        ? x.get(row - nx_, j) : ghostS[ix * c + j];  // south neighbor
                        RTYPE N = (ly < nyLocal_ - 1) ? x.get(row + nx_, j) : ghostN[ix * c + j];  // north neighbor
                        y.set(row, j, RTYPE(4) * u + cW_ * W + cE_ * E + cS_ * S + cN_ * N);    
                    }
                }
            }
            
            free(ghostS);
            free(ghostN);
            return y;
        
        }

        // How many grid lines are split accross the ranks
        // Same formula as in the 1D buil, but splitting ny LINES instead of n rows
        static Stencil2DOperator build(ITYPE nx, ITYPE ny, RTYPE gx, RTYPE gy, int rank, int size){
            ITYPE base = ny / static_cast<ITYPE>(size);  // how many lines each rank gets at least
            ITYPE extra = ny % static_cast<ITYPE>(size);  // how many ranks get one extra line (the first "extra" ranks)
            ITYPE r = static_cast<ITYPE>(rank);
            ITYPE nyLocal = base + (r < extra ? 1 : 0);  // how many lines this rank gets
            ITYPE yOffset = base * r + (r < extra ? r : extra);
            return Stencil2DOperator(nx, ny, nyLocal, yOffset, gx, gy);
        }

        // Exact largest eigenvalue (valid for |gx| < 1 and |gy| < 1)
        // lambda_max = 4 + 2*sqrt(1-gx^2)*cos(pi/(nx+1)) + 2*sqrt(1-gy^2)*cos(pi/(ny+1))
        static RTYPE exactLargestEigenvalue(ITYPE nx, ITYPE ny, RTYPE gx, RTYPE gy) {
            
            const double pi = 3.14159265358979323846;
            const double ax = std::sqrt(1.0 - static_cast<double>(gx) * static_cast<double>(gx));
            const double ay = std::sqrt(1.0 - static_cast<double>(gy) * static_cast<double>(gy));
            return static_cast<RTYPE>(4) + static_cast<RTYPE>(2) * (ax * std::cos(pi / (static_cast<double>(nx) + 1.0)) + ay * std::cos(pi / (static_cast<double>(ny) + 1.0)));
        }


};  

#endif // STENCIL2DOPERATOR_HPP
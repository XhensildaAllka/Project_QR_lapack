#ifndef MPI_UTILS_HPP
#define MPI_UTILS_HPP

#include <mpi.h>
#include <vector>
#include <iostream>
#include <cmath>
#include <cstdint>

#include "Matrix.hpp"


namespace mpi_utils {
    template<typename T> MPI_Datatype getMPIType();
    template<> inline MPI_Datatype getMPIType<float>()  { return MPI_FLOAT;  }
    template<> inline MPI_Datatype getMPIType<double>() { return MPI_DOUBLE; }
}

template <typename RTYPE, typename ITYPE>
class MPI_Utils {
private:
    int rank;
    int size;   

public:
    // Constructor
    MPI_Utils() {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
    }
    //destructor
    ~MPI_Utils() {}

    // Basic info
    int getRank() const { return rank; }
    int getSize() const { return size; }

    // tree logic
    int numLevels() const;
    bool isReceiver(int k) const;
    bool isSender(int k) const;
    int getPartner(int k) const;

    // data movment
    void sendMatrix(const Matrix<RTYPE, ITYPE>& M, int dest) const;
    void recvMatrix(Matrix<RTYPE, ITYPE>& M, int source) const;

};


#endif // MPI_UTILS_HPP
add_library(tsqr 
    src/TSQR.cpp
    )

target_include_directories(tsqr PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MPI_CXX_INCLUDE_DIRS}
    )

target_link_libraries(tsqr PUBLIC
    matrix
    householder_qr
    mpi_utils
    MPI::MPI_CXX
    )

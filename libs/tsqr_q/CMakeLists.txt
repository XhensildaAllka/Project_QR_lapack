add_library(tsqr_q 
    src/TSQR_Q.cpp 
    )

target_include_directories(tsqr_q PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MPI_CXX_INCLUDE_DIRS}
    )

target_link_libraries(tsqr_q PUBLIC
    matrix
    householder_qr
    tsqr
    mpi_utils
    MPI::MPI_CXX
    )
